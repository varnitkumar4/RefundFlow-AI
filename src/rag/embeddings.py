import hashlib
import math
from pathlib import Path
import re
import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from src.config.settings import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_HF_MODEL_CACHE: dict[tuple[str, str | None, bool], Any] = {}
_HF_MODEL_CACHE_LOCK = threading.Lock()


class EmbeddingProvider(Protocol):
    """Common interface for document and query embedding providers."""

    provider_name: str
    model_name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a list of document texts."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding vector for a single search query."""
        ...


def validate_query_text(text: str) -> str:
    """Validate that a query string is a non-empty string."""

    if not isinstance(text, str):
        raise TypeError("Query text must be a string")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Query text must not be empty")
    return cleaned


def validate_document_texts(texts: Sequence[str]) -> list[str]:
    """Validate a sequence of document texts (empty sequence allowed; blank items rejected)."""

    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise TypeError("texts must be a sequence of strings")

    validated: list[str] = []
    for index, item in enumerate(texts):
        if not isinstance(item, str):
            raise TypeError(f"Document at index {index} must be a string")
        cleaned = item.strip()
        if not cleaned:
            raise ValueError(f"Document at index {index} must not be empty")
        validated.append(cleaned)
    return validated


def validate_vector(
    vector: Sequence[float],
    expected_dimension: int | None = None,
) -> list[float]:
    """Ensure an embedding vector contains finite numerical values of consistent dimension."""

    if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
        raise ValueError("Embedding vector must be a sequence of numbers")
    if len(vector) == 0:
        raise ValueError("Embedding vector must not be empty")
    if expected_dimension is not None and len(vector) != expected_dimension:
        raise ValueError(
            f"Embedding vector dimension mismatch: expected {expected_dimension}, got {len(vector)}"
        )

    validated: list[float] = []
    for idx, value in enumerate(vector):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"Embedding value at index {idx} must be numeric, got {type(value).__name__}"
            )
        float_val = float(value)
        if not math.isfinite(float_val):
            raise ValueError(
                f"Embedding vector contains non-finite value at index {idx}"
            )
        validated.append(float_val)
    return validated


def validate_vectors(
    vectors: Sequence[Sequence[float]],
    expected_dimension: int | None = None,
) -> list[list[float]]:
    """Validate a batch of embedding vectors for dimension consistency and finiteness."""

    if isinstance(vectors, (str, bytes)) or not isinstance(vectors, Sequence):
        raise ValueError("Embedding vectors must be a sequence of vectors")
    if len(vectors) == 0:
        return []

    first_validated = validate_vector(vectors[0], expected_dimension=expected_dimension)
    dim = expected_dimension if expected_dimension is not None else len(first_validated)

    result = [first_validated]
    for vec in vectors[1:]:
        result.append(validate_vector(vec, expected_dimension=dim))
    return result


class MockEmbeddingProvider:
    """Deterministic offline embedding provider for unit and integration testing.

    WARNING: This provider uses deterministic token-hash projection and is NOT suitable
    for production semantic retrieval. Use a real sentence-transformer model for production.
    """

    provider_name = "mock"

    def __init__(
        self,
        dimension: int = 128,
        model_name: str = "deterministic-hash-mock",
    ) -> None:
        if dimension <= 0:
            raise ValueError("Embedding dimension must be a positive integer")
        self.dimension = dimension
        self.model_name = model_name

    def _embed_single(self, text: str) -> list[float]:
        tokens = _TOKEN_PATTERN.findall(text.lower())
        if not tokens:
            tokens = [text.lower()]

        features: list[str] = list(tokens)
        for token in tokens:
            if len(token) >= 3:
                for i in range(len(token) - 2):
                    features.append(f"tri:{token[i:i+3]}")

        vector = [0.0] * self.dimension
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vector[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            vector[0] = 1.0
            return vector
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return deterministic normalized vectors for each document string."""

        cleaned = validate_document_texts(texts)
        if not cleaned:
            return []
        vectors = [self._embed_single(text) for text in cleaned]
        return validate_vectors(vectors, expected_dimension=self.dimension)

    def embed_query(self, text: str) -> list[float]:
        """Return a deterministic normalized vector for a search query."""

        cleaned = validate_query_text(text)
        return validate_vector(
            self._embed_single(cleaned),
            expected_dimension=self.dimension,
        )


class HuggingFaceEmbeddingProvider:
    """Optional local Hugging Face sentence-transformer embedding adapter.

    Loads models locally without requiring HF_TOKEN and never falls back silently
    to mock embeddings if dependencies or local model weights are unavailable.
    """

    provider_name = "huggingface"

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        local_model_path: str | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = True,
        dimension: int | None = None,
        model_loader: Callable[[], Any] | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must not be empty")
        if dimension is not None and dimension <= 0:
            raise ValueError("dimension must be a positive integer")

        self.model_name = model_name.strip()
        self.local_model_path = local_model_path.strip() if local_model_path else None
        self.cache_dir = cache_dir.strip() if cache_dir else None
        self.local_files_only = local_files_only
        self._configured_dimension = dimension
        self._model_loader = model_loader
        self._model: Any = None

    @property
    def dimension(self) -> int:
        if self._configured_dimension is not None:
            return self._configured_dimension
        model = self._get_or_load_model()
        inferred = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        if callable(inferred):
            dim = int(inferred())
            if dim > 0:
                self._configured_dimension = dim
                return dim
        raise RuntimeError(
            f"Unable to determine embedding dimension for Hugging Face model '{self.model_name}'"
        )

    def _get_or_load_model(self) -> Any:
        if self._model is not None:
            return self._model

        if self._model_loader is not None:
            self._model = self._model_loader()
            return self._model

        if self.local_model_path is not None:
            path = Path(self.local_model_path)
            if not path.exists():
                raise RuntimeError(
                    f"Local Hugging Face model path '{path}' does not exist. "
                    "Provide a valid local model directory or pre-cache the model before enabling HuggingFaceEmbeddingProvider."
                )
            model_target = str(path)
        else:
            model_target = self.model_name

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFaceEmbeddingProvider requires the 'sentence-transformers' package, "
                "which is not installed in this environment. Install compatible dependencies "
                "before selecting the 'huggingface' embedding provider."
            ) from exc

        cache_key = (model_target, self.cache_dir, self.local_files_only)
        with _HF_MODEL_CACHE_LOCK:
            cached = _HF_MODEL_CACHE.get(cache_key)
            if cached is not None:
                self._model = cached
                return self._model

            try:
                kwargs: dict[str, Any] = {"local_files_only": self.local_files_only}
                if self.cache_dir is not None:
                    kwargs["cache_folder"] = self.cache_dir
                loaded = SentenceTransformer(model_target, **kwargs)
                _HF_MODEL_CACHE[cache_key] = loaded
                self._model = loaded
                logger.info("Loaded local Hugging Face embedding model '%s'", model_target)
                return self._model
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load local Hugging Face model '{model_target}' "
                    f"(local_files_only={self.local_files_only}): {exc}. "
                    "Ensure the model is cached locally before running offline."
                ) from exc

    @staticmethod
    def _to_float_lists(raw_vectors: Any) -> list[list[float]]:
        if hasattr(raw_vectors, "tolist"):
            raw_vectors = raw_vectors.tolist()
        return [[float(x) for x in row] for row in raw_vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode document texts using the local Hugging Face model."""

        cleaned = validate_document_texts(texts)
        if not cleaned:
            return []

        model = self._get_or_load_model()
        raw = model.encode(cleaned, normalize_embeddings=True)
        vectors = self._to_float_lists(raw)
        expected_dim = self._configured_dimension
        validated = validate_vectors(vectors, expected_dimension=expected_dim)
        if self._configured_dimension is None and validated:
            self._configured_dimension = len(validated[0])
        return validated

    def embed_query(self, text: str) -> list[float]:
        """Encode a single search query using the local Hugging Face model."""

        cleaned = validate_query_text(text)
        model = self._get_or_load_model()
        raw = model.encode([cleaned], normalize_embeddings=True)
        vectors = self._to_float_lists(raw)
        if not vectors:
            raise ValueError("Model returned empty embedding for query")
        expected_dim = self._configured_dimension
        validated = validate_vector(vectors[0], expected_dimension=expected_dim)
        if self._configured_dimension is None:
            self._configured_dimension = len(validated)
        return validated


def create_embedding_provider(
    provider_name: str | None = None,
    model_name: str | None = None,
    dimension: int | None = None,
    local_model_path: str | None = None,
    cache_dir: str | None = None,
) -> EmbeddingProvider:
    """Create an embedding provider from explicit arguments or centralized settings."""

    selected = (provider_name or settings.RAG_EMBEDDING_PROVIDER).strip().lower()
    if selected == "mock":
        return MockEmbeddingProvider(
            dimension=dimension or settings.RAG_EMBEDDING_DIMENSION,
        )
    if selected == "huggingface":
        return HuggingFaceEmbeddingProvider(
            model_name=model_name or settings.RAG_EMBEDDING_MODEL,
            local_model_path=local_model_path or settings.RAG_LOCAL_MODEL_PATH,
            cache_dir=cache_dir or settings.RAG_HF_CACHE_DIR,
            local_files_only=True,
            dimension=dimension,
        )
    raise ValueError(
        f"Unsupported embedding provider '{selected}'. Supported providers: mock, huggingface"
    )
