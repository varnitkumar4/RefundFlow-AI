import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.config.settings import settings
from src.rag.embeddings import EmbeddingProvider, validate_query_text
from src.rag.vector_store import PolicySearchMatch, PolicyVectorStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ChromaDB with cosine space returns distance = 1 - cosine_similarity in [0, 2].
# Converting via max(0.0, min(1.0, 1.0 - distance)) maps orthogonal/negative
# matches to 0.0 and exact matches to 1.0. For MockEmbeddingProvider, unrelated
# queries score around ~0.08-0.12 while matching policy sections score ~0.35-0.60,
# so 0.25 filters irrelevant noise while remaining configurable per call.
DEFAULT_TOP_K = 5
DEFAULT_MIN_SIMILARITY_THRESHOLD = 0.25


class PolicyEvidenceChunk(BaseModel):
    """Retrieved policy chunk with converted similarity score and source provenance."""

    chunk_id: str
    content: str
    similarity_score: float
    cosine_distance: float
    source_filename: str = ""
    policy_id: str = ""
    version: str = ""
    effective_date: str = ""
    document_title: str = ""
    section_title: str = ""
    heading_path: str = ""
    has_valid_metadata: bool = True
    metadata: dict[str, str | int] = Field(default_factory=dict)


class PolicyRetrievalResult(BaseModel):
    """Structured output returned by policy retrieval."""

    status: Literal[
        "ok",
        "empty_collection",
        "no_relevant_results",
        "retrieval_error",
    ]
    query: str
    top_k: int
    min_similarity: float
    collection_name: str
    total_collection_chunks: int = 0
    applied_filters: dict[str, str] = Field(default_factory=dict)
    evidence: list[PolicyEvidenceChunk] = Field(default_factory=list)
    filtered_out_count: int = 0
    error_message: str | None = None


def cosine_distance_to_similarity(distance: float) -> float:
    """Convert ChromaDB cosine distance (1 - cos_sim) into a bounded [0.0, 1.0] similarity score."""

    if not math.isfinite(distance):
        raise ValueError("Cosine distance must be a finite number")
    return max(0.0, min(1.0, 1.0 - float(distance)))


def _build_metadata_filter(
    policy_id: str | None = None,
    source_filename: str | None = None,
    version: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, str]]:
    clauses: list[dict[str, str]] = []
    applied: dict[str, str] = {}

    if policy_id is not None and policy_id.strip():
        cleaned = policy_id.strip()
        clauses.append({"policy_id": cleaned})
        applied["policy_id"] = cleaned

    if source_filename is not None and source_filename.strip():
        cleaned = source_filename.strip()
        clauses.append({"source_filename": cleaned})
        applied["source_filename"] = cleaned

    if version is not None and version.strip():
        cleaned = version.strip()
        clauses.append({"version": cleaned})
        applied["version"] = cleaned

    if not clauses:
        return None, applied
    if len(clauses) == 1:
        return clauses[0], applied
    return {"$and": clauses}, applied


def _to_evidence_chunk(match: PolicySearchMatch) -> PolicyEvidenceChunk:
    similarity = cosine_distance_to_similarity(match.distance)
    source_filename = match.source_filename.strip()
    policy_id = match.policy_id.strip()
    version = match.version.strip()
    section_title = match.section_title.strip()
    has_valid_metadata = bool(source_filename and policy_id and section_title)

    return PolicyEvidenceChunk(
        chunk_id=match.chunk_id,
        content=match.content,
        similarity_score=similarity,
        cosine_distance=float(match.distance),
        source_filename=source_filename,
        policy_id=policy_id,
        version=version,
        effective_date=match.effective_date.strip(),
        document_title=match.document_title.strip(),
        section_title=section_title,
        heading_path=match.heading_path.strip(),
        has_valid_metadata=has_valid_metadata,
        metadata=dict(match.metadata),
    )


class PolicyRetriever:
    """Retrieves relevant refund policy chunks from ChromaDB with relevance filtering."""

    def __init__(
        self,
        vector_store: PolicyVectorStore | None = None,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self._vector_store = vector_store
        self._persist_directory = persist_directory
        self._collection_name = (
            collection_name or settings.CHROMA_POLICY_COLLECTION
        ).strip()
        self._embedding_provider = embedding_provider

    def _get_store(self) -> PolicyVectorStore:
        if self._vector_store is not None:
            return self._vector_store
        self._vector_store = PolicyVectorStore(
            persist_directory=self._persist_directory,
            collection_name=self._collection_name,
            embedding_provider=self._embedding_provider,
        )
        return self._vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float = DEFAULT_MIN_SIMILARITY_THRESHOLD,
        policy_id: str | None = None,
        source_filename: str | None = None,
        version: str | None = None,
    ) -> PolicyRetrievalResult:
        """Retrieve relevant policy chunks matching a query, optional filters, and threshold."""

        cleaned_query = validate_query_text(query)

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if (
            isinstance(min_similarity, bool)
            or not isinstance(min_similarity, (int, float))
            or not math.isfinite(float(min_similarity))
            or not 0.0 <= float(min_similarity) <= 1.0
        ):
            raise ValueError("min_similarity must be a finite number between 0.0 and 1.0")

        threshold = float(min_similarity)
        where_filter, applied_filters = _build_metadata_filter(
            policy_id=policy_id,
            source_filename=source_filename,
            version=version,
        )

        try:
            store = self._get_store()
            stats = store.get_stats()
            if stats.total_chunks == 0:
                logger.info(
                    "Policy retrieval found empty collection '%s'",
                    store.collection_name,
                )
                return PolicyRetrievalResult(
                    status="empty_collection",
                    query=cleaned_query,
                    top_k=top_k,
                    min_similarity=threshold,
                    collection_name=store.collection_name,
                    total_collection_chunks=0,
                    applied_filters=applied_filters,
                    evidence=[],
                    filtered_out_count=0,
                )

            raw_result = store.search(
                query=cleaned_query,
                top_k=top_k,
                where=where_filter,
            )
            converted = [_to_evidence_chunk(m) for m in raw_result.matches]
            relevant = [c for c in converted if c.similarity_score >= threshold]
            relevant.sort(key=lambda c: (-c.similarity_score, c.chunk_id))
            filtered_out = len(converted) - len(relevant)

            if not relevant:
                logger.info(
                    "Policy retrieval found no chunks meeting min_similarity=%.3f in '%s'",
                    threshold,
                    store.collection_name,
                )
                return PolicyRetrievalResult(
                    status="no_relevant_results",
                    query=cleaned_query,
                    top_k=top_k,
                    min_similarity=threshold,
                    collection_name=store.collection_name,
                    total_collection_chunks=stats.total_chunks,
                    applied_filters=applied_filters,
                    evidence=[],
                    filtered_out_count=filtered_out,
                )

            return PolicyRetrievalResult(
                status="ok",
                query=cleaned_query,
                top_k=top_k,
                min_similarity=threshold,
                collection_name=store.collection_name,
                total_collection_chunks=stats.total_chunks,
                applied_filters=applied_filters,
                evidence=relevant,
                filtered_out_count=filtered_out,
            )
        except Exception as exc:
            logger.exception(
                "Policy retrieval error in collection '%s'",
                self._collection_name,
            )
            return PolicyRetrievalResult(
                status="retrieval_error",
                query=cleaned_query,
                top_k=top_k,
                min_similarity=threshold,
                collection_name=self._collection_name,
                total_collection_chunks=0,
                applied_filters=applied_filters,
                evidence=[],
                filtered_out_count=0,
                error_message=f"Policy retrieval unavailable ({type(exc).__name__})",
            )


def retrieve_policy_evidence(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY_THRESHOLD,
    policy_id: str | None = None,
    source_filename: str | None = None,
    version: str | None = None,
    vector_store: PolicyVectorStore | None = None,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> PolicyRetrievalResult:
    """Retrieve grounded refund policy evidence chunks from ChromaDB."""

    retriever = PolicyRetriever(
        vector_store=vector_store,
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_provider=embedding_provider,
    )
    return retriever.retrieve(
        query=query,
        top_k=top_k,
        min_similarity=min_similarity,
        policy_id=policy_id,
        source_filename=source_filename,
        version=version,
    )
