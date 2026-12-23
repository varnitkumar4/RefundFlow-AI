from pathlib import Path
from typing import Any

import chromadb
from pydantic import BaseModel, Field

from src.config.settings import settings
from src.rag.embeddings import (
    EmbeddingProvider,
    create_embedding_provider,
    validate_query_text,
    validate_vector,
    validate_vectors,
)
from src.rag.text_chunker import PolicyChunk
from src.utils.logger import get_logger

logger = get_logger(__name__)

_REQUIRED_METADATA_KEYS = (
    "chunk_id",
    "policy_id",
    "version",
    "effective_date",
    "source_filename",
    "document_title",
    "section_title",
    "heading_path",
    "chunk_index",
    "section_chunk_index",
    "char_count",
)


class IndexingResult(BaseModel):
    """Structured outcome of indexing or re-indexing policy chunks in ChromaDB."""

    collection_name: str
    indexed_count: int
    updated_count: int
    unchanged_count: int
    deleted_count: int
    total_collection_count: int
    chunk_ids: list[str] = Field(default_factory=list)


class PolicySearchMatch(BaseModel):
    """Single retrieved policy chunk with similarity score and source metadata."""

    chunk_id: str
    content: str
    score: float
    distance: float
    metadata: dict[str, str | int] = Field(default_factory=dict)
    policy_id: str = ""
    version: str = ""
    effective_date: str = ""
    source_filename: str = ""
    document_title: str = ""
    section_title: str = ""
    heading_path: str = ""


class PolicySearchResult(BaseModel):
    """Structured result for semantic search over indexed policy chunks."""

    query: str
    collection_name: str
    top_k: int
    matches: list[PolicySearchMatch] = Field(default_factory=list)


class CollectionStats(BaseModel):
    """Summary statistics and embedding compatibility metadata for a policy collection."""

    collection_name: str
    persist_directory: str
    total_chunks: int
    embedding_provider: str
    embedding_model: str
    embedding_dimension: int
    policy_ids: list[str] = Field(default_factory=list)
    source_filenames: list[str] = Field(default_factory=list)


class DeletePolicyResult(BaseModel):
    """Structured outcome of deleting chunks for a specific policy or source file."""

    collection_name: str
    deleted_count: int
    remaining_count: int
    policy_id: str | None = None
    source_filename: str | None = None


def _normalize_chunk_metadata(chunk: PolicyChunk) -> dict[str, str | int]:
    """Build ChromaDB-compatible primitive metadata preserving all required attribution fields."""

    heading_path = " > ".join(chunk.heading_hierarchy)
    return {
        "chunk_id": str(chunk.chunk_id),
        "policy_id": str(chunk.policy_id or ""),
        "version": str(chunk.version or ""),
        "effective_date": str(chunk.effective_date or ""),
        "source_filename": str(chunk.source_filename),
        "document_title": str(chunk.document_title or ""),
        "section_title": str(chunk.section_title),
        "heading_path": heading_path,
        "chunk_index": int(chunk.chunk_index),
        "section_chunk_index": int(chunk.section_chunk_index),
        "char_count": int(chunk.char_count),
    }


def _metadata_matches(
    stored: dict[str, Any] | None,
    expected: dict[str, str | int],
) -> bool:
    if stored is None:
        return False
    return all(stored.get(key) == expected.get(key) for key in _REQUIRED_METADATA_KEYS)


def _build_where_filter(
    policy_id: str | None = None,
    source_filename: str | None = None,
) -> dict[str, Any]:
    clauses: list[dict[str, Any]] = []
    if policy_id is not None and policy_id.strip():
        clauses.append({"policy_id": policy_id.strip()})
    if source_filename is not None and source_filename.strip():
        clauses.append({"source_filename": source_filename.strip()})

    if not clauses:
        raise ValueError(
            "At least one explicit filter (policy_id or source_filename) is required"
        )
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _to_search_match(
    chunk_id: str,
    document: str,
    metadata: dict[str, Any] | None,
    distance: float,
) -> PolicySearchMatch:
    clean_meta: dict[str, str | int] = {
        k: v
        for k, v in (metadata or {}).items()
        if isinstance(v, (str, int)) and not isinstance(v, bool)
    }
    score = max(0.0, min(1.0, 1.0 - float(distance)))
    return PolicySearchMatch(
        chunk_id=chunk_id,
        content=document,
        score=score,
        distance=float(distance),
        metadata=clean_meta,
        policy_id=str(clean_meta.get("policy_id", "")),
        version=str(clean_meta.get("version", "")),
        effective_date=str(clean_meta.get("effective_date", "")),
        source_filename=str(clean_meta.get("source_filename", "")),
        document_title=str(clean_meta.get("document_title", "")),
        section_title=str(clean_meta.get("section_title", "")),
        heading_path=str(clean_meta.get("heading_path", "")),
    )


class PolicyVectorStore:
    """Persistent ChromaDB vector store for RefundFlow AI refund policies."""

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.persist_directory = str(
            Path(persist_directory or settings.CHROMA_PERSIST_DIRECTORY)
        )
        self.collection_name = (
            collection_name or settings.CHROMA_POLICY_COLLECTION
        ).strip()
        if not self.collection_name:
            raise ValueError("collection_name must not be empty")

        self.embedding_provider: EmbeddingProvider = (
            embedding_provider
            if embedding_provider is not None
            else create_embedding_provider()
        )
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.persist_directory)
        self._collection = self.get_or_create_collection()

    def _validate_collection_compatibility(self, collection: Any) -> None:
        meta = dict(collection.metadata or {})
        expected_provider = self.embedding_provider.provider_name
        expected_model = self.embedding_provider.model_name
        expected_dim = int(self.embedding_provider.dimension)

        stored_provider = meta.get("embedding_provider")
        if stored_provider is not None and stored_provider != expected_provider:
            raise ValueError(
                f"Collection '{self.collection_name}' uses embedding provider '{stored_provider}', "
                f"which is incompatible with '{expected_provider}'"
            )

        stored_model = meta.get("embedding_model")
        if stored_model is not None and stored_model != expected_model:
            raise ValueError(
                f"Collection '{self.collection_name}' uses embedding model '{stored_model}', "
                f"which is incompatible with '{expected_model}'"
            )

        stored_dim = meta.get("embedding_dimension")
        if stored_dim is not None and int(stored_dim) != expected_dim:
            raise ValueError(
                f"Collection '{self.collection_name}' uses embedding dimension {stored_dim}, "
                f"which is incompatible with provider dimension {expected_dim}"
            )

        if collection.count() > 0:
            peeked = collection.peek(limit=1)
            embeddings = peeked.get("embeddings")
            if embeddings is not None and len(embeddings) > 0:
                first_dim = len(embeddings[0])
                if first_dim != expected_dim:
                    raise ValueError(
                        f"Collection '{self.collection_name}' stores vectors of dimension {first_dim}, "
                        f"incompatible with provider dimension {expected_dim}"
                    )

    def get_or_create_collection(self) -> Any:
        """Retrieve an existing compatible collection or create a new persistent collection."""

        try:
            existing = self._client.get_collection(name=self.collection_name)
        except Exception:
            existing = None

        if existing is not None:
            self._validate_collection_compatibility(existing)
            self._collection = existing
            return existing

        metadata = {
            "hnsw:space": "cosine",
            "embedding_provider": self.embedding_provider.provider_name,
            "embedding_model": self.embedding_provider.model_name,
            "embedding_dimension": int(self.embedding_provider.dimension),
        }
        created = self._client.create_collection(
            name=self.collection_name,
            metadata=metadata,
        )
        self._collection = created
        logger.info(
            "Created ChromaDB collection '%s' at '%s' (provider=%s, dim=%d)",
            self.collection_name,
            self.persist_directory,
            self.embedding_provider.provider_name,
            self.embedding_provider.dimension,
        )
        return created

    def index_chunks(
        self,
        chunks: list[PolicyChunk],
        replace_policy_ids: list[str] | None = None,
        replace_source_filenames: list[str] | None = None,
    ) -> IndexingResult:
        """Idempotently index new or changed policy chunks, optionally replacing explicit policies."""

        collection = self.get_or_create_collection()
        deleted_count = 0

        if replace_policy_ids:
            for pid in replace_policy_ids:
                deleted_count += self.delete_policy_chunks(policy_id=pid).deleted_count

        if replace_source_filenames:
            for filename in replace_source_filenames:
                deleted_count += self.delete_policy_chunks(
                    source_filename=filename
                ).deleted_count

        if not chunks:
            return IndexingResult(
                collection_name=self.collection_name,
                indexed_count=0,
                updated_count=0,
                unchanged_count=0,
                deleted_count=deleted_count,
                total_collection_count=int(collection.count()),
                chunk_ids=[],
            )

        seen_ids: set[str] = set()
        for chunk in chunks:
            if not chunk.chunk_id.strip():
                raise ValueError("PolicyChunk.chunk_id must not be empty")
            if not chunk.content.strip():
                raise ValueError(
                    f"PolicyChunk '{chunk.chunk_id}' content must not be empty"
                )
            if chunk.chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id '{chunk.chunk_id}' in input batch")
            seen_ids.add(chunk.chunk_id)

        incoming_ids = [chunk.chunk_id for chunk in chunks]
        existing_records = collection.get(
            ids=incoming_ids,
            include=["documents", "metadatas"],
        )
        existing_map: dict[str, tuple[str, dict[str, Any]]] = {}
        for idx, rec_id in enumerate(existing_records.get("ids") or []):
            docs = existing_records.get("documents") or []
            metas = existing_records.get("metadatas") or []
            existing_map[rec_id] = (
                docs[idx] if idx < len(docs) else "",
                metas[idx] if idx < len(metas) and metas[idx] is not None else {},
            )

        upsert_ids: list[str] = []
        upsert_docs: list[str] = []
        upsert_metas: list[dict[str, str | int]] = []
        indexed_count = 0
        updated_count = 0
        unchanged_count = 0

        for chunk in chunks:
            norm_meta = _normalize_chunk_metadata(chunk)
            if chunk.chunk_id not in existing_map:
                indexed_count += 1
                upsert_ids.append(chunk.chunk_id)
                upsert_docs.append(chunk.content)
                upsert_metas.append(norm_meta)
            else:
                stored_doc, stored_meta = existing_map[chunk.chunk_id]
                if stored_doc == chunk.content and _metadata_matches(stored_meta, norm_meta):
                    unchanged_count += 1
                else:
                    updated_count += 1
                    upsert_ids.append(chunk.chunk_id)
                    upsert_docs.append(chunk.content)
                    upsert_metas.append(norm_meta)

        if upsert_ids:
            raw_embeddings = self.embedding_provider.embed_documents(upsert_docs)
            if len(raw_embeddings) != len(upsert_ids):
                raise ValueError(
                    f"Embedding count mismatch: expected {len(upsert_ids)}, got {len(raw_embeddings)}"
                )
            validated_embeddings = validate_vectors(
                raw_embeddings,
                expected_dimension=int(self.embedding_provider.dimension),
            )
            collection.upsert(
                ids=upsert_ids,
                documents=upsert_docs,
                embeddings=validated_embeddings,
                metadatas=upsert_metas,
            )

        total_count = int(collection.count())
        logger.info(
            "Indexed policy chunks into '%s' (indexed=%d, updated=%d, unchanged=%d, deleted=%d, total=%d)",
            self.collection_name,
            indexed_count,
            updated_count,
            unchanged_count,
            deleted_count,
            total_count,
        )
        return IndexingResult(
            collection_name=self.collection_name,
            indexed_count=indexed_count,
            updated_count=updated_count,
            unchanged_count=unchanged_count,
            deleted_count=deleted_count,
            total_collection_count=total_count,
            chunk_ids=incoming_ids,
        )

    def search_by_embedding(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
        query_text: str = "",
    ) -> PolicySearchResult:
        """Search indexed policy chunks using a precomputed query embedding vector."""

        if top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        collection = self.get_or_create_collection()
        validated_query = validate_vector(
            query_embedding,
            expected_dimension=int(self.embedding_provider.dimension),
        )

        total_count = int(collection.count())
        if total_count == 0:
            return PolicySearchResult(
                query=query_text,
                collection_name=self.collection_name,
                top_k=top_k,
                matches=[],
            )

        n_results = min(top_k, total_count)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [validated_query],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            query_kwargs["where"] = where

        raw = collection.query(**query_kwargs)
        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        matches: list[PolicySearchMatch] = []
        for idx, cid in enumerate(ids_list):
            doc = docs_list[idx] if idx < len(docs_list) else ""
            meta = metas_list[idx] if idx < len(metas_list) else {}
            dist = float(dists_list[idx]) if idx < len(dists_list) else 1.0
            matches.append(_to_search_match(cid, doc, meta, dist))

        return PolicySearchResult(
            query=query_text,
            collection_name=self.collection_name,
            top_k=top_k,
            matches=matches,
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> PolicySearchResult:
        """Embed a query string and search for top-k matching policy chunks."""

        cleaned_query = validate_query_text(query)
        query_vec = self.embedding_provider.embed_query(cleaned_query)
        return self.search_by_embedding(
            query_embedding=query_vec,
            top_k=top_k,
            where=where,
            query_text=cleaned_query,
        )

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[PolicySearchMatch]:
        """Retrieve stored policy chunks directly by their deterministic chunk IDs."""

        if not chunk_ids:
            return []

        collection = self.get_or_create_collection()
        raw = collection.get(ids=chunk_ids, include=["documents", "metadatas"])
        ids_list = raw.get("ids") or []
        docs_list = raw.get("documents") or []
        metas_list = raw.get("metadatas") or []

        by_id: dict[str, PolicySearchMatch] = {}
        for idx, cid in enumerate(ids_list):
            doc = docs_list[idx] if idx < len(docs_list) else ""
            meta = metas_list[idx] if idx < len(metas_list) else {}
            by_id[cid] = _to_search_match(cid, doc, meta, distance=0.0)

        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def delete_policy_chunks(
        self,
        policy_id: str | None = None,
        source_filename: str | None = None,
    ) -> DeletePolicyResult:
        """Delete chunks belonging strictly to a specific policy_id or source_filename."""

        where_filter = _build_where_filter(
            policy_id=policy_id,
            source_filename=source_filename,
        )
        collection = self.get_or_create_collection()
        matched = collection.get(where=where_filter, include=[])
        matched_ids = list(matched.get("ids") or [])

        if matched_ids:
            collection.delete(ids=matched_ids)

        remaining = int(collection.count())
        logger.info(
            "Deleted %d chunk(s) from '%s' (policy_id=%s, source_filename=%s, remaining=%d)",
            len(matched_ids),
            self.collection_name,
            policy_id,
            source_filename,
            remaining,
        )
        return DeletePolicyResult(
            collection_name=self.collection_name,
            deleted_count=len(matched_ids),
            remaining_count=remaining,
            policy_id=policy_id,
            source_filename=source_filename,
        )

    def get_stats(self) -> CollectionStats:
        """Return collection counts, compatibility metadata, and indexed policy identifiers."""

        collection = self.get_or_create_collection()
        meta = dict(collection.metadata or {})
        total_chunks = int(collection.count())

        policy_ids: set[str] = set()
        source_filenames: set[str] = set()
        if total_chunks > 0:
            records = collection.get(include=["metadatas"])
            for item_meta in records.get("metadatas") or []:
                if not item_meta:
                    continue
                pid = str(item_meta.get("policy_id", "")).strip()
                fname = str(item_meta.get("source_filename", "")).strip()
                if pid:
                    policy_ids.add(pid)
                if fname:
                    source_filenames.add(fname)

        return CollectionStats(
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
            total_chunks=total_chunks,
            embedding_provider=str(
                meta.get("embedding_provider", self.embedding_provider.provider_name)
            ),
            embedding_model=str(
                meta.get("embedding_model", self.embedding_provider.model_name)
            ),
            embedding_dimension=int(
                meta.get("embedding_dimension", self.embedding_provider.dimension)
            ),
            policy_ids=sorted(policy_ids),
            source_filenames=sorted(source_filenames),
        )

    def reset_collection(self, confirm: bool = False) -> None:
        """Explicitly delete and recreate the policy collection."""

        if not confirm:
            raise ValueError(
                "Explicit confirm=True is required to reset the policy collection"
            )

        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.get_or_create_collection()
        logger.warning("Reset ChromaDB policy collection '%s'", self.collection_name)


def index_policy_chunks(
    chunks: list[PolicyChunk],
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    replace_policy_ids: list[str] | None = None,
    replace_source_filenames: list[str] | None = None,
) -> IndexingResult:
    """Index PolicyChunks into a persistent ChromaDB collection."""

    store = PolicyVectorStore(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_provider=embedding_provider,
    )
    return store.index_chunks(
        chunks,
        replace_policy_ids=replace_policy_ids,
        replace_source_filenames=replace_source_filenames,
    )


def search_policy_chunks(
    query: str,
    top_k: int = 5,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    where: dict[str, Any] | None = None,
) -> PolicySearchResult:
    """Query the persistent ChromaDB policy collection for matching chunks."""

    store = PolicyVectorStore(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_provider=embedding_provider,
    )
    return store.search(query=query, top_k=top_k, where=where)


def get_policy_collection_stats(
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> CollectionStats:
    """Retrieve statistics and embedding metadata for the persistent policy collection."""

    store = PolicyVectorStore(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_provider=embedding_provider,
    )
    return store.get_stats()


def delete_policy_chunks(
    policy_id: str | None = None,
    source_filename: str | None = None,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> DeletePolicyResult:
    """Delete stored chunks for a specific policy_id or source_filename."""

    store = PolicyVectorStore(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_provider=embedding_provider,
    )
    return store.delete_policy_chunks(
        policy_id=policy_id,
        source_filename=source_filename,
    )
