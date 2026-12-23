"""Rebuild or verify the ChromaDB policy RAG store cleanly from source policy documents."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
from pathlib import Path
import shutil
import sys

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import settings
from src.rag.document_loader import DEFAULT_POLICIES_DIR, load_policy_documents
from src.rag.embeddings import MockEmbeddingProvider, create_embedding_provider
from src.rag.text_chunker import chunk_policy_documents
from src.rag.vector_store import IndexingResult, get_policy_collection_stats, index_policy_chunks


def rebuild_chroma_policy_store(
    *,
    policies_dir: Path = DEFAULT_POLICIES_DIR,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    rebuild_clean: bool = False,
    use_configured_embeddings: bool = True,
) -> IndexingResult:
    """Load `data/policies/` and idempotently index chunks into ChromaDB.

    When `rebuild_clean=True`, preserves any existing/corrupted persist directory by moving it
    to a timestamped backup sibling before reconstructing cleanly from source policy files.
    """
    target_dir = Path(persist_directory or settings.CHROMA_PERSIST_DIRECTORY)
    target_collection = (collection_name or settings.CHROMA_POLICY_COLLECTION).strip()

    if use_configured_embeddings:
        provider = create_embedding_provider()
    else:
        provider = MockEmbeddingProvider(dimension=settings.RAG_EMBEDDING_DIMENSION)

    if rebuild_clean and target_dir.exists():
        try:
            chromadb.api.client.SharedSystemClient.clear_system_cache()
        except Exception:
            pass
        gc.collect()
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        quarantine = target_dir.with_name(f"{target_dir.name}.backup.{ts}")
        shutil.move(str(target_dir), str(quarantine))

    docs = load_policy_documents(policies_dir)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    return index_policy_chunks(
        chunks,
        persist_directory=target_dir,
        collection_name=target_collection,
        embedding_provider=provider,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or rebuild ChromaDB policy vector store.")
    parser.add_argument("--policies-dir", type=Path, default=DEFAULT_POLICIES_DIR)
    parser.add_argument("--persist-dir", type=str, default=None)
    parser.add_argument("--collection", type=str, default=None)
    parser.add_argument("--rebuild-clean", action="store_true")
    args = parser.parse_args()

    res = rebuild_chroma_policy_store(
        policies_dir=args.policies_dir,
        persist_directory=args.persist_dir,
        collection_name=args.collection,
        rebuild_clean=args.rebuild_clean,
    )
    stats = get_policy_collection_stats(
        persist_directory=args.persist_dir,
        collection_name=args.collection,
    )
    print(
        f"ChromaDB collection '{res.collection_name}': total={res.total_collection_count} "
        f"(indexed={res.indexed_count}, updated={res.updated_count}, unchanged={res.unchanged_count}), "
        f"policies={stats.policy_ids}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
