from pathlib import Path

import pytest

from src.rag import (
    DEFAULT_POLICIES_DIR,
    HuggingFaceEmbeddingProvider,
    MockEmbeddingProvider,
    PolicyChunk,
    PolicyVectorStore,
    chunk_policy_documents,
    create_embedding_provider,
    delete_policy_chunks,
    get_policy_collection_stats,
    index_policy_chunks,
    load_policy_documents,
    search_policy_chunks,
    validate_vector,
    validate_vectors,
)


def test_mock_embeddings_deterministic_and_shared_space():
    provider = MockEmbeddingProvider(dimension=64)

    docs_1 = provider.embed_documents(["30 calendar days refund window", "7 days damage"])
    docs_2 = provider.embed_documents(["30 calendar days refund window", "7 days damage"])
    assert docs_1 == docs_2
    assert len(docs_1) == 2
    assert all(len(v) == 64 for v in docs_1)

    q1 = provider.embed_query("30 calendar days refund window")
    q2 = provider.embed_query("30 calendar days refund window")
    assert q1 == q2
    assert q1 == docs_1[0]
    assert len(q1) == 64


def test_embedding_validation_invalid_empty_and_non_finite():
    provider = MockEmbeddingProvider(dimension=32)

    assert provider.embed_documents([]) == []

    with pytest.raises(TypeError, match="sequence of strings"):
        provider.embed_documents("not a list")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="must not be empty"):
        provider.embed_documents(["valid", "   "])

    with pytest.raises(TypeError, match="must be a string"):
        provider.embed_query(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="must not be empty"):
        provider.embed_query("   ")

    with pytest.raises(ValueError, match="non-finite"):
        validate_vector([0.1, float("nan"), 0.2], expected_dimension=3)

    with pytest.raises(ValueError, match="non-finite"):
        validate_vector([0.1, float("inf"), 0.2], expected_dimension=3)

    with pytest.raises(ValueError, match="dimension mismatch"):
        validate_vectors([[0.1, 0.2], [0.1, 0.2, 0.3]])

    with pytest.raises(ValueError, match="numeric"):
        validate_vector([True, 0.2], expected_dimension=2)


def test_huggingface_adapter_fails_actionably_without_silent_fallback(tmp_path: Path, monkeypatch):
    import builtins
    import sys

    # Missing local_model_path fails clearly without downloading or falling back to mock.
    missing_path_provider = HuggingFaceEmbeddingProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        local_model_path=str(tmp_path / "does_not_exist"),
    )
    with pytest.raises(RuntimeError, match="does not exist"):
        missing_path_provider.embed_query("refund window")

    # Missing sentence_transformers dependency fails clearly (does not fall back to mock).
    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)
    real_import = builtins.__import__

    def _block_st(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "sentence_transformers" or name.startswith("sentence_transformers."):
            raise ImportError("Simulated missing sentence_transformers")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _block_st)
    no_pkg_provider = create_embedding_provider(provider_name="huggingface")
    with pytest.raises(RuntimeError, match="sentence-transformers"):
        no_pkg_provider.embed_query("refund window")
    monkeypatch.undo()

    # Mocked sentence-transformer loader works cleanly and validates output vectors.
    class _FakeModel:
        def get_sentence_embedding_dimension(self) -> int:
            return 4

        def encode(self, texts: list[str], normalize_embeddings: bool = True):
            return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    fake_hf = HuggingFaceEmbeddingProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_loader=_FakeModel,
    )
    assert fake_hf.dimension == 4
    assert fake_hf.embed_documents(["policy text"]) == [[0.5, 0.5, 0.5, 0.5]]
    assert fake_hf.embed_query("query text") == [0.5, 0.5, 0.5, 0.5]

    # _resolve_default_embedding_provider rejects non-positive/invalid RAG_EMBEDDING_DIMENSION in HF mode
    from src.api.app import _resolve_default_embedding_provider

    for bad_dim in ("0", "-1", "abc"):
        monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "huggingface")
        monkeypatch.setenv("RAG_EMBEDDING_DIMENSION", bad_dim)
        with pytest.raises(ValueError, match="RAG_EMBEDDING_DIMENSION"):
            _resolve_default_embedding_provider()


def test_vector_store_index_reindex_update_search_and_persistence(tmp_path: Path):
    persist_dir = tmp_path / "chroma_store"
    provider = MockEmbeddingProvider(dimension=128)

    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)

    # 1. Initial index into persistent ChromaDB
    first = index_policy_chunks(
        chunks,
        persist_directory=persist_dir,
        collection_name="test_policies",
        embedding_provider=provider,
    )
    assert first.indexed_count == len(chunks)
    assert first.updated_count == 0
    assert first.unchanged_count == 0
    assert first.total_collection_count == len(chunks)

    # 2. Re-index identical chunks -> idempotent, no duplicates
    second = index_policy_chunks(
        chunks,
        persist_directory=persist_dir,
        collection_name="test_policies",
        embedding_provider=provider,
    )
    assert second.indexed_count == 0
    assert second.updated_count == 0
    assert second.unchanged_count == len(chunks)
    assert second.total_collection_count == len(chunks)

    # 3. Update changed chunk under an existing deterministic ID
    modified_chunk = chunks[0].model_copy(
        update={
            "content": chunks[0].content + "\nUpdated audit note for verification.",
            "char_count": len(chunks[0].content + "\nUpdated audit note for verification."),
        }
    )
    updated = index_policy_chunks(
        [modified_chunk],
        persist_directory=persist_dir,
        collection_name="test_policies",
        embedding_provider=provider,
    )
    assert updated.indexed_count == 0
    assert updated.updated_count == 1
    assert updated.total_collection_count == len(chunks)

    # 4. Reopen vector store from disk -> verify persistence, metadata, ID lookup, and search
    reopened = PolicyVectorStore(
        persist_directory=persist_dir,
        collection_name="test_policies",
        embedding_provider=provider,
    )
    fetched = reopened.get_chunks_by_ids([modified_chunk.chunk_id])
    assert len(fetched) == 1
    assert "Updated audit note for verification." in fetched[0].content
    for required_key in (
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
    ):
        assert required_key in fetched[0].metadata

    search_res = search_policy_chunks(
        "30 calendar days from delivery standard refund window",
        top_k=3,
        persist_directory=persist_dir,
        collection_name="test_policies",
        embedding_provider=provider,
    )
    assert len(search_res.matches) == 3
    assert any(m.policy_id == "POL-GEN-001" for m in search_res.matches)

    stats = get_policy_collection_stats(
        persist_directory=persist_dir,
        collection_name="test_policies",
        embedding_provider=provider,
    )
    assert stats.total_chunks == len(chunks)
    assert stats.embedding_provider == "mock"
    assert stats.embedding_dimension == 128
    assert stats.policy_ids == ["POL-DMG-003", "POL-EVD-004", "POL-GEN-001", "POL-RET-002"]


def test_vector_store_policy_deletion_reset_and_compatibility(tmp_path: Path):
    persist_dir = tmp_path / "chroma_compat"
    provider_128 = MockEmbeddingProvider(dimension=128)

    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    gen_count = sum(1 for c in chunks if c.policy_id == "POL-GEN-001")

    index_policy_chunks(
        chunks,
        persist_directory=persist_dir,
        collection_name="compat_policies",
        embedding_provider=provider_128,
    )

    # Deleting without filter is rejected to prevent accidental full wipe.
    with pytest.raises(ValueError, match="At least one explicit filter"):
        delete_policy_chunks(
            persist_directory=persist_dir,
            collection_name="compat_policies",
            embedding_provider=provider_128,
        )

    # Policy-specific deletion removes only POL-GEN-001 and preserves the other 3 policies.
    deleted = delete_policy_chunks(
        policy_id="POL-GEN-001",
        persist_directory=persist_dir,
        collection_name="compat_policies",
        embedding_provider=provider_128,
    )
    assert deleted.deleted_count == gen_count
    assert deleted.remaining_count == len(chunks) - gen_count

    stats_after = get_policy_collection_stats(
        persist_directory=persist_dir,
        collection_name="compat_policies",
        embedding_provider=provider_128,
    )
    assert stats_after.policy_ids == ["POL-DMG-003", "POL-EVD-004", "POL-RET-002"]

    # Dimension mismatch and provider mismatch fail clearly on existing collection.
    with pytest.raises(ValueError, match="incompatible with provider dimension"):
        PolicyVectorStore(
            persist_directory=persist_dir,
            collection_name="compat_policies",
            embedding_provider=MockEmbeddingProvider(dimension=64),
        )

    class _FakeHF:
        def get_sentence_embedding_dimension(self) -> int:
            return 128

        def encode(self, texts: list[str], normalize_embeddings: bool = True):
            return [[0.1] * 128 for _ in texts]

    with pytest.raises(ValueError, match="uses embedding provider 'mock'"):
        PolicyVectorStore(
            persist_directory=persist_dir,
            collection_name="compat_policies",
            embedding_provider=HuggingFaceEmbeddingProvider(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_loader=_FakeHF,
            ),
        )

    # Direct query embedding dimension mismatch rejected.
    store = PolicyVectorStore(
        persist_directory=persist_dir,
        collection_name="compat_policies",
        embedding_provider=provider_128,
    )
    with pytest.raises(ValueError, match="dimension mismatch"):
        store.search_by_embedding([0.1, 0.2, 0.3], top_k=2)

    # Explicit reset requires confirm=True.
    with pytest.raises(ValueError, match="confirm=True"):
        store.reset_collection(confirm=False)

    store.reset_collection(confirm=True)
    assert store.get_stats().total_chunks == 0
