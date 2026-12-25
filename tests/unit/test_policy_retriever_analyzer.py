from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.rag import (
    DEFAULT_POLICIES_DIR,
    MockEmbeddingProvider,
    PolicyChunk,
    PolicyVectorStore,
    analyze_policy_query,
    chunk_policy_documents,
    cosine_distance_to_similarity,
    index_policy_chunks,
    load_policy_documents,
    retrieve_policy_evidence,
)


def _indexed_temp_store(tmp_path: Path, name: str = "rag_test") -> tuple[PolicyVectorStore, MockEmbeddingProvider, list[PolicyChunk]]:
    persist_dir = tmp_path / name
    provider = MockEmbeddingProvider(dimension=128)
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    store = PolicyVectorStore(
        persist_directory=persist_dir,
        collection_name="test_policy_rag",
        embedding_provider=provider,
    )
    store.index_chunks(chunks)
    return store, provider, chunks


def test_cosine_distance_conversion_and_validation(tmp_path: Path):
    assert cosine_distance_to_similarity(0.0) == 1.0
    assert cosine_distance_to_similarity(0.4) == pytest.approx(0.6)
    assert cosine_distance_to_similarity(1.0) == 0.0
    assert cosine_distance_to_similarity(1.5) == 0.0

    with pytest.raises(ValueError, match="finite"):
        cosine_distance_to_similarity(float("nan"))

    store, provider, _ = _indexed_temp_store(tmp_path)

    with pytest.raises(ValueError, match="must not be empty"):
        retrieve_policy_evidence("   ", vector_store=store, embedding_provider=provider)

    with pytest.raises(ValueError, match="top_k"):
        retrieve_policy_evidence("refund window", top_k=0, vector_store=store, embedding_provider=provider)

    with pytest.raises(ValueError, match="top_k"):
        retrieve_policy_evidence("refund window", top_k=True, vector_store=store, embedding_provider=provider)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="min_similarity"):
        retrieve_policy_evidence("refund window", min_similarity=1.2, vector_store=store, embedding_provider=provider)

    with pytest.raises(ValueError, match="min_similarity"):
        retrieve_policy_evidence("refund window", min_similarity=-0.1, vector_store=store, embedding_provider=provider)


def test_retrieval_relevant_irrelevant_threshold_and_filters(tmp_path: Path):
    store, provider, _ = _indexed_temp_store(tmp_path)

    # Relevant query
    res = retrieve_policy_evidence(
        "30 calendar days from delivery standard refund window",
        top_k=3,
        min_similarity=0.25,
        vector_store=store,
        embedding_provider=provider,
    )
    assert res.status == "ok"
    assert 1 <= len(res.evidence) <= 3
    assert all(e.similarity_score >= 0.25 for e in res.evidence)
    assert all(e.has_valid_metadata for e in res.evidence)
    assert all(e.source_filename and e.policy_id and e.section_title and e.chunk_id for e in res.evidence)

    # policy_id filter restricts results strictly to POL-GEN-001
    filtered = retrieve_policy_evidence(
        "standard refund window",
        top_k=5,
        min_similarity=0.1,
        policy_id="POL-GEN-001",
        version="1.0",
        vector_store=store,
        embedding_provider=provider,
    )
    assert filtered.status == "ok"
    assert filtered.applied_filters == {"policy_id": "POL-GEN-001", "version": "1.0"}
    assert all(e.policy_id == "POL-GEN-001" and e.version == "1.0" for e in filtered.evidence)

    # Irrelevant query filtered out by similarity threshold
    irrelevant = retrieve_policy_evidence(
        "quantum rocket propulsion mars fuel",
        top_k=5,
        min_similarity=0.25,
        vector_store=store,
        embedding_provider=provider,
    )
    assert irrelevant.status == "no_relevant_results"
    assert irrelevant.evidence == []
    assert irrelevant.filtered_out_count > 0

    # Very high threshold filters out results cleanly
    high_thresh = retrieve_policy_evidence(
        "30 calendar days standard refund",
        top_k=3,
        min_similarity=0.99,
        vector_store=store,
        embedding_provider=provider,
    )
    assert high_thresh.status == "no_relevant_results"
    assert high_thresh.evidence == []


def test_empty_collection_and_retrieval_errors(tmp_path: Path):
    empty_store = PolicyVectorStore(
        persist_directory=tmp_path / "empty_chroma",
        collection_name="empty_col",
        embedding_provider=MockEmbeddingProvider(dimension=128),
    )

    ret_empty = retrieve_policy_evidence("refund window", vector_store=empty_store)
    assert ret_empty.status == "empty_collection"
    assert ret_empty.evidence == []

    ana_empty = analyze_policy_query("refund window", vector_store=empty_store)
    assert ana_empty.status == "insufficient_evidence"
    assert ana_empty.insufficient_evidence is True
    assert ana_empty.requires_human_review is True
    assert ana_empty.can_auto_approve is False
    assert ana_empty.can_execute_refund is False
    assert ana_empty.policy_references == []

    # Embedding provider runtime failure -> retrieval_error without fallback to mock
    failing_store = MagicMock(spec=PolicyVectorStore)
    failing_store.collection_name = "broken_col"
    failing_store.get_stats.return_value = MagicMock(total_chunks=5)
    failing_store.search.side_effect = RuntimeError("HuggingFace model unavailable")

    ana_err = analyze_policy_query("refund window", vector_store=failing_store)
    assert ana_err.status == "retrieval_error"
    assert ana_err.insufficient_evidence is True
    assert ana_err.requires_human_review is True
    assert ana_err.can_auto_approve is False
    assert ana_err.can_execute_refund is False
    assert "RuntimeError" in (ana_err.manual_review_reason or "")


def test_grounded_analysis_citations_window_distinction_and_no_fabrication(tmp_path: Path):
    store, provider, chunks = _indexed_temp_store(tmp_path)
    chunk_by_id = {c.chunk_id: c for c in chunks}

    analysis = analyze_policy_query(
        "30 calendar days standard refund window and 7 calendar days damaged item delivery",
        top_k=5,
        min_similarity=0.25,
        vector_store=store,
        embedding_provider=provider,
    )

    assert analysis.status == "supported"
    assert analysis.insufficient_evidence is False
    assert analysis.requires_human_review is True
    assert analysis.can_auto_approve is False
    assert analysis.can_execute_refund is False
    assert 0.25 <= analysis.confidence <= 1.0
    assert len(analysis.policy_findings) >= 1
    assert len(analysis.policy_references) >= 1

    # Every finding and reference must trace strictly to real indexed chunks.
    for finding in analysis.policy_findings:
        assert finding.chunk_id in chunk_by_id
        source_chunk = chunk_by_id[finding.chunk_id]
        assert finding.policy_id == source_chunk.policy_id
        assert finding.source_filename == source_chunk.source_filename
        assert finding.section_title == source_chunk.section_title
        assert finding.quotation in source_chunk.content

    for ref in analysis.policy_references:
        source_chunk = chunk_by_id[ref.chunk_id]
        assert ref.policy_id == source_chunk.policy_id
        assert ref.version == (source_chunk.version or "")
        assert ref.source_filename == source_chunk.source_filename

    # Irrelevant query yields insufficient_evidence with zero invented references.
    unrelated = analyze_policy_query(
        "quantum rocket propulsion mars fuel",
        top_k=5,
        min_similarity=0.25,
        vector_store=store,
        embedding_provider=provider,
    )
    assert unrelated.status == "insufficient_evidence"
    assert unrelated.insufficient_evidence is True
    assert unrelated.requires_human_review is True
    assert unrelated.policy_findings == []
    assert unrelated.policy_references == []
    assert unrelated.can_auto_approve is False
    assert unrelated.can_execute_refund is False


def test_conflicting_policy_evidence_requires_manual_review(tmp_path: Path):
    persist_dir = tmp_path / "conflict_chroma"
    provider = MockEmbeddingProvider(dimension=128)

    c1 = PolicyChunk(
        chunk_id="CONFLICT_1",
        content="Custom personalized items are strictly non-refundable under standard rules.",
        source_filename="policy_a.md",
        policy_id="POL-CONF-001",
        version="1.0",
        effective_date="2026-01-01",
        document_title="Policy A",
        section_title="Custom Items",
        heading_hierarchy=["Policy A", "Custom Items"],
        chunk_index=0,
        section_chunk_index=0,
        char_count=73,
    )
    c2 = PolicyChunk(
        chunk_id="CONFLICT_2",
        content="Custom personalized items are eligible for full refund within 14 calendar days.",
        source_filename="policy_b.md",
        policy_id="POL-CONF-001",
        version="2.0",
        effective_date="2026-06-01",
        document_title="Policy B",
        section_title="Custom Items Updated",
        heading_hierarchy=["Policy B", "Custom Items Updated"],
        chunk_index=0,
        section_chunk_index=0,
        char_count=79,
    )

    index_policy_chunks(
        [c1, c2],
        persist_directory=persist_dir,
        collection_name="conflict_col",
        embedding_provider=provider,
    )

    result = analyze_policy_query(
        "Are custom personalized items eligible for refund?",
        top_k=5,
        min_similarity=0.1,
        persist_directory=persist_dir,
        collection_name="conflict_col",
        embedding_provider=provider,
    )

    assert result.status == "manual_review_required"
    assert result.requires_human_review is True
    assert result.can_auto_approve is False
    assert result.can_execute_refund is False
    conflict_types = {c.conflict_type for c in result.conflicts}
    assert "conflicting_policy_versions" in conflict_types
    assert "contradictory_policy_statements" in conflict_types


def test_missing_metadata_chunks_require_manual_review(tmp_path: Path):
    persist_dir = tmp_path / "missing_meta_chroma"
    provider = MockEmbeddingProvider(dimension=128)

    # Chunk missing policy_id and document_title
    bad_chunk = PolicyChunk(
        chunk_id="BAD_META_1",
        content="Refund requests require order verification and review.",
        source_filename="unknown_source.md",
        policy_id=None,
        version=None,
        effective_date=None,
        document_title=None,
        section_title="Verification",
        heading_hierarchy=["Verification"],
        chunk_index=0,
        section_chunk_index=0,
        char_count=54,
    )
    index_policy_chunks(
        [bad_chunk],
        persist_directory=persist_dir,
        collection_name="missing_meta_col",
        embedding_provider=provider,
    )

    result = analyze_policy_query(
        "refund requests order verification",
        top_k=3,
        min_similarity=0.1,
        persist_directory=persist_dir,
        collection_name="missing_meta_col",
        embedding_provider=provider,
    )

    assert result.status == "manual_review_required"
    assert result.insufficient_evidence is True
    assert result.requires_human_review is True
    assert result.policy_references == []
    assert any(c.conflict_type == "missing_source_metadata" for c in result.conflicts)


def test_sample_policy_documents_unchanged():
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    assert [d.policy_id for d in docs] == [
        "POL-DMG-003",
        "POL-GEN-001",
        "POL-EVD-004",
        "POL-RET-002",
    ]


def test_scoped_same_version_exclusion_coexists_while_genuine_conflicts_still_flagged(
    tmp_path: Path,
):
    """POL-RET-002 Section 2 + Section 4 do not false-conflict; cross-policy & direct contradictions still flag."""
    provider = MockEmbeddingProvider(dimension=128)

    # 1. POL-RET-002 Section 2 (standard baseline) + Section 4 (excluded categories) same policy & version
    ret_docs = [
        d for d in load_policy_documents(DEFAULT_POLICIES_DIR) if d.policy_id == "POL-RET-002"
    ]
    from src.rag.text_chunker import chunk_policy_documents

    ret_chunks = chunk_policy_documents(ret_docs, chunk_size=700, chunk_overlap=100)
    coexist_dir = tmp_path / "pol_ret_coexist"
    index_policy_chunks(
        ret_chunks,
        persist_directory=coexist_dir,
        collection_name="pol_ret_coexist_col",
        embedding_provider=provider,
    )
    res_coexist = analyze_policy_query(
        "Changed mind on gift card excluded from standard returns",
        top_k=5,
        min_similarity=0.1,
        persist_directory=coexist_dir,
        collection_name="pol_ret_coexist_col",
        embedding_provider=provider,
    )
    assert res_coexist.status == "supported"
    assert not any(c.conflict_type == "contradictory_policy_statements" for c in res_coexist.conflicts)
    assert any("gift cards" in e.content.lower() for e in res_coexist.supporting_evidence)
    assert res_coexist.can_auto_approve is False
    assert res_coexist.can_execute_refund is False

    # 2. Cross-policy contradiction (POL-A vs POL-B) still triggers contradictory_policy_statements
    cross_dir = tmp_path / "cross_policy_conflict"
    index_policy_chunks(
        [
            PolicyChunk(
                chunk_id="CROSS_1",
                content="Gift cards are excluded from standard returns under Policy A.",
                source_filename="pol_a.md",
                policy_id="POL-A-001",
                version="1.0",
                effective_date="2026-01-01",
                document_title="Policy A",
                section_title="Gift Card Exclusions",
                heading_hierarchy=["Policy A", "Gift Card Exclusions"],
                chunk_index=0,
                section_chunk_index=0,
                char_count=62,
            ),
            PolicyChunk(
                chunk_id="CROSS_2",
                content="Gift cards qualify for a full standard refund under Policy B.",
                source_filename="pol_b.md",
                policy_id="POL-B-001",
                version="1.0",
                effective_date="2026-01-01",
                document_title="Policy B",
                section_title="Standard Return Rules",
                heading_hierarchy=["Policy B", "Standard Return Rules"],
                chunk_index=0,
                section_chunk_index=0,
                char_count=61,
            ),
        ],
        persist_directory=cross_dir,
        collection_name="cross_conflict_col",
        embedding_provider=provider,
    )
    res_cross = analyze_policy_query(
        "gift cards standard returns refund",
        top_k=5,
        min_similarity=0.1,
        persist_directory=cross_dir,
        collection_name="cross_conflict_col",
        embedding_provider=provider,
    )
    assert res_cross.status == "manual_review_required"
    assert any(c.conflict_type == "contradictory_policy_statements" for c in res_cross.conflicts)

    # 3. Direct same-policy same-version contradiction (not standard-baseline vs carve-out) still flags
    direct_dir = tmp_path / "direct_same_ver_conflict"
    index_policy_chunks(
        [
            PolicyChunk(
                chunk_id="DIR_1",
                content="Opened electronics are strictly non-refundable regardless of condition.",
                source_filename="pol_c.md",
                policy_id="POL-C-001",
                version="1.0",
                effective_date="2026-01-01",
                document_title="Policy C",
                section_title="Electronics Rule One",
                heading_hierarchy=["Policy C", "Electronics Rule One"],
                chunk_index=0,
                section_chunk_index=0,
                char_count=71,
            ),
            PolicyChunk(
                chunk_id="DIR_2",
                content="Opened electronics are always refundable within 30 calendar days.",
                source_filename="pol_c.md",
                policy_id="POL-C-001",
                version="1.0",
                effective_date="2026-01-01",
                document_title="Policy C",
                section_title="Electronics Rule Two",
                heading_hierarchy=["Policy C", "Electronics Rule Two"],
                chunk_index=1,
                section_chunk_index=0,
                char_count=65,
            ),
        ],
        persist_directory=direct_dir,
        collection_name="direct_conflict_col",
        embedding_provider=provider,
    )
    res_direct = analyze_policy_query(
        "opened electronics refundable",
        top_k=5,
        min_similarity=0.1,
        persist_directory=direct_dir,
        collection_name="direct_conflict_col",
        embedding_provider=provider,
    )
    assert res_direct.status == "manual_review_required"
    assert any(c.conflict_type == "contradictory_policy_statements" for c in res_direct.conflicts)
