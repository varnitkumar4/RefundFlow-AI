from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from sqlalchemy.exc import SQLAlchemyError

from src.agents import (
    AGENT_STATE_KEYS,
    AgentContext,
    CustomerRefundSnapshot,
    DuplicateRefundAgent,
    PolicyRAGAgent,
    SubmittedEvidenceMetadata,
    aggregate_agent_results,
    collect_agent_results_from_state,
    run_duplicate_refund_agent,
    run_policy_rag_agent,
)
from src.agents import duplicate_refund_agent as dup_mod
from src.rag import (
    DEFAULT_POLICIES_DIR,
    MockEmbeddingProvider,
    PolicyChunk,
    PolicyVectorStore,
    chunk_policy_documents,
    index_policy_chunks,
    load_policy_documents,
)


def _indexed_store(tmp_path: Path) -> tuple[PolicyVectorStore, MockEmbeddingProvider, list[PolicyChunk]]:
    persist_dir = tmp_path / "chroma_agent_test"
    provider = MockEmbeddingProvider(dimension=128)
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    store = PolicyVectorStore(
        persist_directory=persist_dir,
        collection_name="agent_policy_col",
        embedding_provider=provider,
    )
    store.index_chunks(chunks)
    return store, provider, chunks


def test_policy_rag_agent_eligible_ineligible_and_window_distinction(tmp_path: Path):
    store, provider, chunks = _indexed_store(tmp_path)
    chunk_ids = {c.chunk_id for c in chunks}

    # 1. Explicitly supported eligible policy case (within 30-day standard window)
    eligible_ctx = AgentContext(
        order_id=101,
        transaction_id=201,
        refund_amount=Decimal("199.00"),
        payment_amount=Decimal("199.00"),
        refund_reason="Unused item standard return within 30 calendar days from delivery",
        submitted_evidence=SubmittedEvidenceMetadata(
            days_since_delivery=10,
            has_photos=True,
        ),
    )
    eligible_res = run_policy_rag_agent(
        eligible_ctx,
        vector_store=store,
        embedding_provider=provider,
        min_similarity=0.25,
    )
    assert eligible_res.status == "completed"
    assert eligible_res.policy_outcome == "eligible_per_policy"
    assert eligible_res.policy_compliant is True
    assert eligible_res.requires_human_review is True
    assert eligible_res.can_auto_approve is False
    assert eligible_res.can_execute_refund is False
    assert len(eligible_res.cited_policy_ids) >= 1
    assert all(cid in chunk_ids for cid in eligible_res.cited_chunk_ids)

    # 2. Explicitly unsupported / excluded category (gift card without seller error)
    excluded_ctx = AgentContext(
        order_id=102,
        transaction_id=202,
        refund_amount=Decimal("50.00"),
        refund_reason="Changed mind on gift card excluded from standard returns",
        submitted_evidence=SubmittedEvidenceMetadata(
            item_category="gift card",
            is_final_sale=True,
        ),
    )
    excluded_res = run_policy_rag_agent(
        excluded_ctx,
        vector_store=store,
        embedding_provider=provider,
        min_similarity=0.25,
    )
    assert excluded_res.status == "completed"
    assert excluded_res.policy_outcome == "ineligible_per_policy"
    assert excluded_res.policy_compliant is False
    assert "POL-RET-002" in excluded_res.cited_policy_ids
    assert excluded_res.can_auto_approve is False
    assert excluded_res.can_execute_refund is False

    # 3. 30-day standard vs 7-day damaged-item window distinction + missing photos -> manual review
    late_damage_ctx = AgentContext(
        order_id=103,
        transaction_id=203,
        refund_amount=Decimal("120.00"),
        refund_reason="30 calendar days standard refund policy vs 7 calendar days damaged item delivery",
        submitted_evidence=SubmittedEvidenceMetadata(
            days_since_delivery=15,
            days_since_issue_reported=12,
            has_photos=False,
        ),
    )
    late_damage_res = run_policy_rag_agent(
        late_damage_ctx,
        vector_store=store,
        embedding_provider=provider,
        min_similarity=0.2,
    )
    assert late_damage_res.status == "manual_review_required"
    assert late_damage_res.policy_outcome == "manual_review_required"
    assert late_damage_res.policy_compliant is None
    assert late_damage_res.preserves_window_distinction is True


def test_policy_rag_agent_insufficient_conflict_and_retrieval_failure(tmp_path: Path):
    # 1. Insufficient evidence on empty collection
    empty_store = PolicyVectorStore(
        persist_directory=tmp_path / "empty_agent_chroma",
        collection_name="empty_agent_col",
        embedding_provider=MockEmbeddingProvider(dimension=128),
    )
    ctx = AgentContext(
        order_id=1,
        transaction_id=2,
        refund_amount=Decimal("100.00"),
        refund_reason="Item did not fit",
    )
    empty_res = run_policy_rag_agent(ctx, vector_store=empty_store)
    assert empty_res.status == "insufficient_evidence"
    assert empty_res.policy_outcome == "insufficient_evidence"
    assert empty_res.policy_compliant is None
    assert empty_res.requires_human_review is True
    assert empty_res.can_auto_approve is False
    assert empty_res.can_execute_refund is False

    # 2. Conflicting policy evidence -> manual_review_required
    conflict_dir = tmp_path / "conflict_agent_chroma"
    provider = MockEmbeddingProvider(dimension=128)
    index_policy_chunks(
        [
            PolicyChunk(
                chunk_id="C_1",
                content="Custom personalized items are strictly non-refundable under standard policy.",
                source_filename="a.md",
                policy_id="POL-X-1",
                version="1.0",
                effective_date="2026-01-01",
                document_title="A",
                section_title="Custom",
                heading_hierarchy=["A", "Custom"],
                chunk_index=0,
                section_chunk_index=0,
                char_count=75,
            ),
            PolicyChunk(
                chunk_id="C_2",
                content="Custom personalized items are eligible for full refund within 14 calendar days.",
                source_filename="b.md",
                policy_id="POL-X-1",
                version="2.0",
                effective_date="2026-06-01",
                document_title="B",
                section_title="Custom Updated",
                heading_hierarchy=["B", "Custom Updated"],
                chunk_index=0,
                section_chunk_index=0,
                char_count=79,
            ),
        ],
        persist_directory=conflict_dir,
        collection_name="conflict_agent_col",
        embedding_provider=provider,
    )
    conflict_ctx = AgentContext(
        order_id=1,
        transaction_id=2,
        refund_amount=Decimal("100.00"),
        refund_reason="Custom personalized items refund",
    )
    conflict_res = run_policy_rag_agent(
        conflict_ctx,
        persist_directory=conflict_dir,
        collection_name="conflict_agent_col",
        embedding_provider=provider,
        min_similarity=0.1,
    )
    assert conflict_res.status == "manual_review_required"
    assert conflict_res.policy_outcome == "manual_review_required"
    assert conflict_res.policy_compliant is None

    # 3. Retrieval failure -> unavailable + error info
    broken_store = MagicMock(spec=PolicyVectorStore)
    broken_store.collection_name = "broken"
    broken_store.get_stats.return_value = SimpleNamespace(total_chunks=3)
    broken_store.search.side_effect = RuntimeError("ChromaDB unavailable")
    err_res = run_policy_rag_agent(ctx, vector_store=broken_store)
    assert err_res.status == "unavailable"
    assert err_res.policy_outcome == "retrieval_error"
    assert err_res.error is not None
    assert err_res.requires_human_review is True
    assert err_res.can_auto_approve is False
    assert err_res.can_execute_refund is False


def test_duplicate_agent_unit_missing_history_partial_balance_and_db_error(monkeypatch):
    fake_session = MagicMock()
    factory = lambda: fake_session

    # 1. Missing transaction & missing payment_amount -> insufficient_evidence
    monkeypatch.setattr(dup_mod, "get_order_by_id", lambda *_args: None)
    monkeypatch.setattr(dup_mod, "get_payment_by_id", lambda *_args: None)
    monkeypatch.setattr(dup_mod, "get_refunds_by_order_id", lambda *_args: [])
    fake_session.query.return_value.filter.return_value.first.return_value = None

    missing_ctx = AgentContext(
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("100.00"),
        refund_reason="Damaged item",
    )
    missing_res = run_duplicate_refund_agent(missing_ctx, session_factory=factory)
    assert missing_res.status == "insufficient_evidence"
    assert missing_res.duplicate_type == "unknown"
    assert missing_res.remaining_refundable_amount is None
    assert missing_res.requires_human_review is True
    fake_session.close.assert_called()
    fake_session.commit.assert_not_called()

    # 2. Payment exists, requested amount exceeds payment_amount -> amount_exceeds_remaining
    fake_session.reset_mock()
    monkeypatch.setattr(
        dup_mod,
        "get_order_by_id",
        lambda *_args: SimpleNamespace(order_id=10, customer_id=5),
    )
    monkeypatch.setattr(
        dup_mod,
        "get_payment_by_id",
        lambda *_args: SimpleNamespace(
            transaction_id=20,
            order_id=10,
            payment_amount=Decimal("300.00"),
        ),
    )
    monkeypatch.setattr(dup_mod, "get_orders_by_customer_id", lambda *_args: [])
    exceed_ctx = AgentContext(
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("350.00"),
        refund_reason="Over-refund request",
    )
    exceed_res = run_duplicate_refund_agent(exceed_ctx, session_factory=factory)
    assert exceed_res.is_duplicate is True
    assert exceed_res.duplicate_type == "amount_exceeds_remaining"
    assert exceed_res.remaining_refundable_amount == Decimal("300.00")

    # 3. Database error -> safe failed result AND reliable session cleanup
    fake_session.reset_mock()

    def _boom(*_args):
        raise SQLAlchemyError("db connection lost")

    monkeypatch.setattr(dup_mod, "get_order_by_id", _boom)
    err_res = run_duplicate_refund_agent(exceed_ctx, session_factory=factory)
    assert err_res.status == "failed"
    assert err_res.duplicate_type == "unknown"
    assert err_res.error is not None
    assert err_res.requires_human_review is True
    assert err_res.can_auto_approve is False
    assert err_res.can_execute_refund is False
    fake_session.rollback.assert_called()
    fake_session.close.assert_called()


def test_agents_integrate_with_base_and_aggregator(tmp_path: Path, monkeypatch):
    store, provider, _ = _indexed_store(tmp_path)
    fake_session = MagicMock()
    monkeypatch.setattr(
        dup_mod,
        "get_order_by_id",
        lambda *_args: SimpleNamespace(order_id=10, customer_id=5),
    )
    monkeypatch.setattr(
        dup_mod,
        "get_payment_by_id",
        lambda *_args: SimpleNamespace(
            transaction_id=20,
            order_id=10,
            payment_amount=Decimal("500.00"),
        ),
    )
    monkeypatch.setattr(dup_mod, "get_refunds_by_order_id", lambda *_args: [])
    monkeypatch.setattr(dup_mod, "get_orders_by_customer_id", lambda *_args: [])

    ctx = AgentContext(
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("200.00"),
        refund_reason="Unused item standard return within 30 calendar days from delivery",
        customer_history=CustomerRefundSnapshot(total_orders=1, total_refunds=0),
        submitted_evidence=SubmittedEvidenceMetadata(days_since_delivery=5),
    )

    policy_agent = PolicyRAGAgent(vector_store=store, embedding_provider=provider)
    dup_agent = DuplicateRefundAgent(session_factory=lambda: fake_session)

    state = {
        policy_agent.state_key: policy_agent.run(ctx),
        dup_agent.state_key: dup_agent.run(ctx),
        AGENT_STATE_KEYS["fraud_detection"]: None,
        AGENT_STATE_KEYS["sentiment_analysis"]: None,
        AGENT_STATE_KEYS["evidence_verification"]: None,
    }
    collected = collect_agent_results_from_state(state)
    agg = aggregate_agent_results(collected)

    assert agg.present_agent_count == 2
    assert agg.missing_agents == [
        "fraud_detection",
        "sentiment_analysis",
        "evidence_verification",
    ]
    assert agg.incomplete_analysis is True
    assert agg.can_auto_approve is False
    assert agg.can_execute_refund is False


def test_meaningless_and_irrelevant_refund_queries_never_become_eligible(tmp_path: Path):
    """Regression test for Bug 2 & claim hardening: isolated temp HF store (never empty)."""
    from src.agents import build_policy_query
    from src.agents.policy_rag_agent import _is_damage_or_seller_claim
    from src.rag import (
        DEFAULT_POLICIES_DIR,
        HuggingFaceEmbeddingProvider,
        chunk_policy_documents,
        index_policy_chunks,
        load_policy_documents,
    )

    hf_provider = HuggingFaceEmbeddingProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        local_files_only=True,
    )
    try:
        assert hf_provider.dimension == 384
    except RuntimeError as exc:
        pytest.skip(f"Local Hugging Face model unavailable offline: {exc}")

    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    hf_dir = tmp_path / "hf_unit_chroma"
    index_policy_chunks(
        chunks,
        persist_directory=hf_dir,
        collection_name="hf_unit_policies",
        embedding_provider=hf_provider,
    )
    hf_store = PolicyVectorStore(
        persist_directory=hf_dir,
        collection_name="hf_unit_policies",
        embedding_provider=hf_provider,
    )
    assert hf_store.get_stats().total_chunks == 31

    # 1. Word-boundary & compound negation safety for _is_damage_or_seller_claim()
    for non_damage_reason in (
        "Returning undamaged item in unopened box",
        "Item arrived with no damage, changed mind",
        "Item is not damaged, just ordered wrong size by mistake",
        "Item is not damaged or defective, simply unwanted",
        "Delivered without any damage, requesting standard return",
    ):
        assert (
            _is_damage_or_seller_claim(
                AgentContext(
                    order_id=9,
                    transaction_id=19,
                    refund_amount=Decimal("25.00"),
                    refund_reason=non_damage_reason,
                )
            )
            is False
        ), f"Should NOT classify as damage claim: {non_damage_reason}"

    for valid_damage_reason in (
        "Wrong item shipped due to seller error",
        "Damaged ceramic bowl arrived cracked inside crushed box",
        "Outer carton not damaged, but lamp inside arrived broken",
        "Product is defective and will not power on",
    ):
        assert (
            _is_damage_or_seller_claim(
                AgentContext(
                    order_id=9,
                    transaction_id=19,
                    refund_amount=Decimal("25.00"),
                    refund_reason=valid_damage_reason,
                )
            )
            is True
        ), f"Should classify as damage/seller claim: {valid_damage_reason}"

    # Legitimate damage claim with photos still succeeds grounded in POL-DMG-003 (and requires HITL)
    legit_dmg = run_policy_rag_agent(
        AgentContext(
            order_id=9,
            transaction_id=19,
            refund_amount=Decimal("25.00"),
            refund_reason="Damaged ceramic lamp arrived cracked inside crushed shipping box",
            submitted_evidence=SubmittedEvidenceMetadata(
                has_photos=True,
                photo_descriptions=("cracked ceramic lamp base inside crushed box",),
                has_packaging_evidence=True,
                days_since_delivery=2,
                days_since_issue_reported=1,
                evidence_matches_order=True,
            ),
        ),
        vector_store=hf_store,
    )
    assert legit_dmg.status == "completed"
    assert legit_dmg.policy_outcome == "eligible_per_policy"
    assert "POL-DMG-003" in legit_dmg.cited_policy_ids
    assert legit_dmg.requires_human_review is True
    assert legit_dmg.can_auto_approve is False
    assert legit_dmg.can_execute_refund is False

    # 2. build_policy_query must not inject synthetic "refund reason:" / "refund amount:" boilerplate
    gibberish_ctx = AgentContext(
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("25.00"),
        refund_reason="zxqplm blargle flibbertigibbet quantum",
    )
    built = build_policy_query(gibberish_ctx)
    assert "refund reason:" not in built.lower()
    assert "refund amount:" not in built.lower()

    # 3. Gibberish, off-domain, damaged+gibberish, and stopword-padded vague claims NEVER become eligible
    bad_contexts = [
        gibberish_ctx,
        AgentContext(
            order_id=11,
            transaction_id=21,
            refund_amount=Decimal("25.00"),
            refund_reason="How to bake chocolate chip cookies at home",
        ),
        AgentContext(
            order_id=12,
            transaction_id=22,
            refund_amount=Decimal("25.00"),
            refund_reason="zxqplm blargle flibbertigibbet quantum",
            submitted_evidence=SubmittedEvidenceMetadata(
                days_since_delivery=5,
                has_packaging_evidence=True,
                evidence_matches_order=True,
            ),
        ),
        AgentContext(
            order_id=13,
            transaction_id=23,
            refund_amount=Decimal("25.00"),
            refund_reason="refund item",
            submitted_evidence=SubmittedEvidenceMetadata(days_since_delivery=5),
        ),
        AgentContext(
            order_id=14,
            transaction_id=24,
            refund_amount=Decimal("25.00"),
            refund_reason="damaged asdfg qwert",
            submitted_evidence=SubmittedEvidenceMetadata(
                has_photos=True,
                photo_descriptions=("blurred photo",),
                days_since_delivery=2,
                days_since_issue_reported=1,
            ),
        ),
        AgentContext(
            order_id=15,
            transaction_id=25,
            refund_amount=Decimal("25.00"),
            refund_reason="I want refund on it",
            submitted_evidence=SubmittedEvidenceMetadata(days_since_delivery=5),
        ),
    ]
    for bad_ctx in bad_contexts:
        res = run_policy_rag_agent(bad_ctx, vector_store=hf_store)
        assert res.policy_outcome != "eligible_per_policy"
        assert res.policy_compliant is None
        assert res.status == "insufficient_evidence"
        assert res.requires_human_review is True
        assert res.can_auto_approve is False
        assert res.can_execute_refund is False
