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
