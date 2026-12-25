from decimal import Decimal
from pathlib import Path
import threading
from unittest.mock import MagicMock

from sqlalchemy.exc import SQLAlchemyError

from src.agents import (
    AGENT_STATE_KEYS,
    REQUIRED_AGENT_NAMES,
    AgentContext,
    AgentErrorInfo,
    AgentName,
    BaseAgentResult,
    BaseRefundAgent,
    CustomerRefundSnapshot,
    DuplicateAgentResult,
    EvidenceAgentResult,
    FraudAgentResult,
    FraudDetectionAgent,
    PolicyAgentResult,
    PolicyRAGAgent,
    SentimentAgentResult,
    SubmittedEvidenceMetadata,
)
from src.graph import (
    AGGREGATE_NODE_NAME,
    PARALLEL_AGENT_NODE_NAMES,
    ParallelAgentExecutionResult,
    aggregate_analysis_node,
    build_agent_graph,
    build_eligibility_kwargs,
    create_initial_graph_state,
    map_aggregated_analysis_to_eligibility_inputs,
    run_parallel_agent_analysis,
)
from src.rag import MockEmbeddingProvider, PolicyVectorStore
from src.services.order_verification import OrderVerificationResult
from src.services.payment_verification import PaymentVerificationResult


def _sample_context() -> AgentContext:
    return AgentContext(
        refund_id=11,
        customer_id=22,
        order_id=33,
        transaction_id=44,
        refund_amount=Decimal("75.00"),
        payment_amount=Decimal("75.00"),
        refund_reason="Unused item standard return within 30 calendar days from delivery",
        customer_message="Hello, I would like to return this item please.",
        customer_history=CustomerRefundSnapshot(total_orders=4, total_refunds=0),
        order_verification=OrderVerificationResult(
            is_verified=True,
            message="ok",
            order_id=33,
            customer_id=22,
            total_amount=Decimal("75.00"),
        ),
        payment_verification=PaymentVerificationResult(
            is_verified=True,
            message="ok",
            transaction_id=44,
            order_id=33,
            payment_amount=Decimal("75.00"),
            payment_status="completed",
        ),
        submitted_evidence=SubmittedEvidenceMetadata(
            has_packaging_evidence=True,
            days_since_delivery=8,
            evidence_matches_order=True,
        ),
    )


def _ok_result(agent_name: AgentName) -> BaseAgentResult:
    if agent_name == "policy_rag":
        return PolicyAgentResult(
            agent_name="policy_rag",
            status="completed",
            policy_outcome="eligible_per_policy",
            policy_compliant=True,
            cited_policy_ids=["POL-GEN-001"],
            cited_chunk_ids=["POL-GEN-001_c001_test"],
            reasoning="Eligible under standard policy.",
            confidence=0.9,
        )
    if agent_name == "fraud_detection":
        return FraudAgentResult(
            agent_name="fraud_detection",
            status="completed",
            risk_level="low",
            risk_score=0.05,
            recommended_route="standard_human_review",
            reasoning="Low fraud risk.",
            confidence=0.9,
        )
    if agent_name == "sentiment_analysis":
        return SentimentAgentResult(
            agent_name="sentiment_analysis",
            status="completed",
            sentiment="neutral",
            urgency="normal",
            escalation_recommended=False,
            communication_priority="standard",
            reasoning="Neutral tone.",
            confidence=0.85,
        )
    if agent_name == "duplicate_refund":
        return DuplicateAgentResult(
            agent_name="duplicate_refund",
            status="completed",
            is_duplicate=False,
            duplicate_type="none",
            remaining_refundable_amount=Decimal("75.00"),
            reasoning="No duplicate found.",
            confidence=1.0,
            requires_human_review=False,
        )
    return EvidenceAgentResult(
        agent_name="evidence_verification",
        status="completed",
        evidence_status="sufficient",
        evidence_relevant=True,
        recommended_action="proceed_to_review",
        reasoning="Evidence metadata sufficient.",
        confidence=0.9,
    )


# ---------------------------------------------------------------------------
# 1–5. Graph Structure Tests
# ---------------------------------------------------------------------------


def test_graph_compiles_with_parallel_siblings_and_disjoint_keys():
    agents = {name: (lambda ctx, n=name: _ok_result(n)) for name in REQUIRED_AGENT_NAMES}
    compiled = build_agent_graph(
        policy_agent=agents["policy_rag"],
        fraud_agent=agents["fraud_detection"],
        sentiment_agent=agents["sentiment_analysis"],
        duplicate_agent=agents["duplicate_refund"],
        evidence_agent=agents["evidence_verification"],
    )

    drawable = compiled.get_graph()
    node_names = set(drawable.nodes.keys())
    for parallel_node in PARALLEL_AGENT_NODE_NAMES:
        assert parallel_node in node_names
    assert AGGREGATE_NODE_NAME in node_names

    edges = {(e.source, e.target) for e in drawable.edges}
    for parallel_node in PARALLEL_AGENT_NODE_NAMES:
        assert ("__start__", parallel_node) in edges
        assert (parallel_node, AGGREGATE_NODE_NAME) in edges
    assert (AGGREGATE_NODE_NAME, "__end__") in edges

    # Verify single-node outputs only write to their own disjoint key (plus reducers)
    state = create_initial_graph_state(_sample_context())
    seen_result_keys: set[str] = set()
    for node_name, agent_name in zip(
        PARALLEL_AGENT_NODE_NAMES,
        ("policy_rag", "fraud_detection", "sentiment_analysis", "duplicate_refund", "evidence_verification"),
    ):
        node_fn = compiled.builder.nodes[node_name].runnable
        out = node_fn.invoke(state)
        result_keys = [k for k in out.keys() if k in AGENT_STATE_KEYS.values()]
        assert result_keys == [AGENT_STATE_KEYS[agent_name]]
        assert AGENT_STATE_KEYS[agent_name] not in seen_result_keys
        seen_result_keys.add(AGENT_STATE_KEYS[agent_name])


# ---------------------------------------------------------------------------
# 6–9. True Parallel Execution Tests (Synchronization Barrier Proof)
# ---------------------------------------------------------------------------


def test_parallel_execution_verified_with_synchronization_barrier():
    barrier = threading.Barrier(5, timeout=3.0)
    thread_map: dict[AgentName, str] = {}
    lock = threading.Lock()

    class _BarrierAgent(BaseRefundAgent):
        def __init__(self, name: AgentName) -> None:
            self.agent_name = name

        def _execute(self, context: AgentContext) -> BaseAgentResult:
            # Would raise BrokenBarrierError after 3.0s if LangGraph ran sequentially!
            barrier.wait()
            with lock:
                thread_map[self.agent_name] = threading.current_thread().name
            return _ok_result(self.agent_name)

    res = run_parallel_agent_analysis(
        _sample_context(),
        policy_agent=_BarrierAgent("policy_rag"),
        fraud_agent=_BarrierAgent("fraud_detection"),
        sentiment_agent=_BarrierAgent("sentiment_analysis"),
        duplicate_agent=_BarrierAgent("duplicate_refund"),
        evidence_agent=_BarrierAgent("evidence_verification"),
    )

    assert isinstance(res, ParallelAgentExecutionResult)
    assert set(thread_map.keys()) == set(REQUIRED_AGENT_NAMES)
    assert len(set(thread_map.values())) >= 2  # Distinct worker threads used concurrently
    assert res.executed_nodes[-1] == AGGREGATE_NODE_NAME
    assert set(res.executed_nodes[:5]) == set(PARALLEL_AGENT_NODE_NAMES)
    assert res.aggregated_analysis.total_expected_agents == 5
    assert res.aggregated_analysis.present_agent_count == 5
    assert res.aggregated_analysis.successful_agent_count == 5
    assert res.aggregated_analysis.incomplete_analysis is False
    assert res.aggregated_analysis.overall_status == "complete"
    for name, state_key in AGENT_STATE_KEYS.items():
        assert res.state[state_key] is not None
        assert res.state[state_key].agent_name == name
        assert res.agent_results[name].agent_name == name
    assert res.can_auto_approve is False
    assert res.can_execute_refund is False


# ---------------------------------------------------------------------------
# 10–15. Failure Isolation, Missing Results, Insufficient Evidence & Graph Faults
# ---------------------------------------------------------------------------


def test_single_and_multiple_agent_failures_isolated_and_siblings_preserved():
    def _boom(_ctx: AgentContext) -> BaseAgentResult:
        raise RuntimeError("Simulated node crash")

    # One failure: other four preserved
    one_fail = run_parallel_agent_analysis(
        _sample_context(),
        policy_agent=lambda ctx: _ok_result("policy_rag"),
        fraud_agent=_boom,
        sentiment_agent=lambda ctx: _ok_result("sentiment_analysis"),
        duplicate_agent=lambda ctx: _ok_result("duplicate_refund"),
        evidence_agent=lambda ctx: _ok_result("evidence_verification"),
    )
    assert one_fail.aggregated_analysis.failed_agents == ["fraud_detection"]
    assert one_fail.aggregated_analysis.successful_agent_count == 4
    assert one_fail.aggregated_analysis.incomplete_analysis is True
    assert one_fail.aggregated_analysis.overall_status == "incomplete_manual_review_required"
    assert one_fail.state[AGENT_STATE_KEYS["fraud_detection"]].status == "failed"
    assert one_fail.state[AGENT_STATE_KEYS["policy_rag"]].status == "completed"
    assert one_fail.eligibility_recommendation.policy_compliant is None
    assert one_fail.requires_human_review is True
    assert len(one_fail.graph_errors) == 1
    assert one_fail.graph_errors[0].agent_name == "fraud_detection"

    # Multiple failures: remaining results preserved
    multi_fail = run_parallel_agent_analysis(
        _sample_context(),
        policy_agent=_boom,
        fraud_agent=lambda ctx: _ok_result("fraud_detection"),
        sentiment_agent=lambda ctx: _ok_result("sentiment_analysis"),
        duplicate_agent=_boom,
        evidence_agent=lambda ctx: _ok_result("evidence_verification"),
    )
    assert set(multi_fail.aggregated_analysis.failed_agents) == {
        "policy_rag",
        "duplicate_refund",
    }
    assert multi_fail.aggregated_analysis.successful_agent_count == 3
    assert multi_fail.aggregated_analysis.incomplete_analysis is True
    assert multi_fail.eligibility_recommendation.policy_compliant is None
    assert multi_fail.can_auto_approve is False
    assert multi_fail.can_execute_refund is False


def test_missing_agent_result_and_insufficient_policy_and_failed_fraud_db(tmp_path: Path):
    # 1. Missing agent result passed into aggregate_analysis_node
    partial_state = create_initial_graph_state(_sample_context())
    partial_state["fraud_result"] = _ok_result("fraud_detection")  # type: ignore[typeddict-item]
    agg_out = aggregate_analysis_node(partial_state)
    agg = agg_out["aggregated_analysis"]
    rec = agg_out["eligibility_recommendation"]
    assert agg.incomplete_analysis is True
    assert agg.overall_status == "incomplete_manual_review_required"
    assert len(agg.missing_agents) == 4
    assert rec.policy_compliant is None
    assert rec.requires_human_review is True

    # 2. Insufficient policy evidence (empty Chroma collection) + failed Fraud DB lookup
    empty_store = PolicyVectorStore(
        persist_directory=tmp_path / "empty_graph_chroma",
        collection_name="empty_graph_col",
        embedding_provider=MockEmbeddingProvider(dimension=128),
    )
    failing_session = MagicMock()
    failing_session.query.side_effect = SQLAlchemyError("db timeout")

    ctx_no_snapshot = AgentContext(
        order_id=50,
        transaction_id=60,
        refund_amount=Decimal("40.00"),
        refund_reason="Item did not fit properly",
    )
    res = run_parallel_agent_analysis(
        ctx_no_snapshot,
        policy_agent=PolicyRAGAgent(vector_store=empty_store),
        fraud_agent=FraudDetectionAgent(session_factory=lambda: failing_session),
        sentiment_agent=lambda ctx: _ok_result("sentiment_analysis"),
        duplicate_agent=lambda ctx: _ok_result("duplicate_refund"),
        evidence_agent=lambda ctx: _ok_result("evidence_verification"),
    )
    assert res.agent_results["policy_rag"].status == "insufficient_evidence"
    assert res.agent_results["fraud_detection"].status == "failed"
    assert res.aggregated_analysis.incomplete_analysis is True
    assert res.eligibility_recommendation.policy_compliant is None
    assert res.eligibility_recommendation.requires_human_review is True
    assert res.can_auto_approve is False
    assert res.can_execute_refund is False


def test_graph_level_exception_handled_safely():
    broken_graph = MagicMock()
    broken_graph.invoke.side_effect = RuntimeError("LangGraph runtime failure")

    res = run_parallel_agent_analysis(
        _sample_context(),
        compiled_graph=broken_graph,
    )
    assert res.aggregated_analysis.incomplete_analysis is True
    assert res.aggregated_analysis.overall_status == "incomplete_manual_review_required"
    assert len(res.aggregated_analysis.missing_agents) == 5
    assert res.eligibility_recommendation.policy_compliant is None
    assert len(res.graph_errors) == 1
    assert res.graph_errors[0].node_name == "agent_graph"
    assert res.requires_human_review is True
    assert res.can_auto_approve is False
    assert res.can_execute_refund is False


# ---------------------------------------------------------------------------
# 16–20. Safety, Immutability, & Eligibility Integration Boundary Tests
# ---------------------------------------------------------------------------


def test_eligibility_boundary_rules_and_safety_invariants():
    ctx = _sample_context()

    # Case A: All clean + policy eligible -> policy_compliant=True, still requires human review!
    clean_res = run_parallel_agent_analysis(
        ctx,
        policy_agent=lambda c: _ok_result("policy_rag"),
        fraud_agent=lambda c: _ok_result("fraud_detection"),
        sentiment_agent=lambda c: SentimentAgentResult(
            agent_name="sentiment_analysis",
            status="completed",
            sentiment="angry",
            urgency="critical",
            escalation_recommended=True,
            escalation_indicators=["legal_threat"],
            communication_priority="urgent",
            reasoning="Angry with legal threat; must not alter eligibility.",
            confidence=0.9,
        ),
        duplicate_agent=lambda c: _ok_result("duplicate_refund"),
        evidence_agent=lambda c: _ok_result("evidence_verification"),
    )
    rec = clean_res.eligibility_recommendation
    assert rec.policy_compliant is True
    assert rec.sentiment == "angry"
    assert rec.escalation_recommended is True
    assert rec.sentiment_determines_eligibility is False
    assert rec.requires_human_review is True
    assert rec.can_auto_approve is False
    assert rec.can_execute_refund is False

    kwargs = build_eligibility_kwargs(ctx, rec)
    assert kwargs["order_id"] == ctx.order_id
    assert kwargs["transaction_id"] == ctx.transaction_id
    assert kwargs["refund_amount"] == ctx.refund_amount
    assert kwargs["policy_compliant"] is True

    # Case B: Missing evidence must NOT auto-reject (policy_compliant=None, not False)
    missing_ev_res = run_parallel_agent_analysis(
        ctx,
        policy_agent=lambda c: _ok_result("policy_rag"),
        fraud_agent=lambda c: _ok_result("fraud_detection"),
        sentiment_agent=lambda c: _ok_result("sentiment_analysis"),
        duplicate_agent=lambda c: _ok_result("duplicate_refund"),
        evidence_agent=lambda c: EvidenceAgentResult(
            agent_name="evidence_verification",
            status="manual_review_required",
            evidence_status="missing_evidence",
            missing_items=["product_photographs"],
            recommended_action="request_customer_evidence",
            reasoning="Photos missing; request evidence instead of auto-rejecting.",
            confidence=0.85,
        ),
    )
    assert missing_ev_res.eligibility_recommendation.policy_compliant is None
    assert missing_ev_res.eligibility_recommendation.evidence_recommended_action == "request_customer_evidence"
    assert missing_ev_res.eligibility_recommendation.requires_human_review is True

    # Case C: High fraud risk + duplicate signal prevent policy_compliant=True and surface review signals
    risky_res = run_parallel_agent_analysis(
        ctx,
        policy_agent=lambda c: _ok_result("policy_rag"),
        fraud_agent=lambda c: FraudAgentResult(
            agent_name="fraud_detection",
            status="manual_review_required",
            risk_level="high",
            risk_score=0.85,
            risk_signals=["frequent_refund_requests"],
            recommended_route="senior_fraud_review",
            reasoning="High fraud risk.",
            confidence=0.9,
        ),
        sentiment_agent=lambda c: _ok_result("sentiment_analysis"),
        duplicate_agent=lambda c: DuplicateAgentResult(
            agent_name="duplicate_refund",
            status="manual_review_required",
            is_duplicate=True,
            duplicate_type="active_refund_exists",
            conflicting_refund_ids=[999],
            risk_signals=["active_refund_exists"],
            reasoning="Active duplicate exists.",
            confidence=1.0,
        ),
        evidence_agent=lambda c: _ok_result("evidence_verification"),
    )
    assert risky_res.eligibility_recommendation.policy_compliant is None
    assert risky_res.eligibility_recommendation.fraud_risk_level == "high"
    assert risky_res.eligibility_recommendation.duplicate_detected is True
    assert risky_res.eligibility_recommendation.duplicate_type == "active_refund_exists"
    assert "frequent_refund_requests" in risky_res.eligibility_recommendation.risk_signals
    assert "session" not in set(create_initial_graph_state(ctx).keys())


def test_shared_vector_store_init_failure_fails_closed_without_parallel_reinit(monkeypatch):
    """If shared PolicyVectorStore init fails, parallel RAG agents must NOT independently init ChromaDB."""
    import src.graph.agent_graph as agent_graph_mod
    import src.rag.policy_retriever as retriever_mod

    shared_init_calls = 0
    retriever_fallback_calls = 0

    def _failing_shared_store(*_args, **_kwargs):
        nonlocal shared_init_calls
        shared_init_calls += 1
        raise RuntimeError("Simulated RustBindingsAPI / ChromaDB shared init failure")

    def _forbid_retriever_store(*_args, **_kwargs):
        nonlocal retriever_fallback_calls
        retriever_fallback_calls += 1
        raise AssertionError("Parallel RAG agent attempted independent PolicyVectorStore initialization!")

    monkeypatch.setattr(agent_graph_mod, "PolicyVectorStore", _failing_shared_store)
    monkeypatch.setattr(retriever_mod, "PolicyVectorStore", _forbid_retriever_store)

    res = run_parallel_agent_analysis(
        _sample_context(),
        fraud_agent=lambda c: _ok_result("fraud_detection"),
        sentiment_agent=lambda c: _ok_result("sentiment_analysis"),
        duplicate_agent=lambda c: _ok_result("duplicate_refund"),
    )

    assert shared_init_calls == 1
    assert retriever_fallback_calls == 0

    policy_res = res.agent_results["policy_rag"]
    evidence_res = res.agent_results["evidence_verification"]
    assert policy_res.status == "unavailable"
    assert policy_res.policy_outcome == "retrieval_error"
    assert policy_res.policy_compliant is None
    assert policy_res.error is not None
    assert policy_res.error.error_type == "PolicyRetrievalError"
    assert policy_res.requires_human_review is True
    assert policy_res.can_auto_approve is False
    assert policy_res.can_execute_refund is False

    assert evidence_res.status == "unavailable"
    assert evidence_res.evidence_status == "unknown"
    assert evidence_res.recommended_action == "manual_review_required"
    assert evidence_res.error is not None
    assert evidence_res.error.error_type == "PolicyRetrievalError"
    assert evidence_res.requires_human_review is True
    assert evidence_res.can_auto_approve is False
    assert evidence_res.can_execute_refund is False

    # Sibling non-RAG agents remain isolated and complete normally
    assert res.agent_results["fraud_detection"].status == "completed"
    assert res.agent_results["sentiment_analysis"].status == "completed"
    assert res.agent_results["duplicate_refund"].status == "completed"
    assert res.aggregated_analysis.successful_agent_count == 3
    assert set(res.aggregated_analysis.failed_agents) == {
        "policy_rag",
        "evidence_verification",
    }
    assert {err.agent_name for err in res.graph_errors} == {
        "policy_rag",
        "evidence_verification",
    }
    assert res.aggregated_analysis.incomplete_analysis is True
    assert res.aggregated_analysis.overall_status == "incomplete_manual_review_required"
    assert res.eligibility_recommendation.policy_compliant is None
    assert res.eligibility_recommendation.requires_human_review is True
    assert res.requires_human_review is True
    assert res.can_auto_approve is False
    assert res.can_execute_refund is False
