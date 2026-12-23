from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

from langgraph.checkpoint.memory import MemorySaver

from src.agents import (
    AGENT_STATE_KEYS,
    REQUIRED_AGENT_NAMES,
    AgentContext,
    AgentName,
    BaseAgentResult,
    CustomerRefundSnapshot,
    DuplicateAgentResult,
    EvidenceAgentResult,
    FraudAgentResult,
    PolicyAgentResult,
    PolicyRAGAgent,
    SentimentAgentResult,
    SubmittedEvidenceMetadata,
)
from src.graph import (
    WORKFLOW_PARALLEL_SUBGRAPH_NAME,
    RefundWorkflowRequest,
    RefundWorkflowResult,
    build_refund_workflow,
    create_initial_workflow_state,
    run_refund_workflow,
    workflow_result_from_state,
)
from src.rag import MockEmbeddingProvider, PolicyVectorStore
from src.services.order_verification import OrderVerificationResult
from src.services.payment_verification import (
    OrderPaymentVerificationResult,
    PaymentVerificationResult,
)


def _valid_payload(**overrides) -> dict:
    base = {
        "order_id": 101,
        "transaction_id": 201,
        "refund_amount": Decimal("50.00"),
        "refund_reason": "Damaged ceramic bowl arrived cracked inside box",
        "customer_id": 301,
        "idempotency_key": "idem-unit-101",
        "customer_message": "Hello, please help review this return.",
        "submitted_evidence": SubmittedEvidenceMetadata(
            has_photos=True,
            photo_descriptions=("cracked ceramic bowl",),
            has_packaging_evidence=True,
            days_since_delivery=3,
            days_since_issue_reported=2,
            evidence_matches_order=True,
        ),
    }
    base.update(overrides)
    return base


def _ok_verification(
    is_verified: bool = True,
    failure_code: str | None = None,
    message: str = "Order and payment verified",
) -> OrderPaymentVerificationResult:
    return OrderPaymentVerificationResult(
        is_verified=is_verified,
        failure_code=failure_code,
        message=message,
        order_verification=OrderVerificationResult(
            is_verified=is_verified,
            failure_code=failure_code,
            message=message,
            order_id=101,
            customer_id=301,
            total_amount=Decimal("50.00"),
        ),
        payment_verification=(
            PaymentVerificationResult(
                is_verified=is_verified,
                failure_code=failure_code,
                message=message,
                transaction_id=201,
                order_id=101,
                payment_amount=Decimal("50.00"),
                payment_status="completed" if is_verified else "pending",
            )
            if failure_code != "ORDER_NOT_FOUND"
            else None
        ),
    )


def _ok_agent(agent_name: AgentName) -> BaseAgentResult:
    if agent_name == "policy_rag":
        return PolicyAgentResult(
            agent_name="policy_rag",
            status="completed",
            policy_outcome="eligible_per_policy",
            policy_compliant=True,
            cited_policy_ids=["POL-DMG-003"],
            cited_chunk_ids=["POL-DMG-003_c001_test"],
            reasoning="Eligible per damaged items policy.",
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
            remaining_refundable_amount=Decimal("50.00"),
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
# 1–5. Stage 1 Ingestion & Validation Tests
# ---------------------------------------------------------------------------


def test_validation_rejects_invalid_amounts_fields_ids_and_untrusted_reviewer():
    # Invalid amount <= 0
    bad_amount = run_refund_workflow(
        _valid_payload(refund_amount=Decimal("-10.00")),
        session_factory=None,
    )
    assert bad_amount.workflow_status == "invalid_request"
    assert bad_amount.routing_decision == "invalid_request"
    assert bad_amount.validation_result is not None
    assert bad_amount.validation_result.is_valid is False
    assert bad_amount.executed_nodes == ["receive_and_validate_node"]
    assert bad_amount.can_auto_approve is False
    assert bad_amount.can_execute_refund is False

    # Missing required fields
    missing_fields = run_refund_workflow(
        {"order_id": 101},
        session_factory=None,
    )
    assert missing_fields.workflow_status == "invalid_request"
    assert missing_fields.validation_result is not None
    assert missing_fields.validation_result.is_valid is False

    # Invalid identifiers
    bad_ids = run_refund_workflow(
        _valid_payload(order_id=0, transaction_id=-2, customer_id=0),
        session_factory=None,
    )
    assert bad_ids.workflow_status == "invalid_request"

    # Untrusted customer-supplied reviewer/approval fields are ignored; AI backend reviewer rejected
    ai_reviewer_res = run_refund_workflow(
        _valid_payload(reviewer_id="fake_customer_supplied", is_approved=True),
        assigned_reviewer_id="ai_bot",
        session_factory=None,
    )
    assert ai_reviewer_res.workflow_status == "invalid_request"
    assert ai_reviewer_res.validation_result is not None
    assert "reviewer_id" in ai_reviewer_res.validation_result.ignored_untrusted_fields
    assert "is_approved" in ai_reviewer_res.validation_result.ignored_untrusted_fields


def test_initial_state_strips_sessions_and_secrets():
    state = create_initial_workflow_state(
        {
            **_valid_payload(),
            "db": "fake_session",
            "session": "fake_session",
            "authorizer": "fake_auth",
            "api_key": "secret-key",
            "password": "pw",
        }
    )
    for forbidden in ("db", "session", "authorizer", "api_key", "password"):
        assert forbidden not in state["raw_request"]
        assert forbidden not in state


# ---------------------------------------------------------------------------
# 6–10. Verification Short-Circuit Tests (Do Not Run Agents on Verification Failure)
# ---------------------------------------------------------------------------


def test_verification_failure_skips_parallel_agents_and_terminates():
    agent_spy = MagicMock(side_effect=lambda ctx: _ok_agent("policy_rag"))

    res = run_refund_workflow(
        _valid_payload(),
        session_factory=None,
        verification_fn=lambda _db, _req: _ok_verification(
            is_verified=False,
            failure_code="CUSTOMER_OWNERSHIP_MISMATCH",
            message="Order does not belong to customer 301",
        ),
        policy_agent=agent_spy,
    )
    assert res.workflow_status == "verification_failed"
    assert res.routing_decision == "reject_verification_failed"
    assert res.refund_id is None
    assert agent_spy.call_count == 0
    assert "reject_refund_node" in res.executed_nodes
    assert WORKFLOW_PARALLEL_SUBGRAPH_NAME not in res.executed_nodes
    assert res.can_auto_approve is False
    assert res.can_execute_refund is False


# ---------------------------------------------------------------------------
# 11–22. Five-Agent Subgraph Reuse, Eligibility Mapping & Routing Tests
# ---------------------------------------------------------------------------


def test_workflow_reuses_parallel_subgraph_and_routes_clean_and_review_cases():
    # 1. Clean low-risk eligible -> prepare_approval_summary
    clean_res = run_refund_workflow(
        _valid_payload(),
        thread_id="wf-unit-clean",
        session_factory=None,
        verification_fn=lambda _db, _req: _ok_verification(),
        memory_loader_fn=lambda _db, _req, _ver: CustomerRefundSnapshot(total_orders=5, total_refunds=0),
        policy_agent=lambda c: _ok_agent("policy_rag"),
        fraud_agent=lambda c: _ok_agent("fraud_detection"),
        sentiment_agent=lambda c: _ok_agent("sentiment_analysis"),
        duplicate_agent=lambda c: _ok_agent("duplicate_refund"),
        evidence_agent=lambda c: _ok_agent("evidence_verification"),
    )
    assert isinstance(clean_res, RefundWorkflowResult)
    assert clean_res.thread_id == "wf-unit-clean"
    assert clean_res.workflow_status == "awaiting_human_approval"
    assert clean_res.routing_decision == "prepare_approval_summary"
    assert set(clean_res.agent_results.keys()) == set(REQUIRED_AGENT_NAMES)
    assert clean_res.approval_summary is not None
    assert clean_res.approval_summary.policy_compliant is True
    assert clean_res.approval_summary.requires_human_review is True
    assert clean_res.approval_summary.can_auto_approve is False
    assert clean_res.approval_summary.can_execute_refund is False
    assert clean_res.can_auto_approve is False
    assert clean_res.can_execute_refund is False

    # 2. High fraud risk -> human_review
    high_fraud = run_refund_workflow(
        _valid_payload(),
        session_factory=None,
        verification_fn=lambda _db, _req: _ok_verification(),
        memory_loader_fn=lambda _db, _req, _ver: CustomerRefundSnapshot(total_orders=4, total_refunds=4),
        policy_agent=lambda c: _ok_agent("policy_rag"),
        fraud_agent=lambda c: FraudAgentResult(
            agent_name="fraud_detection",
            status="manual_review_required",
            risk_level="high",
            risk_score=0.85,
            risk_signals=["frequent_refund_requests"],
            recommended_route="senior_fraud_review",
            reasoning="High fraud risk",
            confidence=0.9,
        ),
        sentiment_agent=lambda c: _ok_agent("sentiment_analysis"),
        duplicate_agent=lambda c: _ok_agent("duplicate_refund"),
        evidence_agent=lambda c: _ok_agent("evidence_verification"),
    )
    assert high_fraud.routing_decision == "human_review"
    assert high_fraud.workflow_status == "manual_review_required"
    assert high_fraud.eligibility_recommendation.policy_compliant is None
    assert high_fraud.approval_summary is not None
    assert high_fraud.approval_summary.fraud_risk_level == "high"

    # 3. Missing evidence -> request_customer_evidence (never auto-reject)
    missing_ev = run_refund_workflow(
        _valid_payload(),
        session_factory=None,
        verification_fn=lambda _db, _req: _ok_verification(),
        memory_loader_fn=lambda _db, _req, _ver: CustomerRefundSnapshot(total_orders=3, total_refunds=0),
        policy_agent=lambda c: _ok_agent("policy_rag"),
        fraud_agent=lambda c: _ok_agent("fraud_detection"),
        sentiment_agent=lambda c: _ok_agent("sentiment_analysis"),
        duplicate_agent=lambda c: _ok_agent("duplicate_refund"),
        evidence_agent=lambda c: EvidenceAgentResult(
            agent_name="evidence_verification",
            status="manual_review_required",
            evidence_status="missing_evidence",
            missing_items=["product_photographs"],
            recommended_action="request_customer_evidence",
            reasoning="Damage photos required",
            confidence=0.85,
        ),
    )
    assert missing_ev.routing_decision == "request_customer_evidence"
    assert missing_ev.workflow_status == "awaiting_customer_evidence"
    assert "product_photographs" in missing_ev.missing_information
    assert "request_customer_evidence_node" in missing_ev.executed_nodes
    assert missing_ev.eligibility_recommendation.policy_compliant is None

    # 4. Duplicate request -> safely blocked
    dup_res = run_refund_workflow(
        _valid_payload(),
        session_factory=None,
        verification_fn=lambda _db, _req: _ok_verification(),
        memory_loader_fn=lambda _db, _req, _ver: CustomerRefundSnapshot(total_orders=3, total_refunds=1),
        policy_agent=lambda c: _ok_agent("policy_rag"),
        fraud_agent=lambda c: _ok_agent("fraud_detection"),
        sentiment_agent=lambda c: _ok_agent("sentiment_analysis"),
        duplicate_agent=lambda c: DuplicateAgentResult(
            agent_name="duplicate_refund",
            status="manual_review_required",
            is_duplicate=True,
            duplicate_type="active_refund_exists",
            conflicting_refund_ids=[77],
            reasoning="Active duplicate exists",
            confidence=1.0,
        ),
        evidence_agent=lambda c: _ok_agent("evidence_verification"),
    )
    assert dup_res.routing_decision == "duplicate_blocked"
    assert dup_res.workflow_status == "duplicate_blocked"
    assert dup_res.refund_id is None

    # 5. Policy conflict -> human_review
    conflict_res = run_refund_workflow(
        _valid_payload(),
        session_factory=None,
        verification_fn=lambda _db, _req: _ok_verification(),
        memory_loader_fn=lambda _db, _req, _ver: CustomerRefundSnapshot(total_orders=3, total_refunds=0),
        policy_agent=lambda c: PolicyAgentResult(
            agent_name="policy_rag",
            status="manual_review_required",
            policy_outcome="manual_review_required",
            policy_compliant=None,
            reasoning="Policy conflict detected",
            confidence=0.6,
        ),
        fraud_agent=lambda c: _ok_agent("fraud_detection"),
        sentiment_agent=lambda c: _ok_agent("sentiment_analysis"),
        duplicate_agent=lambda c: _ok_agent("duplicate_refund"),
        evidence_agent=lambda c: _ok_agent("evidence_verification"),
    )
    assert conflict_res.routing_decision == "human_review"
    assert conflict_res.workflow_status == "manual_review_required"

    # 6. Incomplete swarm (1 agent raises) -> human_review
    def _boom(_ctx: AgentContext) -> BaseAgentResult:
        raise RuntimeError("Simulated node failure")

    incomplete_res = run_refund_workflow(
        _valid_payload(),
        session_factory=None,
        verification_fn=lambda _db, _req: _ok_verification(),
        memory_loader_fn=lambda _db, _req, _ver: CustomerRefundSnapshot(total_orders=3, total_refunds=0),
        policy_agent=lambda c: _ok_agent("policy_rag"),
        fraud_agent=_boom,
        sentiment_agent=lambda c: _ok_agent("sentiment_analysis"),
        duplicate_agent=lambda c: _ok_agent("duplicate_refund"),
        evidence_agent=lambda c: _ok_agent("evidence_verification"),
    )
    assert incomplete_res.routing_decision == "human_review"
    assert incomplete_res.workflow_status == "manual_review_required"
    assert incomplete_res.aggregated_analysis.incomplete_analysis is True
    assert incomplete_res.eligibility_recommendation.policy_compliant is None

    # 7. Explicit policy exclusion -> reject_refund
    excl_res = run_refund_workflow(
        _valid_payload(),
        session_factory=None,
        verification_fn=lambda _db, _req: _ok_verification(),
        memory_loader_fn=lambda _db, _req, _ver: CustomerRefundSnapshot(total_orders=3, total_refunds=0),
        policy_agent=lambda c: PolicyAgentResult(
            agent_name="policy_rag",
            status="completed",
            policy_outcome="ineligible_per_policy",
            policy_compliant=False,
            cited_policy_ids=["POL-RET-002"],
            cited_chunk_ids=["POL-RET-002_c004_excl"],
            reasoning="Gift card excluded from standard returns",
            confidence=0.95,
        ),
        fraud_agent=lambda c: _ok_agent("fraud_detection"),
        sentiment_agent=lambda c: _ok_agent("sentiment_analysis"),
        duplicate_agent=lambda c: _ok_agent("duplicate_refund"),
        evidence_agent=lambda c: _ok_agent("evidence_verification"),
    )
    assert excl_res.routing_decision == "reject_refund"
    assert excl_res.workflow_status == "rejected"
    assert "reject_refund_node" in excl_res.executed_nodes

    # 8. Angry / legal-threat sentiment never overrides clean eligibility
    angry_clean = run_refund_workflow(
        _valid_payload(),
        session_factory=None,
        verification_fn=lambda _db, _req: _ok_verification(),
        memory_loader_fn=lambda _db, _req, _ver: CustomerRefundSnapshot(total_orders=3, total_refunds=0),
        policy_agent=lambda c: _ok_agent("policy_rag"),
        fraud_agent=lambda c: _ok_agent("fraud_detection"),
        sentiment_agent=lambda c: SentimentAgentResult(
            agent_name="sentiment_analysis",
            status="completed",
            sentiment="angry",
            urgency="critical",
            escalation_recommended=True,
            escalation_indicators=["legal_threat"],
            communication_priority="urgent",
            reasoning="Customer angry with legal threat",
            confidence=0.9,
        ),
        duplicate_agent=lambda c: _ok_agent("duplicate_refund"),
        evidence_agent=lambda c: _ok_agent("evidence_verification"),
    )
    assert angry_clean.routing_decision == "prepare_approval_summary"
    assert angry_clean.workflow_status == "awaiting_human_approval"
    assert angry_clean.approval_summary.sentiment == "angry"
    assert angry_clean.approval_summary.escalation_recommended is True


# ---------------------------------------------------------------------------
# 23–25. Checkpointing & Resume at Non-Interrupt Boundary
# ---------------------------------------------------------------------------


def test_workflow_memory_saver_checkpoint_and_resume_with_stable_thread_id():
    saver = MemorySaver()
    wf = build_refund_workflow(
        session_factory=None,
        verification_fn=lambda _db, _req: _ok_verification(),
        memory_loader_fn=lambda _db, _req, _ver: CustomerRefundSnapshot(total_orders=4, total_refunds=0),
        policy_agent=lambda c: _ok_agent("policy_rag"),
        fraud_agent=lambda c: _ok_agent("fraud_detection"),
        sentiment_agent=lambda c: _ok_agent("sentiment_analysis"),
        duplicate_agent=lambda c: _ok_agent("duplicate_refund"),
        evidence_agent=lambda c: _ok_agent("evidence_verification"),
        checkpointer=saver,
        interrupt_before=["prepare_approval_summary_node"],
    )
    assert isinstance(wf.checkpointer, MemorySaver)

    tid = "stable-thread-checkpoint-001"
    config = {"configurable": {"thread_id": tid}}
    initial_state = create_initial_workflow_state(_valid_payload())

    paused_state = wf.invoke(initial_state, config=config)
    snapshot_mid = wf.get_state(config)
    assert snapshot_mid.next == ("prepare_approval_summary_node",)
    assert paused_state.get("approval_summary") is None
    assert paused_state["routing_decision"] == "prepare_approval_summary"

    # Resume execution cleanly on the same thread_id; transitions to Milestone 2 HITL interrupt boundary
    resumed_state = wf.invoke(None, config=config)
    snapshot_end = wf.get_state(config)
    assert snapshot_end.next == ("human_review_node",)
    final_res = workflow_result_from_state(resumed_state, thread_id=tid)
    assert final_res.workflow_status == "awaiting_human_approval"
    assert final_res.approval_summary is not None
    assert final_res.can_auto_approve is False
    assert final_res.can_execute_refund is False
