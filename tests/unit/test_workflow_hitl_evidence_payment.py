from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from src.agents import (
    AgentName,
    BaseAgentResult,
    CustomerRefundSnapshot,
    DuplicateAgentResult,
    EvidenceAgentResult,
    FraudAgentResult,
    PolicyAgentResult,
    SentimentAgentResult,
    SubmittedEvidenceMetadata,
)
from src.graph import (
    build_refund_workflow,
    resume_evidence_collection,
    resume_human_review,
    run_refund_workflow,
)
from src.services.order_verification import OrderVerificationResult
from src.services.payment_gateway import MockPaymentGateway, PaymentExecutionResult
from src.services.payment_verification import (
    OrderPaymentVerificationResult,
    PaymentVerificationResult,
)
from src.services.refund_processing import RefundProcessingResult
from src.services.retry_management import RetryManagementResult


def _valid_payload(**overrides) -> dict:
    base = {
        "order_id": 101,
        "transaction_id": 201,
        "refund_amount": Decimal("50.00"),
        "refund_reason": "Damaged ceramic bowl arrived cracked inside box",
        "customer_id": 301,
        "idempotency_key": "idem-m2-unit-101",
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


def _ok_verification() -> OrderPaymentVerificationResult:
    return OrderPaymentVerificationResult(
        is_verified=True,
        failure_code=None,
        message="Order and payment verified",
        order_verification=OrderVerificationResult(
            is_verified=True,
            message="ok",
            order_id=101,
            customer_id=301,
            total_amount=Decimal("50.00"),
        ),
        payment_verification=PaymentVerificationResult(
            is_verified=True,
            message="ok",
            transaction_id=201,
            order_id=101,
            payment_amount=Decimal("50.00"),
            payment_status="completed",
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


def _mock_proc(_db, _state) -> RefundProcessingResult:
    return RefundProcessingResult(
        refund_id=9001,
        approval_id=8001,
        processing_status="pending_approval",
        refund_status="pending_approval",
        eligibility_status="eligible",
        verification_status="verified",
        requires_human_review=True,
        failure_codes=[],
        message="Routed for human approval",
    )


def _build_offline_wf(
    *,
    evidence_agent=None,
    payment_executor_fn=None,
):
    return build_refund_workflow(
        session_factory=None,
        verification_fn=lambda _db, _req: _ok_verification(),
        memory_loader_fn=lambda _db, _req, _ver: CustomerRefundSnapshot(
            total_orders=4, total_refunds=0
        ),
        policy_agent=lambda c: _ok_agent("policy_rag"),
        fraud_agent=lambda c: _ok_agent("fraud_detection"),
        sentiment_agent=lambda c: _ok_agent("sentiment_analysis"),
        duplicate_agent=lambda c: _ok_agent("duplicate_refund"),
        evidence_agent=evidence_agent or (lambda c: _ok_agent("evidence_verification")),
        process_refund_fn=_mock_proc,
        payment_executor_fn=payment_executor_fn,
    )


# ---------------------------------------------------------------------------
# Human Review Interrupt / Resume & Authorization Unit Tests
# ---------------------------------------------------------------------------


def test_hitl_pause_authorization_checks_and_ai_rejection():
    exec_spy = MagicMock()
    wf = _build_offline_wf(payment_executor_fn=exec_spy)

    # 1. Pauses cleanly at human_review_node interrupt()
    paused = run_refund_workflow(
        _valid_payload(reviewer_id="spoofed_customer_reviewer", is_approved=True),
        thread_id="hitl-unit-auth-01",
        compiled_workflow=wf,
    )
    assert paused.interrupted is True
    assert paused.workflow_status == "awaiting_human_approval"
    assert paused.interrupt_payload["type"] == "human_review_required"
    assert exec_spy.call_count == 0

    # 2. Missing authorizer rejected (fail-closed)
    with pytest.raises(PermissionError, match="authorization failed"):
        resume_human_review(
            wf,
            thread_id="hitl-unit-auth-01",
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=None,
        )
    assert exec_spy.call_count == 0

    # 3. Missing trusted reviewer identity rejected even if spoofed inside resume payload
    with pytest.raises(PermissionError, match="reviewer_id"):
        resume_human_review(
            wf,
            thread_id="hitl-unit-auth-01",
            decision="approved",
            trusted_reviewer_id=None,
            authorizer=lambda r: True,
            raw_resume_payload={"decision": "approved", "reviewer_id": "attacker"},
        )
    assert exec_spy.call_count == 0

    # 4. Unauthorized reviewer rejected
    with pytest.raises(PermissionError, match="authorization failed"):
        resume_human_review(
            wf,
            thread_id="hitl-unit-auth-01",
            decision="approved",
            trusted_reviewer_id="unauthorized_bob",
            authorizer=lambda r: r == "alice_reviewer",
        )
    assert exec_spy.call_count == 0

    # 5. AI actor reviewer identity rejected
    with pytest.raises(PermissionError, match="AI or automated actors"):
        resume_human_review(
            wf,
            thread_id="hitl-unit-auth-01",
            decision="approved",
            trusted_reviewer_id="ai_reviewer",
            authorizer=lambda r: True,
        )
    assert exec_spy.call_count == 0


def test_hitl_approved_rejected_and_need_evidence_routing():
    # Approved succeeds through authorized payment execution
    attempts_seen: list[int] = []

    def _exec_success(_db, refund_id, _auth, _gw, _actor):
        attempts_seen.append(1)
        return RetryManagementResult(
            refund_id=refund_id,
            attempts_used=1,
            retry_status="succeeded",
            refund_status="executed",
            execution_result=PaymentExecutionResult(
                refund_id=refund_id,
                attempt_id=501,
                attempt_number=1,
                execution_status="succeeded",
                refund_status="executed",
                gateway_reference="MOCK-REF-9001-ATT-1",
                message="Succeeded",
            ),
            message="Succeeded",
        )

    wf_approve = _build_offline_wf(payment_executor_fn=_exec_success)
    run_refund_workflow(_valid_payload(), thread_id="hitl-unit-ok", compiled_workflow=wf_approve)
    done = resume_human_review(
        wf_approve,
        thread_id="hitl-unit-ok",
        decision="approved",
        trusted_reviewer_id="alice_reviewer",
        authorizer=lambda r: r == "alice_reviewer",
        gateway=MockPaymentGateway("success"),
    )
    assert done.interrupted is False
    assert done.human_decision == "approved"
    assert done.approval_verified is True
    assert done.workflow_status == "payment_succeeded"
    assert done.gateway_reference == "MOCK-REF-9001-ATT-1"
    assert len(attempts_seen) == 1

    # Rejected terminates without executing payment
    exec_never = MagicMock()
    wf_reject = _build_offline_wf(payment_executor_fn=exec_never)
    run_refund_workflow(_valid_payload(), thread_id="hitl-unit-rej", compiled_workflow=wf_reject)
    rejected = resume_human_review(
        wf_reject,
        thread_id="hitl-unit-rej",
        decision="rejected",
        trusted_reviewer_id="alice_reviewer",
        authorizer=lambda r: r == "alice_reviewer",
        comments="Policy does not allow full refund",
    )
    assert rejected.workflow_status == "rejected"
    assert rejected.human_decision == "rejected"
    assert exec_never.call_count == 0

    # need_evidence pauses at evidence_collection_node without rejecting or paying
    wf_ev = _build_offline_wf(payment_executor_fn=exec_never)
    run_refund_workflow(_valid_payload(), thread_id="hitl-unit-ev", compiled_workflow=wf_ev)
    ev_paused = resume_human_review(
        wf_ev,
        thread_id="hitl-unit-ev",
        decision="need_evidence",
        trusted_reviewer_id="alice_reviewer",
        authorizer=lambda r: r == "alice_reviewer",
        comments="Please upload closeup photo of serial label",
    )
    assert ev_paused.interrupted is True
    assert ev_paused.workflow_status == "awaiting_customer_evidence"
    assert ev_paused.interrupt_payload["type"] == "evidence_request"
    assert exec_never.call_count == 0


# ---------------------------------------------------------------------------
# Evidence Pause / Resume & Retry Loop / Unknown Outcome Unit Tests
# ---------------------------------------------------------------------------


def test_evidence_pause_and_resume_loops_back_without_auto_reject():
    def _dynamic_evidence_agent(ctx):
        if ctx.submitted_evidence and ctx.submitted_evidence.has_photos:
            return EvidenceAgentResult(
                agent_name="evidence_verification",
                status="completed",
                evidence_status="sufficient",
                evidence_relevant=True,
                recommended_action="proceed_to_review",
                image_contents_verified=False,
                reasoning="Metadata sufficient; actual image contents not visually verified.",
                confidence=0.9,
            )
        return EvidenceAgentResult(
            agent_name="evidence_verification",
            status="manual_review_required",
            evidence_status="missing_evidence",
            missing_items=["product_photographs"],
            recommended_action="request_customer_evidence",
            image_contents_verified=False,
            reasoning="Missing damage photos.",
            confidence=0.85,
        )

    wf = _build_offline_wf(evidence_agent=_dynamic_evidence_agent)
    payload_no_photos = _valid_payload(
        submitted_evidence=SubmittedEvidenceMetadata(
            has_photos=False,
            has_packaging_evidence=True,
            days_since_delivery=3,
            days_since_issue_reported=2,
            evidence_matches_order=True,
        )
    )

    paused = run_refund_workflow(
        payload_no_photos, thread_id="ev-unit-loop", compiled_workflow=wf
    )
    assert paused.interrupted is True
    assert paused.workflow_status == "awaiting_customer_evidence"
    assert paused.interrupt_payload["missing_information"] == ["product_photographs"]

    # Resume still missing photos -> pauses again instead of auto-rejecting
    still_missing = resume_evidence_collection(
        wf,
        thread_id="ev-unit-loop",
        submitted_evidence=SubmittedEvidenceMetadata(
            has_photos=False,
            has_packaging_evidence=True,
            days_since_delivery=3,
            days_since_issue_reported=2,
            evidence_matches_order=True,
        ),
    )
    assert still_missing.interrupted is True
    assert still_missing.workflow_status == "awaiting_customer_evidence"

    # Resume with photos -> advances to human_review_node pause
    resumed_ok = resume_evidence_collection(
        wf,
        thread_id="ev-unit-loop",
        submitted_evidence=SubmittedEvidenceMetadata(
            has_photos=True,
            photo_descriptions=("cracked ceramic bowl photo",),
            has_packaging_evidence=True,
            days_since_delivery=3,
            days_since_issue_reported=2,
            evidence_matches_order=True,
        ),
    )
    assert resumed_ok.interrupted is True
    assert resumed_ok.workflow_status == "awaiting_human_approval"
    assert resumed_ok.interrupt_payload["type"] == "human_review_required"
    assert resumed_ok.agent_results["evidence_verification"].image_contents_verified is False


def test_payment_retry_max_three_and_unknown_outcome_stops_immediately():
    # Case 1: Attempt 1 & 2 definite failure -> Attempt 3 exhausted -> manual_reconciliation
    attempt_calls = {"n": 0}

    def _always_definite_fail(_db, refund_id, _auth, _gw, _actor):
        attempt_calls["n"] += 1
        n = attempt_calls["n"]
        if n < 3:
            return RetryManagementResult(
                refund_id=refund_id,
                attempts_used=n,
                next_attempt_number=n + 1,
                retry_status="retry_available",
                refund_status="failed",
                failure_reason=f"Definite failure #{n}",
                message="Retry available",
            )
        return RetryManagementResult(
            refund_id=refund_id,
            attempts_used=3,
            retry_status="exhausted",
            refund_status="manual_reconciliation",
            requires_manual_reconciliation=True,
            failure_reason="Definite failure #3",
            message="Max 3 exhausted",
        )

    wf_exhaust = _build_offline_wf(payment_executor_fn=_always_definite_fail)
    run_refund_workflow(_valid_payload(), thread_id="pay-unit-3", compiled_workflow=wf_exhaust)
    exhausted = resume_human_review(
        wf_exhaust,
        thread_id="pay-unit-3",
        decision="approved",
        trusted_reviewer_id="alice_reviewer",
        authorizer=lambda r: r == "alice_reviewer",
    )
    assert attempt_calls["n"] == 3
    assert exhausted.payment_attempts_count == 3
    assert exhausted.workflow_status == "manual_reconciliation_required"
    assert exhausted.requires_manual_reconciliation is True
    assert "manual_reconciliation_handoff_node" in exhausted.executed_nodes

    # Case 2: Unknown outcome on Attempt 1 -> stops IMMEDIATELY (never retries!)
    unknown_calls = {"n": 0}

    def _unknown_on_first(_db, refund_id, _auth, _gw, _actor):
        unknown_calls["n"] += 1
        return RetryManagementResult(
            refund_id=refund_id,
            attempts_used=1,
            retry_status="manual_reconciliation_required",
            refund_status="manual_reconciliation",
            requires_manual_reconciliation=True,
            failure_reason="Gateway timeout / unknown outcome",
            message="Unknown outcome",
        )

    wf_unknown = _build_offline_wf(payment_executor_fn=_unknown_on_first)
    run_refund_workflow(_valid_payload(), thread_id="pay-unit-unk", compiled_workflow=wf_unknown)
    unknown_res = resume_human_review(
        wf_unknown,
        thread_id="pay-unit-unk",
        decision="approved",
        trusted_reviewer_id="alice_reviewer",
        authorizer=lambda r: r == "alice_reviewer",
    )
    assert unknown_calls["n"] == 1
    assert unknown_res.payment_attempts_count == 1
    assert unknown_res.workflow_status == "manual_reconciliation_required"
    assert unknown_res.requires_manual_reconciliation is True
