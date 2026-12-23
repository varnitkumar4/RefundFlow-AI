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
    resume_human_review,
    resume_reconciliation,
    run_refund_workflow,
)
from src.memory import CustomerMemorySummary
from src.services.order_verification import OrderVerificationResult
from src.services.payment_gateway import PaymentExecutionResult
from src.services.payment_verification import (
    OrderPaymentVerificationResult,
    PaymentVerificationResult,
)
from src.services.refund_processing import RefundProcessingResult
from src.services.retry_management import RetryManagementResult


def _payload() -> dict:
    return {
        "order_id": 101,
        "transaction_id": 201,
        "refund_amount": Decimal("50.00"),
        "refund_reason": "Damaged ceramic bowl arrived cracked inside box",
        "customer_id": 301,
        "idempotency_key": "idem-m3-unit-101",
        "customer_message": "Thank you for reviewing this damaged item request.",
        "submitted_evidence": SubmittedEvidenceMetadata(
            has_photos=True,
            photo_descriptions=("cracked ceramic bowl",),
            has_packaging_evidence=True,
            days_since_delivery=3,
            days_since_issue_reported=2,
            evidence_matches_order=True,
        ),
    }


def _ok_verification() -> OrderPaymentVerificationResult:
    return OrderPaymentVerificationResult(
        is_verified=True,
        message="ok",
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
            reasoning="Eligible.",
            confidence=0.9,
        )
    if agent_name == "fraud_detection":
        return FraudAgentResult(
            agent_name="fraud_detection",
            status="completed",
            risk_level="low",
            risk_score=0.05,
            recommended_route="standard_human_review",
            reasoning="Low risk.",
            confidence=0.9,
        )
    if agent_name == "sentiment_analysis":
        return SentimentAgentResult(
            agent_name="sentiment_analysis",
            status="completed",
            sentiment="positive",
            urgency="low",
            escalation_recommended=False,
            communication_priority="low",
            reasoning="Positive tone.",
            confidence=0.9,
        )
    if agent_name == "duplicate_refund":
        return DuplicateAgentResult(
            agent_name="duplicate_refund",
            status="completed",
            is_duplicate=False,
            duplicate_type="none",
            remaining_refundable_amount=Decimal("50.00"),
            reasoning="Clean.",
            confidence=1.0,
            requires_human_review=False,
        )
    return EvidenceAgentResult(
        agent_name="evidence_verification",
        status="completed",
        evidence_status="sufficient",
        evidence_relevant=True,
        recommended_action="proceed_to_review",
        reasoning="Sufficient.",
        confidence=0.9,
    )


def test_memory_failure_does_not_corrupt_payment_outcome():
    def _failing_memory(_db, _cust_id, _refund_id, _status):
        raise RuntimeError("Memory store temporarily unavailable")

    def _exec_ok(_db, refund_id, _auth, _gw, _actor):
        return RetryManagementResult(
            refund_id=refund_id,
            attempts_used=1,
            retry_status="succeeded",
            refund_status="executed",
            execution_result=PaymentExecutionResult(
                refund_id=refund_id,
                attempt_id=10,
                attempt_number=1,
                execution_status="succeeded",
                refund_status="executed",
                gateway_reference="MOCK-REF-9001-ATT-1",
                message="Succeeded",
            ),
            message="Succeeded",
        )

    wf = build_refund_workflow(
        session_factory=None,
        verification_fn=lambda _d, _r: _ok_verification(),
        memory_loader_fn=lambda _d, _r, _v: CustomerRefundSnapshot(total_orders=3, total_refunds=0),
        policy_agent=lambda c: _ok_agent("policy_rag"),
        fraud_agent=lambda c: _ok_agent("fraud_detection"),
        sentiment_agent=lambda c: _ok_agent("sentiment_analysis"),
        duplicate_agent=lambda c: _ok_agent("duplicate_refund"),
        evidence_agent=lambda c: _ok_agent("evidence_verification"),
        process_refund_fn=lambda _d, _s: RefundProcessingResult(
            refund_id=9001,
            approval_id=8001,
            processing_status="pending_approval",
            refund_status="pending_approval",
            eligibility_status="eligible",
            verification_status="verified",
            requires_human_review=True,
            message="Queued",
        ),
        payment_executor_fn=_exec_ok,
        memory_updater_fn=_failing_memory,
    )

    run_refund_workflow(_payload(), thread_id="mem-fail-01", compiled_workflow=wf)
    res = resume_human_review(
        wf,
        thread_id="mem-fail-01",
        decision="approved",
        trusted_reviewer_id="alice_reviewer",
        authorizer=lambda r: r == "alice_reviewer",
    )

    # Payment outcome stays intact even when customer memory update fails!
    assert res.workflow_status == "payment_succeeded"
    assert res.refund_status == "executed"
    assert res.payment_attempts_count == 1
    assert res.gateway_reference == "MOCK-REF-9001-ATT-1"
    assert res.memory_updated is False
    assert any(err.node_name == "update_memory_analytics_node" for err in res.graph_errors)
    assert res.can_auto_approve is False
    assert res.can_execute_refund is False


def test_reconciliation_authorization_blocks_ai_and_missing_authorizer():
    def _unknown_exec(_db, refund_id, _auth, _gw, _actor):
        return RetryManagementResult(
            refund_id=refund_id,
            attempts_used=1,
            retry_status="manual_reconciliation_required",
            refund_status="manual_reconciliation",
            requires_manual_reconciliation=True,
            failure_reason="Gateway timeout",
            message="Unknown outcome",
        )

    wf = build_refund_workflow(
        session_factory=None,
        verification_fn=lambda _d, _r: _ok_verification(),
        memory_loader_fn=lambda _d, _r, _v: CustomerRefundSnapshot(total_orders=3, total_refunds=0),
        policy_agent=lambda c: _ok_agent("policy_rag"),
        fraud_agent=lambda c: _ok_agent("fraud_detection"),
        sentiment_agent=lambda c: _ok_agent("sentiment_analysis"),
        duplicate_agent=lambda c: _ok_agent("duplicate_refund"),
        evidence_agent=lambda c: _ok_agent("evidence_verification"),
        process_refund_fn=lambda _d, _s: RefundProcessingResult(
            refund_id=9002,
            approval_id=8002,
            processing_status="pending_approval",
            refund_status="pending_approval",
            eligibility_status="eligible",
            verification_status="verified",
            requires_human_review=True,
            message="Queued",
        ),
        payment_executor_fn=_unknown_exec,
    )

    run_refund_workflow(_payload(), thread_id="rec-auth-01", compiled_workflow=wf)
    paused = resume_human_review(
        wf,
        thread_id="rec-auth-01",
        decision="approved",
        trusted_reviewer_id="alice_reviewer",
        authorizer=lambda r: r == "alice_reviewer",
    )
    assert paused.interrupted is True
    assert paused.interrupt_payload["type"] == "manual_reconciliation_required"

    with pytest.raises(PermissionError):
        resume_reconciliation(
            wf,
            thread_id="rec-auth-01",
            action="resolve",
            decision="payment_succeeded",
            trusted_reviewer_id="finance_alice",
            authorizer=None,
        )

    with pytest.raises(PermissionError, match="AI or automated actors"):
        resume_reconciliation(
            wf,
            thread_id="rec-auth-01",
            action="escalate",
            trusted_reviewer_id="ai_finance",
            authorizer=lambda r: True,
        )

    with pytest.raises(PermissionError):
        resume_reconciliation(
            wf,
            thread_id="rec-auth-01",
            action="assign",
            trusted_reviewer_id="unauthorized_user",
            authorizer=lambda r: r == "finance_alice",
        )


def test_customer_memory_summary_invariants():
    summary = CustomerMemorySummary(
        customer_id=42,
        total_orders=3,
        total_refund_requests=1,
        successful_refund_count=1,
        historical_refund_amount=Decimal("25.00"),
        successful_refund_amount=Decimal("25.00"),
        snapshot=CustomerRefundSnapshot(total_orders=3, total_refunds=1, completed_refund_count=1),
    )
    assert summary.advisory_only is True
    assert summary.can_auto_approve is False
    assert summary.can_execute_refund is False
