from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.agents import (
    AGENT_STATE_KEYS,
    REQUIRED_AGENT_NAMES,
    AgentContext,
    AgentErrorInfo,
    BaseAgentResult,
    BaseRefundAgent,
    CustomerRefundSnapshot,
    SubmittedEvidenceMetadata,
)


class _DummyPolicyAgent(BaseRefundAgent):
    agent_name = "policy_rag"

    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode

    def _execute(self, context: AgentContext) -> BaseAgentResult:
        if self.mode == "boom":
            raise RuntimeError("Simulated internal agent crash")
        if self.mode == "wrong_name":
            return BaseAgentResult(
                agent_name="fraud_detection",
                status="completed",
                reasoning="Wrong name returned",
            )
        if self.mode == "wrong_type":
            return {"bad": "type"}  # type: ignore[return-value]

        return BaseAgentResult(
            agent_name="policy_rag",
            status="completed",
            reasoning=f"Evaluated order {context.order_id}",
            confidence=0.9,
            requires_human_review=True,
        )


def test_agent_context_validation_and_immutability():
    ctx = AgentContext(
        refund_id=10,
        customer_id=5,
        order_id=100,
        transaction_id=200,
        refund_amount=Decimal("150.00"),
        payment_amount=Decimal("300.00"),
        refund_reason="Damaged item",
        customer_history=CustomerRefundSnapshot(total_orders=2, total_refunds=1),
        submitted_evidence=SubmittedEvidenceMetadata(has_photos=True, days_since_delivery=3),
    )
    assert ctx.order_id == 100
    assert ctx.customer_history is not None
    assert ctx.customer_history.total_orders == 2

    # Frozen immutability prevents parallel agents from mutating shared context.
    with pytest.raises(ValidationError):
        ctx.refund_amount = Decimal("999.00")  # type: ignore[misc]

    # Extra/unexpected fields (such as a SQLAlchemy Session) are rejected.
    with pytest.raises(ValidationError):
        AgentContext(
            order_id=100,
            transaction_id=200,
            refund_amount=Decimal("10.00"),
            refund_reason="Test",
            db_session=object(),  # type: ignore[call-arg]
        )

    # Invalid IDs and amounts rejected.
    with pytest.raises(ValidationError):
        AgentContext(
            order_id=0,
            transaction_id=200,
            refund_amount=Decimal("10.00"),
            refund_reason="Test",
        )
    with pytest.raises(ValidationError):
        AgentContext(
            order_id=1,
            transaction_id=200,
            refund_amount=Decimal("-5.00"),
            refund_reason="Test",
        )


def test_agent_result_security_and_validation_invariants():
    valid = BaseAgentResult(
        agent_name="policy_rag",
        status="completed",
        reasoning="Policy evidence retrieved.",
        confidence=0.85,
        requires_human_review=True,
    )
    assert valid.can_auto_approve is False
    assert valid.can_execute_refund is False

    # Cannot enable auto-approval or refund execution.
    with pytest.raises(ValidationError):
        BaseAgentResult(
            agent_name="policy_rag",
            status="completed",
            reasoning="Attempt auto-approve",
            can_auto_approve=True,  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError):
        BaseAgentResult(
            agent_name="policy_rag",
            status="completed",
            reasoning="Attempt auto-execute",
            can_execute_refund=True,  # type: ignore[arg-type]
        )

    # Failed/unavailable agents must include error details and require human review.
    with pytest.raises(ValidationError):
        BaseAgentResult(
            agent_name="fraud_detection",
            status="failed",
            reasoning="Failed without error info",
            error=None,
        )

    with pytest.raises(ValidationError):
        BaseAgentResult(
            agent_name="fraud_detection",
            status="manual_review_required",
            reasoning="Must require review",
            requires_human_review=False,
        )

    # All five required agents have distinct LangGraph state keys.
    assert len(REQUIRED_AGENT_NAMES) == 5
    assert len(set(AGENT_STATE_KEYS.values())) == 5


def test_base_agent_safe_error_handling():
    ctx = AgentContext(
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("50.00"),
        refund_reason="Wrong item",
    )

    ok_agent = _DummyPolicyAgent(mode="ok")
    assert ok_agent.state_key == "policy_result"
    ok_res = ok_agent.run(ctx)
    assert ok_res.status == "completed"
    assert ok_res.can_auto_approve is False
    assert ok_res.can_execute_refund is False

    for bad_mode in ("boom", "wrong_name", "wrong_type"):
        bad_agent = _DummyPolicyAgent(mode=bad_mode)
        res = bad_agent.run(ctx)
        assert res.agent_name == "policy_rag"
        assert res.status == "failed"
        assert res.error is not None
        assert res.requires_human_review is True
        assert res.can_auto_approve is False
        assert res.can_execute_refund is False
