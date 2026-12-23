from collections.abc import Callable
from decimal import Decimal
from typing import Any, Literal

from pydantic import Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.agents.base import (
    AgentContext,
    AgentErrorInfo,
    AgentName,
    BaseAgentResult,
    BaseRefundAgent,
)
from src.database.connection import SessionLocal
from src.database.crud.order import get_order_by_id, get_orders_by_customer_id
from src.database.crud.payment import get_payment_by_id
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import get_refunds_by_order_id
from src.database.models import RefundRequest
from src.utils.logger import get_logger

logger = get_logger(__name__)

DuplicateType = Literal[
    "none",
    "exact_transaction_duplicate",
    "active_refund_exists",
    "completed_refund_exists",
    "idempotency_replay",
    "idempotency_conflict",
    "potential_cross_order_duplicate",
    "amount_exceeds_remaining",
    "unknown",
]

_COMPLETED_STATUSES = frozenset({"completed", "executed", "refunded"})


class DuplicateAgentResult(BaseAgentResult):
    """Structured output returned by DuplicateRefundAgent."""

    agent_name: AgentName = "duplicate_refund"
    is_duplicate: bool = False
    duplicate_type: DuplicateType = "none"
    conflicting_refund_ids: list[int] = Field(default_factory=list)
    rejected_historical_refund_ids: list[int] = Field(default_factory=list)
    prior_attempt_count: int = 0
    remaining_refundable_amount: Decimal | None = None


def _payload_matches_context(existing: RefundRequest, context: AgentContext) -> bool:
    return (
        existing.order_id == context.order_id
        and existing.transaction_id == context.transaction_id
        and existing.refund_amount == context.refund_amount
        and existing.refund_reason.strip() == context.refund_reason.strip()
    )


class DuplicateRefundAgent(BaseRefundAgent):
    """Read-only Duplicate Refund Detection Agent using independent short-lived DB sessions.

    Never shares a SQLAlchemy Session across parallel agents, never mutates records,
    and never approves, rejects, or executes refunds.
    """

    agent_name: AgentName = "duplicate_refund"

    def __init__(
        self,
        session_factory: Callable[[], Session] = SessionLocal,
    ) -> None:
        self._session_factory = session_factory

    def _execute(self, context: AgentContext) -> DuplicateAgentResult:
        db: Session | None = None
        try:
            db = self._session_factory()

            order = get_order_by_id(db, context.order_id)
            payment = get_payment_by_id(db, context.transaction_id)
            order_refunds = get_refunds_by_order_id(db, context.order_id)

            existing_by_key: RefundRequest | None = None
            if context.idempotency_key and context.idempotency_key.strip():
                normalized_key = context.idempotency_key.strip()
                existing_by_key = (
                    db.query(RefundRequest)
                    .filter(RefundRequest.idempotency_key == normalized_key)
                    .first()
                )
                if (
                    existing_by_key is not None
                    and context.refund_id is not None
                    and existing_by_key.refund_id == context.refund_id
                ):
                    existing_by_key = None

            other_order_refunds = [
                r for r in order_refunds if r.refund_id != context.refund_id
            ]
            other_tx_refunds = [
                r
                for r in other_order_refunds
                if r.transaction_id == context.transaction_id
            ]

            completed_tx = [
                r
                for r in other_tx_refunds
                if r.refund_status.strip().lower() in _COMPLETED_STATUSES
            ]
            active_tx = [
                r
                for r in other_tx_refunds
                if r.refund_status.strip().lower()
                not in (_COMPLETED_STATUSES | {"rejected"})
            ]
            rejected_tx = [
                r
                for r in other_tx_refunds
                if r.refund_status.strip().lower() == "rejected"
            ]
            rejected_ids = [r.refund_id for r in rejected_tx]

            prior_attempt_count = 0
            attempt_refund_ids = {r.refund_id for r in other_tx_refunds}
            if context.refund_id is not None:
                attempt_refund_ids.add(context.refund_id)
            for rid in sorted(attempt_refund_ids):
                prior_attempt_count += len(get_payment_attempts_by_refund_id(db, rid))

            applicable_payment_amount = (
                payment.payment_amount
                if payment is not None
                else context.payment_amount
            )
            claimed_amount = sum(
                (r.refund_amount for r in (*completed_tx, *active_tx)),
                start=Decimal("0.00"),
            )
            remaining_refundable: Decimal | None = (
                max(Decimal("0.00"), applicable_payment_amount - claimed_amount)
                if applicable_payment_amount is not None
                else None
            )

            base_findings: dict[str, Any] = {
                "order_found": order is not None,
                "payment_found": payment is not None,
                "prior_attempt_count": prior_attempt_count,
                "rejected_historical_refund_ids": rejected_ids,
                "remaining_refundable_amount": (
                    str(remaining_refundable)
                    if remaining_refundable is not None
                    else None
                ),
            }

            # 1. Idempotency key replay or payload conflict
            if existing_by_key is not None:
                is_replay = _payload_matches_context(existing_by_key, context)
                dup_type: DuplicateType = (
                    "idempotency_replay" if is_replay else "idempotency_conflict"
                )
                signal = (
                    "idempotency_key_replay"
                    if is_replay
                    else "idempotency_key_conflict"
                )
                reason_text = (
                    f"Idempotency key matches existing refund {existing_by_key.refund_id} (replay)."
                    if is_replay
                    else f"Idempotency key conflicts with existing refund {existing_by_key.refund_id} having different parameters."
                )
                return DuplicateAgentResult(
                    agent_name="duplicate_refund",
                    status="manual_review_required",
                    is_duplicate=True,
                    duplicate_type=dup_type,
                    conflicting_refund_ids=[existing_by_key.refund_id],
                    rejected_historical_refund_ids=rejected_ids,
                    prior_attempt_count=prior_attempt_count,
                    remaining_refundable_amount=remaining_refundable,
                    reasoning=reason_text,
                    confidence=1.0,
                    risk_signals=[signal],
                    findings={
                        **base_findings,
                        "duplicate_type": dup_type,
                        "conflicting_refund_ids": [existing_by_key.refund_id],
                    },
                    error=None,
                    requires_human_review=True,
                    can_auto_approve=False,
                    can_execute_refund=False,
                )

            # 2. Payment-order mismatch guard
            if payment is not None and payment.order_id != context.order_id:
                return DuplicateAgentResult(
                    agent_name="duplicate_refund",
                    status="manual_review_required",
                    is_duplicate=False,
                    duplicate_type="unknown",
                    conflicting_refund_ids=[],
                    rejected_historical_refund_ids=rejected_ids,
                    prior_attempt_count=prior_attempt_count,
                    remaining_refundable_amount=None,
                    reasoning=(
                        f"Payment transaction {context.transaction_id} belongs to order {payment.order_id}, "
                        f"not order {context.order_id}; manual review required."
                    ),
                    confidence=0.0,
                    risk_signals=["payment_order_mismatch"],
                    findings={**base_findings, "duplicate_type": "unknown"},
                    error=None,
                    requires_human_review=True,
                    can_auto_approve=False,
                    can_execute_refund=False,
                )

            # 3. Completed refund already exists for this transaction
            if completed_tx:
                conflict_ids = [r.refund_id for r in completed_tx]
                return DuplicateAgentResult(
                    agent_name="duplicate_refund",
                    status="manual_review_required",
                    is_duplicate=True,
                    duplicate_type="completed_refund_exists",
                    conflicting_refund_ids=conflict_ids,
                    rejected_historical_refund_ids=rejected_ids,
                    prior_attempt_count=prior_attempt_count,
                    remaining_refundable_amount=remaining_refundable,
                    reasoning=(
                        f"Completed refund(s) {conflict_ids} already exist for payment transaction "
                        f"{context.transaction_id}; flagged for human review."
                    ),
                    confidence=1.0,
                    risk_signals=["completed_refund_already_exists"],
                    findings={
                        **base_findings,
                        "duplicate_type": "completed_refund_exists",
                        "conflicting_refund_ids": conflict_ids,
                    },
                    error=None,
                    requires_human_review=True,
                    can_auto_approve=False,
                    can_execute_refund=False,
                )

            # 4. Active refund already exists for this transaction
            if active_tx:
                conflict_ids = [r.refund_id for r in active_tx]
                is_exact = any(
                    r.refund_amount == context.refund_amount
                    and r.refund_reason.strip().lower()
                    == context.refund_reason.strip().lower()
                    for r in active_tx
                )
                dup_type = (
                    "exact_transaction_duplicate"
                    if is_exact
                    else "active_refund_exists"
                )
                return DuplicateAgentResult(
                    agent_name="duplicate_refund",
                    status="manual_review_required",
                    is_duplicate=True,
                    duplicate_type=dup_type,
                    conflicting_refund_ids=conflict_ids,
                    rejected_historical_refund_ids=rejected_ids,
                    prior_attempt_count=prior_attempt_count,
                    remaining_refundable_amount=remaining_refundable,
                    reasoning=(
                        f"Active refund request(s) {conflict_ids} already exist for transaction "
                        f"{context.transaction_id}; flagged for human review."
                    ),
                    confidence=1.0,
                    risk_signals=[dup_type],
                    findings={
                        **base_findings,
                        "duplicate_type": dup_type,
                        "conflicting_refund_ids": conflict_ids,
                    },
                    error=None,
                    requires_human_review=True,
                    can_auto_approve=False,
                    can_execute_refund=False,
                )

            # 5. Missing transaction/payment balance history
            if payment is None and context.payment_amount is None:
                return DuplicateAgentResult(
                    agent_name="duplicate_refund",
                    status="insufficient_evidence",
                    is_duplicate=False,
                    duplicate_type="unknown",
                    conflicting_refund_ids=[],
                    rejected_historical_refund_ids=rejected_ids,
                    prior_attempt_count=prior_attempt_count,
                    remaining_refundable_amount=None,
                    reasoning=(
                        f"Payment transaction {context.transaction_id} and payment amount are unavailable; "
                        "cannot verify remaining refundable balance."
                    ),
                    confidence=0.0,
                    risk_signals=["missing_transaction_history"],
                    findings={**base_findings, "duplicate_type": "unknown"},
                    error=None,
                    requires_human_review=True,
                    can_auto_approve=False,
                    can_execute_refund=False,
                )

            # 6. Requested amount exceeds remaining refundable balance
            if (
                remaining_refundable is not None
                and context.refund_amount > remaining_refundable
            ):
                return DuplicateAgentResult(
                    agent_name="duplicate_refund",
                    status="manual_review_required",
                    is_duplicate=True,
                    duplicate_type="amount_exceeds_remaining",
                    conflicting_refund_ids=[r.refund_id for r in other_tx_refunds if r.refund_status.lower() != "rejected"],
                    rejected_historical_refund_ids=rejected_ids,
                    prior_attempt_count=prior_attempt_count,
                    remaining_refundable_amount=remaining_refundable,
                    reasoning=(
                        f"Requested refund amount {context.refund_amount} exceeds remaining refundable "
                        f"balance {remaining_refundable}; manual review required."
                    ),
                    confidence=1.0,
                    risk_signals=["amount_exceeds_remaining_balance"],
                    findings={
                        **base_findings,
                        "duplicate_type": "amount_exceeds_remaining",
                    },
                    error=None,
                    requires_human_review=True,
                    can_auto_approve=False,
                    can_execute_refund=False,
                )

            # 7. Cross-order exact claim check only when customer_id is known
            resolved_customer_id = (
                order.customer_id if order is not None else context.customer_id
            )
            if resolved_customer_id is not None:
                customer_orders = get_orders_by_customer_id(db, resolved_customer_id)
                cross_order_conflicts: list[int] = []
                norm_reason = context.refund_reason.strip().lower()
                for cust_order in customer_orders:
                    if cust_order.order_id == context.order_id:
                        continue
                    for other_refund in get_refunds_by_order_id(db, cust_order.order_id):
                        if other_refund.refund_status.strip().lower() == "rejected":
                            continue
                        if (
                            other_refund.refund_amount == context.refund_amount
                            and other_refund.refund_reason.strip().lower() == norm_reason
                        ):
                            cross_order_conflicts.append(other_refund.refund_id)

                if cross_order_conflicts:
                    return DuplicateAgentResult(
                        agent_name="duplicate_refund",
                        status="manual_review_required",
                        is_duplicate=True,
                        duplicate_type="potential_cross_order_duplicate",
                        conflicting_refund_ids=cross_order_conflicts,
                        rejected_historical_refund_ids=rejected_ids,
                        prior_attempt_count=prior_attempt_count,
                        remaining_refundable_amount=remaining_refundable,
                        reasoning=(
                            f"Detected exact matching refund claim(s) {cross_order_conflicts} across "
                            f"other orders for customer {resolved_customer_id}; flagged for human review."
                        ),
                        confidence=0.85,
                        risk_signals=["potential_cross_order_duplicate"],
                        findings={
                            **base_findings,
                            "duplicate_type": "potential_cross_order_duplicate",
                            "conflicting_refund_ids": cross_order_conflicts,
                        },
                        error=None,
                        requires_human_review=True,
                        can_auto_approve=False,
                        can_execute_refund=False,
                    )

            signals: list[str] = []
            if rejected_ids:
                signals.append("prior_rejected_refund_history")

            return DuplicateAgentResult(
                agent_name="duplicate_refund",
                status="completed",
                is_duplicate=False,
                duplicate_type="none",
                conflicting_refund_ids=[],
                rejected_historical_refund_ids=rejected_ids,
                prior_attempt_count=prior_attempt_count,
                remaining_refundable_amount=remaining_refundable,
                reasoning=(
                    f"No active or completed duplicate refund detected for transaction {context.transaction_id}; "
                    f"remaining refundable balance is {remaining_refundable}."
                ),
                confidence=1.0,
                risk_signals=signals,
                findings={**base_findings, "duplicate_type": "none"},
                error=None,
                requires_human_review=False,
                can_auto_approve=False,
                can_execute_refund=False,
            )
        except SQLAlchemyError as exc:
            logger.exception(
                "Database error during duplicate refund check for order_id=%s, transaction_id=%s",
                context.order_id,
                context.transaction_id,
            )
            return DuplicateAgentResult(
                agent_name="duplicate_refund",
                status="failed",
                is_duplicate=False,
                duplicate_type="unknown",
                conflicting_refund_ids=[],
                rejected_historical_refund_ids=[],
                prior_attempt_count=0,
                remaining_refundable_amount=None,
                reasoning=(
                    "Database error prevented duplicate refund verification; manual human review is required."
                ),
                confidence=0.0,
                risk_signals=["duplicate_check_db_error"],
                findings={},
                error=AgentErrorInfo(
                    error_type=type(exc).__name__,
                    message=str(exc).strip()[:300] or "Database error",
                    recoverable=True,
                ),
                requires_human_review=True,
                can_auto_approve=False,
                can_execute_refund=False,
            )
        finally:
            if db is not None:
                try:
                    db.rollback()
                except Exception:
                    pass
                db.close()


def run_duplicate_refund_agent(
    context: AgentContext,
    session_factory: Callable[[], Session] = SessionLocal,
) -> DuplicateAgentResult:
    """Execute DuplicateRefundAgent safely with an independent short-lived DB session."""

    agent = DuplicateRefundAgent(session_factory=session_factory)
    result = agent.run(context)
    if isinstance(result, DuplicateAgentResult):
        return result
    return DuplicateAgentResult(
        agent_name="duplicate_refund",
        status=result.status,
        is_duplicate=False,
        duplicate_type="unknown",
        reasoning=result.reasoning,
        confidence=result.confidence,
        risk_signals=result.risk_signals,
        findings=result.findings,
        error=result.error,
        requires_human_review=True,
        can_auto_approve=False,
        can_execute_refund=False,
    )
