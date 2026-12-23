from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.refund import get_refund_by_id, get_refunds_by_order_id
from src.services.audit_service import (
    EVENT_DUPLICATE_REFUND_DETECTED,
    EVENT_ELIGIBILITY_EVALUATED,
    EVENT_REFUND_INELIGIBLE,
    record_audit_event,
)
from src.services.order_verification import OrderVerificationResult
from src.services.payment_verification import (
    PaymentVerificationResult,
    verify_order_and_payment,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

EligibilityOutcome = Literal["eligible", "ineligible", "manual_review_required"]
_TERMINAL_STATUSES = frozenset({"completed", "executed", "refunded", "rejected"})


class RefundEligibilityResult(BaseModel):
    """Structured recommendation for refund eligibility (not human approval)."""

    is_eligible: bool
    eligibility_status: EligibilityOutcome
    reason: str
    failure_codes: list[str] = Field(default_factory=list)
    requires_human_review: bool
    policy_evaluated: bool = False
    existing_refund_count: int = 0
    total_prior_refund_amount: Decimal = Field(default=Decimal("0.00"))
    payment_amount: Decimal | None = None
    payment_status: str | None = None
    order_verification: OrderVerificationResult | None = None
    payment_verification: PaymentVerificationResult | None = None


def evaluate_refund_eligibility(
    db: Session,
    order_id: int,
    transaction_id: int,
    refund_amount: Decimal,
    customer_id: int | None = None,
    refund_id: int | None = None,
    policy_compliant: bool | None = None,
    policy_reason: str | None = None,
) -> RefundEligibilityResult:
    """Evaluate refund eligibility from verified order, payment, history, and policy data.

    Eligibility is strictly a recommendation and never substitutes for human approval.
    """

    if refund_amount <= Decimal("0"):
        raise ValueError("refund_amount must be greater than zero")
    if refund_id is not None and refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")

    try:
        verification = verify_order_and_payment(
            db,
            order_id=order_id,
            transaction_id=transaction_id,
            customer_id=customer_id,
            refund_amount=refund_amount,
        )

        if not verification.is_verified or verification.payment_verification is None:
            code = verification.failure_code or "VERIFICATION_FAILED"
            audit_refund_id = (
                refund_id if refund_id is not None and get_refund_by_id(db, refund_id) is not None else None
            )
            record_audit_event(
                db,
                event_type=EVENT_REFUND_INELIGIBLE,
                description=(
                    f"Refund eligibility failed verification for order {order_id}, "
                    f"transaction {transaction_id}: {code}"
                ),
                refund_id=audit_refund_id,
            )
            return RefundEligibilityResult(
                is_eligible=False,
                eligibility_status="ineligible",
                reason=verification.message,
                failure_codes=[code],
                requires_human_review=False,
                policy_evaluated=False,
                order_verification=verification.order_verification,
                payment_verification=verification.payment_verification,
            )

        payment_ver = verification.payment_verification
        payment_amount = payment_ver.payment_amount
        payment_status = payment_ver.payment_status

        if refund_id is not None:
            current_refund = get_refund_by_id(db, refund_id)
            if current_refund is None:
                record_audit_event(
                    db,
                    event_type=EVENT_REFUND_INELIGIBLE,
                    description=f"Eligibility evaluation failed: refund {refund_id} not found",
                    refund_id=None,
                )
                return RefundEligibilityResult(
                    is_eligible=False,
                    eligibility_status="ineligible",
                    reason=f"Refund request {refund_id} does not exist",
                    failure_codes=["REFUND_NOT_FOUND"],
                    requires_human_review=False,
                    policy_evaluated=False,
                    payment_amount=payment_amount,
                    payment_status=payment_status,
                    order_verification=verification.order_verification,
                    payment_verification=payment_ver,
                )

            if current_refund.refund_status.strip().lower() in _TERMINAL_STATUSES:
                record_audit_event(
                    db,
                    event_type=EVENT_REFUND_INELIGIBLE,
                    description=(
                        f"Refund {refund_id} is already in terminal status "
                        f"'{current_refund.refund_status}'"
                    ),
                    refund_id=refund_id,
                )
                return RefundEligibilityResult(
                    is_eligible=False,
                    eligibility_status="ineligible",
                    reason=f"Refund {refund_id} is already finalized with status '{current_refund.refund_status}'",
                    failure_codes=["REFUND_ALREADY_FINALIZED"],
                    requires_human_review=False,
                    policy_evaluated=False,
                    payment_amount=payment_amount,
                    payment_status=payment_status,
                    order_verification=verification.order_verification,
                    payment_verification=payment_ver,
                )

        order_refunds = get_refunds_by_order_id(db, order_id)
        other_refunds_on_payment = [
            r
            for r in order_refunds
            if r.transaction_id == transaction_id and r.refund_id != refund_id
        ]
        active_other_refunds = [
            r
            for r in other_refunds_on_payment
            if r.refund_status.strip().lower() != "rejected"
        ]
        total_prior_amount = sum(
            (r.refund_amount for r in active_other_refunds),
            start=Decimal("0.00"),
        )

        if active_other_refunds:
            record_audit_event(
                db,
                event_type=EVENT_DUPLICATE_REFUND_DETECTED,
                description=(
                    f"Active refund history already exists for transaction {transaction_id} "
                    f"(count={len(active_other_refunds)})"
                ),
                refund_id=refund_id,
            )
            return RefundEligibilityResult(
                is_eligible=False,
                eligibility_status="ineligible",
                reason=(
                    f"An active refund request already exists for payment transaction {transaction_id}"
                ),
                failure_codes=["DUPLICATE_REFUND_EXISTS"],
                requires_human_review=False,
                policy_evaluated=False,
                existing_refund_count=len(other_refunds_on_payment),
                total_prior_refund_amount=total_prior_amount,
                payment_amount=payment_amount,
                payment_status=payment_status,
                order_verification=verification.order_verification,
                payment_verification=payment_ver,
            )

        if payment_amount is not None and total_prior_amount + refund_amount > payment_amount:
            record_audit_event(
                db,
                event_type=EVENT_REFUND_INELIGIBLE,
                description=(
                    f"Refund amount {refund_amount} plus prior refunds {total_prior_amount} "
                    f"exceeds payment amount {payment_amount}"
                ),
                refund_id=refund_id,
            )
            return RefundEligibilityResult(
                is_eligible=False,
                eligibility_status="ineligible",
                reason="Requested refund exceeds remaining refundable payment amount",
                failure_codes=["REFUND_AMOUNT_EXCEEDS_REMAINING_PAYMENT"],
                requires_human_review=False,
                policy_evaluated=False,
                existing_refund_count=len(other_refunds_on_payment),
                total_prior_refund_amount=total_prior_amount,
                payment_amount=payment_amount,
                payment_status=payment_status,
                order_verification=verification.order_verification,
                payment_verification=payment_ver,
            )

        if policy_compliant is False:
            reason_text = policy_reason or "Refund request violates applicable refund policy"
            record_audit_event(
                db,
                event_type=EVENT_REFUND_INELIGIBLE,
                description=f"Refund marked ineligible by policy evaluation: {reason_text}",
                refund_id=refund_id,
            )
            return RefundEligibilityResult(
                is_eligible=False,
                eligibility_status="ineligible",
                reason=reason_text,
                failure_codes=["POLICY_VIOLATION"],
                requires_human_review=False,
                policy_evaluated=True,
                existing_refund_count=len(other_refunds_on_payment),
                total_prior_refund_amount=total_prior_amount,
                payment_amount=payment_amount,
                payment_status=payment_status,
                order_verification=verification.order_verification,
                payment_verification=payment_ver,
            )

        if policy_compliant is None:
            reason_text = (
                "Order and payment verified, but refund policy documentation is unavailable; "
                "requires policy evaluation and human review before approval"
            )
            record_audit_event(
                db,
                event_type=EVENT_ELIGIBILITY_EVALUATED,
                description=(
                    f"Eligibility evaluated as manual_review_required (policy unavailable) "
                    f"for order {order_id}, transaction {transaction_id}"
                ),
                refund_id=refund_id,
            )
            return RefundEligibilityResult(
                is_eligible=False,
                eligibility_status="manual_review_required",
                reason=reason_text,
                failure_codes=["POLICY_UNAVAILABLE"],
                requires_human_review=True,
                policy_evaluated=False,
                existing_refund_count=len(other_refunds_on_payment),
                total_prior_refund_amount=total_prior_amount,
                payment_amount=payment_amount,
                payment_status=payment_status,
                order_verification=verification.order_verification,
                payment_verification=payment_ver,
            )

        reason_text = policy_reason or (
            "Order, payment, refund history, and policy checks passed; recommended for human approval review"
        )
        record_audit_event(
            db,
            event_type=EVENT_ELIGIBILITY_EVALUATED,
            description=(
                f"Eligibility evaluated as eligible for order {order_id}, "
                f"transaction {transaction_id}; pending human approval"
            ),
            refund_id=refund_id,
        )
        logger.info(
            "Refund eligibility evaluated as eligible (order_id=%s, transaction_id=%s, refund_id=%s)",
            order_id,
            transaction_id,
            refund_id,
        )
        return RefundEligibilityResult(
            is_eligible=True,
            eligibility_status="eligible",
            reason=reason_text,
            failure_codes=[],
            requires_human_review=True,
            policy_evaluated=True,
            existing_refund_count=len(other_refunds_on_payment),
            total_prior_refund_amount=total_prior_amount,
            payment_amount=payment_amount,
            payment_status=payment_status,
            order_verification=verification.order_verification,
            payment_verification=payment_ver,
        )
    except SQLAlchemyError:
        logger.exception(
            "Database error during refund eligibility evaluation (order_id=%s, transaction_id=%s)",
            order_id,
            transaction_id,
        )
        raise
