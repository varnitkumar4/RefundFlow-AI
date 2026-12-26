from decimal import Decimal

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.order import get_order_by_id
from src.database.crud.payment import get_payment_by_id
from src.database.models import HumanApproval, RefundRequest
from src.schemas.refund import RefundRequestCreate
from src.utils.currency import normalize_and_validate_currency, validate_decimal_amount_precision
from src.utils.logger import get_logger

logger = get_logger(__name__)

_EXECUTION_STATUSES = {"completed", "executed", "refunded"}


def create_refund(
    db: Session,
    refund_data: RefundRequestCreate,
) -> RefundRequest:
    """Create a new pending refund request after validating order, payment, amount, and duplicates."""

    order = get_order_by_id(db, refund_data.order_id)
    if order is None:
        raise ValueError(f"Order with id {refund_data.order_id} does not exist")

    payment = get_payment_by_id(db, refund_data.transaction_id)
    if payment is None:
        raise ValueError(
            f"Payment transaction with id {refund_data.transaction_id} does not exist"
        )

    if payment.order_id != order.order_id:
        raise ValueError(
            f"Payment transaction {payment.transaction_id} does not belong to order {order.order_id}"
        )

    if refund_data.refund_amount <= Decimal("0"):
        raise ValueError("Refund amount must be greater than zero")

    if refund_data.refund_amount > payment.payment_amount:
        raise ValueError(
            f"Refund amount {refund_data.refund_amount} exceeds payment amount {payment.payment_amount}"
        )

    payment_curr_raw = getattr(payment, "currency", None)
    if isinstance(payment_curr_raw, str) and payment_curr_raw.strip():
        clean_pay_curr = normalize_and_validate_currency(
            payment_curr_raw, allow_none=False, field_name="payment.currency"
        )
        validate_decimal_amount_precision(
            refund_data.refund_amount,
            clean_pay_curr,
            field_name="refund_amount",
        )

    existing_refund = (
        db.query(RefundRequest)
        .filter(
            RefundRequest.transaction_id == refund_data.transaction_id,
            RefundRequest.refund_status != "rejected",
        )
        .first()
    )
    if existing_refund is not None:
        raise ValueError(
            f"An active refund request ({existing_refund.refund_id}) already exists for payment transaction {refund_data.transaction_id}"
        )

    # New refund requests always start in 'pending' status; never auto-approve or execute.
    refund = RefundRequest(
        order_id=refund_data.order_id,
        transaction_id=refund_data.transaction_id,
        refund_amount=refund_data.refund_amount,
        refund_reason=refund_data.refund_reason,
        refund_status="pending",
        idempotency_key=refund_data.idempotency_key,
    )

    try:
        db.add(refund)
        db.commit()
        db.refresh(refund)
        logger.info(
            "Created refund request %s for order %s and transaction %s",
            refund.refund_id,
            refund.order_id,
            refund.transaction_id,
        )
        return refund
    except SQLAlchemyError:
        db.rollback()
        logger.exception(
            "Failed to create refund request for order %s and transaction %s",
            refund_data.order_id,
            refund_data.transaction_id,
        )
        raise


def get_refund_by_id(db: Session, refund_id: int) -> RefundRequest | None:
    """Fetch a refund request by refund ID."""

    return (
        db.query(RefundRequest)
        .filter(RefundRequest.refund_id == refund_id)
        .first()
    )


def get_refunds_by_order_id(db: Session, order_id: int) -> list[RefundRequest]:
    """Fetch all refund requests belonging to an order."""

    return (
        db.query(RefundRequest)
        .filter(RefundRequest.order_id == order_id)
        .order_by(RefundRequest.refund_id)
        .all()
    )


def get_refunds_by_status(db: Session, refund_status: str) -> list[RefundRequest]:
    """Fetch all refund requests matching a given status."""

    normalized_status = refund_status.strip()
    if not normalized_status:
        raise ValueError("Refund status must not be empty")

    return (
        db.query(RefundRequest)
        .filter(RefundRequest.refund_status == normalized_status)
        .order_by(RefundRequest.refund_id)
        .all()
    )


def update_refund_status(
    db: Session,
    refund_id: int,
    refund_status: str,
) -> RefundRequest | None:
    """Update the status of an existing refund request."""

    normalized_status = refund_status.strip()
    if not normalized_status:
        raise ValueError("Refund status must not be empty")
    if len(normalized_status) > 30:
        raise ValueError("Refund status must not exceed 30 characters")

    refund = get_refund_by_id(db, refund_id)
    if refund is None:
        return None

    if normalized_status.lower() in _EXECUTION_STATUSES:
        approved = (
            db.query(HumanApproval.approval_id)
            .filter(
                HumanApproval.refund_id == refund_id,
                HumanApproval.decision == "approved",
            )
            .first()
            is not None
        )
        if not approved:
            raise ValueError(
                f"Cannot set refund {refund_id} to '{normalized_status}' without authorized human approval"
            )

    refund.refund_status = normalized_status

    try:
        db.commit()
        db.refresh(refund)
        logger.info(
            "Updated refund request %s status to '%s'",
            refund.refund_id,
            refund.refund_status,
        )
        return refund
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Failed to update status for refund request %s", refund_id)
        raise
