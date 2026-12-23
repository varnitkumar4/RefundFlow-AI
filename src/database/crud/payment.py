from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.order import get_order_by_id
from src.database.models import PaymentTransaction, RefundRequest
from src.schemas.payment import PaymentTransactionCreate
from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_payment(
    db: Session,
    payment_data: PaymentTransactionCreate,
) -> PaymentTransaction:
    """Create a new payment transaction for an existing order."""

    order = get_order_by_id(db, payment_data.order_id)
    if order is None:
        raise ValueError(f"Order with id {payment_data.order_id} does not exist")

    payment = PaymentTransaction(
        order_id=payment_data.order_id,
        payment_amount=payment_data.payment_amount,
        payment_status=payment_data.payment_status,
        payment_method=payment_data.payment_method,
    )

    try:
        db.add(payment)
        db.commit()
        db.refresh(payment)
        logger.info(
            "Created payment transaction %s for order %s",
            payment.transaction_id,
            payment.order_id,
        )
        return payment
    except SQLAlchemyError:
        db.rollback()
        logger.exception(
            "Failed to create payment transaction for order %s",
            payment_data.order_id,
        )
        raise


def get_payment_by_id(
    db: Session,
    transaction_id: int,
) -> PaymentTransaction | None:
    """Fetch a payment transaction by transaction ID."""

    return (
        db.query(PaymentTransaction)
        .filter(PaymentTransaction.transaction_id == transaction_id)
        .first()
    )


def get_payments_by_order_id(
    db: Session,
    order_id: int,
) -> list[PaymentTransaction]:
    """Fetch all payment transactions belonging to an order."""

    return (
        db.query(PaymentTransaction)
        .filter(PaymentTransaction.order_id == order_id)
        .order_by(PaymentTransaction.transaction_id)
        .all()
    )


def update_payment(
    db: Session,
    transaction_id: int,
    payment_data: PaymentTransactionCreate,
) -> PaymentTransaction | None:
    """Update an existing payment transaction."""

    payment = get_payment_by_id(db, transaction_id)
    if payment is None:
        return None

    if payment_data.order_id != payment.order_id:
        order = get_order_by_id(db, payment_data.order_id)
        if order is None:
            raise ValueError(f"Order with id {payment_data.order_id} does not exist")

    payment.order_id = payment_data.order_id
    payment.payment_amount = payment_data.payment_amount
    payment.payment_status = payment_data.payment_status
    payment.payment_method = payment_data.payment_method

    try:
        db.commit()
        db.refresh(payment)
        logger.info("Updated payment transaction %s", payment.transaction_id)
        return payment
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Failed to update payment transaction %s", transaction_id)
        raise


def delete_payment(db: Session, transaction_id: int) -> bool:
    """Delete a payment transaction only if no refund requests reference it."""

    payment = get_payment_by_id(db, transaction_id)
    if payment is None:
        return False

    has_refund = (
        db.query(RefundRequest.refund_id)
        .filter(RefundRequest.transaction_id == transaction_id)
        .first()
        is not None
    )

    if has_refund:
        raise ValueError(
            f"Cannot delete payment transaction {transaction_id} referenced by refund requests"
        )

    try:
        db.delete(payment)
        db.commit()
        logger.info("Deleted payment transaction %s", transaction_id)
        return True
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Failed to delete payment transaction %s", transaction_id)
        raise
