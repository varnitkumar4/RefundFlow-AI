from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.customer import get_customer_by_id
from src.database.models import Order, PaymentTransaction, RefundRequest
from src.schemas.order import OrderCreate
from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_order(db: Session, order_data: OrderCreate) -> Order:
    """Create a new order for an existing customer."""

    customer = get_customer_by_id(db, order_data.customer_id)
    if customer is None:
        raise ValueError(f"Customer with id {order_data.customer_id} does not exist")

    order = Order(
        customer_id=order_data.customer_id,
        total_amount=order_data.total_amount,
    )

    try:
        db.add(order)
        db.commit()
        db.refresh(order)
        logger.info("Created order %s for customer %s", order.order_id, order.customer_id)
        return order
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Failed to create order for customer %s", order_data.customer_id)
        raise


def get_order_by_id(db: Session, order_id: int) -> Order | None:
    """Fetch an order by order ID."""

    return (
        db.query(Order)
        .filter(Order.order_id == order_id)
        .first()
    )


def get_orders_by_customer_id(db: Session, customer_id: int) -> list[Order]:
    """Fetch all orders belonging to a customer."""

    return (
        db.query(Order)
        .filter(Order.customer_id == customer_id)
        .order_by(Order.order_id)
        .all()
    )


def update_order(
    db: Session,
    order_id: int,
    order_data: OrderCreate,
) -> Order | None:
    """Update an existing order's customer or total amount."""

    order = get_order_by_id(db, order_id)
    if order is None:
        return None

    if order_data.customer_id != order.customer_id:
        customer = get_customer_by_id(db, order_data.customer_id)
        if customer is None:
            raise ValueError(f"Customer with id {order_data.customer_id} does not exist")

    order.customer_id = order_data.customer_id
    order.total_amount = order_data.total_amount

    try:
        db.commit()
        db.refresh(order)
        logger.info("Updated order %s", order.order_id)
        return order
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Failed to update order %s", order_id)
        raise


def delete_order(db: Session, order_id: int) -> bool:
    """Delete an order only if no linked payment transactions or refund requests exist."""

    order = get_order_by_id(db, order_id)
    if order is None:
        return False

    has_payment = (
        db.query(PaymentTransaction.transaction_id)
        .filter(PaymentTransaction.order_id == order_id)
        .first()
        is not None
    )
    has_refund = (
        db.query(RefundRequest.refund_id)
        .filter(RefundRequest.order_id == order_id)
        .first()
        is not None
    )

    if has_payment or has_refund:
        raise ValueError(
            f"Cannot delete order {order_id} with linked payment transactions or refund requests"
        )

    try:
        db.delete(order)
        db.commit()
        logger.info("Deleted order %s", order_id)
        return True
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Failed to delete order %s", order_id)
        raise
