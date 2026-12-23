from decimal import Decimal

from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.customer import get_customer_by_id
from src.database.crud.order import get_order_by_id
from src.utils.logger import get_logger

logger = get_logger(__name__)


class OrderVerificationResult(BaseModel):
    """Structured result for order existence and customer ownership verification."""

    is_verified: bool
    failure_code: str | None = None
    message: str
    order_id: int
    customer_id: int | None = None
    expected_customer_id: int | None = None
    total_amount: Decimal | None = None
    checks: dict[str, bool] = Field(default_factory=dict)


def verify_order(
    db: Session,
    order_id: int,
    customer_id: int | None = None,
) -> OrderVerificationResult:
    """Verify that an order exists, has a valid customer, and matches expected customer ownership."""

    if order_id <= 0:
        raise ValueError("order_id must be a positive integer")
    if customer_id is not None and customer_id <= 0:
        raise ValueError("customer_id must be a positive integer")

    checks: dict[str, bool] = {
        "order_exists": False,
        "customer_exists": False,
        "customer_ownership": customer_id is None,
    }

    try:
        order = get_order_by_id(db, order_id)
        if order is None:
            logger.warning("Order verification failed: order %s not found", order_id)
            return OrderVerificationResult(
                is_verified=False,
                failure_code="ORDER_NOT_FOUND",
                message=f"Order {order_id} does not exist",
                order_id=order_id,
                expected_customer_id=customer_id,
                checks=checks,
            )

        checks["order_exists"] = True

        customer = get_customer_by_id(db, order.customer_id)
        if customer is None:
            logger.warning(
                "Order verification failed: customer %s for order %s not found",
                order.customer_id,
                order_id,
            )
            return OrderVerificationResult(
                is_verified=False,
                failure_code="CUSTOMER_NOT_FOUND",
                message=f"Customer {order.customer_id} linked to order {order_id} does not exist",
                order_id=order.order_id,
                customer_id=order.customer_id,
                expected_customer_id=customer_id,
                total_amount=order.total_amount,
                checks=checks,
            )

        checks["customer_exists"] = True

        if customer_id is not None and order.customer_id != customer_id:
            checks["customer_ownership"] = False
            logger.warning(
                "Order verification failed: order %s belongs to customer %s, not %s",
                order.order_id,
                order.customer_id,
                customer_id,
            )
            return OrderVerificationResult(
                is_verified=False,
                failure_code="CUSTOMER_MISMATCH",
                message=f"Order {order.order_id} does not belong to customer {customer_id}",
                order_id=order.order_id,
                customer_id=order.customer_id,
                expected_customer_id=customer_id,
                total_amount=order.total_amount,
                checks=checks,
            )

        checks["customer_ownership"] = True
        logger.info(
            "Order %s verified for customer %s (total_amount=%s)",
            order.order_id,
            order.customer_id,
            order.total_amount,
        )
        return OrderVerificationResult(
            is_verified=True,
            failure_code=None,
            message="Order and customer ownership verified",
            order_id=order.order_id,
            customer_id=order.customer_id,
            expected_customer_id=customer_id,
            total_amount=order.total_amount,
            checks=checks,
        )
    except SQLAlchemyError:
        logger.exception("Database error while verifying order %s", order_id)
        raise
