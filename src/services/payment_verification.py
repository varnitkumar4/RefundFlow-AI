from decimal import Decimal

from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.order import get_order_by_id
from src.database.crud.payment import get_payment_by_id
from src.services.order_verification import OrderVerificationResult, verify_order
from src.utils.logger import get_logger

logger = get_logger(__name__)

ELIGIBLE_PAYMENT_STATUSES = frozenset(
    {"completed", "succeeded", "paid", "settled", "captured"}
)


class PaymentVerificationResult(BaseModel):
    """Structured result for payment transaction verification against an order."""

    is_verified: bool
    failure_code: str | None = None
    message: str
    transaction_id: int
    order_id: int
    payment_order_id: int | None = None
    payment_amount: Decimal | None = None
    order_total_amount: Decimal | None = None
    requested_refund_amount: Decimal | None = None
    payment_status: str | None = None
    payment_method: str | None = None
    matches_order_total: bool = False
    checks: dict[str, bool] = Field(default_factory=dict)


class OrderPaymentVerificationResult(BaseModel):
    """Combined structured result for order and payment verification."""

    is_verified: bool
    failure_code: str | None = None
    message: str
    order_verification: OrderVerificationResult
    payment_verification: PaymentVerificationResult | None = None


def verify_payment(
    db: Session,
    transaction_id: int,
    order_id: int,
    refund_amount: Decimal | None = None,
    require_exact_order_amount: bool = False,
) -> PaymentVerificationResult:
    """Verify payment existence, order linkage, refundable status, and payment amount."""

    if transaction_id <= 0:
        raise ValueError("transaction_id must be a positive integer")
    if order_id <= 0:
        raise ValueError("order_id must be a positive integer")
    if refund_amount is not None and refund_amount <= Decimal("0"):
        raise ValueError("refund_amount must be greater than zero")

    checks: dict[str, bool] = {
        "order_exists": False,
        "payment_exists": False,
        "payment_order_match": False,
        "payment_status_valid": False,
        "payment_amount_valid": False,
        "refund_amount_within_payment": refund_amount is None,
    }

    try:
        order = get_order_by_id(db, order_id)
        if order is None:
            logger.warning(
                "Payment verification failed: order %s not found for transaction %s",
                order_id,
                transaction_id,
            )
            return PaymentVerificationResult(
                is_verified=False,
                failure_code="ORDER_NOT_FOUND",
                message=f"Order {order_id} does not exist",
                transaction_id=transaction_id,
                order_id=order_id,
                requested_refund_amount=refund_amount,
                checks=checks,
            )

        checks["order_exists"] = True

        payment = get_payment_by_id(db, transaction_id)
        if payment is None:
            logger.warning(
                "Payment verification failed: payment transaction %s not found",
                transaction_id,
            )
            return PaymentVerificationResult(
                is_verified=False,
                failure_code="PAYMENT_NOT_FOUND",
                message=f"Payment transaction {transaction_id} does not exist",
                transaction_id=transaction_id,
                order_id=order_id,
                order_total_amount=order.total_amount,
                requested_refund_amount=refund_amount,
                checks=checks,
            )

        checks["payment_exists"] = True
        matches_order_total = payment.payment_amount == order.total_amount

        if payment.order_id != order.order_id:
            logger.warning(
                "Payment verification failed: transaction %s belongs to order %s, expected %s",
                payment.transaction_id,
                payment.order_id,
                order.order_id,
            )
            return PaymentVerificationResult(
                is_verified=False,
                failure_code="PAYMENT_ORDER_MISMATCH",
                message=f"Payment transaction {payment.transaction_id} does not belong to order {order.order_id}",
                transaction_id=payment.transaction_id,
                order_id=order.order_id,
                payment_order_id=payment.order_id,
                payment_amount=payment.payment_amount,
                order_total_amount=order.total_amount,
                requested_refund_amount=refund_amount,
                payment_status=payment.payment_status,
                payment_method=payment.payment_method,
                matches_order_total=False,
                checks=checks,
            )

        checks["payment_order_match"] = True

        normalized_status = payment.payment_status.strip().lower()
        if normalized_status not in ELIGIBLE_PAYMENT_STATUSES:
            logger.warning(
                "Payment verification failed: transaction %s has ineligible status '%s'",
                payment.transaction_id,
                payment.payment_status,
            )
            return PaymentVerificationResult(
                is_verified=False,
                failure_code="INVALID_PAYMENT_STATUS",
                message=f"Payment transaction {payment.transaction_id} has non-refundable status '{payment.payment_status}'",
                transaction_id=payment.transaction_id,
                order_id=order.order_id,
                payment_order_id=payment.order_id,
                payment_amount=payment.payment_amount,
                order_total_amount=order.total_amount,
                requested_refund_amount=refund_amount,
                payment_status=payment.payment_status,
                payment_method=payment.payment_method,
                matches_order_total=matches_order_total,
                checks=checks,
            )

        checks["payment_status_valid"] = True

        if payment.payment_amount <= Decimal("0"):
            logger.warning(
                "Payment verification failed: transaction %s has non-positive amount %s",
                payment.transaction_id,
                payment.payment_amount,
            )
            return PaymentVerificationResult(
                is_verified=False,
                failure_code="INVALID_PAYMENT_AMOUNT",
                message=f"Payment transaction {payment.transaction_id} amount must be greater than zero",
                transaction_id=payment.transaction_id,
                order_id=order.order_id,
                payment_order_id=payment.order_id,
                payment_amount=payment.payment_amount,
                order_total_amount=order.total_amount,
                requested_refund_amount=refund_amount,
                payment_status=payment.payment_status,
                payment_method=payment.payment_method,
                matches_order_total=matches_order_total,
                checks=checks,
            )

        if payment.payment_amount > order.total_amount:
            logger.warning(
                "Payment verification failed: transaction %s amount %s exceeds order %s total %s",
                payment.transaction_id,
                payment.payment_amount,
                order.order_id,
                order.total_amount,
            )
            return PaymentVerificationResult(
                is_verified=False,
                failure_code="PAYMENT_AMOUNT_EXCEEDS_ORDER",
                message=(
                    f"Payment amount {payment.payment_amount} exceeds order {order.order_id} total {order.total_amount}"
                ),
                transaction_id=payment.transaction_id,
                order_id=order.order_id,
                payment_order_id=payment.order_id,
                payment_amount=payment.payment_amount,
                order_total_amount=order.total_amount,
                requested_refund_amount=refund_amount,
                payment_status=payment.payment_status,
                payment_method=payment.payment_method,
                matches_order_total=matches_order_total,
                checks=checks,
            )

        if require_exact_order_amount and not matches_order_total:
            logger.warning(
                "Payment verification failed: transaction %s amount %s does not match order %s total %s",
                payment.transaction_id,
                payment.payment_amount,
                order.order_id,
                order.total_amount,
            )
            return PaymentVerificationResult(
                is_verified=False,
                failure_code="PAYMENT_ORDER_AMOUNT_MISMATCH",
                message=(
                    f"Payment amount {payment.payment_amount} does not match order {order.order_id} total {order.total_amount}"
                ),
                transaction_id=payment.transaction_id,
                order_id=order.order_id,
                payment_order_id=payment.order_id,
                payment_amount=payment.payment_amount,
                order_total_amount=order.total_amount,
                requested_refund_amount=refund_amount,
                payment_status=payment.payment_status,
                payment_method=payment.payment_method,
                matches_order_total=matches_order_total,
                checks=checks,
            )

        checks["payment_amount_valid"] = True

        if refund_amount is not None and refund_amount > payment.payment_amount:
            checks["refund_amount_within_payment"] = False
            logger.warning(
                "Payment verification failed: requested refund %s exceeds payment %s amount %s",
                refund_amount,
                payment.transaction_id,
                payment.payment_amount,
            )
            return PaymentVerificationResult(
                is_verified=False,
                failure_code="REFUND_AMOUNT_EXCEEDS_PAYMENT",
                message=(
                    f"Requested refund amount {refund_amount} exceeds payment amount {payment.payment_amount}"
                ),
                transaction_id=payment.transaction_id,
                order_id=order.order_id,
                payment_order_id=payment.order_id,
                payment_amount=payment.payment_amount,
                order_total_amount=order.total_amount,
                requested_refund_amount=refund_amount,
                payment_status=payment.payment_status,
                payment_method=payment.payment_method,
                matches_order_total=matches_order_total,
                checks=checks,
            )

        checks["refund_amount_within_payment"] = True
        logger.info(
            "Payment transaction %s verified for order %s (amount=%s, status=%s)",
            payment.transaction_id,
            order.order_id,
            payment.payment_amount,
            payment.payment_status,
        )
        return PaymentVerificationResult(
            is_verified=True,
            failure_code=None,
            message="Payment transaction verified",
            transaction_id=payment.transaction_id,
            order_id=order.order_id,
            payment_order_id=payment.order_id,
            payment_amount=payment.payment_amount,
            order_total_amount=order.total_amount,
            requested_refund_amount=refund_amount,
            payment_status=payment.payment_status,
            payment_method=payment.payment_method,
            matches_order_total=matches_order_total,
            checks=checks,
        )
    except SQLAlchemyError:
        logger.exception(
            "Database error while verifying payment transaction %s for order %s",
            transaction_id,
            order_id,
        )
        raise


def verify_order_and_payment(
    db: Session,
    order_id: int,
    transaction_id: int,
    customer_id: int | None = None,
    refund_amount: Decimal | None = None,
    require_exact_order_amount: bool = False,
) -> OrderPaymentVerificationResult:
    """Run order, customer ownership, and payment verification in sequence."""

    order_result = verify_order(db, order_id=order_id, customer_id=customer_id)
    if not order_result.is_verified:
        return OrderPaymentVerificationResult(
            is_verified=False,
            failure_code=order_result.failure_code,
            message=order_result.message,
            order_verification=order_result,
            payment_verification=None,
        )

    payment_result = verify_payment(
        db,
        transaction_id=transaction_id,
        order_id=order_id,
        refund_amount=refund_amount,
        require_exact_order_amount=require_exact_order_amount,
    )
    if not payment_result.is_verified:
        return OrderPaymentVerificationResult(
            is_verified=False,
            failure_code=payment_result.failure_code,
            message=payment_result.message,
            order_verification=order_result,
            payment_verification=payment_result,
        )

    return OrderPaymentVerificationResult(
        is_verified=True,
        failure_code=None,
        message="Order and payment verification succeeded",
        order_verification=order_result,
        payment_verification=payment_result,
    )
