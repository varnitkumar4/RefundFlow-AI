from decimal import Decimal

import pytest

from src.database.connection import SessionLocal
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.models import (
    AuditLog,
    Customer,
    HumanApproval,
    Order,
    PaymentAttempt,
    PaymentTransaction,
    RefundRequest,
)
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.services.order_verification import verify_order
from src.services.payment_verification import (
    verify_order_and_payment,
    verify_payment,
)


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _cleanup_customer_tree(db, customer_id: int) -> None:
    db.rollback()
    order_ids = [
        row[0]
        for row in db.query(Order.order_id)
        .filter(Order.customer_id == customer_id)
        .all()
    ]
    if order_ids:
        refund_ids = [
            row[0]
            for row in db.query(RefundRequest.refund_id)
            .filter(RefundRequest.order_id.in_(order_ids))
            .all()
        ]
        if refund_ids:
            db.query(AuditLog).filter(AuditLog.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
            db.query(PaymentAttempt).filter(
                PaymentAttempt.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(HumanApproval).filter(
                HumanApproval.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(RefundRequest).filter(
                RefundRequest.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)

        db.query(PaymentTransaction).filter(
            PaymentTransaction.order_id.in_(order_ids)
        ).delete(synchronize_session=False)
        db.query(Order).filter(Order.order_id.in_(order_ids)).delete(
            synchronize_session=False
        )
    db.query(Customer).filter(Customer.customer_id == customer_id).delete(
        synchronize_session=False
    )
    db.commit()


def test_integration_order_and_payment_verification_happy_path(db):
    customer = create_customer(
        db,
        CustomerCreate(name="Verify Int User", email="verify_int_ok_001@example.com"),
    )
    try:
        order = create_order(
            db,
            OrderCreate(customer_id=customer.customer_id, total_amount=Decimal("750.00")),
        )
        payment = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("750.00"),
                payment_status="completed",
                payment_method="UPI",
            ),
        )

        result = verify_order_and_payment(
            db,
            order_id=order.order_id,
            transaction_id=payment.transaction_id,
            customer_id=customer.customer_id,
            refund_amount=Decimal("250.00"),
            require_exact_order_amount=True,
        )

        assert result.is_verified is True
        assert result.failure_code is None
        assert result.order_verification.customer_id == customer.customer_id
        assert result.payment_verification is not None
        assert result.payment_verification.payment_amount == Decimal("750.00")
        assert result.payment_verification.matches_order_total is True

        # Verification services must not create refund, approval, or payment attempt records.
        assert db.query(RefundRequest).filter(RefundRequest.order_id == order.order_id).all() == []
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_ownership_and_payment_failure_cases(db):
    customer_1 = create_customer(
        db,
        CustomerCreate(name="Owner One", email="verify_int_owner_001@example.com"),
    )
    customer_2 = create_customer(
        db,
        CustomerCreate(name="Owner Two", email="verify_int_owner_002@example.com"),
    )
    try:
        order_1 = create_order(
            db,
            OrderCreate(customer_id=customer_1.customer_id, total_amount=Decimal("400.00")),
        )
        order_2 = create_order(
            db,
            OrderCreate(customer_id=customer_2.customer_id, total_amount=Decimal("400.00")),
        )
        pending_payment = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_1.order_id,
                payment_amount=Decimal("400.00"),
                payment_status="pending",
                payment_method="card",
            ),
        )
        excess_payment = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_2.order_id,
                payment_amount=Decimal("450.00"),
                payment_status="completed",
                payment_method="UPI",
            ),
        )

        assert verify_order(db, order_1.order_id, customer_id=customer_2.customer_id).failure_code == "CUSTOMER_MISMATCH"
        assert verify_payment(db, excess_payment.transaction_id, order_1.order_id).failure_code == "PAYMENT_ORDER_MISMATCH"
        assert verify_payment(db, pending_payment.transaction_id, order_1.order_id).failure_code == "INVALID_PAYMENT_STATUS"
        assert verify_payment(db, excess_payment.transaction_id, order_2.order_id).failure_code == "PAYMENT_AMOUNT_EXCEEDS_ORDER"
    finally:
        _cleanup_customer_tree(db, customer_1.customer_id)
        _cleanup_customer_tree(db, customer_2.customer_id)
