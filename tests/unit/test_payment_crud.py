from decimal import Decimal

import pytest

from src.database.connection import SessionLocal
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import (
    create_payment,
    delete_payment,
    get_payment_by_id,
    get_payments_by_order_id,
    update_payment,
)
from src.database.models import Customer, Order, PaymentTransaction, RefundRequest
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _create_test_customer_and_order(
    db,
    email: str,
    total_amount: Decimal = Decimal("500.00"),
) -> tuple[Customer, Order]:
    customer = create_customer(
        db,
        CustomerCreate(name="Payment Test Customer", email=email),
    )
    order = create_order(
        db,
        OrderCreate(customer_id=customer.customer_id, total_amount=total_amount),
    )
    return customer, order


def _cleanup_customer_tree(db, customer_id: int) -> None:
    db.rollback()
    order_ids = [
        row[0]
        for row in db.query(Order.order_id)
        .filter(Order.customer_id == customer_id)
        .all()
    ]
    if order_ids:
        db.query(RefundRequest).filter(RefundRequest.order_id.in_(order_ids)).delete(
            synchronize_session=False
        )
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


def test_create_payment(db):
    customer, order = _create_test_customer_and_order(db, "payment_create_001@example.com")
    try:
        payment = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("500.00"),
                payment_status="completed",
                payment_method="UPI",
            ),
        )
        assert payment.transaction_id is not None
        assert payment.order_id == order.order_id
        assert payment.payment_amount == Decimal("500.00")
        assert payment.payment_status == "completed"
        assert payment.payment_method == "UPI"
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_create_payment_missing_order_raises(db):
    with pytest.raises(ValueError, match="does not exist"):
        create_payment(
            db,
            PaymentTransactionCreate(
                order_id=999999999,
                payment_amount=Decimal("100.00"),
                payment_status="completed",
                payment_method="card",
            ),
        )


def test_get_payment_by_id(db):
    customer, order = _create_test_customer_and_order(db, "payment_get_001@example.com")
    try:
        payment = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("320.25"),
                payment_status="completed",
                payment_method="card",
            ),
        )
        fetched = get_payment_by_id(db, payment.transaction_id)
        assert fetched is not None
        assert fetched.transaction_id == payment.transaction_id
        assert fetched.payment_amount == Decimal("320.25")
        assert get_payment_by_id(db, 999999999) is None
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_get_payments_by_order_id(db):
    customer, order = _create_test_customer_and_order(db, "payment_list_001@example.com")
    try:
        payment_1 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("200.00"),
                payment_status="failed",
                payment_method="UPI",
            ),
        )
        payment_2 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("500.00"),
                payment_status="completed",
                payment_method="card",
            ),
        )
        results = get_payments_by_order_id(db, order.order_id)
        assert len(results) == 2
        assert [p.transaction_id for p in results] == [
            payment_1.transaction_id,
            payment_2.transaction_id,
        ]
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_update_payment(db):
    customer, order = _create_test_customer_and_order(db, "payment_update_001@example.com")
    try:
        payment = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("400.00"),
                payment_status="pending",
                payment_method="UPI",
            ),
        )
        updated = update_payment(
            db,
            payment.transaction_id,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("500.00"),
                payment_status="completed",
                payment_method="netbanking",
            ),
        )
        assert updated is not None
        assert updated.payment_amount == Decimal("500.00")
        assert updated.payment_status == "completed"
        assert updated.payment_method == "netbanking"

        assert (
            update_payment(
                db,
                999999999,
                PaymentTransactionCreate(
                    order_id=order.order_id,
                    payment_amount=Decimal("100.00"),
                    payment_status="completed",
                    payment_method="card",
                ),
            )
            is None
        )

        with pytest.raises(ValueError, match="does not exist"):
            update_payment(
                db,
                payment.transaction_id,
                PaymentTransactionCreate(
                    order_id=999999999,
                    payment_amount=Decimal("100.00"),
                    payment_status="completed",
                    payment_method="card",
                ),
            )
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_delete_payment(db):
    customer, order = _create_test_customer_and_order(db, "payment_delete_001@example.com")
    try:
        payment = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("150.00"),
                payment_status="pending",
                payment_method="UPI",
            ),
        )
        transaction_id = payment.transaction_id
        assert delete_payment(db, transaction_id) is True
        assert get_payment_by_id(db, transaction_id) is None
        assert delete_payment(db, transaction_id) is False
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_delete_payment_blocked_by_linked_refund(db):
    customer, order = _create_test_customer_and_order(db, "payment_fk_block_001@example.com")
    try:
        payment = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("500.00"),
                payment_status="completed",
                payment_method="card",
            ),
        )
        refund = RefundRequest(
            order_id=order.order_id,
            transaction_id=payment.transaction_id,
            refund_amount=Decimal("500.00"),
            refund_reason="Defective product",
            refund_status="pending",
        )
        db.add(refund)
        db.commit()
        db.refresh(refund)

        with pytest.raises(ValueError, match="Cannot delete payment transaction"):
            delete_payment(db, payment.transaction_id)
        assert get_payment_by_id(db, payment.transaction_id) is not None
    finally:
        _cleanup_customer_tree(db, customer.customer_id)
