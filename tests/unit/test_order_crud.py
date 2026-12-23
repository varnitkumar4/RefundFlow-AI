from decimal import Decimal

import pytest

from src.database.connection import SessionLocal
from src.database.crud.customer import create_customer
from src.database.crud.order import (
    create_order,
    delete_order,
    get_order_by_id,
    get_orders_by_customer_id,
    update_order,
)
from src.database.models import Customer, Order, PaymentTransaction, RefundRequest
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _create_test_customer(db, email: str) -> Customer:
    return create_customer(
        db,
        CustomerCreate(name="Order Test Customer", email=email),
    )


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


def test_create_order(db):
    customer = _create_test_customer(db, "order_create_001@example.com")
    try:
        order = create_order(
            db,
            OrderCreate(
                customer_id=customer.customer_id,
                total_amount=Decimal("499.99"),
            ),
        )
        assert order.order_id is not None
        assert order.customer_id == customer.customer_id
        assert order.total_amount == Decimal("499.99")
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_create_order_missing_customer_raises(db):
    with pytest.raises(ValueError, match="does not exist"):
        create_order(
            db,
            OrderCreate(
                customer_id=999999999,
                total_amount=Decimal("100.00"),
            ),
        )


def test_get_order_by_id(db):
    customer = _create_test_customer(db, "order_get_001@example.com")
    try:
        order = create_order(
            db,
            OrderCreate(
                customer_id=customer.customer_id,
                total_amount=Decimal("250.50"),
            ),
        )
        fetched = get_order_by_id(db, order.order_id)
        assert fetched is not None
        assert fetched.order_id == order.order_id
        assert fetched.total_amount == Decimal("250.50")
        assert get_order_by_id(db, 999999999) is None
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_get_orders_by_customer_id(db):
    customer = _create_test_customer(db, "order_list_001@example.com")
    try:
        order_1 = create_order(
            db,
            OrderCreate(customer_id=customer.customer_id, total_amount=Decimal("100.00")),
        )
        order_2 = create_order(
            db,
            OrderCreate(customer_id=customer.customer_id, total_amount=Decimal("200.00")),
        )
        results = get_orders_by_customer_id(db, customer.customer_id)
        assert len(results) == 2
        assert [o.order_id for o in results] == [order_1.order_id, order_2.order_id]
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_update_order(db):
    customer = _create_test_customer(db, "order_update_001@example.com")
    try:
        order = create_order(
            db,
            OrderCreate(customer_id=customer.customer_id, total_amount=Decimal("150.00")),
        )
        updated = update_order(
            db,
            order.order_id,
            OrderCreate(customer_id=customer.customer_id, total_amount=Decimal("299.95")),
        )
        assert updated is not None
        assert updated.total_amount == Decimal("299.95")

        assert (
            update_order(
                db,
                999999999,
                OrderCreate(customer_id=customer.customer_id, total_amount=Decimal("50.00")),
            )
            is None
        )

        with pytest.raises(ValueError, match="does not exist"):
            update_order(
                db,
                order.order_id,
                OrderCreate(customer_id=999999999, total_amount=Decimal("50.00")),
            )
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_delete_order(db):
    customer = _create_test_customer(db, "order_delete_001@example.com")
    try:
        order = create_order(
            db,
            OrderCreate(customer_id=customer.customer_id, total_amount=Decimal("75.00")),
        )
        order_id = order.order_id
        assert delete_order(db, order_id) is True
        assert get_order_by_id(db, order_id) is None
        assert delete_order(db, order_id) is False
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_delete_order_blocked_by_linked_payment_or_refund(db):
    customer = _create_test_customer(db, "order_fk_block_001@example.com")
    try:
        order = create_order(
            db,
            OrderCreate(customer_id=customer.customer_id, total_amount=Decimal("500.00")),
        )
        payment = PaymentTransaction(
            order_id=order.order_id,
            payment_amount=Decimal("500.00"),
            payment_status="completed",
            payment_method="UPI",
        )
        db.add(payment)
        db.commit()
        db.refresh(payment)

        with pytest.raises(ValueError, match="Cannot delete order"):
            delete_order(db, order.order_id)

        refund = RefundRequest(
            order_id=order.order_id,
            transaction_id=payment.transaction_id,
            refund_amount=Decimal("500.00"),
            refund_reason="Damaged item",
            refund_status="pending",
        )
        db.add(refund)
        db.commit()
        db.refresh(refund)

        with pytest.raises(ValueError, match="Cannot delete order"):
            delete_order(db, order.order_id)
        assert get_order_by_id(db, order.order_id) is not None
    finally:
        _cleanup_customer_tree(db, customer.customer_id)
