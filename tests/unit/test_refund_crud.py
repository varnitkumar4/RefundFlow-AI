from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.database.connection import SessionLocal
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.refund import (
    create_refund,
    get_refund_by_id,
    get_refunds_by_order_id,
    get_refunds_by_status,
    update_refund_status,
)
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
from src.schemas.refund import RefundRequestCreate


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _create_order_and_payment(
    db,
    email: str,
    amount: Decimal = Decimal("500.00"),
) -> tuple[Customer, Order, PaymentTransaction]:
    customer = create_customer(
        db,
        CustomerCreate(name="Refund Test Customer", email=email),
    )
    order = create_order(
        db,
        OrderCreate(customer_id=customer.customer_id, total_amount=amount),
    )
    payment = create_payment(
        db,
        PaymentTransactionCreate(
            order_id=order.order_id,
            payment_amount=amount,
            payment_status="completed",
            payment_method="UPI",
        ),
    )
    return customer, order, payment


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


def test_create_refund(db):
    customer, order, payment = _create_order_and_payment(
        db, "refund_create_001@example.com"
    )
    try:
        refund = create_refund(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("250.00"),
                refund_reason="Damaged item received",
            ),
        )
        assert refund.refund_id is not None
        assert refund.order_id == order.order_id
        assert refund.transaction_id == payment.transaction_id
        assert refund.refund_amount == Decimal("250.00")
        assert refund.refund_reason == "Damaged item received"
        assert refund.refund_status == "pending"
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_create_refund_missing_order_raises(db):
    with pytest.raises(ValueError, match="Order with id"):
        create_refund(
            db,
            RefundRequestCreate(
                order_id=999999999,
                transaction_id=1,
                refund_amount=Decimal("100.00"),
                refund_reason="Missing order test",
            ),
        )


def test_create_refund_missing_payment_raises(db):
    customer, order, _ = _create_order_and_payment(
        db, "refund_missing_pay_001@example.com"
    )
    try:
        with pytest.raises(ValueError, match="Payment transaction with id"):
            create_refund(
                db,
                RefundRequestCreate(
                    order_id=order.order_id,
                    transaction_id=999999999,
                    refund_amount=Decimal("100.00"),
                    refund_reason="Missing payment test",
                ),
            )
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_create_refund_payment_order_mismatch_raises(db):
    customer_1, order_1, _ = _create_order_and_payment(
        db, "refund_mismatch_001@example.com"
    )
    customer_2, _, payment_2 = _create_order_and_payment(
        db, "refund_mismatch_002@example.com"
    )
    try:
        with pytest.raises(ValueError, match="does not belong to order"):
            create_refund(
                db,
                RefundRequestCreate(
                    order_id=order_1.order_id,
                    transaction_id=payment_2.transaction_id,
                    refund_amount=Decimal("100.00"),
                    refund_reason="Order mismatch test",
                ),
            )
    finally:
        _cleanup_customer_tree(db, customer_1.customer_id)
        _cleanup_customer_tree(db, customer_2.customer_id)


def test_create_refund_invalid_amount_raises(db):
    with pytest.raises(ValidationError):
        RefundRequestCreate(
            order_id=1,
            transaction_id=1,
            refund_amount=Decimal("0.00"),
            refund_reason="Zero amount invalid",
        )

    customer, order, payment = _create_order_and_payment(
        db, "refund_amount_001@example.com", amount=Decimal("200.00")
    )
    try:
        with pytest.raises(ValueError, match="exceeds payment amount"):
            create_refund(
                db,
                RefundRequestCreate(
                    order_id=order.order_id,
                    transaction_id=payment.transaction_id,
                    refund_amount=Decimal("250.00"),
                    refund_reason="Amount exceeds paid total",
                ),
            )
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_get_refund_by_id(db):
    customer, order, payment = _create_order_and_payment(
        db, "refund_get_001@example.com"
    )
    try:
        refund = create_refund(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("500.00"),
                refund_reason="Wrong item delivered",
            ),
        )
        fetched = get_refund_by_id(db, refund.refund_id)
        assert fetched is not None
        assert fetched.refund_id == refund.refund_id
        assert get_refund_by_id(db, 999999999) is None
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_get_refunds_by_order_id(db):
    customer, order, payment_1 = _create_order_and_payment(
        db, "refund_list_order_001@example.com", amount=Decimal("500.00")
    )
    try:
        payment_2 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("300.00"),
                payment_status="completed",
                payment_method="card",
            ),
        )
        refund_1 = create_refund(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment_1.transaction_id,
                refund_amount=Decimal("100.00"),
                refund_reason="Partial item 1 missing",
            ),
        )
        refund_2 = create_refund(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment_2.transaction_id,
                refund_amount=Decimal("150.00"),
                refund_reason="Partial item 2 damaged",
            ),
        )
        results = get_refunds_by_order_id(db, order.order_id)
        assert len(results) == 2
        assert [r.refund_id for r in results] == [refund_1.refund_id, refund_2.refund_id]
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_get_refunds_by_status(db):
    customer, order, payment = _create_order_and_payment(
        db, "refund_status_001@example.com"
    )
    try:
        refund = create_refund(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("120.00"),
                refund_reason="Size mismatch",
            ),
        )
        update_refund_status(db, refund.refund_id, "awaiting_evidence_test")
        results = get_refunds_by_status(db, "awaiting_evidence_test")
        assert [r.refund_id for r in results] == [refund.refund_id]

        with pytest.raises(ValueError, match="must not be empty"):
            get_refunds_by_status(db, "   ")
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_update_refund_status_and_missing_refund(db):
    customer, order, payment = _create_order_and_payment(
        db, "refund_update_001@example.com"
    )
    try:
        assert update_refund_status(db, 999999999, "under_review") is None

        refund = create_refund(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("300.00"),
                refund_reason="Late delivery",
            ),
        )
        updated = update_refund_status(db, refund.refund_id, "under_review")
        assert updated is not None
        assert updated.refund_status == "under_review"

        with pytest.raises(ValueError, match="must not be empty"):
            update_refund_status(db, refund.refund_id, "  ")

        with pytest.raises(ValueError, match="must not exceed 30"):
            update_refund_status(db, refund.refund_id, "x" * 31)

        with pytest.raises(ValueError, match="without authorized human approval"):
            update_refund_status(db, refund.refund_id, "executed")

        approval = HumanApproval(
            refund_id=refund.refund_id,
            reviewer_id="reviewer_01",
            decision="approved",
            comments="Verified and approved",
        )
        db.add(approval)
        db.commit()

        executed = update_refund_status(db, refund.refund_id, "executed")
        assert executed is not None
        assert executed.refund_status == "executed"
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_duplicate_refund_protection(db):
    customer, order, payment = _create_order_and_payment(
        db, "refund_dup_001@example.com"
    )
    try:
        first = create_refund(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("200.00"),
                refund_reason="First refund request",
            ),
        )
        with pytest.raises(ValueError, match="already exists"):
            create_refund(
                db,
                RefundRequestCreate(
                    order_id=order.order_id,
                    transaction_id=payment.transaction_id,
                    refund_amount=Decimal("200.00"),
                    refund_reason="Duplicate refund request",
                ),
            )

        update_refund_status(db, first.refund_id, "rejected")
        resubmitted = create_refund(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("200.00"),
                refund_reason="Resubmitted after rejection",
            ),
        )
        assert resubmitted.refund_id != first.refund_id
        assert resubmitted.refund_status == "pending"
    finally:
        _cleanup_customer_tree(db, customer.customer_id)
