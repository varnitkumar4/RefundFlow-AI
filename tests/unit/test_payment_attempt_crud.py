from decimal import Decimal
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError

from src.database.connection import SessionLocal
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import (
    create_payment_attempt,
    get_payment_attempt_by_id,
    get_payment_attempts_by_refund_id,
    update_payment_attempt_status,
)
from src.database.crud.refund import create_refund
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
from src.schemas.payment_attempt import PaymentAttemptCreate
from src.schemas.refund import RefundRequestCreate


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _create_refund_fixture(
    db,
    email: str,
    amount: Decimal = Decimal("500.00"),
) -> tuple[Customer, RefundRequest]:
    customer = create_customer(
        db,
        CustomerCreate(name="Attempt Test Customer", email=email),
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
    refund = create_refund(
        db,
        RefundRequestCreate(
            order_id=order.order_id,
            transaction_id=payment.transaction_id,
            refund_amount=amount,
            refund_reason="Damaged item",
        ),
    )
    return customer, refund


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


def test_create_payment_attempts_1_2_3_and_prevent_fourth(db):
    customer, refund = _create_refund_fixture(db, "attempt_123_001@example.com")
    try:
        attempt_1 = create_payment_attempt(
            db,
            PaymentAttemptCreate(
                refund_id=refund.refund_id,
                attempt_number=1,
                attempt_status="failed",
                failure_reason="Gateway timeout",
            ),
        )
        attempt_2 = create_payment_attempt(
            db,
            PaymentAttemptCreate(
                refund_id=refund.refund_id,
                attempt_number=2,
                attempt_status="failed",
                failure_reason="Upstream bank error",
            ),
        )
        attempt_3 = create_payment_attempt(
            db,
            PaymentAttemptCreate(
                refund_id=refund.refund_id,
                attempt_number=3,
                attempt_status="failed",
                failure_reason="Network reset",
            ),
        )
        assert [attempt_1.attempt_number, attempt_2.attempt_number, attempt_3.attempt_number] == [
            1,
            2,
            3,
        ]

        # Fourth attempt must be rejected even if CRUD is called directly.
        with pytest.raises(ValueError, match="maximum of 3 payment attempts"):
            create_payment_attempt(
                db,
                PaymentAttemptCreate(
                    refund_id=refund.refund_id,
                    attempt_number=3,
                    attempt_status="failed",
                ),
            )
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_create_payment_attempt_missing_refund_raises(db):
    with pytest.raises(ValueError, match="Refund request with id"):
        create_payment_attempt(
            db,
            PaymentAttemptCreate(
                refund_id=999999999,
                attempt_number=1,
                attempt_status="pending",
            ),
        )


def test_attempt_number_0_and_4_rejected(db):
    with pytest.raises(ValidationError):
        PaymentAttemptCreate(
            refund_id=1,
            attempt_number=0,
            attempt_status="failed",
        )

    with pytest.raises(ValidationError):
        PaymentAttemptCreate(
            refund_id=1,
            attempt_number=4,
            attempt_status="failed",
        )

    customer, refund = _create_refund_fixture(db, "attempt_bounds_001@example.com")
    try:
        with pytest.raises(ValueError, match="between 1 and 3"):
            create_payment_attempt(
                db,
                SimpleNamespace(
                    refund_id=refund.refund_id,
                    attempt_number=0,
                    attempt_status="failed",
                    failure_reason=None,
                ),
            )

        with pytest.raises(ValueError, match="between 1 and 3"):
            create_payment_attempt(
                db,
                SimpleNamespace(
                    refund_id=refund.refund_id,
                    attempt_number=4,
                    attempt_status="failed",
                    failure_reason=None,
                ),
            )
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_duplicate_attempt_number_rejected_and_db_constraint_active(db):
    customer, refund = _create_refund_fixture(db, "attempt_dup_001@example.com")
    try:
        create_payment_attempt(
            db,
            PaymentAttemptCreate(
                refund_id=refund.refund_id,
                attempt_number=1,
                attempt_status="failed",
                failure_reason="First timeout",
            ),
        )

        with pytest.raises(ValueError, match="already exists"):
            create_payment_attempt(
                db,
                PaymentAttemptCreate(
                    refund_id=refund.refund_id,
                    attempt_number=1,
                    attempt_status="failed",
                    failure_reason="Duplicate attempt 1",
                ),
            )

        # Verify database unique constraint still protects directly.
        raw_duplicate = PaymentAttempt(
            refund_id=refund.refund_id,
            attempt_number=1,
            attempt_status="failed",
        )
        db.add(raw_duplicate)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_get_payment_attempt_by_id_and_by_refund_id(db):
    customer, refund = _create_refund_fixture(db, "attempt_lookup_001@example.com")
    try:
        attempt_1 = create_payment_attempt(
            db,
            PaymentAttemptCreate(
                refund_id=refund.refund_id,
                attempt_number=1,
                attempt_status="failed",
                failure_reason="Timeout",
            ),
        )
        attempt_2 = create_payment_attempt(
            db,
            PaymentAttemptCreate(
                refund_id=refund.refund_id,
                attempt_number=2,
                attempt_status="succeeded",
            ),
        )

        fetched = get_payment_attempt_by_id(db, attempt_1.attempt_id)
        assert fetched is not None
        assert fetched.attempt_id == attempt_1.attempt_id
        assert get_payment_attempt_by_id(db, 999999999) is None

        attempts = get_payment_attempts_by_refund_id(db, refund.refund_id)
        assert [a.attempt_id for a in attempts] == [
            attempt_1.attempt_id,
            attempt_2.attempt_id,
        ]
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_update_payment_attempt_status_and_preserve_failure_reason(db):
    customer, refund = _create_refund_fixture(db, "attempt_update_001@example.com")
    try:
        assert update_payment_attempt_status(db, 999999999, "failed") is None

        attempt = create_payment_attempt(
            db,
            PaymentAttemptCreate(
                refund_id=refund.refund_id,
                attempt_number=1,
                attempt_status="processing",
                failure_reason="Initial gateway delay",
            ),
        )

        # Updating status without passing failure_reason preserves existing failure_reason.
        updated_same_reason = update_payment_attempt_status(
            db,
            attempt.attempt_id,
            attempt_status="retrying",
            failure_reason=None,
        )
        assert updated_same_reason is not None
        assert updated_same_reason.attempt_status == "retrying"
        assert updated_same_reason.failure_reason == "Initial gateway delay"

        # Passing an additional failure_reason appends to preserve prior history.
        updated_appended = update_payment_attempt_status(
            db,
            attempt.attempt_id,
            attempt_status="failed",
            failure_reason="Confirmed timeout",
        )
        assert updated_appended is not None
        assert updated_appended.attempt_status == "failed"
        assert (
            updated_appended.failure_reason
            == "Initial gateway delay | Confirmed timeout"
        )
    finally:
        _cleanup_customer_tree(db, customer.customer_id)
