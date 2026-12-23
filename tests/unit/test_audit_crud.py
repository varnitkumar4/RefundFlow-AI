from decimal import Decimal

import pytest

from src.database.connection import SessionLocal
from src.database.crud import audit as audit_crud
from src.database.crud.audit import (
    create_audit_log,
    get_all_audit_logs,
    get_audit_log_by_id,
    get_audit_logs_by_event_type,
    get_audit_logs_by_refund_id,
)
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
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
from src.schemas.audit import AuditLogCreate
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


def _create_refund_fixture(
    db,
    email: str,
    amount: Decimal = Decimal("500.00"),
) -> tuple[Customer, RefundRequest]:
    customer = create_customer(
        db,
        CustomerCreate(name="Audit Test Customer", email=email),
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


def _cleanup_audit_logs_by_ids(db, log_ids: list[int]) -> None:
    if not log_ids:
        return
    db.rollback()
    db.query(AuditLog).filter(AuditLog.log_id.in_(log_ids)).delete(
        synchronize_session=False
    )
    db.commit()


def test_create_audit_log_with_refund_id(db):
    customer, refund = _create_refund_fixture(db, "audit_refund_001@example.com")
    try:
        log = create_audit_log(
            db,
            AuditLogCreate(
                refund_id=refund.refund_id,
                event_type="REFUND_CREATED",
                description="Refund request submitted by customer",
            ),
        )
        assert log.log_id is not None
        assert log.refund_id == refund.refund_id
        assert log.event_type == "REFUND_CREATED"
        assert log.description == "Refund request submitted by customer"
        assert log.created_at is not None
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_create_system_audit_log_without_refund_id(db):
    created_ids: list[int] = []
    try:
        log = create_audit_log(
            db,
            AuditLogCreate(
                refund_id=None,
                event_type="SYSTEM_STARTUP_TEST",
                description="System initialized cleanly",
            ),
        )
        created_ids.append(log.log_id)
        assert log.log_id is not None
        assert log.refund_id is None
        assert log.event_type == "SYSTEM_STARTUP_TEST"
    finally:
        _cleanup_audit_logs_by_ids(db, created_ids)


def test_create_audit_log_missing_refund_raises(db):
    with pytest.raises(ValueError, match="Refund request with id"):
        create_audit_log(
            db,
            AuditLogCreate(
                refund_id=999999999,
                event_type="REFUND_UPDATED",
                description="Should fail for missing refund",
            ),
        )


def test_get_audit_log_by_id_and_by_refund_id(db):
    customer, refund = _create_refund_fixture(db, "audit_lookup_001@example.com")
    try:
        log_1 = create_audit_log(
            db,
            AuditLogCreate(
                refund_id=refund.refund_id,
                event_type="REFUND_CREATED",
                description="Initial submission",
            ),
        )
        log_2 = create_audit_log(
            db,
            AuditLogCreate(
                refund_id=refund.refund_id,
                event_type="APPROVAL_REQUESTED",
                description="Routed to human reviewer",
            ),
        )

        fetched = get_audit_log_by_id(db, log_1.log_id)
        assert fetched is not None
        assert fetched.log_id == log_1.log_id
        assert get_audit_log_by_id(db, 999999999) is None

        refund_logs = get_audit_logs_by_refund_id(db, refund.refund_id)
        assert [entry.log_id for entry in refund_logs] == [log_1.log_id, log_2.log_id]
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_get_audit_logs_by_event_type(db):
    created_ids: list[int] = []
    unique_event = "AUDIT_UNIT_EVENT_TYPE_001"
    try:
        log_1 = create_audit_log(
            db,
            AuditLogCreate(
                event_type=unique_event,
                description="First test event",
            ),
        )
        log_2 = create_audit_log(
            db,
            AuditLogCreate(
                event_type=unique_event,
                description="Second test event",
            ),
        )
        created_ids.extend([log_1.log_id, log_2.log_id])

        results = get_audit_logs_by_event_type(db, unique_event)
        assert [entry.log_id for entry in results] == [log_1.log_id, log_2.log_id]

        with pytest.raises(ValueError, match="Event type must not be empty"):
            get_audit_logs_by_event_type(db, "   ")
    finally:
        _cleanup_audit_logs_by_ids(db, created_ids)


def test_get_all_audit_logs_ordering_and_pagination(db):
    created_ids: list[int] = []
    try:
        baseline_count = len(get_all_audit_logs(db, limit=1000, offset=0))

        for index in range(4):
            log = create_audit_log(
                db,
                AuditLogCreate(
                    event_type="AUDIT_PAGINATION_TEST",
                    description=f"Pagination event {index}",
                ),
            )
            created_ids.append(log.log_id)

        page_1 = get_all_audit_logs(db, limit=2, offset=baseline_count)
        page_2 = get_all_audit_logs(db, limit=2, offset=baseline_count + 2)

        assert [entry.log_id for entry in page_1] == created_ids[:2]
        assert [entry.log_id for entry in page_2] == created_ids[2:]

        all_entries = get_all_audit_logs(db, limit=1000, offset=0)
        created_entries = [e for e in all_entries if e.log_id in created_ids]
        assert [e.log_id for e in created_entries] == sorted(created_ids)
        assert all(
            (created_entries[i].created_at, created_entries[i].log_id)
            <= (created_entries[i + 1].created_at, created_entries[i + 1].log_id)
            for i in range(len(created_entries) - 1)
        )

        with pytest.raises(ValueError, match="Limit must be between"):
            get_all_audit_logs(db, limit=0)

        with pytest.raises(ValueError, match="Offset must be non-negative"):
            get_all_audit_logs(db, offset=-1)
    finally:
        _cleanup_audit_logs_by_ids(db, created_ids)


def test_audit_crud_is_append_only():
    mutating_exports = [
        name
        for name in dir(audit_crud)
        if name.startswith(("update_", "delete_"))
    ]
    assert mutating_exports == []
