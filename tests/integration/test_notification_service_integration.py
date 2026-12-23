from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import pytest

from src.database.connection import SessionLocal
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import get_refund_by_id
from src.database.models import (
    AuditLog,
    Customer,
    HumanApproval,
    Notification,
    Order,
    PaymentAttempt,
    PaymentTransaction,
    ReconciliationCase,
    RefundRequest,
)
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.schemas.refund import RefundRequestCreate
from src.services.approval_service import authorize_and_record_decision
from src.services.notification_service import (
    MockEmailNotificationProvider,
    get_notification_by_id,
    get_notifications_by_refund_id,
    send_refund_notification,
)
from src.services.payment_gateway import MockPaymentGateway, execute_refund_payment
from src.services.refund_processing import process_refund_request
from src.services.refund_status import transition_refund_status
from src.services.retry_management import process_refund_with_retry


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _authorizer(reviewer_id: str) -> bool:
    return reviewer_id in {"admin_01", "finance_lead"}


def _setup_processed_refund(
    db,
    email: str,
    amount: Decimal = Decimal("400.00"),
) -> tuple[Customer, int]:
    customer = create_customer(
        db,
        CustomerCreate(name="Notification Customer", email=email),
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
    processed = process_refund_request(
        db,
        RefundRequestCreate(
            order_id=order.order_id,
            transaction_id=payment.transaction_id,
            refund_amount=amount,
            refund_reason="Damaged item",
        ),
        customer_id=customer.customer_id,
        assigned_reviewer_id="admin_01",
        policy_compliant=True,
    )
    assert processed.refund_id is not None
    return customer, processed.refund_id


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
            db.query(Notification).filter(
                Notification.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(ReconciliationCase).filter(
                ReconciliationCase.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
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


def test_integration_all_lifecycle_notifications_and_no_side_effects(db):
    c_ok, r_ok = _setup_processed_refund(db, "notif_ok_001@example.com")
    c_rej, r_rej = _setup_processed_refund(db, "notif_rej_001@example.com")
    c_fail, r_fail = _setup_processed_refund(db, "notif_fail_001@example.com")
    provider = MockEmailNotificationProvider(outcome="success")

    try:
        # 1-2: Received and Pending Approval
        n_recv = send_refund_notification(db, r_ok, "REFUND_REQUEST_RECEIVED", provider=provider)
        n_pend = send_refund_notification(db, r_ok, "REFUND_PENDING_APPROVAL", provider=provider)
        assert n_recv.delivery_status == "delivered"
        assert n_pend.delivery_status == "delivered"

        # REFUND_APPROVED & REFUND_COMPLETED must be blocked before approval/payment.
        with pytest.raises(ValueError, match="without an approved decision"):
            send_refund_notification(db, r_ok, "REFUND_APPROVED", provider=provider)
        with pytest.raises(ValueError, match="status is"):
            send_refund_notification(db, r_ok, "REFUND_COMPLETED", provider=provider)

        # 3: Approved (does not claim money has arrived; no status modification)
        authorize_and_record_decision(
            db,
            refund_id=r_ok,
            reviewer_id="admin_01",
            decision="approved",
            comments="Internal confidential reviewer note",
            authorizer=_authorizer,
        )
        n_app = send_refund_notification(db, r_ok, "REFUND_APPROVED", provider=provider)
        assert n_app.delivery_status == "delivered"
        assert "Internal confidential" not in n_app.message
        assert "admin_01" not in n_app.message
        assert get_refund_by_id(db, r_ok).refund_status == "approved"
        assert get_payment_attempts_by_refund_id(db, r_ok) == []

        # 5 & 9: Payment Succeeded and Refund Completed
        execute_refund_payment(
            db,
            refund_id=r_ok,
            authorizer=_authorizer,
            gateway=MockPaymentGateway(outcome="success"),
        )
        n_pay_ok = send_refund_notification(db, r_ok, "PAYMENT_EXECUTION_SUCCEEDED", provider=provider)
        n_comp = send_refund_notification(db, r_ok, "REFUND_COMPLETED", provider=provider)
        assert n_pay_ok.delivery_status == "delivered"
        assert n_comp.delivery_status == "delivered"
        assert get_refund_by_id(db, r_ok).refund_status == "executed"

        # 4: Rejected
        authorize_and_record_decision(
            db,
            refund_id=r_rej,
            reviewer_id="admin_01",
            decision="rejected",
            authorizer=_authorizer,
        )
        n_rej = send_refund_notification(db, r_rej, "REFUND_REJECTED", provider=provider)
        assert n_rej.delivery_status == "delivered"

        # 6, 7, 8: Payment Failure, Manual Reconciliation, Finance Escalation
        authorize_and_record_decision(
            db,
            refund_id=r_fail,
            reviewer_id="admin_01",
            decision="approved",
            authorizer=_authorizer,
        )
        process_refund_with_retry(
            db,
            refund_id=r_fail,
            authorizer=_authorizer,
            gateway=MockPaymentGateway(outcome="failure", failure_reason="Bank down"),
        )
        n_pay_fail = send_refund_notification(
            db,
            r_fail,
            "PAYMENT_EXECUTION_FAILED",
            provider=provider,
            attempt_number=1,
        )
        n_retry_avail = send_refund_notification(
            db,
            r_fail,
            "PAYMENT_RETRY_AVAILABLE",
            provider=provider,
            attempt_number=1,
        )
        n_rec = send_refund_notification(db, r_fail, "MANUAL_RECONCILIATION_REQUIRED", provider=provider)
        n_esc = send_refund_notification(db, r_fail, "FINANCE_ESCALATION", provider=provider)
        assert all(
            item.delivery_status == "delivered"
            for item in (n_pay_fail, n_retry_avail, n_rec, n_esc)
        )
        # Ensure notifications did not trigger a second payment attempt or change refund status.
        assert len(get_payment_attempts_by_refund_id(db, r_fail)) == 1
        assert get_refund_by_id(db, r_fail).refund_status == "failed"

        history = get_notifications_by_refund_id(db, r_ok)
        assert len(history) == 5
        assert get_notification_by_id(db, n_comp.notification_id) is not None

        audit_events = [l.event_type for l in get_audit_logs_by_refund_id(db, r_ok)]
        assert "CUSTOMER_NOTIFICATION_CREATED" in audit_events
        assert "CUSTOMER_NOTIFICATION_DELIVERED" in audit_events
    finally:
        _cleanup_customer_tree(db, c_ok.customer_id)
        _cleanup_customer_tree(db, c_rej.customer_id)
        _cleanup_customer_tree(db, c_fail.customer_id)


def test_integration_provider_failure_exception_and_idempotency(db):
    c1, r1 = _setup_processed_refund(db, "notif_fail_prov_001@example.com")
    c2, r2 = _setup_processed_refund(db, "notif_exc_prov_001@example.com")
    try:
        fail_provider = MockEmailNotificationProvider(
            outcome="failure",
            failure_reason="SMTP 550 mailbox unavailable",
        )
        res_fail = send_refund_notification(
            db,
            r1,
            "REFUND_REQUEST_RECEIVED",
            provider=fail_provider,
        )
        assert res_fail.delivery_status == "failed"
        assert res_fail.delivered_at is None
        assert res_fail.provider_reference is None
        assert "550" in (res_fail.failure_reason or "")
        assert len(fail_provider.sent_requests) == 1

        # Repeated call for same logical event must be blocked as duplicate (no auto-resend).
        dup = send_refund_notification(
            db,
            r1,
            "REFUND_REQUEST_RECEIVED",
            provider=MockEmailNotificationProvider(outcome="success"),
        )
        assert dup.is_duplicate is True
        assert dup.is_new_notification is False
        assert dup.notification_id == res_fail.notification_id
        assert dup.delivery_status == "failed"

        # Provider exception produces 'unknown' delivery_status and logs failure audit event.
        exc_provider = MockEmailNotificationProvider(
            outcome="exception",
            exception_message="Email transport timeout",
        )
        res_exc = send_refund_notification(
            db,
            r2,
            "REFUND_PENDING_APPROVAL",
            provider=exc_provider,
        )
        assert res_exc.delivery_status == "unknown"
        assert res_exc.delivered_at is None
        assert "Email transport timeout" in (res_exc.failure_reason or "")

        events_r1 = [l.event_type for l in get_audit_logs_by_refund_id(db, r1)]
        assert "CUSTOMER_NOTIFICATION_FAILED" in events_r1
        assert "CUSTOMER_NOTIFICATION_DUPLICATE_BLOCKED" in events_r1
        # Customer email must never be leaked into audit descriptions.
        assert all("notif_fail_prov_001@example.com" not in l.description for l in get_audit_logs_by_refund_id(db, r1))
    finally:
        _cleanup_customer_tree(db, c1.customer_id)
        _cleanup_customer_tree(db, c2.customer_id)


def test_integration_concurrent_duplicate_notifications_blocked(db):
    customer, refund_id = _setup_processed_refund(db, "notif_conc_001@example.com")
    provider = MockEmailNotificationProvider(outcome="success")
    try:
        def _send():
            session = SessionLocal()
            try:
                return send_refund_notification(
                    session,
                    refund_id=refund_id,
                    event_type="REFUND_REQUEST_RECEIVED",
                    provider=provider,
                )
            finally:
                session.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_send)
            f2 = pool.submit(_send)
            results = [f1.result(), f2.result()]

        assert len({r.notification_id for r in results}) == 1
        assert sorted(r.is_duplicate for r in results) == [False, True]
        assert len(get_notifications_by_refund_id(db, refund_id)) == 1
    finally:
        _cleanup_customer_tree(db, customer.customer_id)
