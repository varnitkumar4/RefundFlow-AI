from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import pytest

from src.database.connection import SessionLocal
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import (
    create_payment_attempt,
    get_payment_attempts_by_refund_id,
)
from src.database.crud.refund import get_refund_by_id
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
from src.services.approval_service import authorize_and_record_decision
from src.services.payment_gateway import (
    MockPaymentGateway,
    PaymentGatewayResponse,
)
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


def _authorized_reviewers(reviewer_id: str) -> bool:
    return reviewer_id in {"admin_01", "finance_lead"}


def _setup_approved_refund(db, email: str, amount: Decimal = Decimal("400.00")) -> tuple[Customer, int]:
    customer = create_customer(
        db,
        CustomerCreate(name="Retry Int Customer", email=email),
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
    authorize_and_record_decision(
        db,
        refund_id=processed.refund_id,
        reviewer_id="admin_01",
        decision="approved",
        comments="Approved for payout",
        authorizer=_authorized_reviewers,
    )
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


def test_integration_first_attempt_succeeds_and_blocks_subsequent_retry(db):
    customer, refund_id = _setup_approved_refund(db, "retry_int_ok_001@example.com")
    try:
        gw = MockPaymentGateway(outcome="success")
        res = process_refund_with_retry(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=gw,
        )
        assert res.retry_status == "succeeded"
        assert res.attempts_used == 1
        assert res.requires_manual_reconciliation is False
        assert res.execution_result is not None
        assert res.execution_result.gateway_reference == f"MOCK-REF-{refund_id}-ATT-1"

        blocked = process_refund_with_retry(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=gw,
        )
        assert blocked.retry_status == "blocked"
        assert len(gw.invocations) == 1
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_three_definite_failures_exhaust_and_block_fourth(db):
    customer, refund_id = _setup_approved_refund(db, "retry_int_3fail_001@example.com")
    try:
        fail_gw = MockPaymentGateway(outcome="failure", failure_reason="Bank declined")

        # Attempt 1
        r1 = process_refund_with_retry(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=fail_gw,
        )
        assert r1.retry_status == "retry_available"
        assert r1.attempts_used == 1
        assert r1.next_attempt_number == 2
        assert r1.requires_manual_reconciliation is False

        # Attempt 2
        r2 = process_refund_with_retry(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=fail_gw,
        )
        assert r2.retry_status == "retry_available"
        assert r2.attempts_used == 2
        assert r2.next_attempt_number == 3
        assert r2.requires_manual_reconciliation is False

        # Attempt 3 -> exhausted + routed to manual_reconciliation
        r3 = process_refund_with_retry(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=fail_gw,
        )
        assert r3.retry_status == "exhausted"
        assert r3.attempts_used == 3
        assert r3.next_attempt_number is None
        assert r3.refund_status == "manual_reconciliation"
        assert r3.requires_manual_reconciliation is True

        # Fourth attempt must be blocked without calling gateway
        ok_gw = MockPaymentGateway(outcome="success")
        r4 = process_refund_with_retry(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=ok_gw,
        )
        assert r4.retry_status == "manual_reconciliation_required"
        assert r4.requires_manual_reconciliation is True
        assert ok_gw.invocations == []
        assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 3

        events = [l.event_type for l in get_audit_logs_by_refund_id(db, refund_id)]
        assert "PAYMENT_RETRY_ELIGIBLE" in events
        assert "PAYMENT_RETRY_EXHAUSTED" in events
        assert "MANUAL_RECONCILIATION_REQUIRED" in events
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_gateway_exception_and_ambiguous_outcome_never_retried(db):
    c1, r1 = _setup_approved_refund(db, "retry_int_exc_001@example.com")
    c2, r2 = _setup_approved_refund(db, "retry_int_amb_001@example.com")
    c3, r3 = _setup_approved_refund(db, "retry_int_proc_001@example.com")
    try:
        # 1. Gateway exception on attempt 1 -> classified as unknown outcome, not retried.
        exc_gw = MockPaymentGateway(outcome="exception", exception_message="Gateway timeout")
        res1 = process_refund_with_retry(
            db,
            refund_id=r1,
            authorizer=_authorized_reviewers,
            gateway=exc_gw,
        )
        assert res1.retry_status == "manual_reconciliation_required"
        assert res1.requires_manual_reconciliation is True
        assert res1.refund_status == "manual_reconciliation"

        ok_gw = MockPaymentGateway(outcome="success")
        res1_again = process_refund_with_retry(
            db,
            refund_id=r1,
            authorizer=_authorized_reviewers,
            gateway=ok_gw,
        )
        assert res1_again.retry_status == "manual_reconciliation_required"
        assert ok_gw.invocations == []

        # 2. Ambiguous provider_status="unknown" -> unknown outcome, not retried.
        amb_gw = MockPaymentGateway(
            outcome_resolver=lambda _req: PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason="Indeterminate downstream status",
            )
        )
        res2 = process_refund_with_retry(
            db,
            refund_id=r2,
            authorizer=_authorized_reviewers,
            gateway=amb_gw,
        )
        assert res2.retry_status == "manual_reconciliation_required"
        assert res2.requires_manual_reconciliation is True
        assert res2.refund_status == "manual_reconciliation"
        assert get_payment_attempts_by_refund_id(db, r2)[0].attempt_status == "unknown"

        # 3. Existing unresolved 'processing' attempt in DB blocks retry.
        transition_refund_status(db, r3, "executing", authorizer=_authorized_reviewers)
        transition_refund_status(db, r3, "failed", authorizer=_authorized_reviewers)
        create_payment_attempt(
            db,
            PaymentAttemptCreate(
                refund_id=r3,
                attempt_number=1,
                attempt_status="processing",
            ),
        )
        res3 = process_refund_with_retry(
            db,
            refund_id=r3,
            authorizer=_authorized_reviewers,
            gateway=ok_gw,
        )
        assert res3.retry_status == "manual_reconciliation_required"
        assert res3.requires_manual_reconciliation is True
        assert ok_gw.invocations == []

        events = [l.event_type for l in get_audit_logs_by_refund_id(db, r1)]
        assert "UNKNOWN_PAYMENT_OUTCOME_DETECTED" in events
        assert "MANUAL_RECONCILIATION_REQUIRED" in events
    finally:
        _cleanup_customer_tree(db, c1.customer_id)
        _cleanup_customer_tree(db, c2.customer_id)
        _cleanup_customer_tree(db, c3.customer_id)


def test_integration_authorization_guards_on_retry(db):
    c1 = create_customer(db, CustomerCreate(name="No App", email="retry_noapp_001@example.com"))
    o1 = create_order(db, OrderCreate(customer_id=c1.customer_id, total_amount=Decimal("200.00")))
    p1 = create_payment(
        db,
        PaymentTransactionCreate(
            order_id=o1.order_id,
            payment_amount=Decimal("200.00"),
            payment_status="completed",
            payment_method="UPI",
        ),
    )
    raw = RefundRequest(
        order_id=o1.order_id,
        transaction_id=p1.transaction_id,
        refund_amount=Decimal("200.00"),
        refund_reason="No approval",
        refund_status="pending",
    )
    db.add(raw)
    db.commit()
    db.refresh(raw)

    c2, r2 = _setup_approved_refund(db, "retry_unauth_001@example.com")
    gw = MockPaymentGateway(outcome="success")
    try:
        with pytest.raises(PermissionError, match="No approved HumanApproval"):
            process_refund_with_retry(db, raw.refund_id, authorizer=_authorized_reviewers, gateway=gw)

        with pytest.raises(PermissionError, match="not authorized"):
            process_refund_with_retry(db, r2, authorizer=lambda _rid: False, gateway=gw)

        with pytest.raises(PermissionError, match="AI or automated actors"):
            process_refund_with_retry(
                db,
                r2,
                authorizer=_authorized_reviewers,
                gateway=gw,
                actor_id="agent_retrier",
            )

        assert gw.invocations == []
        assert get_refund_by_id(db, r2).refund_status == "approved"
    finally:
        _cleanup_customer_tree(db, c1.customer_id)
        _cleanup_customer_tree(db, c2.customer_id)


def test_integration_concurrent_retries_cannot_allocate_duplicate_attempts(db):
    customer, refund_id = _setup_approved_refund(db, "retry_conc_001@example.com")
    try:
        # Simulate Attempt 1 already failed definitely, now 2 workers race to execute Attempt 2.
        fail_gw = MockPaymentGateway(outcome="failure", failure_reason="Temporary outage")
        first = process_refund_with_retry(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=fail_gw,
        )
        assert first.attempts_used == 1
        assert first.retry_status == "retry_available"

        retry_gw = MockPaymentGateway(outcome="failure", failure_reason="Still failing")

        def _race_retry():
            session = SessionLocal()
            try:
                return process_refund_with_retry(
                    session,
                    refund_id=refund_id,
                    authorizer=_authorized_reviewers,
                    gateway=retry_gw,
                )
            finally:
                session.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_race_retry)
            f2 = pool.submit(_race_retry)
            results = [f1.result(), f2.result()]

        statuses = sorted(r.retry_status for r in results)
        assert statuses == ["blocked", "retry_available"]
        attempts = get_payment_attempts_by_refund_id(db, refund_id)
        assert [a.attempt_number for a in attempts] == [1, 2]
    finally:
        _cleanup_customer_tree(db, customer.customer_id)
