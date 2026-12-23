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
    Order,
    PaymentAttempt,
    PaymentTransaction,
    RefundRequest,
)
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.schemas.refund import RefundRequestCreate
from src.services.approval_service import authorize_and_record_decision
from src.services.payment_gateway import MockPaymentGateway, execute_refund_payment
from src.services.refund_processing import process_refund_request
from src.services.refund_status import transition_refund_status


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


def _setup_processed_refund(
    db,
    email: str,
    amount: Decimal = Decimal("400.00"),
) -> tuple[Customer, int]:
    customer = create_customer(
        db,
        CustomerCreate(name="Gateway Int Customer", email=email),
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


def test_integration_successful_execution_and_duplicate_block(db):
    customer, refund_id = _setup_processed_refund(db, "gw_int_ok_001@example.com")
    try:
        authorize_and_record_decision(
            db,
            refund_id=refund_id,
            reviewer_id="admin_01",
            decision="approved",
            comments="Verified and approved",
            authorizer=_authorized_reviewers,
        )

        gateway = MockPaymentGateway(outcome="success")
        result = execute_refund_payment(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=gateway,
        )

        assert result.execution_status == "succeeded"
        assert result.refund_status == "executed"
        assert result.attempt_number == 1
        assert result.attempt_id is not None
        assert result.gateway_reference == f"MOCK-REF-{refund_id}-ATT-1"
        assert result.failure_reason is None
        assert len(gateway.invocations) == 1

        attempts = get_payment_attempts_by_refund_id(db, refund_id)
        assert len(attempts) == 1
        assert attempts[0].attempt_status == "succeeded"

        # Already successful refund / duplicate execution request must be blocked without calling gateway.
        dup_result = execute_refund_payment(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=gateway,
        )
        assert dup_result.execution_status == "blocked"
        assert len(gateway.invocations) == 1

        events = [l.event_type for l in get_audit_logs_by_refund_id(db, refund_id)]
        assert "PAYMENT_EXECUTION_SUCCEEDED" in events
        assert "IDEMPOTENCY_CONFLICT_DETECTED" in events
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_failed_and_exception_no_auto_retry_and_max_3_attempts(db):
    customer, refund_id = _setup_processed_refund(db, "gw_int_fail_001@example.com")
    try:
        authorize_and_record_decision(
            db,
            refund_id=refund_id,
            reviewer_id="admin_01",
            decision="approved",
            authorizer=_authorized_reviewers,
        )

        # Attempt 1: deterministic failure -> no auto retry.
        fail_gw = MockPaymentGateway(outcome="failure", failure_reason="Bank unavailable")
        res1 = execute_refund_payment(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=fail_gw,
        )
        assert res1.execution_status == "failed"
        assert res1.refund_status == "failed"
        assert res1.attempt_number == 1
        assert len(fail_gw.invocations) == 1
        assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 1

        # Attempt 2: gateway exception -> attempt outcome preserved as failed.
        err_gw = MockPaymentGateway(outcome="exception", exception_message="Gateway timeout")
        res2 = execute_refund_payment(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=err_gw,
        )
        assert res2.execution_status == "error"
        assert res2.refund_status == "failed"
        assert res2.attempt_number == 2
        assert "Gateway timeout" in (res2.failure_reason or "")
        assert len(err_gw.invocations) == 1

        # Attempt 3: failure -> 3 attempts recorded.
        res3 = execute_refund_payment(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=fail_gw,
        )
        assert res3.attempt_number == 3
        assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 3

        # Attempt 4 must be blocked without invoking gateway.
        ok_gw = MockPaymentGateway(outcome="success")
        res4 = execute_refund_payment(
            db,
            refund_id=refund_id,
            authorizer=_authorized_reviewers,
            gateway=ok_gw,
        )
        assert res4.execution_status == "blocked"
        assert "Maximum 3 payment attempts exhausted" in (res4.failure_reason or "")
        assert ok_gw.invocations == []

        events = [l.event_type for l in get_audit_logs_by_refund_id(db, refund_id)]
        assert "PAYMENT_EXECUTION_FAILED" in events
        assert "PAYMENT_EXECUTION_ERROR" in events
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_authorization_and_status_blocks(db):
    # 1. Missing approval
    c1 = create_customer(
        db,
        CustomerCreate(name="No Approval", email="gw_no_app_001@example.com"),
    )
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
    raw_refund = RefundRequest(
        order_id=o1.order_id,
        transaction_id=p1.transaction_id,
        refund_amount=Decimal("200.00"),
        refund_reason="Missing approval test",
        refund_status="pending",
    )
    db.add(raw_refund)
    db.commit()
    db.refresh(raw_refund)

    # 2. Pending approval
    c2, r2 = _setup_processed_refund(db, "gw_pend_app_001@example.com")

    # 3. Rejected approval
    c3, r3 = _setup_processed_refund(db, "gw_rej_app_001@example.com")
    authorize_and_record_decision(
        db,
        refund_id=r3,
        reviewer_id="admin_01",
        decision="rejected",
        authorizer=_authorized_reviewers,
    )

    # 4. Unauthorized reviewer (recorded with permissive authorizer, checked with strict authorizer)
    c4, r4 = _setup_processed_refund(db, "gw_unauth_rev_001@example.com")
    authorize_and_record_decision(
        db,
        refund_id=r4,
        reviewer_id="admin_01",
        decision="approved",
        authorizer=_authorized_reviewers,
    )

    # 5. Approved human decision but invalid refund status (manual_reconciliation)
    c5, r5 = _setup_processed_refund(db, "gw_bad_status_001@example.com")
    authorize_and_record_decision(
        db,
        refund_id=r5,
        reviewer_id="admin_01",
        decision="approved",
        authorizer=_authorized_reviewers,
    )
    transition_refund_status(
        db,
        refund_id=r5,
        target_status="manual_reconciliation",
        authorizer=_authorized_reviewers,
    )

    gw = MockPaymentGateway(outcome="success")
    try:
        with pytest.raises(PermissionError, match="No approved HumanApproval"):
            execute_refund_payment(db, raw_refund.refund_id, authorizer=_authorized_reviewers, gateway=gw)

        with pytest.raises(PermissionError, match="No approved HumanApproval"):
            execute_refund_payment(db, r2, authorizer=_authorized_reviewers, gateway=gw)

        with pytest.raises(PermissionError, match="No approved HumanApproval"):
            execute_refund_payment(db, r3, authorizer=_authorized_reviewers, gateway=gw)

        with pytest.raises(PermissionError, match="not authorized"):
            execute_refund_payment(db, r4, authorizer=lambda _rid: False, gateway=gw)

        with pytest.raises(PermissionError, match="AI or automated actors"):
            execute_refund_payment(
                db,
                r4,
                authorizer=_authorized_reviewers,
                gateway=gw,
                actor_id="agent_executor",
            )

        with pytest.raises(ValueError, match="does not permit payment execution"):
            execute_refund_payment(db, r5, authorizer=_authorized_reviewers, gateway=gw)

        assert gw.invocations == []
        assert get_refund_by_id(db, r4).refund_status == "approved"
    finally:
        _cleanup_customer_tree(db, c1.customer_id)
        _cleanup_customer_tree(db, c2.customer_id)
        _cleanup_customer_tree(db, c3.customer_id)
        _cleanup_customer_tree(db, c4.customer_id)
        _cleanup_customer_tree(db, c5.customer_id)


def test_integration_concurrent_duplicate_execution_protection(db):
    customer, refund_id = _setup_processed_refund(db, "gw_conc_001@example.com")
    try:
        authorize_and_record_decision(
            db,
            refund_id=refund_id,
            reviewer_id="admin_01",
            decision="approved",
            authorizer=_authorized_reviewers,
        )

        gateway = MockPaymentGateway(outcome="success")

        def _run_once():
            session = SessionLocal()
            try:
                return execute_refund_payment(
                    session,
                    refund_id=refund_id,
                    authorizer=_authorized_reviewers,
                    gateway=gateway,
                )
            finally:
                session.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_run_once)
            f2 = pool.submit(_run_once)
            results = [f1.result(), f2.result()]

        statuses = sorted(r.execution_status for r in results)
        assert statuses == ["blocked", "succeeded"]
        assert len(gateway.invocations) == 1
        assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 1
    finally:
        _cleanup_customer_tree(db, customer.customer_id)
