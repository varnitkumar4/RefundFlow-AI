from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import pytest
from sqlalchemy.exc import IntegrityError

from src.database.connection import SessionLocal
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import create_payment_attempt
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
from src.services.approval_service import (
    authorize_and_record_decision,
    submit_for_human_review,
    verify_authorized_approval,
)
from src.services.idempotency_service import (
    DuplicateRefundError,
    IdempotencyConflictError,
    check_execution_idempotency,
    create_refund_idempotently,
)
from src.services.refund_eligibility import evaluate_refund_eligibility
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


def _create_customer_order_payment(
    db,
    email: str,
    amount: Decimal = Decimal("500.00"),
    payment_status: str = "completed",
) -> tuple[Customer, Order, PaymentTransaction]:
    customer = create_customer(
        db,
        CustomerCreate(name="Phase4 Int Customer", email=email),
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
            payment_status=payment_status,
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


def test_integration_eligibility_and_audit_trail(db):
    customer, order, payment = _create_customer_order_payment(
        db, "p4_elig_001@example.com"
    )
    created_system_logs: list[int] = []
    try:
        before_max = db.query(AuditLog.log_id).order_by(AuditLog.log_id.desc()).first()
        before_id = before_max[0] if before_max else 0

        manual = evaluate_refund_eligibility(
            db,
            order_id=order.order_id,
            transaction_id=payment.transaction_id,
            refund_amount=Decimal("250.00"),
            customer_id=customer.customer_id,
        )
        assert manual.eligibility_status == "manual_review_required"
        assert manual.requires_human_review is True

        eligible = evaluate_refund_eligibility(
            db,
            order_id=order.order_id,
            transaction_id=payment.transaction_id,
            refund_amount=Decimal("250.00"),
            customer_id=customer.customer_id,
            policy_compliant=True,
        )
        assert eligible.is_eligible is True
        assert eligible.eligibility_status == "eligible"

        new_logs = (
            db.query(AuditLog)
            .filter(AuditLog.log_id > before_id, AuditLog.refund_id.is_(None))
            .all()
        )
        created_system_logs.extend(l.log_id for l in new_logs)
        assert any(l.event_type == "REFUND_ELIGIBILITY_EVALUATED" for l in new_logs)
    finally:
        if created_system_logs:
            db.query(AuditLog).filter(AuditLog.log_id.in_(created_system_logs)).delete(
                synchronize_session=False
            )
            db.commit()
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_status_transitions_approval_and_completed_protection(db):
    customer, order, payment = _create_customer_order_payment(
        db, "p4_status_001@example.com"
    )
    try:
        created = create_refund_idempotently(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("300.00"),
                refund_reason="Damaged product",
                idempotency_key="p4-status-key-001",
            ),
            customer_id=customer.customer_id,
        )
        refund_id = created.refund.refund_id

        # Invalid jump directly from pending to executed or approved
        with pytest.raises(ValueError, match="Invalid refund status transition"):
            transition_refund_status(db, refund_id, "executed", authorizer=_authorized_reviewers)
        with pytest.raises(ValueError, match="Invalid refund status transition"):
            transition_refund_status(db, refund_id, "approved", authorizer=_authorized_reviewers)

        # Route to review -> under_review -> pending_approval
        submit_for_human_review(db, refund_id, reviewer_id="admin_01", comments="Needs approval")

        # Cannot approve without HumanApproval approved record
        with pytest.raises(PermissionError, match="without an approved HumanApproval record"):
            transition_refund_status(db, refund_id, "approved", authorizer=_authorized_reviewers)

        # Unauthorized reviewer cannot approve
        with pytest.raises(PermissionError, match="not authorized"):
            authorize_and_record_decision(
                db,
                refund_id=refund_id,
                reviewer_id="intern_01",
                decision="approved",
                authorizer=_authorized_reviewers,
            )

        # Authorized reviewer records decision -> transitions to approved (not executed)
        approval = authorize_and_record_decision(
            db,
            refund_id=refund_id,
            reviewer_id="admin_01",
            decision="approved",
            comments="Verified damage photos",
            authorizer=_authorized_reviewers,
        )
        assert approval.decision == "approved"

        ver_res = verify_authorized_approval(db, refund_id, authorizer=_authorized_reviewers)
        assert ver_res.is_authorized is True

        # Missing authorizer fails closed on execution transition
        with pytest.raises(PermissionError, match="authorization could not be verified"):
            transition_refund_status(db, refund_id, "executing", authorizer=None)

        # Authorized execution transitions succeed
        t1 = transition_refund_status(
            db, refund_id, "executing", authorizer=_authorized_reviewers
        )
        assert t1.new_status == "executing"
        t2 = transition_refund_status(
            db, refund_id, "completed", authorizer=_authorized_reviewers
        )
        assert t2.new_status == "completed"

        # Completed refund cannot return to pending or be executed again
        with pytest.raises(ValueError, match="Invalid refund status transition"):
            transition_refund_status(db, refund_id, "pending", authorizer=_authorized_reviewers)
        with pytest.raises(ValueError, match="Invalid refund status transition"):
            transition_refund_status(db, refund_id, "executed", authorizer=_authorized_reviewers)

        audit_events = [l.event_type for l in get_audit_logs_by_refund_id(db, refund_id)]
        assert "REFUND_SENT_FOR_HUMAN_REVIEW" in audit_events
        assert "APPROVAL_AUTHORIZATION_FAILED" in audit_events
        assert "APPROVAL_VERIFIED" in audit_events
        assert "INVALID_STATUS_TRANSITION_REJECTED" in audit_events
        assert "REFUND_STATUS_TRANSITIONED" in audit_events
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_idempotency_replay_conflict_duplicate_and_db_constraint(db):
    customer, order, payment = _create_customer_order_payment(
        db, "p4_idem_001@example.com"
    )
    try:
        payload = RefundRequestCreate(
            order_id=order.order_id,
            transaction_id=payment.transaction_id,
            refund_amount=Decimal("200.00"),
            refund_reason="Wrong size",
            idempotency_key="p4-idem-key-001",
        )
        first = create_refund_idempotently(db, payload, customer_id=customer.customer_id)
        assert first.created is True
        assert first.is_idempotent_replay is False

        replay = create_refund_idempotently(db, payload, customer_id=customer.customer_id)
        assert replay.created is False
        assert replay.is_idempotent_replay is True
        assert replay.refund.refund_id == first.refund.refund_id

        # Same idempotency key with different payload triggers conflict
        with pytest.raises(IdempotencyConflictError):
            create_refund_idempotently(
                db,
                RefundRequestCreate(
                    order_id=order.order_id,
                    transaction_id=payment.transaction_id,
                    refund_amount=Decimal("250.00"),
                    refund_reason="Wrong size",
                    idempotency_key="p4-idem-key-001",
                ),
                customer_id=customer.customer_id,
            )

        # Different idempotency key on same active transaction triggers duplicate protection
        with pytest.raises(DuplicateRefundError):
            create_refund_idempotently(
                db,
                RefundRequestCreate(
                    order_id=order.order_id,
                    transaction_id=payment.transaction_id,
                    refund_amount=Decimal("200.00"),
                    refund_reason="Wrong size",
                    idempotency_key="p4-idem-key-002",
                ),
                customer_id=customer.customer_id,
            )

        # Database partial unique index also rejects direct active duplicate insert
        raw_dup = RefundRequest(
            order_id=order.order_id,
            transaction_id=payment.transaction_id,
            refund_amount=Decimal("100.00"),
            refund_reason="Direct SQL bypass attempt",
            refund_status="pending",
        )
        db.add(raw_dup)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        audit_events = [
            l.event_type for l in get_audit_logs_by_refund_id(db, first.refund.refund_id)
        ]
        assert "IDEMPOTENCY_REPLAY" in audit_events
        assert "IDEMPOTENCY_CONFLICT_DETECTED" in audit_events
        assert "DUPLICATE_REFUND_DETECTED" in audit_events
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_concurrent_duplicate_refund_requests(db):
    customer, order, payment = _create_customer_order_payment(
        db, "p4_concurrent_001@example.com"
    )
    try:
        def _submit(key: str):
            session = SessionLocal()
            try:
                return create_refund_idempotently(
                    session,
                    RefundRequestCreate(
                        order_id=order.order_id,
                        transaction_id=payment.transaction_id,
                        refund_amount=Decimal("300.00"),
                        refund_reason="Concurrent test",
                        idempotency_key=key,
                    ),
                    customer_id=customer.customer_id,
                )
            finally:
                session.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_submit, "p4-conc-key-1")
            f2 = pool.submit(_submit, "p4-conc-key-2")
            outcomes = []
            for fut in (f1, f2):
                try:
                    outcomes.append(("ok", fut.result()))
                except DuplicateRefundError as exc:
                    outcomes.append(("dup", exc))

        ok_count = sum(1 for tag, _ in outcomes if tag == "ok")
        dup_count = sum(1 for tag, _ in outcomes if tag == "dup")
        assert ok_count == 1
        assert dup_count == 1
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_execution_idempotency_and_retry_exhaustion(db):
    customer, order, payment = _create_customer_order_payment(
        db, "p4_exec_idem_001@example.com"
    )
    try:
        created = create_refund_idempotently(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("400.00"),
                refund_reason="Execution idempotency check",
            ),
        )
        refund_id = created.refund.refund_id

        # Blocked before approval
        pre_approval = check_execution_idempotency(
            db, refund_id, authorizer=_authorized_reviewers
        )
        assert pre_approval.can_execute is False

        authorize_and_record_decision(
            db,
            refund_id=refund_id,
            reviewer_id="finance_lead",
            decision="approved",
            authorizer=_authorized_reviewers,
        )

        # Blocked when authorizer is None (fail-closed)
        no_auth = check_execution_idempotency(db, refund_id, authorizer=None)
        assert no_auth.can_execute is False

        # Allowed after approval -> attempt 1
        attempt1_check = check_execution_idempotency(
            db, refund_id, authorizer=_authorized_reviewers
        )
        assert attempt1_check.can_execute is True
        assert attempt1_check.next_attempt_number == 1

        # Record 3 failed attempts -> 4th execution must be blocked
        for idx in (1, 2, 3):
            create_payment_attempt(
                db,
                PaymentAttemptCreate(
                    refund_id=refund_id,
                    attempt_number=idx,
                    attempt_status="failed",
                    failure_reason=f"Timeout {idx}",
                ),
            )

        exhausted = check_execution_idempotency(
            db, refund_id, authorizer=_authorized_reviewers
        )
        assert exhausted.can_execute is False
        assert "Maximum 3 payment attempts exhausted" in exhausted.reason

        # Completed refund cannot execute again
        transition_refund_status(
            db, refund_id, "completed", authorizer=_authorized_reviewers
        )
        completed_check = check_execution_idempotency(
            db, refund_id, authorizer=_authorized_reviewers
        )
        assert completed_check.can_execute is False
    finally:
        _cleanup_customer_tree(db, customer.customer_id)
