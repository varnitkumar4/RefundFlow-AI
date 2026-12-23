from decimal import Decimal

import pytest

from src.database.connection import SessionLocal
from src.database.crud.approval import get_approvals_by_refund_id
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
from src.services.refund_processing import process_refund_request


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
        CustomerCreate(name="Phase5 Int Customer", email=email),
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


def test_integration_eligible_refund_routed_to_human_review_no_execution(db):
    customer, order, payment = _create_customer_order_payment(
        db, "p5_eligible_001@example.com"
    )
    try:
        result = process_refund_request(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("250.00"),
                refund_reason="Damaged item",
                idempotency_key="p5-elig-001",
            ),
            customer_id=customer.customer_id,
            assigned_reviewer_id="admin_01",
            reviewer_authorizer=_authorized_reviewers,
            require_reviewer_authorization=True,
            policy_compliant=True,
        )

        assert result.refund_id is not None
        assert result.approval_id is not None
        assert result.processing_status == "pending_approval"
        assert result.refund_status == "pending_approval"
        assert result.eligibility_status == "eligible"
        assert result.verification_status == "verified"
        assert result.requires_human_review is True
        assert result.failure_codes == []

        # Must never auto-approve or auto-execute.
        refund_row = get_refund_by_id(db, result.refund_id)
        assert refund_row is not None
        assert refund_row.refund_status == "pending_approval"
        assert get_payment_attempts_by_refund_id(db, result.refund_id) == []

        approvals = get_approvals_by_refund_id(db, result.refund_id)
        assert len(approvals) == 1
        assert approvals[0].decision == "pending"

        events = [l.event_type for l in get_audit_logs_by_refund_id(db, result.refund_id)]
        assert "REFUND_ELIGIBILITY_EVALUATED" in events
        assert "REFUND_STATUS_TRANSITIONED" in events
        assert "REFUND_SENT_FOR_HUMAN_REVIEW" in events
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_policy_unavailable_routes_to_manual_review(db):
    customer, order, payment = _create_customer_order_payment(
        db, "p5_manual_001@example.com"
    )
    try:
        result = process_refund_request(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("200.00"),
                refund_reason="Not as described",
                idempotency_key="p5-manual-001",
            ),
            customer_id=customer.customer_id,
            assigned_reviewer_id="admin_01",
            policy_compliant=None,
        )

        assert result.refund_id is not None
        assert result.approval_id is not None
        assert result.processing_status == "manual_review_required"
        assert result.refund_status == "pending_approval"
        assert result.eligibility_status == "manual_review_required"
        assert result.requires_human_review is True
        assert "POLICY_UNAVAILABLE" in result.failure_codes

        events = [l.event_type for l in get_audit_logs_by_refund_id(db, result.refund_id)]
        assert "REFUND_ROUTED_TO_MANUAL_REVIEW" in events
        assert "REFUND_SENT_FOR_HUMAN_REVIEW" in events
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_ineligible_refund_routed_to_rejection(db):
    customer, order, payment = _create_customer_order_payment(
        db, "p5_inelig_001@example.com"
    )
    try:
        result = process_refund_request(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("200.00"),
                refund_reason="Changed mind past window",
                idempotency_key="p5-inelig-001",
            ),
            customer_id=customer.customer_id,
            policy_compliant=False,
            policy_reason="Policy violation: non-returnable item",
        )

        assert result.refund_id is not None
        assert result.approval_id is None
        assert result.processing_status == "rejected"
        assert result.refund_status == "rejected"
        assert result.eligibility_status == "ineligible"
        assert result.requires_human_review is False
        assert "POLICY_VIOLATION" in result.failure_codes

        events = [l.event_type for l in get_audit_logs_by_refund_id(db, result.refund_id)]
        assert "REFUND_MARKED_INELIGIBLE" in events
        assert "REFUND_ROUTED_TO_REJECTION" in events
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_invalid_order_and_payment_and_idempotency(db):
    customer, order, payment = _create_customer_order_payment(
        db, "p5_invalid_001@example.com", payment_status="pending"
    )
    customer_2, order_2, payment_2 = _create_customer_order_payment(
        db, "p5_dup_001@example.com", payment_status="completed"
    )
    created_system_logs: list[int] = []
    try:
        before_max = db.query(AuditLog.log_id).order_by(AuditLog.log_id.desc()).first()
        before_id = before_max[0] if before_max else 0

        # Invalid order
        bad_order = process_refund_request(
            db,
            RefundRequestCreate(
                order_id=999999999,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("100.00"),
                refund_reason="Missing order",
            ),
        )
        assert bad_order.processing_status == "rejected"
        assert bad_order.verification_status == "failed"
        assert bad_order.failure_codes == ["ORDER_NOT_FOUND"]

        # Invalid payment status (pending)
        bad_pay = process_refund_request(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("100.00"),
                refund_reason="Pending payment",
            ),
            customer_id=customer.customer_id,
        )
        assert bad_pay.processing_status == "rejected"
        assert bad_pay.verification_status == "failed"
        assert bad_pay.failure_codes == ["INVALID_PAYMENT_STATUS"]

        # Idempotent replay, conflict, and duplicate
        req = RefundRequestCreate(
            order_id=order_2.order_id,
            transaction_id=payment_2.transaction_id,
            refund_amount=Decimal("300.00"),
            refund_reason="Defective unit",
            idempotency_key="p5-idem-001",
        )
        first = process_refund_request(db, req, customer_id=customer_2.customer_id)
        assert first.refund_id is not None

        replay = process_refund_request(db, req, customer_id=customer_2.customer_id)
        assert replay.processing_status == "idempotent_replay"
        assert replay.is_idempotent_replay is True
        assert replay.refund_id == first.refund_id

        conflict = process_refund_request(
            db,
            RefundRequestCreate(
                order_id=order_2.order_id,
                transaction_id=payment_2.transaction_id,
                refund_amount=Decimal("350.00"),
                refund_reason="Defective unit",
                idempotency_key="p5-idem-001",
            ),
            customer_id=customer_2.customer_id,
        )
        assert conflict.processing_status == "idempotency_conflict"
        assert conflict.failure_codes == ["IDEMPOTENCY_CONFLICT"]

        dup = process_refund_request(
            db,
            RefundRequestCreate(
                order_id=order_2.order_id,
                transaction_id=payment_2.transaction_id,
                refund_amount=Decimal("300.00"),
                refund_reason="Defective unit",
                idempotency_key="p5-idem-002",
            ),
            customer_id=customer_2.customer_id,
        )
        assert dup.processing_status == "duplicate_blocked"
        assert dup.failure_codes == ["DUPLICATE_REFUND_EXISTS"]

        sys_logs = (
            db.query(AuditLog)
            .filter(AuditLog.log_id > before_id, AuditLog.refund_id.is_(None))
            .all()
        )
        created_system_logs.extend(l.log_id for l in sys_logs)
        assert any(l.event_type == "REFUND_MARKED_INELIGIBLE" for l in sys_logs)
    finally:
        if created_system_logs:
            db.query(AuditLog).filter(AuditLog.log_id.in_(created_system_logs)).delete(
                synchronize_session=False
            )
            db.commit()
        _cleanup_customer_tree(db, customer.customer_id)
        _cleanup_customer_tree(db, customer_2.customer_id)


def test_integration_missing_authorization_fails_before_creating_refund(db):
    customer, order, payment = _create_customer_order_payment(
        db, "p5_auth_001@example.com"
    )
    created_system_logs: list[int] = []
    try:
        before_max = db.query(AuditLog.log_id).order_by(AuditLog.log_id.desc()).first()
        before_id = before_max[0] if before_max else 0

        with pytest.raises(PermissionError):
            process_refund_request(
                db,
                RefundRequestCreate(
                    order_id=order.order_id,
                    transaction_id=payment.transaction_id,
                    refund_amount=Decimal("150.00"),
                    refund_reason="Missing auth test",
                ),
                customer_id=customer.customer_id,
                assigned_reviewer_id="admin_01",
                reviewer_authorizer=None,
                require_reviewer_authorization=True,
            )

        # Ensure no refund row was created when authorization failed.
        assert db.query(RefundRequest).filter(RefundRequest.order_id == order.order_id).all() == []

        sys_logs = (
            db.query(AuditLog)
            .filter(AuditLog.log_id > before_id, AuditLog.refund_id.is_(None))
            .all()
        )
        created_system_logs.extend(l.log_id for l in sys_logs)
        assert any(l.event_type == "APPROVAL_AUTHORIZATION_FAILED" for l in sys_logs)
    finally:
        if created_system_logs:
            db.query(AuditLog).filter(AuditLog.log_id.in_(created_system_logs)).delete(
                synchronize_session=False
            )
            db.commit()
        _cleanup_customer_tree(db, customer.customer_id)
