from decimal import Decimal

import pytest

from src.database.connection import SessionLocal
from src.database.crud.approval import (
    create_approval,
    get_approval_by_id,
    get_approvals_by_refund_id,
    update_approval_decision,
)
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.refund import create_refund, get_refund_by_id
from src.database.models import (
    AuditLog,
    Customer,
    HumanApproval,
    Order,
    PaymentAttempt,
    PaymentTransaction,
    RefundRequest,
)
from src.schemas.approval import HumanApprovalCreate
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


def _authorized_only_admin(reviewer_id: str) -> bool:
    return reviewer_id in {"admin_01", "finance_lead"}


def _create_refund_fixture(
    db,
    email: str,
    amount: Decimal = Decimal("500.00"),
) -> tuple[Customer, RefundRequest]:
    customer = create_customer(
        db,
        CustomerCreate(name="Approval Test Customer", email=email),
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
            refund_reason="Product damaged on arrival",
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


def test_create_approval_pending_and_authorized_approved(db):
    customer_1, refund_1 = _create_refund_fixture(db, "approval_create_001@example.com")
    customer_2, refund_2 = _create_refund_fixture(db, "approval_create_002@example.com")
    try:
        pending = create_approval(
            db,
            HumanApprovalCreate(
                refund_id=refund_1.refund_id,
                reviewer_id="admin_01",
                decision="pending",
                comments="Queued for human review",
            ),
        )
        assert pending.approval_id is not None
        assert pending.refund_id == refund_1.refund_id
        assert pending.decision == "pending"
        assert pending.comments == "Queued for human review"

        approved = create_approval(
            db,
            HumanApprovalCreate(
                refund_id=refund_2.refund_id,
                reviewer_id="admin_01",
                decision="approved",
                comments="Verified invoice and photos",
            ),
            authorizer=_authorized_only_admin,
        )
        assert approved.approval_id is not None
        assert approved.decision == "approved"
        # Approval CRUD does not execute refunds directly.
        assert get_refund_by_id(db, refund_2.refund_id).refund_status == "pending"
    finally:
        _cleanup_customer_tree(db, customer_1.customer_id)
        _cleanup_customer_tree(db, customer_2.customer_id)


def test_create_approval_missing_refund_raises(db):
    with pytest.raises(ValueError, match="Refund request with id"):
        create_approval(
            db,
            HumanApprovalCreate(
                refund_id=999999999,
                reviewer_id="admin_01",
                decision="pending",
            ),
        )


def test_get_approval_by_id_and_by_refund_id(db):
    customer, refund = _create_refund_fixture(db, "approval_lookup_001@example.com")
    try:
        approval = create_approval(
            db,
            HumanApprovalCreate(
                refund_id=refund.refund_id,
                reviewer_id="admin_01",
                decision="need_evidence",
                comments="Need unboxing photo",
            ),
            authorizer=_authorized_only_admin,
        )
        fetched = get_approval_by_id(db, approval.approval_id)
        assert fetched is not None
        assert fetched.approval_id == approval.approval_id
        assert get_approval_by_id(db, 999999999) is None

        refund_approvals = get_approvals_by_refund_id(db, refund.refund_id)
        assert [a.approval_id for a in refund_approvals] == [approval.approval_id]
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_update_approval_decision_and_preserve_comments(db):
    customer, refund = _create_refund_fixture(db, "approval_update_001@example.com")
    try:
        approval = create_approval(
            db,
            HumanApprovalCreate(
                refund_id=refund.refund_id,
                reviewer_id="admin_01",
                decision="pending",
                comments="Initial triage",
            ),
        )

        need_evidence = update_approval_decision(
            db,
            approval.approval_id,
            decision="need_evidence",
            reviewer_id="admin_01",
            comments=None,
            authorizer=_authorized_only_admin,
        )
        assert need_evidence is not None
        assert need_evidence.decision == "need_evidence"
        assert need_evidence.comments == "Initial triage"

        approved = update_approval_decision(
            db,
            approval.approval_id,
            decision="approved",
            reviewer_id="admin_01",
            comments="Evidence verified",
            authorizer=_authorized_only_admin,
        )
        assert approved is not None
        assert approved.decision == "approved"
        assert approved.comments == "Initial triage | Evidence verified"
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_invalid_decision_and_missing_approval(db):
    customer, refund = _create_refund_fixture(db, "approval_invalid_001@example.com")
    try:
        assert (
            update_approval_decision(
                db,
                999999999,
                decision="approved",
                authorizer=_authorized_only_admin,
            )
            is None
        )

        with pytest.raises(ValueError, match="Invalid approval decision"):
            create_approval(
                db,
                HumanApprovalCreate(
                    refund_id=refund.refund_id,
                    reviewer_id="admin_01",
                    decision="auto_approve",
                ),
                authorizer=_authorized_only_admin,
            )

        approval = create_approval(
            db,
            HumanApprovalCreate(
                refund_id=refund.refund_id,
                reviewer_id="admin_01",
                decision="pending",
            ),
        )
        with pytest.raises(ValueError, match="Invalid approval decision"):
            update_approval_decision(
                db,
                approval.approval_id,
                decision="maybe",
                authorizer=_authorized_only_admin,
            )
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_duplicate_and_conflicting_approval_handling(db):
    customer, refund = _create_refund_fixture(db, "approval_dup_001@example.com")
    try:
        approval = create_approval(
            db,
            HumanApprovalCreate(
                refund_id=refund.refund_id,
                reviewer_id="admin_01",
                decision="pending",
            ),
        )

        with pytest.raises(ValueError, match="already has a pending approval"):
            create_approval(
                db,
                HumanApprovalCreate(
                    refund_id=refund.refund_id,
                    reviewer_id="admin_01",
                    decision="pending",
                ),
            )

        with pytest.raises(ValueError, match="update it instead"):
            create_approval(
                db,
                HumanApprovalCreate(
                    refund_id=refund.refund_id,
                    reviewer_id="admin_01",
                    decision="approved",
                ),
                authorizer=_authorized_only_admin,
            )

        update_approval_decision(
            db,
            approval.approval_id,
            decision="approved",
            authorizer=_authorized_only_admin,
        )

        with pytest.raises(ValueError, match="cannot be overwritten"):
            update_approval_decision(
                db,
                approval.approval_id,
                decision="rejected",
                authorizer=_authorized_only_admin,
            )

        with pytest.raises(ValueError, match="already has a finalized approval decision"):
            create_approval(
                db,
                HumanApprovalCreate(
                    refund_id=refund.refund_id,
                    reviewer_id="finance_lead",
                    decision="rejected",
                ),
                authorizer=_authorized_only_admin,
            )
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_reviewer_identity_and_authorization_boundary(db):
    customer, refund = _create_refund_fixture(db, "approval_auth_001@example.com")
    try:
        # Supplied reviewer_id alone without backend authorizer cannot approve.
        with pytest.raises(PermissionError, match="Backend reviewer authorization is required"):
            create_approval(
                db,
                HumanApprovalCreate(
                    refund_id=refund.refund_id,
                    reviewer_id="admin_01",
                    decision="approved",
                ),
            )

        # Unauthorized human reviewer cannot approve or reject.
        with pytest.raises(PermissionError, match="is not authorized"):
            create_approval(
                db,
                HumanApprovalCreate(
                    refund_id=refund.refund_id,
                    reviewer_id="intern_01",
                    decision="approved",
                ),
                authorizer=_authorized_only_admin,
            )

        # AI agent actors are blocked even if an authorizer would return True.
        with pytest.raises(PermissionError, match="AI or automated actors"):
            create_approval(
                db,
                HumanApprovalCreate(
                    refund_id=refund.refund_id,
                    reviewer_id="vira_ai",
                    decision="approved",
                ),
                authorizer=lambda _: True,
            )

        with pytest.raises(PermissionError, match="AI or automated actors"):
            create_approval(
                db,
                HumanApprovalCreate(
                    refund_id=refund.refund_id,
                    reviewer_id="agent_fraud",
                    decision="pending",
                ),
            )

        # Assigned reviewer identity mismatch on update is blocked.
        approval = create_approval(
            db,
            HumanApprovalCreate(
                refund_id=refund.refund_id,
                reviewer_id="admin_01",
                decision="pending",
            ),
        )
        with pytest.raises(PermissionError, match="does not match assigned reviewer"):
            update_approval_decision(
                db,
                approval.approval_id,
                decision="approved",
                reviewer_id="finance_lead",
                authorizer=_authorized_only_admin,
            )
    finally:
        _cleanup_customer_tree(db, customer.customer_id)
