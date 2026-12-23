from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import pytest

from src.database.connection import SessionLocal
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
    ReconciliationCase,
    RefundRequest,
)
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.schemas.refund import RefundRequestCreate
from src.services.approval_service import authorize_and_record_decision
from src.services.manual_reconciliation import (
    ReconciliationDecision,
    add_investigation_note,
    assign_reconciliation_case,
    create_or_get_reconciliation_case,
    escalate_to_finance,
    get_reconciliation_case_by_id,
    get_reconciliation_case_history,
    record_verified_payment_outcome,
    resolve_reconciliation_case,
)
from src.services.payment_gateway import (
    MockPaymentGateway,
    PaymentGatewayResponse,
    execute_refund_payment,
)
from src.services.refund_processing import process_refund_request
from src.services.retry_management import process_refund_with_retry


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _finance_authorizer(reviewer_id: str) -> bool:
    return reviewer_id in {"admin_01", "finance_lead", "finance_mgr"}


def _setup_approved_refund(
    db,
    email: str,
    amount: Decimal = Decimal("400.00"),
) -> tuple[Customer, int]:
    customer = create_customer(
        db,
        CustomerCreate(name="Reconciliation Test Customer", email=email),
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
        comments="Approved for refund payout",
        authorizer=_finance_authorizer,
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


def test_integration_unknown_outcome_case_workflow_and_payment_succeeded_resolution(db):
    customer, refund_id = _setup_approved_refund(db, "rec_succ_001@example.com")
    try:
        # Simulate gateway timeout -> unknown outcome -> manual_reconciliation.
        exc_gw = MockPaymentGateway(outcome="exception", exception_message="Gateway timeout")
        retry_res = process_refund_with_retry(
            db,
            refund_id=refund_id,
            authorizer=_finance_authorizer,
            gateway=exc_gw,
        )
        assert retry_res.retry_status == "manual_reconciliation_required"

        created = create_or_get_reconciliation_case(
            db,
            refund_id=refund_id,
            reason="GATEWAY_TIMEOUT",
        )
        assert created.is_new_case is True
        assert created.reconciliation_status == "open"
        assert created.attempts_used == 1

        # Duplicate active case creation prevented -> returns same case.
        duplicate = create_or_get_reconciliation_case(
            db,
            refund_id=refund_id,
            reason="UNKNOWN_PAYMENT_OUTCOME",
        )
        assert duplicate.is_new_case is False
        assert duplicate.case_id == created.case_id

        # Assign, add investigation notes, record verified outcome.
        assigned = assign_reconciliation_case(
            db,
            case_id=created.case_id,
            reviewer_id="finance_lead",
            authorizer=_finance_authorizer,
        )
        assert assigned.assigned_reviewer_id == "finance_lead"
        assert assigned.reconciliation_status == "assigned"

        noted = add_investigation_note(
            db,
            case_id=created.case_id,
            reviewer_id="finance_lead",
            note="Checked settlement report with bank.",
            authorizer=_finance_authorizer,
        )
        assert noted.reconciliation_status == "investigating"
        assert "[finance_lead] Checked settlement report with bank." in (
            noted.investigation_notes or ""
        )

        verified = record_verified_payment_outcome(
            db,
            case_id=created.case_id,
            reviewer_id="finance_lead",
            verified_outcome="payment_succeeded",
            gateway_reference="BANK-SETTLED-999",
            authorizer=_finance_authorizer,
        )
        assert verified.verified_outcome == "payment_succeeded"
        assert verified.gateway_reference == "BANK-SETTLED-999"

        resolved = resolve_reconciliation_case(
            db,
            case_id=created.case_id,
            reviewer_id="finance_lead",
            decision=ReconciliationDecision(
                decision="payment_succeeded",
                gateway_reference="BANK-SETTLED-999",
                notes="Confirmed settled in bank ledger.",
            ),
            authorizer=_finance_authorizer,
        )
        assert resolved.reconciliation_status == "resolved"
        assert resolved.refund_status == "completed"
        assert resolved.retry_permitted is False

        # Further execution or retry must remain permanently blocked.
        ok_gw = MockPaymentGateway(outcome="success")
        exec_after = execute_refund_payment(
            db,
            refund_id=refund_id,
            authorizer=_finance_authorizer,
            gateway=ok_gw,
        )
        assert exec_after.execution_status == "blocked"
        assert ok_gw.invocations == []

        history = get_reconciliation_case_history(db, refund_id)
        assert len(history.cases) == 1
        assert len(history.attempts) == 1
        event_types = [e.event_type for e in history.audit_events]
        assert "RECONCILIATION_CASE_CREATED" in event_types
        assert "RECONCILIATION_CASE_ASSIGNED" in event_types
        assert "RECONCILIATION_NOTE_ADDED" in event_types
        assert "GATEWAY_OUTCOME_VERIFIED" in event_types
        assert "RECONCILIATION_APPROVED" in event_types
        assert "RECONCILIATION_CASE_RESOLVED" in event_types
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_verified_failure_allows_retry_when_lt_3_without_auto_retry(db):
    customer, refund_id = _setup_approved_refund(db, "rec_fail_lt3_001@example.com")
    try:
        exc_gw = MockPaymentGateway(outcome="exception", exception_message="Timeout")
        process_refund_with_retry(
            db,
            refund_id=refund_id,
            authorizer=_finance_authorizer,
            gateway=exc_gw,
        )
        case = create_or_get_reconciliation_case(
            db,
            refund_id=refund_id,
            reason="GATEWAY_TIMEOUT",
        )

        resolved = resolve_reconciliation_case(
            db,
            case_id=case.case_id,
            reviewer_id="finance_lead",
            decision=ReconciliationDecision(
                decision="payment_failed",
                notes="Confirmed gateway never created transaction.",
            ),
            authorizer=_finance_authorizer,
        )
        assert resolved.reconciliation_status == "resolved"
        assert resolved.refund_status == "failed"
        assert resolved.retry_permitted is True
        # Reconciliation itself must NOT create a second attempt or call gateway.
        assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 1
        assert get_refund_by_id(db, refund_id).refund_status == "failed"
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_three_exhausted_attempts_retained_and_escalated(db):
    customer, refund_id = _setup_approved_refund(db, "rec_exhaust_001@example.com")
    try:
        fail_gw = MockPaymentGateway(outcome="failure", failure_reason="Bank offline")
        for _ in range(3):
            process_refund_with_retry(
                db,
                refund_id=refund_id,
                authorizer=_finance_authorizer,
                gateway=fail_gw,
            )

        case = create_or_get_reconciliation_case(
            db,
            refund_id=refund_id,
            reason="PAYMENT_ATTEMPTS_EXHAUSTED",
        )
        assert case.attempts_used == 3

        resolved = resolve_reconciliation_case(
            db,
            case_id=case.case_id,
            reviewer_id="finance_mgr",
            decision=ReconciliationDecision(
                decision="payment_failed",
                notes="Confirmed all 3 attempts failed.",
            ),
            authorizer=_finance_authorizer,
        )
        assert resolved.reconciliation_status == "escalated"
        assert resolved.refund_status == "escalated_to_finance"
        assert resolved.retry_permitted is False

        # Fourth attempt must still be impossible.
        ok_gw = MockPaymentGateway(outcome="success")
        blocked_retry = process_refund_with_retry(
            db,
            refund_id=refund_id,
            authorizer=_finance_authorizer,
            gateway=ok_gw,
        )
        assert blocked_retry.retry_status == "manual_reconciliation_required"
        assert ok_gw.invocations == []
        assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 3
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_unknown_outcome_remains_open_and_authorization_enforced(db):
    customer, refund_id = _setup_approved_refund(db, "rec_unk_001@example.com")
    try:
        exc_gw = MockPaymentGateway(outcome="exception", exception_message="Ambiguous")
        process_refund_with_retry(
            db,
            refund_id=refund_id,
            authorizer=_finance_authorizer,
            gateway=exc_gw,
        )
        case = create_or_get_reconciliation_case(
            db,
            refund_id=refund_id,
            reason="AMBIGUOUS_GATEWAY_RESPONSE",
        )

        # Missing / unauthorized / AI actor rejected.
        with pytest.raises(PermissionError):
            resolve_reconciliation_case(
                db,
                case_id=case.case_id,
                reviewer_id="finance_lead",
                decision="unknown_escalate",
                authorizer=None,
            )
        with pytest.raises(PermissionError):
            resolve_reconciliation_case(
                db,
                case_id=case.case_id,
                reviewer_id="intern_01",
                decision="unknown_escalate",
                authorizer=_finance_authorizer,
            )
        with pytest.raises(PermissionError):
            escalate_to_finance(
                db,
                case_id=case.case_id,
                reviewer_id="vira_ai",
                escalation_reason="AI attempt",
                authorizer=lambda _: True,
            )

        # Keep unknown outcome open & escalate.
        kept = resolve_reconciliation_case(
            db,
            case_id=case.case_id,
            reviewer_id="finance_lead",
            decision=ReconciliationDecision(
                decision="unknown_escalate",
                notes="Awaiting acquiring bank confirmation.",
            ),
            authorizer=_finance_authorizer,
        )
        assert kept.reconciliation_status == "escalated"
        assert kept.refund_status == "escalated_to_finance"
        assert kept.retry_permitted is False

        fetched = get_reconciliation_case_by_id(db, case.case_id)
        assert fetched is not None
        assert fetched.reconciliation_status == "escalated"

        history = get_reconciliation_case_history(db, refund_id)
        event_types = [e.event_type for e in history.audit_events]
        assert "UNAUTHORIZED_RECONCILIATION_ATTEMPT" in event_types
        assert "FINANCE_ESCALATION_INITIATED" in event_types
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_concurrent_duplicate_case_creation_protection(db):
    customer, refund_id = _setup_approved_refund(db, "rec_conc_001@example.com")
    try:
        exc_gw = MockPaymentGateway(outcome="exception", exception_message="Timeout")
        process_refund_with_retry(
            db,
            refund_id=refund_id,
            authorizer=_finance_authorizer,
            gateway=exc_gw,
        )

        def _create_case():
            session = SessionLocal()
            try:
                return create_or_get_reconciliation_case(
                    session,
                    refund_id=refund_id,
                    reason="GATEWAY_TIMEOUT",
                )
            finally:
                session.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_create_case)
            f2 = pool.submit(_create_case)
            results = [f1.result(), f2.result()]

        assert len({r.case_id for r in results}) == 1
        assert sorted(r.is_new_case for r in results) == [False, True]
        assert (
            db.query(ReconciliationCase)
            .filter(ReconciliationCase.refund_id == refund_id)
            .count()
            == 1
        )
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_reject_reconciliation_blocks_unresolved_unknown_outcomes(db):
    c1, r1 = _setup_approved_refund(db, "rec_rej_unk_001@example.com")
    c2, r2 = _setup_approved_refund(db, "rec_rej_ok_001@example.com")
    try:
        # Unknown/ambiguous outcome cannot be closed as 'rejected' without verification.
        amb_gw = MockPaymentGateway(
            outcome_resolver=lambda _req: PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                failure_reason="Ambiguous response",
            )
        )
        process_refund_with_retry(
            db,
            refund_id=r1,
            authorizer=_finance_authorizer,
            gateway=amb_gw,
        )
        case1 = create_or_get_reconciliation_case(
            db,
            refund_id=r1,
            reason="AMBIGUOUS_GATEWAY_RESPONSE",
        )
        with pytest.raises(ValueError, match="unresolved payment attempt outcome"):
            resolve_reconciliation_case(
                db,
                case_id=case1.case_id,
                reviewer_id="finance_lead",
                decision="reject_reconciliation",
                authorizer=_finance_authorizer,
            )

        # Definite exhausted failures CAN be closed via reject_reconciliation if finance rejects.
        fail_gw = MockPaymentGateway(outcome="failure", failure_reason="Bank offline")
        for _ in range(3):
            process_refund_with_retry(
                db,
                refund_id=r2,
                authorizer=_finance_authorizer,
                gateway=fail_gw,
            )
        case2 = create_or_get_reconciliation_case(
            db,
            refund_id=r2,
            reason="PAYMENT_ATTEMPTS_EXHAUSTED",
        )
        rejected = resolve_reconciliation_case(
            db,
            case_id=case2.case_id,
            reviewer_id="finance_mgr",
            decision="reject_reconciliation",
            authorizer=_finance_authorizer,
        )
        assert rejected.reconciliation_status == "rejected"
        assert rejected.refund_status == "rejected"
    finally:
        _cleanup_customer_tree(db, c1.customer_id)
        _cleanup_customer_tree(db, c2.customer_id)


def test_integration_payment_succeeded_from_failed_refund_blocks_reexecution(db):
    customer, refund_id = _setup_approved_refund(db, "rec_from_fail_001@example.com")
    try:
        # Direct gateway exception via execute_refund_payment leaves refund in 'failed'.
        exc_gw = MockPaymentGateway(outcome="exception", exception_message="Timeout")
        exec_res = execute_refund_payment(
            db,
            refund_id=refund_id,
            authorizer=_finance_authorizer,
            gateway=exc_gw,
        )
        assert exec_res.refund_status == "failed"

        case = create_or_get_reconciliation_case(
            db,
            refund_id=refund_id,
            reason="GATEWAY_TIMEOUT",
        )
        resolved = resolve_reconciliation_case(
            db,
            case_id=case.case_id,
            reviewer_id="finance_lead",
            decision=ReconciliationDecision(
                decision="payment_succeeded",
                gateway_reference="SETTLED-AFTER-TIMEOUT-1",
            ),
            authorizer=_finance_authorizer,
        )
        assert resolved.reconciliation_status == "resolved"
        assert resolved.refund_status == "completed"

        ok_gw = MockPaymentGateway(outcome="success")
        assert (
            execute_refund_payment(
                db,
                refund_id=refund_id,
                authorizer=_finance_authorizer,
                gateway=ok_gw,
            ).execution_status
            == "blocked"
        )
        assert (
            process_refund_with_retry(
                db,
                refund_id=refund_id,
                authorizer=_finance_authorizer,
                gateway=ok_gw,
            ).retry_status
            == "blocked"
        )
        assert ok_gw.invocations == []
    finally:
        _cleanup_customer_tree(db, customer.customer_id)
