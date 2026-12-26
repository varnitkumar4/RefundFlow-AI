"""Unit tests for data classification, retention policy invariants, and safe anonymization."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import (
    CustomerIdentityConflictError,
    create_customer,
    get_customer_by_id,
    get_or_create_customer_by_oidc_sub,
)
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import create_payment_attempt
from src.database.crud.refund import create_refund
from src.database.models import (
    AuditLog,
    Base,
    HumanApproval,
    Notification,
    Order,
    PaymentAttempt,
    PaymentTransaction,
    RefundRequest,
    WorkflowThread,
)
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.schemas.payment_attempt import PaymentAttemptCreate
from src.schemas.refund import RefundRequestCreate
from src.services.audit_service import record_audit_event
from src.services.privacy_retention import (
    EVENT_CUSTOMER_ANONYMIZATION_DRY_RUN,
    EVENT_CUSTOMER_PII_ANONYMIZED,
    RetentionPolicyConfig,
    anonymize_customer_pii,
    cleanup_terminal_workflow_checkpoints,
    evaluate_customer_anonymization_eligibility,
    get_data_classification_inventory,
)


@pytest.fixture
def sqlite_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        yield db, Session
    finally:
        db.close()
        engine.dispose()


def test_data_classification_and_retention_policy_invariants():
    inventory = get_data_classification_inventory()
    names = {item.storage_name for item in inventory}
    expected = {
        "customers",
        "orders",
        "payment_transactions",
        "refund_requests",
        "human_approvals",
        "payment_attempts",
        "reconciliation_cases",
        "audit_logs",
        "notifications",
        "workflow_threads",
        "langgraph_checkpoints",
        "api_rate_limits",
        "operational_alerts",
        "ops_metric_aggregates",
        "chromadb_policies",
        "runtime_logs",
    }
    assert expected.issubset(names)

    cust_entry = next(x for x in inventory if x.storage_name == "customers")
    assert cust_entry.contains_direct_pii is True
    assert cust_entry.contains_contact_details is True
    assert cust_entry.anonymizable_on_approved_request is True
    assert cust_entry.deletable_after_retention is False

    audit_entry = next(x for x in inventory if x.storage_name == "audit_logs")
    assert audit_entry.contains_financial_audit_data is True
    assert audit_entry.deletable_after_retention is False

    # Policy structural invariants: legal_policy_approved defaults to False; ledgers/audits locked
    default_cfg = RetentionPolicyConfig()
    assert default_cfg.legal_policy_approved is False
    assert default_cfg.preserve_financial_ledger is True
    assert default_cfg.preserve_audit_logs is True


def test_anonymization_authorization_dry_run_and_active_workflow_protection(sqlite_db):
    db, _ = sqlite_db
    cust = create_customer(
        db,
        CustomerCreate(name="Privacy Alice", email="privacy.alice@example.com"),
    )
    order = create_order(db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("60.00")))
    pay = create_payment(
        db,
        PaymentTransactionCreate(
            order_id=order.order_id,
            payment_amount=Decimal("60.00"),
            payment_method="card",
            payment_status="completed",
        ),
    )
    refund = create_refund(
        db,
        RefundRequestCreate(
            order_id=order.order_id,
            transaction_id=pay.transaction_id,
            refund_amount=Decimal("60.00"),
            refund_reason="Damaged sleeve on arrival",
            idempotency_key=f"priv-u1-{uuid.uuid4().hex[:6]}",
        ),
    )
    # Refund is currently 'pending' (active workflow)
    elig_active = evaluate_customer_anonymization_eligibility(db, cust.customer_id)
    assert elig_active.eligible is False
    assert refund.refund_id in elig_active.active_refund_ids

    # Unauthorized actor & AI actor fail closed
    with pytest.raises(PermissionError):
        anonymize_customer_pii(
            db,
            customer_id=cust.customer_id,
            actor_id="ai_agent",
            authorizer=lambda _a: True,
            dry_run=True,
        )
    with pytest.raises(PermissionError):
        anonymize_customer_pii(
            db,
            customer_id=cust.customer_id,
            actor_id="rogue_admin",
            authorizer=lambda aid: aid == "privacy_officer",
            dry_run=True,
        )

    # Active refund blocks anonymization even for authorized actor
    with pytest.raises(ValueError, match="active or non-terminal"):
        anonymize_customer_pii(
            db,
            customer_id=cust.customer_id,
            actor_id="privacy_officer",
            authorizer=lambda aid: aid == "privacy_officer",
            dry_run=True,
        )

    # Complete refund + record financial ledger + notification + terminal thread
    refund.refund_status = "executed"
    db.add(
        HumanApproval(
            refund_id=refund.refund_id,
            reviewer_id="alice_rev",
            decision="approved",
            comments="Approved return",
        )
    )
    db.commit()
    create_payment_attempt(
        db,
        PaymentAttemptCreate(
            refund_id=refund.refund_id,
            attempt_number=1,
            attempt_status="succeeded",
        ),
    )
    db.add(
        Notification(
            refund_id=refund.refund_id,
            customer_id=cust.customer_id,
            event_type="REFUND_COMPLETED",
            idempotency_key=f"n-{refund.refund_id}",
            recipient="privacy.alice@example.com",
            subject="Refund Completed",
            message="Hello Privacy Alice, your refund succeeded.",
            delivery_status="delivered",
        )
    )
    db.add(
        WorkflowThread(
            thread_id="tid-term-1",
            refund_id=refund.refund_id,
            customer_id=cust.customer_id,
            workflow_status="payment_succeeded",
        )
    )
    record_audit_event(
        db,
        event_type="TEST_AUDIT",
        description="Initial refund financial event",
        refund_id=refund.refund_id,
    )
    db.commit()

    # Non-dry-run blocked when legal_policy_approved=False
    with pytest.raises(PermissionError, match="legal_policy_approved"):
        anonymize_customer_pii(
            db,
            customer_id=cust.customer_id,
            actor_id="privacy_officer",
            authorizer=lambda aid: aid == "privacy_officer",
            policy_config=RetentionPolicyConfig(legal_policy_approved=False),
            dry_run=False,
        )

    # Dry-run succeeds with ZERO PII mutation and records audit log
    dry_res = anonymize_customer_pii(
        db,
        customer_id=cust.customer_id,
        actor_id="privacy_officer",
        authorizer=lambda aid: aid == "privacy_officer",
        dry_run=True,
    )
    assert dry_res.dry_run is True
    assert dry_res.executed is False
    assert dry_res.notifications_targeted == 1
    assert dry_res.terminal_threads_targeted == 1
    assert get_customer_by_id(db, cust.customer_id).email == "privacy.alice@example.com"
    assert db.query(AuditLog).filter(AuditLog.event_type == EVENT_CUSTOMER_ANONYMIZATION_DRY_RUN).count() == 1

    # Approved execution redacts customer + notification PII while preserving all ledger + audit rows
    approved_cfg = RetentionPolicyConfig(
        legal_policy_approved=True,
        policy_reference="CORP-PRIV-2026-01",
    )
    exec_res = anonymize_customer_pii(
        db,
        customer_id=cust.customer_id,
        actor_id="privacy_officer",
        authorizer=lambda aid: aid == "privacy_officer",
        policy_config=approved_cfg,
        dry_run=False,
    )
    assert exec_res.executed is True
    db.expire_all()
    refetched = get_customer_by_id(db, cust.customer_id)
    assert refetched.name.startswith("Anonymized Customer ")
    assert refetched.email.endswith("@redacted.invalid")
    assert "privacy.alice" not in refetched.email

    notif = db.query(Notification).filter(Notification.customer_id == cust.customer_id).first()
    assert notif.recipient.endswith("@redacted.invalid")
    assert "[REDACTED Notification #" in notif.subject
    assert "[REDACTED" in notif.message

    # Financial ledger and audit history preserved intact
    assert db.query(Order).filter(Order.customer_id == cust.customer_id).count() == 1
    assert db.query(PaymentTransaction).filter(PaymentTransaction.order_id == order.order_id).count() == 1
    assert db.query(RefundRequest).filter(RefundRequest.refund_id == refund.refund_id).count() == 1
    assert db.query(HumanApproval).filter(HumanApproval.refund_id == refund.refund_id).count() == 1
    assert db.query(PaymentAttempt).filter(PaymentAttempt.refund_id == refund.refund_id).count() == 1
    assert len(get_audit_logs_by_refund_id(db, refund.refund_id)) >= 1
    anon_audit = db.query(AuditLog).filter(AuditLog.event_type == EVENT_CUSTOMER_PII_ANONYMIZED).first()
    assert anon_audit is not None
    assert "privacy.alice@example.com" not in anon_audit.description


def test_checkpoint_retention_dry_run_and_active_protection(sqlite_db):
    db, sf = sqlite_db
    cust = create_customer(
        db,
        CustomerCreate(name="Retain User", email="retain.user@example.com"),
    )
    o1 = create_order(db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("20.00")))
    p1 = create_payment(
        db,
        PaymentTransactionCreate(
            order_id=o1.order_id, payment_amount=Decimal("20.00"), payment_method="card", payment_status="completed"
        ),
    )
    r_done = create_refund(
        db,
        RefundRequestCreate(
            order_id=o1.order_id,
            transaction_id=p1.transaction_id,
            refund_amount=Decimal("20.00"),
            refund_reason="Done return",
            idempotency_key="ret-done-1",
        ),
    )
    r_done.refund_status = "completed"

    o2 = create_order(db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("30.00")))
    p2 = create_payment(
        db,
        PaymentTransactionCreate(
            order_id=o2.order_id, payment_amount=Decimal("30.00"), payment_method="card", payment_status="completed"
        ),
    )
    r_active = create_refund(
        db,
        RefundRequestCreate(
            order_id=o2.order_id,
            transaction_id=p2.transaction_id,
            refund_amount=Decimal("30.00"),
            refund_reason="Active return",
            idempotency_key="ret-active-1",
        ),
    )
    r_active.refund_status = "pending_approval"

    old_ts = datetime.now(timezone.utc) - timedelta(days=45)
    db.add(
        WorkflowThread(
            thread_id="tid-old-closed",
            refund_id=r_done.refund_id,
            customer_id=cust.customer_id,
            workflow_status="completed",
            created_at=old_ts,
            updated_at=old_ts,
        )
    )
    db.add(
        WorkflowThread(
            thread_id="tid-old-active",
            refund_id=r_active.refund_id,
            customer_id=cust.customer_id,
            workflow_status="awaiting_human_approval",
            created_at=old_ts,
            updated_at=old_ts,
        )
    )
    db.commit()

    dry = cleanup_terminal_workflow_checkpoints(
        session_factory=sf,
        actor_id="privacy_officer",
        authorizer=lambda aid: aid == "privacy_officer",
        policy_config=RetentionPolicyConfig(resolved_checkpoint_prune_after_days=30),
        dry_run=True,
    )
    assert dry.eligible_count == 1 and dry.pruned_count == 0

    pruned = cleanup_terminal_workflow_checkpoints(
        session_factory=sf,
        actor_id="privacy_officer",
        authorizer=lambda aid: aid == "privacy_officer",
        policy_config=RetentionPolicyConfig(legal_policy_approved=True, resolved_checkpoint_prune_after_days=30),
        dry_run=False,
    )
    assert pruned.pruned_count == 1
    assert db.query(WorkflowThread).filter(WorkflowThread.thread_id == "tid-old-closed").first() is None
    assert db.query(WorkflowThread).filter(WorkflowThread.thread_id == "tid-old-active").first() is not None
    # Refund row preserved even after checkpoint thread pruned
    assert db.query(RefundRequest).filter(RefundRequest.refund_id == r_done.refund_id).first() is not None


def test_free_text_modes_rollback_alert_cleanup_and_no_log_pii_leakage(sqlite_db, monkeypatch, caplog):
    from src.database.models import OperationalAlertRecord, ReconciliationCase
    from src.services import privacy_retention as pr_mod
    from src.services.privacy_retention import cleanup_expired_operational_alerts

    db, sf = sqlite_db
    cust = create_customer(
        db,
        CustomerCreate(name="Jane Residual", email="jane.residual@example.com"),
    )
    order = create_order(db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("99.00")))
    pay = create_payment(
        db,
        PaymentTransactionCreate(
            order_id=order.order_id, payment_amount=Decimal("99.00"), payment_method="card", payment_status="completed"
        ),
    )
    refund = create_refund(
        db,
        RefundRequestCreate(
            order_id=order.order_id,
            transaction_id=pay.transaction_id,
            refund_amount=Decimal("99.00"),
            refund_reason="Jane Residual requested refund, call 555-867-5309 or jane.residual@example.com",
            idempotency_key=f"ft-{uuid.uuid4().hex[:6]}",
        ),
    )
    refund.refund_status = "completed"
    ap = HumanApproval(
        refund_id=refund.refund_id,
        reviewer_id="alice_rev",
        decision="approved",
        comments="Spoke with Jane Residual at 555-867-5309",
    )
    rc = ReconciliationCase(
        refund_id=refund.refund_id,
        order_id=order.order_id,
        customer_id=cust.customer_id,
        reconciliation_reason="UNKNOWN_PAYMENT_OUTCOME",
        reconciliation_status="resolved",
        gateway_reference="GW-PRESERVE-99",
        investigation_notes="Contacted jane.residual@example.com about bank trace",
        verified_outcome="payment_succeeded",
        resolution_decision="payment_succeeded",
        resolved_by="fin_bob",
    )
    notif = Notification(
        refund_id=refund.refund_id,
        customer_id=cust.customer_id,
        event_type="REFUND_COMPLETED",
        idempotency_key=f"n-ft-{refund.refund_id}",
        recipient="jane.residual@example.com",
        subject="Refund for Jane Residual",
        message="Hello Jane Residual",
        delivery_status="delivered",
    )
    wt = WorkflowThread(
        thread_id="tid-rollback-check",
        refund_id=refund.refund_id,
        customer_id=cust.customer_id,
        workflow_status="completed",
    )
    db.add_all([ap, rc, notif, wt])
    db.commit()

    # 1. Failed anonymization mid-flight rolls back ALL customer/notification/free-text edits atomically
    def _boom(_db, _tids):
        raise RuntimeError("Simulated checkpoint cleanup crash")

    monkeypatch.setattr(pr_mod, "_delete_langgraph_thread_checkpoints", _boom)
    with pytest.raises(RuntimeError, match="Simulated checkpoint cleanup crash"):
        anonymize_customer_pii(
            db,
            customer_id=cust.customer_id,
            actor_id="privacy_officer",
            authorizer=lambda aid: aid == "privacy_officer",
            policy_config=RetentionPolicyConfig(
                legal_policy_approved=True,
                free_text_anonymization_mode="redact_pii_patterns",
            ),
            dry_run=False,
        )
    db.expire_all()
    assert get_customer_by_id(db, cust.customer_id).email == "jane.residual@example.com"
    assert db.query(Notification).filter(Notification.refund_id == refund.refund_id).one().subject == "Refund for Jane Residual"
    assert "jane.residual@example.com" in db.query(RefundRequest).filter(RefundRequest.refund_id == refund.refund_id).one().refund_reason

    # 2. Restore normal helper & execute redact_pii_patterns cleanly while verifying zero PII in logs
    monkeypatch.undo()
    caplog.clear()
    with caplog.at_level("INFO"):
        res_scrub = anonymize_customer_pii(
            db,
            customer_id=cust.customer_id,
            actor_id="privacy_officer",
            authorizer=lambda aid: aid == "privacy_officer",
            policy_config=RetentionPolicyConfig(
                legal_policy_approved=True,
                free_text_anonymization_mode="redact_pii_patterns",
                policy_reference="PRIV-SCRUB-2026",
            ),
            dry_run=False,
        )
    assert res_scrub.executed is True
    assert res_scrub.free_text_fields_redacted == 3
    db.expire_all()
    r_after = db.query(RefundRequest).filter(RefundRequest.refund_id == refund.refund_id).one()
    ap_after = db.query(HumanApproval).filter(HumanApproval.refund_id == refund.refund_id).one()
    rc_after = db.query(ReconciliationCase).filter(ReconciliationCase.refund_id == refund.refund_id).one()
    n_after = db.query(Notification).filter(Notification.refund_id == refund.refund_id).one()

    for txt in (r_after.refund_reason, ap_after.comments or "", rc_after.investigation_notes or ""):
        assert "Jane Residual" not in txt
        assert "jane.residual@example.com" not in txt
        assert "555-867-5309" not in txt
    assert n_after.subject.startswith("[REDACTED Notification #")
    assert r_after.refund_amount == Decimal("99.00")
    assert rc_after.gateway_reference == "GW-PRESERVE-99"
    assert "Jane Residual" not in caplog.text
    assert "jane.residual@example.com" not in caplog.text

    # 3. Alert retention maintenance: dry-run, legal approval guard, AI guard, active protection
    old_ts = datetime.now(timezone.utc) - timedelta(days=120)
    db.add(
        OperationalAlertRecord(
            alert_type="DATABASE_UNAVAILABLE",
            severity="critical",
            dedup_key="alert-old-delivered",
            component="api.database",
            summary="Old resolved alert",
            delivery_status="delivered",
            created_at=old_ts,
        )
    )
    db.add(
        OperationalAlertRecord(
            alert_type="PAYMENT_OUTCOME_UNKNOWN",
            severity="critical",
            dedup_key="alert-old-pending",
            component="payment_gateway",
            summary="Still pending delivery",
            delivery_status="pending",
            created_at=old_ts,
        )
    )
    db.commit()

    with pytest.raises(PermissionError):
        cleanup_expired_operational_alerts(
            session_factory=sf,
            actor_id="ai_agent",
            authorizer=lambda _a: True,
            dry_run=True,
        )
    with pytest.raises(PermissionError, match="legal_policy_approved"):
        cleanup_expired_operational_alerts(
            session_factory=sf,
            actor_id="privacy_officer",
            authorizer=lambda aid: aid == "privacy_officer",
            policy_config=RetentionPolicyConfig(legal_policy_approved=False),
            dry_run=False,
        )
    dry_alerts = cleanup_expired_operational_alerts(
        session_factory=sf,
        actor_id="privacy_officer",
        authorizer=lambda aid: aid == "privacy_officer",
        policy_config=RetentionPolicyConfig(operational_alert_retention_days=90),
        dry_run=True,
    )
    assert dry_alerts.eligible_count == 1 and dry_alerts.pruned_count == 0
    pruned_alerts = cleanup_expired_operational_alerts(
        session_factory=sf,
        actor_id="privacy_officer",
        authorizer=lambda aid: aid == "privacy_officer",
        policy_config=RetentionPolicyConfig(
            legal_policy_approved=True,
            operational_alert_retention_days=90,
        ),
        dry_run=False,
    )
    assert pruned_alerts.pruned_count == 1
    assert db.query(OperationalAlertRecord).filter_by(dedup_key="alert-old-delivered").first() is None
    assert db.query(OperationalAlertRecord).filter_by(dedup_key="alert-old-pending").first() is not None


def test_anonymize_customer_redacts_oidc_sub_and_blocks_reregistration(sqlite_db):
    db, _ = sqlite_db
    cust = get_or_create_customer_by_oidc_sub(
        db,
        sub="auth0|privacy-oidc-user-42",
        email="oidc.privacy@example.com",
        email_verified=True,
        name="OIDC Privacy User",
    )
    res = anonymize_customer_pii(
        db,
        customer_id=cust.customer_id,
        actor_id="privacy_officer",
        authorizer=lambda aid: aid == "privacy_officer",
        policy_config=RetentionPolicyConfig(
            legal_policy_approved=True,
            policy_reference="CORP-PRIV-OIDC-01",
        ),
        dry_run=False,
    )
    assert res.executed is True
    db.expire_all()
    refetched = get_customer_by_id(db, cust.customer_id)
    assert refetched.oidc_sub is not None
    assert refetched.oidc_sub.startswith("redacted:")
    assert "auth0|privacy-oidc-user-42" not in refetched.oidc_sub

    # Same Auth0 sub cannot log back in or re-register a new customer_id
    with pytest.raises(CustomerIdentityConflictError):
        get_or_create_customer_by_oidc_sub(
            db,
            sub="auth0|privacy-oidc-user-42",
            email="oidc.privacy@example.com",
            email_verified=True,
            name="OIDC Privacy User",
        )
