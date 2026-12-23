from decimal import Decimal
import uuid

import pytest

from src.agents import SubmittedEvidenceMetadata
from src.database.connection import SessionLocal
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import create_refund, get_refunds_by_order_id, update_refund_status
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
from src.graph import (
    EVENT_WORKFLOW_EXECUTION_CLOSED,
    build_refund_workflow,
    resume_evidence_collection,
    resume_human_review,
    resume_reconciliation,
    run_refund_workflow,
)
from src.memory import EVENT_CUSTOMER_MEMORY_UPDATED, load_customer_memory_analytics
from src.rag import (
    DEFAULT_POLICIES_DIR,
    MockEmbeddingProvider,
    chunk_policy_documents,
    index_policy_chunks,
    load_policy_documents,
)
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.schemas.refund import RefundRequestCreate
from src.services.manual_reconciliation import (
    EVENT_FINANCE_ESCALATION_INITIATED,
    get_reconciliation_case_history,
)
from src.services.notification_service import (
    MockEmailNotificationProvider,
    get_notifications_by_refund_id,
)
from src.services.payment_gateway import MockPaymentGateway


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _cleanup(db, customer_ids: list[int], order_ids: list[int]) -> None:
    if order_ids:
        refund_ids = [
            r.refund_id
            for r in db.query(RefundRequest).filter(RefundRequest.order_id.in_(order_ids)).all()
        ]
        if refund_ids:
            db.query(AuditLog).filter(AuditLog.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
            db.query(Notification).filter(Notification.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
            db.query(ReconciliationCase).filter(
                ReconciliationCase.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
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
    if customer_ids:
        db.query(Customer).filter(Customer.customer_id.in_(customer_ids)).delete(
            synchronize_session=False
        )
    db.commit()


def _index_policies(tmp_path):
    provider = MockEmbeddingProvider(dimension=128)
    persist_dir = tmp_path / f"chroma_m3_e2e_{uuid.uuid4().hex[:8]}"
    collection_name = "wf_m3_e2e_col"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks=chunks,
        persist_directory=persist_dir,
        collection_name=collection_name,
        embedding_provider=provider,
    )
    return persist_dir, collection_name, provider


def test_e2e_clean_success_notification_failure_isolation_and_memory_isolation(db, tmp_path):
    persist_dir, col, provider = _index_policies(tmp_path)
    created_custs: list[int] = []
    created_orders: list[int] = []

    try:
        cust1 = create_customer(
            db, CustomerCreate(name="E2E Clean Customer", email=f"e2e.clean1.{uuid.uuid4().hex[:6]}@example.com")
        )
        cust2 = create_customer(
            db, CustomerCreate(name="E2E Other Customer", email=f"e2e.other2.{uuid.uuid4().hex[:6]}@example.com")
        )
        created_custs.extend([cust1.customer_id, cust2.customer_id])

        def _order_pay(cid: int, amt: Decimal):
            o = create_order(db, OrderCreate(customer_id=cid, total_amount=amt))
            created_orders.append(o.order_id)
            p = create_payment(
                db,
                PaymentTransactionCreate(
                    order_id=o.order_id,
                    payment_amount=amt,
                    payment_method="card",
                    payment_status="completed",
                ),
            )
            db.commit()
            return o, p

        # Scenario 1: Clean E2E -> payment -> notification -> audit closure -> memory update
        o1, p1 = _order_pay(cust1.customer_id, Decimal("110.00"))
        email_ok = MockEmailNotificationProvider("success")
        wf = build_refund_workflow(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            default_email_provider=email_ok,
        )
        tid1 = f"tid-e2e-clean-{uuid.uuid4().hex[:8]}"
        paused1 = run_refund_workflow(
            {
                "order_id": o1.order_id,
                "transaction_id": p1.transaction_id,
                "customer_id": cust1.customer_id,
                "refund_amount": Decimal("110.00"),
                "refund_reason": "Damaged ceramic lamp arrived cracked inside crushed box",
                "customer_message": "Thank you for checking this damaged lamp.",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_photos=True,
                    photo_descriptions=("cracked ceramic lamp inside crushed box",),
                    has_packaging_evidence=True,
                    days_since_delivery=3,
                    days_since_issue_reported=2,
                    evidence_matches_order=True,
                ),
            },
            thread_id=tid1,
            compiled_workflow=wf,
        )
        assert paused1.interrupted is True

        done1 = resume_human_review(
            wf,
            thread_id=tid1,
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r == "alice_reviewer",
            gateway=MockPaymentGateway("success"),
            email_provider=email_ok,
        )
        assert done1.workflow_status == "payment_succeeded"
        assert done1.refund_status == "executed"
        assert done1.audit_closed is True
        assert done1.memory_updated is True
        assert done1.last_notification_result is not None
        assert done1.last_notification_result.event_type == "REFUND_COMPLETED"
        assert done1.last_notification_result.delivery_status == "delivered"
        assert done1.customer_memory_summary is not None
        assert done1.customer_memory_summary.successful_refund_count == 1
        assert done1.customer_memory_summary.can_auto_approve is False
        assert done1.customer_memory_summary.can_execute_refund is False

        # Customer isolation: cust2 analytics remain zero
        other_mem = load_customer_memory_analytics(db, cust2.customer_id)
        assert other_mem.total_refund_requests == 0
        assert paused1.refund_id not in other_mem.previous_refund_ids

        # Repeated resume: zero duplicate payments, zero duplicate notifications, zero duplicate audit/memory closure
        replayed = resume_human_review(
            wf,
            thread_id=tid1,
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r == "alice_reviewer",
            gateway=MockPaymentGateway("success"),
            email_provider=email_ok,
        )
        assert replayed.workflow_status == "payment_succeeded"
        assert len(get_payment_attempts_by_refund_id(db, paused1.refund_id)) == 1
        assert len(get_notifications_by_refund_id(db, paused1.refund_id)) == 1
        audits1 = get_audit_logs_by_refund_id(db, paused1.refund_id)
        assert sum(1 for a in audits1 if a.event_type == EVENT_WORKFLOW_EXECUTION_CLOSED) == 1
        assert sum(1 for a in audits1 if a.event_type == EVENT_CUSTOMER_MEMORY_UPDATED) == 1

        # Scenario 8: Notification failure after successful payment -> payment remains succeeded, no retry/resend
        o2, p2 = _order_pay(cust1.customer_id, Decimal("85.00"))
        tid2 = f"tid-e2e-nfail-{uuid.uuid4().hex[:8]}"
        email_fail = MockEmailNotificationProvider("failure", failure_reason="SMTP 550 bounce")
        paused2 = run_refund_workflow(
            {
                "order_id": o2.order_id,
                "transaction_id": p2.transaction_id,
                "customer_id": cust1.customer_id,
                "refund_amount": Decimal("85.00"),
                "refund_reason": "Damaged monitor stand base arrived cracked inside box",
                "customer_message": "Please review this damaged monitor stand.",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_photos=True,
                    photo_descriptions=("cracked monitor stand base inside box",),
                    has_packaging_evidence=True,
                    days_since_delivery=3,
                    days_since_issue_reported=2,
                    evidence_matches_order=True,
                ),
            },
            thread_id=tid2,
            compiled_workflow=wf,
        )
        done2 = resume_human_review(
            wf,
            thread_id=tid2,
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r == "alice_reviewer",
            gateway=MockPaymentGateway("success"),
            email_provider=email_fail,
        )
        assert done2.workflow_status == "payment_succeeded"
        assert done2.refund_status == "executed"
        assert done2.payment_attempts_count == 1
        assert done2.notification_delivery_status == "failed"
        assert done2.audit_closed is True
        assert done2.memory_updated is True
        assert len(email_fail.sent_requests) == 1  # No automatic resend
    finally:
        _cleanup(db, created_custs, created_orders)


def test_e2e_exhausted_reconciliation_escalation_resolution_and_unknown_outcome(db, tmp_path):
    persist_dir, col, provider = _index_policies(tmp_path)
    created_custs: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db, CustomerCreate(name="E2E Reconcile Cust", email=f"e2e.rec.{uuid.uuid4().hex[:6]}@example.com")
        )
        created_custs.append(cust.customer_id)

        def _order_pay(amt: Decimal):
            o = create_order(db, OrderCreate(customer_id=cust.customer_id, total_amount=amt))
            created_orders.append(o.order_id)
            p = create_payment(
                db,
                PaymentTransactionCreate(
                    order_id=o.order_id,
                    payment_amount=amt,
                    payment_method="card",
                    payment_status="completed",
                ),
            )
            db.commit()
            return o, p

        email_provider = MockEmailNotificationProvider("success")
        wf = build_refund_workflow(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            default_email_provider=email_provider,
        )

        # Scenario 6: 3 definite failures -> reconciliation -> assign/note -> escalate (idempotent) -> resolve payment_failed -> Stage 9 closure
        o1, p1 = _order_pay(Decimal("75.00"))
        tid1 = f"tid-e2e-exh-{uuid.uuid4().hex[:8]}"
        run_refund_workflow(
            {
                "order_id": o1.order_id,
                "transaction_id": p1.transaction_id,
                "customer_id": cust.customer_id,
                "refund_amount": Decimal("75.00"),
                "refund_reason": "Damaged mug handle broken inside shipping box",
                "customer_message": "Thank you for checking this.",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_photos=True,
                    photo_descriptions=("broken mug handle inside box",),
                    has_packaging_evidence=True,
                    days_since_delivery=2,
                    days_since_issue_reported=1,
                    evidence_matches_order=True,
                ),
            },
            thread_id=tid1,
            compiled_workflow=wf,
        )
        rec_paused = resume_human_review(
            wf,
            thread_id=tid1,
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r in {"alice_reviewer", "finance_alice"},
            gateway=MockPaymentGateway("failure"),
            email_provider=email_provider,
        )
        assert rec_paused.interrupted is True
        assert rec_paused.reconciliation_case_id is not None
        assert rec_paused.payment_attempts_count == 3
        assert rec_paused.reconciliation_reason == "PAYMENT_ATTEMPTS_EXHAUSTED"

        # Unauthorized & AI attempts rejected cleanly
        with pytest.raises(PermissionError):
            resume_reconciliation(
                wf,
                thread_id=tid1,
                action="assign",
                trusted_reviewer_id="ai_finance",
                authorizer=lambda r: True,
            )
        with pytest.raises(PermissionError):
            resume_reconciliation(
                wf,
                thread_id=tid1,
                action="resolve",
                decision="payment_failed",
                trusted_reviewer_id="unauthorized_bob",
                authorizer=lambda r: r == "finance_alice",
            )

        # Assign, add note, escalate twice (no duplicate escalation audit logs!), then resolve payment_failed
        assigned = resume_reconciliation(
            wf,
            thread_id=tid1,
            action="assign",
            trusted_reviewer_id="finance_alice",
            authorizer=lambda r: r == "finance_alice",
        )
        assert assigned.interrupted is True
        assert assigned.reconciliation_status == "assigned"

        noted = resume_reconciliation(
            wf,
            thread_id=tid1,
            action="add_note",
            note="Confirmed all 3 processor attempts declined by card network.",
            trusted_reviewer_id="finance_alice",
            authorizer=lambda r: r == "finance_alice",
        )
        assert "Confirmed all 3 processor attempts" in (noted.reconciliation_case.investigation_notes or "")

        esc1 = resume_reconciliation(
            wf,
            thread_id=tid1,
            action="escalate",
            escalation_reason="Needs finance wire refund",
            trusted_reviewer_id="finance_alice",
            authorizer=lambda r: r == "finance_alice",
            email_provider=email_provider,
        )
        assert esc1.finance_escalated is True
        assert esc1.refund_status == "escalated_to_finance"

        esc2 = resume_reconciliation(
            wf,
            thread_id=tid1,
            action="escalate",
            escalation_reason="Repeated escalation must not duplicate",
            trusted_reviewer_id="finance_alice",
            authorizer=lambda r: r == "finance_alice",
            email_provider=email_provider,
        )
        assert esc2.finance_escalated is True
        audits_rec = get_audit_logs_by_refund_id(db, rec_paused.refund_id)
        assert sum(1 for a in audits_rec if a.event_type == EVENT_FINANCE_ESCALATION_INITIATED) == 1

        closed1 = resume_reconciliation(
            wf,
            thread_id=tid1,
            action="resolve",
            decision="payment_failed",
            note="Settled for manual finance payout.",
            trusted_reviewer_id="finance_alice",
            authorizer=lambda r: r == "finance_alice",
            email_provider=email_provider,
        )
        assert closed1.interrupted is False
        assert closed1.refund_status == "escalated_to_finance"
        assert closed1.audit_closed is True
        assert closed1.memory_updated is True
        assert len(get_payment_attempts_by_refund_id(db, rec_paused.refund_id)) == 3
        hist1 = get_reconciliation_case_history(db, rec_paused.refund_id)
        assert len(hist1.cases) == 1

        # Scenario 7: Unknown payment outcome -> immediate reconciliation -> verified payment_succeeded -> REFUND_COMPLETED closure
        o2, p2 = _order_pay(Decimal("95.00"))
        tid2 = f"tid-e2e-unk-{uuid.uuid4().hex[:8]}"
        run_refund_workflow(
            {
                "order_id": o2.order_id,
                "transaction_id": p2.transaction_id,
                "customer_id": cust.customer_id,
                "refund_amount": Decimal("95.00"),
                "refund_reason": "Damaged keyboard cracked inside box",
                "customer_message": "Please help check my keyboard order.",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_photos=True,
                    photo_descriptions=("cracked keyboard inside box",),
                    has_packaging_evidence=True,
                    days_since_delivery=2,
                    days_since_issue_reported=1,
                    evidence_matches_order=True,
                ),
            },
            thread_id=tid2,
            compiled_workflow=wf,
        )
        unk_paused = resume_human_review(
            wf,
            thread_id=tid2,
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r in {"alice_reviewer", "finance_alice"},
            gateway=MockPaymentGateway("exception", exception_message="Gateway timeout"),
            email_provider=email_provider,
        )
        assert unk_paused.interrupted is True
        assert unk_paused.payment_attempts_count == 1
        assert unk_paused.reconciliation_reason == "GATEWAY_TIMEOUT"

        verified = resume_reconciliation(
            wf,
            thread_id=tid2,
            action="verify_outcome",
            verified_outcome="payment_succeeded",
            gateway_reference="CONFIRMED-GW-REF-777",
            note="Bank settlement confirmed payout arrived.",
            trusted_reviewer_id="finance_alice",
            authorizer=lambda r: r in {"alice_reviewer", "finance_alice"},
        )
        assert verified.interrupted is True
        assert verified.gateway_reference == "CONFIRMED-GW-REF-777"

        resolved_ok = resume_reconciliation(
            wf,
            thread_id=tid2,
            action="resolve",
            decision="payment_succeeded",
            gateway_reference="CONFIRMED-GW-REF-777",
            note="Confirmed settled cleanly.",
            trusted_reviewer_id="finance_alice",
            authorizer=lambda r: r in {"alice_reviewer", "finance_alice"},
            email_provider=email_provider,
        )
        assert resolved_ok.interrupted is False
        assert resolved_ok.workflow_status == "payment_succeeded"
        assert resolved_ok.refund_status == "completed"
        assert resolved_ok.audit_closed is True
        assert resolved_ok.memory_updated is True
        assert resolved_ok.last_notification_result.event_type == "REFUND_COMPLETED"
        assert len(get_payment_attempts_by_refund_id(db, unk_paused.refund_id)) == 1
    finally:
        _cleanup(db, created_custs, created_orders)


def test_e2e_ineligible_evidence_resume_high_fraud_and_duplicate_closure(db, tmp_path):
    persist_dir, col, provider = _index_policies(tmp_path)
    created_custs: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db, CustomerCreate(name="E2E Misc Cust", email=f"e2e.misc.{uuid.uuid4().hex[:6]}@example.com")
        )
        created_custs.append(cust.customer_id)

        def _order_pay(amt: Decimal):
            o = create_order(db, OrderCreate(customer_id=cust.customer_id, total_amount=amt))
            created_orders.append(o.order_id)
            p = create_payment(
                db,
                PaymentTransactionCreate(
                    order_id=o.order_id,
                    payment_amount=amt,
                    payment_method="card",
                    payment_status="completed",
                ),
            )
            db.commit()
            return o, p

        email_provider = MockEmailNotificationProvider("success")
        wf = build_refund_workflow(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            default_email_provider=email_provider,
        )

        # Scenario 2: Explicitly ineligible (gift card exclusion) -> rejected -> REFUND_REJECTED notif -> audit -> memory
        o_excl, p_excl = _order_pay(Decimal("50.00"))
        excl_done = run_refund_workflow(
            {
                "order_id": o_excl.order_id,
                "transaction_id": p_excl.transaction_id,
                "customer_id": cust.customer_id,
                "refund_amount": Decimal("50.00"),
                "refund_reason": "Changed mind on gift card excluded from standard returns",
                "customer_message": "I do not want this final sale gift card anymore.",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_packaging_evidence=True,
                    item_category="gift card",
                    is_final_sale=True,
                    days_since_delivery=5,
                    evidence_matches_order=True,
                ),
            },
            compiled_workflow=wf,
        )
        assert excl_done.workflow_status == "rejected"
        assert excl_done.audit_closed is True
        assert excl_done.memory_updated is True
        assert excl_done.last_notification_result.event_type == "REFUND_REJECTED"

        # Scenario 3: Missing evidence -> REFUND_AWAITING_EVIDENCE notif -> resume -> approve -> REFUND_COMPLETED -> audit -> memory
        o_ev, p_ev = _order_pay(Decimal("90.00"))
        tid_ev = f"tid-e2e-ev-{uuid.uuid4().hex[:8]}"
        ev_paused = run_refund_workflow(
            {
                "order_id": o_ev.order_id,
                "transaction_id": p_ev.transaction_id,
                "customer_id": cust.customer_id,
                "refund_amount": Decimal("90.00"),
                "refund_reason": "Damaged ceramic mug cracked handle inside box",
                "customer_message": "The handle is cracked.",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_photos=False,
                    has_packaging_evidence=True,
                    days_since_delivery=3,
                    days_since_issue_reported=2,
                    evidence_matches_order=True,
                ),
            },
            thread_id=tid_ev,
            compiled_workflow=wf,
        )
        assert ev_paused.interrupted is True
        assert ev_paused.last_notification_result.event_type == "REFUND_AWAITING_EVIDENCE"

        ev_hitl = resume_evidence_collection(
            wf,
            thread_id=tid_ev,
            customer_message="Attached photos of the cracked ceramic mug handle.",
            submitted_evidence=SubmittedEvidenceMetadata(
                has_photos=True,
                photo_descriptions=("cracked ceramic mug handle closeup photo",),
                has_packaging_evidence=True,
                days_since_delivery=3,
                days_since_issue_reported=2,
                evidence_matches_order=True,
            ),
            email_provider=email_provider,
        )
        assert ev_hitl.interrupted is True
        ev_done = resume_human_review(
            wf,
            thread_id=tid_ev,
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r == "alice_reviewer",
            gateway=MockPaymentGateway("success"),
            email_provider=email_provider,
        )
        assert ev_done.workflow_status == "payment_succeeded"
        assert ev_done.audit_closed is True
        assert ev_done.memory_updated is True
        assert len(get_refunds_by_order_id(db, o_ev.order_id)) == 1

        # Scenario 4 & 5: Duplicate handled safely + High fraud risk routes to human review -> decision -> closure
        dup_done = run_refund_workflow(
            {
                "order_id": o_ev.order_id,
                "transaction_id": p_ev.transaction_id,
                "customer_id": cust.customer_id,
                "refund_amount": Decimal("40.00"),
                "refund_reason": "Duplicate claim on already refunded mug transaction",
                "customer_message": "Submitting another request.",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_packaging_evidence=True,
                    days_since_delivery=4,
                    evidence_matches_order=True,
                ),
            },
            compiled_workflow=wf,
        )
        assert dup_done.workflow_status == "duplicate_blocked"
        assert len(get_refunds_by_order_id(db, o_ev.order_id)) == 1

        # Add a second rejected refund manually so cust has 2 rejected claims + claim on same tx -> high fraud
        o_rf, p_rf = _order_pay(Decimal("45.00"))
        rf_old = create_refund(
            db,
            RefundRequestCreate(
                order_id=o_rf.order_id,
                transaction_id=p_rf.transaction_id,
                refund_amount=Decimal("20.00"),
                refund_reason="Prior rejected claim",
            ),
        )
        update_refund_status(db, rf_old.refund_id, "rejected")
        db.commit()

        tid_hf = f"tid-e2e-hf-{uuid.uuid4().hex[:8]}"
        hf_paused = run_refund_workflow(
            {
                "order_id": o_rf.order_id,
                "transaction_id": p_rf.transaction_id,
                "customer_id": cust.customer_id,
                "refund_amount": Decimal("45.00"),
                "refund_reason": "Damaged cable cracked connector inside box",
                "customer_message": "Please inspect my damaged cable.",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_photos=True,
                    photo_descriptions=("cracked connector inside box",),
                    has_packaging_evidence=True,
                    days_since_delivery=3,
                    days_since_issue_reported=2,
                    evidence_matches_order=True,
                ),
            },
            thread_id=tid_hf,
            compiled_workflow=wf,
        )
        assert hf_paused.workflow_status == "manual_review_required"
        assert hf_paused.approval_summary.fraud_risk_level == "high"
        hf_done = resume_human_review(
            wf,
            thread_id=tid_hf,
            decision="rejected",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r == "alice_reviewer",
            comments="Rejected after high fraud review",
            email_provider=email_provider,
        )
        assert hf_done.workflow_status == "rejected"
        assert hf_done.audit_closed is True
        assert hf_done.memory_updated is True
    finally:
        _cleanup(db, created_custs, created_orders)
