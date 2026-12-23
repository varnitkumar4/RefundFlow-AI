from decimal import Decimal
import uuid

import pytest

from src.agents import SubmittedEvidenceMetadata
from src.database.connection import SessionLocal
from src.database.crud.approval import get_approvals_by_refund_id
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import get_refund_by_id, get_refunds_by_order_id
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
    build_refund_workflow,
    resume_evidence_collection,
    resume_human_review,
    run_refund_workflow,
)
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
from src.services.payment_gateway import MockPaymentGateway, PaymentGatewayResponse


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
    persist_dir = tmp_path / f"chroma_m2_{uuid.uuid4().hex[:8]}"
    collection_name = "wf_m2_col"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks=chunks,
        persist_directory=persist_dir,
        collection_name=collection_name,
        embedding_provider=provider,
    )
    return persist_dir, collection_name, provider


def test_integration_hitl_queue_claim_approval_and_payment_execution(db, tmp_path):
    persist_dir, col, provider = _index_policies(tmp_path)
    created_custs: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db, CustomerCreate(name="M2 HITL Int", email=f"m2.hitl.{uuid.uuid4().hex[:6]}@example.com")
        )
        created_custs.append(cust.customer_id)
        order = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("100.00"))
        )
        created_orders.append(order.order_id)
        pay = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("100.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        wf = build_refund_workflow(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
        )
        tid = f"tid-m2-hitl-{uuid.uuid4().hex[:8]}"
        req = {
            "order_id": order.order_id,
            "transaction_id": pay.transaction_id,
            "customer_id": cust.customer_id,
            "refund_amount": Decimal("100.00"),
            "refund_reason": "Damaged ceramic lamp arrived cracked inside crushed shipping box",
            "customer_message": "Thank you for reviewing my damaged delivery request.",
            "submitted_evidence": SubmittedEvidenceMetadata(
                has_photos=True,
                photo_descriptions=("cracked ceramic lamp inside crushed shipping box",),
                has_packaging_evidence=True,
                days_since_delivery=3,
                days_since_issue_reported=2,
                evidence_matches_order=True,
            ),
        }

        paused = run_refund_workflow(req, thread_id=tid, compiled_workflow=wf)
        assert paused.interrupted is True
        assert paused.workflow_status == "awaiting_human_approval"
        assert paused.refund_id is not None
        assert get_payment_attempts_by_refund_id(db, paused.refund_id) == []

        # Unauthorized attempt blocks and creates 0 payments
        with pytest.raises(PermissionError):
            resume_human_review(
                wf,
                thread_id=tid,
                decision="approved",
                trusted_reviewer_id="rogue_user",
                authorizer=lambda r: r == "alice_reviewer",
                gateway=MockPaymentGateway("success"),
            )
        assert get_payment_attempts_by_refund_id(db, paused.refund_id) == []

        # Authorized approval claims queue -> verifies -> executes single payment attempt via MockPaymentGateway
        gw = MockPaymentGateway("success")
        done = resume_human_review(
            wf,
            thread_id=tid,
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r == "alice_reviewer",
            comments="Verified damage evidence and approved",
            gateway=gw,
        )
        assert done.interrupted is False
        assert done.workflow_status == "payment_succeeded"
        assert done.refund_status == "executed"
        assert done.approval_verified is True
        assert done.payment_attempts_count == 1
        assert done.gateway_reference == f"MOCK-REF-{paused.refund_id}-ATT-1"
        assert len(gw.invocations) == 1

        approvals = get_approvals_by_refund_id(db, paused.refund_id)
        assert len(approvals) == 1
        assert approvals[0].decision == "approved"
        assert approvals[0].reviewer_id == "alice_reviewer"
        attempts = get_payment_attempts_by_refund_id(db, paused.refund_id)
        assert len(attempts) == 1
        assert attempts[0].attempt_status == "succeeded"

        audits = get_audit_logs_by_refund_id(db, paused.refund_id)
        event_types = {a.event_type for a in audits}
        assert "APPROVAL_REVIEWER_CLAIMED" in event_types
        assert "APPROVAL_VERIFIED" in event_types
        assert "PAYMENT_EXECUTION_SUCCEEDED" in event_types

        # Repeated resume on finalized refund cannot duplicate payment or overwrite decision
        replayed_done = resume_human_review(
            wf,
            thread_id=tid,
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r == "alice_reviewer",
            gateway=gw,
        )
        assert replayed_done.workflow_status == "payment_succeeded"
        assert len(gw.invocations) == 1
        assert len(get_payment_attempts_by_refund_id(db, paused.refund_id)) == 1
        assert len(get_approvals_by_refund_id(db, paused.refund_id)) == 1

        with pytest.raises(ValueError, match="cannot be overwritten"):
            resume_human_review(
                wf,
                thread_id=tid,
                decision="rejected",
                trusted_reviewer_id="alice_reviewer",
                authorizer=lambda r: r == "alice_reviewer",
            )
    finally:
        _cleanup(db, created_custs, created_orders)


def test_integration_reviewer_assignment_mismatch_and_rejection_no_overwrite(db, tmp_path):
    persist_dir, col, provider = _index_policies(tmp_path)
    created_custs: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db, CustomerCreate(name="M2 Assign Int", email=f"m2.assign.{uuid.uuid4().hex[:6]}@example.com")
        )
        created_custs.append(cust.customer_id)
        order = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("80.00"))
        )
        created_orders.append(order.order_id)
        pay = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("80.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        wf = build_refund_workflow(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
        )
        tid = f"tid-m2-assign-{uuid.uuid4().hex[:8]}"
        req = {
            "order_id": order.order_id,
            "transaction_id": pay.transaction_id,
            "customer_id": cust.customer_id,
            "refund_amount": Decimal("80.00"),
            "refund_reason": "Damaged speaker grille cracked in crushed box",
            "submitted_evidence": SubmittedEvidenceMetadata(
                has_photos=True,
                photo_descriptions=("cracked speaker grille in crushed box",),
                has_packaging_evidence=True,
                days_since_delivery=2,
                days_since_issue_reported=1,
                evidence_matches_order=True,
            ),
        }

        paused = run_refund_workflow(
            req,
            thread_id=tid,
            assigned_reviewer_id="bob_reviewer",
            compiled_workflow=wf,
        )
        assert paused.interrupted is True

        # Alice is authorized globally, but refund is assigned to bob_reviewer -> mismatch rejected!
        with pytest.raises(PermissionError, match="does not match assigned reviewer"):
            resume_human_review(
                wf,
                thread_id=tid,
                decision="approved",
                trusted_reviewer_id="alice_reviewer",
                authorizer=lambda r: r in {"alice_reviewer", "bob_reviewer"},
                gateway=MockPaymentGateway("success"),
            )
        assert get_payment_attempts_by_refund_id(db, paused.refund_id) == []

        # Assigned reviewer bob_reviewer rejects -> safe termination, 0 payment attempts, cannot overwrite
        rejected = resume_human_review(
            wf,
            thread_id=tid,
            decision="rejected",
            trusted_reviewer_id="bob_reviewer",
            authorizer=lambda r: r in {"alice_reviewer", "bob_reviewer"},
            comments="Rejected after manual inspection",
            gateway=MockPaymentGateway("success"),
        )
        assert rejected.workflow_status == "rejected"
        assert rejected.refund_status == "rejected"
        assert get_payment_attempts_by_refund_id(db, paused.refund_id) == []
        assert len(get_approvals_by_refund_id(db, paused.refund_id)) == 1
        assert get_approvals_by_refund_id(db, paused.refund_id)[0].decision == "rejected"

        with pytest.raises(ValueError, match="cannot be overwritten"):
            resume_human_review(
                wf,
                thread_id=tid,
                decision="approved",
                trusted_reviewer_id="bob_reviewer",
                authorizer=lambda r: r in {"alice_reviewer", "bob_reviewer"},
                gateway=MockPaymentGateway("success"),
            )
        assert get_payment_attempts_by_refund_id(db, paused.refund_id) == []
    finally:
        _cleanup(db, created_custs, created_orders)


def test_integration_evidence_pause_resume_preserves_single_refund_then_approves(db, tmp_path):
    persist_dir, col, provider = _index_policies(tmp_path)
    created_custs: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db, CustomerCreate(name="M2 Ev Int", email=f"m2.ev.{uuid.uuid4().hex[:6]}@example.com")
        )
        created_custs.append(cust.customer_id)
        order = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("90.00"))
        )
        created_orders.append(order.order_id)
        pay = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("90.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        wf = build_refund_workflow(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
        )
        tid = f"tid-m2-ev-{uuid.uuid4().hex[:8]}"
        idem_key = f"idem-ev-{uuid.uuid4().hex[:8]}"
        req = {
            "order_id": order.order_id,
            "transaction_id": pay.transaction_id,
            "customer_id": cust.customer_id,
            "refund_amount": Decimal("90.00"),
            "refund_reason": "Damaged ceramic mug cracked handle inside box",
            "idempotency_key": idem_key,
            "submitted_evidence": SubmittedEvidenceMetadata(
                has_photos=False,
                has_packaging_evidence=True,
                days_since_delivery=3,
                days_since_issue_reported=2,
                evidence_matches_order=True,
            ),
        }

        paused_ev = run_refund_workflow(req, thread_id=tid, compiled_workflow=wf)
        assert paused_ev.interrupted is True
        assert paused_ev.workflow_status == "awaiting_customer_evidence"
        assert paused_ev.refund_id is not None
        assert paused_ev.refund_status == "awaiting_evidence"

        # Resume on same thread_id with valid photos -> re-evaluates & routes to HITL pause without new RefundRequest
        resumed_hitl = resume_evidence_collection(
            wf,
            thread_id=tid,
            customer_message="Here are the closeup photos of the cracked mug handle.",
            submitted_evidence=SubmittedEvidenceMetadata(
                has_photos=True,
                photo_descriptions=("cracked ceramic mug handle closeup photo",),
                has_packaging_evidence=True,
                days_since_delivery=3,
                days_since_issue_reported=2,
                evidence_matches_order=True,
            ),
        )
        assert resumed_hitl.interrupted is True
        assert resumed_hitl.workflow_status == "awaiting_human_approval"
        assert resumed_hitl.refund_id == paused_ev.refund_id
        assert len(get_refunds_by_order_id(db, order.order_id)) == 1
        assert get_refund_by_id(db, paused_ev.refund_id).idempotency_key == idem_key

        # Approve & pay
        done = resume_human_review(
            wf,
            thread_id=tid,
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r == "alice_reviewer",
            gateway=MockPaymentGateway("success"),
        )
        assert done.workflow_status == "payment_succeeded"
        assert done.payment_attempts_count == 1
    finally:
        _cleanup(db, created_custs, created_orders)


def test_integration_payment_retries_max3_exhaustion_and_unknown_outcome_stop(db, tmp_path):
    persist_dir, col, provider = _index_policies(tmp_path)
    created_custs: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db, CustomerCreate(name="M2 Retry Int", email=f"m2.retry.{uuid.uuid4().hex[:6]}@example.com")
        )
        created_custs.append(cust.customer_id)

        def _setup_order_pay(amount: Decimal):
            o = create_order(
                db, OrderCreate(customer_id=cust.customer_id, total_amount=amount)
            )
            created_orders.append(o.order_id)
            p = create_payment(
                db,
                PaymentTransactionCreate(
                    order_id=o.order_id,
                    payment_amount=amount,
                    payment_method="card",
                    payment_status="completed",
                ),
            )
            db.commit()
            return o, p

        # Scenario 1: Fail twice definitely, succeed on Attempt 3
        o1, p1 = _setup_order_pay(Decimal("60.00"))
        wf = build_refund_workflow(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
        )
        tid1 = f"tid-m2-r3-{uuid.uuid4().hex[:8]}"
        paused1 = run_refund_workflow(
            {
                "order_id": o1.order_id,
                "transaction_id": p1.transaction_id,
                "customer_id": cust.customer_id,
                "refund_amount": Decimal("60.00"),
                "refund_reason": "Damaged lamp base cracked inside box",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_photos=True,
                    photo_descriptions=("cracked lamp base inside box",),
                    has_packaging_evidence=True,
                    days_since_delivery=3,
                    days_since_issue_reported=2,
                    evidence_matches_order=True,
                ),
            },
            thread_id=tid1,
            compiled_workflow=wf,
        )
        gw_flaky = MockPaymentGateway(
            outcome_resolver=lambda r: PaymentGatewayResponse(
                success=(r.attempt_number == 3),
                provider_status="succeeded" if r.attempt_number == 3 else "failed",
                gateway_reference=f"MOCK-FLAKY-{r.attempt_number}" if r.attempt_number == 3 else None,
                failure_reason=None if r.attempt_number == 3 else "Temporary issuer decline",
            )
        )
        res1 = resume_human_review(
            wf,
            thread_id=tid1,
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r == "alice_reviewer",
            gateway=gw_flaky,
        )
        assert res1.workflow_status == "payment_succeeded"
        assert res1.payment_attempts_count == 3
        assert res1.gateway_reference == "MOCK-FLAKY-3"
        assert len(get_payment_attempts_by_refund_id(db, paused1.refund_id)) == 3

        # Scenario 2: All 3 definite failures -> stops at 3, manual reconciliation handoff
        o2, p2 = _setup_order_pay(Decimal("65.00"))
        tid2 = f"tid-m2-exh-{uuid.uuid4().hex[:8]}"
        paused2 = run_refund_workflow(
            {
                "order_id": o2.order_id,
                "transaction_id": p2.transaction_id,
                "customer_id": cust.customer_id,
                "refund_amount": Decimal("65.00"),
                "refund_reason": "Damaged bowl cracked rim inside box",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_photos=True,
                    photo_descriptions=("cracked bowl rim inside box",),
                    has_packaging_evidence=True,
                    days_since_delivery=2,
                    days_since_issue_reported=1,
                    evidence_matches_order=True,
                ),
            },
            thread_id=tid2,
            compiled_workflow=wf,
        )
        res2 = resume_human_review(
            wf,
            thread_id=tid2,
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r == "alice_reviewer",
            gateway=MockPaymentGateway("failure"),
        )
        assert res2.workflow_status == "manual_reconciliation_required"
        assert res2.refund_status == "manual_reconciliation"
        assert res2.requires_manual_reconciliation is True
        assert res2.payment_attempts_count == 3
        assert len(get_payment_attempts_by_refund_id(db, paused2.refund_id)) == 3

        # Scenario 3: Gateway exception / unknown outcome -> stops at Attempt 1 (NO RETRY)
        o3, p3 = _setup_order_pay(Decimal("70.00"))
        tid3 = f"tid-m2-unk-{uuid.uuid4().hex[:8]}"
        paused3 = run_refund_workflow(
            {
                "order_id": o3.order_id,
                "transaction_id": p3.transaction_id,
                "customer_id": cust.customer_id,
                "refund_amount": Decimal("70.00"),
                "refund_reason": "Damaged keyboard keycap broken inside box",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_photos=True,
                    photo_descriptions=("broken keyboard keycap inside box",),
                    has_packaging_evidence=True,
                    days_since_delivery=2,
                    days_since_issue_reported=1,
                    evidence_matches_order=True,
                ),
            },
            thread_id=tid3,
            compiled_workflow=wf,
        )
        gw_exc = MockPaymentGateway("exception", exception_message="Network gateway timeout")
        res3 = resume_human_review(
            wf,
            thread_id=tid3,
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda r: r == "alice_reviewer",
            gateway=gw_exc,
        )
        assert res3.workflow_status == "manual_reconciliation_required"
        assert res3.refund_status == "manual_reconciliation"
        assert res3.requires_manual_reconciliation is True
        assert res3.payment_attempts_count == 1
        assert len(gw_exc.invocations) == 1
        assert len(get_payment_attempts_by_refund_id(db, paused3.refund_id)) == 1
    finally:
        _cleanup(db, created_custs, created_orders)
