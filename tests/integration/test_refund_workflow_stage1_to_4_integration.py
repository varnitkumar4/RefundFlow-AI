from decimal import Decimal
import uuid

from langgraph.checkpoint.memory import MemorySaver
import pytest

from src.agents import REQUIRED_AGENT_NAMES, SubmittedEvidenceMetadata
from src.database.connection import SessionLocal
from src.database.crud.approval import get_approvals_by_refund_id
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
from src.graph import build_refund_workflow, create_initial_workflow_state, run_refund_workflow, workflow_result_from_state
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
    persist_dir = tmp_path / f"chroma_wf_{uuid.uuid4().hex[:8]}"
    collection_name = "wf_stage1_4_col"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks=chunks,
        persist_directory=persist_dir,
        collection_name=collection_name,
        embedding_provider=provider,
    )
    return persist_dir, collection_name, provider


def test_integration_workflow_clean_eligible_idempotency_and_checkpoint_resume(db, tmp_path):
    persist_dir, col, provider = _index_policies(tmp_path)
    email = f"wf.clean.{uuid.uuid4().hex[:6]}@example.com"
    created_custs: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(db, CustomerCreate(name="WF Clean Int", email=email))
        created_custs.append(cust.customer_id)
        order = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("120.00"))
        )
        created_orders.append(order.order_id)
        pay = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("120.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        idem_key = f"idem-wf-{uuid.uuid4().hex[:8]}"
        req = {
            "order_id": order.order_id,
            "transaction_id": pay.transaction_id,
            "customer_id": cust.customer_id,
            "refund_amount": Decimal("120.00"),
            "refund_reason": "Damaged ceramic lamp arrived cracked inside crushed shipping box",
            "idempotency_key": idem_key,
            "customer_message": "Thank you for checking this damaged delivery.",
            "submitted_evidence": SubmittedEvidenceMetadata(
                has_photos=True,
                photo_descriptions=("cracked ceramic lamp inside crushed shipping box",),
                has_packaging_evidence=True,
                days_since_delivery=3,
                days_since_issue_reported=2,
                evidence_matches_order=True,
            ),
        }

        # Checkpointed pause before prepare_approval_summary_node + resume
        saver = MemorySaver()
        wf = build_refund_workflow(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            checkpointer=saver,
            interrupt_before=["prepare_approval_summary_node"],
        )
        tid = f"tid-{uuid.uuid4().hex[:8]}"
        cfg = {"configurable": {"thread_id": tid}}
        wf.invoke(create_initial_workflow_state(req), config=cfg)
        assert wf.get_state(cfg).next == ("prepare_approval_summary_node",)
        resumed = workflow_result_from_state(wf.invoke(None, config=cfg), thread_id=tid)

        assert resumed.workflow_status == "awaiting_human_approval"
        assert resumed.routing_decision == "prepare_approval_summary"
        assert set(resumed.agent_results.keys()) == set(REQUIRED_AGENT_NAMES)
        assert resumed.refund_id is not None
        assert resumed.refund_status == "pending_approval"
        assert resumed.can_auto_approve is False
        assert resumed.can_execute_refund is False

        # Verify DB persistence: 1 RefundRequest, 1 pending HumanApproval (NO decision!), 0 PaymentAttempt
        refunds = get_refunds_by_order_id(db, order.order_id)
        assert len(refunds) == 1
        approvals = get_approvals_by_refund_id(db, resumed.refund_id)
        assert len(approvals) == 1
        assert approvals[0].decision == "pending"
        assert get_payment_attempts_by_refund_id(db, resumed.refund_id) == []

        audits = get_audit_logs_by_refund_id(db, resumed.refund_id)
        assert sum(1 for a in audits if a.event_type == "REFUND_ELIGIBILITY_EVALUATED") == 1

        # Idempotent replay -> returns existing refund_id without creating duplicates
        replay = run_refund_workflow(
            req,
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
        )
        assert replay.workflow_status == "idempotent_replay"
        assert replay.refund_id == resumed.refund_id
        assert len(get_refunds_by_order_id(db, order.order_id)) == 1

        # Idempotency conflict -> different payload with same key blocked
        conflict = run_refund_workflow(
            {**req, "refund_amount": Decimal("60.00")},
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
        )
        assert conflict.workflow_status == "idempotency_conflict"
        assert conflict.refund_id is None
        assert len(get_refunds_by_order_id(db, order.order_id)) == 1
    finally:
        _cleanup(db, created_custs, created_orders)


def test_integration_workflow_verification_duplicate_evidence_exclusion_and_fraud_routes(db, tmp_path):
    persist_dir, col, provider = _index_policies(tmp_path)
    email1 = f"wf.routes1.{uuid.uuid4().hex[:6]}@example.com"
    email2 = f"wf.routes2.{uuid.uuid4().hex[:6]}@example.com"
    created_custs: list[int] = []
    created_orders: list[int] = []

    try:
        cust1 = create_customer(db, CustomerCreate(name="WF Routes One", email=email1))
        created_custs.append(cust1.customer_id)
        cust2 = create_customer(db, CustomerCreate(name="WF Routes Two", email=email2))
        created_custs.append(cust2.customer_id)

        order_missing_ev = create_order(
            db, OrderCreate(customer_id=cust1.customer_id, total_amount=Decimal("90.00"))
        )
        created_orders.append(order_missing_ev.order_id)
        pay_missing_ev = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_missing_ev.order_id,
                payment_amount=Decimal("90.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )

        order_excl = create_order(
            db, OrderCreate(customer_id=cust1.customer_id, total_amount=Decimal("50.00"))
        )
        created_orders.append(order_excl.order_id)
        pay_excl = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_excl.order_id,
                payment_amount=Decimal("50.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )

        order_dup = create_order(
            db, OrderCreate(customer_id=cust2.customer_id, total_amount=Decimal("70.00"))
        )
        created_orders.append(order_dup.order_id)
        pay_dup = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_dup.order_id,
                payment_amount=Decimal("70.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        # Pre-existing active refund on order_dup/pay_dup
        create_refund(
            db,
            RefundRequestCreate(
                order_id=order_dup.order_id,
                transaction_id=pay_dup.transaction_id,
                refund_amount=Decimal("30.00"),
                refund_reason="Existing active refund",
            ),
        )

        # Orders with 2 rejected claims for cust2 + new order for high fraud risk test
        order_rej1 = create_order(
            db, OrderCreate(customer_id=cust2.customer_id, total_amount=Decimal("40.00"))
        )
        created_orders.append(order_rej1.order_id)
        pay_rej1 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_rej1.order_id,
                payment_amount=Decimal("40.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        r_a = create_refund(
            db,
            RefundRequestCreate(
                order_id=order_rej1.order_id,
                transaction_id=pay_rej1.transaction_id,
                refund_amount=Decimal("20.00"),
                refund_reason="Rejected one",
            ),
        )
        update_refund_status(db, r_a.refund_id, "rejected")

        order_rej2 = create_order(
            db, OrderCreate(customer_id=cust2.customer_id, total_amount=Decimal("40.00"))
        )
        created_orders.append(order_rej2.order_id)
        pay_rej2 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_rej2.order_id,
                payment_amount=Decimal("40.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        r_b = create_refund(
            db,
            RefundRequestCreate(
                order_id=order_rej2.order_id,
                transaction_id=pay_rej2.transaction_id,
                refund_amount=Decimal("20.00"),
                refund_reason="Rejected two",
            ),
        )
        update_refund_status(db, r_b.refund_id, "rejected")
        db.commit()

        # A. Wrong customer ownership + missing order + amount exceeding payment -> verification_failed
        wrong_owner = run_refund_workflow(
            {
                "order_id": order_missing_ev.order_id,
                "transaction_id": pay_missing_ev.transaction_id,
                "customer_id": cust2.customer_id,
                "refund_amount": Decimal("10.00"),
                "refund_reason": "Wrong owner test",
            },
            session_factory=SessionLocal,
        )
        assert wrong_owner.workflow_status == "verification_failed"
        assert wrong_owner.agent_results == {}

        exceed_pay = run_refund_workflow(
            {
                "order_id": order_missing_ev.order_id,
                "transaction_id": pay_missing_ev.transaction_id,
                "customer_id": cust1.customer_id,
                "refund_amount": Decimal("500.00"),
                "refund_reason": "Exceeds payment",
            },
            session_factory=SessionLocal,
        )
        assert exceed_pay.workflow_status == "verification_failed"

        # B. Missing photos for damage claim -> request_customer_evidence (awaiting_evidence)
        missing_ev_res = run_refund_workflow(
            {
                "order_id": order_missing_ev.order_id,
                "transaction_id": pay_missing_ev.transaction_id,
                "customer_id": cust1.customer_id,
                "refund_amount": Decimal("90.00"),
                "refund_reason": "Damaged ceramic mug cracked handle inside box",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_photos=False,
                    has_packaging_evidence=True,
                    days_since_delivery=3,
                    days_since_issue_reported=2,
                    evidence_matches_order=True,
                ),
            },
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
        )
        assert missing_ev_res.workflow_status == "awaiting_customer_evidence"
        assert missing_ev_res.routing_decision == "request_customer_evidence"
        assert missing_ev_res.refund_status == "awaiting_evidence"
        assert "product_photographs" in missing_ev_res.missing_information

        # C. Active duplicate blocked safely (without creating a 2nd RefundRequest on pay_dup)
        dup_blocked = run_refund_workflow(
            {
                "order_id": order_dup.order_id,
                "transaction_id": pay_dup.transaction_id,
                "customer_id": cust2.customer_id,
                "refund_amount": Decimal("30.00"),
                "refund_reason": "Trying active duplicate refund on same transaction",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_packaging_evidence=True,
                    days_since_delivery=3,
                    evidence_matches_order=True,
                ),
            },
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
        )
        assert dup_blocked.workflow_status == "duplicate_blocked"
        assert dup_blocked.routing_decision == "duplicate_blocked"
        assert len(get_refunds_by_order_id(db, order_dup.order_id)) == 1

        # D. Explicit policy exclusion (gift card final sale) -> rejected
        excl_res = run_refund_workflow(
            {
                "order_id": order_excl.order_id,
                "transaction_id": pay_excl.transaction_id,
                "customer_id": cust1.customer_id,
                "refund_amount": Decimal("50.00"),
                "refund_reason": "Changed mind on gift card excluded from standard returns",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_packaging_evidence=True,
                    item_category="gift card",
                    is_final_sale=True,
                    days_since_delivery=5,
                    evidence_matches_order=True,
                ),
            },
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
        )
        assert excl_res.workflow_status == "rejected"
        assert excl_res.routing_decision == "reject_refund"
        assert excl_res.refund_status == "rejected"

        # E. High fraud risk on repeated rejected claim transaction (pay_rej2) -> human_review
        fraud_res = run_refund_workflow(
            {
                "order_id": order_rej2.order_id,
                "transaction_id": pay_rej2.transaction_id,
                "customer_id": cust2.customer_id,
                "refund_amount": Decimal("40.00"),
                "refund_reason": "Damaged cable cracked connector inside shipping box",
                "submitted_evidence": SubmittedEvidenceMetadata(
                    has_photos=True,
                    photo_descriptions=("cracked connector inside shipping box",),
                    has_packaging_evidence=True,
                    days_since_delivery=4,
                    days_since_issue_reported=2,
                    evidence_matches_order=True,
                ),
            },
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
        )
        assert fraud_res.workflow_status == "manual_review_required"
        assert fraud_res.routing_decision == "human_review"
        assert fraud_res.refund_status == "pending_approval"
        assert fraud_res.approval_summary is not None
        assert fraud_res.approval_summary.fraud_risk_level == "high"
        assert fraud_res.can_auto_approve is False
        assert fraud_res.can_execute_refund is False
    finally:
        _cleanup(db, created_custs, created_orders)
