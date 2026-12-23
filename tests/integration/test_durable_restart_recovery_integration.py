from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import uuid

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import text

from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator
from src.api.thread_store import PostgresWorkflowThreadStore
from src.database.connection import SessionLocal
from src.database.crud.approval import get_approvals_by_refund_id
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
    WorkflowThread,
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
from src.services.notification_service import MockEmailNotificationProvider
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
            db.query(WorkflowThread).filter(WorkflowThread.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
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
        db.query(WorkflowThread).filter(WorkflowThread.customer_id.in_(customer_ids)).delete(
            synchronize_session=False
        )
        db.query(Customer).filter(Customer.customer_id.in_(customer_ids)).delete(
            synchronize_session=False
        )
    db.commit()


def _setup_indexed_chroma(tmp_path):
    provider = MockEmbeddingProvider(dimension=128)
    persist_dir = str(tmp_path / f"chroma_durable_{uuid.uuid4().hex[:8]}")
    collection_name = f"durable_policies_{uuid.uuid4().hex[:8]}"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks,
        embedding_provider=provider,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    return persist_dir, collection_name, provider


def _build_durable_app(
    *,
    persist_dir: str,
    col: str,
    provider: MockEmbeddingProvider,
    auth: DevTokenAuthenticator,
    gateway: MockPaymentGateway,
    email_provider: MockEmailNotificationProvider,
):
    return create_app(
        session_factory=SessionLocal,
        persist_directory=persist_dir,
        collection_name=col,
        embedding_provider=provider,
        min_similarity=0.2,
        auto_index_policies=False,
        authenticator=auth,
        reviewer_authorizer=lambda r: r == "alice_reviewer",
        finance_authorizer=lambda r: r == "fin_alice",
        default_gateway=gateway,
        default_email_provider=email_provider,
        checkpointer_backend="postgres",
    )


def test_durable_restart_recovery_evidence_hitl_and_completed_protection(db, tmp_path):
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db,
            CustomerCreate(name="Durable Cust", email=f"dur.c.{uuid.uuid4().hex[:6]}@example.com"),
        )
        cust_other = create_customer(
            db,
            CustomerCreate(name="Other Cust", email=f"dur.o.{uuid.uuid4().hex[:6]}@example.com"),
        )
        created_customers.extend([cust.customer_id, cust_other.customer_id])

        order = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("105.00"))
        )
        created_orders.append(order.order_id)
        pay = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("105.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        auth = DevTokenAuthenticator(
            {
                "tok-cust": AuthenticatedCaller(caller_id="c1", role="customer", customer_id=cust.customer_id, is_dev_auth=True),
                "tok-other": AuthenticatedCaller(caller_id="c2", role="customer", customer_id=cust_other.customer_id, is_dev_auth=True),
                "tok-alice": AuthenticatedCaller(caller_id="rev-a", role="human_reviewer", reviewer_id="alice_reviewer", is_dev_auth=True),
                "tok-rogue": AuthenticatedCaller(caller_id="rev-r", role="human_reviewer", reviewer_id="rogue_rev", is_dev_auth=True),
            }
        )

        # Instance 1: Submit damaged-item refund missing photos -> pauses at awaiting_customer_evidence
        idem = f"dur-ev-{uuid.uuid4().hex[:8]}"
        app1 = _build_durable_app(
            persist_dir=persist_dir,
            col=col,
            provider=provider,
            auth=auth,
            gateway=MockPaymentGateway("success"),
            email_provider=MockEmailNotificationProvider("success"),
        )
        with TestClient(app1) as c1:
            assert c1.get("/health").json()["checkpointer_type"] == "PostgresSaver"
            r_sub = c1.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-cust"},
                json={
                    "order_id": order.order_id,
                    "transaction_id": pay.transaction_id,
                    "refund_amount": "105.00",
                    "refund_reason": "Damaged ceramic mug cracked handle inside box",
                    "customer_message": "Handle cracked on delivery.",
                    "idempotency_key": idem,
                    "submitted_evidence": {
                        "has_photos": False,
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert r_sub.status_code == 202
            refund_id = r_sub.json()["refund_id"]
            thread_id = r_sub.json()["thread_id"]
            assert r_sub.json()["workflow_status"] == "awaiting_customer_evidence"

        # Verify metadata persisted cleanly without sensitive tokens/sessions
        thread_meta = PostgresWorkflowThreadStore(SessionLocal).get_thread_metadata(thread_id)
        assert thread_meta is not None
        assert thread_meta["refund_id"] == refund_id
        assert thread_meta["customer_id"] == cust.customer_id
        assert thread_meta["checkpoint_ref"] is not None

        # Instance 2 (simulated process restart!): inspect status, fail wrong owner, resume evidence!
        app2 = _build_durable_app(
            persist_dir=persist_dir,
            col=col,
            provider=provider,
            auth=auth,
            gateway=MockPaymentGateway("success"),
            email_provider=MockEmailNotificationProvider("success"),
        )
        with TestClient(app2) as c2:
            r_st = c2.get(
                f"/api/v1/refunds/{refund_id}/status",
                headers={"Authorization": "Bearer tok-cust"},
            )
            assert r_st.status_code == 200
            assert r_st.json()["checkpoint_available"] is True
            assert r_st.json()["thread_id"] == thread_id
            assert r_st.json()["interrupted"] is True

            # Unauthorized customer cannot resume another customer's evidence workflow
            assert (
                c2.post(
                    f"/api/v1/refunds/{refund_id}/evidence",
                    headers={"Authorization": "Bearer tok-other"},
                    json={"submitted_evidence": {"has_photos": True, "photo_descriptions": ["x"]}},
                ).status_code
                == 403
            )

            # Resume evidence collection on recovered thread_id
            r_ev = c2.post(
                f"/api/v1/refunds/{refund_id}/evidence",
                headers={"Authorization": "Bearer tok-cust"},
                json={
                    "customer_message": "Here are the closeup photos of the cracked mug handle.",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["cracked ceramic mug handle closeup photo"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert r_ev.status_code == 202
            assert r_ev.json()["refund_id"] == refund_id
            assert r_ev.json()["thread_id"] == thread_id
            assert r_ev.json()["workflow_status"] == "awaiting_human_approval"
            assert len(get_refunds_by_order_id(db, order.order_id)) == 1

        # Instance 3 (second simulated restart!): claim & approve via reconstructed gateway/authorizer
        gw_after_restart = MockPaymentGateway("success")
        app3 = _build_durable_app(
            persist_dir=persist_dir,
            col=col,
            provider=provider,
            auth=auth,
            gateway=gw_after_restart,
            email_provider=MockEmailNotificationProvider("success"),
        )
        approval_id = get_approvals_by_refund_id(db, refund_id)[0].approval_id
        with TestClient(app3) as c3:
            # Unauthorized reviewer blocked after restart
            assert (
                c3.post(
                    f"/api/v1/reviews/{approval_id}/claim",
                    headers={"Authorization": "Bearer tok-rogue"},
                ).status_code
                == 403
            )

            assert (
                c3.post(
                    f"/api/v1/reviews/{approval_id}/claim",
                    headers={"Authorization": "Bearer tok-alice"},
                ).status_code
                == 200
            )
            r_dec = c3.post(
                f"/api/v1/reviews/{approval_id}/decision",
                headers={"Authorization": "Bearer tok-alice"},
                json={"decision": "approved", "comments": "Verified after restart"},
            )
            assert r_dec.status_code == 200
            assert r_dec.json()["thread_id"] == thread_id
            assert r_dec.json()["refund_status"] == "executed"
            assert r_dec.json()["payment_attempts_count"] == 1
            assert len(gw_after_restart.invocations) == 1

        # Instance 4 (restart after completion!): completed workflow cannot re-execute or overwrite
        gw_post_complete = MockPaymentGateway("success")
        app4 = _build_durable_app(
            persist_dir=persist_dir,
            col=col,
            provider=provider,
            auth=auth,
            gateway=gw_post_complete,
            email_provider=MockEmailNotificationProvider("success"),
        )
        with TestClient(app4) as c4:
            r_replay = c4.post(
                f"/api/v1/reviews/{approval_id}/decision",
                headers={"Authorization": "Bearer tok-alice"},
                json={"decision": "approved"},
            )
            assert r_replay.status_code == 200
            assert r_replay.json()["idempotent_replay"] is True
            assert len(gw_post_complete.invocations) == 0
            assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 1
            assert (
                c4.post(
                    f"/api/v1/reviews/{approval_id}/decision",
                    headers={"Authorization": "Bearer tok-alice"},
                    json={"decision": "rejected"},
                ).status_code
                == 409
            )
    finally:
        _cleanup(db, created_customers, created_orders)


def test_durable_restart_reconciliation_resume_service_reentry_and_corrupt_checkpoint(db, tmp_path):
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db,
            CustomerCreate(name="Dur Rec Cust", email=f"dur.r.{uuid.uuid4().hex[:6]}@example.com"),
        )
        created_customers.append(cust.customer_id)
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

        auth = DevTokenAuthenticator(
            {
                "tok-cust": AuthenticatedCaller(caller_id="c1", role="customer", customer_id=cust.customer_id, is_dev_auth=True),
                "tok-alice": AuthenticatedCaller(caller_id="rev-a", role="human_reviewer", reviewer_id="alice_reviewer", is_dev_auth=True),
                "tok-fin": AuthenticatedCaller(caller_id="fin-a", role="finance_reviewer", reviewer_id="fin_alice", is_dev_auth=True),
                "tok-fin-rogue": AuthenticatedCaller(caller_id="fin-r", role="finance_reviewer", reviewer_id="fin_rogue", is_dev_auth=True),
            }
        )

        # Instance 1: Submit -> approve with unknown gateway exception -> pauses at manual_reconciliation_node
        gw_exc = MockPaymentGateway("exception")
        app1 = _build_durable_app(
            persist_dir=persist_dir,
            col=col,
            provider=provider,
            auth=auth,
            gateway=gw_exc,
            email_provider=MockEmailNotificationProvider("success"),
        )
        with TestClient(app1) as c1:
            r_sub = c1.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-cust"},
                json={
                    "order_id": order.order_id,
                    "transaction_id": pay.transaction_id,
                    "refund_amount": "90.00",
                    "refund_reason": "Damaged ceramic lamp arrived cracked inside crushed box",
                    "customer_message": "Cracked lamp inside delivery box.",
                    "idempotency_key": f"dur-rec-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["cracked ceramic lamp inside crushed box"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            refund_id = r_sub.json()["refund_id"]
            thread_id = r_sub.json()["thread_id"]
            approval_id = get_approvals_by_refund_id(db, refund_id)[0].approval_id

            assert c1.post(f"/api/v1/reviews/{approval_id}/claim", headers={"Authorization": "Bearer tok-alice"}).status_code == 200
            r_dec = c1.post(
                f"/api/v1/reviews/{approval_id}/decision",
                headers={"Authorization": "Bearer tok-alice"},
                json={"decision": "approved"},
            )
            assert r_dec.status_code == 200
            assert r_dec.json()["requires_manual_reconciliation"] is True
            case_id = c1.get("/api/v1/reconciliation/cases", headers={"Authorization": "Bearer tok-fin"}).json()["items"][0]["case_id"]

        # Instance 2 (restart while paused at reconciliation!): unauthorized blocked, assign + resolve unknown_escalate
        app2 = _build_durable_app(
            persist_dir=persist_dir,
            col=col,
            provider=provider,
            auth=auth,
            gateway=MockPaymentGateway("success"),
            email_provider=MockEmailNotificationProvider("success"),
        )
        with TestClient(app2) as c2:
            assert (
                c2.post(
                    f"/api/v1/reconciliation/cases/{case_id}/assign",
                    headers={"Authorization": "Bearer tok-fin-rogue"},
                ).status_code
                == 403
            )
            r_ass = c2.post(
                f"/api/v1/reconciliation/cases/{case_id}/assign",
                headers={"Authorization": "Bearer tok-fin"},
            )
            assert r_ass.status_code == 200
            assert r_ass.json()["execution_mode"] == "workflow_resume"
            assert r_ass.json()["thread_id"] == thread_id

            r_esc = c2.post(
                f"/api/v1/reconciliation/cases/{case_id}/resolve",
                headers={"Authorization": "Bearer tok-fin"},
                json={"decision": "unknown_escalate", "notes": "Escalated before second restart"},
            )
            assert r_esc.status_code == 200
            assert r_esc.json()["reconciliation_status"] == "escalated"

        # Instance 3 (restart after workflow ended on unknown_escalate!): continue via service_reentry
        app3 = _build_durable_app(
            persist_dir=persist_dir,
            col=col,
            provider=provider,
            auth=auth,
            gateway=MockPaymentGateway("success"),
            email_provider=MockEmailNotificationProvider("success"),
        )
        with TestClient(app3) as c3:
            r_note = c3.post(
                f"/api/v1/reconciliation/cases/{case_id}/notes",
                headers={"Authorization": "Bearer tok-fin"},
                json={"note": "Post-restart acquirer trace confirmed settlement"},
            )
            assert r_note.status_code == 200
            assert r_note.json()["execution_mode"] == "service_reentry"

            r_fin = c3.post(
                f"/api/v1/reconciliation/cases/{case_id}/resolve",
                headers={"Authorization": "Bearer tok-fin"},
                json={
                    "decision": "payment_succeeded",
                    "gateway_reference": "DURABLE-BANK-REF-90",
                    "notes": "Resolved cleanly post-restart",
                },
            )
            assert r_fin.status_code == 200
            assert r_fin.json()["execution_mode"] == "service_reentry"
            assert r_fin.json()["reconciliation_status"] == "resolved"
            assert r_fin.json()["refund_status"] == "completed"
            assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 1
            assert get_refund_by_id(db, refund_id).refund_status == "completed"

        # Corrupt checkpoint test: corrupt latest PostgresSaver checkpoint bytes on a synthetic thread -> controlled 409/no fabrication
        bad_tid = f"refund-wf-corrupt-{uuid.uuid4().hex[:8]}"
        order_c = create_order(db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("30.00")))
        created_orders.append(order_c.order_id)
        pay_c = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_c.order_id,
                payment_amount=Decimal("30.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()
        with TestClient(app3) as c3:
            r_c_sub = c3.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-cust"},
                json={
                    "order_id": order_c.order_id,
                    "transaction_id": pay_c.transaction_id,
                    "refund_amount": "30.00",
                    "refund_reason": "Damaged ceramic lamp arrived cracked inside crushed box",
                    "customer_message": "Lamp cracked.",
                    "idempotency_key": f"dur-bad-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["cracked ceramic lamp"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            bad_refund_id = r_c_sub.json()["refund_id"]
            bad_tid = r_c_sub.json()["thread_id"]
            bad_app_id = get_approvals_by_refund_id(db, bad_refund_id)[0].approval_id
            assert c3.post(f"/api/v1/reviews/{bad_app_id}/claim", headers={"Authorization": "Bearer tok-alice"}).status_code == 200

            # Corrupt persisted checkpoint payload directly in PostgreSQL
            db.execute(
                text("UPDATE checkpoints SET checkpoint = :bad_json WHERE thread_id = :tid"),
                {"bad_json": '{"v": 1, "not_valid_checkpoint": true}', "tid": bad_tid},
            )
            db.commit()

            r_corrupt_dec = c3.post(
                f"/api/v1/reviews/{bad_app_id}/decision",
                headers={"Authorization": "Bearer tok-alice"},
                json={"decision": "approved"},
            )
            assert r_corrupt_dec.status_code == 409
            assert r_corrupt_dec.json()["error_code"] == "CHECKPOINT_UNAVAILABLE"
            assert get_payment_attempts_by_refund_id(db, bad_refund_id) == []
    finally:
        _cleanup(db, created_customers, created_orders)


def test_durable_concurrent_refund_submission_and_decision_execution_safety(db, tmp_path):
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db,
            CustomerCreate(name="Conc Cust", email=f"dur.conc.{uuid.uuid4().hex[:6]}@example.com"),
        )
        created_customers.append(cust.customer_id)
        order = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("60.00"))
        )
        created_orders.append(order.order_id)
        pay = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("60.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        auth = DevTokenAuthenticator(
            {
                "tok-cust": AuthenticatedCaller(caller_id="c1", role="customer", customer_id=cust.customer_id, is_dev_auth=True),
                "tok-alice": AuthenticatedCaller(caller_id="rev-a", role="human_reviewer", reviewer_id="alice_reviewer", is_dev_auth=True),
            }
        )
        gw = MockPaymentGateway("success")
        app = _build_durable_app(
            persist_dir=persist_dir,
            col=col,
            provider=provider,
            auth=auth,
            gateway=gw,
            email_provider=MockEmailNotificationProvider("success"),
        )
        shared_idem = f"dur-conc-{uuid.uuid4().hex[:8]}"

        with TestClient(app) as client:
            def _submit():
                return client.post(
                    "/api/v1/refunds",
                    headers={"Authorization": "Bearer tok-cust"},
                    json={
                        "order_id": order.order_id,
                        "transaction_id": pay.transaction_id,
                        "refund_amount": "60.00",
                        "refund_reason": "Damaged ceramic lamp arrived cracked inside crushed box",
                        "customer_message": "Broken lamp.",
                        "idempotency_key": shared_idem,
                        "submitted_evidence": {
                            "has_photos": True,
                            "photo_descriptions": ["cracked ceramic lamp"],
                            "has_packaging_evidence": True,
                            "days_since_delivery": 2,
                            "days_since_issue_reported": 1,
                            "evidence_matches_order": True,
                        },
                    },
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                sub_resps = [f.result() for f in [pool.submit(_submit) for _ in range(4)]]

            assert all(r.status_code in {200, 202} for r in sub_resps)
            refund_ids = {r.json()["refund_id"] for r in sub_resps}
            assert len(refund_ids) == 1
            refund_id = next(iter(refund_ids))
            assert len(get_refunds_by_order_id(db, order.order_id)) == 1

            approval_id = get_approvals_by_refund_id(db, refund_id)[0].approval_id
            assert client.post(f"/api/v1/reviews/{approval_id}/claim", headers={"Authorization": "Bearer tok-alice"}).status_code == 200

            def _decide():
                return client.post(
                    f"/api/v1/reviews/{approval_id}/decision",
                    headers={"Authorization": "Bearer tok-alice"},
                    json={"decision": "approved"},
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                dec_resps = [f.result() for f in [pool.submit(_decide) for _ in range(4)]]

            assert any(r.status_code == 200 for r in dec_resps)
            assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 1
            assert len(gw.invocations) == 1
    finally:
        _cleanup(db, created_customers, created_orders)
