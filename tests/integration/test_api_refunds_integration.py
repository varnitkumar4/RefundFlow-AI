from decimal import Decimal
import hashlib
import hmac
import json
import uuid

from fastapi.testclient import TestClient
import pytest

from src.agents import SubmittedEvidenceMetadata
from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator
from src.database.connection import SessionLocal
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.refund import get_refunds_by_order_id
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


def _setup_indexed_chroma(tmp_path):
    provider = MockEmbeddingProvider(dimension=128)
    persist_dir = str(tmp_path / f"chroma_api_{uuid.uuid4().hex[:8]}")
    collection_name = f"api_policies_{uuid.uuid4().hex[:8]}"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks,
        embedding_provider=provider,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    return persist_dir, collection_name, provider


def _sign_webhook(raw_body: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def test_api_health_submit_replay_conflict_ownership_status_and_detail(db, tmp_path):
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    try:
        cust_a = create_customer(
            db,
            CustomerCreate(name="API Cust A", email=f"api.a.{uuid.uuid4().hex[:6]}@example.com"),
        )
        cust_b = create_customer(
            db,
            CustomerCreate(name="API Cust B", email=f"api.b.{uuid.uuid4().hex[:6]}@example.com"),
        )
        created_customers.extend([cust_a.customer_id, cust_b.customer_id])

        order_a = create_order(
            db,
            OrderCreate(customer_id=cust_a.customer_id, total_amount=Decimal("110.00")),
        )
        created_orders.append(order_a.order_id)

        pay_a = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_a.order_id,
                payment_amount=Decimal("110.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        auth = DevTokenAuthenticator(
            {
                "tok-a": AuthenticatedCaller(
                    caller_id="cust-a", role="customer", customer_id=cust_a.customer_id, is_dev_auth=True
                ),
                "tok-b": AuthenticatedCaller(
                    caller_id="cust-b", role="customer", customer_id=cust_b.customer_id, is_dev_auth=True
                ),
            }
        )
        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            authenticator=auth,
            default_email_provider=MockEmailNotificationProvider(),
        )

        with TestClient(app) as client:
            # 1. Health check passes with real DB + indexed ChromaDB
            r_health = client.get("/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "healthy"
            assert r_health.json()["db_ok"] is True
            assert r_health.json()["chroma_ok"] is True
            assert r_health.json()["chroma_chunks"] > 0

            # 2. Customer B cannot submit a refund for Customer A's order
            r_forbidden = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-b"},
                json={
                    "order_id": order_a.order_id,
                    "transaction_id": pay_a.transaction_id,
                    "refund_amount": "110.00",
                    "refund_reason": "Damaged lamp shade inside crushed delivery box",
                },
            )
            assert r_forbidden.status_code == 403
            assert get_refunds_by_order_id(db, order_a.order_id) == []

            # 3. Customer A submits valid damaged-item refund with photos
            idem = f"api-idem-{uuid.uuid4().hex[:8]}"
            r_sub = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-a"},
                json={
                    "order_id": order_a.order_id,
                    "transaction_id": pay_a.transaction_id,
                    "refund_amount": "110.00",
                    "refund_reason": "Damaged ceramic lamp cracked inside crushed box",
                    "idempotency_key": idem,
                    "customer_message": "Thank you for reviewing my damaged delivery request.",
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
            assert r_sub.status_code == 202
            sub_body = r_sub.json()
            refund_id = sub_body["refund_id"]
            original_tid = sub_body["thread_id"]
            assert refund_id is not None
            assert sub_body["interrupted"] is True
            assert sub_body["workflow_status"] == "awaiting_human_approval"
            assert sub_body["can_auto_approve"] is False
            assert sub_body["can_execute_refund"] is False
            assert sub_body["image_contents_verified"] is False

            # 4. Idempotent replay returns same refund_id and canonical thread_id, 1 DB row
            r_replay = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-a"},
                json={
                    "order_id": order_a.order_id,
                    "transaction_id": pay_a.transaction_id,
                    "refund_amount": "110.00",
                    "refund_reason": "Damaged ceramic lamp cracked inside crushed box",
                    "idempotency_key": idem,
                    "customer_message": "Thank you for reviewing my damaged delivery request.",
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
            assert r_replay.status_code == 200
            assert r_replay.json()["refund_id"] == refund_id
            assert r_replay.json()["thread_id"] == original_tid
            assert len(get_refunds_by_order_id(db, order_a.order_id)) == 1

            # 5. Idempotency conflict returns 409
            r_conflict = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-a"},
                json={
                    "order_id": order_a.order_id,
                    "transaction_id": pay_a.transaction_id,
                    "refund_amount": "55.00",
                    "refund_reason": "Changed refund amount on same key",
                    "idempotency_key": idem,
                },
            )
            assert r_conflict.status_code == 409

            # 6. Status & detail enforce ownership and omit private diagnostics
            assert (
                client.get(
                    f"/api/v1/refunds/{refund_id}/status",
                    headers={"Authorization": "Bearer tok-b"},
                ).status_code
                == 403
            )
            r_status = client.get(
                f"/api/v1/refunds/{refund_id}/status",
                headers={"Authorization": "Bearer tok-a"},
            )
            assert r_status.status_code == 200
            assert r_status.json()["checkpoint_available"] is True
            assert r_status.json()["interrupted"] is True
            assert r_status.json()["attempts_used"] == 0

            r_detail = client.get(
                f"/api/v1/refunds/{refund_id}",
                headers={"Authorization": "Bearer tok-a"},
            )
            assert r_detail.status_code == 200
            detail_json = r_detail.json()
            assert detail_json["refund_id"] == refund_id
            assert detail_json["image_contents_verified"] is False
            assert "fraud_result" not in detail_json

            # 7. Missing thread mapping (simulating process restart) degrades gracefully
            app.state.thread_store.remove_thread_mapping(refund_id)
            r_status_missing_cp = client.get(
                f"/api/v1/refunds/{refund_id}/status",
                headers={"Authorization": "Bearer tok-a"},
            )
            assert r_status_missing_cp.status_code == 200
            assert r_status_missing_cp.json()["checkpoint_available"] is False
            assert r_status_missing_cp.json()["workflow_status"] is None
    finally:
        _cleanup(db, created_customers, created_orders)


def test_api_evidence_pause_resume_and_signed_webhook_integration(db, tmp_path):
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db,
            CustomerCreate(name="API Ev Cust", email=f"api.ev.{uuid.uuid4().hex[:6]}@example.com"),
        )
        created_customers.append(cust.customer_id)

        order_ev = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("75.00"))
        )
        order_wh = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("45.00"))
        )
        created_orders.extend([order_ev.order_id, order_wh.order_id])

        pay_ev = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_ev.order_id,
                payment_amount=Decimal("75.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        pay_wh = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_wh.order_id,
                payment_amount=Decimal("45.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        webhook_secret = "integration-wh-secret-2026"
        auth = DevTokenAuthenticator(
            {
                "tok-ev": AuthenticatedCaller(
                    caller_id="cust-ev", role="customer", customer_id=cust.customer_id, is_dev_auth=True
                )
            }
        )
        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            auto_index_policies=False,
            authenticator=auth,
            webhook_secret=webhook_secret,
            default_email_provider=MockEmailNotificationProvider(),
        )

        with TestClient(app) as client:
            # 1. Submit damaged-item refund without photos -> pauses at awaiting_customer_evidence
            r_ev_start = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-ev"},
                json={
                    "order_id": order_ev.order_id,
                    "transaction_id": pay_ev.transaction_id,
                    "refund_amount": "75.00",
                    "refund_reason": "Damaged ceramic mug cracked handle inside box",
                    "idempotency_key": f"ev-api-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_photos": False,
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert r_ev_start.status_code == 202
            ev_body = r_ev_start.json()
            assert ev_body["workflow_status"] == "awaiting_customer_evidence"
            assert ev_body["refund_status"] == "awaiting_evidence"
            refund_ev_id = ev_body["refund_id"]
            ev_tid = ev_body["thread_id"]

            # 2. Resume evidence on same thread -> creates 0 duplicate RefundRequest rows
            r_ev_resume = client.post(
                f"/api/v1/refunds/{refund_ev_id}/evidence",
                headers={"Authorization": "Bearer tok-ev"},
                json={
                    "customer_message": "Attached photo of cracked handle.",
                    "submitted_evidence": SubmittedEvidenceMetadata(
                        has_photos=True,
                        photo_descriptions=("cracked ceramic mug handle closeup photo",),
                        has_packaging_evidence=True,
                        days_since_delivery=2,
                        days_since_issue_reported=1,
                        evidence_matches_order=True,
                    ).model_dump(),
                },
            )
            assert r_ev_resume.status_code == 202
            resumed_body = r_ev_resume.json()
            assert resumed_body["refund_id"] == refund_ev_id
            assert resumed_body["thread_id"] == ev_tid
            assert resumed_body["workflow_status"] == "awaiting_human_approval"
            assert resumed_body["image_contents_verified"] is False
            assert len(get_refunds_by_order_id(db, order_ev.order_id)) == 1

            # 3. Signed webhook ingestion + replay idempotency
            wh_bytes = json.dumps(
                {
                    "customer_id": cust.customer_id,
                    "order_id": order_wh.order_id,
                    "transaction_id": pay_wh.transaction_id,
                    "refund_amount": "45.00",
                    "refund_reason": "Damaged kettle cracked base inside box",
                    "idempotency_key": f"wh-api-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["cracked kettle base"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                }
            ).encode("utf-8")

            r_wh_bad = client.post(
                "/api/v1/webhooks/refunds",
                content=wh_bytes,
                headers={"Content-Type": "application/json", "X-Webhook-Signature": "sha256=" + "f" * 64},
            )
            assert r_wh_bad.status_code == 401
            assert get_refunds_by_order_id(db, order_wh.order_id) == []

            wh_sig = _sign_webhook(wh_bytes, webhook_secret)
            r_wh_ok = client.post(
                "/api/v1/webhooks/refunds",
                content=wh_bytes,
                headers={"Content-Type": "application/json", "X-Webhook-Signature": wh_sig},
            )
            assert r_wh_ok.status_code == 202
            wh_refund_id = r_wh_ok.json()["refund_id"]
            wh_tid = r_wh_ok.json()["thread_id"]

            r_wh_replay = client.post(
                "/api/v1/webhooks/refunds",
                content=wh_bytes,
                headers={"Content-Type": "application/json", "X-Webhook-Signature": wh_sig},
            )
            assert r_wh_replay.status_code == 200
            assert r_wh_replay.json()["refund_id"] == wh_refund_id
            assert r_wh_replay.json()["thread_id"] == wh_tid
            assert len(get_refunds_by_order_id(db, order_wh.order_id)) == 1
    finally:
        _cleanup(db, created_customers, created_orders)


def test_api_customer_orders_ownership_eligibility_and_empty_state_integration(db, tmp_path):
    from src.database.crud.refund import create_refund
    from src.schemas.refund import RefundRequestCreate

    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    try:
        cust_a = create_customer(
            db,
            CustomerCreate(name="Orders Cust A", email=f"orders.a.{uuid.uuid4().hex[:6]}@example.com"),
        )
        cust_b = create_customer(
            db,
            CustomerCreate(name="Orders Cust B", email=f"orders.b.{uuid.uuid4().hex[:6]}@example.com"),
        )
        cust_empty = create_customer(
            db,
            CustomerCreate(name="Orders Cust Empty", email=f"orders.empty.{uuid.uuid4().hex[:6]}@example.com"),
        )
        created_customers.extend([cust_a.customer_id, cust_b.customer_id, cust_empty.customer_id])

        ord_elig = create_order(db, OrderCreate(customer_id=cust_a.customer_id, total_amount=Decimal("100.00")))
        ord_pend = create_order(db, OrderCreate(customer_id=cust_a.customer_id, total_amount=Decimal("50.00")))
        ord_fail = create_order(db, OrderCreate(customer_id=cust_a.customer_id, total_amount=Decimal("75.00")))
        ord_ref = create_order(db, OrderCreate(customer_id=cust_a.customer_id, total_amount=Decimal("40.00")))
        ord_b = create_order(db, OrderCreate(customer_id=cust_b.customer_id, total_amount=Decimal("90.00")))
        created_orders.extend(
            [ord_elig.order_id, ord_pend.order_id, ord_fail.order_id, ord_ref.order_id, ord_b.order_id]
        )

        pay_elig = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord_elig.order_id,
                payment_amount=Decimal("100.00"),
                currency="INR",
                payment_status="completed",
                payment_method="card",
            ),
        )
        create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord_pend.order_id,
                payment_amount=Decimal("50.00"),
                currency="INR",
                payment_status="pending",
                payment_method="upi",
            ),
        )
        create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord_fail.order_id,
                payment_amount=Decimal("75.00"),
                currency="USD",
                payment_status="failed",
                payment_method="card",
            ),
        )
        pay_ref = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord_ref.order_id,
                payment_amount=Decimal("40.00"),
                currency="INR",
                payment_status="completed",
                payment_method="card",
            ),
        )
        pay_b = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord_b.order_id,
                payment_amount=Decimal("90.00"),
                currency="INR",
                payment_status="completed",
                payment_method="card",
            ),
        )
        active_refund = create_refund(
            db,
            RefundRequestCreate(
                order_id=ord_ref.order_id,
                transaction_id=pay_ref.transaction_id,
                refund_amount=Decimal("40.00"),
                refund_reason="Damaged packaging on arrival",
            ),
        )
        db.commit()

        auth = DevTokenAuthenticator(
            {
                "tok-a": AuthenticatedCaller(caller_id="cust-a", role="customer", customer_id=cust_a.customer_id, is_dev_auth=True),
                "tok-b": AuthenticatedCaller(caller_id="cust-b", role="customer", customer_id=cust_b.customer_id, is_dev_auth=True),
                "tok-empty": AuthenticatedCaller(caller_id="cust-empty", role="customer", customer_id=cust_empty.customer_id, is_dev_auth=True),
            }
        )
        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            authenticator=auth,
            checkpointer_backend="postgres",
            rate_limit_enabled=False,
        )

        with TestClient(app) as client:
            r_empty = client.get("/api/v1/orders", headers={"Authorization": "Bearer tok-empty"})
            assert r_empty.status_code == 200
            assert r_empty.json() == {
                "customer_id": cust_empty.customer_id,
                "orders": [],
                "total": 0,
            }

            r_a = client.get("/api/v1/orders", headers={"Authorization": "Bearer tok-a"})
            assert r_a.status_code == 200
            body_a = r_a.json()
            assert body_a["customer_id"] == cust_a.customer_id
            assert body_a["total"] == 4
            by_order = {o["order_id"]: o for o in body_a["orders"]}
            assert ord_b.order_id not in by_order

            assert by_order[ord_elig.order_id]["has_eligible_payment"] is True
            assert by_order[ord_elig.order_id]["eligibility_status"] == "eligible"
            assert by_order[ord_elig.order_id]["payments"][0]["transaction_id"] == pay_elig.transaction_id
            assert by_order[ord_elig.order_id]["payments"][0]["currency"] == "INR"

            assert by_order[ord_pend.order_id]["has_eligible_payment"] is False
            assert by_order[ord_pend.order_id]["eligibility_status"] == "pending_payment"

            assert by_order[ord_fail.order_id]["has_eligible_payment"] is False
            assert by_order[ord_fail.order_id]["eligibility_status"] == "ineligible_payment_status"

            assert by_order[ord_ref.order_id]["has_eligible_payment"] is False
            assert by_order[ord_ref.order_id]["eligibility_status"] == "already_refunded"
            assert by_order[ord_ref.order_id]["payments"][0]["existing_refund_id"] == active_refund.refund_id

            # Attempting to override customer_id via query string is rejected
            assert (
                client.get(
                    f"/api/v1/orders?customer_id={cust_b.customer_id}",
                    headers={"Authorization": "Bearer tok-a"},
                ).status_code
                == 422
            )

            # Customer B sees only Customer B's order
            r_b = client.get("/api/v1/orders", headers={"Authorization": "Bearer tok-b"})
            assert r_b.status_code == 200
            assert r_b.json()["total"] == 1
            assert r_b.json()["orders"][0]["order_id"] == ord_b.order_id
            assert r_b.json()["orders"][0]["payments"][0]["transaction_id"] == pay_b.transaction_id
    finally:
        _cleanup(db, created_customers, created_orders)
