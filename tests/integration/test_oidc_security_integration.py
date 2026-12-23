from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import uuid

from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
import jwt
from jwt.algorithms import RSAAlgorithm
import pytest

from src.api.app import create_app
from src.database.connection import SessionLocal
from src.database.crud.approval import get_approvals_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import get_refunds_by_order_id
from src.database.models import (
    APIRateLimit,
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


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _cleanup(db, customer_ids: list[int], order_ids: list[int], rate_keys: list[str] | None = None) -> None:
    if rate_keys:
        db.query(APIRateLimit).filter(APIRateLimit.rate_key.in_(rate_keys)).delete(
            synchronize_session=False
        )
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
    persist_dir = str(tmp_path / f"chroma_oidc_{uuid.uuid4().hex[:8]}")
    collection_name = f"oidc_policies_{uuid.uuid4().hex[:8]}"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks,
        embedding_provider=provider,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    return persist_dir, collection_name, provider


def _gen_rsa_jwk(kid: str) -> tuple[rsa.RSAPrivateKey, dict]:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk_dict = RSAAlgorithm.to_jwk(priv.public_key(), as_dict=True)
    jwk_dict["kid"] = kid
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "RS256"
    return priv, jwk_dict


def test_oidc_jwt_e2e_jwks_rotation_webhook_replay_and_shared_postgres_rate_limit(
    db, tmp_path, monkeypatch
):
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []
    rate_keys_used: list[str] = []

    priv1, jwk1 = _gen_rsa_jwk("idp-key-v1")
    priv2, jwk2 = _gen_rsa_jwk("idp-key-v2")
    jwks_state = {"keys": [jwk1]}

    class _MockJWKSHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/.well-known/jwks.json":
                body = json.dumps({"keys": jwks_state["keys"]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockJWKSHandler)
    jwks_port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        cust_a = create_customer(
            db, CustomerCreate(name="OIDC Cust A", email=f"oidc.a.{uuid.uuid4().hex[:6]}@example.com")
        )
        cust_b = create_customer(
            db, CustomerCreate(name="OIDC Cust B", email=f"oidc.b.{uuid.uuid4().hex[:6]}@example.com")
        )
        created_customers.extend([cust_a.customer_id, cust_b.customer_id])

        ord_a = create_order(db, OrderCreate(customer_id=cust_a.customer_id, total_amount=Decimal("65.00")))
        ord_wh = create_order(db, OrderCreate(customer_id=cust_a.customer_id, total_amount=Decimal("40.00")))
        created_orders.extend([ord_a.order_id, ord_wh.order_id])

        pay_a = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord_a.order_id,
                payment_amount=Decimal("65.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        pay_wh = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord_wh.order_id,
                payment_amount=Decimal("40.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        issuer = "https://mock-idp.refundflow.test/"
        audience = "refundflow-api"
        monkeypatch.setenv("AUTH_MODE", "oidc")
        monkeypatch.setenv("OIDC_ISSUER", issuer)
        monkeypatch.setenv("OIDC_AUDIENCE", audience)
        monkeypatch.setenv("OIDC_JWKS_URL", f"http://127.0.0.1:{jwks_port}/.well-known/jwks.json")
        monkeypatch.setenv("OIDC_ALGORITHMS", "RS256")
        monkeypatch.setenv(
            "OIDC_ROLE_MAP_JSON",
            json.dumps(
                {
                    "portal_customer": "customer",
                    "hitl_reviewer": "human_reviewer",
                    "finance_reviewer_role": "finance_reviewer",
                }
            ),
        )
        monkeypatch.setenv("VIRA_AUTHORIZED_REVIEWERS", "alice_reviewer")
        monkeypatch.setenv("VIRA_AUTHORIZED_FINANCE_REVIEWERS", "fin_alice")
        monkeypatch.setenv("VIRA_MOCK_GATEWAY_MODE", "success")
        monkeypatch.setenv("VIRA_MOCK_EMAIL_MODE", "success")
        monkeypatch.setenv("VIRA_WEBHOOK_SECRETS", "wh-secret-v1,wh-secret-v2")
        monkeypatch.setenv("WEBHOOK_REQUIRE_TIMESTAMP", "true")
        monkeypatch.setenv("WEBHOOK_REPLAY_WINDOW_SECONDS", "120")

        def _sign_oidc(priv_key, *, kid: str, sub: str, roles: list[str], extra: dict) -> str:
            now = datetime.now(timezone.utc)
            payload = {
                "sub": sub,
                "iss": issuer,
                "aud": audience,
                "iat": int(now.timestamp()),
                "exp": int((now + timedelta(minutes=10)).timestamp()),
                "roles": roles,
                **extra,
            }
            return jwt.encode(payload, priv_key, algorithm="RS256", headers={"kid": kid})

        tok_cust_a = _sign_oidc(
            priv1, kid="idp-key-v1", sub="idp-cust-a", roles=["portal_customer"], extra={"customer_id": cust_a.customer_id}
        )
        tok_cust_b = _sign_oidc(
            priv1, kid="idp-key-v1", sub="idp-cust-b", roles=["portal_customer"], extra={"customer_id": cust_b.customer_id}
        )
        tok_rev = _sign_oidc(
            priv2, kid="idp-key-v2", sub="idp-rev-alice", roles=["hitl_reviewer"], extra={"reviewer_id": "alice_reviewer"}
        )
        tok_fin = _sign_oidc(
            priv2, kid="idp-key-v2", sub="idp-fin-alice", roles=["finance_reviewer_role"], extra={"reviewer_id": "fin_alice"}
        )

        # Build two independent OIDC + PostgreSQL workers sharing PostgreSQL rate limiter & checkpoints
        app1 = create_app(
            session_factory=SessionLocal,
            auth_mode="oidc",
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            checkpointer_backend="postgres",
            rate_limit_enabled=True,
            rate_limit_backend="postgres",
            rate_limit_requests_per_minute=20,
        )
        app2 = create_app(
            session_factory=SessionLocal,
            auth_mode="oidc",
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            checkpointer_backend="postgres",
            rate_limit_enabled=True,
            rate_limit_backend="postgres",
            rate_limit_requests_per_minute=20,
        )

        # Track hashed token keys created in api_rate_limits for cleanup
        for raw_t in (tok_cust_a, tok_cust_b, tok_rev, tok_fin):
            rate_keys_used.append("tok:" + hashlib.sha256(raw_t.encode("utf-8")).hexdigest()[:32])
        rate_keys_used.append("ip:testclient")

        with TestClient(app1) as c1, TestClient(app2) as c2:
            # Swagger/OpenAPI hidden in OIDC mode
            assert c1.get("/docs").status_code == 404

            # 1. Customer ownership enforced with verified OIDC tokens
            assert (
                c1.post(
                    "/api/v1/refunds",
                    headers={"Authorization": f"Bearer {tok_cust_b}"},
                    json={
                        "order_id": ord_a.order_id,
                        "transaction_id": pay_a.transaction_id,
                        "refund_amount": "65.00",
                        "refund_reason": "Trying to access Customer A order via OIDC",
                    },
                ).status_code
                == 403
            )

            # 2. Customer A submits refund on Worker 1 using v1 key
            r_sub = c1.post(
                "/api/v1/refunds",
                headers={"Authorization": f"Bearer {tok_cust_a}"},
                json={
                    "order_id": ord_a.order_id,
                    "transaction_id": pay_a.transaction_id,
                    "refund_amount": "65.00",
                    "refund_reason": "Damaged monitor stand arrived bent",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["bent metal stand"],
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
            approval_id = get_approvals_by_refund_id(db, refund_id)[0].approval_id

            # 3. Simulate JWKS rotation on mock IdP server (add key-v2!) -> Worker 2 refreshes & verifies tok_rev
            jwks_state["keys"] = [jwk1, jwk2]

            # Finance role cannot claim human approval (403)
            assert (
                c2.post(
                    f"/api/v1/reviews/{approval_id}/claim",
                    headers={"Authorization": f"Bearer {tok_fin}"},
                ).status_code
                == 403
            )

            assert (
                c2.post(
                    f"/api/v1/reviews/{approval_id}/claim",
                    headers={"Authorization": f"Bearer {tok_rev}"},
                ).status_code
                == 200
            )
            r_dec = c2.post(
                f"/api/v1/reviews/{approval_id}/decision",
                headers={"Authorization": f"Bearer {tok_rev}"},
                json={"decision": "approved"},
            )
            assert r_dec.status_code == 200
            assert r_dec.json()["thread_id"] == thread_id
            assert r_dec.json()["refund_status"] == "executed"
            assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 1

            # 4. Signed webhook replay protection + secret rotation + idempotency
            wh_idem = f"oidc-wh-{uuid.uuid4().hex[:8]}"
            wh_body = json.dumps(
                {
                    "customer_id": cust_a.customer_id,
                    "order_id": ord_wh.order_id,
                    "transaction_id": pay_wh.transaction_id,
                    "refund_amount": "40.00",
                    "refund_reason": "Damaged keyboard frame",
                    "idempotency_key": wh_idem,
                }
            ).encode("utf-8")
            ts_now = int(datetime.now(timezone.utc).timestamp())
            sig_v2 = "sha256=" + hmac.new(
                b"wh-secret-v2", f"{ts_now}.".encode("utf-8") + wh_body, hashlib.sha256
            ).hexdigest()

            # Expired timestamp rejected
            ts_old = ts_now - 3600
            sig_old_ts = "sha256=" + hmac.new(
                b"wh-secret-v2", f"{ts_old}.".encode("utf-8") + wh_body, hashlib.sha256
            ).hexdigest()
            assert (
                c1.post(
                    "/api/v1/webhooks/refunds",
                    content=wh_body,
                    headers={"X-Webhook-Timestamp": str(ts_old), "X-Webhook-Signature": sig_old_ts},
                ).status_code
                == 401
            )

            # Valid rotated webhook delivers once, replay within window returns idempotent 200
            assert (
                c1.post(
                    "/api/v1/webhooks/refunds",
                    content=wh_body,
                    headers={"X-Webhook-Timestamp": str(ts_now), "X-Webhook-Signature": sig_v2},
                ).status_code
                == 202
            )
            assert (
                c2.post(
                    "/api/v1/webhooks/refunds",
                    content=wh_body,
                    headers={"X-Webhook-Timestamp": str(ts_now), "X-Webhook-Signature": sig_v2},
                ).status_code
                == 200
            )
            assert len(get_refunds_by_order_id(db, ord_wh.order_id)) == 1

            # 5. Shared PostgreSQL rate limit across Worker 1 and Worker 2
            app_rl_1 = create_app(
                session_factory=SessionLocal,
                auth_mode="oidc",
                persist_directory=persist_dir,
                collection_name=col,
                embedding_provider=provider,
                auto_index_policies=False,
                checkpointer_backend="postgres",
                rate_limit_enabled=True,
                rate_limit_backend="postgres",
                rate_limit_requests_per_minute=2,
            )
            app_rl_2 = create_app(
                session_factory=SessionLocal,
                auth_mode="oidc",
                persist_directory=persist_dir,
                collection_name=col,
                embedding_provider=provider,
                auto_index_policies=False,
                checkpointer_backend="postgres",
                rate_limit_enabled=True,
                rate_limit_backend="postgres",
                rate_limit_requests_per_minute=2,
            )
            tok_rl = _sign_oidc(
                priv2,
                kid="idp-key-v2",
                sub="idp-cust-rl",
                roles=["portal_customer"],
                extra={"customer_id": cust_b.customer_id},
            )
            rate_keys_used.append("tok:" + hashlib.sha256(tok_rl.encode("utf-8")).hexdigest()[:32])
            with TestClient(app_rl_1) as rc1, TestClient(app_rl_2) as rc2:
                assert rc1.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_rl}"}).status_code == 200
                assert rc2.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_rl}"}).status_code == 200
                r_limit = rc1.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_rl}"})
                assert r_limit.status_code == 429
                assert r_limit.json()["error_code"] == "RATE_LIMIT_EXCEEDED"
    finally:
        server.shutdown()
        server.server_close()
        _cleanup(db, created_customers, created_orders, rate_keys_used)
