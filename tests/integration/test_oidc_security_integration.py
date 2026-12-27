from concurrent.futures import ThreadPoolExecutor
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


def test_oidc_jit_customer_onboarding_lifecycle_and_concurrency(db, tmp_path, monkeypatch):
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    priv1, jwk1 = _gen_rsa_jwk("auth0-key-1")

    class _MockJWKSHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/.well-known/jwks.json":
                body = json.dumps({"keys": [jwk1]}).encode("utf-8")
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
        unlinked_email = f"unlinked.{uuid.uuid4().hex[:8]}@example.com"
        unlinked_cust = create_customer(
            db,
            CustomerCreate(name="Legacy Unlinked", email=unlinked_email),
        )
        other_cust = create_customer(
            db,
            CustomerCreate(
                name="Other Customer",
                email=f"other.{uuid.uuid4().hex[:8]}@example.com",
            ),
        )
        created_customers.extend([unlinked_cust.customer_id, other_cust.customer_id])
        other_order = create_order(
            db,
            OrderCreate(customer_id=other_cust.customer_id, total_amount=Decimal("50.00")),
        )
        created_orders.append(other_order.order_id)
        other_pay = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=other_order.order_id,
                payment_amount=Decimal("50.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        issuer = "https://mock-auth0.refundflow.test/"
        audience = "https://api.refundflow-ai"
        monkeypatch.setenv("AUTH_MODE", "oidc")
        monkeypatch.setenv("OIDC_ISSUER", issuer)
        monkeypatch.setenv("OIDC_AUDIENCE", audience)
        monkeypatch.setenv("OIDC_JWKS_URL", f"http://127.0.0.1:{jwks_port}/.well-known/jwks.json")
        monkeypatch.setenv("OIDC_ALGORITHMS", "RS256")
        monkeypatch.setenv("OIDC_ROLE_CLAIM", "https://refundflow-ai/roles")
        monkeypatch.setenv("OIDC_EMAIL_CLAIM", "https://refundflow-ai/email,email")
        monkeypatch.setenv(
            "OIDC_EMAIL_VERIFIED_CLAIM",
            "https://refundflow-ai/email_verified,email_verified",
        )
        monkeypatch.setenv("OIDC_NAME_CLAIM", "https://refundflow-ai/name,name")
        monkeypatch.setenv("OIDC_JIT_CUSTOMER_ONBOARDING", "true")
        monkeypatch.setenv(
            "OIDC_ROLE_MAP_JSON",
            json.dumps(
                {
                    "customer": "customer",
                    "human_reviewer": "human_reviewer",
                    "finance_reviewer": "finance_reviewer",
                }
            ),
        )
        monkeypatch.setenv("VIRA_AUTHORIZED_REVIEWERS", "alice_reviewer")
        monkeypatch.setenv("VIRA_AUTHORIZED_FINANCE_REVIEWERS", "fin_alice")
        monkeypatch.setenv("VIRA_AUTHORIZED_OPS_USERS", "ops-admin-sub")

        def _sign_auth0(*, sub: str, roles: list[str], extra: dict | None = None) -> str:
            now = datetime.now(timezone.utc)
            payload = {
                "sub": sub,
                "iss": issuer,
                "aud": audience,
                "iat": int(now.timestamp()),
                "exp": int((now + timedelta(minutes=10)).timestamp()),
                "https://refundflow-ai/roles": roles,
                **(extra or {}),
            }
            return jwt.encode(payload, priv1, algorithm="RS256", headers={"kid": "auth0-key-1"})

        app = create_app(
            session_factory=SessionLocal,
            auth_mode="oidc",
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            checkpointer_backend="postgres",
            rate_limit_enabled=False,
        )

        with TestClient(app) as client:
            # 1. First login creates PostgreSQL Customer via verified sub + email_verified=True
            jit_sub = f"auth0|cust-{uuid.uuid4().hex[:10]}"
            jit_email = f"JIT.Cust.{uuid.uuid4().hex[:6]}@Example.COM"
            tok_first = _sign_auth0(
                sub=jit_sub,
                roles=["customer"],
                extra={
                    "https://refundflow-ai/email": jit_email,
                    "https://refundflow-ai/email_verified": True,
                    "https://refundflow-ai/name": "JIT Customer",
                },
            )
            r1 = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_first}"})
            assert r1.status_code == 200
            body1 = r1.json()
            assert body1["caller_id"] == jit_sub
            assert body1["role"] == "customer"
            jit_cid = body1["customer_id"]
            assert isinstance(jit_cid, int) and jit_cid > 0
            created_customers.append(jit_cid)

            # 2. Repeat login returns identical customer_id without creating duplicate rows
            r2 = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_first}"})
            assert r2.status_code == 200
            assert r2.json()["customer_id"] == jit_cid
            assert db.query(Customer).filter(Customer.oidc_sub == jit_sub).count() == 1

            # 3. Unverified email fails closed (403) and inserts zero rows
            unv_sub = f"auth0|unv-{uuid.uuid4().hex[:8]}"
            unv_email = f"unv.{uuid.uuid4().hex[:6]}@example.com"
            tok_unv = _sign_auth0(
                sub=unv_sub,
                roles=["customer"],
                extra={
                    "https://refundflow-ai/email": unv_email,
                    "https://refundflow-ai/email_verified": False,
                    "https://refundflow-ai/name": "Unverified",
                },
            )
            assert (
                client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_unv}"}).status_code
                == 403
            )
            assert db.query(Customer).filter(Customer.oidc_sub == unv_sub).count() == 0

            # 4. Pre-existing email with oidc_sub=None (even mixed case) is NEVER auto-linked
            tok_collision = _sign_auth0(
                sub=f"auth0|takeover-{uuid.uuid4().hex[:8]}",
                roles=["customer"],
                extra={
                    "https://refundflow-ai/email": unlinked_email.upper(),
                    "https://refundflow-ai/email_verified": True,
                    "https://refundflow-ai/name": "Takeover Attempt",
                },
            )
            assert (
                client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_collision}"}).status_code
                == 403
            )
            db.expire_all()
            assert db.query(Customer).filter(Customer.customer_id == unlinked_cust.customer_id).one().oidc_sub is None

            # 5. Concurrent first-login requests for the exact same sub resolve to one single customer_id
            conc_sub = f"auth0|conc-{uuid.uuid4().hex[:10]}"
            conc_email = f"conc.{uuid.uuid4().hex[:6]}@example.com"
            tok_conc = _sign_auth0(
                sub=conc_sub,
                roles=["customer"],
                extra={
                    "https://refundflow-ai/email": conc_email,
                    "https://refundflow-ai/email_verified": True,
                    "https://refundflow-ai/name": "Concurrent User",
                },
            )

            def _hit_auth_me():
                return client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_conc}"})

            with ThreadPoolExecutor(max_workers=4) as pool:
                responses = list(pool.map(lambda _i: _hit_auth_me(), range(4)))
            assert all(resp.status_code == 200 for resp in responses)
            conc_ids = {resp.json()["customer_id"] for resp in responses}
            assert len(conc_ids) == 1
            conc_cid = next(iter(conc_ids))
            created_customers.append(conc_cid)
            assert db.query(Customer).filter(Customer.oidc_sub == conc_sub).count() == 1

            # 6. Unauthorized role claims rejected; browser-supplied customer_id rejected; order ownership enforced
            for bad_role in ("admin", "ops", "superadmin"):
                tok_bad_role = _sign_auth0(sub=f"auth0|esc-{bad_role}", roles=[bad_role])
                assert (
                    client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_bad_role}"}).status_code
                    == 403
                )
            tok_rev_no_id = _sign_auth0(sub="auth0|no-rid", roles=["human_reviewer"])
            assert (
                client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_rev_no_id}"}).status_code
                == 403
            )

            # Browser payload cannot inject customer_id (422 extra="forbid")
            assert (
                client.post(
                    "/api/v1/refunds",
                    headers={"Authorization": f"Bearer {tok_first}"},
                    json={
                        "customer_id": other_cust.customer_id,
                        "order_id": other_order.order_id,
                        "transaction_id": other_pay.transaction_id,
                        "refund_amount": "10.00",
                        "refund_reason": "Injected customer_id attempt",
                    },
                ).status_code
                == 422
            )
            # Ownership check prevents accessing another customer's order (403)
            assert (
                client.post(
                    "/api/v1/refunds",
                    headers={"Authorization": f"Bearer {tok_first}"},
                    json={
                        "order_id": other_order.order_id,
                        "transaction_id": other_pay.transaction_id,
                        "refund_amount": "10.00",
                        "refund_reason": "Cross-customer refund attempt",
                    },
                ).status_code
                == 403
            )
    finally:
        server.shutdown()
        server.server_close()
        _cleanup(db, created_customers, created_orders)


def test_oidc_jit_demo_mode_concurrency_existing_customer_and_safety_guards(
    db, tmp_path, monkeypatch
):
    from src.database.crud.customer import (
        create_customer,
        get_or_create_customer_by_oidc_sub,
        is_demo_payment_transaction,
    )
    from src.database.models import PaymentTransaction
    from src.schemas.customer import CustomerCreate

    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    priv1, jwk1 = _gen_rsa_jwk("auth0-demo-key")

    class _MockJWKSHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/.well-known/jwks.json":
                body = json.dumps({"keys": [jwk1]}).encode("utf-8")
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
        # Pre-existing customer onboarded BEFORE DEMO_MODE was enabled
        existing_sub = f"auth0|pre-existing-{uuid.uuid4().hex[:8]}"
        existing_cust = get_or_create_customer_by_oidc_sub(
            db,
            sub=existing_sub,
            email=f"pre.{uuid.uuid4().hex[:8]}@example.com",
            email_verified=True,
            name="Pre Existing",
            demo_mode=False,
        )
        created_customers.append(existing_cust.customer_id)

        issuer = "https://mock-auth0-demo.refundflow.test/"
        audience = "https://api.refundflow-ai"
        monkeypatch.setenv("AUTH_MODE", "oidc")
        monkeypatch.setenv("OIDC_ISSUER", issuer)
        monkeypatch.setenv("OIDC_AUDIENCE", audience)
        monkeypatch.setenv("OIDC_JWKS_URL", f"http://127.0.0.1:{jwks_port}/.well-known/jwks.json")
        monkeypatch.setenv("OIDC_ALGORITHMS", "RS256")
        monkeypatch.setenv("OIDC_ROLE_CLAIM", "https://refundflow-ai/roles")
        monkeypatch.setenv("OIDC_EMAIL_CLAIM", "https://refundflow-ai/email,email")
        monkeypatch.setenv(
            "OIDC_EMAIL_VERIFIED_CLAIM",
            "https://refundflow-ai/email_verified,email_verified",
        )
        monkeypatch.setenv("OIDC_NAME_CLAIM", "https://refundflow-ai/name,name")
        monkeypatch.setenv("OIDC_JIT_CUSTOMER_ONBOARDING", "true")
        monkeypatch.setenv("OIDC_ROLE_MAP_JSON", json.dumps({"customer": "customer"}))
        monkeypatch.setenv("PAYMENT_GATEWAY_PROVIDER", "mock")

        # 1. Fail-closed guards: DEMO_MODE forbidden in production or with non-mock payment gateways
        with pytest.raises(ValueError, match="DEMO_MODE"):
            create_app(
                session_factory=SessionLocal,
                auth_mode="oidc",
                app_env="production",
                trusted_hosts=["api.example.com"],
                demo_mode=True,
                persist_directory=persist_dir,
                collection_name=col,
                embedding_provider=provider,
                auto_index_policies=False,
                workflow=object(),
            )
        monkeypatch.setenv("PAYMENT_GATEWAY_PROVIDER", "razorpay")
        with pytest.raises(ValueError, match="PAYMENT_GATEWAY_PROVIDER='mock'"):
            create_app(
                session_factory=SessionLocal,
                auth_mode="oidc",
                app_env="staging",
                demo_mode=True,
                persist_directory=persist_dir,
                collection_name=col,
                embedding_provider=provider,
                auto_index_policies=False,
                workflow=object(),
            )
        monkeypatch.setenv("PAYMENT_GATEWAY_PROVIDER", "mock")

        def _sign_auth0(*, sub: str, extra: dict | None = None) -> str:
            now = datetime.now(timezone.utc)
            payload = {
                "sub": sub,
                "iss": issuer,
                "aud": audience,
                "iat": int(now.timestamp()),
                "exp": int((now + timedelta(minutes=10)).timestamp()),
                "https://refundflow-ai/roles": ["customer"],
                **(extra or {}),
            }
            return jwt.encode(payload, priv1, algorithm="RS256", headers={"kid": "auth0-demo-key"})

        app = create_app(
            session_factory=SessionLocal,
            auth_mode="oidc",
            app_env="development",
            demo_mode=True,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            checkpointer_backend="postgres",
            rate_limit_enabled=False,
        )

        with TestClient(app) as client:
            # 2. Existing customer does NOT receive demo orders when signing in with DEMO_MODE=true
            tok_existing = _sign_auth0(sub=existing_sub)
            r_existing_orders = client.get(
                "/api/v1/orders",
                headers={"Authorization": f"Bearer {tok_existing}"},
            )
            assert r_existing_orders.status_code == 200
            assert r_existing_orders.json()["total"] == 0

            # 3. 4 concurrent first-time logins provision exactly 1 customer, 1 demo order, 1 mock payment
            demo_sub = f"auth0|demo-conc-{uuid.uuid4().hex[:8]}"
            tok_demo = _sign_auth0(
                sub=demo_sub,
                extra={
                    "https://refundflow-ai/email": f"demo.conc.{uuid.uuid4().hex[:6]}@example.com",
                    "https://refundflow-ai/email_verified": True,
                    "https://refundflow-ai/name": "Concurrent Demo Customer",
                },
            )
            with ThreadPoolExecutor(max_workers=4) as pool:
                resps = list(
                    pool.map(
                        lambda _i: client.get(
                            "/api/v1/orders",
                            headers={"Authorization": f"Bearer {tok_demo}"},
                        ),
                        range(4),
                    )
                )
            assert all(r.status_code == 200 for r in resps)
            customer_ids = {r.json()["customer_id"] for r in resps}
            assert len(customer_ids) == 1
            demo_cid = next(iter(customer_ids))
            created_customers.append(demo_cid)

            db.expire_all()
            demo_orders = db.query(Order).filter(Order.customer_id == demo_cid).all()
            assert len(demo_orders) == 1
            created_orders.append(demo_orders[0].order_id)
            demo_payments = (
                db.query(PaymentTransaction)
                .filter(PaymentTransaction.order_id == demo_orders[0].order_id)
                .all()
            )
            assert len(demo_payments) == 1
            assert is_demo_payment_transaction(demo_payments[0]) is True

            # Verify GET /api/v1/orders payload labels synthetic demo data clearly
            orders_body = resps[0].json()
            assert orders_body["total"] == 1
            ord_item = orders_body["orders"][0]
            assert ord_item["is_demo"] is True
            assert ord_item["demo_label"] == "Demo Data (Synthetic)"
            assert ord_item["has_eligible_payment"] is True
            pay_item = ord_item["payments"][0]
            assert pay_item["is_demo"] is True
            assert pay_item["currency"] == "INR"
            assert pay_item["payment_status"] == "completed"

            # 4. Subsequent login never duplicates demo orders
            r_repeat = client.get("/api/v1/orders", headers={"Authorization": f"Bearer {tok_demo}"})
            assert r_repeat.status_code == 200
            assert r_repeat.json()["total"] == 1
            assert db.query(Order).filter(Order.customer_id == demo_cid).count() == 1

            # 5. Demo order goes through normal workflow + mandatory HITL (cannot auto-approve)
            r_sub = client.post(
                "/api/v1/refunds",
                headers={"Authorization": f"Bearer {tok_demo}"},
                json={
                    "order_id": ord_item["order_id"],
                    "transaction_id": pay_item["transaction_id"],
                    "refund_amount": "100.00",
                    "refund_reason": "Testing unused item return flow on demo order",
                },
            )
            assert r_sub.status_code == 202
            assert r_sub.json()["can_auto_approve"] is False
            assert r_sub.json()["can_execute_refund"] is False
    finally:
        server.shutdown()
        server.server_close()
        if created_customers:
            db.expire_all()
            extra_orders = [
                o.order_id
                for o in db.query(Order).filter(Order.customer_id.in_(created_customers)).all()
            ]
            for oid in extra_orders:
                if oid not in created_orders:
                    created_orders.append(oid)
        _cleanup(db, created_customers, created_orders)


def test_oidc_multi_role_admin_and_human_reviewer_end_to_end_access_and_allowlists(
    db, tmp_path, monkeypatch
):
    from src.database.models import LoginActivityEvent

    priv1, jwk1 = _gen_rsa_jwk("multi-e2e-key-1")
    issuer = "https://auth.example.com"
    audience = "https://api.example.com"
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_audit_ids: list[int] = []

    class _MultiRoleJWKSHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/.well-known/jwks.json":
                body = json.dumps({"keys": [jwk1]}).encode("utf-8")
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

    jwks_server = ThreadingHTTPServer(("127.0.0.1", 0), _MultiRoleJWKSHandler)
    jwks_port = jwks_server.server_address[1]
    srv_thread = threading.Thread(target=jwks_server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        monkeypatch.setenv("ALLOW_LOCALHOST_HTTP_IN_DEV", "true")
        monkeypatch.setenv("AUTH_MODE", "oidc")
        monkeypatch.setenv("OIDC_ALGORITHMS", "RS256")
        monkeypatch.setenv("OIDC_ISSUER", issuer)
        monkeypatch.setenv("OIDC_AUDIENCE", audience)
        monkeypatch.setenv("OIDC_JWKS_URL", f"http://127.0.0.1:{jwks_port}/.well-known/jwks.json")
        monkeypatch.setenv("OIDC_ROLE_CLAIM", "https://refundflow-ai/roles")
        monkeypatch.setenv("OIDC_REVIEWER_ID_CLAIM", "https://refundflow-ai/reviewer_id,reviewer_id")
        monkeypatch.setenv("OIDC_EMAIL_CLAIM", "https://refundflow-ai/email,email")
        monkeypatch.setenv("OIDC_EMAIL_VERIFIED_CLAIM", "https://refundflow-ai/email_verified,email_verified")
        monkeypatch.setenv("OIDC_NAME_CLAIM", "https://refundflow-ai/name,name")
        monkeypatch.setenv(
            "OIDC_ROLE_MAP_JSON",
            json.dumps(
                {
                    "customer": "customer",
                    "human_reviewer": "human_reviewer",
                    "finance_reviewer": "finance_reviewer",
                    "admin": "admin",
                }
            ),
        )
        monkeypatch.setenv("VIRA_AUTHORIZED_REVIEWERS", "varnit_rev,rev_only")
        monkeypatch.setenv("VIRA_AUTHORIZED_FINANCE_REVIEWERS", "fin_alice")
        monkeypatch.setenv("VIRA_AUTHORIZED_OPS_USERS", "auth0|varnit-multi")

        def _sign(*, sub: str, roles: list[str], extra: dict | None = None) -> str:
            now = datetime.now(timezone.utc)
            payload = {
                "sub": sub,
                "iss": issuer,
                "aud": audience,
                "iat": int(now.timestamp()),
                "exp": int((now + timedelta(minutes=10)).timestamp()),
                "https://refundflow-ai/roles": roles,
                **(extra or {}),
            }
            return jwt.encode(payload, priv1, algorithm="RS256", headers={"kid": "multi-e2e-key-1"})

        app = create_app(
            session_factory=SessionLocal,
            auth_mode="oidc",
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            checkpointer_backend="postgres",
            rate_limit_enabled=False,
        )

        with TestClient(app) as client:
            tok_multi = _sign(
                sub="auth0|varnit-multi",
                roles=["admin", "human_reviewer"],
                extra={
                    "https://refundflow-ai/reviewer_id": "varnit_rev",
                    "https://refundflow-ai/email": "varnit.multi@example.com",
                    "https://refundflow-ai/email_verified": True,
                    "https://refundflow-ai/name": "Varnit Multi",
                },
            )
            r_me = client.get(
                "/api/v1/auth/me",
                params={"auth_action": "login"},
                headers={"Authorization": f"Bearer {tok_multi}"},
            )
            assert r_me.status_code == 200
            me = r_me.json()
            assert me["role"] == "admin"
            assert me["roles"] == ["admin", "human_reviewer"]
            assert me["reviewer_id"] == "varnit_rev"

            # Authorized access to BOTH Operations Admin AND Human Reviewer endpoints
            assert (
                client.get("/api/v1/ops/summary", headers={"Authorization": f"Bearer {tok_multi}"}).status_code
                == 200
            )
            assert (
                client.get("/api/v1/reviews", headers={"Authorization": f"Bearer {tok_multi}"}).status_code
                == 200
            )
            r_login_act = client.get(
                "/api/v1/ops/login-activity",
                params={"role": "human_reviewer", "email": "varnit.multi"},
                headers={"Authorization": f"Bearer {tok_multi}"},
            )
            assert r_login_act.status_code == 200
            assert r_login_act.json()["total"] >= 1
            created_audit_ids.extend(
                [int(it["event_id"]) for it in r_login_act.json()["items"]]
            )

            # Denied workspaces remain denied (finance reconciliation & customer portal)
            assert (
                client.get(
                    "/api/v1/reconciliation/cases",
                    headers={"Authorization": f"Bearer {tok_multi}"},
                ).status_code
                == 403
            )
            assert (
                client.get("/api/v1/orders", headers={"Authorization": f"Bearer {tok_multi}"}).status_code
                == 403
            )

            # Admin + human_reviewer NOT on VIRA_AUTHORIZED_OPS_USERS is denied ops (403)
            tok_not_ops = _sign(
                sub="auth0|rev-only-user",
                roles=["admin", "human_reviewer"],
                extra={"https://refundflow-ai/reviewer_id": "rev_only"},
            )
            assert (
                client.get("/api/v1/ops/summary", headers={"Authorization": f"Bearer {tok_not_ops}"}).status_code
                == 403
            )
            assert (
                client.get(
                    "/api/v1/ops/login-activity",
                    headers={"Authorization": f"Bearer {tok_not_ops}"},
                ).status_code
                == 403
            )
            assert (
                client.get("/api/v1/reviews", headers={"Authorization": f"Bearer {tok_not_ops}"}).status_code
                == 200
            )

            # Customer + admin conflict rejected fail-closed (403)
            tok_cust_admin = _sign(
                sub="auth0|cust-esc",
                roles=["customer", "admin"],
            )
            assert (
                client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_cust_admin}"}).status_code
                == 403
            )
    finally:
        jwks_server.shutdown()
        jwks_server.server_close()
        db.expire_all()
        if created_audit_ids:
            db.query(LoginActivityEvent).filter(
                LoginActivityEvent.event_id.in_(created_audit_ids)
            ).delete(synchronize_session=False)
        db.query(LoginActivityEvent).filter(
            LoginActivityEvent.caller_id.in_(("auth0|varnit-multi", "auth0|cust-esc"))
        ).delete(synchronize_session=False)
        db.commit()
