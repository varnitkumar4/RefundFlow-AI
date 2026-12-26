"""Unit and FastAPI integration tests for Razorpay gateway, webhooks, and reconciliation lookup."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import hmac
import json
import time
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.app import create_app
from src.api.auth import AuthenticatedCaller, DevTokenAuthenticator
from src.config.settings import Settings, validate_production_deployment_settings
from src.database.models import Base, WebhookEventRecord
from src.rag.embeddings import MockEmbeddingProvider
from src.database.crud.approval import create_approval
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import create_refund, get_refund_by_id
from src.schemas.approval import HumanApprovalCreate
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.schemas.refund import RefundRequestCreate
from src.services.manual_reconciliation import (
    ReconciliationDecision,
    create_or_get_reconciliation_case,
    get_reconciliation_case_by_id,
    record_verified_payment_outcome,
    resolve_reconciliation_case,
)
from src.services.payment_gateway import (
    MockPaymentGateway,
    PaymentGatewayLookupRequest,
    PaymentGatewayRequest,
    PaymentGatewayResponse,
    RazorpayConfig,
    RazorpayPaymentGateway,
    execute_refund_payment,
)
from src.services.refund_status import transition_refund_status


def _make_sqlite_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)


def _seed_approved_refund(
    db,
    *,
    amount: Decimal = Decimal("125.50"),
    provider_payment_id: str | None = "pay_RzpTestPay001",
    refund_status: str = "approved",
    email: str = "priya@example.com",
    currency: str | None = "INR",
):
    cust = create_customer(
        db,
        CustomerCreate(name="Priya Sharma", email=email),
    )
    order = create_order(
        db,
        OrderCreate(customer_id=cust.customer_id, total_amount=amount),
    )
    pay = create_payment(
        db,
        PaymentTransactionCreate(
            order_id=order.order_id,
            payment_amount=amount,
            payment_status="captured",
            payment_method="card",
            currency=currency,
            provider_payment_id=provider_payment_id,
            payment_provider="razorpay",
        ),
    )
    refund = create_refund(
        db,
        RefundRequestCreate(
            order_id=order.order_id,
            customer_id=cust.customer_id,
            transaction_id=pay.transaction_id,
            refund_amount=amount,
            refund_reason="Damaged ceramic item",
            refund_status="submitted",
            eligibility_status="eligible",
        ),
    )
    transition_refund_status(
        db,
        refund_id=refund.refund_id,
        target_status="under_review",
        authorizer=lambda rid: rid == "alice_reviewer",
    )
    create_approval(
        db,
        HumanApprovalCreate(
            refund_id=refund.refund_id,
            reviewer_id="alice_reviewer",
            decision="approved",
            comments="Approved in test",
        ),
        authorizer=lambda rid: rid == "alice_reviewer",
    )
    transition_refund_status(
        db,
        refund_id=refund.refund_id,
        target_status="approved",
        authorizer=lambda rid: rid == "alice_reviewer",
    )
    if refund_status != "approved":
        refund.refund_status = refund_status
        db.commit()
        db.refresh(refund)
    return cust, order, pay, refund


def test_razorpay_config_and_environment_mode_safeguards() -> None:
    with pytest.raises(ValueError, match="RAZORPAY_KEY_ID"):
        RazorpayConfig(key_id="placeholder", key_secret="rzp_sec_valid_123")

    with pytest.raises(ValueError, match="Live Razorpay key_id"):
        RazorpayConfig(
            key_id="rzp_live_abc123456",
            key_secret="sec_valid_12345",
            test_mode=True,
        )

    with pytest.raises(ValueError, match="Test Razorpay key_id"):
        RazorpayConfig(
            key_id="rzp_test_abc123456",
            key_secret="sec_valid_12345",
            test_mode=False,
        )

    # Non-production environments must forbid live Razorpay keys and RAZORPAY_TEST_MODE=false.
    with pytest.raises(ValueError, match="RAZORPAY_TEST_MODE cannot be disabled"):
        Settings(
            APP_ENV="development",
            RAZORPAY_TEST_MODE=False,
            GROQ_API_KEY="placeholder",
            POSTGRES_DB="db",
            POSTGRES_USER="u",
            POSTGRES_PASSWORD="pw",
        )

    with pytest.raises(ValueError, match="Live Razorpay credentials"):
        Settings(
            APP_ENV="development",
            RAZORPAY_TEST_MODE=True,
            RAZORPAY_KEY_ID="rzp_live_forbidden_in_dev",
            GROQ_API_KEY="placeholder",
            POSTGRES_DB="db",
            POSTGRES_USER="u",
            POSTGRES_PASSWORD="pw",
        )

    # Production settings accept razorpay only with HTTPS + valid credentials & webhook secret.
    prod_settings = Settings(
        APP_ENV="production",
        DEBUG=False,
        AUTH_MODE="oidc",
        OIDC_ISSUER="https://sso.example.com/realms/vira",
        OIDC_AUDIENCE="vira-api",
        OIDC_JWKS_URL="https://sso.example.com/realms/vira/protocol/openid-connect/certs",
        OIDC_ROLE_MAP_JSON='{"customer":"customer"}',
        WORKFLOW_CHECKPOINTER_BACKEND="postgres",
        RATE_LIMIT_ENABLED=True,
        RATE_LIMIT_BACKEND="postgres",
        RATE_LIMIT_REQUESTS_PER_MINUTE=60,
        REQUIRE_HTTPS_PROXY=True,
        TRUSTED_HOSTS="api.example.com",
        WEBHOOK_REQUIRE_TIMESTAMP=True,
        VIRA_WEBHOOK_SECRET="whsec_prod_generic_123456",
        PAYMENT_GATEWAY_PROVIDER="razorpay",
        RAZORPAY_KEY_ID="rzp_test_prod_staging_key",
        RAZORPAY_KEY_SECRET="rzp_secret_prod_staging_key",
        RAZORPAY_WEBHOOK_SECRET="rzp_whsec_prod_staging_key",
        EMAIL_PROVIDER="http",
        EMAIL_PROVIDER_BASE_URL="https://mail.example.com",
        EMAIL_PROVIDER_API_KEY="mail_api_key_real",
        EMAIL_FROM_ADDRESS="noreply@example.com",
        LLM_PROVIDER="mock",
        GROQ_API_KEY="placeholder",
        POSTGRES_DB="db",
        POSTGRES_USER="u",
        POSTGRES_PASSWORD="strong_db_password_987",
    )
    validate_production_deployment_settings(prod_settings)


def test_razorpay_gateway_execute_lookup_timeout_and_secret_scrubbing() -> None:
    cfg = RazorpayConfig(
        key_id="rzp_test_MySecretKeyId99",
        key_secret="rzp_sec_SuperSecretVal99",
        base_url="https://api.razorpay.com",
        test_mode=True,
        max_retries=2,
    )
    assert "rzp_sec_SuperSecretVal99" not in repr(cfg)

    calls: list[tuple[str, str, dict[str, Any] | None, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, request.url.path, body, dict(request.headers)))
        if request.method == "POST" and request.url.path == "/v1/payments/pay_ok/refund":
            return httpx.Response(
                200,
                json={"id": "rfnd_processed_001", "status": "processed", "amount": 12550},
            )
        if request.method == "POST" and request.url.path == "/v1/payments/pay_pend/refund":
            return httpx.Response(
                200,
                json={"id": "rfnd_pending_002", "status": "pending", "amount": 12550},
            )
        if request.method == "POST" and request.url.path == "/v1/payments/pay_timeout/refund":
            raise httpx.ReadTimeout("socket read timeout with rzp_sec_SuperSecretVal99")
        if request.method == "POST" and request.url.path == "/v1/payments/pay_400/refund":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "description": "Payment already fully refunded for key rzp_test_MySecretKeyId99"
                    }
                },
            )
        if request.method == "GET" and request.url.path == "/v1/refunds/rfnd_retry_get":
            # First GET returns 502, second succeeds (read-only lookup retry works).
            get_count = sum(1 for m, p, _, _ in calls if m == "GET" and p == "/v1/refunds/rfnd_retry_get")
            if get_count == 1:
                return httpx.Response(502, json={"error": "upstream gateway error"})
            return httpx.Response(200, json={"id": "rfnd_retry_get", "status": "processed"})
        return httpx.Response(404)

    gw = RazorpayPaymentGateway(cfg, transport=httpx.MockTransport(handler))

    # Processed refund -> succeeded with smallest currency units (paise = 12550)
    res_ok = gw.execute_refund(
        PaymentGatewayRequest(
            refund_id=10,
            order_id=20,
            transaction_id=30,
            amount=Decimal("125.50"),
            attempt_number=1,
            idempotency_key="vira-refund-10-att-1",
            provider_payment_id="pay_ok",
        )
    )
    assert res_ok.success is True
    assert res_ok.provider_status == "succeeded"
    assert res_ok.gateway_reference == "rfnd_processed_001"
    assert calls[-1][2]["amount"] == 12550
    assert calls[-1][3].get("x-refund-idempotency") == "vira-refund-10-att-1"

    # Pending refund preserves rfnd_ id
    res_pend = gw.execute_refund(
        PaymentGatewayRequest(
            refund_id=11,
            order_id=21,
            transaction_id=31,
            amount=Decimal("125.50"),
            attempt_number=1,
            provider_payment_id="pay_pend",
        )
    )
    assert res_pend.success is False
    assert res_pend.provider_status == "pending"
    assert res_pend.gateway_reference == "rfnd_pending_002"

    # Timeout -> zero POST retries, status="unknown", secrets scrubbed
    post_before = sum(1 for m, _, _, _ in calls if m == "POST")
    res_to = gw.execute_refund(
        PaymentGatewayRequest(
            refund_id=12,
            order_id=22,
            transaction_id=32,
            amount=Decimal("125.50"),
            attempt_number=1,
            provider_payment_id="pay_timeout",
        )
    )
    assert sum(1 for m, _, _, _ in calls if m == "POST") == post_before + 1
    assert res_to.provider_status == "unknown"
    assert "rzp_sec_SuperSecretVal99" not in (res_to.failure_reason or "")

    # 400 declined -> failed and secrets scrubbed
    res_400 = gw.execute_refund(
        PaymentGatewayRequest(
            refund_id=13,
            order_id=23,
            transaction_id=33,
            amount=Decimal("125.50"),
            attempt_number=1,
            provider_payment_id="pay_400",
        )
    )
    assert res_400.provider_status == "failed"
    assert "rzp_test_MySecretKeyId99" not in (res_400.failure_reason or "")

    # Read-only GET lookup retries cleanly on transient 502
    res_get = gw.lookup_refund(
        PaymentGatewayLookupRequest(
            refund_id=14,
            idempotency_key="vira-refund-14-att-1",
            gateway_reference="rfnd_retry_get",
        )
    )
    assert res_get.success is True
    assert res_get.gateway_reference == "rfnd_retry_get"


def test_razorpay_timeout_recovery_isolates_attempt_from_prior_failures() -> None:
    cfg = RazorpayConfig(key_id="rzp_test_RecKey", key_secret="rzp_sec_RecSec")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            raise httpx.ReadTimeout("timeout after remote creation")
        if request.method == "GET" and request.url.path == "/v1/payments/pay_Rec01/refunds":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "rfnd_attempt1_failed",
                            "status": "failed",
                            "receipt": "vira-r77-a1",
                            "notes": {"refund_id": "77", "idempotency_key": "vira-refund-77-att-1"},
                        },
                        {
                            "id": "rfnd_attempt2_processed",
                            "status": "processed",
                            "receipt": "vira-r77-a2",
                            "notes": {"refund_id": "77", "idempotency_key": "vira-refund-77-att-2"},
                        },
                    ]
                },
            )
        return httpx.Response(404)

    gw = RazorpayPaymentGateway(cfg, transport=httpx.MockTransport(handler))
    post_res = gw.execute_refund(
        PaymentGatewayRequest(
            refund_id=77,
            order_id=10,
            transaction_id=20,
            amount=Decimal("40.00"),
            attempt_number=2,
            idempotency_key="vira-refund-77-att-2",
            provider_payment_id="pay_Rec01",
        )
    )
    assert post_res.provider_status == "unknown"

    recovered = gw.lookup_refund(
        PaymentGatewayLookupRequest(
            refund_id=77,
            idempotency_key="vira-refund-77-att-2",
            provider_payment_id="pay_Rec01",
        )
    )
    assert recovered.success is True
    assert recovered.provider_status == "succeeded"
    assert recovered.gateway_reference == "rfnd_attempt2_processed"


def test_razorpay_refund_idempotency_same_key_same_body_vs_distinct_operations() -> None:
    cfg = RazorpayConfig(key_id="rzp_test_IdemKey", key_secret="rzp_sec_IdemSec")
    captured: list[tuple[str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            (
                request.url.path,
                request.headers.get("X-Refund-Idempotency") or "",
                request.content,
            )
        )
        return httpx.Response(200, json={"id": "rfnd_idem_ok", "status": "processed"})

    gw = RazorpayPaymentGateway(cfg, transport=httpx.MockTransport(handler))

    req_a1 = PaymentGatewayRequest(
        refund_id=101,
        order_id=10,
        transaction_id=20,
        amount=Decimal("55.25"),
        attempt_number=1,
        idempotency_key="vira-refund-101-att-1",
        provider_payment_id="pay_Idem01",
    )
    gw.execute_refund(req_a1)
    gw.execute_refund(req_a1)  # Retry of identical refund operation reuses identical key + identical raw JSON body

    assert captured[0][1] == "vira-refund-101-att-1"
    assert captured[0][1] == captured[1][1]
    assert captured[0][2] == captured[1][2]
    assert json.loads(captured[0][2].decode("utf-8"))["speed"] == "normal"

    # Distinct refund attempt (att-2) and distinct refund (refund_id=102) MUST use distinct keys
    req_a2 = req_a1.model_copy(update={"attempt_number": 2, "idempotency_key": "vira-refund-101-att-2"})
    req_b1 = req_a1.model_copy(update={"refund_id": 102, "idempotency_key": "vira-refund-102-att-1"})
    gw.execute_refund(req_a2)
    gw.execute_refund(req_b1)

    keys_seen = {captured[0][1], captured[2][1], captured[3][1]}
    assert len(keys_seen) == 3


def test_manual_reconciliation_enforces_gateway_lookup_against_conflicts_and_unknowns() -> None:
    sf = _make_sqlite_session_factory()
    db = sf()
    try:
        _, _, _, refund = _seed_approved_refund(db, provider_payment_id="pay_ReconcileTest")
        cfg = RazorpayConfig(
            key_id="rzp_test_ReconcileKey",
            key_secret="rzp_sec_ReconcileSecret",
        )

        # Simulate timeout during execution (ambiguous outcome), then pending/conflict/processed lookups.
        lookup_mode = {"status": "unknown"}

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(202, json={"id": "rfnd_Pending99", "status": "pending"})
            if request.method == "GET":
                mode = lookup_mode["status"]
                if mode == "unknown":
                    return httpx.Response(503, json={"error": "still unavailable"})
                if mode == "pending":
                    return httpx.Response(200, json={"id": "rfnd_Pending99", "status": "pending"})
                if mode == "failed":
                    return httpx.Response(200, json={"id": "rfnd_Pending99", "status": "failed"})
                return httpx.Response(200, json={"id": "rfnd_Pending99", "status": "processed"})
            return httpx.Response(404)

        gw = RazorpayPaymentGateway(cfg, transport=httpx.MockTransport(handler))
        exec_res = execute_refund_payment(
            db,
            refund_id=refund.refund_id,
            gateway=gw,
            authorizer=lambda rid: rid == "alice_reviewer",
        )
        assert exec_res.execution_status == "error"
        assert exec_res.gateway_reference == "rfnd_Pending99"
        attempts = get_payment_attempts_by_refund_id(db, refund.refund_id)
        assert attempts[0].gateway_reference == "rfnd_Pending99"
        assert attempts[0].provider_name == "razorpay"

        case = create_or_get_reconciliation_case(
            db,
            refund_id=refund.refund_id,
            reason="UNKNOWN_PAYMENT_OUTCOME",
        )
        fin_auth = lambda rid: rid == "fin_bob"
        rev_auth = lambda rid: rid == "alice_reviewer"

        # 1. Gateway returns unknown -> finance reviewer CANNOT manually claim payment_succeeded.
        with pytest.raises(ValueError, match="payment gateway lookup returned 'unknown'"):
            record_verified_payment_outcome(
                db,
                case_id=case.case_id,
                reviewer_id="fin_bob",
                verified_outcome="payment_succeeded",
                gateway_reference="rfnd_Pending99",
                authorizer=fin_auth,
                gateway=gw,
            )

        # 2. Gateway returns pending -> finance reviewer CANNOT claim payment_succeeded or payment_failed.
        lookup_mode["status"] = "pending"
        with pytest.raises(ValueError, match="still pending"):
            resolve_reconciliation_case(
                db,
                case_id=case.case_id,
                reviewer_id="fin_bob",
                decision=ReconciliationDecision(
                    decision="payment_succeeded",
                    gateway_reference="rfnd_Pending99",
                ),
                authorizer=fin_auth,
                approval_authorizer=rev_auth,
                gateway=gw,
            )

        # 3. Gateway returns failed -> claiming payment_succeeded is blocked (conflict).
        lookup_mode["status"] = "failed"
        with pytest.raises(ValueError, match="reports refund failed"):
            record_verified_payment_outcome(
                db,
                case_id=case.case_id,
                reviewer_id="fin_bob",
                verified_outcome="payment_succeeded",
                gateway_reference="rfnd_Pending99",
                authorizer=fin_auth,
                gateway=gw,
            )

        # 4. Gateway returns processed -> claiming payment_failed fails, payment_succeeded resolves completed.
        lookup_mode["status"] = "processed"
        with pytest.raises(ValueError, match="confirms refund succeeded"):
            record_verified_payment_outcome(
                db,
                case_id=case.case_id,
                reviewer_id="fin_bob",
                verified_outcome="payment_failed",
                authorizer=fin_auth,
                gateway=gw,
            )

        resolved = resolve_reconciliation_case(
            db,
            case_id=case.case_id,
            reviewer_id="fin_bob",
            decision=ReconciliationDecision(
                decision="payment_succeeded",
                notes="Confirmed processed via Razorpay GET lookup",
            ),
            authorizer=fin_auth,
            approval_authorizer=rev_auth,
            gateway=gw,
        )
        assert resolved.reconciliation_status == "resolved"
        assert resolved.gateway_reference == "rfnd_Pending99"
        assert resolved.refund_status == "completed"
    finally:
        db.close()


def test_razorpay_webhook_signature_dedup_replay_and_hitl_protection() -> None:
    sf = _make_sqlite_session_factory()
    db = sf()
    try:
        _, _, _, refund_ok = _seed_approved_refund(db, provider_payment_id="pay_WhApproved01")
        # Simulate an executing attempt awaiting webhook settlement confirmation
        gw_pend = RazorpayPaymentGateway(
            RazorpayConfig(key_id="rzp_test_WhKey", key_secret="rzp_sec_WhSecret"),
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(202, json={"id": "rfnd_Wh001", "status": "pending"})
            ),
        )
        execute_refund_payment(
            db,
            refund_id=refund_ok.refund_id,
            gateway=gw_pend,
            authorizer=lambda rid: rid == "alice_reviewer",
        )
        create_or_get_reconciliation_case(
            db,
            refund_id=refund_ok.refund_id,
            reason="UNKNOWN_PAYMENT_OUTCOME",
        )

        # Also create an UNAPPROVED refund to verify webhook cannot bypass HITL!
        cust2 = create_customer(db, CustomerCreate(name="No Approval", email="noapp@example.com"))
        ord2 = create_order(db, OrderCreate(customer_id=cust2.customer_id, total_amount=Decimal("50.00")))
        pay2 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord2.order_id,
                payment_amount=Decimal("50.00"),
                payment_status="captured",
                payment_method="card",
                currency="INR",
                provider_payment_id="pay_WhUnapproved02",
                payment_provider="razorpay",
            ),
        )
        refund_unapproved = create_refund(
            db,
            RefundRequestCreate(
                order_id=ord2.order_id,
                customer_id=cust2.customer_id,
                transaction_id=pay2.transaction_id,
                refund_amount=Decimal("50.00"),
                refund_reason="Waiting approval",
                refund_status="submitted",
                eligibility_status="eligible",
            ),
        )
        r_ok_id = refund_ok.refund_id
        r_unapp_id = refund_unapproved.refund_id
    finally:
        db.close()

    wh_secret = "rzp_whsec_test_secret_12345"
    app = create_app(
        session_factory=sf,
        checkpointer_backend="memory",
        auto_index_policies=False,
        embedding_provider=MockEmbeddingProvider(),
        razorpay_webhook_secret=wh_secret,
        webhook_require_timestamp=True,
        webhook_replay_window_seconds=300,
        reviewer_authorizer=lambda rid: rid == "alice_reviewer",
        authenticator=DevTokenAuthenticator(
            {"tok": AuthenticatedCaller(caller_id="c1", role="customer", customer_id=1, is_dev_auth=True)}
        ),
    )

    def _sign(raw_bytes: bytes) -> str:
        return hmac.new(wh_secret.encode("utf-8"), raw_bytes, hashlib.sha256).hexdigest()

    now_ts = int(time.time())
    payload_ok = {
        "event": "refund.processed",
        "created_at": now_ts,
        "payload": {
            "refund": {
                "entity": {
                    "id": "rfnd_Wh001",
                    "payment_id": "pay_WhApproved01",
                    "amount": 12550,
                    "currency": "INR",
                    "status": "processed",
                    "notes": {"refund_id": str(r_ok_id)},
                }
            }
        },
    }
    raw_ok = json.dumps(payload_ok).encode("utf-8")

    with TestClient(app) as client:
        # 1. Invalid signature -> 401; altered raw payload with original signature -> 401
        r_bad = client.post(
            "/api/v1/webhooks/razorpay",
            content=raw_ok,
            headers={"X-Razorpay-Signature": "deadbeef", "X-Razorpay-Event-Id": "evt_1"},
        )
        assert r_bad.status_code == 401

        tampered_ok = raw_ok.replace(b'"processed"', b'"failed"')
        r_tampered = client.post(
            "/api/v1/webhooks/razorpay",
            content=tampered_ok,
            headers={"X-Razorpay-Signature": _sign(raw_ok), "X-Razorpay-Event-Id": "evt_tampered"},
        )
        assert r_tampered.status_code == 401

        # 2. Delayed legitimate retries >300s old (15 min and 20 hours) within Razorpay's 24h retry window SUCCEED
        delayed_15m = json.dumps({"event": "payment.captured", "created_at": now_ts - 900}).encode("utf-8")
        r_delayed_15m = client.post(
            "/api/v1/webhooks/razorpay",
            content=delayed_15m,
            headers={"X-Razorpay-Signature": _sign(delayed_15m), "X-Razorpay-Event-Id": "evt_delay_15m"},
        )
        assert r_delayed_15m.status_code == 200

        delayed_20h = json.dumps({"event": "payment.captured", "created_at": now_ts - 72_000}).encode("utf-8")
        r_delayed_20h = client.post(
            "/api/v1/webhooks/razorpay",
            content=delayed_20h,
            headers={"X-Razorpay-Signature": _sign(delayed_20h), "X-Razorpay-Event-Id": "evt_delay_20h"},
        )
        assert r_delayed_20h.status_code == 200

        # 2b. Expired timestamp beyond 24h retry window (> 86400s) -> 401
        stale_payload = json.dumps({**payload_ok, "created_at": now_ts - 90_000}).encode("utf-8")
        r_stale = client.post(
            "/api/v1/webhooks/razorpay",
            content=stale_payload,
            headers={
                "X-Razorpay-Signature": _sign(stale_payload),
                "X-Razorpay-Event-Id": "evt_stale",
            },
        )
        assert r_stale.status_code == 401

        # 3. Signed raw-body check runs BEFORE JSON parsing (invalid JSON + bad sig -> 401, not 422)
        r_bad_json_bad_sig = client.post(
            "/api/v1/webhooks/razorpay",
            content=b"{not-valid-json",
            headers={"X-Razorpay-Signature": "deadbeef"},
        )
        assert r_bad_json_bad_sig.status_code == 401

        # 3b. Missing X-Razorpay-Event-Id & X-Webhook-Timestamp STILL succeeds using raw-body SHA-256 dedup
        payload_no_evt_id = json.dumps({"event": "payment.captured", "created_at": now_ts}).encode("utf-8")
        r_no_evt_1 = client.post(
            "/api/v1/webhooks/razorpay",
            content=payload_no_evt_id,
            headers={"X-Razorpay-Signature": _sign(payload_no_evt_id)},
        )
        assert r_no_evt_1.status_code == 200
        assert r_no_evt_1.json()["status"] == "recorded_unmatched"
        r_no_evt_2 = client.post(
            "/api/v1/webhooks/razorpay",
            content=payload_no_evt_id,
            headers={"X-Razorpay-Signature": _sign(payload_no_evt_id)},
        )
        assert r_no_evt_2.status_code == 200
        assert r_no_evt_2.json()["status"] == "duplicate_ignored"

        # 4. Valid signed refund.processed -> completes refund & resolves reconciliation case
        r_good = client.post(
            "/api/v1/webhooks/razorpay",
            content=raw_ok,
            headers={
                "X-Razorpay-Signature": _sign(raw_ok),
                "X-Razorpay-Event-Id": "evt_rzp_001",
            },
        )
        assert r_good.status_code == 200
        assert r_good.json()["status"] == "processed"
        assert r_good.json()["refund_status"] == "completed"

        # 5. Duplicate event replay -> deduplicated safely (no duplicate mutation)
        r_dup = client.post(
            "/api/v1/webhooks/razorpay",
            content=raw_ok,
            headers={
                "X-Razorpay-Signature": _sign(raw_ok),
                "X-Razorpay-Event-Id": "evt_rzp_001",
            },
        )
        assert r_dup.status_code == 200
        assert r_dup.json()["status"] == "duplicate_ignored"

        # 6. Signed refund.processed on unapproved refund MUST NOT complete or bypass HITL!
        payload_unapp = json.dumps(
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_Unapproved99",
                            "payment_id": "pay_WhUnapproved02",
                            "amount": 5000,
                            "currency": "INR",
                            "status": "processed",
                        }
                    }
                },
            }
        ).encode("utf-8")
        r_unapp = client.post(
            "/api/v1/webhooks/razorpay",
            content=payload_unapp,
            headers={
                "X-Razorpay-Signature": _sign(payload_unapp),
                "X-Razorpay-Event-Id": "evt_rzp_unapp",
            },
        )
        assert r_unapp.status_code == 200
        assert r_unapp.json()["refund_status"] == "pending"

    db_check = sf()
    try:
        assert get_refund_by_id(db_check, r_ok_id).refund_status == "completed"
        assert get_refund_by_id(db_check, r_unapp_id).refund_status == "pending"
        assert db_check.query(WebhookEventRecord).count() == 5
        assert len(get_audit_logs_by_refund_id(db_check, r_unapp_id)) >= 1

        # Composite (provider, event_id) allows same event_id for distinct providers
        db_check.add(
            WebhookEventRecord(
                provider="other_provider",
                event_id="evt_rzp_001",
                event_type="test.event",
                payload_sha256="a" * 64,
                refund_id=None,
            )
        )
        db_check.commit()
        assert db_check.query(WebhookEventRecord).count() == 6
    finally:
        db_check.close()


def test_razorpay_currency_configuration_and_per_request_override() -> None:
    """Verify configured non-INR currency is used when unprovided, while explicit overrides work."""
    sf = _make_sqlite_session_factory()
    db = sf()
    try:
        # Omitted PaymentGatewayRequest.currency stays None so gateway config currency wins.
        req_default = PaymentGatewayRequest(
            refund_id=1,
            order_id=1,
            transaction_id=1,
            amount=Decimal("125.00"),
            attempt_number=1,
            provider_payment_id="pay_Curr01",
        )
        assert req_default.currency is None

        # Invalid currency rejected
        with pytest.raises(ValueError, match="3-letter supported ISO 4217 currency code"):
            PaymentGatewayRequest(
                refund_id=1,
                order_id=1,
                transaction_id=1,
                amount=Decimal("125.00"),
                attempt_number=1,
                currency="US1",
            )

        captured_amounts: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_amounts.append(body["amount"])
            return httpx.Response(200, json={"id": f"rfnd_{len(captured_amounts)}", "status": "processed"})

        # Direct RazorpayPaymentGateway fallback & explicit per-request override
        gw_jpy = RazorpayPaymentGateway(
            RazorpayConfig(key_id="rzp_test_CurrKey", key_secret="rzp_sec_CurrSec", currency="JPY"),
            transport=httpx.MockTransport(handler),
        )
        direct_jpy = gw_jpy.execute_refund(
            PaymentGatewayRequest(
                refund_id=10,
                order_id=10,
                transaction_id=10,
                amount=Decimal("125.00"),
                attempt_number=1,
                provider_payment_id="pay_DirectJpy01",
            )
        )
        assert direct_jpy.success is True
        assert captured_amounts[-1] == 125

        direct_inr_override = gw_jpy.execute_refund(
            PaymentGatewayRequest(
                refund_id=11,
                order_id=11,
                transaction_id=11,
                amount=Decimal("125.00"),
                attempt_number=1,
                provider_payment_id="pay_DirectInr02",
                currency="inr",
            )
        )
        assert direct_inr_override.success is True
        assert captured_amounts[-1] == 12500

        # Live DB payment with stored currency="USD" matches caller currency="USD" and REJECTS mismatch "INR"
        _, _, _, r1 = _seed_approved_refund(
            db,
            amount=Decimal("125.00"),
            provider_payment_id="pay_UsdMatch01",
            email="m1_usd@example.com",
            currency="USD",
        )
        before_mismatch = len(captured_amounts)
        with pytest.raises(ValueError, match="does not match stored PaymentTransaction.currency"):
            execute_refund_payment(
                db,
                refund_id=r1.refund_id,
                gateway=gw_jpy,
                authorizer=lambda rid: rid == "alice_reviewer",
                currency="INR",
            )
        assert len(captured_amounts) == before_mismatch
        assert get_payment_attempts_by_refund_id(db, r1.refund_id) == []
        assert get_refund_by_id(db, r1.refund_id).refund_status == "approved"

        exec_usd_match = execute_refund_payment(
            db,
            refund_id=r1.refund_id,
            gateway=gw_jpy,
            authorizer=lambda rid: rid == "alice_reviewer",
            currency="usd",
        )
        assert exec_usd_match.execution_status == "succeeded"
        assert captured_amounts[-1] == 12500

        # Live DB payment with currency=None FAILS CLOSED even when RazorpayConfig has currency="JPY",
        # and retry management routes it safely to manual_reconciliation!
        from src.services.payment_gateway import MissingPaymentCurrencyError
        from src.services.retry_management import process_refund_with_retry

        _, _, _, r_null_live = _seed_approved_refund(
            db,
            amount=Decimal("125.00"),
            provider_payment_id="pay_NullCurrLive",
            email="m1_null_live@example.com",
            currency=None,
        )
        before_null = len(captured_amounts)
        with pytest.raises(MissingPaymentCurrencyError, match="PaymentTransaction.currency is missing"):
            execute_refund_payment(
                db,
                refund_id=r_null_live.refund_id,
                gateway=gw_jpy,
                authorizer=lambda rid: rid == "alice_reviewer",
            )
        assert len(captured_amounts) == before_null
        assert get_payment_attempts_by_refund_id(db, r_null_live.refund_id) == []

        retry_null = process_refund_with_retry(
            db,
            refund_id=r_null_live.refund_id,
            gateway=gw_jpy,
            authorizer=lambda rid: rid == "alice_reviewer",
        )
        assert retry_null.retry_status == "manual_reconciliation_required"
        assert retry_null.requires_manual_reconciliation is True
        assert retry_null.refund_status == "manual_reconciliation"
        assert len(captured_amounts) == before_null

        # Default RazorpayConfig preserves INR behavior (125.50 -> 12550 paise).
        gw_default_inr = RazorpayPaymentGateway(
            RazorpayConfig(key_id="rzp_test_CurrKey2", key_secret="rzp_sec_CurrSec2"),
            transport=httpx.MockTransport(handler),
        )
        assert gw_default_inr.config.currency == "INR"
        _, _, _, r3 = _seed_approved_refund(
            db, amount=Decimal("125.50"), provider_payment_id="pay_DefInr03", email="m1_def_inr@example.com"
        )
        exec3 = execute_refund_payment(
            db,
            refund_id=r3.refund_id,
            gateway=gw_default_inr,
            authorizer=lambda rid: rid == "alice_reviewer",
        )
        assert exec3.execution_status == "succeeded"
        assert captured_amounts[-1] == 12550

        # 3-decimal currency ("KWD") stored on PaymentTransaction converts to 1000x fils (12.345 -> 12345).
        cust_k = create_customer(db, CustomerCreate(name="KWD Cust", email="m1_kwd@example.com"))
        ord_k = create_order(db, OrderCreate(customer_id=cust_k.customer_id, total_amount=Decimal("20.000")))
        pay_k = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord_k.order_id,
                payment_amount=Decimal("20.000"),
                payment_status="captured",
                payment_method="card",
                currency="KWD",
                provider_payment_id="pay_Kwd04",
                payment_provider="razorpay",
            ),
        )
        r4 = create_refund(
            db,
            RefundRequestCreate(
                order_id=ord_k.order_id,
                customer_id=cust_k.customer_id,
                transaction_id=pay_k.transaction_id,
                refund_amount=Decimal("12.345"),
                refund_reason="Three decimal KWD damaged item",
                refund_status="submitted",
                eligibility_status="eligible",
            ),
        )
        transition_refund_status(db, refund_id=r4.refund_id, target_status="under_review", authorizer=lambda rid: rid == "alice_reviewer")
        create_approval(
            db,
            HumanApprovalCreate(refund_id=r4.refund_id, reviewer_id="alice_reviewer", decision="approved"),
            authorizer=lambda rid: rid == "alice_reviewer",
        )
        transition_refund_status(db, refund_id=r4.refund_id, target_status="approved", authorizer=lambda rid: rid == "alice_reviewer")
        exec4 = execute_refund_payment(
            db,
            refund_id=r4.refund_id,
            gateway=gw_default_inr,
            authorizer=lambda rid: rid == "alice_reviewer",
        )
        assert exec4.execution_status == "succeeded"
        assert captured_amounts[-1] == 12345

        # Unsupported currency or incompatible precision rejects cleanly BEFORE calling Razorpay
        _, _, _, r5 = _seed_approved_refund(
            db, amount=Decimal("50.00"), provider_payment_id="pay_BadCurr05", email="m1_bad_curr@example.com"
        )
        before_bad = len(captured_amounts)
        with pytest.raises(ValueError, match="not a supported ISO 4217 currency code"):
            execute_refund_payment(
                db,
                refund_id=r5.refund_id,
                gateway=gw_default_inr,
                authorizer=lambda rid: rid == "alice_reviewer",
                currency="XYZ",
            )
        assert len(captured_amounts) == before_bad
        assert get_refund_by_id(db, r5.refund_id).refund_status == "approved"
    finally:
        db.close()


def test_reconciliation_fail_closed_missing_bare_mock_configured_mock_and_custom_gateway(monkeypatch) -> None:
    """Verify M2 fail-closed reconciliation rules across missing, bare mock, configured mock, and custom gateways."""
    sf = _make_sqlite_session_factory()
    db = sf()
    try:
        fin_auth = lambda rid: rid == "fin_bob"
        rev_auth = lambda rid: rid == "alice_reviewer"

        # 1. Razorpay/external transaction with gateway=None OR bare MockPaymentGateway fails closed!
        _, _, _, r_ext = _seed_approved_refund(db, provider_payment_id="pay_ExtRec01", email="m2_ext@example.com")
        gw_timeout = RazorpayPaymentGateway(
            RazorpayConfig(key_id="rzp_test_ExtRec", key_secret="rzp_sec_ExtRec"),
            transport=httpx.MockTransport(lambda _r: httpx.Response(503, json={"error": "down"})),
        )
        execute_refund_payment(db, refund_id=r_ext.refund_id, gateway=gw_timeout, authorizer=rev_auth)
        case_ext = create_or_get_reconciliation_case(db, refund_id=r_ext.refund_id, reason="GATEWAY_TIMEOUT")

        with pytest.raises(ValueError, match="Payment gateway lookup is required"):
            record_verified_payment_outcome(
                db,
                case_id=case_ext.case_id,
                reviewer_id="fin_bob",
                verified_outcome="payment_succeeded",
                gateway_reference="SPOOF-REF-1",
                authorizer=fin_auth,
                gateway=None,
            )
        with pytest.raises(ValueError, match="Payment gateway lookup is required"):
            resolve_reconciliation_case(
                db,
                case_id=case_ext.case_id,
                reviewer_id="fin_bob",
                decision=ReconciliationDecision(decision="payment_succeeded", gateway_reference="SPOOF-REF-1"),
                authorizer=fin_auth,
                approval_authorizer=rev_auth,
                gateway=None,
            )

        # Bare MockPaymentGateway CANNOT bypass lookup on external/razorpay transaction
        bare_mock = MockPaymentGateway()
        with pytest.raises(ValueError, match="returned 'unknown'"):
            resolve_reconciliation_case(
                db,
                case_id=case_ext.case_id,
                reviewer_id="fin_bob",
                decision=ReconciliationDecision(decision="payment_succeeded", gateway_reference="SPOOF-MOCK-1"),
                authorizer=fin_auth,
                approval_authorizer=rev_auth,
                gateway=bare_mock,
            )
        assert get_refund_by_id(db, r_ext.refund_id).refund_status == "failed"
        assert get_reconciliation_case_by_id(db, case_ext.case_id).reconciliation_status == "open"

        # 2. Production env rejects gateway=None even on non-external rows
        _, _, _, r_mock = _seed_approved_refund(db, provider_payment_id=None, email="m2_mock@example.com", currency="INR")
        cust_db = db
        execute_refund_payment(cust_db, refund_id=r_mock.refund_id, gateway=MockPaymentGateway("exception"), authorizer=rev_auth)
        case_mock = create_or_get_reconciliation_case(cust_db, refund_id=r_mock.refund_id, reason="GATEWAY_TIMEOUT")

        monkeypatch.setenv("APP_ENV", "production")
        with pytest.raises(ValueError, match="Payment gateway lookup is required"):
            resolve_reconciliation_case(
                cust_db,
                case_id=case_mock.case_id,
                reviewer_id="fin_bob",
                decision=ReconciliationDecision(decision="payment_succeeded", gateway_reference="PROD-SPOOF"),
                authorizer=fin_auth,
                approval_authorizer=rev_auth,
                gateway=None,
            )
        monkeypatch.delenv("APP_ENV", raising=False)

        # 3. Configured MockPaymentGateway(lookup_outcomes=...) enforces authoritative outcomes strictly
        idem_key = f"vira-refund-{r_mock.refund_id}-att-1"
        gw_cfg_pend = MockPaymentGateway(
            lookup_outcomes={
                idem_key: PaymentGatewayResponse(success=False, provider_status="pending", gateway_reference="MOCK-P-1")
            }
        )
        for dec in ("payment_succeeded", "payment_failed", "reject_reconciliation"):
            with pytest.raises(ValueError, match="pending"):
                resolve_reconciliation_case(
                    db,
                    case_id=case_mock.case_id,
                    reviewer_id="fin_bob",
                    decision=ReconciliationDecision(decision=dec, gateway_reference="MOCK-P-1"),
                    authorizer=fin_auth,
                    approval_authorizer=rev_auth,
                    gateway=gw_cfg_pend,
                )

        gw_cfg_ok = MockPaymentGateway(
            lookup_outcomes={
                idem_key: PaymentGatewayResponse(success=True, provider_status="succeeded", gateway_reference="MOCK-AUTH-77")
            }
        )
        with pytest.raises(ValueError, match="conflicts"):
            resolve_reconciliation_case(
                db,
                case_id=case_mock.case_id,
                reviewer_id="fin_bob",
                decision=ReconciliationDecision(decision="payment_succeeded", gateway_reference="WRONG-REF"),
                authorizer=fin_auth,
                approval_authorizer=rev_auth,
                gateway=gw_cfg_ok,
            )
        resolved_mock = resolve_reconciliation_case(
            db,
            case_id=case_mock.case_id,
            reviewer_id="fin_bob",
            decision=ReconciliationDecision(decision="payment_succeeded"),
            authorizer=fin_auth,
            approval_authorizer=rev_auth,
            gateway=gw_cfg_ok,
        )
        assert resolved_mock.reconciliation_status == "resolved"
        assert resolved_mock.gateway_reference == "MOCK-AUTH-77"

        # 4. Custom gateway class (not inheriting MockPaymentGateway) always enforces authoritative confirmation
        class _CustomGateway:
            def __init__(self, status: str, ref: str | None = None):
                self.status = status
                self.ref = ref

            def execute_refund(self, req: PaymentGatewayRequest) -> PaymentGatewayResponse:
                return PaymentGatewayResponse(success=False, provider_status="unknown", gateway_reference=self.ref)

            def lookup_refund(self, req: PaymentGatewayLookupRequest) -> PaymentGatewayResponse:
                return PaymentGatewayResponse(
                    success=self.status == "processed",
                    provider_status=self.status,
                    gateway_reference=self.ref,
                )

        # Unknown / unrecognized status on custom gateway fails closed across ALL decisions including reject_reconciliation
        for custom_status in ("unknown", "awaiting_bank_batch"):
            gw_custom_unk = _CustomGateway(custom_status)
            with pytest.raises(ValueError):
                resolve_reconciliation_case(
                    db,
                    case_id=case_ext.case_id,
                    reviewer_id="fin_bob",
                    decision=ReconciliationDecision(decision="reject_reconciliation"),
                    authorizer=fin_auth,
                    approval_authorizer=rev_auth,
                    gateway=gw_custom_unk,
                )
        resolved_ext = resolve_reconciliation_case(
            db,
            case_id=case_ext.case_id,
            reviewer_id="fin_bob",
            decision=ReconciliationDecision(decision="payment_succeeded"),
            authorizer=fin_auth,
            approval_authorizer=rev_auth,
            gateway=_CustomGateway("processed", "CUST-SETTLE-88"),
        )
        assert resolved_ext.reconciliation_status == "resolved"
        assert resolved_ext.gateway_reference == "CUST-SETTLE-88"

        # 5. FastAPI reconciliation route fails closed with 409 when require_configured_gateway=True & default_gateway=None
        app = create_app(
            session_factory=sf,
            checkpointer_backend="memory",
            auto_index_policies=False,
            embedding_provider=MockEmbeddingProvider(),
            reviewer_authorizer=rev_auth,
            finance_authorizer=fin_auth,
            authenticator=DevTokenAuthenticator(
                {"tok-fin": AuthenticatedCaller(caller_id="f1", role="finance_reviewer", reviewer_id="fin_bob", is_dev_auth=True)}
            ),
        )
        _, _, _, r_api = _seed_approved_refund(db, provider_payment_id="pay_ApiMissingGw", email="m2_api@example.com")
        execute_refund_payment(db, refund_id=r_api.refund_id, gateway=MockPaymentGateway("exception"), authorizer=rev_auth)
        case_api = create_or_get_reconciliation_case(db, refund_id=r_api.refund_id, reason="GATEWAY_TIMEOUT")
        with TestClient(app) as client:
            app.state.default_gateway = None
            app.state.require_configured_gateway = True
            r_fail = client.post(
                f"/api/v1/reconciliation/cases/{case_api.case_id}/resolve",
                headers={"Authorization": "Bearer tok-fin"},
                json={"decision": "payment_succeeded", "gateway_reference": "BYPASS-REF"},
            )
            assert r_fail.status_code == 409
    finally:
        db.close()


def test_razorpay_webhook_cross_reference_and_legacy_compatibility() -> None:
    """Verify M3 strict cross-reference binding and legacy mock compatibility on Razorpay webhooks."""
    sf = _make_sqlite_session_factory()
    db = sf()
    try:
        rev_auth = lambda rid: rid == "alice_reviewer"
        gw_pend = RazorpayPaymentGateway(
            RazorpayConfig(key_id="rzp_test_M3Key", key_secret="rzp_sec_M3Sec"),
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    202,
                    json={"id": f"rfnd_{req.url.path.split('/')[3]}", "status": "pending"},
                )
            ),
        )

        # Case 1: Live Razorpay tx WITH valid provider_payment_id (pay_Valid01)
        _, _, _, r_valid = _seed_approved_refund(db, provider_payment_id="pay_Valid01", email="m3_valid@example.com")
        execute_refund_payment(db, refund_id=r_valid.refund_id, gateway=gw_pend, authorizer=rev_auth)

        # Case 2: Timeout live Razorpay tx WITH provider_payment_id (pay_TimeoutRec02) and NO rfnd_id stored yet
        _, _, _, r_timeout_rec = _seed_approved_refund(db, provider_payment_id="pay_TimeoutRec02", email="m3_to@example.com")
        gw_to = RazorpayPaymentGateway(
            RazorpayConfig(key_id="rzp_test_M3Key", key_secret="rzp_sec_M3Sec"),
            transport=httpx.MockTransport(lambda _r: (_ for _ in ()).throw(httpx.ReadTimeout("timeout"))),
        )
        execute_refund_payment(db, refund_id=r_timeout_rec.refund_id, gateway=gw_to, authorizer=rev_auth)

        # Case 3: Razorpay tx MISSING provider_payment_id (payment_provider="razorpay", provider_payment_id=None)
        _, _, _, r_missing_pid = _seed_approved_refund(db, provider_payment_id=None, email="m3_miss@example.com")

        # Case 3b: Live Razorpay tx WITH provider_payment_id BUT currency=None MUST fail closed on webhook!
        _, _, _, r_live_null_curr = _seed_approved_refund(
            db,
            provider_payment_id="pay_LiveNullCurr03b",
            email="m3_live_null_curr@example.com",
            currency=None,
        )
        r_live_null_curr_id = r_live_null_curr.refund_id

        # Case 4: Untagged tx MISSING provider_payment_id (payment_provider=None, provider_payment_id=None)
        cust_u = create_customer(db, CustomerCreate(name="Untagged", email="untagged_m3@example.com"))
        ord_u = create_order(db, OrderCreate(customer_id=cust_u.customer_id, total_amount=Decimal("40.00")))
        pay_u = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord_u.order_id,
                payment_amount=Decimal("40.00"),
                payment_status="captured",
                payment_method="card",
                provider_payment_id=None,
                payment_provider=None,
            ),
        )
        r_untagged = create_refund(
            db,
            RefundRequestCreate(
                order_id=ord_u.order_id,
                customer_id=cust_u.customer_id,
                transaction_id=pay_u.transaction_id,
                refund_amount=Decimal("40.00"),
                refund_reason="Damaged item",
                refund_status="submitted",
                eligibility_status="eligible",
            ),
        )
        transition_refund_status(db, refund_id=r_untagged.refund_id, target_status="under_review", authorizer=rev_auth)
        create_approval(
            db,
            HumanApprovalCreate(refund_id=r_untagged.refund_id, reviewer_id="alice_reviewer", decision="approved"),
            authorizer=rev_auth,
        )
        transition_refund_status(db, refund_id=r_untagged.refund_id, target_status="approved", authorizer=rev_auth)

        # Case 5: Explicitly legacy mock transaction (payment_provider="mock", provider_payment_id=None)
        cust_m = create_customer(db, CustomerCreate(name="Legacy Mock", email="legacy_m3@example.com"))
        ord_m = create_order(db, OrderCreate(customer_id=cust_m.customer_id, total_amount=Decimal("45.00")))
        pay_m = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord_m.order_id,
                payment_amount=Decimal("45.00"),
                payment_status="captured",
                payment_method="card",
                provider_payment_id=None,
                payment_provider="mock",
            ),
        )
        r_legacy = create_refund(
            db,
            RefundRequestCreate(
                order_id=ord_m.order_id,
                customer_id=cust_m.customer_id,
                transaction_id=pay_m.transaction_id,
                refund_amount=Decimal("45.00"),
                refund_reason="Damaged item",
                refund_status="submitted",
                eligibility_status="eligible",
            ),
        )
        transition_refund_status(db, refund_id=r_legacy.refund_id, target_status="under_review", authorizer=rev_auth)
        create_approval(
            db,
            HumanApprovalCreate(refund_id=r_legacy.refund_id, reviewer_id="alice_reviewer", decision="approved"),
            authorizer=rev_auth,
        )
        transition_refund_status(db, refund_id=r_legacy.refund_id, target_status="approved", authorizer=rev_auth)
        execute_refund_payment(db, refund_id=r_legacy.refund_id, gateway=MockPaymentGateway("unknown"), authorizer=rev_auth)

        r_valid_id = r_valid.refund_id
        r_to_id = r_timeout_rec.refund_id
        r_miss_id = r_missing_pid.refund_id
        r_unt_id = r_untagged.refund_id
        r_leg_id = r_legacy.refund_id
    finally:
        db.close()

    wh_secret = "rzp_whsec_m3_secret_999"
    app = create_app(
        session_factory=sf,
        checkpointer_backend="memory",
        auto_index_policies=False,
        embedding_provider=MockEmbeddingProvider(),
        razorpay_webhook_secret=wh_secret,
        webhook_require_timestamp=True,
        reviewer_authorizer=lambda rid: rid == "alice_reviewer",
    )

    def _post_wh(client: TestClient, body: dict[str, Any], evt_id: str):
        raw = json.dumps(body).encode("utf-8")
        sig = hmac.new(wh_secret.encode("utf-8"), raw, hashlib.sha256).hexdigest()
        return client.post(
            "/api/v1/webhooks/razorpay",
            content=raw,
            headers={"X-Razorpay-Signature": sig, "X-Razorpay-Event-Id": evt_id},
        )

    now_ts = int(time.time())
    with TestClient(app) as client:
        # 1. Mismatched pay_id even when rfnd_id and notes.refund_id match -> 422, refund untouched
        r_mismatch = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_pay_Valid01",
                            "payment_id": "pay_SPOOF_OTHER",
                            "notes": {"refund_id": str(r_valid_id)},
                        }
                    }
                },
            },
            "evt_m3_mismatch",
        )
        assert r_mismatch.status_code == 422

        # 2. notes.refund_id ALONE (without pay_id) on live transaction -> 422, refund untouched
        r_note_only = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_pay_Valid01",
                            "notes": {"refund_id": str(r_valid_id)},
                        }
                    }
                },
            },
            "evt_m3_note_only",
        )
        assert r_note_only.status_code == 422

        # 3. Missing provider_payment_id on razorpay & untagged transactions -> 422 even with notes.refund_id/pay_id
        r_miss_resp = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_fake_missing",
                            "payment_id": "pay_SpoofMissing",
                            "notes": {"refund_id": str(r_miss_id)},
                        }
                    }
                },
            },
            "evt_m3_missing_pid",
        )
        assert r_miss_resp.status_code == 422

        # Live Razorpay tx missing stored currency -> 422 fail closed even when webhook sends INR + amount!
        r_live_null_curr_resp = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_LiveNullCurr03b",
                            "payment_id": "pay_LiveNullCurr03b",
                            "amount": 12550,
                            "currency": "INR",
                            "notes": {"refund_id": str(r_live_null_curr_id)},
                        }
                    }
                },
            },
            "evt_m3_live_null_curr",
        )
        assert r_live_null_curr_resp.status_code == 422

        r_unt_resp = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_fake_unt",
                            "notes": {"refund_id": str(r_unt_id)},
                        }
                    }
                },
            },
            "evt_m3_untagged_missing_pid",
        )
        assert r_unt_resp.status_code == 422

        # 4. Valid pay_id + rfnd_id + notes.refund_id + amount + currency -> 200 processed
        # First verify financial safety rejects conflicting payment IDs, missing/wrong amount & currency!
        r_conflict_pid = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_pay_Valid01",
                            "payment_id": "pay_Valid01",
                            "amount": 12550,
                            "currency": "INR",
                            "notes": {"refund_id": str(r_valid_id)},
                        }
                    },
                    "payment": {
                        "entity": {
                            "id": "pay_OTHER_CONFLICT",
                            "currency": "INR",
                        }
                    },
                },
            },
            "evt_m3_conflict_pid",
        )
        assert r_conflict_pid.status_code == 422

        r_amt_mismatch = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_pay_Valid01",
                            "payment_id": "pay_Valid01",
                            "amount": 9999,
                            "currency": "INR",
                            "notes": {"refund_id": str(r_valid_id)},
                        }
                    }
                },
            },
            "evt_m3_amt_mismatch",
        )
        assert r_amt_mismatch.status_code == 422

        r_curr_mismatch = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_pay_Valid01",
                            "payment_id": "pay_Valid01",
                            "amount": 12550,
                            "currency": "USD",
                            "notes": {"refund_id": str(r_valid_id)},
                        }
                    }
                },
            },
            "evt_m3_curr_mismatch",
        )
        assert r_curr_mismatch.status_code == 422

        r_missing_fin = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_pay_Valid01",
                            "payment_id": "pay_Valid01",
                            "notes": {"refund_id": str(r_valid_id)},
                        }
                    }
                },
            },
            "evt_m3_missing_amt_curr",
        )
        assert r_missing_fin.status_code == 422

        r_ok_resp = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_pay_Valid01",
                            "payment_id": "pay_Valid01",
                            "amount": 12550,
                            "currency": "INR",
                            "notes": {"refund_id": str(r_valid_id)},
                        }
                    },
                    "payment": {
                        "entity": {
                            "id": "pay_Valid01",
                            "currency": "INR",
                        }
                    },
                },
            },
            "evt_m3_valid_ok",
        )
        assert r_ok_resp.status_code == 200
        assert r_ok_resp.json()["refund_status"] == "completed"

        # 5. Valid pay_id + notes.refund_id recovering timed-out attempt (no pre-stored rfnd_id) -> 200 processed
        r_to_resp = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_Recovered02",
                            "payment_id": "pay_TimeoutRec02",
                            "amount": 12550,
                            "currency": "INR",
                            "notes": {"refund_id": str(r_to_id)},
                        }
                    }
                },
            },
            "evt_m3_valid_timeout_rec",
        )
        assert r_to_resp.status_code == 200
        assert r_to_resp.json()["refund_status"] == "completed"

        # 5b. Non-refund event (e.g. payment.captured) classifies cleanly as recorded_unmatched even with payment_id
        r_non_refund = _post_wh(
            client,
            {
                "event": "payment.captured",
                "created_at": now_ts,
                "payload": {
                    "payment": {
                        "entity": {
                            "id": "pay_Valid01",
                            "amount": 12550,
                            "currency": "INR",
                        }
                    }
                },
            },
            "evt_m3_non_refund_payment",
        )
        assert r_non_refund.status_code == 200
        assert r_non_refund.json()["status"] == "recorded_unmatched"

        # 5c. 3-decimal KWD transaction webhook validates 12345 fils exact match and blocks 2-decimal wrong match
        db_kwd = sf()
        try:
            cust_wk = create_customer(db_kwd, CustomerCreate(name="KWD WH", email="kwd_wh@example.com"))
            ord_wk = create_order(db_kwd, OrderCreate(customer_id=cust_wk.customer_id, total_amount=Decimal("20.000")))
            pay_wk = create_payment(
                db_kwd,
                PaymentTransactionCreate(
                    order_id=ord_wk.order_id,
                    payment_amount=Decimal("20.000"),
                    payment_status="captured",
                    payment_method="card",
                    currency="KWD",
                    provider_payment_id="pay_KwdWh01",
                    payment_provider="razorpay",
                ),
            )
            r_wk = create_refund(
                db_kwd,
                RefundRequestCreate(
                    order_id=ord_wk.order_id,
                    customer_id=cust_wk.customer_id,
                    transaction_id=pay_wk.transaction_id,
                    refund_amount=Decimal("12.345"),
                    refund_reason="Damaged KWD item",
                    refund_status="submitted",
                    eligibility_status="eligible",
                ),
            )
            transition_refund_status(db_kwd, refund_id=r_wk.refund_id, target_status="under_review", authorizer=rev_auth)
            create_approval(
                db_kwd,
                HumanApprovalCreate(refund_id=r_wk.refund_id, reviewer_id="alice_reviewer", decision="approved"),
                authorizer=rev_auth,
            )
            transition_refund_status(db_kwd, refund_id=r_wk.refund_id, target_status="approved", authorizer=rev_auth)
            r_wk_id = r_wk.refund_id
        finally:
            db_kwd.close()

        r_wk_bad_amt = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_KwdWh01",
                            "payment_id": "pay_KwdWh01",
                            "amount": 1235,
                            "currency": "KWD",
                            "notes": {"refund_id": str(r_wk_id)},
                        }
                    }
                },
            },
            "evt_m3_kwd_bad_amt",
        )
        assert r_wk_bad_amt.status_code == 422

        r_wk_ok = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_KwdWh01",
                            "payment_id": "pay_KwdWh01",
                            "amount": 12345,
                            "currency": "KWD",
                            "notes": {"refund_id": str(r_wk_id)},
                        }
                    }
                },
            },
            "evt_m3_kwd_ok",
        )
        assert r_wk_ok.status_code == 200
        assert r_wk_ok.json()["refund_status"] == "completed"

        # 6. Legacy mock transaction (payment_provider="mock", provider_payment_id=None) rejects bogus pay_id
        #    but allows legacy completion when pay_id is omitted
        r_leg_bad_pid = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_legacy_1",
                            "payment_id": "pay_Unexpected",
                            "notes": {"refund_id": str(r_leg_id)},
                        }
                    }
                },
            },
            "evt_m3_legacy_bad_pid",
        )
        assert r_leg_bad_pid.status_code == 422

        r_leg_ok = _post_wh(
            client,
            {
                "event": "refund.processed",
                "created_at": now_ts,
                "payload": {
                    "refund": {
                        "entity": {
                            "id": "rfnd_legacy_1",
                            "notes": {"refund_id": str(r_leg_id)},
                        }
                    }
                },
            },
            "evt_m3_legacy_ok",
        )
        assert r_leg_ok.status_code == 200
        assert r_leg_ok.json()["refund_status"] == "completed"

    db_ver = sf()
    try:
        assert get_refund_by_id(db_ver, r_valid_id).refund_status == "completed"
        assert get_refund_by_id(db_ver, r_to_id).refund_status == "completed"
        assert get_refund_by_id(db_ver, r_leg_id).refund_status == "completed"
        assert get_refund_by_id(db_ver, r_miss_id).refund_status == "approved"
        assert get_refund_by_id(db_ver, r_unt_id).refund_status == "approved"
        to_attempts = get_payment_attempts_by_refund_id(db_ver, r_to_id)
        assert to_attempts[0].gateway_reference == "rfnd_Recovered02"
    finally:
        db_ver.close()
