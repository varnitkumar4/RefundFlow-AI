"""Contract, failure-handling, secret-safety, and observability tests for external integrations."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
import httpx
import jwt
from jwt.algorithms import RSAAlgorithm
import pytest

from src.agents import (
    AgentContext,
    BaseAgentResult,
    BaseRefundAgent,
    GroqLLMClient,
    LLMProviderError,
    LLMRequest,
)
from src.api.app import create_app
from src.api.auth import JWKSProvider, OIDCClaimsMapping, OIDCJWTAuthenticator
from src.rag.embeddings import HuggingFaceEmbeddingProvider, MockEmbeddingProvider
from src.rag.text_chunker import PolicyChunk
from src.rag.vector_store import PolicyVectorStore
from src.services import payment_gateway as gw_mod
from src.services.alerting import InMemoryAlertSink, alert_manager
from src.services.approval_service import ApprovalVerificationResult
from src.services.idempotency_service import ExecutionIdempotencyResult
from src.services.notification_service import (
    EmailProviderConfig,
    HTTPEmailNotificationProvider,
    MockEmailNotificationProvider,
    NotificationRequest,
)
from src.services.payment_gateway import (
    HTTPPaymentGateway,
    MockPaymentGateway,
    PaymentGatewayConfig,
    PaymentGatewayLookupRequest,
    PaymentGatewayRequest,
    execute_refund_payment,
)
from src.services.refund_status import RefundStatusTransitionResult
from src.utils.logger import bind_correlation_context
from src.utils.metrics import FORBIDDEN_METRIC_LABELS, metrics_registry


def _make_rsa_jwk(kid: str) -> tuple[rsa.RSAPrivateKey, dict]:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk_dict = RSAAlgorithm.to_jwk(priv.public_key(), as_dict=True)
    jwk_dict["kid"] = kid
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "RS256"
    return priv, jwk_dict


def _sign_oidc_jwt(
    priv_key: rsa.RSAPrivateKey,
    *,
    kid: str,
    alg: str = "RS256",
    iss: str = "https://idp.example.com/",
    aud: str = "vira-api",
    claims: dict | None = None,
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": "user-701",
        "iss": iss,
        "aud": aud,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=10)).timestamp()),
        "roles": ["customer_role"],
        "customer_id": 701,
    }
    if claims:
        payload.update(claims)
    return jwt.encode(payload, priv_key, algorithm=alg, headers={"kid": kid})


def test_http_payment_gateway_live_wire_contract_idempotency_and_lookup(caplog):
    """Test 1, 7, 8, 9 (Part C/G): real local HTTP server for payment execution, idempotency, conflict & lookup."""
    caplog.set_level(logging.INFO)
    metrics_registry.reset()
    seen_headers: list[dict[str, str]] = []
    processed: dict[str, dict] = {}

    class _FakeGatewayHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_headers.append(dict(self.headers))
            auth = self.headers.get("Authorization")
            if auth != "Bearer gw_contract_secret_xyz":
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"unauthorized"}')
                return

            idem_key = self.headers.get("Idempotency-Key") or ""
            if idem_key in processed:
                # Simulate idempotent replay / 409 carrying original succeeded payout reference
                self.send_response(409)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(processed[idem_key]).encode("utf-8"))
                return

            record = {
                "status": "succeeded",
                "gateway_reference": f"EXT-GW-{body['refund_id']}-{body['attempt_number']}",
            }
            processed[idem_key] = record
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(record).encode("utf-8"))

        def do_GET(self):
            auth = self.headers.get("Authorization")
            if auth != "Bearer gw_contract_secret_xyz":
                self.send_response(401)
                self.end_headers()
                return
            ref = self.path.rsplit("/", maxsplit=1)[-1]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps({"status": "succeeded", "gateway_reference": ref}).encode("utf-8")
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeGatewayHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        cfg = PaymentGatewayConfig(
            base_url=f"http://127.0.0.1:{port}",
            api_key="gw_contract_secret_xyz",
            timeout_seconds=5.0,
            allow_localhost_http=True,
        )
        assert "gw_contract_secret_xyz" not in repr(cfg)
        gw = HTTPPaymentGateway(cfg)

        req = PaymentGatewayRequest(
            refund_id=88,
            order_id=12,
            transaction_id=34,
            amount=Decimal("125.00"),
            attempt_number=1,
            idempotency_key="vira-refund-88-att-1",
        )
        with bind_correlation_context(request_id="req-gw-contract-1"):
            ok = gw.execute_refund(req)
            dup = gw.execute_refund(req)
            lookup = gw.lookup_refund(
                PaymentGatewayLookupRequest(
                    refund_id=88,
                    idempotency_key="vira-refund-88-att-1",
                    gateway_reference=ok.gateway_reference,
                )
            )

        assert ok.success is True
        assert ok.provider_status == "succeeded"
        assert ok.gateway_reference == "EXT-GW-88-1"
        assert dup.success is True
        assert dup.gateway_reference == "EXT-GW-88-1"
        assert lookup.success is True
        assert lookup.gateway_reference == "EXT-GW-88-1"
        assert seen_headers[0]["Idempotency-Key"] == "vira-refund-88-att-1"
        assert seen_headers[0]["X-Request-ID"] == "req-gw-contract-1"
        assert "gw_contract_secret_xyz" not in caplog.text
    finally:
        server.shutdown()
        server.server_close()


def test_http_payment_gateway_failure_matrix_never_assumes_timeout_failed(monkeypatch):
    """Test 2, 3, 4, 5, 6, 7, 9: auth error, timeout, 429, malformed, 503 outage, 409 conflict & HITL path."""
    metrics_registry.reset()

    def _run_with_handler(handler):
        transport = httpx.MockTransport(handler)
        cfg = PaymentGatewayConfig(
            base_url="https://payments.example.com/v1",
            api_key="gw_secret_token_999",
            timeout_seconds=2.0,
        )
        gw = HTTPPaymentGateway(cfg, transport=transport)
        req = PaymentGatewayRequest(
            refund_id=501,
            order_id=10,
            transaction_id=20,
            amount=Decimal("42.00"),
            attempt_number=1,
            idempotency_key="vira-refund-501-att-1",
        )
        return gw.execute_refund(req)

    # 401 Invalid credentials -> failed (not succeeded)
    auth_fail = _run_with_handler(lambda _r: httpx.Response(401, json={"error": "bad key"}))
    assert auth_fail.success is False
    assert auth_fail.provider_status == "failed"

    # 422 Declined -> definite failed
    declined = _run_with_handler(
        lambda _r: httpx.Response(422, json={"status": "declined", "failure_reason": "Card closed"})
    )
    assert declined.success is False
    assert declined.provider_status == "failed"
    assert declined.failure_reason == "Card closed"

    # 200 Pending -> non-final ambiguous pending
    pending = _run_with_handler(
        lambda _r: httpx.Response(202, json={"status": "pending", "gateway_reference": "GW-P1"})
    )
    assert pending.success is False
    assert pending.provider_status == "pending"

    # Timeout after dispatch -> MUST be unknown (never assumed failed!)
    def _timeout_handler(req: httpx.Request):
        raise httpx.ReadTimeout("timed out after dispatch", request=req)

    timed_out = _run_with_handler(_timeout_handler)
    assert timed_out.success is False
    assert timed_out.provider_status == "unknown"

    # 429 Rate limit & 503 Outage -> unknown (preserve manual reconciliation)
    rate_lim = _run_with_handler(lambda _r: httpx.Response(429, json={"error": "rate limit"}))
    assert rate_lim.success is False and rate_lim.provider_status == "unknown"
    outage = _run_with_handler(lambda _r: httpx.Response(503, text="upstream down"))
    assert outage.success is False and outage.provider_status == "unknown"

    # Malformed JSON or success claiming missing gateway_reference -> unknown
    malformed = _run_with_handler(lambda _r: httpx.Response(200, content=b"{bad json"))
    assert malformed.success is False and malformed.provider_status == "unknown"
    no_ref = _run_with_handler(lambda _r: httpx.Response(200, json={"status": "succeeded"}))
    assert no_ref.success is False and no_ref.provider_status == "unknown"

    # Ambiguous 409 duplicate conflict without terminal success ref -> unknown
    ambig_dup = _run_with_handler(lambda _r: httpx.Response(409, json={"status": "pending"}))
    assert ambig_dup.success is False and ambig_dup.provider_status == "unknown"

    # Wire HTTPPaymentGateway timeout response through execute_refund_payment -> attempt_status == "unknown"
    refund = SimpleNamespace(
        refund_id=501,
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("42.00"),
        refund_status="approved",
    )
    db = MagicMock()
    db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = refund
    db.query.return_value.filter.return_value.first.return_value = refund
    recorded_attempt_statuses: list[str] = []
    monkeypatch.setattr(
        gw_mod,
        "verify_authorized_approval",
        lambda *_a, **_kw: ApprovalVerificationResult(
            is_authorized=True, refund_id=501, approval_id=1, reviewer_id="rev_1", decision="approved", reason="ok"
        ),
    )
    monkeypatch.setattr(
        gw_mod,
        "check_execution_idempotency",
        lambda *_a, **_kw: ExecutionIdempotencyResult(
            can_execute=True, refund_id=501, refund_status="approved", attempts_used=0, next_attempt_number=1, reason="ok"
        ),
    )
    monkeypatch.setattr(
        gw_mod,
        "transition_refund_status",
        lambda *_a, target_status, **_kw: RefundStatusTransitionResult(
            refund_id=501, previous_status="approved", new_status=target_status, changed=True, reason="ok"
        ),
    )
    monkeypatch.setattr(
        gw_mod,
        "create_payment_attempt",
        lambda *_a, **_kw: SimpleNamespace(attempt_id=91, attempt_number=1, attempt_status="processing"),
    )
    monkeypatch.setattr(
        gw_mod,
        "update_payment_attempt_status",
        lambda _db, attempt_id, attempt_status, failure_reason=None: recorded_attempt_statuses.append(attempt_status),
    )
    monkeypatch.setattr(
        gw_mod,
        "get_payment_by_id",
        lambda *_a, **_kw: SimpleNamespace(
            transaction_id=20,
            payment_provider="http",
            currency="USD",
        ),
    )
    monkeypatch.setattr(gw_mod, "record_audit_event", lambda *_a, **_kw: None)

    timeout_gw = HTTPPaymentGateway(
        PaymentGatewayConfig(base_url="https://payments.example.com/v1", api_key="gw_secret_token_999"),
        transport=httpx.MockTransport(_timeout_handler),
    )
    exec_res = execute_refund_payment(db, 501, authorizer=lambda _: True, gateway=timeout_gw)
    assert exec_res.execution_status == "error"
    assert recorded_attempt_statuses == ["unknown"]


def test_http_email_provider_contract_retries_idempotency_alerts_and_secret_redaction(caplog):
    """Test 1, 2, 3, 4, 5, 6, 8, 10, 15 + Part H: HTTP email contract, bounded retries, alerts, redaction."""
    caplog.set_level(logging.INFO)
    metrics_registry.reset()
    alert_manager.reset()
    sink = InMemoryAlertSink()
    alert_manager.replace_sinks([sink])

    req = NotificationRequest(
        refund_id=303,
        event_type="REFUND_APPROVED",
        idempotency_key="refund:303:event:REFUND_APPROVED",
        recipient="private.customer@example.com",
        subject="Refund Approved (#303)",
        message="Your refund request has been approved.",
    )
    cfg = EmailProviderConfig(
        base_url="https://email.example.com/v1",
        api_key="email_secret_key_abc",
        from_address="noreply@example.com",
        timeout_seconds=3.0,
        max_retries=2,
    )

    # 1. Transient 429 then 200 succeeded -> retries once cleanly preserving Idempotency-Key
    attempts = {"count": 0}
    captured_headers: list[dict[str, str]] = []

    def _retry_then_ok(http_req: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        captured_headers.append(dict(http_req.headers))
        if attempts["count"] == 1:
            return httpx.Response(429, json={"error": "slow down"})
        return httpx.Response(200, json={"status": "delivered", "provider_reference": "MSG-303"})

    with bind_correlation_context(request_id="req-email-1"):
        res_ok = HTTPEmailNotificationProvider(
            cfg, transport=httpx.MockTransport(_retry_then_ok)
        ).send_email(req)
    assert res_ok.success is True
    assert res_ok.provider_reference == "MSG-303"
    assert attempts["count"] == 2
    assert captured_headers[0]["idempotency-key"] == "refund:303:event:REFUND_APPROVED"
    assert captured_headers[1]["idempotency-key"] == "refund:303:event:REFUND_APPROVED"

    # 2. 401 Invalid credentials -> fail immediately without retry + alert + secret redacted
    auth_calls = {"count": 0}

    def _unauth(_r: httpx.Request) -> httpx.Response:
        auth_calls["count"] += 1
        return httpx.Response(401, json={"error": "invalid token email_secret_key_abc"})

    res_auth = HTTPEmailNotificationProvider(
        cfg, transport=httpx.MockTransport(_unauth)
    ).send_email(req)
    assert res_auth.success is False
    assert res_auth.provider_status == "failed"
    assert auth_calls["count"] == 1  # No retry on 401!

    # 3. Timeout after POST -> returns "unknown" without retrying blindly
    timeout_calls = {"count": 0}

    def _email_timeout(http_req: httpx.Request) -> httpx.Response:
        timeout_calls["count"] += 1
        raise httpx.ReadTimeout("timeout contacting smtp gateway", request=http_req)

    res_to = HTTPEmailNotificationProvider(
        cfg, transport=httpx.MockTransport(_email_timeout)
    ).send_email(
        req.model_copy(update={"idempotency_key": "refund:303:event:REFUND_APPROVED:timeout"})
    )
    assert res_to.success is False
    assert res_to.provider_status == "unknown"
    assert timeout_calls["count"] == 1

    # 4. Persistent 503 outage exhausts bounded retries cleanly (1 + 2 = 3 total attempts)
    outage_calls = {"count": 0}

    def _email_outage(_r: httpx.Request) -> httpx.Response:
        outage_calls["count"] += 1
        return httpx.Response(503, text="provider down")

    res_out = HTTPEmailNotificationProvider(
        cfg, transport=httpx.MockTransport(_email_outage)
    ).send_email(
        req.model_copy(update={"idempotency_key": "refund:303:event:REFUND_APPROVED:outage"})
    )
    assert res_out.success is False
    assert res_out.provider_status == "failed"
    assert outage_calls["count"] == 3

    # Verify alerts emitted & zero PII/secrets leaked into logs or metrics
    alerts = sink.list_alerts(limit=10)
    assert any(a.alert_type == "NOTIFICATION_DELIVERY_FAILED" for a in alerts)
    assert "email_secret_key_abc" not in caplog.text
    assert "private.customer@example.com" not in caplog.text
    prom = metrics_registry.render_prometheus()
    assert 'vira_external_provider_calls_total{operation="send",outcome="success",provider="email"} 1' in prom
    for forbidden in FORBIDDEN_METRIC_LABELS:
        assert f'{forbidden}="' not in prom


def test_groq_llm_contract_retries_failures_redaction_and_agent_isolation(caplog):
    """Test 1, 2, 3, 4, 5, 6, 11, 15: Groq bounded retries, auth fail, malformed JSON, zero key/prompt leaks."""
    caplog.set_level(logging.INFO)
    metrics_registry.reset()

    class _RateLimitError(RuntimeError):
        status_code = 429

    class _AuthError(RuntimeError):
        status_code = 401

    class _ServerOutageError(RuntimeError):
        status_code = 503

    req = LLMRequest(
        system_prompt="SECRET_SYSTEM_PROMPT_MARKER verify policy",
        user_prompt="SECRET_USER_PROMPT_MARKER customer email@example.com",
        task_name="policy_check",
        response_format="json",
    )

    # 1. Rate limit recovers on retry #2
    rl_calls = {"n": 0}

    def _flaky_factory(**kwargs):
        assert kwargs["max_retries"] == 0
        class _Client:
            def invoke(self, _msgs):
                rl_calls["n"] += 1
                if rl_calls["n"] == 1:
                    raise _RateLimitError("429 rate limit exceeded")
                return SimpleNamespace(content='{"summary":"policy checked","ok":true}')
        return _Client()

    client = GroqLLMClient(
        model_name="llama-3.3-70b-versatile",
        timeout=10.0,
        max_retries=2,
        api_key="gsk_super_secret_token_value",
        client_factory=_flaky_factory,
    )
    ok = client.generate(req)
    assert ok.provider == "groq"
    assert ok.is_mock is False
    assert ok.parsed_json == {"summary": "policy checked", "ok": True}
    assert rl_calls["n"] == 2

    # 2. Authentication error fails immediately without retries & redacts key
    auth_calls = {"n": 0}

    def _auth_factory(**_kw):
        class _Client:
            def invoke(self, _msgs):
                auth_calls["n"] += 1
                raise _AuthError("Invalid API key gsk_super_secret_token_value")
        return _Client()

    auth_client = GroqLLMClient(
        max_retries=2,
        api_key="gsk_super_secret_token_value",
        client_factory=_auth_factory,
    )
    with pytest.raises(LLMProviderError) as exc_auth:
        auth_client.generate(req)
    assert exc_auth.value.error_category == "authentication"
    assert auth_calls["n"] == 1
    assert "gsk_super_secret_token_value" not in str(exc_auth.value)

    # 3. Timeout exhausts retries (1 + 1 = 2) -> timeout category
    to_calls = {"n": 0}

    def _to_factory(**_kw):
        class _Client:
            def invoke(self, _msgs):
                to_calls["n"] += 1
                raise TimeoutError("request timed out")
        return _Client()

    with pytest.raises(LLMProviderError) as exc_to:
        GroqLLMClient(max_retries=1, api_key="gsk_valid", client_factory=_to_factory).generate(req)
    assert exc_to.value.error_category == "timeout"
    assert to_calls["n"] == 2

    # 4. Outage exhausts retries & Malformed JSON rejected (never fabricated)
    def _bad_json_factory(**_kw):
        class _Client:
            def invoke(self, _msgs):
                return SimpleNamespace(content="not valid json at all")
        return _Client()

    with pytest.raises(LLMProviderError) as exc_mal:
        GroqLLMClient(max_retries=0, api_key="gsk_valid", client_factory=_bad_json_factory).generate(req)
    assert exc_mal.value.error_category == "malformed_response"

    # 5. BaseRefundAgent isolates Groq outage safely without auto-approval or execution
    class _BrokenLLMAgent(BaseRefundAgent):
        agent_name = "sentiment_analysis"

        def __init__(self, llm: GroqLLMClient) -> None:
            self._llm = llm

        def _execute(self, context: AgentContext) -> BaseAgentResult:
            self._llm.generate(req)
            raise AssertionError("Should not reach")

    outage_llm = GroqLLMClient(
        max_retries=1,
        api_key="gsk_super_secret_token_value",
        client_factory=lambda **_kw: SimpleNamespace(
            invoke=lambda _m: (_ for _ in ()).throw(_ServerOutageError("503 service unavailable"))
        ),
    )
    agent_res = _BrokenLLMAgent(outage_llm).run(
        AgentContext(
            order_id=1,
            transaction_id=1,
            refund_amount=Decimal("25.00"),
            refund_reason="Broken item arrived damaged",
        )
    )
    assert agent_res.status == "failed"
    assert agent_res.requires_human_review is True
    assert agent_res.can_auto_approve is False
    assert agent_res.can_execute_refund is False

    # Verify zero prompt/key leaks in logs
    assert "gsk_super_secret_token_value" not in caplog.text
    assert "SECRET_SYSTEM_PROMPT_MARKER" not in caplog.text
    assert "SECRET_USER_PROMPT_MARKER" not in caplog.text


def test_embedding_dimension_mismatch_and_vector_store_guard(tmp_path):
    """Test 12: HuggingFace model loader failure, wrong dimension, and Chroma collection incompatibility."""
    # Wrong vector dimension returned by model loader -> ValueError
    bad_hf = HuggingFaceEmbeddingProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimension=384,
        model_loader=lambda: SimpleNamespace(
            encode=lambda texts, **_kw: [[0.1] * 128 for _ in texts],
            get_sentence_embedding_dimension=lambda: 384,
        ),
    )
    with pytest.raises(ValueError, match="dimension mismatch"):
        bad_hf.embed_documents(["Return policy check"])

    # Missing local model path fails clearly without fallback to MockEmbeddingProvider
    missing_hf = HuggingFaceEmbeddingProvider(
        local_model_path=str(tmp_path / "does_not_exist"),
    )
    with pytest.raises(RuntimeError, match="does not exist"):
        missing_hf.embed_query("policy window")

    # Chroma collection created with 128-dim mock rejects incompatible 384-dim HF provider
    persist_dir = str(tmp_path / "chroma_dim_check")
    mock_provider = MockEmbeddingProvider(dimension=128)
    store_128 = PolicyVectorStore(
        persist_directory=persist_dir,
        collection_name="dim_test_col",
        embedding_provider=mock_provider,
    )
    store_128.index_chunks(
        [
            PolicyChunk(
                chunk_id="p1-c1",
                policy_id="POL-01",
                version="1.0",
                effective_date="2026-01-01",
                source_filename="policy.md",
                document_title="Policy",
                section_title="General",
                heading_hierarchy=["Policy", "General"],
                content="Standard refunds within 30 calendar days.",
                chunk_index=0,
                section_chunk_index=0,
                char_count=40,
            )
        ]
    )

    good_hf_384 = HuggingFaceEmbeddingProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimension=384,
        model_loader=lambda: SimpleNamespace(
            encode=lambda texts, **_kw: [[0.01] * 384 for _ in texts],
            get_sentence_embedding_dimension=lambda: 384,
        ),
    )
    with pytest.raises(ValueError, match="incompatible"):
        PolicyVectorStore(
            persist_directory=persist_dir,
            collection_name="dim_test_col",
            embedding_provider=good_hf_384,
        )


def test_oidc_jwks_wire_rotation_issuer_audience_and_algorithm_contracts():
    """Test 13 & 14: JWKS rotation over real httpx transport, wrong iss/aud, and HS256 rejection."""
    priv1, jwk1 = _make_rsa_jwk("kid-1")
    priv2, jwk2 = _make_rsa_jwk("kid-2")
    jwks_state = {"keys": [jwk1], "fetches": 0}

    def _jwks_handler(_req: httpx.Request) -> httpx.Response:
        jwks_state["fetches"] += 1
        return httpx.Response(200, json={"keys": list(jwks_state["keys"])})

    class _MockHTTPJWKSProvider(JWKSProvider):
        def __init__(self, transport: httpx.MockTransport) -> None:
            super().__init__(
                jwks_url="https://idp.example.com/.well-known/jwks.json",
                refresh_cooldown_seconds=0.0,
            )
            self._transport = transport

        def _fetch_jwks_payload(self) -> dict:
            with httpx.Client(transport=self._transport, timeout=self._timeout_seconds) as c:
                r = c.get(self._jwks_url)
                r.raise_for_status()
                return r.json()

    auth = OIDCJWTAuthenticator(
        issuer="https://idp.example.com/",
        audience="vira-api",
        jwks_provider=_MockHTTPJWKSProvider(httpx.MockTransport(_jwks_handler)),
        allowed_algorithms=("RS256",),
        claims_mapping=OIDCClaimsMapping(role_map={"customer_role": "customer"}),
    )

    tok1 = _sign_oidc_jwt(priv1, kid="kid-1")
    assert auth.authenticate(tok1).customer_id == 701

    # Rotate key on IdP to kid-2 -> authenticator refreshes JWKS automatically
    jwks_state["keys"] = [jwk2]
    tok2 = _sign_oidc_jwt(priv2, kid="kid-2")
    assert auth.authenticate(tok2).customer_id == 701
    assert jwks_state["fetches"] == 2

    # Invalid issuer or audience -> 401
    with pytest.raises(HTTPException) as bad_iss:
        auth.authenticate(_sign_oidc_jwt(priv2, kid="kid-2", iss="https://evil.example.com/"))
    assert bad_iss.value.status_code == 401

    with pytest.raises(HTTPException) as bad_aud:
        auth.authenticate(_sign_oidc_jwt(priv2, kid="kid-2", aud="other-api"))
    assert bad_aud.value.status_code == 401

    # Symmetric HS256 rejected upfront -> 401
    hs_tok = jwt.encode(
        {"sub": "x", "iss": "https://idp.example.com/", "aud": "vira-api"},
        "symmetric-hs256-test-secret-minimum-32-bytes",
        algorithm="HS256",
    )
    with pytest.raises(HTTPException) as bad_alg:
        auth.authenticate(hs_tok)
    assert bad_alg.value.status_code == 401


def test_production_create_app_blocks_mock_payment_and_email_providers(monkeypatch):
    """Part F: APP_ENV=production fails closed if PAYMENT_GATEWAY_PROVIDER or EMAIL_PROVIDER is mock."""
    monkeypatch.setenv("OIDC_ISSUER", "https://idp.example.com/")
    monkeypatch.setenv("OIDC_AUDIENCE", "vira-api")
    monkeypatch.setenv("OIDC_JWKS_URL", "https://idp.example.com/.well-known/jwks.json")
    monkeypatch.setenv("OIDC_ROLE_MAP_JSON", '{"cust":"customer"}')
    monkeypatch.setenv("TRUSTED_HOSTS", "api.example.com")
    monkeypatch.setenv("PAYMENT_GATEWAY_PROVIDER", "mock")
    monkeypatch.setenv("EMAIL_PROVIDER", "http")
    monkeypatch.setenv("EMAIL_PROVIDER_BASE_URL", "https://mail.example.com/v1")
    monkeypatch.setenv("EMAIL_PROVIDER_API_KEY", "mail_key_live_1")
    monkeypatch.setenv("EMAIL_FROM_ADDRESS", "refunds@example.com")

    with pytest.raises(ValueError, match="PAYMENT_GATEWAY_PROVIDER"):
        create_app(
            app_env="production",
            auth_mode="oidc",
            auto_index_policies=False,
            checkpointer_backend="memory",
        )

    # Also reject explicit MockPaymentGateway instance even if env says http
    monkeypatch.setenv("PAYMENT_GATEWAY_PROVIDER", "http")
    monkeypatch.setenv("PAYMENT_GATEWAY_BASE_URL", "https://payments.example.com/v1")
    monkeypatch.setenv("PAYMENT_GATEWAY_API_KEY", "gw_key_live_1")
    with pytest.raises(ValueError, match="MockPaymentGateway"):
        create_app(
            app_env="production",
            auth_mode="oidc",
            default_gateway=MockPaymentGateway(),
            auto_index_policies=False,
            checkpointer_backend="memory",
        )

    # Also reject mock email provider in production
    monkeypatch.setenv("EMAIL_PROVIDER", "mock")
    with pytest.raises(ValueError, match="EMAIL_PROVIDER"):
        create_app(
            app_env="production",
            auth_mode="oidc",
            auto_index_policies=False,
            checkpointer_backend="memory",
        )
    with pytest.raises(ValueError, match="MockEmailNotificationProvider"):
        create_app(
            app_env="production",
            auth_mode="oidc",
            default_email_provider=MockEmailNotificationProvider(),
            auto_index_policies=False,
            checkpointer_backend="memory",
        )
