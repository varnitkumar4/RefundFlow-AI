from datetime import datetime, timezone
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import APIRouter, HTTPException
from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy.exc import OperationalError

from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator, get_db
from src.api.rate_limiter import InMemoryRateLimiter
from src.services.alerting import (
    InMemoryAlertSink,
    OperationalAlert,
    OperationalAlertManager,
    alert_manager,
)
from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.auth import (
    get_allowed_pages_for_role,
    has_page_access,
)
from src.utils.logger import (
    CorrelationSanitizingFilter,
    ReadableStructuredFormatter,
    StructuredJsonFormatter,
    bind_correlation_context,
    log_operation,
    sanitize_exception_message,
    sanitize_log_text,
)
from src.utils.metrics import MetricsRegistry, metrics_registry


def test_logging_sanitization_and_json_and_text_formatting():
    raw = (
        "Failed auth Authorization: Bearer eyJhbGciOiJSUzI1NiJ9.payload.sig "
        "for user alice.smith@example.com with webhook_secret=super-secret-val "
        "and api_key='sk-123456'"
    )
    sanitized = sanitize_log_text(raw, redact_emails=True)
    assert "eyJhbGciOiJSUzI1NiJ9" not in sanitized
    assert "alice.smith@example.com" not in sanitized
    assert "super-secret-val" not in sanitized
    assert "sk-123456" not in sanitized
    assert "[REDACTED_EMAIL]" in sanitized
    assert "[REDACTED]" in sanitized

    exc_msg = sanitize_exception_message(
        RuntimeError("token=abc.def.ghi email bob@corp.test webhook_secret=xyz")
    )
    assert "abc.def.ghi" not in exc_msg
    assert "bob@corp.test" not in exc_msg
    assert "xyz" not in exc_msg

    corr = CorrelationSanitizingFilter(service_name="VIRA_AI", environment="test")
    json_fmt = StructuredJsonFormatter()
    text_fmt = ReadableStructuredFormatter("%(levelname)s | %(message)s")

    record = logging.LogRecord(
        name="vira.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Processed caller %s with Bearer secret-token-value",
        args=("jane@example.com",),
        exc_info=None,
    )
    record.operation = "refund_submit"
    record.outcome = "ok"
    record.duration_ms = 12.34

    with bind_correlation_context(request_id="req-unit-1", thread_id="refund-42", refund_id=42):
        assert corr.filter(record) is True
        json_line = json_fmt.format(record)
        payload = json.loads(json_line)
        assert payload["level"] == "INFO"
        assert payload["service"] == "VIRA_AI"
        assert payload["environment"] == "test"
        assert payload["request_id"] == "req-unit-1"
        assert payload["thread_id"] == "refund-42"
        assert payload["refund_id"] == 42
        assert payload["operation"] == "refund_submit"
        assert payload["outcome"] == "ok"
        assert payload["duration_ms"] == 12.34
        assert "jane@example.com" not in json_line
        assert "secret-token-value" not in json_line

        readable = text_fmt.format(record)
        assert "req=req-unit-1" in readable
        assert "thread=refund-42" in readable
        assert "op=refund_submit" in readable
        assert "jane@example.com" not in readable


def test_metrics_registry_low_cardinality_and_prometheus_exposition():
    reg = MetricsRegistry(strict_labels=False)
    reg.inc_counter(
        "vira_agent_executions_total",
        {
            "agent_name": "policy_rag",
            "status": "succeeded",
            "refund_id": 999,
            "customer_id": 77,
            "email": "leak@example.com",
        },
    )
    reg.observe_histogram("vira_agent_duration_ms", 42.5, {"agent_name": "policy_rag"})
    reg.record_http_request(method="GET", path_template="/health/ready", status_code=200, duration_ms=5.2)
    reg.record_http_request(method="POST", path_template="/api/v1/refunds", status_code=429, duration_ms=1.5)
    reg.record_rate_limit_rejection("memory")
    reg.set_gauge("vira_db_pool_connections", 4, {"pool": "sqlalchemy", "state": "pool_size"})

    prom = reg.render_prometheus()
    assert "# TYPE vira_agent_executions_total counter" in prom
    assert 'vira_agent_executions_total{agent_name="policy_rag",status="succeeded"} 1' in prom
    assert "leak@example.com" not in prom
    assert "refund_id" not in prom
    assert "customer_id" not in prom
    assert "vira_agent_duration_ms_count" in prom
    assert "vira_rate_limit_rejections_total" in prom
    assert "vira_db_pool_connections" in prom

    strict_reg = MetricsRegistry(strict_labels=True)
    with pytest.raises(ValueError, match="forbidden"):
        strict_reg.inc_counter("bad_metric", {"refund_id": 10})


def test_alert_manager_deduplication_gateway_threshold_and_failure_isolation():
    sink = InMemoryAlertSink()

    class _BrokenSink:
        def publish(self, alert: OperationalAlert) -> bool:
            raise RuntimeError("Alert sink offline")

    mgr = OperationalAlertManager(sinks=[_BrokenSink(), sink])

    first = mgr.emit_alert(
        alert_type="PAYMENT_OUTCOME_UNKNOWN",
        severity="critical",
        dedup_key="refund-88-attempt-1",
        component="payment_gateway",
        summary="Timeout for customer alice@example.com using Bearer tok-123",
        refund_id=88,
    )
    second = mgr.emit_alert(
        alert_type="PAYMENT_OUTCOME_UNKNOWN",
        severity="critical",
        dedup_key="refund-88-attempt-1",
        component="payment_gateway",
        summary="Duplicate event",
        refund_id=88,
    )
    assert first is True
    assert second is False
    recent = mgr.list_recent_alerts()
    assert len(recent) == 1
    assert "alice@example.com" not in recent[0].summary
    assert "tok-123" not in recent[0].summary

    # Repeated gateway failure threshold
    mgr.record_gateway_outcome(outcome="failed", refund_id=101, threshold=3)
    mgr.record_gateway_outcome(outcome="error", refund_id=102, threshold=3)
    assert not any(a.alert_type == "REPEATED_GATEWAY_FAILURES" for a in mgr.list_recent_alerts())
    mgr.record_gateway_outcome(outcome="failed", refund_id=103, threshold=3)
    assert any(a.alert_type == "REPEATED_GATEWAY_FAILURES" for a in mgr.list_recent_alerts())
    mgr.record_gateway_outcome(outcome="succeeded", refund_id=104, threshold=3)
    assert mgr._consecutive_gateway_failures == 0


def _build_test_ops_app(
    *,
    db_ok: bool = True,
    chroma_ok: bool = True,
    rate_limiter: InMemoryRateLimiter | None = None,
    metrics_token: str | None = "scrape-secret-123",
    authorized_ops: set[str] | None = None,
):
    auth = DevTokenAuthenticator(
        {
            "cust-tok": AuthenticatedCaller(
                caller_id="cust-1", role="customer", customer_id=1, is_dev_auth=True
            ),
            "rev-tok": AuthenticatedCaller(
                caller_id="rev-1", role="human_reviewer", reviewer_id="rev_alice", is_dev_auth=True
            ),
            "fin-tok": AuthenticatedCaller(
                caller_id="fin-1", role="finance_reviewer", reviewer_id="fin_alice", is_dev_auth=True
            ),
            "ops-tok": AuthenticatedCaller(
                caller_id="ops-admin-1", role="admin", is_dev_auth=True
            ),
            "unauth-ops-tok": AuthenticatedCaller(
                caller_id="ops-rogue", role="admin", is_dev_auth=True
            ),
        }
    )
    allowed = authorized_ops if authorized_ops is not None else {"ops-admin-1"}
    app = create_app(
        workflow=SimpleNamespace(checkpointer=object()),
        thread_store=None,
        checkpointer_backend="memory",
        authenticator=auth,
        ops_authorizer=lambda cid: cid in allowed,
        metrics_token=metrics_token,
        rate_limiter=rate_limiter,
        rate_limit_enabled=rate_limiter is not None,
        db_health_check_fn=lambda _db=None: db_ok,
        chroma_health_check_fn=lambda: (chroma_ok, 24 if chroma_ok else 0),
    )

    class _FakeQuery:
        def __init__(self, grouped=None, scalar_val=0):
            self._grouped = grouped or []
            self._scalar = scalar_val

        def group_by(self, *_args, **_kwargs):
            return self

        def filter(self, *_args, **_kwargs):
            return self

        def all(self):
            return self._grouped

        def scalar(self):
            return self._scalar

    fake_db = MagicMock()
    fake_db.query.side_effect = [
        _FakeQuery(grouped=[("pending_approval", 2), ("completed", 1)]),
        _FakeQuery(scalar_val=2),
        _FakeQuery(grouped=[("succeeded", 1)]),
        _FakeQuery(grouped=[("escalated", 1)]),
        _FakeQuery(grouped=[("sent", 3)]),
        _FakeQuery(scalar_val=1),
    ]

    def _override_db():
        yield fake_db

    app.dependency_overrides[get_db] = _override_db
    return app


def test_health_live_ready_request_id_and_failure_alerts():
    metrics_registry.reset()
    alert_manager.reset()
    limiter = InMemoryRateLimiter(limit_per_minute=2)
    app = _build_test_ops_app(db_ok=True, chroma_ok=True, rate_limiter=limiter)

    probe_router = APIRouter()

    @probe_router.get("/__test_db_fail")
    def _fail_db():
        raise OperationalError("SELECT 1", {}, Exception("conn refused"))

    @probe_router.get("/__test_cp_fail")
    def _fail_cp():
        raise HTTPException(
            status_code=409,
            detail={"error_code": "CHECKPOINT_UNAVAILABLE", "message": "Checkpoint lost"},
        )

    app.include_router(probe_router)

    with TestClient(app) as client:
        # Request ID validation/generation & liveness probe exempt from rate limiter
        for _ in range(4):
            r_live = client.get("/health/live", headers={"X-Request-ID": "valid-req-99"})
            assert r_live.status_code == 200
            assert r_live.json()["status"] == "alive"
            assert r_live.headers["X-Request-ID"] == "valid-req-99"

        # Unsafe request ID rejected & replaced
        r_bad_reqid = client.get("/health/live", headers={"X-Request-ID": "bad\nvalue!@#"})
        assert r_bad_reqid.headers["X-Request-ID"].startswith("req-")

        # Readiness probe healthy (limit_per_minute=2 -> 1st and 2nd succeed, 3rd returns 429)
        r_ready = client.get("/health/ready")
        assert r_ready.status_code == 200
        ready_body = r_ready.json()
        assert ready_body["status"] == "ready"
        assert ready_body["db_ok"] is True
        assert ready_body["checkpointer_ok"] is True
        assert ready_body["chroma_ok"] is True

        assert client.get("/health/ready").status_code == 200

        # Trigger rate limit rejection & metric on 3rd request
        r_limited = client.get("/health/ready")
        assert r_limited.status_code == 429
        assert "X-Request-ID" in r_limited.headers

        # Trigger DB & checkpoint unavailability alerts cleanly
        limiter2 = InMemoryRateLimiter(limit_per_minute=50)
        app.state.rate_limiter = limiter2
        assert client.get("/__test_db_fail").status_code == 503
        assert client.get("/__test_cp_fail").status_code == 409

        alert_types = {a.alert_type for a in alert_manager.list_recent_alerts()}
        assert "DATABASE_UNAVAILABLE" in alert_types
        assert "WORKFLOW_CHECKPOINT_UNAVAILABLE" in alert_types

    # Degraded readiness returns 503
    degraded_app = _build_test_ops_app(db_ok=False, chroma_ok=True)
    with TestClient(degraded_app) as d_client:
        r_deg = d_client.get("/health/ready")
        assert r_deg.status_code == 503
        assert r_deg.json()["status"] == "not_ready"


def test_metrics_and_ops_endpoints_fail_closed_authorization():
    metrics_registry.reset()
    alert_manager.reset()
    app = _build_test_ops_app(metrics_token="ops-scrape-token", authorized_ops={"ops-admin-1"})

    with TestClient(app) as client:
        # Unauthenticated /metrics rejected
        assert client.get("/metrics").status_code == 401
        # Customer / reviewer / finance / unauthorized admin rejected
        for bad_tok in ("cust-tok", "rev-tok", "fin-tok", "unauth-ops-tok"):
            hdr = {"Authorization": f"Bearer {bad_tok}"}
            assert client.get("/metrics", headers=hdr).status_code == 403
            assert client.get("/api/v1/ops/summary", headers=hdr).status_code == 403
            assert client.get("/api/v1/ops/alerts", headers=hdr).status_code == 403
            assert (
                client.post("/api/v1/ops/maintenance/rate-limits/cleanup", headers=hdr).status_code
                == 403
            )

        # Scrape token accepted on /metrics (but NOT on /api/v1/ops/summary)
        r_tok = client.get("/metrics", headers={"X-Metrics-Token": "ops-scrape-token"})
        assert r_tok.status_code == 200
        assert "vira_http_requests_total" in r_tok.text

        r_bearer_tok = client.get(
            "/metrics", headers={"Authorization": "Bearer ops-scrape-token"}
        )
        assert r_bearer_tok.status_code == 200

        assert (
            client.get(
                "/api/v1/ops/summary",
                headers={"Authorization": "Bearer ops-scrape-token"},
            ).status_code
            == 401
        )

        # Authorized admin succeeds on all ops routes & emits aggregate counts only
        ops_hdr = {"Authorization": "Bearer ops-tok"}
        r_ops_metrics = client.get("/metrics", headers=ops_hdr)
        assert r_ops_metrics.status_code == 200

        r_summary = client.get("/api/v1/ops/summary", headers=ops_hdr)
        assert r_summary.status_code == 200
        summary = r_summary.json()
        assert summary["total_refunds"] == 3
        assert summary["pending_human_reviews"] == 2
        assert summary["overdue_reconciliation_count"] == 1
        assert summary["refund_status_counts"]["pending_approval"] == 2
        # Overdue alert emitted automatically when overdue_reconciliation_count > 0
        assert any(
            a["alert_type"] == "RECONCILIATION_CASE_OVERDUE"
            for a in summary["recent_alerts"]
        )

        r_alerts = client.get("/api/v1/ops/alerts", headers=ops_hdr)
        assert r_alerts.status_code == 200
        assert isinstance(r_alerts.json(), list)


def test_in_memory_rate_limiter_cleanup_preserves_active_windows():
    now = 1_700_000_000.0
    limiter = InMemoryRateLimiter(limit_per_minute=5, time_fn=lambda: now)
    assert limiter.check_and_consume("old-key-1").allowed is True
    now = 1_700_000_000.0 + 7200.0
    assert limiter.check_and_consume("active-key").allowed is True
    # Seed expired buckets directly (simulating expired windows not yet pruned by incoming keys)
    expired_win = (int(now) // 60) * 60 - 7200
    limiter._counters[("old-key-stale", expired_win)] = 2

    res = limiter.cleanup_expired_windows(retention_seconds=3600)
    assert res.deleted_count == 1
    assert res.skipped_locked is False
    assert ("old-key-stale", expired_win) not in limiter._counters
    # Active key window count still retained (1 consumed out of 5)
    next_decision = limiter.check_and_consume("active-key")
    assert next_decision.remaining == 3


def test_monitoring_failure_isolation_does_not_break_logging_or_metrics():
    def _broken_provider(_reg):
        raise RuntimeError("pool stats broken")

    reg = MetricsRegistry()
    reg.register_gauge_provider(_broken_provider)
    prom = reg.render_prometheus()
    assert isinstance(prom, str)

    bad_logger = logging.getLogger("vira.test.isolated")
    log_operation(
        bad_logger,
        logging.INFO,
        "Test safe log",
        operation="test_op",
        outcome="ok",
        duration_ms=1.0,
        refund_id=5,
        thread_id="refund-5",
    )


def test_admin_ui_role_navigation_and_ops_api_client_methods():
    assert get_allowed_pages_for_role("admin") == ("operations_dashboard",)
    assert has_page_access("admin", "operations_dashboard") is True
    assert has_page_access("admin", "customer_portal") is False
    assert has_page_access("customer", "operations_dashboard") is False
    assert has_page_access("human_reviewer", "operations_dashboard") is False
    assert has_page_access("finance_reviewer", "operations_dashboard") is False

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer admin-tok"
        if request.url.path == "/health/ready":
            return httpx.Response(200, json={"status": "ready", "db_ok": True})
        if request.url.path == "/api/v1/ops/summary":
            return httpx.Response(200, json={"total_refunds": 4, "recent_alerts": []})
        if request.url.path == "/api/v1/ops/alerts":
            return httpx.Response(200, json=[{"alert_type": "DATABASE_UNAVAILABLE"}])
        if request.url.path == "/api/v1/ops/maintenance/rate-limits/cleanup":
            return httpx.Response(
                200,
                json={"deleted_count": 3, "cutoff_window": 100, "batch_size": 500, "skipped_locked": False},
            )
        return httpx.Response(404, json={"error_code": "NOT_FOUND", "message": "Missing"})

    client = ViraAPIClient(
        base_url="http://api.local",
        token="admin-tok",
        transport=httpx.MockTransport(handler),
    )
    assert client.get_readiness()["status"] == "ready"
    assert client.get_ops_summary()["total_refunds"] == 4
    assert client.get_ops_alerts()[0]["alert_type"] == "DATABASE_UNAVAILABLE"
    assert client.trigger_rate_limit_cleanup()["deleted_count"] == 3

    bad_client = ViraAPIClient(
        base_url="http://api.local",
        token="admin-tok",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"not": "a-list"})),
    )
    with pytest.raises(ViraAPIError) as err:
        bad_client.get_ops_alerts()
    assert err.value.error_code == "INVALID_JSON_RESPONSE"


def test_dsn_credential_redaction_and_concurrent_correlation_isolation():
    from concurrent.futures import ThreadPoolExecutor

    from src.utils.logger import get_correlation_context

    dsn_raw = (
        "Failed connecting postgresql+psycopg://refundflow_user:SuperSecretDbPass99!@localhost:5432/refundflow "
        "for user customer.leak@example.com"
    )
    sanitized = sanitize_log_text(dsn_raw, redact_emails=True)
    assert "SuperSecretDbPass99!" not in sanitized
    assert "postgresql+psycopg://refundflow_user:[REDACTED]@localhost:5432/refundflow" in sanitized
    assert "customer.leak@example.com" not in sanitized

    text_fmt = ReadableStructuredFormatter("%(levelname)s | %(message)s")
    rec = logging.LogRecord(
        name="vira.dsn",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="DSN postgresql://admin:TopSecret123@db.internal:5432/prod email leak@corp.com",
        args=(),
        exc_info=None,
    )
    formatted = text_fmt.format(rec)
    assert "TopSecret123" not in formatted
    assert "leak@corp.com" not in formatted

    def _worker(idx: int) -> tuple[str, str, int]:
        with bind_correlation_context(
            request_id=f"req-thread-{idx}",
            thread_id=f"refund-{idx}",
            refund_id=idx,
        ):
            import time

            time.sleep(0.01)
            ctx = get_correlation_context()
            return ctx["request_id"], ctx["thread_id"], ctx["refund_id"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(1, 25)))

    for idx, (req_id, tid, rid) in enumerate(results, start=1):
        assert req_id == f"req-thread-{idx}"
        assert tid == f"refund-{idx}"
        assert rid == idx
    assert get_correlation_context() == {}


def test_oidc_admin_role_mapping_authorizer_fail_closed_and_privilege_isolation():
    from cryptography.hazmat.primitives.asymmetric import rsa
    import jwt as pyjwt

    from src.api.auth import JWKSProvider, OIDCClaimsMapping, OIDCJWTAuthenticator

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk_dict = json.loads(pyjwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    jwk_dict["kid"] = "ops-k1"
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "RS256"

    jwks_provider = JWKSProvider(
        jwks_url="https://idp.example.com/.well-known/jwks.json",
        jwks_fetcher=lambda: {"keys": [jwk_dict]},
    )

    def _sign(claims: dict) -> str:
        now = int(datetime.now(timezone.utc).timestamp())
        full = {
            "iss": "https://idp.example.com",
            "aud": "vira-api",
            "sub": "idp-ops-alice",
            "exp": now + 300,
            "iat": now,
            **claims,
        }
        return pyjwt.encode(full, private_key, algorithm="RS256", headers={"kid": "ops-k1"})

    # 1. OIDC without admin in server-side role_map rejects arbitrary JWT 'admin' role
    auth_no_admin = OIDCJWTAuthenticator(
        issuer="https://idp.example.com",
        audience="vira-api",
        jwks_provider=jwks_provider,
        claims_mapping=OIDCClaimsMapping(role_map={"customers": "customer"}),
    )
    with pytest.raises(HTTPException) as exc_unmapped:
        auth_no_admin.authenticate(_sign({"roles": ["admin"]}))
    assert exc_unmapped.value.status_code == 403

    # 2. Explicit OIDC role_map granting 'admin' still blocks conflicting roles & enforces ops_authorizer + domain isolation
    auth_with_admin = OIDCJWTAuthenticator(
        issuer="https://idp.example.com",
        audience="vira-api",
        jwks_provider=jwks_provider,
        claims_mapping=OIDCClaimsMapping(
            role_map={"customers": "customer", "vira-ops": "admin"}
        ),
    )
    with pytest.raises(HTTPException) as exc_conflict:
        auth_with_admin.authenticate(_sign({"roles": ["customers", "vira-ops"]}))
    assert exc_conflict.value.status_code == 403

    # Missing ops_authorizer -> fail closed 403 even for valid OIDC admin token
    app_no_ops_auth = create_app(
        workflow=SimpleNamespace(checkpointer=object()),
        checkpointer_backend="memory",
        authenticator=auth_with_admin,
        ops_authorizer=None,
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 10),
    )
    with TestClient(app_no_ops_auth) as client:
        tok = _sign({"roles": ["vira-ops"]})
        assert (
            client.get("/api/v1/ops/alerts", headers={"Authorization": f"Bearer {tok}"}).status_code
            == 403
        )

    # Authorized OIDC admin -> ops allowed, but human_review, finance_reconciliation, and customer routes denied 403
    app_ops_auth = create_app(
        workflow=SimpleNamespace(checkpointer=object()),
        checkpointer_backend="memory",
        authenticator=auth_with_admin,
        ops_authorizer=lambda cid: cid == "idp-ops-alice",
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 10),
    )
    with TestClient(app_ops_auth) as client:
        tok_ok = _sign({"sub": "idp-ops-alice", "roles": ["vira-ops"]})
        tok_unlisted = _sign({"sub": "idp-ops-bob", "roles": ["vira-ops"]})
        tok_ai = _sign({"sub": "ai_ops", "roles": ["vira-ops"]})

        assert (
            client.get("/api/v1/ops/alerts", headers={"Authorization": f"Bearer {tok_ok}"}).status_code
            == 200
        )
        assert (
            client.get(
                "/api/v1/ops/alerts", headers={"Authorization": f"Bearer {tok_unlisted}"}
            ).status_code
            == 403
        )
        assert (
            client.get("/api/v1/ops/alerts", headers={"Authorization": f"Bearer {tok_ai}"}).status_code
            == 403
        )
        # Least privilege: admin never gains review, finance reconciliation, or customer access
        assert (
            client.get("/api/v1/reviews", headers={"Authorization": f"Bearer {tok_ok}"}).status_code
            == 403
        )
        assert (
            client.get(
                "/api/v1/reconciliation/cases", headers={"Authorization": f"Bearer {tok_ok}"}
            ).status_code
            == 403
        )
        assert (
            client.get(
                "/api/v1/refunds/1/status", headers={"Authorization": f"Bearer {tok_ok}"}
            ).status_code
            == 403
        )


def test_settings_validation_and_ops_cleanup_error_handling():
    from pydantic import ValidationError

    from src.api.rate_limiter import cleanup_expired_rate_limits
    from src.config.settings import Settings

    base_kwargs = {
        "GROQ_API_KEY": "placeholder",
        "POSTGRES_DB": "refundflow",
        "POSTGRES_USER": "refundflow_user",
        "POSTGRES_PASSWORD": "placeholder_password",
    }
    with pytest.raises(ValidationError):
        Settings(**base_kwargs, RATE_LIMIT_RETENTION_SECONDS=10)
    with pytest.raises(ValidationError):
        Settings(**base_kwargs, RATE_LIMIT_CLEANUP_BATCH_SIZE=0)
    with pytest.raises(ValidationError):
        Settings(**base_kwargs, RECONCILIATION_OVERDUE_HOURS=0)
    with pytest.raises(ValidationError):
        Settings(**base_kwargs, GATEWAY_FAILURE_ALERT_THRESHOLD=1)

    broken_session = MagicMock()
    broken_session.get_bind.return_value = SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))
    broken_session.execute.side_effect = OperationalError("DELETE", {}, Exception("db down"))

    with pytest.raises(OperationalError):
        cleanup_expired_rate_limits(session_factory=lambda: broken_session)
    broken_session.rollback.assert_called_once()
    broken_session.close.assert_called()

    app = _build_test_ops_app(authorized_ops={"ops-admin-1"})
    app.state  # ensure app initialized
    broken_sf = MagicMock(side_effect=lambda: broken_session)
    app_err = create_app(
        session_factory=broken_sf,
        workflow=SimpleNamespace(checkpointer=object()),
        checkpointer_backend="memory",
        authenticator=DevTokenAuthenticator(
            {"ops-tok": AuthenticatedCaller(caller_id="ops-admin-1", role="admin", is_dev_auth=True)}
        ),
        ops_authorizer=lambda cid: cid == "ops-admin-1",
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 10),
    )
    with TestClient(app_err) as client:
        r_clean_err = client.post(
            "/api/v1/ops/maintenance/rate-limits/cleanup",
            headers={"Authorization": "Bearer ops-tok"},
        )
        assert r_clean_err.status_code == 503
        assert r_clean_err.json()["error_code"] == "DATABASE_UNAVAILABLE"
        assert "postgres" not in r_clean_err.text.lower()


def test_metrics_and_alert_db_outage_does_not_break_business_operations():
    broken_sf = MagicMock(side_effect=RuntimeError("postgresql://user:SecretPW@host/db refused"))
    reg = MetricsRegistry()
    reg.configure_shared_store(broken_sf)
    reg.inc_counter("vira_payment_attempts_total", {"outcome": "succeeded"})
    reg.observe_histogram("vira_agent_duration_ms", 25.0, {"agent_name": "fraud_detection"})
    # flush must return False safely without raising or leaking DSN password
    assert reg.flush() is False
    prom = reg.render_prometheus()
    assert "vira_payment_attempts_total" in prom
    assert "SecretPW" not in prom

    sink = InMemoryAlertSink()
    mgr = OperationalAlertManager(sinks=[sink])
    mgr.configure_shared_store(broken_sf)
    # Must still fall back to local dedup & logging sink during DB outage!
    assert (
        mgr.emit_alert(
            alert_type="DATABASE_UNAVAILABLE",
            severity="critical",
            dedup_key="db-outage-test",
            component="api.database",
            summary="DB failure postgresql://u:SecretPW@host/db",
        )
        is True
    )
    assert (
        mgr.emit_alert(
            alert_type="DATABASE_UNAVAILABLE",
            severity="critical",
            dedup_key="db-outage-test",
            component="api.database",
            summary="Duplicate during outage",
        )
        is False
    )
    assert len(sink.list_alerts()) == 1
    assert "SecretPW" not in sink.list_alerts()[0].summary


def test_metrics_post_commit_error_no_double_count_threshold_flush_and_recover_auth():
    from sqlalchemy import text

    # 1. Verify post-commit db.close() exception does NOT re-merge committed pending deltas
    fake_db = MagicMock()
    fake_db.get_bind.return_value = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
    fake_db.close.side_effect = RuntimeError("close error after commit")

    reg = MetricsRegistry()
    reg.configure_shared_store(lambda: fake_db)
    reg.inc_counter("vira_post_commit_test_total", {"stage": "commit"})
    assert reg.has_pending_deltas() is True
    assert reg.flush() is True
    # Because commit() completed before close() raised, pending buffers MUST remain cleared (no double-count)!
    assert reg.has_pending_deltas() is False

    # 2. Verify threshold auto-flush fires cleanly at _PENDING_FLUSH_THRESHOLD (25 events)
    auto_db = MagicMock()
    auto_db.get_bind.return_value = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
    reg_auto = MetricsRegistry()
    reg_auto.configure_shared_store(lambda: auto_db)
    for i in range(25):
        reg_auto.inc_counter("vira_threshold_test_total", {"bucket": "a"})
    auto_db.commit.assert_called_once()
    assert reg_auto.has_pending_deltas() is False

    # 3. Verify POST /api/v1/ops/alerts/recover enforces fail-closed authorization & UI client path
    app = _build_test_ops_app(authorized_ops={"ops-admin-1"})
    with TestClient(app) as client:
        for bad_tok in ("cust-tok", "rev-tok", "fin-tok", "unauth-ops-tok"):
            assert (
                client.post(
                    "/api/v1/ops/alerts/recover",
                    headers={"Authorization": f"Bearer {bad_tok}"},
                ).status_code
                == 403
            )
        r_ok = client.post(
            "/api/v1/ops/alerts/recover",
            headers={"Authorization": "Bearer ops-tok"},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert {"claimed_count", "delivered_count", "failed_count", "exhausted_count"} <= set(
            body.keys()
        )

    def _ui_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/ops/alerts/recover"
        assert request.headers.get("Authorization") == "Bearer admin-tok"
        return httpx.Response(
            200,
            json={"claimed_count": 2, "delivered_count": 2, "failed_count": 0, "exhausted_count": 0},
        )

    ui_client = ViraAPIClient(
        base_url="http://api.local",
        token="admin-tok",
        transport=httpx.MockTransport(_ui_handler),
    )
    assert ui_client.recover_ops_alerts()["delivered_count"] == 2
