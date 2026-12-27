"""Production infrastructure, reverse-proxy, mounted-secret, and DR readiness tests (Milestone 9)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from scripts import preflight_production
from scripts.rebuild_chroma_policies import rebuild_chroma_policy_store
from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator, get_db
from src.api.rate_limiter import InMemoryRateLimiter, derive_rate_limit_key
from src.api.thread_store import WorkflowThreadStore
from src.config.settings import (
    Settings,
    parse_trusted_proxy_networks,
    settings,
    validate_production_deployment_settings,
)
from src.database.schema_guard import get_expected_alembic_heads
from src.graph.checkpointer import create_memory_checkpointer
from src.rag.embeddings import MockEmbeddingProvider


def _make_oidc_test_app_kwargs():
    return {
        "auth_mode": "dev",
        "auto_index_policies": False,
        "authenticator": DevTokenAuthenticator(
            {
                "cust-tok": AuthenticatedCaller(
                    caller_id="cust-1",
                    role="customer",
                    customer_id=1,
                    is_dev_auth=True,
                ),
            }
        ),
        "thread_store": WorkflowThreadStore(),
        "checkpointer_backend": "memory",
    }


def test_mounted_secrets_file_pointer_and_directory_loading(tmp_path, monkeypatch):
    """Part D: Settings loads credentials safely from *_FILE and VIRA_SECRETS_DIR without .env edits."""
    secret_dir = tmp_path / "run_secrets"
    secret_dir.mkdir()
    (secret_dir / "POSTGRES_PASSWORD").write_text("mounted_pg_secret\n", encoding="utf-8")
    (secret_dir / "email_provider_api_key").write_text("mounted_email_secret\n", encoding="utf-8")

    gw_secret_file = tmp_path / "gw_api_key.txt"
    gw_secret_file.write_text("mounted_gw_secret\n", encoding="utf-8")

    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    monkeypatch.delenv("PAYMENT_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("EMAIL_PROVIDER_API_KEY", raising=False)
    monkeypatch.setenv("VIRA_SECRETS_DIR", str(secret_dir))
    monkeypatch.setenv("PAYMENT_GATEWAY_API_KEY_FILE", str(gw_secret_file))

    loaded = Settings(
        GROQ_API_KEY="placeholder",
        POSTGRES_DB="refundflow",
        POSTGRES_USER="refundflow_user",
    )
    assert loaded.POSTGRES_PASSWORD == "mounted_pg_secret"
    assert loaded.PAYMENT_GATEWAY_API_KEY == "mounted_gw_secret"
    assert loaded.EMAIL_PROVIDER_API_KEY == "mounted_email_secret"

    # Missing explicit *_FILE path fails closed rather than silently falling back
    monkeypatch.setenv("PAYMENT_GATEWAY_API_KEY_FILE", str(tmp_path / "missing_secret.txt"))
    with pytest.raises(ValueError, match="does not exist"):
        Settings(
            GROQ_API_KEY="placeholder",
            POSTGRES_DB="refundflow",
            POSTGRES_USER="refundflow_user",
        )


def test_reverse_proxy_https_spoof_rejection_trusted_xff_and_payload_limit():
    """Part B & H #10: Trusted proxy XFF parsing, HTTPS enforcement, and 413 body limit."""
    class _FakeWF:
        checkpointer = create_memory_checkpointer()

    app = create_app(
        workflow=_FakeWF(),
        trusted_hosts=["api.example.com"],
        trusted_proxy_ips=["127.0.0.1", "10.10.0.0/16"],
        require_https_proxy=True,
        max_request_body_bytes=2048,
        rate_limiter=InMemoryRateLimiter(limit_per_minute=20),
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 31),
        **_make_oidc_test_app_kwargs(),
    )
    app.dependency_overrides[get_db] = lambda: MagicMock()

    # Default TestClient client.host is "testclient" (NOT in trusted proxies):
    # Spoofing X-Forwarded-Proto: https MUST be rejected with 403!
    with TestClient(app, base_url="http://api.example.com") as untrusted_client:
        # Liveness probe stays accessible locally for container HEALTHCHECK
        assert untrusted_client.get("/health/live").status_code == 200

        spoofed = untrusted_client.get(
            "/api/v1/auth/me",
            headers={
                "Authorization": "Bearer cust-tok",
                "X-Forwarded-Proto": "https",
                "X-Forwarded-For": "203.0.113.50",
            },
        )
        assert spoofed.status_code == 403
        assert spoofed.json()["error_code"] == "HTTPS_REQUIRED"

    # Trusted proxy peer IP ("127.0.0.1") with X-Forwarded-Proto: https succeeds cleanly
    with TestClient(
        app,
        base_url="http://api.example.com",
        client=("127.0.0.1", 50000),
    ) as trusted_client:
        ok = trusted_client.get(
            "/api/v1/auth/me",
            headers={
                "Authorization": "Bearer cust-tok",
                "X-Forwarded-Proto": "https",
                "X-Forwarded-For": "198.51.100.77, 10.10.1.5",
            },
        )
        assert ok.status_code == 200

        # Oversized POST payload blocked cleanly with 413 PAYLOAD_TOO_LARGE
        too_big = trusted_client.post(
            "/api/v1/refunds",
            headers={
                "Authorization": "Bearer cust-tok",
                "X-Forwarded-Proto": "https",
                "Content-Type": "application/json",
            },
            content=b'{"refund_reason":"' + (b"A" * 3000) + b'"}',
        )
        assert too_big.status_code == 413
        assert too_big.json()["error_code"] == "PAYLOAD_TOO_LARGE"

    # Trusted XFF extraction strips right-most trusted proxy hops and ignores untrusted peers
    trusted_nets = parse_trusted_proxy_networks("127.0.0.1,10.10.0.0/16")
    fake_req_untrusted = SimpleNamespace(
        client=SimpleNamespace(host="192.0.2.9"),
        headers={"x-forwarded-for": "8.8.8.8"},
    )
    assert (
        derive_rate_limit_key(fake_req_untrusted, trusted_proxy_networks=trusted_nets)
        == "ip:192.0.2.9"
    )
    fake_req_trusted = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        headers={"x-forwarded-for": "198.51.100.77, 10.10.1.5"},
    )
    assert (
        derive_rate_limit_key(fake_req_trusted, trusted_proxy_networks=trusted_nets)
        == "ip:198.51.100.77"
    )

    with pytest.raises(ValueError, match="TRUSTED_PROXY_IPS"):
        parse_trusted_proxy_networks("*")


def test_dependency_outage_503_and_app_rollback_compatibility(tmp_path):
    """Part H #6, #7, #8, #13: DB/Chroma outage returns 503; Chroma persists cleanly across restart/rollback."""
    class _FakeWF:
        checkpointer = create_memory_checkpointer()

    # Postgres unavailable -> 503 without leaking credentials
    app_db_down = create_app(
        workflow=_FakeWF(),
        db_health_check_fn=lambda _db=None: False,
        chroma_health_check_fn=lambda: (True, 31),
        **_make_oidc_test_app_kwargs(),
    )
    app_db_down.dependency_overrides[get_db] = lambda: MagicMock()
    with TestClient(app_db_down) as c:
        r_ready = c.get("/health/ready")
        assert r_ready.status_code == 503
        assert r_ready.json()["db_ok"] is False
        assert r_ready.json()["status"] == "not_ready"

    # ChromaDB empty/unavailable -> 503 without fabricating compliance
    app_chroma_down = create_app(
        workflow=_FakeWF(),
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (False, 0),
        **_make_oidc_test_app_kwargs(),
    )
    app_chroma_down.dependency_overrides[get_db] = lambda: MagicMock()
    with TestClient(app_chroma_down) as c:
        r_health = c.get("/health")
        assert r_health.status_code == 503
        assert r_health.json()["status"] == "degraded"
        assert r_health.json()["chroma_ok"] is False

    # Persistent ChromaDB + DB survives simulated image restart/rollback cleanly
    chroma_dir = tmp_path / "persisted_chroma"
    rebuild_chroma_policy_store(
        persist_directory=chroma_dir,
        collection_name="rollback_policies",
        rebuild_clean=False,
        use_configured_embeddings=False,
    )
    db_file = tmp_path / "rollback_state.sqlite"
    sqlite_engine = create_engine(f"sqlite:///{db_file}")
    try:
        heads = get_expected_alembic_heads()
        with sqlite_engine.begin() as conn:
            for tbl in (
                "alembic_version",
                "api_rate_limits",
                "audit_logs",
                "customers",
                "evidence_attachments",
                "human_approvals",
                "login_activity_events",
                "notifications",
                "operational_alerts",
                "ops_metric_aggregates",
                "orders",
                "payment_attempts",
                "payment_transactions",
                "reconciliation_cases",
                "refund_requests",
                "webhook_events",
                "workflow_threads",
            ):
                if tbl == "alembic_version":
                    conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
                else:
                    conn.execute(text(f"CREATE TABLE {tbl} (id INTEGER PRIMARY KEY)"))
            conn.execute(
                text("INSERT INTO alembic_version (version_num) VALUES (:h)"),
                {"h": heads[0]},
            )
        sf = sessionmaker(bind=sqlite_engine)

        # Simulate deploy v1 -> deploy v2 -> rollback to v1 preserving persisted store
        for _cycle in ("v1", "v2", "v1_rollback"):
            app_cycle = create_app(
                session_factory=sf,
                persist_directory=str(chroma_dir),
                collection_name="rollback_policies",
                embedding_provider=MockEmbeddingProvider(
                    dimension=settings.RAG_EMBEDDING_DIMENSION
                ),
                verify_schema_on_startup=True,
                workflow=_FakeWF(),
                **_make_oidc_test_app_kwargs(),
            )
            app_cycle.dependency_overrides[get_db] = lambda: MagicMock()
            with TestClient(app_cycle) as client:
                ready = client.get("/health/ready")
                assert ready.status_code == 200
                assert ready.json()["chroma_chunks"] == 31
    finally:
        sqlite_engine.dispose()


def test_nginx_and_compose_prod_hardening_manifests_present_and_sane():
    """Part B & C: Verify reverse-proxy TLS, Dockerfile non-root, and docker-compose.prod hardening artifacts."""
    root = Path(__file__).resolve().parents[2]
    nginx_prod = (root / "deploy" / "nginx" / "nginx.conf").read_text(encoding="utf-8")
    nginx_local = (root / "deploy" / "nginx" / "nginx.local.conf").read_text(encoding="utf-8")
    compose_prod = (root / "docker-compose.prod.yml").read_text(encoding="utf-8")
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")

    assert "return 301 https://" in nginx_prod
    assert "TLSv1.2 TLSv1.3" in nginx_prod
    assert "Strict-Transport-Security" in nginx_prod
    assert "Referrer-Policy" in nginx_prod
    assert "client_max_body_size 8m" in nginx_prod
    assert "X-Forwarded-Proto $scheme" in nginx_prod
    assert "5432" not in nginx_prod
    assert "return 301 https://" in nginx_local

    assert "USER vira" in dockerfile
    assert "STOPSIGNAL SIGTERM" in dockerfile
    assert "read_only: true" in compose_prod
    assert "no-new-privileges:true" in compose_prod
    assert "ports: !reset []" in compose_prod
    assert "REQUIRE_HTTPS_PROXY: \"true\"" in compose_prod
    assert "RATE_LIMIT_ENABLED: \"true\"" in compose_prod
    assert "RATE_LIMIT_BACKEND: postgres" in compose_prod
    assert "WEBHOOK_REQUIRE_TIMESTAMP: \"true\"" in compose_prod
    assert "./deploy/nginx/nginx.conf:/etc/nginx/nginx.conf:ro" in compose_prod
    assert "nginx.local.conf" not in compose_prod
    assert "POSTGRES_PASSWORD=" not in compose_prod
    assert callable(preflight_production.main)


def test_create_app_enforces_full_production_startup_validation_and_hides_secrets(
    monkeypatch, caplog
):
    """Ensure FastAPI create_app() enforces all production startup guards without leaking secrets."""
    pg_secret = "pg_prod_super_secret_987"
    wh_secret = "whsec_prod_super_secret_987"
    gw_secret = "gw_prod_super_secret_987"
    mail_secret = "mail_prod_super_secret_987"
    ls_secret = "ls_prod_super_secret_987"

    valid_env = {
        "APP_ENV": "production",
        "DEBUG": "false",
        "AUTH_MODE": "oidc",
        "OIDC_ISSUER": "https://idp.example.com/",
        "OIDC_AUDIENCE": "vira-api",
        "OIDC_JWKS_URL": "https://idp.example.com/.well-known/jwks.json",
        "OIDC_ROLE_MAP_JSON": '{"cust":"customer"}',
        "TRUSTED_HOSTS": "api.example.com",
        "WORKFLOW_CHECKPOINTER_BACKEND": "postgres",
        "RATE_LIMIT_ENABLED": "true",
        "RATE_LIMIT_BACKEND": "postgres",
        "RATE_LIMIT_REQUESTS_PER_MINUTE": "60",
        "POSTGRES_PASSWORD": pg_secret,
        "REQUIRE_HTTPS_PROXY": "true",
        "WEBHOOK_REQUIRE_TIMESTAMP": "true",
        "VIRA_WEBHOOK_SECRET": wh_secret,
        "VIRA_WEBHOOK_SECRETS": "",
        "PAYMENT_GATEWAY_PROVIDER": "http",
        "PAYMENT_GATEWAY_BASE_URL": "https://payments.example.com/v1",
        "PAYMENT_GATEWAY_API_KEY": gw_secret,
        "EMAIL_PROVIDER": "http",
        "EMAIL_PROVIDER_BASE_URL": "https://mail.example.com/v1",
        "EMAIL_PROVIDER_API_KEY": mail_secret,
        "EMAIL_FROM_ADDRESS": "refunds@example.com",
        "LLM_PROVIDER": "mock",
        "LANGSMITH_TRACING": "false",
        "LANGSMITH_API_KEY": "",
    }
    for k, v in valid_env.items():
        monkeypatch.setenv(k, v)

    common_kwargs = {
        "auto_index_policies": False,
        "embedding_provider": MockEmbeddingProvider(dimension=settings.RAG_EMBEDDING_DIMENSION),
    }

    with caplog.at_level("INFO"):
        prod_app = create_app(**common_kwargs)
        assert prod_app is not None
        assert prod_app.docs_url is None
        assert prod_app.openapi_url is None

    for secret in (pg_secret, wh_secret, gw_secret, mail_secret, ls_secret):
        assert secret not in caplog.text

    failures = [
        ({"DEBUG": "true"}, "DEBUG"),
        ({"WORKFLOW_CHECKPOINTER_BACKEND": "memory"}, "WORKFLOW_CHECKPOINTER_BACKEND"),
        ({"RATE_LIMIT_ENABLED": "false"}, "RATE_LIMIT_ENABLED"),
        ({"RATE_LIMIT_BACKEND": "memory"}, "RATE_LIMIT_BACKEND"),
        ({"RATE_LIMIT_REQUESTS_PER_MINUTE": "0"}, "RATE_LIMIT_REQUESTS_PER_MINUTE"),
        ({"RATE_LIMIT_REQUESTS_PER_MINUTE": "-1"}, "RATE_LIMIT_REQUESTS_PER_MINUTE"),
        ({"POSTGRES_PASSWORD": ""}, "POSTGRES_PASSWORD"),
        ({"POSTGRES_PASSWORD": "placeholder"}, "POSTGRES_PASSWORD"),
        ({"REQUIRE_HTTPS_PROXY": "false"}, "REQUIRE_HTTPS_PROXY"),
        ({"WEBHOOK_REQUIRE_TIMESTAMP": "false"}, "WEBHOOK_REQUIRE_TIMESTAMP"),
        ({"VIRA_WEBHOOK_SECRET": ""}, "Webhook"),
        ({"VIRA_WEBHOOK_SECRET": "placeholder"}, "Webhook"),
        ({"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": ""}, "LANGSMITH_API_KEY"),
        ({"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "placeholder"}, "LANGSMITH_API_KEY"),
    ]
    for overrides, expected_msg in failures:
        for k, v in valid_env.items():
            monkeypatch.setenv(k, v)
        for k, v in overrides.items():
            monkeypatch.setenv(k, v)
        with pytest.raises(ValueError, match=expected_msg) as exc_info:
            create_app(**common_kwargs)
        err_text = str(exc_info.value)
        for secret in (pg_secret, wh_secret, gw_secret, mail_secret, ls_secret):
            assert secret not in err_text

    # Explicit checkpointer_backend='memory' kwarg in production also fails closed
    for k, v in valid_env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match="WORKFLOW_CHECKPOINTER_BACKEND"):
        create_app(checkpointer_backend="memory", **common_kwargs)
