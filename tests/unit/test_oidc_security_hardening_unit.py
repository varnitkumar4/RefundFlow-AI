from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from fastapi.testclient import TestClient
import jwt
from jwt.algorithms import RSAAlgorithm
import pytest

from src.api.app import create_app
from src.api.auth import (
    JWKSProvider,
    OIDCClaimsMapping,
    OIDCJWTAuthenticator,
)
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator, get_db
from src.api.rate_limiter import InMemoryRateLimiter
from src.api.thread_store import WorkflowThreadStore
from src.graph.checkpointer import create_memory_checkpointer


def _generate_rsa_jwk(kid: str) -> tuple[rsa.RSAPrivateKey, dict]:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk_dict = RSAAlgorithm.to_jwk(priv.public_key(), as_dict=True)
    jwk_dict["kid"] = kid
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "RS256"
    return priv, jwk_dict


def _make_jwt(
    priv_key: rsa.RSAPrivateKey,
    *,
    kid: str = "key-1",
    alg: str = "RS256",
    claims: dict | None = None,
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": "user-101",
        "iss": "https://idp.example.com/",
        "aud": "vira-api",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=10)).timestamp()),
        "roles": ["customer_portal"],
        "customer_id": 101,
    }
    if claims:
        payload.update(claims)
    return jwt.encode(payload, priv_key, algorithm=alg, headers={"kid": kid})


def _make_oidc_auth(
    *,
    jwks_fetcher,
    time_fn=None,
    refresh_cooldown_seconds: float = 0.0,
) -> OIDCJWTAuthenticator:
    provider = JWKSProvider(
        jwks_fetcher=jwks_fetcher,
        cache_ttl_seconds=300,
        refresh_cooldown_seconds=refresh_cooldown_seconds,
        time_fn=time_fn,
    )
    mapping = OIDCClaimsMapping(
        role_claim="roles",
        customer_id_claim="customer_id",
        reviewer_id_claim="reviewer_id",
        role_map={
            "customer_portal": "customer",
            "refund_reviewer": "human_reviewer",
            "finance_ops": "finance_reviewer",
        },
    )
    return OIDCJWTAuthenticator(
        issuer="https://idp.example.com/",
        audience="vira-api",
        jwks_provider=provider,
        allowed_algorithms=("RS256", "ES256"),
        claims_mapping=mapping,
        clock_skew_seconds=5,
    )


def test_oidc_jwt_validation_failures_and_key_rotation():
    priv1, jwk1 = _generate_rsa_jwk("key-1")
    priv2, jwk2 = _generate_rsa_jwk("key-2")
    rogue_priv, _ = _generate_rsa_jwk("key-1")

    state = {"keys": [jwk1], "fail": False}

    def _fetcher():
        if state["fail"]:
            raise RuntimeError("JWKS endpoint unreachable")
        return {"keys": list(state["keys"])}

    auth = _make_oidc_auth(jwks_fetcher=_fetcher)

    # 1. Valid signed JWT for customer, human_reviewer, finance_reviewer
    cust_tok = _make_jwt(priv1, kid="key-1")
    caller_c = auth.authenticate(cust_tok)
    assert caller_c.role == "customer"
    assert caller_c.customer_id == 101
    assert caller_c.is_dev_auth is False

    rev_tok = _make_jwt(
        priv1,
        kid="key-1",
        claims={"sub": "rev-sub-1", "roles": ["refund_reviewer"], "reviewer_id": "alice_reviewer"},
    )
    caller_r = auth.authenticate(rev_tok)
    assert caller_r.role == "human_reviewer"
    assert caller_r.reviewer_id == "alice_reviewer"
    assert caller_r.customer_id is None

    fin_tok = _make_jwt(
        priv1,
        kid="key-1",
        claims={"sub": "fin-sub-1", "roles": ["finance_ops"], "reviewer_id": "fin_bob"},
    )
    caller_f = auth.authenticate(fin_tok)
    assert caller_f.role == "finance_reviewer"
    assert caller_f.reviewer_id == "fin_bob"

    # 2. Invalid signature (different RSA key claiming key-1) -> 401
    bad_sig_tok = _make_jwt(rogue_priv, kid="key-1")
    with pytest.raises(HTTPException) as exc:
        auth.authenticate(bad_sig_tok)
    assert exc.value.status_code == 401

    # 3. Expired token -> 401
    now = datetime.now(timezone.utc)
    exp_tok = _make_jwt(priv1, claims={"exp": int((now - timedelta(minutes=5)).timestamp())})
    with pytest.raises(HTTPException) as exc:
        auth.authenticate(exp_tok)
    assert exc.value.status_code == 401

    # 4. Future nbf -> 401
    nbf_tok = _make_jwt(priv1, claims={"nbf": int((now + timedelta(minutes=5)).timestamp())})
    with pytest.raises(HTTPException) as exc:
        auth.authenticate(nbf_tok)
    assert exc.value.status_code == 401

    # 5. Wrong issuer & wrong audience -> 401
    with pytest.raises(HTTPException) as exc:
        auth.authenticate(_make_jwt(priv1, claims={"iss": "https://evil.example.com/"}))
    assert exc.value.status_code == 401

    with pytest.raises(HTTPException) as exc:
        auth.authenticate(_make_jwt(priv1, claims={"aud": "other-service"}))
    assert exc.value.status_code == 401

    # 6. Unsupported / alg=none / HS256 rejected (both token header & config)
    unsigned_tok = jwt.encode(
        {
            "sub": "user-1",
            "iss": "https://idp.example.com/",
            "aud": "vira-api",
            "exp": int((now + timedelta(minutes=5)).timestamp()),
            "roles": ["customer_portal"],
            "customer_id": 101,
        },
        key=None,
        algorithm="none",
    )
    with pytest.raises(HTTPException) as exc:
        auth.authenticate(unsigned_tok)
    assert exc.value.status_code == 401

    hs_tok = jwt.encode(
        {
            "sub": "user-1",
            "iss": "https://idp.example.com/",
            "aud": "vira-api",
            "exp": int((now + timedelta(minutes=5)).timestamp()),
            "roles": ["customer_portal"],
            "customer_id": 101,
        },
        key="shared-secret-key-at-least-32-bytes",
        algorithm="HS256",
    )
    with pytest.raises(HTTPException) as exc:
        auth.authenticate(hs_tok)
    assert exc.value.status_code == 401

    with pytest.raises(ValueError):
        OIDCJWTAuthenticator(
            issuer="https://idp.example.com/",
            audience="vira-api",
            jwks_provider=JWKSProvider(jwks_fetcher=_fetcher),
            allowed_algorithms=("HS256",),
            claims_mapping=OIDCClaimsMapping(role_map={"a": "customer"}),
        )

    # 7. Missing required claims (sub / exp) -> 401; missing customer_id -> 403
    no_sub_tok = jwt.encode(
        {
            "iss": "https://idp.example.com/",
            "aud": "vira-api",
            "exp": int((now + timedelta(minutes=5)).timestamp()),
        },
        priv1,
        algorithm="RS256",
        headers={"kid": "key-1"},
    )
    with pytest.raises(HTTPException) as exc:
        auth.authenticate(no_sub_tok)
    assert exc.value.status_code == 401

    no_cid_tok = _make_jwt(priv1, claims={"customer_id": None})
    with pytest.raises(HTTPException) as exc:
        auth.authenticate(no_cid_tok)
    assert exc.value.status_code == 403

    # 8. Unknown role, conflicting escalation roles, AI reviewer identity -> 403
    with pytest.raises(HTTPException) as exc:
        auth.authenticate(_make_jwt(priv1, claims={"roles": ["admin"]}))
    assert exc.value.status_code == 403

    with pytest.raises(HTTPException) as exc:
        auth.authenticate(_make_jwt(priv1, claims={"roles": ["customer_portal", "refund_reviewer"]}))
    assert exc.value.status_code == 403

    with pytest.raises(HTTPException) as exc:
        auth.authenticate(
            _make_jwt(
                priv1,
                claims={"roles": ["refund_reviewer"], "reviewer_id": "ai_auto_approver"},
            )
        )
    assert exc.value.status_code == 403

    # 9. JWKS key rotation: key-2 added to JWKS, unknown kid triggers refresh and succeeds
    state["keys"] = [jwk2]
    rotated_tok = _make_jwt(priv2, kid="key-2")
    caller_rot = auth.authenticate(rotated_tok)
    assert caller_rot.customer_id == 101

    # 10. JWKS unavailable on refresh -> fails closed with 503 (never falls back to Dev)
    state["fail"] = True
    unavail_auth = _make_oidc_auth(jwks_fetcher=_fetcher)
    with pytest.raises(HTTPException) as exc:
        unavail_auth.authenticate(rotated_tok)
    assert exc.value.status_code == 503


def test_production_hardening_guards_docs_cors_trusted_hosts_and_dev_mode_block(monkeypatch):
    # Wildcard CORS rejected
    with pytest.raises(ValueError):
        create_app(
            workflow=MagicMock(),
            auto_index_policies=False,
            authenticator=DevTokenAuthenticator({}),
            cors_allowed_origins=["*"],
            checkpointer_backend="memory",
        )

    # Production mode blocks AUTH_MODE=dev & blocks unconfigured/wildcard TrustedHost
    with pytest.raises(ValueError):
        create_app(
            app_env="production",
            auth_mode="dev",
            trusted_hosts=["api.refundflow.local"],
            auto_index_policies=False,
            checkpointer_backend="memory",
        )

    with pytest.raises(ValueError):
        create_app(
            app_env="production",
            auth_mode="oidc",
            trusted_hosts=["*"],
            auto_index_policies=False,
            checkpointer_backend="memory",
        )

    # OIDC mode missing config fails closed
    monkeypatch.delenv("OIDC_ISSUER", raising=False)
    monkeypatch.delenv("OIDC_AUDIENCE", raising=False)
    monkeypatch.delenv("OIDC_JWKS_URL", raising=False)
    monkeypatch.delenv("OIDC_ROLE_MAP_JSON", raising=False)
    with pytest.raises(ValueError):
        create_app(
            auth_mode="oidc",
            auto_index_policies=False,
            checkpointer_backend="memory",
        )

    # Production/OIDC disables Swagger/OpenAPI docs, enforces TrustedHost + CORS + RateLimit
    priv1, jwk1 = _generate_rsa_jwk("key-1")
    oidc_auth = _make_oidc_auth(jwks_fetcher=lambda: {"keys": [jwk1]})

    class _FakeWF:
        checkpointer = create_memory_checkpointer()

    app = create_app(
        workflow=_FakeWF(),
        app_env="production",
        auth_mode="oidc",
        authenticator=oidc_auth,
        trusted_hosts=["api.example.com"],
        cors_allowed_origins=["https://portal.example.com"],
        rate_limiter=InMemoryRateLimiter(limit_per_minute=2),
        thread_store=WorkflowThreadStore(),
        auto_index_policies=False,
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 10),
        checkpointer_backend="memory",
    )
    app.dependency_overrides[get_db] = lambda: MagicMock()

    with TestClient(app, base_url="http://api.example.com") as client:
        # Docs & OpenAPI disabled
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404

        # CORS preflight only allows configured origin
        r_cors = client.options(
            "/api/v1/auth/me",
            headers={
                "Origin": "https://portal.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert r_cors.headers.get("access-control-allow-origin") == "https://portal.example.com"

        # Rate limiter allows 2 calls and rejects 3rd with 429
        tok = _make_jwt(priv1, kid="key-1")
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok}"}).status_code == 200
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok}"}).status_code == 200
        r_429 = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok}"})
        assert r_429.status_code == 429
        assert r_429.json()["error_code"] == "RATE_LIMIT_EXCEEDED"
        assert "retry-after" in r_429.headers

    # Untrusted Host header rejected cleanly (400)
    with TestClient(app, base_url="http://evil.invalid") as bad_host_client:
        assert bad_host_client.get("/health").status_code == 400


def test_webhook_secret_rotation_and_timestamp_replay_protection(monkeypatch):
    monkeypatch.setattr(
        "src.api.routes.refunds.verify_order",
        lambda _db, order_id, customer_id=None: SimpleNamespace(
            is_verified=True, failure_code=None, message="OK"
        ),
    )

    class _FakeWF:
        checkpointer = create_memory_checkpointer()

    app = create_app(
        workflow=_FakeWF(),
        auto_index_policies=False,
        webhook_secrets=["old-secret-v1", "new-secret-v2"],
        webhook_replay_window_seconds=60,
        webhook_require_timestamp=True,
        thread_store=WorkflowThreadStore(),
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 10),
        checkpointer_backend="memory",
    )
    app.dependency_overrides[get_db] = lambda: MagicMock()
    seen_keys: dict[str, int] = {}

    def _fake_run(req, **_kw):
        key = req.idempotency_key
        is_replay = key in seen_keys
        rid = seen_keys.setdefault(key, 500 + len(seen_keys) + 1)
        return SimpleNamespace(
            refund_id=rid,
            order_id=req.order_id,
            refund_status="pending_approval",
            workflow_status="idempotent_replay" if is_replay else "awaiting_human_approval",
            routing_decision="idempotent_replay" if is_replay else "human_review",
            interrupted=not is_replay,
            missing_information=[],
            status_message="Webhook accepted.",
        )

    app.state.run_workflow_fn = _fake_run

    def _body_for(idem_key: str) -> bytes:
        return json.dumps(
            {
                "customer_id": 10,
                "order_id": 20,
                "transaction_id": 30,
                "refund_amount": "25.00",
                "refund_reason": "Damaged item received",
                "idempotency_key": idem_key,
            }
        ).encode("utf-8")

    raw_body = _body_for("wh-rot-1")
    raw_body_2 = _body_for("wh-rot-2")

    def _ts_sig(secret: str, ts: int, body: bytes) -> str:
        msg = f"{ts}.".encode("utf-8") + body
        return "sha256=" + hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()

    now_ts = int(datetime.now(timezone.utc).timestamp())

    with TestClient(app) as client:
        # Missing timestamp rejected when webhook_require_timestamp=True
        legacy_sig = "sha256=" + hmac.new(b"new-secret-v2", raw_body, hashlib.sha256).hexdigest()
        assert (
            client.post(
                "/api/v1/webhooks/refunds",
                content=raw_body,
                headers={"X-Webhook-Signature": legacy_sig},
            ).status_code
            == 401
        )

        # Expired timestamp outside replay window rejected (401)
        stale_ts = now_ts - 600
        assert (
            client.post(
                "/api/v1/webhooks/refunds",
                content=raw_body,
                headers={
                    "X-Webhook-Timestamp": str(stale_ts),
                    "X-Webhook-Signature": _ts_sig("new-secret-v2", stale_ts, raw_body),
                },
            ).status_code
            == 401
        )

        # Both old and new rotated secrets succeed cleanly within replay window
        assert (
            client.post(
                "/api/v1/webhooks/refunds",
                content=raw_body,
                headers={
                    "X-Webhook-Timestamp": str(now_ts),
                    "X-Webhook-Signature": _ts_sig("old-secret-v1", now_ts, raw_body),
                },
            ).status_code
            == 202
        )
        # Replaying wh-rot-1 with rotated secret returns 200 idempotent replay
        assert (
            client.post(
                "/api/v1/webhooks/refunds",
                content=raw_body,
                headers={
                    "X-Webhook-Timestamp": str(now_ts),
                    "X-Webhook-Signature": _ts_sig("new-secret-v2", now_ts, raw_body),
                },
            ).status_code
            == 200
        )
        # New event with new rotated secret succeeds (202)
        assert (
            client.post(
                "/api/v1/webhooks/refunds",
                content=raw_body_2,
                headers={
                    "X-Webhook-Timestamp": str(now_ts),
                    "X-Webhook-Signature": _ts_sig("new-secret-v2", now_ts, raw_body_2),
                },
            ).status_code
            == 202
        )


def test_oidc_jwks_https_enforcement_and_settings_fail_closed_validation(monkeypatch):
    from pydantic import ValidationError

    from src.config.settings import Settings

    base_prod_kwargs = dict(
        GROQ_API_KEY="placeholder",
        POSTGRES_DB="refundflow",
        POSTGRES_USER="refundflow_user",
        POSTGRES_PASSWORD="pw",
        APP_ENV="production",
        AUTH_MODE="oidc",
        OIDC_ISSUER="https://idp.example.com/",
        OIDC_AUDIENCE="vira-api",
        OIDC_JWKS_URL="https://idp.example.com/.well-known/jwks.json",
        OIDC_ROLE_MAP_JSON='{"cust":"customer"}',
        TRUSTED_HOSTS="api.example.com",
    )

    # Valid production HTTPS configuration succeeds
    ok_prod = Settings(**base_prod_kwargs)
    assert ok_prod.OIDC_JWKS_URL == "https://idp.example.com/.well-known/jwks.json"

    # Production rejects BOTH remote HTTP and localhost HTTP JWKS URLs via Settings
    for bad_url in (
        "http://idp.example.com/.well-known/jwks.json",
        "http://localhost:8080/.well-known/jwks.json",
        "http://127.0.0.1:8080/.well-known/jwks.json",
        "ftp://idp.example.com/jwks.json",
    ):
        with pytest.raises(ValidationError):
            Settings(**(base_prod_kwargs | {"OIDC_JWKS_URL": bad_url}))

    # Development/test permits localhost HTTP JWKS, but STILL rejects remote plain HTTP JWKS
    ok_dev_local = Settings(
        **(
            base_prod_kwargs
            | {
                "APP_ENV": "development",
                "OIDC_JWKS_URL": "http://127.0.0.1:8080/.well-known/jwks.json",
            }
        )
    )
    assert ok_dev_local.OIDC_JWKS_URL.startswith("http://127.0.0.1")

    ok_test_local = Settings(
        **(
            base_prod_kwargs
            | {
                "APP_ENV": "test",
                "OIDC_JWKS_URL": "http://localhost:9000/.well-known/jwks.json",
            }
        )
    )
    assert ok_test_local.OIDC_JWKS_URL.startswith("http://localhost")

    with pytest.raises(ValidationError):
        Settings(
            **(
                base_prod_kwargs
                | {
                    "APP_ENV": "development",
                    "OIDC_JWKS_URL": "http://remote-idp.example.com/.well-known/jwks.json",
                }
            )
        )

    # Fail-closed checks on issuer, audience, algorithms, and JWKS timeout in Settings & JWKSProvider
    for override in (
        {"OIDC_ISSUER": "   "},
        {"OIDC_ISSUER": "http://idp.example.com/"},
        {"OIDC_AUDIENCE": ""},
        {"OIDC_AUDIENCE": "*"},
        {"OIDC_ALGORITHMS": ""},
        {"OIDC_ALGORITHMS": "RS256,HS256"},
        {"OIDC_ALGORITHMS": "none"},
        {"OIDC_JWKS_TIMEOUT_SECONDS": 0},
        {"OIDC_JWKS_TIMEOUT_SECONDS": -2.0},
        {"OIDC_JWKS_TIMEOUT_SECONDS": 120.0},
        {"OIDC_JWKS_CACHE_TTL_SECONDS": 0},
        {"OIDC_CLOCK_SKEW_SECONDS": -1},
    ):
        with pytest.raises(ValidationError):
            Settings(**(base_prod_kwargs | override))

    # create_app rejects HTTP JWKS URLs in production and remote HTTP in development cleanly at startup
    monkeypatch.setenv("OIDC_ISSUER", "https://idp.example.com/")
    monkeypatch.setenv("OIDC_AUDIENCE", "vira-api")
    monkeypatch.setenv("OIDC_ROLE_MAP_JSON", '{"cust":"customer"}')
    monkeypatch.setenv("TRUSTED_HOSTS", "api.example.com")

    for prod_bad_url in (
        "http://idp.example.com/.well-known/jwks.json",
        "http://localhost:8080/.well-known/jwks.json",
    ):
        monkeypatch.setenv("OIDC_JWKS_URL", prod_bad_url)
        with pytest.raises(ValueError, match="https://"):
            create_app(
                app_env="production",
                auth_mode="oidc",
                auto_index_policies=False,
                checkpointer_backend="memory",
            )

    monkeypatch.setenv("OIDC_JWKS_URL", "http://idp.example.com/.well-known/jwks.json")
    with pytest.raises(ValueError, match="https://"):
        create_app(
            app_env="development",
            auth_mode="oidc",
            auto_index_policies=False,
            checkpointer_backend="memory",
        )

    # Empty or invalid env OIDC_ALGORITHMS / timeout fail closed instead of falling back to defaults
    monkeypatch.setenv("OIDC_JWKS_URL", "https://idp.example.com/.well-known/jwks.json")
    monkeypatch.setenv("OIDC_ALGORITHMS", "")
    with pytest.raises(ValueError, match="algorithm"):
        create_app(
            app_env="production",
            auth_mode="oidc",
            auto_index_policies=False,
            checkpointer_backend="memory",
        )

    monkeypatch.setenv("OIDC_ALGORITHMS", "RS256")
    monkeypatch.setenv("OIDC_JWKS_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValueError, match="OIDC_JWKS_TIMEOUT_SECONDS"):
        create_app(
            app_env="production",
            auth_mode="oidc",
            auto_index_policies=False,
            checkpointer_backend="memory",
        )

    # Localhost HTTP JWKS allowed in development & test create_app
    monkeypatch.setenv("OIDC_JWKS_TIMEOUT_SECONDS", "5.0")
    monkeypatch.setenv("OIDC_JWKS_URL", "http://127.0.0.1:8899/.well-known/jwks.json")
    dev_app = create_app(
        app_env="development",
        auth_mode="oidc",
        auto_index_policies=False,
        checkpointer_backend="memory",
    )
    assert dev_app is not None
    test_app = create_app(
        app_env="test",
        auth_mode="oidc",
        auto_index_policies=False,
        checkpointer_backend="memory",
    )
    assert test_app is not None

    # Direct JWKSProvider requires allow_localhost_http=True for localhost HTTP
    with pytest.raises(ValueError):
        JWKSProvider(jwks_url="http://127.0.0.1:8080/jwks.json")
    assert JWKSProvider(jwks_url="http://127.0.0.1:8080/jwks.json", allow_localhost_http=True)
    with pytest.raises(ValueError):
        JWKSProvider(jwks_url="https://idp.example.com/jwks.json", timeout_seconds=-1.0)


def test_oidc_jit_claim_extraction_auth0_dotless_namespace_and_fail_closed_checks():
    priv1, jwk1 = _generate_rsa_jwk("key-auth0-1")
    provider = JWKSProvider(jwks_fetcher=lambda: {"keys": [jwk1]}, cache_ttl_seconds=300)
    mapping = OIDCClaimsMapping(
        role_claim="https://refundflow-ai/roles",
        customer_id_claim="customer_id",
        reviewer_id_claim="reviewer_id",
        email_claim="https://refundflow-ai/email,email",
        email_verified_claim="https://refundflow-ai/email_verified,email_verified",
        name_claim="https://refundflow-ai/name,name",
        role_map={"customer": "customer"},
    )
    auth = OIDCJWTAuthenticator(
        issuer="https://tenant.auth0.com/",
        audience="https://api.refundflow-ai",
        jwks_provider=provider,
        allowed_algorithms=("RS256",),
        claims_mapping=mapping,
        allow_jit_customer_onboarding=True,
    )

    now = datetime.now(timezone.utc)
    base = {
        "sub": "auth0|new-user-1",
        "iss": "https://tenant.auth0.com/",
        "aud": "https://api.refundflow-ai",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=10)).timestamp()),
        "https://refundflow-ai/roles": ["customer"],
        "https://refundflow-ai/email": "New.User@Example.com",
        "https://refundflow-ai/email_verified": True,
        "https://refundflow-ai/name": "New User",
    }
    tok = jwt.encode(base, priv1, algorithm="RS256", headers={"kid": "key-auth0-1"})
    caller = auth.authenticate(tok)
    assert caller.caller_id == "auth0|new-user-1"
    assert caller.role == "customer"
    assert caller.customer_id is None
    assert caller.oidc_email == "new.user@example.com"
    assert caller.oidc_email_verified is True
    assert caller.oidc_name == "New User"

    # Reject email_verified=False, string "true", mixed reviewer_id, and unmapped privileged roles
    for bad_claims in (
        {"https://refundflow-ai/email_verified": False},
        {"https://refundflow-ai/email_verified": "true"},
        {"reviewer_id": "alice_rev"},
        {"https://refundflow-ai/roles": ["admin"]},
        {"https://refundflow-ai/roles": ["human_reviewer"]},
    ):
        bad_payload = {**base, **bad_claims}
        bad_tok = jwt.encode(bad_payload, priv1, algorithm="RS256", headers={"kid": "key-auth0-1"})
        with pytest.raises(HTTPException) as exc:
            auth.authenticate(bad_tok)
        assert exc.value.status_code == 403


def test_oidc_multi_role_privileged_accounts_and_strict_customer_separation():
    priv1, jwk1 = _generate_rsa_jwk("multi-role-k1")
    provider = JWKSProvider(jwks_fetcher=lambda: {"keys": [jwk1]}, cache_ttl_seconds=300)
    mapping = OIDCClaimsMapping(
        role_claim="https://refundflow-ai/roles",
        customer_id_claim="customer_id",
        reviewer_id_claim="https://refundflow-ai/reviewer_id,reviewer_id",
        email_claim="https://refundflow-ai/email,email",
        email_verified_claim="https://refundflow-ai/email_verified,email_verified",
        name_claim="https://refundflow-ai/name,name",
        role_map={
            "customer": "customer",
            "human_reviewer": "human_reviewer",
            "finance_reviewer": "finance_reviewer",
            "admin": "admin",
        },
    )
    auth = OIDCJWTAuthenticator(
        issuer="https://tenant.auth0.com/",
        audience="https://api.refundflow-ai",
        jwks_provider=provider,
        allowed_algorithms=("RS256",),
        claims_mapping=mapping,
        allow_jit_customer_onboarding=True,
    )
    now = datetime.now(timezone.utc)

    def _sign(claims: dict) -> str:
        payload = {
            "sub": "auth0|staff-1",
            "iss": "https://tenant.auth0.com/",
            "aud": "https://api.refundflow-ai",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
            **claims,
        }
        return jwt.encode(payload, priv1, algorithm="RS256", headers={"kid": "multi-role-k1"})

    # 1. Valid multi-role admin + human_reviewer (regardless of claim array ordering)
    for role_order in (["admin", "human_reviewer"], ["human_reviewer", "admin"]):
        caller = auth.authenticate(
            _sign(
                {
                    "https://refundflow-ai/roles": role_order,
                    "https://refundflow-ai/reviewer_id": "varnit_reviewer",
                    "https://refundflow-ai/email": "Varnit@Example.com",
                    "https://refundflow-ai/email_verified": True,
                    "https://refundflow-ai/name": "Varnit Admin",
                }
            )
        )
        assert caller.role == "admin"
        assert caller.roles == ("admin", "human_reviewer")
        assert caller.has_role("admin") is True
        assert caller.has_role("human_reviewer") is True
        assert caller.has_role("finance_reviewer") is False
        assert caller.has_role("customer") is False
        assert caller.reviewer_id == "varnit_reviewer"
        assert caller.customer_id is None
        assert caller.oidc_email == "varnit@example.com"

    # 2. Valid multi-role admin + finance_reviewer and reviewer + finance
    fin_admin = auth.authenticate(
        _sign(
            {
                "https://refundflow-ai/roles": ["finance_reviewer", "admin"],
                "https://refundflow-ai/reviewer_id": "fin_varnit",
            }
        )
    )
    assert fin_admin.roles == ("admin", "finance_reviewer")
    assert fin_admin.reviewer_id == "fin_varnit"

    # 3. Single roles remain intact
    cust = auth.authenticate(
        _sign(
            {
                "sub": "auth0|pub-cust",
                "https://refundflow-ai/roles": ["customer"],
                "https://refundflow-ai/email": "pub@example.com",
                "https://refundflow-ai/email_verified": True,
            }
        )
    )
    assert cust.role == "customer"
    assert cust.roles == ("customer",)
    assert cust.reviewer_id is None

    # 4. Customer cannot coexist with any privileged role
    for mixed_roles in (
        ["customer", "admin"],
        ["customer", "human_reviewer"],
        ["customer", "finance_reviewer"],
        ["customer", "admin", "human_reviewer"],
    ):
        with pytest.raises(HTTPException) as exc_mix:
            auth.authenticate(
                _sign(
                    {
                        "https://refundflow-ai/roles": mixed_roles,
                        "https://refundflow-ai/reviewer_id": "varnit_reviewer",
                    }
                )
            )
        assert exc_mix.value.status_code == 403

    # 5. Missing reviewer_id, AI reviewer_id, or customer_id alongside admin+human_reviewer fails closed
    for invalid_claims in (
        {"https://refundflow-ai/roles": ["admin", "human_reviewer"]},
        {
            "https://refundflow-ai/roles": ["admin", "human_reviewer"],
            "https://refundflow-ai/reviewer_id": "ai_auto_reviewer",
        },
        {
            "https://refundflow-ai/roles": ["admin", "human_reviewer"],
            "https://refundflow-ai/reviewer_id": "varnit_reviewer",
            "customer_id": 15,
        },
        {
            "https://refundflow-ai/roles": ["admin"],
            "https://refundflow-ai/reviewer_id": "varnit_reviewer",
        },
    ):
        with pytest.raises(HTTPException) as exc_inv:
            auth.authenticate(_sign(invalid_claims))
        assert exc_inv.value.status_code == 403
