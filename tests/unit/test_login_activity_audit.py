"""Unit and FastAPI integration tests for immutable Login Activity auditing and Admin RBAC."""

from datetime import datetime, timedelta, timezone
import json

from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
import jwt
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.app import create_app
from src.api.auth import (
    AuthenticatedCaller,
    DevTokenAuthenticator,
    JWKSProvider,
    OIDCClaimsMapping,
    OIDCJWTAuthenticator,
)
from src.database.crud.login_activity import (
    create_login_activity_event,
    get_login_activity_summary,
    list_login_activity_events,
)
from src.database.models import Base, LoginActivityEvent
from src.services.privacy_retention import (
    RetentionPolicyConfig,
    anonymize_customer_pii,
)


def _make_sqlite_session_factory():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    sf = sessionmaker(bind=engine)
    return engine, sf


def _generate_rsa_keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    public_jwk["kid"] = "login-audit-key-1"
    public_jwk["use"] = "sig"
    public_jwk["alg"] = "RS256"
    return private_key, {"keys": [public_jwk]}


def _sign_jwt(private_key, claims: dict, *, kid: str = "login-audit-key-1") -> str:
    return jwt.encode(claims, private_key, algorithm="RS256", headers={"kid": kid})


def test_login_activity_crud_filtering_pagination_and_redaction():
    engine, sf = _make_sqlite_session_factory()
    db = sf()
    try:
        base_ts = datetime(2026, 12, 27, 10, 0, 0, tzinfo=timezone.utc)
        create_login_activity_event(
            db,
            event_type="login_success",
            outcome="success",
            caller_id="google-oauth2|100",
            customer_id=None,
            email="Alice.Customer@Example.com",
            display_name="Alice Customer",
            role="customer",
            auth_provider="google",
            request_id="req-100",
            occurred_at=base_ts - timedelta(hours=2),
        )
        create_login_activity_event(
            db,
            event_type="login_failure",
            outcome="failure",
            caller_id=None,
            email=None,
            role="unknown",
            auth_provider="oidc",
            failure_reason="Authorization: Bearer super_secret_jwt_123 password=mysecret!",
            request_id="req-101",
            occurred_at=base_ts - timedelta(hours=1),
        )
        create_login_activity_event(
            db,
            event_type="token_refresh",
            outcome="success",
            caller_id="google-oauth2|100",
            email="alice.customer@example.com",
            display_name="Alice Customer",
            role="customer",
            auth_provider="google",
            request_id="req-102",
            occurred_at=base_ts - timedelta(minutes=30),
        )
        create_login_activity_event(
            db,
            event_type="logout",
            outcome="success",
            caller_id="auth0|admin1",
            email="admin@example.com",
            display_name="Ops Admin",
            role="admin",
            auth_provider="auth0",
            request_id="req-103",
            occurred_at=base_ts - timedelta(minutes=10),
        )
        create_login_activity_event(
            db,
            event_type="session_expired",
            outcome="failure",
            caller_id="auth0|rev1",
            reviewer_id="rev_bob",
            email="bob.reviewer@example.com",
            display_name="Bob Reviewer",
            role="human_reviewer",
            auth_provider="auth0",
            failure_reason="access_token_expired",
            request_id="req-104",
            occurred_at=base_ts - timedelta(days=3),
        )

        # Redaction verified
        rows_fail, total_fail = list_login_activity_events(db, outcome="failure")
        assert total_fail == 2
        fail_row = next(r for r in rows_fail if r.event_type == "login_failure")
        assert "super_secret_jwt_123" not in (fail_row.failure_reason or "")
        assert "mysecret!" not in (fail_row.failure_reason or "")
        assert "[REDACTED]" in (fail_row.failure_reason or "")

        # Pagination + newest-first order
        page1, total_all = list_login_activity_events(db, limit=2, offset=0)
        page2, _ = list_login_activity_events(db, limit=2, offset=2)
        assert total_all == 5
        assert [r.request_id for r in page1] == ["req-103", "req-102"]
        assert [r.request_id for r in page2] == ["req-101", "req-100"]

        # Filtering by email substring, role, event_type, date range
        by_email, cnt_email = list_login_activity_events(db, email="alice.customer")
        assert cnt_email == 2
        assert all(r.email == "alice.customer@example.com" for r in by_email)

        by_date, cnt_date = list_login_activity_events(
            db,
            start_date=base_ts - timedelta(hours=3),
            end_date=base_ts,
        )
        assert cnt_date == 4
        assert all(r.event_type != "session_expired" for r in by_date)

        summary = get_login_activity_summary(db, now_utc=base_ts)
        assert summary["total_successful_logins"] == 1
        assert summary["total_failed_logins"] == 1
        assert summary["total_logouts"] == 1
        assert summary["total_session_expiries"] == 1
        assert summary["total_token_refreshes"] == 1
        assert summary["recent_active_users_24h"] == 1

        with pytest.raises(ValueError, match="start_date"):
            list_login_activity_events(db, start_date=base_ts, end_date=base_ts - timedelta(hours=1))
        with pytest.raises(ValueError):
            create_login_activity_event(db, event_type="bogus", outcome="success")
    finally:
        db.close()
        engine.dispose()


def test_oidc_login_activity_lifecycle_rbac_and_antiforgery():
    engine, sf = _make_sqlite_session_factory()
    priv_key, jwks_payload = _generate_rsa_keypair()
    issuer = "https://idp.example.com/"
    audience = "vira-api"

    oidc_auth = OIDCJWTAuthenticator(
        issuer=issuer,
        audience=audience,
        jwks_provider=JWKSProvider(jwks_fetcher=lambda: jwks_payload),
        claims_mapping=OIDCClaimsMapping(
            role_claim="https://refundflow-ai/roles",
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
        ),
        allow_jit_customer_onboarding=True,
    )

    app = create_app(
        session_factory=sf,
        workflow=object(),
        auto_index_policies=False,
        auth_mode="oidc",
        authenticator=oidc_auth,
        ops_authorizer=lambda cid: cid == "auth0|ops_admin",
        reviewer_authorizer=lambda rid: rid == "rev_alice",
        finance_authorizer=lambda rid: rid == "fin_bob",
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 12),
    )

    now_dt = datetime.now(timezone.utc)

    def _claims(sub: str, role: str, *, exp_delta_s: int = 600, extra: dict | None = None) -> dict:
        data = {
            "iss": issuer,
            "aud": audience,
            "sub": sub,
            "exp": int((now_dt + timedelta(seconds=exp_delta_s)).timestamp()),
            "https://refundflow-ai/roles": [role],
        }
        if extra:
            data.update(extra)
        return data

    tok_customer = _sign_jwt(
        priv_key,
        _claims(
            "google-oauth2|cust_live_1",
            "customer",
            extra={
                "https://refundflow-ai/email": "jane.doe@example.com",
                "https://refundflow-ai/email_verified": True,
                "https://refundflow-ai/name": "Jane Doe",
            },
        ),
    )
    tok_customer_refresh = _sign_jwt(
        priv_key,
        _claims(
            "google-oauth2|cust_live_1",
            "customer",
            extra={
                "https://refundflow-ai/email": "jane.doe@example.com",
                "https://refundflow-ai/email_verified": True,
                "https://refundflow-ai/name": "Jane Doe",
            },
        ),
    )
    tok_customer_expired = _sign_jwt(
        priv_key,
        _claims(
            "google-oauth2|cust_live_1",
            "customer",
            exp_delta_s=-300,
            extra={
                "https://refundflow-ai/email": "jane.doe@example.com",
                "https://refundflow-ai/email_verified": True,
                "https://refundflow-ai/name": "Jane Doe",
            },
        ),
    )
    tok_unverified = _sign_jwt(
        priv_key,
        _claims(
            "auth0|unverified1",
            "customer",
            extra={
                "https://refundflow-ai/email": "unverified@example.com",
                "https://refundflow-ai/email_verified": False,
                "https://refundflow-ai/name": "Unverified",
            },
        ),
    )
    tok_reviewer = _sign_jwt(
        priv_key,
        _claims(
            "auth0|rev_1",
            "human_reviewer",
            extra={
                "https://refundflow-ai/reviewer_id": "rev_alice",
                "https://refundflow-ai/email": "alice.rev@example.com",
                "https://refundflow-ai/email_verified": True,
                "https://refundflow-ai/name": "Alice Reviewer",
            },
        ),
    )
    tok_finance = _sign_jwt(
        priv_key,
        _claims(
            "auth0|fin_1",
            "finance_reviewer",
            extra={
                "https://refundflow-ai/reviewer_id": "fin_bob",
                "https://refundflow-ai/email": "bob.fin@example.com",
                "https://refundflow-ai/email_verified": True,
                "https://refundflow-ai/name": "Bob Finance",
            },
        ),
    )
    tok_unlisted_admin = _sign_jwt(
        priv_key,
        _claims(
            "auth0|admin_not_allowlisted",
            "admin",
            extra={"email": "rogue_admin@example.com", "email_verified": True},
        ),
    )
    tok_admin = _sign_jwt(
        priv_key,
        _claims(
            "auth0|ops_admin",
            "admin",
            extra={
                "https://refundflow-ai/email": "ops@example.com",
                "https://refundflow-ai/email_verified": True,
                "https://refundflow-ai/name": "Ops Admin",
            },
        ),
    )
    forged_jwt = jwt.encode(
        {
            "iss": issuer,
            "aud": audience,
            "sub": "auth0|ops_admin",
            "exp": int((now_dt + timedelta(seconds=600)).timestamp()),
            "https://refundflow-ai/roles": ["admin"],
            "https://refundflow-ai/email": "spoofed@example.com",
        },
        "wrong-signing-key-hmac-or-rogue-rsa!",
        algorithm="HS256",
    )

    try:
        with TestClient(app) as tc:
            # 1. Customer login, reload verify (must NOT duplicate login_success), refresh, logout
            r_login = tc.get(
                "/api/v1/auth/me",
                params={"auth_action": "login"},
                headers={"Authorization": f"Bearer {tok_customer}", "X-Request-ID": "req-cust-login"},
            )
            assert r_login.status_code == 200
            cid = r_login.json()["customer_id"]
            assert cid > 0

            r_verify = tc.get(
                "/api/v1/auth/me",
                params={"auth_action": "verify"},
                headers={"Authorization": f"Bearer {tok_customer}"},
            )
            assert r_verify.status_code == 200

            r_refresh = tc.get(
                "/api/v1/auth/me",
                params={"auth_action": "refresh"},
                headers={"Authorization": f"Bearer {tok_customer_refresh}"},
            )
            assert r_refresh.status_code == 200

            r_logout = tc.post(
                "/api/v1/auth/logout",
                params={"reason": "logout"},
                headers={"Authorization": f"Bearer {tok_customer}"},
            )
            assert r_logout.status_code == 200
            assert r_logout.json()["event_type"] == "logout"

            # 2. Expired signature-valid token -> session_expired attributed to verified user
            r_exp = tc.get(
                "/api/v1/auth/me",
                params={"auth_action": "verify"},
                headers={"Authorization": f"Bearer {tok_customer_expired}"},
            )
            assert r_exp.status_code == 401

            # 3. Failed logins: unverified email + forged untrusted JWT + missing header
            assert (
                tc.get(
                    "/api/v1/auth/me",
                    params={"auth_action": "login"},
                    headers={"Authorization": f"Bearer {tok_unverified}"},
                ).status_code
                == 403
            )
            assert (
                tc.get(
                    "/api/v1/auth/me",
                    params={"auth_action": "login"},
                    headers={"Authorization": f"Bearer {forged_jwt}"},
                ).status_code
                == 401
            )
            assert tc.get("/api/v1/auth/me").status_code == 401

            # Unauthenticated logout endpoint cannot forge logout/expiry events
            assert tc.post("/api/v1/auth/logout", params={"reason": "logout"}).status_code == 401

            # 4. Strict RBAC on /api/v1/ops/login-activity
            assert tc.get("/api/v1/ops/login-activity").status_code == 401
            assert (
                tc.get(
                    "/api/v1/ops/login-activity",
                    headers={"Authorization": f"Bearer {tok_customer}"},
                ).status_code
                == 403
            )
            assert (
                tc.get(
                    "/api/v1/ops/login-activity",
                    headers={"Authorization": f"Bearer {tok_reviewer}"},
                ).status_code
                == 403
            )
            assert (
                tc.get(
                    "/api/v1/ops/login-activity",
                    headers={"Authorization": f"Bearer {tok_finance}"},
                ).status_code
                == 403
            )
            assert (
                tc.get(
                    "/api/v1/ops/login-activity",
                    headers={"Authorization": f"Bearer {tok_unlisted_admin}"},
                ).status_code
                == 403
            )
            # Audit records cannot be mutated or deleted via HTTP
            assert (
                tc.delete(
                    "/api/v1/ops/login-activity",
                    headers={"Authorization": f"Bearer {tok_admin}"},
                ).status_code
                == 405
            )

            # 5. Authorized Admin query returns verified records, KPIs, and zero secrets/forged claims
            r_adm = tc.get(
                "/api/v1/ops/login-activity",
                headers={"Authorization": f"Bearer {tok_admin}"},
            )
            assert r_adm.status_code == 200
            body = r_adm.json()
            raw_text = r_adm.text
            for tok in (
                tok_customer,
                tok_customer_refresh,
                tok_admin,
                forged_jwt,
                "wrong-signing-key",
            ):
                assert tok not in raw_text

            summary = body["summary"]
            assert summary["total_successful_logins"] == 1
            assert summary["total_token_refreshes"] == 1
            assert summary["total_logouts"] == 1
            assert summary["total_session_expiries"] == 1
            assert summary["total_failed_logins"] == 3
            assert summary["recent_active_users_24h"] == 1

            # Ensure forged HS256 JWT did NOT attribute spoofed email/caller_id in audit log!
            assert all(it.get("email") != "spoofed@example.com" for it in body["items"])

            cust_login_row = next(
                it for it in body["items"] if it["event_type"] == "login_success"
            )
            assert cust_login_row["caller_id"] == "google-oauth2|cust_live_1"
            assert cust_login_row["customer_id"] == cid
            assert cust_login_row["email"] == "jane.doe@example.com"
            assert cust_login_row["display_name"] == "Jane Doe"
            assert cust_login_row["role"] == "customer"
            assert cust_login_row["auth_provider"] == "google"
            assert cust_login_row["request_id"] == "req-cust-login"

            # Pagination & filters work cleanly via API
            r_filt = tc.get(
                "/api/v1/ops/login-activity",
                params={"email": "jane.doe", "outcome": "success", "limit": 2, "offset": 0},
                headers={"Authorization": f"Bearer {tok_admin}"},
            )
            assert r_filt.status_code == 200
            filt_data = r_filt.json()
            assert filt_data["total"] == 3  # login_success, token_refresh, logout
            assert len(filt_data["items"]) == 2
            assert filt_data["has_more"] is True

            # Verify customer anonymization scrubs email/display_name on login_activity_events while keeping audit trail
            db_check = sf()
            try:
                anon_res = anonymize_customer_pii(
                    db_check,
                    customer_id=cid,
                    actor_id="ops_admin",
                    policy_config=RetentionPolicyConfig(legal_policy_approved=True),
                    authorizer=lambda aid: aid == "ops_admin",
                    dry_run=False,
                )
                assert anon_res.executed is True
                persisted = db_check.query(LoginActivityEvent).all()
                jane_events = [
                    r
                    for r in persisted
                    if r.customer_id == cid or r.event_type == "session_expired"
                ]
                assert len(jane_events) == 4
                assert all("jane.doe@example.com" != (r.email or "") for r in persisted)
                assert all("Jane Doe" != (r.display_name or "") for r in persisted)
            finally:
                db_check.close()
    finally:
        engine.dispose()


def test_dev_token_auth_failure_and_login_recording():
    engine, sf = _make_sqlite_session_factory()
    dev_auth = DevTokenAuthenticator(
        {
            "tok-ops": AuthenticatedCaller(caller_id="ops_alice", role="admin", is_dev_auth=True),
        }
    )
    app = create_app(
        session_factory=sf,
        workflow=object(),
        auto_index_policies=False,
        auth_mode="dev",
        authenticator=dev_auth,
        ops_authorizer=lambda cid: cid == "ops_alice",
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 1),
    )
    try:
        with TestClient(app) as tc:
            assert (
                tc.get(
                    "/api/v1/auth/me",
                    params={"auth_action": "login"},
                    headers={"Authorization": "Bearer wrong-dev-secret"},
                ).status_code
                == 401
            )
            assert (
                tc.get(
                    "/api/v1/auth/me",
                    params={"auth_action": "login"},
                    headers={"Authorization": "Bearer tok-ops"},
                ).status_code
                == 200
            )
            r_act = tc.get(
                "/api/v1/ops/login-activity",
                headers={"Authorization": "Bearer tok-ops"},
            )
            assert r_act.status_code == 200
            data = r_act.json()
            assert "wrong-dev-secret" not in r_act.text
            assert "tok-ops" not in r_act.text
            assert data["summary"]["total_successful_logins"] == 1
            assert data["summary"]["total_failed_logins"] == 1
            assert data["items"][0]["auth_provider"] == "dev"
    finally:
        engine.dispose()
