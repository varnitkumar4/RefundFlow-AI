"""Unit tests for Keycloak OIDC Authorization Code + PKCE (UI) & JWT role verification (API)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from typing import Any

from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
import httpx
import jwt
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.app import create_app
from src.api.auth import (
    JWKSProvider,
    OIDCClaimsMapping,
    OIDCJWTAuthenticator,
)
from src.config.settings import Settings
from src.database.models import Base
from src.rag.embeddings import MockEmbeddingProvider
from src.ui.api_client import ViraAPIClient
from src.ui.auth import (
    get_authenticated_caller,
    init_auth_state,
    is_session_expired,
    login_with_oidc_code,
    logout,
)
from src.ui.config import UIConfig
from src.ui.oidc import (
    OIDCAuthenticationError,
    PKCETransactionStore,
    build_authorization_url,
    build_logout_url,
    discover_keycloak_endpoints,
    exchange_authorization_code,
    generate_pkce_pair,
    verify_id_token_nonce,
)


def _generate_rsa_keypair() -> tuple[rsa.RSAPrivateKey, dict[str, Any]]:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk_dict = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(priv.public_key()))
    jwk_dict["kid"] = "kc-key-1"
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "RS256"
    return priv, jwk_dict


def _sign_kc_jwt(
    priv: rsa.RSAPrivateKey,
    *,
    claims: dict[str, Any],
    issuer: str = "https://sso.example.com/realms/vira",
    audience: str = "vira-api",
    exp_offset_sec: int = 300,
    alg: str = "RS256",
    kid: str = "kc-key-1",
) -> str:
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "iss": issuer,
        "aud": audience,
        "sub": "kc-user-uuid-1",
        "iat": int(now.timestamp()),
        "nbf": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=exp_offset_sec)).timestamp()),
    }
    payload.update(claims)
    return jwt.encode(payload, priv, algorithm=alg, headers={"kid": kid})


def test_pkce_pair_and_single_use_state_replay_protection() -> None:
    verifier, challenge = generate_pkce_pair()
    assert len(verifier) >= 43
    assert "=" not in challenge
    assert verifier != challenge

    clock = {"now": 100.0}
    store = PKCETransactionStore(ttl_seconds=60.0, time_fn=lambda: clock["now"])
    pending = store.create(redirect_uri="http://127.0.0.1:8501")

    url = build_authorization_url(
        authorization_endpoint="https://sso.example.com/realms/vira/protocol/openid-connect/auth",
        client_id="vira-streamlit",
        pending=pending,
        scopes="openid profile email",
    )
    assert "response_type=code" in url
    assert "code_challenge_method=S256" in url
    assert f"state={pending.state}" in url
    assert f"nonce={pending.nonce}" in url
    assert pending.code_verifier not in url

    consumed = store.consume(pending.state)
    assert consumed.code_verifier == pending.code_verifier

    # Replaying the same state must fail closed.
    with pytest.raises(OIDCAuthenticationError, match="Invalid or expired OIDC login state"):
        store.consume(pending.state)

    # Expired state must fail closed.
    pending_exp = store.create(redirect_uri="http://127.0.0.1:8501")
    clock["now"] += 120.0
    with pytest.raises(OIDCAuthenticationError, match="Invalid or expired OIDC login state"):
        store.consume(pending_exp.state)


def test_keycloak_discovery_token_exchange_nonce_and_logout_flow() -> None:
    issuer = "https://sso.example.com/realms/vira"
    clock = {"now": 100.0}
    store = PKCETransactionStore(ttl_seconds=300.0, time_fn=lambda: clock["now"])
    pending = store.create(redirect_uri="https://app.example.com")

    priv, jwk = _generate_rsa_keypair()
    jwks_provider = JWKSProvider(jwks_fetcher=lambda: {"keys": [jwk]})
    access_token = _sign_kc_jwt(
        priv,
        claims={
            "sub": "kc-rev-alice",
            "realm_access": {"roles": ["reviewer"]},
            "reviewer_id": "alice_reviewer",
        },
        issuer=issuer,
    )
    id_token = _sign_kc_jwt(
        priv,
        claims={"sub": "kc-rev-alice", "nonce": pending.nonce},
        issuer=issuer,
        audience="vira-streamlit",
    )

    seen_token_bodies: list[str] = []

    def kc_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/.well-known/openid-configuration"):
            return httpx.Response(
                200,
                json={
                    "issuer": issuer,
                    "authorization_endpoint": f"{issuer}/protocol/openid-connect/auth",
                    "token_endpoint": f"{issuer}/protocol/openid-connect/token",
                    "end_session_endpoint": f"{issuer}/protocol/openid-connect/logout",
                },
            )
        if request.url.path.endswith("/protocol/openid-connect/token"):
            seen_token_bodies.append(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "access_token": access_token,
                    "token_type": "Bearer",
                    "expires_in": 300,
                    "id_token": id_token,
                },
            )
        return httpx.Response(404)

    kc_transport = httpx.MockTransport(kc_handler)
    meta = discover_keycloak_endpoints(issuer, transport=kc_transport)
    assert meta.token_endpoint == f"{issuer}/protocol/openid-connect/token"

    # Nonce mismatch fails closed.
    with pytest.raises(OIDCAuthenticationError, match="nonce"):
        verify_id_token_nonce(id_token, "wrong-nonce")

    # Wire real FastAPI backend with OIDCJWTAuthenticator via TestClient transport mock.
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    sf = sessionmaker(bind=engine)
    oidc_auth = OIDCJWTAuthenticator(
        issuer=issuer,
        audience="vira-api",
        jwks_provider=jwks_provider,
        claims_mapping=OIDCClaimsMapping(
            role_claim="realm_access.roles",
            role_map={
                "customer": "customer",
                "reviewer": "human_reviewer",
                "finance": "finance_reviewer",
                "operations": "admin",
            },
        ),
    )
    app = create_app(
        session_factory=sf,
        checkpointer_backend="memory",
        auto_index_policies=False,
        embedding_provider=MockEmbeddingProvider(),
        auth_mode="oidc",
        authenticator=oidc_auth,
    )
    with TestClient(app) as test_client:
        def api_handler(request: httpx.Request) -> httpx.Response:
            resp = test_client.request(
                method=request.method,
                url=str(request.url.raw_path.decode("ascii")),
                headers=dict(request.headers),
                content=request.content,
            )
            return httpx.Response(resp.status_code, json=resp.json())

        ui_cfg = UIConfig(
            api_base_url="http://testserver",
            auth_mode="oidc",
            oidc_client_id="vira-streamlit",
            oidc_issuer=issuer,
            oidc_redirect_uri="https://app.example.com",
        )
        api_client = ViraAPIClient(config=ui_cfg, transport=httpx.MockTransport(api_handler))
        session_state: dict[str, Any] = {}
        init_auth_state(session_state)

        identity = login_with_oidc_code(
            api_client=api_client,
            code="kc-auth-code-xyz",
            state=pending.state,
            config=ui_cfg,
            session_state=session_state,
            pkce_store=store,
            transport=kc_transport,
            now_fn=lambda: clock["now"],
        )
        assert identity["role"] == "human_reviewer"
        assert identity["reviewer_id"] == "alice_reviewer"
        assert identity["is_dev_auth"] is False
        assert f"code_verifier={pending.code_verifier}" in seen_token_bodies[0]

        # Session expires after expires_in (300s) and clears caller cleanly.
        assert not is_session_expired(session_state, now_fn=lambda: 250.0)
        assert get_authenticated_caller(session_state, now_fn=lambda: 450.0) is None

        # RP-initiated Keycloak logout URL includes client_id & post_logout_redirect_uri.
        logout_url = build_logout_url(
            end_session_endpoint=meta.end_session_endpoint,
            post_logout_redirect_uri="https://app.example.com",
            client_id="vira-streamlit",
            id_token_hint=id_token,
        )
        assert logout_url is not None
        assert "post_logout_redirect_uri=" in logout_url
        assert "client_id=vira-streamlit" in logout_url

        logout(session_state)
        assert get_authenticated_caller(session_state) is None


def test_oidc_role_aliases_string_customer_id_and_mixed_privilege_rejection() -> None:
    priv, jwk = _generate_rsa_keypair()
    jwks_provider = JWKSProvider(jwks_fetcher=lambda: {"keys": [jwk]})
    auth = OIDCJWTAuthenticator(
        issuer="https://sso.example.com/realms/vira",
        audience="vira-api",
        jwks_provider=jwks_provider,
        claims_mapping=OIDCClaimsMapping(
            role_claim="realm_access.roles,roles",
            role_map={
                "customer": "customer",
                "reviewer": "human_reviewer",
                "finance": "finance_reviewer",
                "operations": "admin",
            },
        ),
    )

    cust_tok = _sign_kc_jwt(
        priv,
        claims={"sub": "kc-cust", "realm_access": {"roles": ["customer"]}, "customer_id": "42"},
    )
    caller_c = auth.authenticate(cust_tok)
    assert caller_c.role == "customer"
    assert caller_c.customer_id == 42

    fin_tok = _sign_kc_jwt(
        priv,
        claims={"sub": "kc-fin", "realm_access": {"roles": ["finance"]}, "reviewer_id": "fin_alice"},
    )
    assert auth.authenticate(fin_tok).role == "finance_reviewer"

    ops_tok = _sign_kc_jwt(
        priv,
        claims={"sub": "kc-ops", "roles": ["operations"]},
    )
    assert auth.authenticate(ops_tok).role == "admin"

    # Mixed privilege claims must fail closed (403) for customer/admin in OIDCJWTAuthenticator,
    # and reviewer tokens carrying customer_id never inherit customer_id (and route deps reject mixed callers).
    for mixed_claims in (
        {"sub": "kc-mixed-c", "realm_access": {"roles": ["customer"]}, "customer_id": 42, "reviewer_id": "alice_reviewer"},
        {"sub": "kc-mixed-a", "roles": ["operations"], "customer_id": 42},
        {"sub": "kc-mixed-a2", "roles": ["operations"], "reviewer_id": "alice_reviewer"},
    ):
        mixed_tok = _sign_kc_jwt(priv, claims=mixed_claims)
        with pytest.raises(Exception) as exc_info:
            auth.authenticate(mixed_tok)
        assert getattr(exc_info.value, "status_code", None) == 403

    rev_with_cid = auth.authenticate(
        _sign_kc_jwt(
            priv,
            claims={
                "sub": "kc-rev-cid",
                "realm_access": {"roles": ["reviewer"]},
                "reviewer_id": "alice_reviewer",
                "customer_id": 42,
            },
        )
    )
    assert rev_with_cid.role == "human_reviewer"
    assert rev_with_cid.customer_id is None

    from src.api.auth import AuthenticatedCaller
    from src.api.dependencies import (
        require_finance_reviewer_caller,
        require_human_reviewer_caller,
    )

    with pytest.raises(Exception) as rev_dep_exc:
        require_human_reviewer_caller(
            AuthenticatedCaller(
                caller_id="mixed-rev",
                role="human_reviewer",
                customer_id=42,
                reviewer_id="alice_reviewer",
            )
        )
    assert getattr(rev_dep_exc.value, "status_code", None) == 403

    with pytest.raises(Exception) as fin_dep_exc:
        require_finance_reviewer_caller(
            AuthenticatedCaller(
                caller_id="mixed-fin",
                role="finance_reviewer",
                customer_id=42,
                reviewer_id="fin_alice",
            )
        )
    assert getattr(fin_dep_exc.value, "status_code", None) == 403


def test_operations_and_ops_never_auto_escalate_to_admin_and_ops_allowlist_enforced() -> None:
    # Target internal role must NEVER accept 'operations', 'ops', 'reviewer', or 'finance' aliases.
    for bad_target in ("operations", "ops", "reviewer", "finance", "superadmin"):
        with pytest.raises(ValueError, match="Unsupported mapped internal role"):
            OIDCClaimsMapping(role_map={"kc_role": bad_target})

    # Even with explicit admin role mapping in OIDC, caller still fails closed unless listed in ops_authorizer.
    priv, jwk = _generate_rsa_keypair()
    jwks_provider = JWKSProvider(jwks_fetcher=lambda: {"keys": [jwk]})
    auth = OIDCJWTAuthenticator(
        issuer="https://sso.example.com/realms/vira",
        audience="vira-api",
        jwks_provider=jwks_provider,
        claims_mapping=OIDCClaimsMapping(
            role_claim="realm_access.roles",
            role_map={"operations": "admin"},
        ),
    )
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    sf = sessionmaker(bind=engine)
    app = create_app(
        session_factory=sf,
        checkpointer_backend="memory",
        auto_index_policies=False,
        embedding_provider=MockEmbeddingProvider(),
        auth_mode="oidc",
        authenticator=auth,
        ops_authorizer=lambda uid: uid == "authorized_ops_user",
    )
    unlisted_admin_tok = _sign_kc_jwt(
        priv,
        claims={"sub": "unlisted_kc_ops", "realm_access": {"roles": ["operations"]}},
    )
    with TestClient(app) as client:
        r_ops = client.get(
            "/api/v1/ops/alerts",
            headers={"Authorization": f"Bearer {unlisted_admin_tok}"},
        )
        assert r_ops.status_code == 403


def test_token_exchange_error_and_https_settings_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_token_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "invalid_grant"})

    with pytest.raises(OIDCAuthenticationError, match="HTTP 400"):
        exchange_authorization_code(
            token_endpoint="https://sso.example.com/realms/vira/protocol/openid-connect/token",
            client_id="vira-ui",
            code="bad-code",
            redirect_uri="https://app.example.com",
            code_verifier="secret_verifier_value_do_not_leak",
            transport=httpx.MockTransport(failing_token_handler),
        )

    with pytest.raises(ValueError, match="OIDC_REDIRECT_URI"):
        Settings(
            APP_ENV="production",
            AUTH_MODE="oidc",
            OIDC_ISSUER="https://sso.example.com/realms/vira",
            OIDC_AUDIENCE="vira-api",
            OIDC_JWKS_URL="https://sso.example.com/realms/vira/protocol/openid-connect/certs",
            OIDC_ROLE_MAP_JSON='{"customer":"customer"}',
            OIDC_REDIRECT_URI="http://app.example.com",
            GROQ_API_KEY="placeholder",
            POSTGRES_DB="db",
            POSTGRES_USER="u",
            POSTGRES_PASSWORD="pw",
        )
