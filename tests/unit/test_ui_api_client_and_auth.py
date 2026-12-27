from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import httpx
from pydantic import ValidationError
import pytest

from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator
from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.auth import (
    get_allowed_pages_for_role,
    get_allowed_pages_for_roles,
    get_auth_token,
    get_authenticated_caller,
    get_caller_roles,
    has_page_access,
    init_auth_state,
    login_with_token,
    logout,
)


def _mock_client(handler, *, token: str | None = "secret-dev-token") -> ViraAPIClient:
    return ViraAPIClient(
        base_url="http://api.local",
        token=token,
        transport=httpx.MockTransport(handler),
    )


def test_api_client_headers_serialization_and_all_routes():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers.get("Authorization"), request.content))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy", "db_ok": True, "chroma_ok": True, "chroma_chunks": 31, "checkpointer_type": "InMemorySaver"})
        if request.url.path == "/api/v1/auth/me":
            return httpx.Response(200, json={"caller_id": "c1", "role": "customer", "customer_id": 5, "is_dev_auth": True})
        if request.url.path == "/api/v1/auth/logout":
            return httpx.Response(200, json={"recorded": True, "event_type": "logout", "caller_id": "c1"})
        if request.url.path == "/api/v1/ops/login-activity":
            return httpx.Response(
                200,
                json={
                    "summary": {
                        "total_successful_logins": 1,
                        "total_failed_logins": 0,
                        "total_logouts": 0,
                        "total_session_expiries": 0,
                        "total_token_refreshes": 0,
                        "recent_active_users_24h": 1,
                    },
                    "items": [],
                    "total": 0,
                    "limit": 25,
                    "offset": 0,
                    "has_more": False,
                },
            )
        if request.url.path == "/api/v1/orders":
            return httpx.Response(200, json={"customer_id": 5, "orders": [], "total": 0})
        if request.url.path == "/api/v1/refunds":
            body = json.loads(request.content.decode("utf-8"))
            assert body["refund_amount"] == "45.50"
            return httpx.Response(202, json={"refund_id": 12, "workflow_status": "awaiting_human_approval"})
        if request.url.path == "/api/v1/refunds/12/status":
            return httpx.Response(200, json={"refund_id": 12, "refund_status": "pending_approval"})
        if request.url.path == "/api/v1/refunds/12":
            return httpx.Response(200, json={"refund_id": 12, "image_contents_verified": False})
        if request.url.path == "/api/v1/refunds/12/evidence":
            return httpx.Response(202, json={"refund_id": 12, "workflow_status": "awaiting_human_approval"})
        if request.url.path == "/api/v1/reviews":
            return httpx.Response(200, json={"items": [], "total": 0})
        if request.url.path == "/api/v1/reviews/3":
            return httpx.Response(200, json={"approval_id": 3})
        if request.url.path == "/api/v1/reviews/3/claim":
            return httpx.Response(200, json={"approval_id": 3, "claimed": True})
        if request.url.path == "/api/v1/reviews/3/decision":
            return httpx.Response(200, json={"approval_id": 3, "decision": "approved"})
        if request.url.path == "/api/v1/reconciliation/cases":
            return httpx.Response(200, json={"items": [], "total": 0})
        if request.url.path == "/api/v1/reconciliation/cases/9":
            return httpx.Response(200, json={"case": {"case_id": 9}, "audit_events": []})
        if request.url.path.startswith("/api/v1/reconciliation/cases/9/"):
            return httpx.Response(200, json={"case_id": 9, "execution_mode": "service_reentry"})
        return httpx.Response(404, json={"error_code": "NOT_FOUND", "message": "Missing"})

    client = _mock_client(handler, token="my-tok")
    assert client.health()["status"] == "healthy"
    assert client.get_current_identity()["role"] == "customer"
    assert client.record_logout()["event_type"] == "logout"
    assert client.list_login_activity()["summary"]["total_successful_logins"] == 1
    assert client.list_customer_orders()["total"] == 0
    assert client.submit_refund({"order_id": 1, "transaction_id": 1, "refund_amount": Decimal("45.50"), "refund_reason": "Damaged"})["refund_id"] == 12
    assert client.get_refund_status(12)["refund_status"] == "pending_approval"
    assert client.get_refund_detail(12)["image_contents_verified"] is False
    assert client.submit_evidence(12, {"submitted_evidence": {"has_photos": True}})["refund_id"] == 12
    assert client.list_reviews()["total"] == 0
    assert client.get_review_detail(3)["approval_id"] == 3
    assert client.claim_review(3)["claimed"] is True
    assert client.submit_review_decision(3, decision="approved", comments="OK")["decision"] == "approved"
    assert client.list_reconciliation_cases()["total"] == 0
    assert client.get_reconciliation_case(9)["case"]["case_id"] == 9
    assert client.assign_reconciliation_case(9)["execution_mode"] == "service_reentry"
    assert client.add_reconciliation_note(9, note="Checked")["execution_mode"] == "service_reentry"
    assert client.verify_reconciliation_outcome(9, verified_outcome="unknown")["execution_mode"] == "service_reentry"
    assert client.escalate_reconciliation_case(9, escalation_reason="Need bank trace")["execution_mode"] == "service_reentry"
    assert client.resolve_reconciliation_case(9, decision="unknown_escalate")["execution_mode"] == "service_reentry"
    assert all(auth_hdr == "Bearer my-tok" for _, _, auth_hdr, _ in seen)


def test_api_client_error_timeout_and_invalid_json_handling():
    def err_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auth/me":
            return httpx.Response(
                401,
                json={"error_code": "HTTP_401", "message": "Invalid authentication credentials", "details": []},
            )
        if request.url.path == "/api/v1/refunds/1/status":
            return httpx.Response(409, json={"error_code": "IDEMPOTENCY_CONFLICT", "message": "Conflict"})
        return httpx.Response(502, content=b"<html>Bad Gateway</html>", headers={"Content-Type": "text/html"})

    client = _mock_client(err_handler, token="super-secret-tok")

    with pytest.raises(ViraAPIError) as exc_401:
        client.get_current_identity()
    assert exc_401.value.is_auth_error is True
    assert exc_401.value.is_unauthorized is True
    assert "super-secret-tok" not in str(exc_401.value)

    with pytest.raises(ViraAPIError) as exc_409:
        client.get_refund_status(1)
    assert exc_409.value.is_conflict is True
    assert exc_409.value.error_code == "IDEMPOTENCY_CONFLICT"

    with pytest.raises(ViraAPIError) as exc_html:
        client.health()
    assert exc_html.value.error_code == "INVALID_JSON_RESPONSE"

    def timeout_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    timeout_client = _mock_client(timeout_handler)
    with pytest.raises(ViraAPIError) as exc_to:
        timeout_client.health()
    assert exc_to.value.status_code == 504
    assert exc_to.value.error_code == "REQUEST_TIMEOUT"


def test_auth_me_endpoint_role_navigation_and_logout():
    from unittest.mock import MagicMock

    from src.api.dependencies import get_db

    auth = DevTokenAuthenticator(
        {
            "t-cust": AuthenticatedCaller(caller_id="cust-1", role="customer", customer_id=7, is_dev_auth=True),
            "t-rev": AuthenticatedCaller(caller_id="rev-1", role="human_reviewer", reviewer_id="alice_reviewer", is_dev_auth=True),
            "t-fin": AuthenticatedCaller(caller_id="fin-1", role="finance_reviewer", reviewer_id="fin_alice", is_dev_auth=True),
            "t-adm": AuthenticatedCaller(caller_id="adm-1", role="admin", is_dev_auth=True),
            "t-adm-rev": AuthenticatedCaller(
                caller_id="adm-rev-1",
                role="admin",
                roles=("admin", "human_reviewer"),
                reviewer_id="alice_reviewer",
                is_dev_auth=True,
            ),
        }
    )
    app = create_app(
        workflow=object(),
        auto_index_policies=False,
        authenticator=auth,
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 5),
    )
    app.dependency_overrides[get_db] = lambda: MagicMock()

    with TestClient(app) as tc:
        assert tc.get("/api/v1/auth/me").status_code == 401
        r_cust = tc.get("/api/v1/auth/me", headers={"Authorization": "Bearer t-cust"})
        assert r_cust.status_code == 200
        assert r_cust.json()["role"] == "customer"
        assert "t-cust" not in r_cust.text

        # Test UI auth helpers backed by TestClient transport
        state: dict = {}
        init_auth_state(state)

        class _TestClientAdapter(httpx.BaseTransport):
            def handle_request(self, request: httpx.Request) -> httpx.Response:
                resp = tc.request(
                    request.method,
                    request.url.raw_path.decode("ascii"),
                    headers=dict(request.headers),
                    content=request.content,
                )
                return httpx.Response(resp.status_code, headers=resp.headers, content=resp.content)

        ui_client = ViraAPIClient(base_url="http://testserver", transport=_TestClientAdapter())

        # Empty / invalid token fails closed
        with pytest.raises(ValueError):
            login_with_token(api_client=ui_client, token="   ", session_state=state)
        with pytest.raises(ViraAPIError) as bad_err:
            login_with_token(api_client=ui_client, token="wrong", session_state=state)
        assert bad_err.value.is_unauthorized

        # Customer sees ONLY customer_portal
        ident_c = login_with_token(api_client=ui_client, token="t-cust", session_state=state)
        assert get_allowed_pages_for_role(ident_c["role"]) == ("customer_portal",)
        assert has_page_access(ident_c["role"], "customer_portal") is True
        assert has_page_access(ident_c["role"], "reviewer_dashboard") is False
        assert has_page_access(ident_c["role"], "reconciliation_dashboard") is False
        assert get_auth_token(state) == "t-cust"

        # Logout clears auth state completely
        logout(state)
        assert get_authenticated_caller(state) is None
        assert get_auth_token(state) is None

        # Human reviewer sees ONLY reviewer_dashboard; Finance sees ONLY reconciliation_dashboard
        ident_r = login_with_token(api_client=ui_client, token="t-rev", session_state=state)
        assert get_allowed_pages_for_role(ident_r["role"]) == ("reviewer_dashboard",)
        assert has_page_access(ident_r["role"], "customer_portal") is False

        ident_f = login_with_token(api_client=ui_client, token="t-fin", session_state=state)
        assert get_allowed_pages_for_role(ident_f["role"]) == ("reconciliation_dashboard",)
        assert has_page_access(ident_f["role"], "reviewer_dashboard") is False

        # Admin sees ONLY operations_dashboard (strictly isolated from customer/reviewer/finance pages)
        ident_a = login_with_token(api_client=ui_client, token="t-adm", session_state=state)
        assert get_allowed_pages_for_role(ident_a["role"]) == ("operations_dashboard",)
        assert has_page_access(ident_a["role"], "operations_dashboard") is True
        assert has_page_access(ident_a["role"], "customer_portal") is False
        assert has_page_access(ident_a["role"], "reviewer_dashboard") is False
        assert has_page_access(ident_a["role"], "reconciliation_dashboard") is False

        # Multi-role admin + human_reviewer gets both workspaces with distinct labels, never customer/finance
        ident_ar = login_with_token(api_client=ui_client, token="t-adm-rev", session_state=state)
        caller_roles = get_caller_roles(ident_ar)
        assert caller_roles == ("admin", "human_reviewer")
        allowed_multi = get_allowed_pages_for_roles(caller_roles)
        assert allowed_multi == ("operations_dashboard", "reviewer_dashboard")
        assert has_page_access(caller_roles, "operations_dashboard") is True
        assert has_page_access(caller_roles, "reviewer_dashboard") is True
        assert has_page_access(caller_roles, "reconciliation_dashboard") is False
        assert has_page_access(caller_roles, "customer_portal") is False

        # Unknown/unmapped UI role fails closed
        unmapped_client = _mock_client(
            lambda _req: httpx.Response(
                200,
                json={"caller_id": "unknown-1", "role": "guest_auditor", "is_dev_auth": True},
            ),
            token="t-guest",
        )
        with pytest.raises(ValueError, match="no permitted dashboard"):
            login_with_token(api_client=unmapped_client, token="t-guest", session_state=state)


def test_ui_imports_succeed_without_backend_env_vars_or_settings_init(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    clean_env = {
        key: val
        for key, val in os.environ.items()
        if not key.startswith("POSTGRES_") and key != "GROQ_API_KEY"
    }
    clean_env.update(
        {
            "PYTHONPATH": str(repo_root),
            "APP_ENV": "staging",
            "VIRA_UI_AUTH_MODE": "oidc",
            "VIRA_API_BASE_URL": "https://api.example.onrender.com",
            "VIRA_OIDC_CLIENT_ID": "ui-client-id",
            "VIRA_OIDC_ISSUER": "https://tenant.auth0.com",
            "VIRA_OIDC_REDIRECT_URI": "https://ui.example.onrender.com",
        }
    )

    script = (
        "import sys; "
        "import app, src.ui.app, src.ui.oidc, src.ui.auth, src.ui.config; "
        "assert 'src.config.settings' not in sys.modules; "
        "assert src.ui.oidc.allow_localhost_http_for_ui_env() is False; "
        "assert src.ui.oidc.validate_external_https_url('https://tenant.auth0.com/', name='issuer') == 'https://tenant.auth0.com'; "
        "cfg = src.ui.config.UIConfig.from_env(); "
        "assert cfg.is_oidc_enabled is True; "
        "print('UI_IMPORT_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"UI import failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "UI_IMPORT_OK" in proc.stdout


def test_backend_settings_still_requires_postgres_and_groq_credentials(monkeypatch):
    from src.config import settings as settings_mod
    from src.config import validation as validation_mod

    for var in ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(ValidationError) as exc_info:
        settings_mod.Settings(_env_file=None)
    missing_fields = {err["loc"][0] for err in exc_info.value.errors()}
    assert {"POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD", "GROQ_API_KEY"}.issubset(
        missing_fields
    )

    # Re-exports in src.config.settings stay backward compatible with src.config.validation
    assert settings_mod.is_dev_or_test_env is validation_mod.is_dev_or_test_env
    assert settings_mod.validate_external_https_url is validation_mod.validate_external_https_url


def test_oidc_callback_error_and_stage_logging_never_leak_secrets(caplog, monkeypatch):
    import logging

    from src.ui import app as ui_app
    from src.ui import auth as ui_auth
    from src.ui.config import UIConfig
    from src.ui.oidc import OIDCAuthenticationError, PKCETransactionStore

    # 1. Sanitizer accepts standard OAuth error tokens and masks unsafe payloads
    assert ui_app._sanitize_oauth_error_code("access_denied") == "access_denied"
    assert ui_app._sanitize_oauth_error_code("unauthorized_client") == "unauthorized_client"
    assert (
        ui_app._sanitize_oauth_error_code("secret=abc token=xyz <script>")
        == "invalid_or_unknown_error"
    )

    # 2. Callback ?error= logs stage=callback_error and oauth_error without leaking error_description
    class _FakeQueryParams(dict):
        def clear(self):
            super().clear()

    fake_qp = _FakeQueryParams(
        {
            "error": "access_denied",
            "error_description": "SENSITIVE_DESC_DO_NOT_LOG",
        }
    )
    shown_errors: list[str] = []
    monkeypatch.setattr(ui_app.st, "query_params", fake_qp)
    monkeypatch.setattr(ui_app.st, "error", lambda msg: shown_errors.append(msg))
    monkeypatch.setattr(ui_app.st, "write", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        ui_app,
        "resolve_oidc_endpoints",
        lambda _cfg: (_ for _ in ()).throw(OIDCAuthenticationError("offline")),
    )

    cfg = UIConfig(
        api_base_url="https://api.example.onrender.com",
        auth_mode="oidc",
        oidc_client_id="client-123",
        oidc_issuer="https://tenant.auth0.com",
        oidc_redirect_uri="https://ui.example.onrender.com",
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        ui_app._render_oidc_login(_mock_client(lambda _r: httpx.Response(200)), cfg)

    assert "Identity provider sign-in was declined or returned an error." in shown_errors
    assert "stage=callback_error oauth_error=access_denied" in caplog.text
    assert "SENSITIVE_DESC_DO_NOT_LOG" not in caplog.text

    # 3. Token exchange / PKCE failure logs stage & exception class only (zero secrets/codes/verifiers)
    store = PKCETransactionStore(ttl_seconds=300.0)
    pending = store.create(redirect_uri="https://ui.example.onrender.com")
    monkeypatch.setenv("OIDC_CLIENT_SECRET", "SUPER_SECRET_CLIENT_SECRET")

    def _fail_token_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/.well-known/openid-configuration"):
            return httpx.Response(
                200,
                json={
                    "issuer": "https://tenant.auth0.com",
                    "authorization_endpoint": "https://tenant.auth0.com/authorize",
                    "token_endpoint": "https://tenant.auth0.com/oauth/token",
                },
            )
        return httpx.Response(401, json={"error": "unauthorized_client"})

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(OIDCAuthenticationError):
            ui_auth.login_with_oidc_code(
                api_client=_mock_client(lambda _r: httpx.Response(200)),
                code="AUTH_CODE_SECRET_VALUE",
                state=pending.state,
                config=cfg,
                session_state={},
                pkce_store=store,
                transport=httpx.MockTransport(_fail_token_transport),
            )

    assert "stage=token_exchange exc=OIDCAuthenticationError" in caplog.text
    for sensitive in (
        "AUTH_CODE_SECRET_VALUE",
        "SUPER_SECRET_CLIENT_SECRET",
        pending.code_verifier,
        pending.state,
        pending.nonce,
    ):
        assert sensitive not in caplog.text


def test_oidc_refresh_token_session_persistence_expiry_and_logout(caplog, monkeypatch):
    import logging
    import jwt as pyjwt

    from src.ui import auth as ui_auth
    from src.ui.config import UIConfig
    from src.ui.oidc import PKCETransactionStore

    now_box = [1_700_000_000.0]
    now_fn = lambda: now_box[0]

    store = ui_auth.UISessionStore(now_fn=now_fn, secret_key=b"test-signing-key-material")
    pkce_store = PKCETransactionStore(ttl_seconds=300.0)
    pending = pkce_store.create(redirect_uri="https://ui.example.onrender.com")

    refresh_calls: list[dict[str, str]] = []
    auth_me_tokens: list[str] = []
    monkeypatch.delenv("OIDC_CLIENT_SECRET", raising=False)

    def oidc_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/.well-known/openid-configuration"):
            return httpx.Response(
                200,
                json={
                    "issuer": "https://tenant.auth0.com",
                    "authorization_endpoint": "https://tenant.auth0.com/authorize",
                    "token_endpoint": "https://tenant.auth0.com/oauth/token",
                },
            )
        if request.url.path.endswith("/oauth/token"):
            body = request.content.decode("utf-8")
            from urllib.parse import parse_qs

            parsed = {k: v[0] for k, v in parse_qs(body).items()}
            if parsed.get("grant_type") == "authorization_code":
                id_tok = pyjwt.encode({"nonce": pending.nonce, "sub": "auth0|user1"}, "unused-test-hmac-key-at-least-32-bytes!", algorithm="HS256")
                return httpx.Response(
                    200,
                    json={
                        "access_token": "ACCESS_TOKEN_1",
                        "refresh_token": "REFRESH_TOKEN_1",
                        "id_token": id_tok,
                        "expires_in": 300,
                        "token_type": "Bearer",
                    },
                )
            if parsed.get("grant_type") == "refresh_token":
                refresh_calls.append(parsed)
                if parsed.get("refresh_token") == "REFRESH_TOKEN_1":
                    return httpx.Response(
                        200,
                        json={
                            "access_token": "ACCESS_TOKEN_2",
                            "refresh_token": "REFRESH_TOKEN_2",
                            "expires_in": 600,
                            "token_type": "Bearer",
                        },
                    )
                return httpx.Response(400, json={"error": "invalid_grant"})
        return httpx.Response(404)

    def api_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auth/me":
            hdr = request.headers.get("Authorization", "")
            tok = hdr.removeprefix("Bearer ").strip()
            auth_me_tokens.append(tok)
            if tok in {"ACCESS_TOKEN_1", "ACCESS_TOKEN_2"}:
                return httpx.Response(
                    200,
                    json={
                        "caller_id": "auth0|user1",
                        "role": "human_reviewer",
                        "reviewer_id": "rev_alice",
                        "is_dev_auth": False,
                    },
                )
            return httpx.Response(401, json={"error_code": "HTTP_401", "message": "Expired"})
        return httpx.Response(404)

    cfg = UIConfig(
        api_base_url="https://api.example.onrender.com",
        auth_mode="oidc",
        oidc_client_id="client-persist-1",
        oidc_issuer="https://tenant.auth0.com",
        oidc_redirect_uri="https://ui.example.onrender.com",
        oidc_scopes="openid profile email offline_access",
        session_ttl_seconds=3600,
        token_refresh_leeway_seconds=60,
    )
    api_client = _mock_client(api_handler, token=None)

    # 1. Initial login captures access_token + refresh_token server-side; cookie handle is opaque
    state_tab1: dict = {}
    ui_auth.init_auth_state(state_tab1)
    ident = ui_auth.login_with_oidc_code(
        api_client=api_client,
        code="AUTH_CODE_1",
        state=pending.state,
        config=cfg,
        session_state=state_tab1,
        pkce_store=pkce_store,
        session_store=store,
        transport=httpx.MockTransport(oidc_transport),
        now_fn=now_fn,
    )
    assert ident["role"] == "human_reviewer"
    cookie_handle = ui_auth.get_session_handle(state_tab1)
    assert cookie_handle is not None and "." in cookie_handle
    for raw_tok in ("ACCESS_TOKEN_1", "REFRESH_TOKEN_1", "auth0|user1"):
        assert raw_tok not in cookie_handle

    # 2. Tampered cookie handle fails closed and never hydrates session_state
    tampered_state: dict = {}
    ui_auth.init_auth_state(tampered_state)
    tampered_handle = cookie_handle[:-4] + ("0000" if not cookie_handle.endswith("0000") else "1111")
    assert (
        ui_auth.restore_session_from_cookie(
            api_client=api_client,
            cookie_handle=tampered_handle,
            config=cfg,
            session_state=tampered_state,
            session_store=store,
            transport=httpx.MockTransport(oidc_transport),
            now_fn=now_fn,
        )
        is False
    )
    assert ui_auth.get_authenticated_caller(tampered_state, now_fn=now_fn) is None

    # 3. Normal page refresh with fresh session_state restores caller + RBAC cleanly
    now_box[0] += 60.0
    refreshed_state: dict = {}
    ui_auth.init_auth_state(refreshed_state)
    assert (
        ui_auth.restore_session_from_cookie(
            api_client=api_client,
            cookie_handle=cookie_handle,
            config=cfg,
            session_state=refreshed_state,
            session_store=store,
            transport=httpx.MockTransport(oidc_transport),
            now_fn=now_fn,
        )
        is True
    )
    assert ui_auth.get_authenticated_caller(refreshed_state, now_fn=now_fn)["role"] == "human_reviewer"
    assert ui_auth.get_auth_token(refreshed_state) == "ACCESS_TOKEN_1"

    # 4. Page refresh after access_token expiry silently exchanges refresh_token & rotates it
    now_box[0] += 250.0
    expired_refresh_state: dict = {}
    ui_auth.init_auth_state(expired_refresh_state)
    assert (
        ui_auth.restore_session_from_cookie(
            api_client=api_client,
            cookie_handle=cookie_handle,
            config=cfg,
            session_state=expired_refresh_state,
            session_store=store,
            transport=httpx.MockTransport(oidc_transport),
            now_fn=now_fn,
        )
        is True
    )
    assert len(refresh_calls) == 1
    assert refresh_calls[0]["refresh_token"] == "REFRESH_TOKEN_1"
    assert ui_auth.get_auth_token(expired_refresh_state) == "ACCESS_TOKEN_2"
    assert store.get_session(cookie_handle).refresh_token == "REFRESH_TOKEN_2"

    # 5. Logout revokes server-side session so replaying cookie handle after logout fails closed
    ui_auth.logout(expired_refresh_state, session_store=store)
    assert expired_refresh_state[ui_auth.SESSION_COOKIE_CLEAR_KEY] is True
    replay_state: dict = {}
    ui_auth.init_auth_state(replay_state)
    assert (
        ui_auth.restore_session_from_cookie(
            api_client=api_client,
            cookie_handle=cookie_handle,
            config=cfg,
            session_state=replay_state,
            session_store=store,
            transport=httpx.MockTransport(oidc_transport),
            now_fn=now_fn,
        )
        is False
    )
    assert ui_auth.get_authenticated_caller(replay_state, now_fn=now_fn) is None

    # 6. Unrefreshable expired session clears state gracefully with notice and zero token leaks
    short_state: dict = {}
    ui_auth.init_auth_state(short_state)
    ui_auth.login_with_token(
        api_client=api_client,
        token="ACCESS_TOKEN_2",
        session_state=short_state,
        expires_in=10,
        session_store=store,
        now_fn=now_fn,
    )
    now_box[0] += 20.0
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert (
            ui_auth.ensure_active_session(
                api_client=api_client,
                config=cfg,
                session_state=short_state,
                session_store=store,
                transport=httpx.MockTransport(oidc_transport),
                now_fn=now_fn,
            )
            is False
        )
    assert ui_auth.get_authenticated_caller(short_state, now_fn=now_fn) is None
    assert ui_auth.SESSION_NOTICE_KEY in short_state
    for tok in ("ACCESS_TOKEN_1", "ACCESS_TOKEN_2", "REFRESH_TOKEN_1", "REFRESH_TOKEN_2"):
        assert tok not in caplog.text


def _build_oidc_test_harness(monkeypatch, *, refresh_delay_s: float = 0.0, rotate_refresh: bool = True):
    import threading
    from urllib.parse import parse_qs

    import jwt as pyjwt

    from src.ui import auth as ui_auth
    from src.ui.config import UIConfig
    from src.ui.oidc import PKCETransactionStore

    now_box = [1_700_000_000.0]
    now_fn = lambda: now_box[0]
    monkeypatch.delenv("OIDC_CLIENT_SECRET", raising=False)

    store = ui_auth.UISessionStore(now_fn=now_fn, secret_key=b"test-signing-key-material-32bytes")
    pkce_store = PKCETransactionStore(ttl_seconds=300.0)
    pending = pkce_store.create(redirect_uri="https://ui.example.onrender.com")

    state = {
        "refresh_calls": [],
        "used_refresh_tokens": set(),
        "fail_refresh": False,
        "me_status": 200,
        "me_role": "customer",
        "lock": threading.Lock(),
    }

    def oidc_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/.well-known/openid-configuration"):
            return httpx.Response(
                200,
                json={
                    "issuer": "https://tenant.auth0.com",
                    "authorization_endpoint": "https://tenant.auth0.com/authorize",
                    "token_endpoint": "https://tenant.auth0.com/oauth/token",
                },
            )
        if request.url.path.endswith("/oauth/token"):
            parsed = {k: v[0] for k, v in parse_qs(request.content.decode("utf-8")).items()}
            if parsed.get("grant_type") == "authorization_code":
                id_tok = pyjwt.encode(
                    {"nonce": pending.nonce, "sub": "auth0|cust1"},
                    "unused-test-hmac-key-at-least-32-bytes!",
                    algorithm="HS256",
                )
                return httpx.Response(
                    200,
                    json={
                        "access_token": "ACCESS_1",
                        "refresh_token": "REFRESH_1",
                        "id_token": id_tok,
                        "expires_in": 300,
                        "token_type": "Bearer",
                    },
                )
            if parsed.get("grant_type") == "refresh_token":
                if refresh_delay_s > 0:
                    import time

                    time.sleep(refresh_delay_s)
                with state["lock"]:
                    rt = parsed.get("refresh_token", "")
                    state["refresh_calls"].append(rt)
                    if state["fail_refresh"] or rt in state["used_refresh_tokens"] or rt != "REFRESH_1":
                        return httpx.Response(400, json={"error": "invalid_grant"})
                    state["used_refresh_tokens"].add(rt)
                    next_rt = "REFRESH_2" if rotate_refresh else "REFRESH_1"
                return httpx.Response(
                    200,
                    json={
                        "access_token": "ACCESS_2",
                        "refresh_token": next_rt,
                        "expires_in": 600,
                        "token_type": "Bearer",
                    },
                )
        return httpx.Response(404)

    def api_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auth/me":
            tok = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if state["me_status"] != 200 and tok == "ACCESS_2":
                return httpx.Response(
                    state["me_status"],
                    json={"error_code": f"HTTP_{state['me_status']}", "message": "Denied"},
                )
            if tok in {"ACCESS_1", "ACCESS_2"}:
                return httpx.Response(
                    200,
                    json={
                        "caller_id": "auth0|cust1",
                        "customer_id": 7,
                        "role": state["me_role"],
                        "is_dev_auth": False,
                    },
                )
            return httpx.Response(401, json={"error_code": "HTTP_401", "message": "Expired"})
        return httpx.Response(404)

    cfg = UIConfig(
        api_base_url="https://api.example.onrender.com",
        auth_mode="oidc",
        oidc_client_id="client-harness-1",
        oidc_issuer="https://tenant.auth0.com",
        oidc_redirect_uri="https://ui.example.onrender.com",
        oidc_scopes="openid profile email offline_access",
        session_ttl_seconds=3600,
        token_refresh_leeway_seconds=60,
    )
    api_client = _mock_client(api_handler, token=None)
    return now_box, now_fn, store, pkce_store, pending, state, oidc_transport, cfg, api_client


def test_resolve_authenticated_session_refreshes_expired_access_token_before_cleanup(monkeypatch):
    from src.ui import auth as ui_auth

    now_box, now_fn, store, pkce_store, pending, harness_state, oidc_transport, cfg, api_client = (
        _build_oidc_test_harness(monkeypatch)
    )
    session_state: dict = {}
    ui_auth.init_auth_state(session_state)
    ui_auth.login_with_oidc_code(
        api_client=api_client,
        config=cfg,
        code="auth-code-expired-test",
        state=pending.state,
        session_state=session_state,
        pkce_store=pkce_store,
        session_store=store,
        transport=httpx.MockTransport(oidc_transport),
        now_fn=now_fn,
    )
    cookie_handle = ui_auth.get_session_handle(session_state)
    assert cookie_handle

    # Advance strictly past access_expires_at (expires_in=300) while session_ttl (3600) is active
    now_box[0] += 400.0
    assert ui_auth.is_session_expired(session_state, now_fn=now_fn) is True

    caller, token = ui_auth.resolve_authenticated_session(
        api_client=api_client,
        config=cfg,
        session_state=session_state,
        cookie_handle=cookie_handle,
        session_store=store,
        transport=httpx.MockTransport(oidc_transport),
        now_fn=now_fn,
    )
    assert caller is not None
    assert caller["role"] == "customer"
    assert token == "ACCESS_2"
    assert harness_state["refresh_calls"] == ["REFRESH_1"]
    assert session_state.get(ui_auth.SESSION_COOKIE_CLEAR_KEY) is False
    assert store.get_session(cookie_handle).refresh_token == "REFRESH_2"


def test_concurrent_oidc_refresh_serializes_per_session_and_prevents_reuse(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    from src.ui import auth as ui_auth

    now_box, now_fn, store, pkce_store, pending, harness_state, oidc_transport, cfg, api_client = (
        _build_oidc_test_harness(monkeypatch, refresh_delay_s=0.04, rotate_refresh=True)
    )
    base_state: dict = {}
    ui_auth.init_auth_state(base_state)
    ui_auth.login_with_oidc_code(
        api_client=api_client,
        config=cfg,
        code="auth-code-concurrent",
        state=pending.state,
        session_state=base_state,
        pkce_store=pkce_store,
        session_store=store,
        transport=httpx.MockTransport(oidc_transport),
        now_fn=now_fn,
    )
    cookie_handle = ui_auth.get_session_handle(base_state)
    assert cookie_handle

    now_box[0] += 400.0
    barrier = threading.Barrier(4)

    def _worker() -> tuple[bool, str | None]:
        worker_state = dict(base_state)
        barrier.wait(timeout=5.0)
        ok = ui_auth.try_refresh_active_session(
            api_client=api_client,
            config=cfg,
            session_state=worker_state,
            session_store=store,
            transport=httpx.MockTransport(oidc_transport),
            now_fn=now_fn,
        )
        return ok, ui_auth.get_auth_token(worker_state)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: _worker(), range(4)))

    assert all(ok for ok, _ in results)
    assert all(tok == "ACCESS_2" for _, tok in results)
    assert harness_state["refresh_calls"] == ["REFRESH_1"]
    assert store.get_session(cookie_handle).refresh_token == "REFRESH_2"
    assert store._refresh_locks == {}


def test_resolve_authenticated_session_logs_out_cleanly_on_refresh_failure_and_ttl_expiry(
    caplog, monkeypatch
):
    import logging

    from src.ui import auth as ui_auth

    # Case 1: Refresh fails after access_token expiry -> revokes session & clears cookie
    now_box, now_fn, store, pkce_store, pending, harness_state, oidc_transport, cfg, api_client = (
        _build_oidc_test_harness(monkeypatch)
    )
    state_fail: dict = {}
    ui_auth.init_auth_state(state_fail)
    ui_auth.login_with_oidc_code(
        api_client=api_client,
        config=cfg,
        code="auth-code-fail-refresh",
        state=pending.state,
        session_state=state_fail,
        pkce_store=pkce_store,
        session_store=store,
        transport=httpx.MockTransport(oidc_transport),
        now_fn=now_fn,
    )
    handle_fail = ui_auth.get_session_handle(state_fail)
    harness_state["fail_refresh"] = True
    now_box[0] += 400.0

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        caller, token = ui_auth.resolve_authenticated_session(
            api_client=api_client,
            config=cfg,
            session_state=state_fail,
            cookie_handle=handle_fail,
            session_store=store,
            transport=httpx.MockTransport(oidc_transport),
            now_fn=now_fn,
        )
    assert caller is None and token is None
    assert state_fail[ui_auth.SESSION_COOKIE_CLEAR_KEY] is True
    assert store.get_session(handle_fail) is None
    assert ui_auth.SESSION_NOTICE_KEY in state_fail
    for secret in ("ACCESS_1", "REFRESH_1"):
        assert secret not in caplog.text

    # Case 2: Refreshed token rejected by backend /auth/me (403) -> revokes session & logs out
    now_box2, now_fn2, store2, pkce_store2, pending2, harness_state2, oidc_transport2, cfg2, api_client2 = (
        _build_oidc_test_harness(monkeypatch)
    )
    state_rbac: dict = {}
    ui_auth.init_auth_state(state_rbac)
    ui_auth.login_with_oidc_code(
        api_client=api_client2,
        config=cfg2,
        code="auth-code-rbac-deny",
        state=pending2.state,
        session_state=state_rbac,
        pkce_store=pkce_store2,
        session_store=store2,
        transport=httpx.MockTransport(oidc_transport2),
        now_fn=now_fn2,
    )
    handle_rbac = ui_auth.get_session_handle(state_rbac)
    harness_state2["me_status"] = 403
    now_box2[0] += 400.0
    caller2, token2 = ui_auth.resolve_authenticated_session(
        api_client=api_client2,
        config=cfg2,
        session_state=state_rbac,
        cookie_handle=handle_rbac,
        session_store=store2,
        transport=httpx.MockTransport(oidc_transport2),
        now_fn=now_fn2,
    )
    assert caller2 is None and token2 is None
    assert state_rbac[ui_auth.SESSION_COOKIE_CLEAR_KEY] is True
    assert store2.get_session(handle_rbac) is None

    # Case 3: Server session TTL elapses -> logs out cleanly even with valid refresh token
    now_box3, now_fn3, store3, pkce_store3, pending3, _, oidc_transport3, cfg3, api_client3 = (
        _build_oidc_test_harness(monkeypatch)
    )
    state_ttl: dict = {}
    ui_auth.init_auth_state(state_ttl)
    ui_auth.login_with_oidc_code(
        api_client=api_client3,
        config=cfg3,
        code="auth-code-ttl-expiry",
        state=pending3.state,
        session_state=state_ttl,
        pkce_store=pkce_store3,
        session_store=store3,
        transport=httpx.MockTransport(oidc_transport3),
        now_fn=now_fn3,
    )
    handle_ttl = ui_auth.get_session_handle(state_ttl)
    now_box3[0] += 4000.0
    caller3, token3 = ui_auth.resolve_authenticated_session(
        api_client=api_client3,
        config=cfg3,
        session_state=state_ttl,
        cookie_handle=handle_ttl,
        session_store=store3,
        transport=httpx.MockTransport(oidc_transport3),
        now_fn=now_fn3,
    )
    assert caller3 is None and token3 is None
    assert state_ttl[ui_auth.SESSION_COOKIE_CLEAR_KEY] is True
    assert store3.get_session(handle_ttl) is None


def test_api_client_evidence_multipart_upload_listing_and_binary_download():
    seen_requests: list[tuple[str, str, str | None, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(
            (
                request.method,
                request.url.path,
                request.url.query.decode("ascii") if request.url.query else None,
                request.headers.get("Authorization"),
            )
        )
        if request.method == "POST" and request.url.path == "/api/v1/refunds/42/evidence/files":
            ctype = request.headers.get("Content-Type", "")
            assert ctype.startswith("multipart/form-data")
            assert b"PNGDATA" in request.content
            return httpx.Response(
                201,
                json={
                    "attachment_id": 7,
                    "refund_id": 42,
                    "customer_id": 5,
                    "filename": "photo.png",
                    "content_type": "image/png",
                    "size_bytes": 15,
                    "sha256_hash": "a" * 64,
                    "uploaded_at": "2026-12-28T00:00:00Z",
                },
            )
        if request.method == "GET" and request.url.path == "/api/v1/refunds/42/evidence/files":
            return httpx.Response(
                200,
                json={"refund_id": 42, "attachments": [], "total": 0, "max_files_per_refund": 5},
            )
        if request.method == "GET" and request.url.path == "/api/v1/reviews/9/evidence":
            return httpx.Response(
                200,
                json={"refund_id": 42, "attachments": [{"attachment_id": 7}], "total": 1, "max_files_per_refund": 5},
            )
        if request.method == "GET" and request.url.path == "/api/v1/reviews/9/evidence/7/content":
            return httpx.Response(
                200,
                content=b"\x89PNG\r\n\x1a\nRAW",
                headers={
                    "Content-Type": "image/png",
                    "Content-Disposition": 'inline; filename="photo.png"',
                },
            )
        return httpx.Response(
            403,
            json={"error_code": "REVIEWER_ASSIGNMENT_MISMATCH", "message": "Forbidden"},
        )

    client = _mock_client(handler, token="secret-tok-ev")
    uploaded = client.upload_refund_evidence_file(
        42, filename="photo.png", content=b"PNGDATA", content_type="image/png"
    )
    assert uploaded["attachment_id"] == 7
    assert client.list_refund_evidence_files(42)["max_files_per_refund"] == 5
    assert client.list_review_evidence_files(9)["total"] == 1

    raw_bytes, mime, fname = client.download_review_evidence_file(9, 7, disposition="inline")
    assert raw_bytes == b"\x89PNG\r\n\x1a\nRAW"
    assert mime == "image/png"
    assert fname == "photo.png"

    with pytest.raises(ViraAPIError) as exc_dl:
        client.download_review_evidence_file(9, 999)
    assert exc_dl.value.status_code == 403
    assert exc_dl.value.error_code == "REVIEWER_ASSIGNMENT_MISMATCH"
    assert "secret-tok-ev" not in str(exc_dl.value)
    assert all(auth == "Bearer secret-tok-ev" for _, _, _, auth in seen_requests)
