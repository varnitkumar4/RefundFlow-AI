import re

import streamlit as st

from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.auth import (
    ROLE_LABELS,
    get_allowed_pages_for_role,
    get_auth_token,
    get_authenticated_caller,
    get_id_token,
    init_auth_state,
    login_with_oidc_code,
    login_with_token,
    logout,
    resolve_oidc_endpoints,
)
from src.ui.components import (
    apply_dashboard_styles,
    render_api_error,
    render_backend_health_banner,
    render_status_pill,
)
from src.ui.config import UIConfig
from src.ui.oidc import (
    OIDCAuthenticationError,
    allow_localhost_http_for_ui_env,
    build_authorization_url,
    build_logout_url,
    get_shared_pkce_store,
)
from src.ui.pages import (
    render_customer_portal,
    render_operations_dashboard,
    render_reconciliation_dashboard,
    render_reviewer_dashboard,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)
_OAUTH_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _sanitize_oauth_error_code(raw_error: object) -> str:
    candidate = str(raw_error or "").strip()
    if _OAUTH_ERROR_CODE_RE.fullmatch(candidate):
        return candidate
    return "invalid_or_unknown_error"


def _render_oidc_login(base_client: ViraAPIClient, config: UIConfig) -> None:
    """Render OIDC Authorization Code + PKCE login & callback handler."""
    params = st.query_params
    auth_error = params.get("error")
    code = params.get("code")
    state_param = params.get("state")

    if auth_error:
        safe_oauth_error = _sanitize_oauth_error_code(auth_error)
        logger.warning(
            "OIDC sign-in failed at stage=callback_error oauth_error=%s",
            safe_oauth_error,
        )
        st.query_params.clear()
        st.error("Identity provider sign-in was declined or returned an error.")
    elif code and state_param:
        st.query_params.clear()
        try:
            identity = login_with_oidc_code(
                api_client=base_client,
                code=str(code),
                state=str(state_param),
                config=config,
                session_state=st.session_state,
            )
        except (OIDCAuthenticationError, ValueError) as oidc_err:
            logger.warning(
                "OIDC sign-in failed at stage=oidc_callback exc=%s",
                type(oidc_err).__name__,
            )
            st.error(str(oidc_err))
        except ViraAPIError as api_err:
            logger.warning(
                "OIDC sign-in failed at stage=backend_auth_me exc=%s status=%s code=%s",
                type(api_err).__name__,
                api_err.status_code,
                api_err.error_code,
            )
            render_api_error(api_err)
        else:
            st.success(f"Signed in as `{identity.get('caller_id')}` ({identity.get('role')}).")
            st.rerun()
            return

    st.markdown(
        """
        <div class="vira-card">
            <div style="font-size:1.05rem;font-weight:600;margin-bottom:0.35rem;">
                Enterprise Single Sign-On
            </div>
            <div class="vira-muted" style="margin-bottom:0.75rem;">
                Authenticate securely via OpenID Connect (Authorization Code + PKCE S256).
                Your role and permissions are verified authoritatively by FastAPI (<code>GET /api/v1/auth/me</code>).
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:0.4rem;">
                <span class="vira-pill vira-pill-accent">PKCE S256</span>
                <span class="vira-pill vira-pill-success">Mandatory HITL Controls</span>
                <span class="vira-pill vira-pill-neutral">Server-Verified RBAC</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    try:
        endpoints = resolve_oidc_endpoints(config)
        pending = get_shared_pkce_store().create(redirect_uri=config.oidc_redirect_uri)
        login_url = build_authorization_url(
            authorization_endpoint=endpoints.authorization_endpoint,
            client_id=config.oidc_client_id or "",
            pending=pending,
            scopes=config.oidc_scopes,
            allow_localhost_http=allow_localhost_http_for_ui_env(),
        )
    except (OIDCAuthenticationError, ValueError) as cfg_err:
        logger.warning(
            "OIDC sign-in unavailable at stage=login_url_setup exc=%s",
            type(cfg_err).__name__,
        )
        st.error(f"OIDC login is unavailable: {cfg_err}")
    else:
        st.link_button(
            "Sign in with Single Sign-On (OIDC + PKCE)",
            login_url,
            type="primary",
            use_container_width=True,
        )


def main() -> None:
    """Entry point for the VIRA AI Streamlit application."""
    st.set_page_config(
        page_title="VIRA AI | RefundFlow AI",
        page_icon="🛡️",
        layout="wide",
    )
    apply_dashboard_styles()
    init_auth_state(st.session_state)

    config = UIConfig.from_env()
    base_client = ViraAPIClient(config=config)

    st.sidebar.markdown(
        """
        <div class="vira-sidebar-brand">
            <div class="vira-sidebar-title">🛡️ VIRA AI</div>
            <div class="vira-sidebar-sub">RefundFlow Resolution Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_backend_health_banner(base_client)
    st.sidebar.divider()

    caller = get_authenticated_caller(st.session_state)
    token = get_auth_token(st.session_state)

    if caller is None or token is None:
        _, center_col, _ = st.columns([0.75, 2.2, 0.75])
        with center_col:
            st.title("VIRA AI – RefundFlow AI")
            st.caption(
                "Intelligent Refund Resolution Platform with Mandatory Human-in-the-Loop Governance"
            )
            pending_rp_logout = st.session_state.pop("_vira_pending_rp_logout_url", None)
            if pending_rp_logout:
                st.info("Signed out locally. Complete identity provider session logout below if desired:")
                st.link_button("Finish Single Sign-Out", str(pending_rp_logout))

            if config.is_oidc_enabled:
                _render_oidc_login(base_client, config)
                return

            st.markdown(
                """
                <div class="vira-card">
                    <div style="font-size:1.02rem;font-weight:600;margin-bottom:0.3rem;">
                        Development Bearer Authentication
                    </div>
                    <div class="vira-muted">
                        Sign in with a backend-issued Bearer token. Role and access boundaries are
                        enforced server-side via <code>GET /api/v1/auth/me</code>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.warning(
                "Development Authentication Notice: `DevTokenAuthenticator` is strictly for local development "
                "and automated testing — never for production deployments."
            )

            with st.form("vira_login_form"):
                raw_token = st.text_input(
                    "Development Bearer Token",
                    type="password",
                    placeholder="Enter token configured in VIRA_DEV_TOKENS_JSON...",
                )
                submit_login = st.form_submit_button("Sign In", type="primary", use_container_width=True)

            if submit_login:
                try:
                    identity = login_with_token(
                        api_client=base_client,
                        token=raw_token,
                        session_state=st.session_state,
                    )
                except ValueError as val_err:
                    st.error(str(val_err))
                except ViraAPIError as api_err:
                    render_api_error(api_err)
                else:
                    st.success(f"Signed in as `{identity.get('caller_id')}` ({identity.get('role')}).")
                    st.rerun()
        return

    role = str(caller.get("role") or "")
    allowed_pages = get_allowed_pages_for_role(role)

    st.sidebar.markdown(
        '<div class="vira-role-label">Authenticated Session</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(f"**Caller:** `{caller.get('caller_id')}`")
    st.sidebar.markdown(f"**Verified Role:** `{role}`")
    if caller.get("is_dev_auth"):
        st.sidebar.markdown(
            '<span class="vira-pill vira-pill-warning">Auth Mode · Dev Token</span>',
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.markdown(
            '<span class="vira-pill vira-pill-success">Auth Mode · OIDC JWT</span>',
            unsafe_allow_html=True,
        )

    if not allowed_pages:
        st.error("No permitted dashboard is available for your role.")
        if st.sidebar.button("Sign Out"):
            logout(st.session_state)
            st.rerun()
        return

    st.sidebar.divider()
    page_key = st.sidebar.radio(
        "Workspace",
        options=list(allowed_pages),
        format_func=lambda k: ROLE_LABELS.get(role, k),
    )

    if st.sidebar.button("Sign Out", use_container_width=True):
        id_token_hint = get_id_token(st.session_state)
        logout(st.session_state)
        if config.is_oidc_enabled:
            try:
                ep = resolve_oidc_endpoints(config)
                rp_logout_url = build_logout_url(
                    end_session_endpoint=ep.end_session_endpoint,
                    post_logout_redirect_uri=config.oidc_redirect_uri,
                    client_id=config.oidc_client_id,
                    id_token_hint=id_token_hint,
                    allow_localhost_http=allow_localhost_http_for_ui_env(),
                )
                if rp_logout_url:
                    st.session_state["_vira_pending_rp_logout_url"] = rp_logout_url
            except OIDCAuthenticationError:
                pass
        st.rerun()

    authed_client = base_client.with_token(token)

    try:
        if page_key == "customer_portal":
            render_customer_portal(client=authed_client, caller=caller, config=config)
        elif page_key == "reviewer_dashboard":
            render_reviewer_dashboard(client=authed_client, caller=caller)
        elif page_key == "reconciliation_dashboard":
            render_reconciliation_dashboard(client=authed_client, caller=caller)
        elif page_key == "operations_dashboard":
            render_operations_dashboard(client=authed_client, caller=caller)
        else:
            st.error("Unauthorized workspace selection.")
    except ViraAPIError as exc:
        if exc.is_unauthorized:
            logout(st.session_state)
            st.error("Session credentials expired or rejected by backend. Please sign in again.")
        else:
            render_api_error(exc)
