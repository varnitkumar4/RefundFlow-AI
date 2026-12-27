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
    apply_login_styles,
    render_api_error,
    render_backend_health_banner,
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
        st.error("Sign-in is temporarily unavailable. Please try again shortly.")
    else:
        st.link_button(
            "Continue with VIRA AI",
            login_url,
            type="primary",
            use_container_width=True,
        )


def _render_login_hero() -> None:
    """Render the left-side branding, headline, and AI refund visual illustration."""
    st.markdown(
        """
        <div class="vira-login-hero">
            <div class="vira-brand-lockup">
                <div class="vira-shield-badge" aria-hidden="true">
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <defs>
                            <linearGradient id="viraShieldGrad" x1="4" y1="2" x2="20" y2="22" gradientUnits="userSpaceOnUse">
                                <stop offset="0%" stop-color="#38bdf8"/>
                                <stop offset="55%" stop-color="#818cf8"/>
                                <stop offset="100%" stop-color="#c084fc"/>
                            </linearGradient>
                        </defs>
                        <path d="M12 2.5L4.5 5.8V11.4C4.5 16.4 7.7 20.9 12 22.3C16.3 20.9 19.5 16.4 19.5 11.4V5.8L12 2.5Z" stroke="url(#viraShieldGrad)" stroke-width="1.8" fill="rgba(99,102,241,0.18)"/>
                        <path d="M9.2 12.1L11.1 14L15.1 9.9" stroke="#67e8f9" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                </div>
                <div>
                    <div class="vira-brand-name">VIRA AI</div>
                    <div class="vira-brand-tag">RefundFlow AI</div>
                </div>
            </div>
            <h1 class="vira-hero-title">Smart, transparent refund resolution.</h1>
            <p class="vira-hero-sub">
                Submit refund requests, share evidence, and track every step with AI-assisted clarity.
            </p>
            <div class="vira-hero-visual" aria-hidden="true">
                <svg width="100%" height="92" viewBox="0 0 420 92" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <linearGradient id="viraLineGrad" x1="24" y1="46" x2="396" y2="46" gradientUnits="userSpaceOnUse">
                            <stop offset="0%" stop-color="#38bdf8"/>
                            <stop offset="50%" stop-color="#6366f1"/>
                            <stop offset="100%" stop-color="#a855f7"/>
                        </linearGradient>
                    </defs>
                    <path d="M36 46 H196 M224 46 H384" stroke="url(#viraLineGrad)" stroke-width="2" stroke-dasharray="5 5" opacity="0.85"/>
                    <circle cx="36" cy="46" r="16" fill="rgba(56,189,248,0.14)" stroke="#38bdf8" stroke-width="1.5"/>
                    <path d="M30 46L34 50L42 42" stroke="#67e8f9" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
                    <circle cx="210" cy="46" r="24" fill="rgba(99,102,241,0.22)" stroke="#818cf8" stroke-width="1.75"/>
                    <path d="M210 34L213 42L221 45L213 48L210 56L207 48L199 45L207 42L210 34Z" fill="#c7d2fe"/>
                    <circle cx="384" cy="46" r="16" fill="rgba(168,85,247,0.16)" stroke="#c084fc" stroke-width="1.5"/>
                    <circle cx="384" cy="46" r="5" fill="#e9d5ff"/>
                </svg>
                <div class="vira-hero-flow">
                    <div class="vira-flow-node">
                        <div class="vira-flow-dot" style="background:#38bdf8;"></div>
                        <div class="vira-flow-label">Request</div>
                        <div class="vira-flow-caption">Guided intake</div>
                    </div>
                    <div class="vira-flow-node">
                        <div class="vira-flow-dot" style="background:#818cf8;"></div>
                        <div class="vira-flow-label">AI Check</div>
                        <div class="vira-flow-caption">Instant review</div>
                    </div>
                    <div class="vira-flow-node">
                        <div class="vira-flow-dot" style="background:#c084fc;"></div>
                        <div class="vira-flow-label">Updates</div>
                        <div class="vira-flow-caption">Clear timeline</div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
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

    caller = get_authenticated_caller(st.session_state)
    token = get_auth_token(st.session_state)

    if caller is None or token is None:
        apply_login_styles()
        service_unavailable = False
        try:
            base_client.health()
        except ViraAPIError:
            service_unavailable = True

        left_col, right_col = st.columns([1.15, 1.0], gap="large", vertical_alignment="center")
        with left_col:
            _render_login_hero()

        with right_col:
            with st.container(border=True):
                st.markdown(
                    """
                    <div class="vira-auth-header">
                        <div class="vira-auth-badge">🛡️ VIRA AI Account</div>
                        <h2 class="vira-auth-title">Welcome Back</h2>
                        <p class="vira-auth-sub">Sign in to manage your refunds.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if service_unavailable:
                    st.warning("Service Unavailable: Please try again in a moment.")

                pending_rp_logout = st.session_state.pop("_vira_pending_rp_logout_url", None)
                if pending_rp_logout:
                    st.info("You have signed out. Complete provider sign-out below if needed.")
                    st.link_button("Finish Sign-Out", str(pending_rp_logout), use_container_width=True)

                if config.is_oidc_enabled:
                    _render_oidc_login(base_client, config)
                    return

                st.caption("Developer Token Mode")
                with st.form("vira_login_form"):
                    raw_token = st.text_input(
                        "Development Bearer Token",
                        type="password",
                        placeholder="Enter development bearer token...",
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
        """
        <div class="vira-sidebar-brand">
            <div class="vira-sidebar-title">🛡️ VIRA AI</div>
            <div class="vira-sidebar-sub">RefundFlow Resolution Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if role != "customer":
        render_backend_health_banner(base_client)
    st.sidebar.divider()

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
