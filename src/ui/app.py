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


def _render_oidc_login(base_client: ViraAPIClient, config: UIConfig) -> None:
    """Render Keycloak / OIDC Authorization Code + PKCE login & callback handler."""
    params = st.query_params
    auth_error = params.get("error")
    code = params.get("code")
    state_param = params.get("state")

    if auth_error:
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
            st.error(str(oidc_err))
        except ViraAPIError as api_err:
            render_api_error(api_err)
        else:
            st.success(f"Signed in as `{identity.get('caller_id')}` ({identity.get('role')}).")
            st.rerun()
            return

    st.write(
        "Sign in with **Keycloak OpenID Connect (Authorization Code + PKCE)**. "
        "Your identity and role permissions are verified authoritatively by FastAPI (`GET /api/v1/auth/me`)."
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
        st.error(f"OIDC login is unavailable: {cfg_err}")
    else:
        st.link_button("Sign in with Keycloak (OIDC + PKCE)", login_url, type="primary")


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

    st.sidebar.title("VIRA AI Console")
    st.sidebar.caption("FastAPI-backed Refund Resolution UI")
    render_backend_health_banner(base_client)
    st.sidebar.divider()

    caller = get_authenticated_caller(st.session_state)
    token = get_auth_token(st.session_state)

    if caller is None or token is None:
        st.title("VIRA AI – RefundFlow AI")
        pending_rp_logout = st.session_state.pop("_vira_pending_rp_logout_url", None)
        if pending_rp_logout:
            st.info("Signed out locally. Complete Keycloak session logout below if desired:")
            st.link_button("Finish Keycloak Sign Out", str(pending_rp_logout))
        if config.is_oidc_enabled:
            _render_oidc_login(base_client, config)
            return

        st.write(
            "Sign in with a backend-issued **development/test Bearer token**. "
            "Your role and dashboard permissions are verified authoritatively by FastAPI (`GET /api/v1/auth/me`)."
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
            submit_login = st.form_submit_button("Sign In", type="primary")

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

    st.sidebar.markdown(f"**Caller:** `{caller.get('caller_id')}`")
    st.sidebar.markdown(f"**Verified Role:** `{role}`")
    if caller.get("is_dev_auth"):
        st.sidebar.caption("Auth Mode: DevTokenAuthenticator (dev/test only)")
    else:
        st.sidebar.caption("Auth Mode: OIDC / Keycloak JWT")

    if not allowed_pages:
        st.error("No permitted dashboard is available for your role.")
        if st.sidebar.button("Sign Out"):
            logout(st.session_state)
            st.rerun()
        return

    page_key = st.sidebar.radio(
        "Workspace",
        options=list(allowed_pages),
        format_func=lambda k: ROLE_LABELS.get(role, k),
    )

    if st.sidebar.button("Sign Out"):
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
