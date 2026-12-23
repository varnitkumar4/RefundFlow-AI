import streamlit as st

from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.auth import (
    ROLE_LABELS,
    get_allowed_pages_for_role,
    get_auth_token,
    get_authenticated_caller,
    init_auth_state,
    login_with_token,
    logout,
)
from src.ui.components import (
    apply_dashboard_styles,
    render_api_error,
    render_backend_health_banner,
)
from src.ui.config import UIConfig
from src.ui.pages import (
    render_customer_portal,
    render_operations_dashboard,
    render_reconciliation_dashboard,
    render_reviewer_dashboard,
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

    st.sidebar.title("VIRA AI Console")
    st.sidebar.caption("FastAPI-backed Refund Resolution UI")
    render_backend_health_banner(base_client)
    st.sidebar.divider()

    caller = get_authenticated_caller(st.session_state)
    token = get_auth_token(st.session_state)

    if caller is None or token is None:
        st.title("VIRA AI – RefundFlow AI")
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
        logout(st.session_state)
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
