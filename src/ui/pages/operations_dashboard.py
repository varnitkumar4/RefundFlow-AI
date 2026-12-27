"""Restricted Operations, Telemetry, and Security Login Activity Dashboard for admin callers."""

from datetime import date, datetime, time, timezone
from typing import Any

import streamlit as st

from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.auth import get_caller_roles
from src.ui.components import (
    bump_action_generation,
    finish_ui_action,
    get_action_key,
    is_action_busy,
    render_api_error,
    render_flash_feedback,
    render_key_value_grid,
    render_page_banner,
    set_flash_feedback,
    try_begin_action,
)


def _counts_to_rows(counts: dict[str, Any] | None, label: str) -> list[dict[str, Any]]:
    if not counts:
        return []
    return [{label: k, "Count": v} for k, v in counts.items()]


def build_login_activity_query_params(
    *,
    limit: int = 25,
    offset: int = 0,
    use_date_range: bool = False,
    start_date: date | None = None,
    end_date: date | None = None,
    email: str | None = None,
    role: str = "all",
    event_type: str = "all",
    outcome: str = "all",
) -> dict[str, Any]:
    """Validate and serialize Admin Login Activity filter parameters safely."""
    start_iso: str | None = None
    end_iso: str | None = None
    if use_date_range:
        if start_date is not None and end_date is not None and start_date > end_date:
            raise ValueError("Start Date must be earlier than or equal to End Date.")
        if start_date is not None:
            start_iso = datetime.combine(start_date, time.min, tzinfo=timezone.utc).isoformat()
        if end_date is not None:
            end_iso = datetime.combine(end_date, time.max, tzinfo=timezone.utc).isoformat()

    clean_email = email.strip() if isinstance(email, str) and email.strip() else None
    return {
        "limit": max(1, min(200, int(limit))),
        "offset": max(0, int(offset)),
        "start_date": start_iso,
        "end_date": end_iso,
        "email": clean_email,
        "role": None if role == "all" else role,
        "event_type": None if event_type == "all" else event_type,
        "outcome": None if outcome == "all" else outcome,
    }


def format_login_activity_rows(items: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Format sanitized backend login audit items into display table rows."""
    if not items:
        return []
    rows: list[dict[str, Any]] = []
    for item in items:
        rows.append(
            {
                "Time (UTC)": str(item.get("occurred_at") or "-")[:19].replace("T", " "),
                "User Name": item.get("display_name") or item.get("reviewer_id") or item.get("caller_id") or "-",
                "Email": item.get("email") or "-",
                "Role": item.get("role") or "unknown",
                "Event": item.get("event_type") or "-",
                "Provider": item.get("auth_provider") or "unknown",
                "Outcome": str(item.get("outcome") or "-").upper(),
                "Details / Reason": item.get("failure_reason") or ("Signed out" if item.get("event_type") == "logout" else "-"),
                "Correlation ID": item.get("request_id") or "-",
            }
        )
    return rows


def render_login_activity_section(*, client: ViraAPIClient) -> None:
    """Render paginated, filtered Authentication & Login Activity audit view for admins."""
    st.subheader("Login Activity & Security Audit")
    st.caption(
        "Immutable backend authentication audit trail (tokens, passwords, and secrets are never stored or exposed)."
    )

    f1, f2, f3, f4 = st.columns(4)
    email_filter = f1.text_input(
        "User Email (contains)",
        key="ops_login_email_filter",
        placeholder="user@example.com",
        max_chars=255,
    )
    role_filter = f2.selectbox(
        "Role",
        options=["all", "customer", "human_reviewer", "finance_reviewer", "admin", "unknown"],
        key="ops_login_role_filter",
    )
    event_filter = f3.selectbox(
        "Event Type",
        options=["all", "login_success", "login_failure", "logout", "session_expired", "token_refresh"],
        key="ops_login_event_filter",
    )
    outcome_filter = f4.selectbox(
        "Outcome",
        options=["all", "success", "failure"],
        key="ops_login_outcome_filter",
    )

    d1, d2, d3, d4 = st.columns([1.1, 1.1, 1.1, 0.9])
    use_dates = d1.checkbox("Filter UTC Date Range", value=False, key="ops_login_use_dates")
    today_utc = datetime.now(timezone.utc).date()
    start_val = d2.date_input(
        "From Date (UTC)",
        value=today_utc,
        disabled=not use_dates,
        key="ops_login_start_date",
    )
    end_val = d3.date_input(
        "To Date (UTC)",
        value=today_utc,
        disabled=not use_dates,
        key="ops_login_end_date",
    )
    page_size = int(
        d4.selectbox(
            "Page Size",
            options=[25, 50, 100],
            key="ops_login_page_size",
        )
    )

    offset_key = "ops_login_activity_offset"
    filter_sig = (
        email_filter.strip().lower(),
        role_filter,
        event_filter,
        outcome_filter,
        bool(use_dates),
        str(start_val) if use_dates else "",
        str(end_val) if use_dates else "",
        page_size,
    )
    if st.session_state.get("ops_login_filter_sig") != filter_sig:
        st.session_state["ops_login_filter_sig"] = filter_sig
        st.session_state[offset_key] = 0

    current_offset = max(0, int(st.session_state.get(offset_key, 0) or 0))
    try:
        query_params = build_login_activity_query_params(
            limit=page_size,
            offset=current_offset,
            use_date_range=bool(use_dates),
            start_date=start_val if isinstance(start_val, date) else None,
            end_date=end_val if isinstance(end_val, date) else None,
            email=email_filter,
            role=role_filter,
            event_type=event_filter,
            outcome=outcome_filter,
        )
    except ValueError as val_err:
        st.warning(str(val_err))
        return

    with st.spinner("Loading login activity audit logs..."):
        try:
            activity_data = client.list_login_activity(**query_params)
        except ViraAPIError as exc:
            if exc.is_unauthorized:
                raise
            render_api_error(exc)
            return

    summary = activity_data.get("summary") or {}
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Successful Logins", int(summary.get("total_successful_logins") or 0))
    m2.metric("Failed Login Attempts", int(summary.get("total_failed_logins") or 0))
    m3.metric("Recent Active Users (24h)", int(summary.get("recent_active_users_24h") or 0))
    m4.metric(
        "Logouts / Expiries",
        int(summary.get("total_logouts") or 0) + int(summary.get("total_session_expiries") or 0),
    )

    items = list(activity_data.get("items") or [])
    total = int(activity_data.get("total") or 0)
    has_more = bool(activity_data.get("has_more"))
    rows = format_login_activity_rows(items)
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("No login activity records match the selected filters.")

    p1, p2, p3 = st.columns([1.6, 0.7, 0.7])
    shown_start = current_offset + 1 if total > 0 and items else 0
    shown_end = current_offset + len(items)
    p1.caption(f"Showing {shown_start}-{shown_end} of {total} login activity event(s).")

    prev_key = "ops_login_prev_page"
    if p2.button(
        "Previous Page",
        key=get_action_key(prev_key),
        disabled=(current_offset <= 0) or is_action_busy(prev_key),
        use_container_width=True,
    ):
        if try_begin_action(prev_key):
            try:
                st.session_state[offset_key] = max(0, current_offset - page_size)
            finally:
                finish_ui_action(prev_key)
            st.rerun()

    next_key = "ops_login_next_page"
    if p3.button(
        "Next Page",
        key=get_action_key(next_key),
        disabled=(not has_more) or is_action_busy(next_key),
        use_container_width=True,
    ):
        if try_begin_action(next_key):
            try:
                st.session_state[offset_key] = current_offset + page_size
            finally:
                finish_ui_action(next_key)
            st.rerun()


def render_operations_dashboard(
    *,
    client: ViraAPIClient,
    caller: dict[str, Any],
) -> None:
    """Render strictly aggregate operational health, metrics, alerts, and maintenance."""
    if "admin" not in get_caller_roles(caller):
        st.error("Access denied: authorized admin role required.")
        return

    st.title("Operations & Observability Dashboard")
    render_page_banner(
        f"Aggregate operational telemetry only (zero customer PII) · Operator: {caller.get('caller_id')}",
        pill_text="Admin Telemetry",
        pill_tone="accent",
    )

    ops_flash_slot = st.empty()
    with ops_flash_slot.container():
        render_flash_feedback(scope="ops")
    col_top_a, col_top_b = st.columns([3, 1])
    with st.spinner("Loading operational telemetry..."):
        try:
            summary = client.get_ops_summary()
        except ViraAPIError as exc:
            if exc.is_unauthorized:
                raise
            render_api_error(exc)
            return

    env = summary.get("environment", "unknown")
    auth_mode = summary.get("auth_mode", "unknown")
    with col_top_a:
        st.info(f"Environment: `{env}` | Auth Mode: `{auth_mode}`")
    with col_top_b:
        refresh_slot = st.empty()
        if refresh_slot.button(
            "Refresh Operational Telemetry",
            key=get_action_key("ops_refresh"),
            use_container_width=True,
            disabled=is_action_busy("ops_refresh"),
        ):
            if try_begin_action("ops_refresh"):
                next_gen = bump_action_generation("ops_refresh")
                refresh_slot.button(
                    "Refresh Operational Telemetry",
                    key=f"ops_refresh_busy_{next_gen}",
                    use_container_width=True,
                    disabled=True,
                )
                with st.spinner("Refreshing operational telemetry..."):
                    finish_ui_action("ops_refresh")
                    set_flash_feedback("info", "Operational telemetry refreshed.", scope="ops")
                st.rerun()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Refunds", int(summary.get("total_refunds") or 0))
    col2.metric("Pending Human Reviews", int(summary.get("pending_human_reviews") or 0))
    col3.metric(
        "Overdue Reconciliation Cases",
        int(summary.get("overdue_reconciliation_count") or 0),
    )
    alerts = summary.get("recent_alerts") or []
    col4.metric("Recent Operational Alerts", len(alerts))

    st.divider()
    st.subheader("Subsystem Readiness & Connection Pools")
    api_health = summary.get("api_health") or {}
    h1, h2, h3, h4, h5, h6 = st.columns(6)
    h1.metric("Readiness", str(api_health.get("status", "unknown")).upper())
    h2.metric("PostgreSQL", "OK" if api_health.get("db_ok") else "DOWN")
    h3.metric("Checkpointer", "OK" if api_health.get("checkpointer_ok") else "DOWN")
    h4.metric("Thread Store", "OK" if api_health.get("thread_store_ok") else "DOWN")
    h5.metric("ChromaDB", "OK" if api_health.get("chroma_ok") else "DOWN")
    h6.metric("Rate Limiter", "OK" if api_health.get("rate_limiter_ok") else "DOWN")

    pool_stats = summary.get("pool_stats") or {}
    if pool_stats:
        render_key_value_grid([(str(k), v) for k, v in pool_stats.items()])

    st.divider()
    st.subheader("Aggregate Domain Counts")
    c_a, c_b = st.columns(2)
    with c_a:
        st.markdown("**Refund Statuses**")
        refund_rows = _counts_to_rows(summary.get("refund_status_counts"), "Refund Status")
        if refund_rows:
            st.dataframe(refund_rows, use_container_width=True, hide_index=True)
        else:
            st.caption("No refund status aggregates recorded.")

        st.markdown("**Payment Attempt Outcomes**")
        attempt_rows = _counts_to_rows(summary.get("payment_attempt_counts"), "Attempt Outcome")
        if attempt_rows:
            st.dataframe(attempt_rows, use_container_width=True, hide_index=True)
        else:
            st.caption("No payment attempt aggregates recorded.")

    with c_b:
        st.markdown("**Reconciliation Case Statuses**")
        recon_rows = _counts_to_rows(summary.get("reconciliation_status_counts"), "Case Status")
        if recon_rows:
            st.dataframe(recon_rows, use_container_width=True, hide_index=True)
        else:
            st.caption("No reconciliation case aggregates recorded.")

        st.markdown("**Notification Delivery Statuses**")
        notif_rows = _counts_to_rows(summary.get("notification_status_counts"), "Delivery Status")
        if notif_rows:
            st.dataframe(notif_rows, use_container_width=True, hide_index=True)
        else:
            st.caption("No notification aggregates recorded.")

    st.divider()
    st.subheader("AI Agent Execution Reliability")
    agent_metrics = summary.get("agent_metrics") or []
    if agent_metrics:
        st.dataframe(agent_metrics, use_container_width=True, hide_index=True)
    else:
        st.caption("No AI agent executions recorded in this worker since startup.")

    st.divider()
    st.subheader("Recent Deduplicated Operational Alerts")
    if alerts:
        st.dataframe(alerts, use_container_width=True, hide_index=True)
    else:
        st.caption("No active operational alerts.")

    retry_key = "ops_retry_alerts"
    retry_slot = st.empty()
    if retry_slot.button(
        "Retry Pending / Failed Alert Deliveries",
        key=get_action_key(retry_key),
        type="primary",
        disabled=is_action_busy(retry_key),
    ):
        if not try_begin_action(retry_key):
            st.warning("Alert delivery recovery is already in progress.")
        else:
            next_gen = bump_action_generation(retry_key)
            retry_slot.button(
                "Retry Pending / Failed Alert Deliveries",
                key=f"{retry_key}_busy_{next_gen}",
                type="primary",
                disabled=True,
            )
            rec_data: dict[str, Any] | None = None
            rec_exc: ViraAPIError | None = None
            with st.spinner("Retrying pending and failed alert deliveries..."):
                try:
                    rec_data = client.recover_ops_alerts(limit=25)
                except ViraAPIError as exc:
                    if exc.is_unauthorized:
                        raise
                    rec_exc = exc
                finally:
                    finish_ui_action(retry_key)
                    retry_slot.button(
                        "Retry Pending / Failed Alert Deliveries",
                        key=get_action_key(retry_key),
                        type="primary",
                        disabled=False,
                    )

            if rec_exc is not None:
                render_api_error(rec_exc)
            elif rec_data is not None:
                st.success(
                    f"Alert recovery finished: claimed={rec_data.get('claimed_count')}, "
                    f"delivered={rec_data.get('delivered_count')}, failed={rec_data.get('failed_count')}, "
                    f"exhausted={rec_data.get('exhausted_count')}"
                )

    st.divider()
    st.subheader("Rate-Limit Window Maintenance")
    cleanup_key = "ops_rate_limit_cleanup"
    with st.form("rate_limit_cleanup_form"):
        f_col1, f_col2 = st.columns(2)
        retention_seconds = int(
            f_col1.number_input(
                "Retention Window (seconds)",
                min_value=60,
                max_value=604800,
                value=3600,
                step=60,
            )
        )
        batch_size = int(
            f_col2.number_input(
                "Bounded Batch Size",
                min_value=1,
                max_value=5000,
                value=500,
                step=50,
            )
        )
        cleanup_slot = st.empty()
        run_cleanup = cleanup_slot.form_submit_button(
            "Prune Expired Rate-Limit Rows",
            key=get_action_key(cleanup_key),
            type="primary",
            disabled=is_action_busy(cleanup_key),
        )

    if run_cleanup:
        if not try_begin_action(cleanup_key):
            st.warning("Rate-limit cleanup is already in progress.")
        else:
            next_gen = bump_action_generation(cleanup_key)
            cleanup_slot.form_submit_button(
                "Prune Expired Rate-Limit Rows",
                key=f"{cleanup_key}_busy_{next_gen}",
                type="primary",
                disabled=True,
            )
            cleanup_res: dict[str, Any] | None = None
            cleanup_exc: ViraAPIError | None = None
            with st.spinner("Pruning expired rate-limit records..."):
                try:
                    cleanup_res = client.trigger_rate_limit_cleanup(
                        retention_seconds=retention_seconds,
                        batch_size=batch_size,
                    )
                except ViraAPIError as exc:
                    if exc.is_unauthorized:
                        raise
                    cleanup_exc = exc
                finally:
                    finish_ui_action(cleanup_key)
                    cleanup_slot.form_submit_button(
                        "Prune Expired Rate-Limit Rows",
                        key=get_action_key(cleanup_key),
                        type="primary",
                        disabled=False,
                    )

            if cleanup_exc is not None:
                render_api_error(cleanup_exc)
            elif cleanup_res is not None:
                st.success(
                    f"Cleanup finished: deleted={cleanup_res.get('deleted_count')} "
                    f"(cutoff={cleanup_res.get('cutoff_window')}, skipped_locked={cleanup_res.get('skipped_locked')})"
                )

    st.divider()
    render_login_activity_section(client=client)
