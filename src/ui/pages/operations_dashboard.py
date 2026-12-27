"""Restricted aggregate-only Operations Dashboard for authorized admin callers."""

from typing import Any

import streamlit as st

from src.ui.api_client import ViraAPIClient, ViraAPIError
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


def render_operations_dashboard(
    *,
    client: ViraAPIClient,
    caller: dict[str, Any],
) -> None:
    """Render strictly aggregate operational health, metrics, alerts, and maintenance."""
    if str(caller.get("role") or "") != "admin":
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
