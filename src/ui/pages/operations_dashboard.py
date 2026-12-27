"""Restricted aggregate-only Operations Dashboard for authorized admin callers."""

from typing import Any

import streamlit as st

from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.components import (
    render_api_error,
    render_key_value_grid,
    render_page_banner,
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

    col_top_a, col_top_b = st.columns([3, 1])
    try:
        summary = client.get_ops_summary()
    except ViraAPIError as exc:
        render_api_error(exc)
        return

    env = summary.get("environment", "unknown")
    auth_mode = summary.get("auth_mode", "unknown")
    with col_top_a:
        st.info(f"Environment: `{env}` | Auth Mode: `{auth_mode}`")
    with col_top_b:
        if st.button("Refresh Operational Telemetry", use_container_width=True):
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

    if st.button("Retry Pending / Failed Alert Deliveries", type="primary"):
        try:
            rec = client.recover_ops_alerts(limit=25)
        except ViraAPIError as exc:
            render_api_error(exc)
        else:
            st.success(
                f"Alert recovery finished: claimed={rec.get('claimed_count')}, "
                f"delivered={rec.get('delivered_count')}, failed={rec.get('failed_count')}, "
                f"exhausted={rec.get('exhausted_count')}"
            )

    st.divider()
    st.subheader("Rate-Limit Window Maintenance")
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
        run_cleanup = st.form_submit_button("Prune Expired Rate-Limit Rows", type="primary")

    if run_cleanup:
        try:
            res = client.trigger_rate_limit_cleanup(
                retention_seconds=retention_seconds,
                batch_size=batch_size,
            )
        except ViraAPIError as exc:
            render_api_error(exc)
        else:
            st.success(
                f"Cleanup finished: deleted={res.get('deleted_count')} "
                f"(cutoff={res.get('cutoff_window')}, skipped_locked={res.get('skipped_locked')})"
            )
