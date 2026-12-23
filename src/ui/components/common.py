from typing import Any

import streamlit as st

from src.ui.api_client import ViraAPIClient, ViraAPIError

_STATUS_BADGE_MAP: dict[str, tuple[str, str]] = {
    "healthy": ("🟢", "Healthy"),
    "degraded": ("🟡", "Degraded"),
    "unhealthy": ("🔴", "Unhealthy"),
    "pending": ("🟡", "Pending"),
    "under_review": ("🔵", "Under Review"),
    "pending_approval": ("🟣", "Pending Human Approval"),
    "awaiting_human_approval": ("🟣", "Awaiting Human Approval"),
    "manual_review_required": ("🟠", "Manual Review Required"),
    "awaiting_evidence": ("🟠", "Awaiting Evidence"),
    "awaiting_customer_evidence": ("🟠", "Awaiting Evidence"),
    "approved": ("🟢", "Approved"),
    "executed": ("🟢", "Executed"),
    "completed": ("🟢", "Completed"),
    "refunded": ("🟢", "Refunded"),
    "payment_succeeded": ("🟢", "Payment Succeeded"),
    "failed": ("🔴", "Failed"),
    "rejected": ("🔴", "Rejected"),
    "manual_reconciliation": ("🟠", "Manual Reconciliation"),
    "manual_reconciliation_required": ("🟠", "Manual Reconciliation Required"),
    "escalated": ("🔴", "Escalated to Finance"),
    "escalated_to_finance": ("🔴", "Escalated to Finance"),
    "open": ("🟡", "Open"),
    "assigned": ("🔵", "Assigned"),
    "investigating": ("🟣", "Investigating"),
    "resolved": ("🟢", "Resolved"),
}


def apply_dashboard_styles() -> None:
    """Apply clean, consistent SaaS spacing and badge styling using lightweight CSS."""
    st.markdown(
        """
        <style>
        .vira-card {
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.75rem;
            background-color: rgba(250, 250, 252, 0.04);
        }
        .vira-muted {
            color: #6b7280;
            font-size: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_status_badge(status_value: str | None) -> str:
    if not status_value:
        return "⚪ Unknown"
    key = status_value.strip().lower()
    icon, label = _STATUS_BADGE_MAP.get(key, ("⚪", status_value.replace("_", " ").title()))
    return f"{icon} {label}"


def render_api_error(exc: ViraAPIError) -> None:
    """Render a structured API error cleanly without exposing raw tokens or stack traces."""
    st.error(f"**{exc.error_code}:** {exc.message}")
    if exc.details:
        with st.expander("Validation / Error Details", expanded=False):
            for item in exc.details:
                st.write(f"- {item}")


def render_backend_health_banner(client: ViraAPIClient) -> dict[str, Any] | None:
    """Fetch GET /health safely for the sidebar status card."""
    try:
        health = client.health()
        status_val = str(health.get("status", "unknown"))
        st.sidebar.markdown(f"**API Status:** {format_status_badge(status_val)}")
        st.sidebar.caption(
            f"DB: {'OK' if health.get('db_ok') else 'Down'} | "
            f"Chroma: {health.get('chroma_chunks', 0)} chunks | "
            f"Checkpointer: `{health.get('checkpointer_type', 'unknown')}`"
        )
        return health
    except ViraAPIError as exc:
        st.sidebar.markdown("**API Status:** 🔴 Unavailable")
        st.sidebar.caption(f"{exc.error_code}: {exc.message}")
        return None
