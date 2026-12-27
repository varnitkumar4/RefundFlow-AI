from typing import Any

import streamlit as st

from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.components import (
    format_status_badge,
    render_api_error,
    render_key_value_grid,
    render_page_banner,
)

_CLOSED_RECONCILIATION_STATUSES = frozenset({"resolved", "rejected"})
_ALLOWED_OUTCOMES = ("payment_succeeded", "payment_failed", "unknown")
_ALLOWED_RESOLUTIONS = (
    "payment_succeeded",
    "payment_failed",
    "unknown_escalate",
    "reject_reconciliation",
)


def is_case_closed(case_data: dict[str, Any]) -> bool:
    return str(case_data.get("reconciliation_status") or "").strip().lower() in _CLOSED_RECONCILIATION_STATUSES


def validate_reconciliation_note(note: str) -> str:
    cleaned = (note or "").strip()
    if not cleaned:
        raise ValueError("Investigation note must not be empty.")
    return cleaned


def validate_reconciliation_verification(
    *,
    verified_outcome: str,
    gateway_reference: str | None,
    note: str | None,
) -> dict[str, Any]:
    norm = verified_outcome.strip().lower()
    if norm not in _ALLOWED_OUTCOMES:
        raise ValueError(f"Unsupported verified_outcome '{verified_outcome}'.")
    ref_clean = gateway_reference.strip() if gateway_reference and gateway_reference.strip() else None
    if norm == "payment_succeeded" and not ref_clean:
        raise ValueError("gateway_reference is required to verify payment_succeeded.")
    payload: dict[str, Any] = {"verified_outcome": norm}
    if ref_clean:
        payload["gateway_reference"] = ref_clean
    if note and note.strip():
        payload["note"] = note.strip()
    return payload


def validate_reconciliation_escalation(reason: str) -> str:
    cleaned = (reason or "").strip()
    if len(cleaned) < 3:
        raise ValueError("Escalation reason must contain at least 3 characters.")
    return cleaned


def validate_reconciliation_resolution(
    *,
    decision: str,
    gateway_reference: str | None,
    notes: str | None,
    confirmed: bool,
) -> dict[str, Any]:
    norm = decision.strip().lower()
    if norm not in _ALLOWED_RESOLUTIONS:
        raise ValueError(f"Unsupported resolution decision '{decision}'.")
    if not confirmed:
        raise ValueError("Please confirm the reconciliation resolution before submitting.")
    ref_clean = gateway_reference.strip() if gateway_reference and gateway_reference.strip() else None
    if norm == "payment_succeeded" and not ref_clean:
        raise ValueError("gateway_reference is required when resolving as payment_succeeded.")
    payload: dict[str, Any] = {"decision": norm}
    if ref_clean:
        payload["gateway_reference"] = ref_clean
    if notes and notes.strip():
        payload["notes"] = notes.strip()
    return payload


def render_reconciliation_dashboard(
    *,
    client: ViraAPIClient,
    caller: dict[str, Any],
) -> None:
    """Render the Finance & Reconciliation Dashboard backed strictly by reconciliation APIs."""
    st.header("Finance & Reconciliation Dashboard")
    render_page_banner(
        f"Authenticated Finance Reviewer: {caller.get('reviewer_id')} · Zero automatic payout retries",
        pill_text="Manual Settlement Controls",
        pill_tone="warning",
    )

    col_f1, col_f2, col_f3, col_f4 = st.columns(4)
    with col_f1:
        status_filter = st.selectbox(
            "Case Status",
            options=["all", "open", "assigned", "investigating", "escalated", "resolved", "rejected"],
        )
    with col_f2:
        reason_filter = st.selectbox(
            "Reconciliation Reason",
            options=[
                "all",
                "UNKNOWN_PAYMENT_OUTCOME",
                "GATEWAY_TIMEOUT",
                "PAYMENT_ATTEMPTS_EXHAUSTED",
                "AMBIGUOUS_GATEWAY_RESPONSE",
                "OTHER_REQUIRES_REVIEW",
            ],
        )
    with col_f3:
        limit = st.number_input("Page Size", min_value=5, max_value=100, value=20, step=5)
    with col_f4:
        offset = st.number_input("Offset", min_value=0, value=0, step=5)

    try:
        cases_data = client.list_reconciliation_cases(
            limit=int(limit),
            offset=int(offset),
            status=None if status_filter == "all" else status_filter,
            reason=None if reason_filter == "all" else reason_filter,
        )
    except ViraAPIError as exc:
        render_api_error(exc)
        return

    items = list(cases_data.get("items") or [])
    open_esc = sum(
        1 for c in items if str(c.get("reconciliation_status") or "").lower() in {"open", "escalated"}
    )
    active_inv = sum(
        1
        for c in items
        if str(c.get("reconciliation_status") or "").lower() in {"assigned", "investigating"}
    )
    closed_cnt = sum(
        1 for c in items if str(c.get("reconciliation_status") or "").lower() in _CLOSED_RECONCILIATION_STATUSES
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accessible Cases", cases_data.get("total", len(items)))
    k2.metric("Open / Escalated", open_esc)
    k3.metric("Assigned / Investigating", active_inv)
    k4.metric("Closed Cases", closed_cnt)

    st.caption(f"Showing {len(items)} of {cases_data.get('total', len(items))} reconciliation case(s).")

    if not items:
        st.info("No reconciliation cases match the selected filters.")
        return

    st.dataframe(
        [
            {
                "case_id": c.get("case_id"),
                "refund_id": c.get("refund_id"),
                "reason": c.get("reason"),
                "case_status": c.get("reconciliation_status"),
                "refund_status": c.get("refund_status"),
                "assigned_to": c.get("assigned_reviewer_id"),
                "verified_outcome": c.get("verified_outcome"),
                "attempts_used": c.get("attempts_used", 0),
                "gateway_ref": c.get("gateway_reference"),
            }
            for c in items
        ],
        use_container_width=True,
        hide_index=True,
        height=min(140, 40 + 35 * len(items)),
    )

    case_ids = [int(c["case_id"]) for c in items]
    selected_case_id = st.selectbox(
        "Select Case ID to Manage",
        options=case_ids,
        key="fin_selected_case_id",
    )

    try:
        detail = client.get_reconciliation_case(int(selected_case_id))
    except ViraAPIError as exc:
        render_api_error(exc)
        return

    case_obj = detail.get("case") or {}
    closed = is_case_closed(case_obj)

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Case ID", case_obj.get("case_id"))
    m2.markdown(
        f"**Case Status**\n\n{format_status_badge(case_obj.get('reconciliation_status'))}"
    )
    m3.markdown(
        f"**Refund Status**\n\n{format_status_badge(case_obj.get('refund_status'))}"
    )
    m4.metric("Verified Outcome", str(case_obj.get("verified_outcome") or "unverified"))

    if (
        str(case_obj.get("verified_outcome") or "unknown").lower() == "unknown"
        or str(case_obj.get("reason") or "")
        in {"UNKNOWN_PAYMENT_OUTCOME", "GATEWAY_TIMEOUT", "AMBIGUOUS_GATEWAY_RESPONSE"}
    ) and not closed:
        st.warning(
            "Unknown / ambiguous gateway outcome: do **not** treat unknown outcomes as definite failures or reject without verified settlement proof."
        )

    render_key_value_grid(
        [
            ("Refund ID", case_obj.get("refund_id")),
            ("Order ID", case_obj.get("order_id")),
            ("Customer ID", case_obj.get("customer_id")),
            ("Reason", case_obj.get("reason")),
            ("Assigned Reviewer", case_obj.get("assigned_reviewer_id")),
            ("Gateway Reference", case_obj.get("gateway_reference")),
            ("Resolution Decision", case_obj.get("resolution_decision")),
            ("Resolved By", case_obj.get("resolved_by")),
            ("Checkpoint Available", case_obj.get("checkpoint_available")),
            ("Interrupted", case_obj.get("interrupted")),
            ("Workflow Status", case_obj.get("workflow_status")),
        ]
    )

    notes_val = case_obj.get("investigation_notes")
    attempts = case_obj.get("payment_attempts") or []
    if notes_val and attempts:
        col_notes, col_attempts = st.columns([1, 2])
        with col_notes:
            st.text_area(
                "Recorded Investigation Notes",
                value=str(notes_val),
                disabled=True,
                height=105,
            )
        with col_attempts:
            st.markdown("**Payment Attempt History**")
            st.dataframe(
                attempts,
                use_container_width=True,
                hide_index=True,
                height=min(135, 40 + 35 * len(attempts)),
            )
    elif notes_val:
        st.text_area(
            "Recorded Investigation Notes",
            value=str(notes_val),
            disabled=True,
            height=90,
        )
    elif attempts:
        st.markdown("**Payment Attempt History**")
        st.dataframe(
            attempts,
            use_container_width=True,
            hide_index=True,
            height=min(135, 40 + 35 * len(attempts)),
        )

    audits = detail.get("audit_events") or []
    if audits:
        with st.expander("Refund & Reconciliation Audit History", expanded=False):
            st.dataframe(audits, use_container_width=True, hide_index=True)
    if closed:
        st.info(
            f"Case `{selected_case_id}` is closed (`{case_obj.get('reconciliation_status')}`) "
            "and cannot be modified or reopened."
        )
        return

    if not case_obj.get("interrupted") and case_obj.get("reconciliation_status") == "escalated":
        st.info(
            "Original workflow thread has ended; subsequent finance actions run safely via "
            "**service-level re-entry** (`execution_mode='service_reentry'`)."
        )

    t_assign, t_verify, t_esc, t_res = st.tabs(
        ["Assign & Notes", "Verify Gateway Outcome", "Escalate to Finance", "Resolve Case"]
    )

    with t_assign:
        if st.button("Assign Case to Me", key="fin_assign_btn", type="primary"):
            with st.spinner("Assigning reconciliation case..."):
                try:
                    res = client.assign_reconciliation_case(int(selected_case_id))
                except ViraAPIError as exc:
                    render_api_error(exc)
                else:
                    st.success(
                        f"{res.get('message')} (mode: `{res.get('execution_mode')}`)"
                    )
                    st.rerun()

        with st.form("fin_note_form"):
            note_text = st.text_area("Add Investigation Note", max_chars=1000)
            submit_note = st.form_submit_button("Append Note", type="primary")
        if submit_note:
            try:
                clean_note = validate_reconciliation_note(note_text)
            except ValueError as val_err:
                st.warning(str(val_err))
            else:
                try:
                    res = client.add_reconciliation_note(int(selected_case_id), note=clean_note)
                except ViraAPIError as exc:
                    render_api_error(exc)
                else:
                    st.success(
                        f"{res.get('message')} (mode: `{res.get('execution_mode')}`)"
                    )
                    st.rerun()

    with t_verify:
        with st.form("fin_verify_form"):
            verified_outcome = st.selectbox("Verified Gateway Outcome", options=list(_ALLOWED_OUTCOMES))
            gw_ref = st.text_input("Gateway Reference (required for payment_succeeded)", max_chars=128)
            ver_note = st.text_area("Verification Note (Optional)", max_chars=1000)
            submit_ver = st.form_submit_button("Record Verified Outcome", type="primary")
        if submit_ver:
            try:
                payload = validate_reconciliation_verification(
                    verified_outcome=verified_outcome,
                    gateway_reference=gw_ref,
                    note=ver_note,
                )
            except ValueError as val_err:
                st.warning(str(val_err))
            else:
                try:
                    res = client.verify_reconciliation_outcome(int(selected_case_id), **payload)
                except ViraAPIError as exc:
                    render_api_error(exc)
                else:
                    st.success(
                        f"{res.get('message')} (mode: `{res.get('execution_mode')}`)"
                    )
                    st.rerun()

    with t_esc:
        with st.form("fin_escalate_form"):
            esc_reason = st.text_area("Escalation Reason", max_chars=500)
            submit_esc = st.form_submit_button("Escalate to Finance", type="primary")
        if submit_esc:
            try:
                clean_esc = validate_reconciliation_escalation(esc_reason)
            except ValueError as val_err:
                st.warning(str(val_err))
            else:
                try:
                    res = client.escalate_reconciliation_case(
                        int(selected_case_id), escalation_reason=clean_esc
                    )
                except ViraAPIError as exc:
                    render_api_error(exc)
                else:
                    st.success(
                        f"{res.get('message')} (mode: `{res.get('execution_mode')}`)"
                    )
                    st.rerun()

    with t_res:
        with st.form("fin_resolve_form"):
            res_decision = st.selectbox("Resolution Decision", options=list(_ALLOWED_RESOLUTIONS))
            res_gw_ref = st.text_input(
                "Gateway Reference (required for payment_succeeded)",
                value=str(case_obj.get("gateway_reference") or ""),
                max_chars=128,
            )
            res_notes = st.text_area("Resolution Notes (Optional)", max_chars=1000)
            confirmed = st.checkbox(
                "I confirm this reconciliation resolution is backed by verified evidence"
            )
            submit_res = st.form_submit_button("Submit Resolution", type="primary")
        st.warning(
            "Resolution transitions are final for `payment_succeeded` and `reject_reconciliation`. "
            "No automatic payment execution or retry occurs from reconciliation."
        )
        if submit_res:
            try:
                payload = validate_reconciliation_resolution(
                    decision=res_decision,
                    gateway_reference=res_gw_ref,
                    notes=res_notes,
                    confirmed=confirmed,
                )
            except ValueError as val_err:
                st.warning(str(val_err))
            else:
                try:
                    res = client.resolve_reconciliation_case(int(selected_case_id), **payload)
                except ViraAPIError as exc:
                    render_api_error(exc)
                else:
                    st.success(
                        f"{res.get('message')} (mode: `{res.get('execution_mode')}`)"
                    )
                    st.write(
                        {
                            "reconciliation_status": res.get("reconciliation_status"),
                            "refund_status": res.get("refund_status"),
                            "retry_permitted": res.get("retry_permitted"),
                            "execution_mode": res.get("execution_mode"),
                        }
                    )
