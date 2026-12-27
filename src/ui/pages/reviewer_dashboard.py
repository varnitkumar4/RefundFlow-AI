from typing import Any

import streamlit as st

from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.components import (
    format_status_badge,
    render_api_error,
    render_key_value_grid,
    render_page_banner,
    render_status_pill,
)


def can_claim_review(review_item: dict[str, Any]) -> bool:
    return (
        not bool(review_item.get("is_claimed"))
        and str(review_item.get("decision") or "").lower() in {"pending", "need_evidence"}
    )


def can_decide_review(review_item: dict[str, Any]) -> bool:
    return (
        bool(review_item.get("is_claimed"))
        and bool(review_item.get("is_assigned_to_caller"))
        and str(review_item.get("decision") or "").lower() in {"pending", "need_evidence"}
    )


def validate_review_decision_inputs(
    *,
    decision: str,
    comments: str | None,
    confirmed: bool,
) -> dict[str, Any]:
    """Validate reviewer decision inputs and require explicit confirmation for final decisions."""
    normalized = decision.strip().lower()
    if normalized not in {"approved", "rejected", "need_evidence"}:
        raise ValueError(f"Unsupported review decision '{decision}'.")
    if normalized in {"approved", "rejected"} and not confirmed:
        raise ValueError(
            "Please confirm that you want to submit this final human review decision."
        )
    payload: dict[str, Any] = {"decision": normalized}
    if comments is not None and comments.strip():
        payload["comments"] = comments.strip()
    return payload


def render_reviewer_dashboard(
    *,
    client: ViraAPIClient,
    caller: dict[str, Any],
) -> None:
    """Render the Human Reviewer Dashboard backed strictly by FastAPI review endpoints."""
    st.header("Human Reviewer Dashboard")
    render_page_banner(
        f"Authenticated Reviewer: {caller.get('reviewer_id')} · Human claim required before decision",
        pill_text="HITL Governance Active",
        pill_tone="accent",
    )

    col_f1, col_f2, col_f3, col_f4 = st.columns(4)
    with col_f1:
        status_filter = st.selectbox(
            "Approval Status",
            options=["all", "pending", "need_evidence", "approved", "rejected"],
            index=0,
        )
    with col_f2:
        queue_scope = st.selectbox(
            "Queue Scope",
            options=["accessible", "unassigned_queue", "assigned_to_me"],
            index=0,
        )
    with col_f3:
        limit = st.number_input("Page Size", min_value=5, max_value=100, value=20, step=5)
    with col_f4:
        offset = st.number_input("Offset", min_value=0, value=0, step=5)

    try:
        queue_data = client.list_reviews(
            limit=int(limit),
            offset=int(offset),
            status=None if status_filter == "all" else status_filter,
            queue_scope=queue_scope,
        )
    except ViraAPIError as exc:
        render_api_error(exc)
        return

    items = list(queue_data.get("items") or [])
    unclaimed_cnt = sum(1 for it in items if not it.get("is_claimed"))
    assigned_me_cnt = sum(1 for it in items if it.get("is_assigned_to_caller"))
    need_ev_cnt = sum(1 for it in items if str(it.get("decision") or "").lower() == "need_evidence")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accessible Items", queue_data.get("total", len(items)))
    k2.metric("Unclaimed Queue", unclaimed_cnt)
    k3.metric("Claimed by You", assigned_me_cnt)
    k4.metric("Awaiting / Need Evidence", need_ev_cnt)

    st.caption(f"Showing {len(items)} of {queue_data.get('total', len(items))} accessible review item(s).")

    if not items:
        st.info("No review queue items match the current filters.")
        return

    table_rows = [
        {
            "approval_id": it.get("approval_id"),
            "refund_id": it.get("refund_id"),
            "order_id": it.get("order_id"),
            "refund_amount": it.get("refund_amount"),
            "refund_status": it.get("refund_status"),
            "decision": it.get("decision"),
            "reviewer_id": it.get("reviewer_id"),
            "claimed": it.get("is_claimed"),
            "attempts": it.get("attempts_used", 0),
        }
        for it in items
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    approval_ids = [int(it["approval_id"]) for it in items]
    selected_approval_id = st.selectbox(
        "Select Approval ID to Inspect",
        options=approval_ids,
        key="rev_selected_approval_id",
    )

    try:
        detail = client.get_review_detail(int(selected_approval_id))
    except ViraAPIError as exc:
        render_api_error(exc)
        return

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Approval ID", detail.get("approval_id"))
    c2.metric("Refund ID", detail.get("refund_id"))
    c3.markdown(
        f"**Refund Status**\n\n{format_status_badge(detail.get('refund_status'))}"
    )
    c4.markdown(
        f"**Approval Decision**\n\n{format_status_badge(detail.get('decision'))}"
    )

    render_key_value_grid(
        [
            ("Order ID", detail.get("order_id")),
            ("Refund Amount", detail.get("refund_amount")),
            ("Assigned Reviewer", detail.get("reviewer_id")),
            ("Claimed", detail.get("is_claimed")),
            ("Checkpoint Available", detail.get("checkpoint_available")),
            ("Workflow Status", detail.get("workflow_status")),
            ("can_auto_approve", detail.get("can_auto_approve", False)),
            ("can_execute_refund", detail.get("can_execute_refund", False)),
            ("Refund Reason", detail.get("refund_reason")),
            ("Previous Comments", detail.get("comments")),
        ]
    )

    ctx = detail.get("review_context")
    if isinstance(ctx, dict):
        with st.expander("Structured Agent Findings & Policy Context", expanded=True):
            p1, p2, p3, p4 = st.columns(4)
            p1.markdown(
                f"**Policy Compliant**<br>{render_status_pill(str(ctx.get('policy_compliant')))}",
                unsafe_allow_html=True,
            )
            p2.markdown(
                f"**Fraud Risk Level**<br>{render_status_pill(str(ctx.get('fraud_risk_level') or 'unknown'))}",
                unsafe_allow_html=True,
            )
            p3.markdown(
                f"**Evidence Status**<br>{render_status_pill(str(ctx.get('evidence_status') or 'unknown'))}",
                unsafe_allow_html=True,
            )
            sentiment_label = (
                f"{ctx.get('sentiment') or 'unknown'} · {ctx.get('urgency') or 'unknown'}"
            )
            p4.markdown(
                f"**Sentiment / Urgency**<br>{render_status_pill(sentiment_label)}",
                unsafe_allow_html=True,
            )
            if ctx.get("policy_references"):
                st.write("**Policy References:**", ", ".join(str(p) for p in ctx["policy_references"]))
            if ctx.get("review_reasons"):
                st.write("**Structured Review Reasons:**")
                for reason in ctx["review_reasons"]:
                    st.write(f"- {reason}")
            if ctx.get("risk_signals"):
                st.write("**Risk Signals:**", ", ".join(str(s) for s in ctx["risk_signals"]))
    else:
        st.caption("Live agent summary context is unavailable for this item (DB summary shown).")

    attempts = detail.get("payment_attempts") or []
    if attempts:
        st.markdown("**Payment Attempt History**")
        st.dataframe(attempts, use_container_width=True, hide_index=True)

    st.divider()
    col_claim, col_decide = st.columns([1, 2])

    with col_claim:
        st.subheader("1. Claim Review Item")
        if can_claim_review(detail):
            st.info("Queued approval ready to be claimed by an authorized reviewer.")
            if st.button("Claim Queued Approval", type="primary", key="rev_claim_btn", use_container_width=True):
                with st.spinner("Claiming approval..."):
                    try:
                        claim_res = client.claim_review(int(selected_approval_id))
                    except ViraAPIError as exc:
                        render_api_error(exc)
                    else:
                        st.success(claim_res.get("message", "Approval claimed."))
                        st.rerun()
        elif detail.get("is_claimed"):
            st.info(f"Claimed by `{detail.get('reviewer_id')}`.")
        else:
            st.info("Approval is finalized and no longer claimable.")

    with col_decide:
        st.subheader("2. Submit Human Decision")
        if can_decide_review(detail):
            with st.form("reviewer_decision_form"):
                decision = st.selectbox(
                    "Decision",
                    options=["approved", "rejected", "need_evidence"],
                )
                comments = st.text_area(
                    "Reviewer Comments (Optional / Audit Preserved)",
                    max_chars=500,
                )
                confirmed = st.checkbox(
                    "Confirm final human decision (no automatic payment triggers exist in UI; workflow enforces backend authorization)"
                )
                submit_dec = st.form_submit_button(
                    "Submit Human Decision", type="primary", use_container_width=True
                )

            if submit_dec:
                try:
                    payload = validate_review_decision_inputs(
                        decision=decision,
                        comments=comments,
                        confirmed=confirmed,
                    )
                except ValueError as val_err:
                    st.warning(str(val_err))
                else:
                    with st.spinner("Submitting decision to workflow..."):
                        try:
                            dec_res = client.submit_review_decision(
                                int(selected_approval_id),
                                decision=payload["decision"],
                                comments=payload.get("comments"),
                            )
                        except ViraAPIError as exc:
                            render_api_error(exc)
                        else:
                            st.success(dec_res.get("message", "Decision recorded."))
                            st.write(
                                {
                                    "decision": dec_res.get("decision"),
                                    "refund_status": dec_res.get("refund_status"),
                                    "workflow_status": dec_res.get("workflow_status"),
                                    "approval_verified": dec_res.get("approval_verified"),
                                    "payment_attempts_count": dec_res.get("payment_attempts_count"),
                                    "requires_manual_reconciliation": dec_res.get(
                                        "requires_manual_reconciliation"
                                    ),
                                    "idempotent_replay": dec_res.get("idempotent_replay"),
                                }
                            )
        elif not detail.get("is_claimed"):
            st.warning("Claim this queued approval before submitting a decision.")
        else:
            st.info(
                f"Decision cannot be submitted (current status: `{detail.get('decision')}`, "
                f"assigned to `{detail.get('reviewer_id')}`)."
            )
