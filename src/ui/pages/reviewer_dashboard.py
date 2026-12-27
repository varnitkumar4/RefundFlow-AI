from typing import Any

import streamlit as st

from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.components import (
    bump_action_generation,
    finish_ui_action,
    format_status_badge,
    get_action_key,
    get_action_result,
    is_action_busy,
    render_api_error,
    render_flash_feedback,
    render_key_value_grid,
    render_page_banner,
    render_status_pill,
    set_action_result,
    set_flash_feedback,
    try_begin_action,
)


_PREVIEWABLE_IMAGE_TYPES: frozenset[str] = frozenset(
    {"image/png", "image/jpeg", "image/webp"}
)


def format_evidence_file_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def format_evidence_attachment_rows(attachments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build reviewer-safe table rows for stored evidence metadata (never fetches binary bytes)."""
    rows: list[dict[str, Any]] = []
    for item in attachments:
        size_val = int(item.get("size_bytes") or 0)
        rows.append(
            {
                "Attachment ID": item.get("attachment_id"),
                "Filename": item.get("filename"),
                "Content Type": item.get("content_type"),
                "Size": format_evidence_file_size(size_val),
                "Uploaded (UTC)": str(item.get("uploaded_at") or ""),
                "SHA-256": str(item.get("sha256_hash") or "")[:12],
            }
        )
    return rows


def can_claim_review(review_item: dict[str, Any]) -> bool:
    return (
        not bool(review_item.get("is_claimed"))
        and str(review_item.get("decision") or "").lower() in {"pending", "need_evidence"}
    )


def can_decide_review(review_item: dict[str, Any]) -> bool:
    if not bool(review_item.get("is_claimed")) or not bool(
        review_item.get("is_assigned_to_caller")
    ):
        return False
    if str(review_item.get("decision") or "").lower() not in {"pending", "need_evidence"}:
        return False
    refund_status = str(review_item.get("refund_status") or "").lower()
    workflow_status = str(review_item.get("workflow_status") or "").lower()
    if refund_status == "awaiting_evidence" or workflow_status == "awaiting_customer_evidence":
        return False
    if review_item.get("paused_at_human_review") is False:
        return False
    return True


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

    with st.spinner("Loading review queue..."):
        try:
            queue_data = client.list_reviews(
                limit=int(limit),
                offset=int(offset),
                status=None if status_filter == "all" else status_filter,
                queue_scope=queue_scope,
            )
        except ViraAPIError as exc:
            if exc.is_unauthorized:
                raise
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

    with st.spinner("Loading review item details..."):
        try:
            detail = client.get_review_detail(int(selected_approval_id))
        except ViraAPIError as exc:
            if exc.is_unauthorized:
                raise
            render_api_error(exc)
            return

    rev_flash_slot = st.empty()
    with rev_flash_slot.container():
        render_flash_feedback(scope=f"rev_{selected_approval_id}")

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

    st.subheader("Uploaded Customer Evidence")
    attachments = detail.get("evidence_attachments") or []
    if not attachments:
        st.info("No customer evidence files have been uploaded for this refund.")
    else:
        st.dataframe(
            format_evidence_attachment_rows(attachments),
            use_container_width=True,
            hide_index=True,
        )
        if not detail.get("is_assigned_to_caller"):
            if not detail.get("is_claimed"):
                st.info("Claim this queued approval to preview or download evidence files.")
            else:
                st.warning(
                    "Evidence file downloads are restricted to the assigned human reviewer."
                )
        else:
            for item in attachments:
                att_id = int(item["attachment_id"])
                filename = str(item.get("filename") or f"attachment_{att_id}")
                ctype = str(item.get("content_type") or "application/octet-stream")
                size_label = format_evidence_file_size(int(item.get("size_bytes") or 0))
                sha_short = str(item.get("sha256_hash") or "")[:12]
                uploaded_at = str(item.get("uploaded_at") or "")
                cache_key = f"rev_ev_bytes_{int(selected_approval_id)}_{att_id}"

                with st.container():
                    st.markdown(
                        f"**{filename}** · `{ctype}` · {size_label} · Uploaded `{uploaded_at}` · SHA-256 `{sha_short}`"
                    )
                    col_prev, col_dl = st.columns(2)
                    is_image = ctype in _PREVIEWABLE_IMAGE_TYPES
                    if is_image:
                        with col_prev:
                            if st.button(
                                f"Preview Image ({filename})",
                                key=f"rev_ev_prev_{selected_approval_id}_{att_id}",
                                use_container_width=True,
                            ):
                                with st.spinner(f"Loading authenticated preview for {filename}..."):
                                    try:
                                        raw_b, media_t, _ = client.download_review_evidence_file(
                                            int(selected_approval_id),
                                            att_id,
                                            disposition="inline",
                                        )
                                        st.session_state[cache_key] = (raw_b, media_t, filename)
                                    except ViraAPIError as exc:
                                        if exc.is_unauthorized:
                                            raise
                                        render_api_error(exc)
                    with col_dl:
                        cached_file = st.session_state.get(cache_key)
                        if cached_file is None:
                            if st.button(
                                f"Fetch File ({filename})",
                                key=f"rev_ev_fetch_{selected_approval_id}_{att_id}",
                                use_container_width=True,
                            ):
                                with st.spinner(f"Downloading authenticated file {filename}..."):
                                    try:
                                        raw_b, media_t, dl_name = client.download_review_evidence_file(
                                            int(selected_approval_id),
                                            att_id,
                                            disposition="attachment",
                                        )
                                        st.session_state[cache_key] = (
                                            raw_b,
                                            media_t,
                                            dl_name or filename,
                                        )
                                    except ViraAPIError as exc:
                                        if exc.is_unauthorized:
                                            raise
                                        render_api_error(exc)

                    cached_after = st.session_state.get(cache_key)
                    if isinstance(cached_after, tuple) and len(cached_after) == 3:
                        cached_bytes, cached_mime, cached_name = cached_after
                        if is_image:
                            try:
                                st.image(cached_bytes, caption=cached_name)
                            except Exception:
                                st.warning(
                                    f"Inline image preview unavailable for '{cached_name}'; "
                                    "use Download below to inspect the file safely."
                                )
                        st.download_button(
                            label=f"Download {cached_name}",
                            data=cached_bytes,
                            file_name=cached_name,
                            mime=cached_mime,
                            key=f"rev_ev_dl_btn_{selected_approval_id}_{att_id}",
                            use_container_width=True,
                        )

    st.divider()
    col_claim, col_decide = st.columns([1, 2])

    with col_claim:
        st.subheader("1. Claim Review Item")
        claim_action_key = f"rev_claim_{selected_approval_id}"
        if can_claim_review(detail):
            st.info("Queued approval ready to be claimed by an authorized reviewer.")
            claim_slot = st.empty()
            if claim_slot.button(
                "Claim Queued Approval",
                type="primary",
                key=get_action_key(claim_action_key),
                use_container_width=True,
                disabled=is_action_busy(claim_action_key),
            ):
                if not try_begin_action(claim_action_key):
                    st.warning("Claim request is already in progress. Please wait.")
                else:
                    next_gen = bump_action_generation(claim_action_key)
                    claim_slot.button(
                        "Claim Queued Approval",
                        type="primary",
                        key=f"{claim_action_key}_busy_{next_gen}",
                        use_container_width=True,
                        disabled=True,
                    )
                    claimed_ok = False
                    claim_exc: ViraAPIError | None = None
                    with st.spinner("Claiming queued approval..."):
                        try:
                            claim_res = client.claim_review(int(selected_approval_id))
                        except ViraAPIError as exc:
                            if exc.is_unauthorized:
                                raise
                            claim_exc = exc
                        else:
                            claimed_ok = True
                            set_flash_feedback(
                                "success",
                                claim_res.get("message", "Approval claimed."),
                                scope=f"rev_{selected_approval_id}",
                            )
                        finally:
                            finish_ui_action(claim_action_key)
                            if not claimed_ok:
                                claim_slot.button(
                                    "Claim Queued Approval",
                                    type="primary",
                                    key=get_action_key(claim_action_key),
                                    use_container_width=True,
                                    disabled=False,
                                )
                    if claim_exc is not None:
                        render_api_error(claim_exc)
                    elif claimed_ok:
                        st.rerun()
        elif detail.get("is_claimed"):
            st.info(f"Claimed by `{detail.get('reviewer_id')}`.")
        else:
            st.info("Approval is finalized and no longer claimable.")

    with col_decide:
        st.subheader("2. Submit Human Decision")
        dec_action_key = f"rev_decide_{selected_approval_id}"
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
                dec_slot = st.empty()
                submit_dec = dec_slot.form_submit_button(
                    "Submit Human Decision",
                    type="primary",
                    use_container_width=True,
                    key=get_action_key(dec_action_key),
                    disabled=is_action_busy(dec_action_key),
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
                    if not try_begin_action(dec_action_key):
                        st.warning("Decision submission is already in progress. Please wait.")
                    else:
                        next_gen = bump_action_generation(dec_action_key)
                        dec_slot.form_submit_button(
                            "Submit Human Decision",
                            type="primary",
                            use_container_width=True,
                            key=f"{dec_action_key}_busy_{next_gen}",
                            disabled=True,
                        )
                        dec_ok = False
                        with st.spinner("Submitting human decision and running downstream workflow..."):
                            try:
                                dec_res = client.submit_review_decision(
                                    int(selected_approval_id),
                                    decision=payload["decision"],
                                    comments=payload.get("comments"),
                                )
                            except ViraAPIError as exc:
                                if exc.is_unauthorized:
                                    raise
                                render_api_error(exc)
                            else:
                                dec_ok = True
                                set_action_result(dec_action_key, dec_res)
                            finally:
                                finish_ui_action(dec_action_key)
                                if not dec_ok:
                                    dec_slot.form_submit_button(
                                        "Submit Human Decision",
                                        type="primary",
                                        use_container_width=True,
                                        key=get_action_key(dec_action_key),
                                        disabled=False,
                                    )
                        if dec_ok:
                            st.rerun()
        elif not detail.get("is_claimed"):
            st.warning("Claim this queued approval before submitting a decision.")
        elif (
            str(detail.get("refund_status") or "").lower() == "awaiting_evidence"
            or str(detail.get("workflow_status") or "").lower() == "awaiting_customer_evidence"
        ):
            st.info(
                "Awaiting customer evidence submission. Decision controls will unlock once the "
                "customer submits evidence and the workflow returns to human review."
            )
        else:
            st.info(
                f"Decision cannot be submitted (current status: `{detail.get('decision')}`, "
                f"refund status: `{detail.get('refund_status')}`, assigned to `{detail.get('reviewer_id')}`)."
            )

        dec_res = get_action_result(dec_action_key)
        if isinstance(dec_res, dict):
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
