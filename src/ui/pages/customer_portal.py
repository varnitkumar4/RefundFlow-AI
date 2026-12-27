from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
import uuid

import streamlit as st

from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.auth import SESSION_RECENT_REFUNDS_KEY
from src.ui.components import (
    format_status_badge,
    render_api_error,
    render_key_value_grid,
    render_page_banner,
    render_status_pill,
    render_step_progress,
)
from src.ui.config import UIConfig

_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def validate_refund_submission_inputs(
    *,
    order_id: int,
    transaction_id: int,
    refund_amount_raw: str,
    refund_reason: str,
    customer_message: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Validate and shape customer refund request inputs before POST /api/v1/refunds."""
    errors: list[str] = []
    if order_id <= 0:
        errors.append("Order ID must be a positive integer.")
    if transaction_id <= 0:
        errors.append("Transaction ID must be a positive integer.")

    amount_val: Decimal | None = None
    try:
        amount_val = Decimal(str(refund_amount_raw).strip())
        if amount_val <= Decimal("0"):
            errors.append("Refund amount must be greater than zero.")
    except (InvalidOperation, ValueError):
        errors.append("Refund amount must be a valid decimal number (e.g. 49.99).")

    cleaned_reason = (refund_reason or "").strip()
    if len(cleaned_reason) < 3:
        errors.append("Refund reason must contain at least 3 characters.")

    if errors:
        raise ValueError(" ".join(errors))

    payload: dict[str, Any] = {
        "order_id": int(order_id),
        "transaction_id": int(transaction_id),
        "refund_amount": str(amount_val.quantize(Decimal("0.01"))),  # type: ignore[union-attr]
        "refund_reason": cleaned_reason,
    }
    if customer_message and customer_message.strip():
        payload["customer_message"] = customer_message.strip()
    if idempotency_key and idempotency_key.strip():
        payload["idempotency_key"] = idempotency_key.strip()
    return payload


def validate_evidence_files(
    files: list[Any],
    *,
    max_file_bytes: int,
    allowed_extensions: tuple[str, ...],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate selected uploaded files by extension and size without assuming content validity."""
    accepted: list[dict[str, Any]] = []
    errors: list[str] = []
    normalized_exts = {ext.lower() for ext in allowed_extensions}

    for f in files:
        raw_name = str(getattr(f, "name", "") or "").strip()
        safe_name = Path(raw_name).name or "unnamed_file"
        ext = Path(safe_name).suffix.lower()
        size = getattr(f, "size", None)
        if size is None and hasattr(f, "getvalue"):
            size = len(f.getvalue())
        size_int = int(size or 0)

        if ext not in normalized_exts:
            errors.append(
                f"File '{safe_name}' has unsupported extension '{ext or 'none'}'. "
                f"Allowed: {', '.join(sorted(normalized_exts))}"
            )
            continue
        if size_int <= 0:
            errors.append(f"File '{safe_name}' is empty.")
            continue
        if size_int > max_file_bytes:
            mb = max_file_bytes / (1024 * 1024)
            errors.append(
                f"File '{safe_name}' exceeds maximum allowed size ({mb:.1f} MB)."
            )
            continue

        accepted.append(
            {
                "name": safe_name,
                "extension": ext,
                "size": size_int,
                "is_image": ext in _IMAGE_EXTENSIONS,
            }
        )

    return accepted, errors


def build_evidence_payload(
    *,
    validated_files: list[dict[str, Any]],
    has_packaging_evidence: bool,
    days_since_delivery: int | None,
    days_since_issue_reported: int | None,
    delivery_notes: str | None,
    customer_message: str | None,
    refund_reason: str | None = None,
) -> dict[str, Any]:
    """Construct EvidenceSubmissionAPIRequest JSON payload from validated files and form inputs."""
    image_files = [item for item in validated_files if item["is_image"]]
    doc_files = [item for item in validated_files if not item["is_image"]]

    if not image_files and not has_packaging_evidence and not (delivery_notes and delivery_notes.strip()):
        raise ValueError(
            "Select at least one valid evidence file or provide packaging/delivery details."
        )

    descriptions = [f"Customer uploaded image: {item['name']}" for item in image_files]
    note_parts: list[str] = []
    if delivery_notes and delivery_notes.strip():
        note_parts.append(delivery_notes.strip())
    if doc_files:
        note_parts.append(
            "Attached supporting documents: " + ", ".join(d["name"] for d in doc_files)
        )

    submitted_evidence: dict[str, Any] = {
        "has_photos": bool(image_files),
        "photo_descriptions": descriptions,
        "has_packaging_evidence": bool(has_packaging_evidence),
        "evidence_matches_order": True if validated_files else None,
    }
    if note_parts:
        submitted_evidence["delivery_notes"] = " | ".join(note_parts)[:1000]
    if days_since_delivery is not None:
        submitted_evidence["days_since_delivery"] = int(days_since_delivery)
    if days_since_issue_reported is not None:
        submitted_evidence["days_since_issue_reported"] = int(days_since_issue_reported)

    payload: dict[str, Any] = {"submitted_evidence": submitted_evidence}
    if customer_message and customer_message.strip():
        payload["customer_message"] = customer_message.strip()
    if refund_reason and refund_reason.strip():
        payload["refund_reason"] = refund_reason.strip()
    return payload


def build_customer_status_banner(
    *,
    refund_status: str | None,
    workflow_status: str | None = None,
    requires_human_review: bool = False,
    requires_manual_reconciliation: bool = False,
) -> tuple[str, str]:
    """Map backend refund/workflow status to clear, non-leaky customer messaging."""
    wf = (workflow_status or "").strip().lower()
    rs = (refund_status or "").strip().lower()

    if wf == "idempotent_replay":
        return ("info", "Duplicate submission detected — your existing refund request is shown.")
    if rs == "awaiting_evidence" or wf == "awaiting_customer_evidence":
        return ("warning", "Additional evidence is required before review can proceed.")
    if rs in {"executed", "completed", "refunded"} or wf == "payment_succeeded":
        return ("success", "Refund completed and settlement has been recorded.")
    if rs == "rejected" or wf == "rejected":
        return ("error", "This refund request was rejected after review.")
    if rs == "failed":
        return ("error", "Refund payment attempt failed and is pending further handling.")
    if requires_manual_reconciliation or rs in {"manual_reconciliation", "escalated_to_finance"}:
        return ("warning", "Reconciliation is pending with our finance team.")
    if rs in {"approved", "executing"} or wf == "approved_pending_execution":
        return ("info", "Refund approved and currently queued for processing.")
    if requires_human_review or rs in {"pending", "under_review", "pending_approval"}:
        return ("info", "Your refund request has been received and is under human review.")
    return ("info", "Refund request status retrieved.")


def _build_customer_progress_steps(
    *,
    refund_status: str | None,
    workflow_status: str | None,
    requires_manual_reconciliation: bool,
) -> list[tuple[str, str, str]]:
    rs = (refund_status or "").strip().lower()
    wf = (workflow_status or "").strip().lower()

    if rs in {"executed", "completed", "refunded"} or wf == "payment_succeeded":
        return [
            ("Request Intake", "Verified", "done"),
            ("AI & Policy Review", "Completed", "done"),
            ("Human Decision", "Approved", "done"),
            ("Settlement", "Completed", "done"),
        ]
    if rs == "rejected" or wf == "rejected":
        return [
            ("Request Intake", "Verified", "done"),
            ("AI & Policy Review", "Evaluated", "done"),
            ("Decision", "Rejected", "error"),
            ("Settlement", "Closed", "pending"),
        ]
    if requires_manual_reconciliation or rs in {"manual_reconciliation", "escalated_to_finance"}:
        return [
            ("Request Intake", "Verified", "done"),
            ("AI & Policy Review", "Completed", "done"),
            ("Human Decision", "Approved", "done"),
            ("Finance Reconciliation", "In Progress", "warn"),
        ]
    if rs == "awaiting_evidence" or wf == "awaiting_customer_evidence":
        return [
            ("Request Intake", "Verified", "done"),
            ("AI & Policy Review", "Needs Evidence", "done"),
            ("Customer Evidence", "Action Needed", "warn"),
            ("Settlement", "Waiting", "pending"),
        ]
    if rs in {"approved", "executing"} or wf == "approved_pending_execution":
        return [
            ("Request Intake", "Verified", "done"),
            ("AI & Policy Review", "Completed", "done"),
            ("Human Decision", "Approved", "done"),
            ("Settlement", "Processing", "active"),
        ]
    return [
        ("Request Intake", "Verified", "done"),
        ("AI & Policy Review", "Completed", "done"),
        ("Human Review", "In Queue", "active"),
        ("Settlement", "Pending Approval", "pending"),
    ]


def render_customer_portal(
    *,
    client: ViraAPIClient,
    caller: dict[str, Any],
    config: UIConfig,
) -> None:
    """Render the Customer Portal backed strictly by FastAPI refund endpoints."""
    st.header("Customer Portal")
    render_page_banner(
        f"Signed in as {caller.get('caller_id')} · Customer ID #{caller.get('customer_id')}",
        pill_text="Protected Refund Intake",
        pill_tone="accent",
    )

    tab_submit, tab_status, tab_evidence = st.tabs(
        ["Submit Refund Request", "Refund Status & History", "Submit Evidence"]
    )

    with tab_submit:
        col_form, col_info = st.columns([2.2, 1])
        with col_form:
            st.subheader("Request a Refund")
            with st.form("customer_refund_submit_form"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    order_id = st.number_input("Order ID", min_value=1, step=1, value=1)
                with col2:
                    transaction_id = st.number_input(
                        "Payment Transaction ID", min_value=1, step=1, value=1
                    )
                with col3:
                    refund_amount = st.text_input("Requested Refund Amount", value="25.00")

                refund_reason = st.text_area(
                    "Refund Reason",
                    placeholder="Describe the issue with your order...",
                    max_chars=500,
                )
                customer_message = st.text_area(
                    "Additional Message (Optional)",
                    placeholder="Any helpful context for the reviewer...",
                    max_chars=2000,
                )
                idem_nonce = str(st.session_state.get("_draft_idem_nonce") or "")
                if not idem_nonce:
                    idem_nonce = uuid.uuid4().hex[:8]
                    st.session_state["_draft_idem_nonce"] = idem_nonce
                default_idem = st.session_state.get("_draft_idem_key") or f"ui-{uuid.uuid4().hex[:12]}"
                st.session_state["_draft_idem_key"] = default_idem
                idempotency_key = st.text_input(
                    "Idempotency Key (prevents duplicate submissions on retry)",
                    value=default_idem,
                    max_chars=128,
                    key=f"cust_idem_key_{idem_nonce}",
                )
                submitted = st.form_submit_button(
                    "Submit Refund Request", type="primary", use_container_width=True
                )

        with col_info:
            st.markdown(
                """
                <div class="vira-card">
                    <div style="font-weight:600;margin-bottom:0.45rem;">How Review Works</div>
                    <div class="vira-muted" style="line-height:1.55;">
                        1. Every refund request is verified against order ownership and payment status.<br>
                        2. Five parallel AI agents check policy eligibility, duplicate risk, and evidence.<br>
                        3. Approved refunds always require authorized human sign-off before settlement.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if submitted:
            st.session_state["_draft_idem_key"] = idempotency_key
            try:
                payload = validate_refund_submission_inputs(
                    order_id=int(order_id),
                    transaction_id=int(transaction_id),
                    refund_amount_raw=refund_amount,
                    refund_reason=refund_reason,
                    customer_message=customer_message,
                    idempotency_key=idempotency_key,
                )
            except ValueError as val_err:
                st.warning(str(val_err))
            else:
                with st.spinner("Submitting refund request..."):
                    try:
                        res = client.submit_refund(payload)
                    except ViraAPIError as exc:
                        if exc.is_conflict:
                            st.warning(f"Duplicate / Conflict ({exc.error_code}): {exc.message}")
                        else:
                            render_api_error(exc)
                    else:
                        rid = res.get("refund_id")
                        if rid is not None:
                            recent = list(st.session_state.get(SESSION_RECENT_REFUNDS_KEY) or [])
                            if rid not in recent:
                                recent.insert(0, rid)
                            st.session_state[SESSION_RECENT_REFUNDS_KEY] = recent[:10]
                        level, msg = build_customer_status_banner(
                            refund_status=res.get("refund_status"),
                            workflow_status=res.get("workflow_status"),
                            requires_human_review=bool(res.get("requires_human_review")),
                            requires_manual_reconciliation=bool(
                                res.get("requires_manual_reconciliation")
                            ),
                        )
                        getattr(st, level)(msg)
                        render_step_progress(
                            _build_customer_progress_steps(
                                refund_status=res.get("refund_status"),
                                workflow_status=res.get("workflow_status"),
                                requires_manual_reconciliation=bool(
                                    res.get("requires_manual_reconciliation")
                                ),
                            )
                        )
                        render_key_value_grid(
                            [
                                ("Refund ID", res.get("refund_id")),
                                ("Order ID", res.get("order_id")),
                                ("Refund Status", format_status_badge(res.get("refund_status"))),
                                ("Workflow Status", res.get("workflow_status")),
                                ("missing_information", ", ".join(res.get("missing_information") or []) or "None"),
                                ("can_auto_approve", res.get("can_auto_approve", False)),
                                ("can_execute_refund", res.get("can_execute_refund", False)),
                                ("Summary", res.get("message")),
                            ]
                        )
                        st.session_state["_draft_idem_key"] = f"ui-{uuid.uuid4().hex[:12]}"
                        st.session_state["_draft_idem_nonce"] = uuid.uuid4().hex[:8]

    with tab_status:
        st.subheader("Track Refund Status & Details")
        recent_ids = list(st.session_state.get(SESSION_RECENT_REFUNDS_KEY) or [])
        default_lookup = recent_ids[0] if recent_ids else 1
        col_a, col_b = st.columns([2, 1])
        with col_a:
            lookup_refund_id = st.number_input(
                "Refund ID to Inspect",
                min_value=1,
                step=1,
                value=int(default_lookup),
                key="cust_status_refund_id",
            )
        with col_b:
            if recent_ids:
                st.caption(f"Recent IDs: {', '.join(str(x) for x in recent_ids[:5])}")

        if st.button("Load Refund Status & Details", key="cust_load_status_btn", type="primary"):
            with st.spinner("Fetching refund status..."):
                try:
                    status_data = client.get_refund_status(int(lookup_refund_id))
                    detail_data = client.get_refund_detail(int(lookup_refund_id))
                except ViraAPIError as exc:
                    render_api_error(exc)
                else:
                    level, banner_msg = build_customer_status_banner(
                        refund_status=status_data.get("refund_status"),
                        workflow_status=status_data.get("workflow_status"),
                        requires_human_review=bool(status_data.get("requires_human_review")),
                        requires_manual_reconciliation=bool(
                            status_data.get("requires_manual_reconciliation")
                        ),
                    )
                    getattr(st, level)(banner_msg)

                    render_step_progress(
                        _build_customer_progress_steps(
                            refund_status=status_data.get("refund_status"),
                            workflow_status=status_data.get("workflow_status"),
                            requires_manual_reconciliation=bool(
                                status_data.get("requires_manual_reconciliation")
                            ),
                        )
                    )

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Refund ID", status_data.get("refund_id"))
                    m2.markdown(
                        f"**Refund Status**\n\n{format_status_badge(status_data.get('refund_status'))}"
                    )
                    m3.metric("Human Review Needed", "Yes" if status_data.get("requires_human_review") else "No")
                    m4.metric("Payment Attempts Used", status_data.get("attempts_used", 0))

                    st.write("**Latest Update:**", status_data.get("message"))
                    if status_data.get("missing_information"):
                        st.warning(
                            "Requested Evidence / Info: "
                            + ", ".join(str(x) for x in status_data["missing_information"])
                        )
                    render_key_value_grid(
                        [
                            ("Order ID", detail_data.get("order_id")),
                            ("Refund Amount", detail_data.get("refund_amount")),
                            ("Refund Reason", detail_data.get("refund_reason")),
                            ("Workflow Status", status_data.get("workflow_status")),
                            (
                                "Manual Reconciliation",
                                status_data.get("requires_manual_reconciliation"),
                            ),
                            ("Checkpoint Available", status_data.get("checkpoint_available")),
                            (
                                "image_contents_verified",
                                detail_data.get("image_contents_verified", False),
                            ),
                        ]
                    )
                    attempts = detail_data.get("payment_attempts") or []
                    if attempts:
                        st.markdown("**Payment Attempt Summary**")
                        st.dataframe(attempts, use_container_width=True, hide_index=True)
                    notifications = detail_data.get("notifications") or []
                    if notifications:
                        st.markdown("**Customer Notifications**")
                        st.dataframe(notifications, use_container_width=True, hide_index=True)

    with tab_evidence:
        st.subheader("Submit Additional Evidence")
        st.info(
            "Uploading evidence files attaches structured metadata to your request for human review. "
            "Files are **not** marked as verified solely by uploading (`image_contents_verified=False`)."
        )
        with st.form("customer_evidence_form"):
            ev_refund_id = st.number_input(
                "Refund ID (must be awaiting_evidence)",
                min_value=1,
                step=1,
                value=int(default_lookup),
                key="cust_ev_refund_id",
            )
            uploaded_files = st.file_uploader(
                "Select Evidence Files (.png, .jpg, .jpeg, .webp, .pdf)",
                type=[ext.lstrip(".") for ext in config.allowed_evidence_extensions],
                accept_multiple_files=True,
            )
            col_e1, col_e2, col_e3 = st.columns(3)
            with col_e1:
                has_packaging = st.checkbox("Packaging / Box Photos Included", value=True)
            with col_e2:
                days_delivery = st.number_input("Days Since Delivery", min_value=0, value=2)
            with col_e3:
                days_issue = st.number_input("Days Since Issue Reported", min_value=0, value=1)

            delivery_notes = st.text_input("Packaging / Delivery Notes (Optional)")
            ev_customer_message = st.text_area("Message to Reviewer (Optional)")
            submit_ev = st.form_submit_button(
                "Submit Evidence", type="primary", use_container_width=True
            )

        if submit_ev:
            accepted, file_errors = validate_evidence_files(
                list(uploaded_files or []),
                max_file_bytes=config.max_evidence_file_bytes,
                allowed_extensions=config.allowed_evidence_extensions,
            )
            if file_errors:
                for err in file_errors:
                    st.error(err)
            else:
                try:
                    ev_payload = build_evidence_payload(
                        validated_files=accepted,
                        has_packaging_evidence=has_packaging,
                        days_since_delivery=int(days_delivery),
                        days_since_issue_reported=int(days_issue),
                        delivery_notes=delivery_notes,
                        customer_message=ev_customer_message,
                    )
                except ValueError as val_err:
                    st.warning(str(val_err))
                else:
                    with st.spinner("Submitting evidence..."):
                        try:
                            res = client.submit_evidence(int(ev_refund_id), ev_payload)
                        except ViraAPIError as exc:
                            render_api_error(exc)
                        else:
                            st.success("Evidence submitted successfully for human review.")
                            render_key_value_grid(
                                [
                                    ("Refund ID", res.get("refund_id")),
                                    ("Workflow Status", res.get("workflow_status")),
                                    ("image_contents_verified", res.get("image_contents_verified")),
                                ]
                            )
