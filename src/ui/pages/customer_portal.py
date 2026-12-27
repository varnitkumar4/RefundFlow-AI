from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
import uuid

import streamlit as st

from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.auth import SESSION_RECENT_REFUNDS_KEY
from src.ui.components import (
    bump_action_generation,
    finish_ui_action,
    format_status_badge,
    get_action_key,
    is_action_busy,
    render_api_error,
    render_key_value_grid,
    render_page_banner,
    render_status_pill,
    render_step_progress,
    try_begin_action,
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


def _read_uploaded_file_bytes(uploaded_file: Any) -> bytes | None:
    if hasattr(uploaded_file, "getvalue") and callable(uploaded_file.getvalue):
        raw = uploaded_file.getvalue()
        return bytes(raw) if raw is not None else None
    if hasattr(uploaded_file, "read") and callable(uploaded_file.read):
        raw = uploaded_file.read()
        if hasattr(uploaded_file, "seek") and callable(uploaded_file.seek):
            uploaded_file.seek(0)
        return bytes(raw) if raw is not None else None
    return None


def validate_evidence_files(
    files: list[Any],
    *,
    max_file_bytes: int,
    allowed_extensions: tuple[str, ...],
    max_files: int = 5,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate selected uploaded files by extension and size without assuming content validity."""
    accepted: list[dict[str, Any]] = []
    errors: list[str] = []
    normalized_exts = {ext.lower() for ext in allowed_extensions}

    for f in files:
        raw_name = str(getattr(f, "name", "") or "").strip()
        safe_name = Path(raw_name.replace("\\", "/")).name or "unnamed_file"
        ext = Path(safe_name).suffix.lower()
        raw_bytes = _read_uploaded_file_bytes(f)
        size = getattr(f, "size", None)
        if size is None and raw_bytes is not None:
            size = len(raw_bytes)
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

        if len(accepted) >= max_files:
            errors.append(
                f"At most {max_files} evidence files can be attached per refund; skipped '{safe_name}'."
            )
            continue

        entry: dict[str, Any] = {
            "name": safe_name,
            "extension": ext,
            "size": size_int,
            "is_image": ext in _IMAGE_EXTENSIONS,
        }
        if raw_bytes is not None:
            entry["bytes"] = raw_bytes
            raw_type = getattr(f, "type", None)
            if isinstance(raw_type, str) and raw_type.strip():
                entry["mime"] = raw_type.strip()
        accepted.append(entry)

    return accepted, errors


def upload_evidence_files_one_by_one(
    client: ViraAPIClient,
    *,
    refund_id: int,
    validated_files: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Upload validated files individually via multipart API; return (uploaded, duplicates, errors)."""
    uploaded: list[dict[str, Any]] = []
    duplicates: list[str] = []
    errors: list[str] = []

    for item in validated_files:
        raw_bytes = item.get("bytes")
        if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
            errors.append(f"Could not read binary content for '{item.get('name', 'file')}'.")
            continue
        filename = str(item.get("name") or "evidence_file")
        mime = str(item.get("mime") or "application/octet-stream")
        try:
            res = client.upload_refund_evidence_file(
                refund_id,
                filename=filename,
                content=bytes(raw_bytes),
                content_type=mime,
            )
        except ViraAPIError as exc:
            if exc.is_unauthorized:
                raise
            if exc.error_code == "DUPLICATE_EVIDENCE_FILE":
                duplicates.append(f"'{filename}' is already attached to refund #{refund_id}.")
            else:
                errors.append(f"'{filename}': {exc.message} ({exc.error_code})")
        else:
            uploaded.append(res)

    return uploaded, duplicates, errors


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


def format_customer_order_option(order_item: dict[str, Any]) -> str:
    """Format a customer order option label clearly without guessing internal IDs."""
    order_id = order_item.get("order_id")
    payments = order_item.get("payments") or []
    currency = ""
    if payments and payments[0].get("currency"):
        currency = f"{payments[0]['currency']} "
    amount_str = f"{currency}{order_item.get('total_amount')}"
    status = str(order_item.get("eligibility_status") or "").strip().lower()
    if status == "eligible":
        tag = "Eligible"
    elif status == "pending_payment":
        tag = "Payment Pending"
    elif status == "already_refunded":
        existing_id = payments[0].get("existing_refund_id") if payments else None
        tag = f"Existing Refund #{existing_id}" if existing_id else "Already Refunded"
    elif status == "no_payment":
        tag = "No Payment"
    else:
        tag = "Ineligible"
    demo_suffix = " [Demo Data]" if order_item.get("is_demo") else ""
    return f"Order #{order_id} · {amount_str} · {tag}{demo_suffix}"


def format_customer_payment_option(payment_item: dict[str, Any]) -> str:
    """Format a linked payment transaction option label for selection."""
    txn_id = payment_item.get("transaction_id")
    currency = f"{payment_item['currency']} " if payment_item.get("currency") else ""
    amt = f"{currency}{payment_item.get('payment_amount')}"
    pay_status = str(payment_item.get("payment_status") or "unknown")
    eligibility = "Eligible" if payment_item.get("eligible") else str(
        payment_item.get("eligibility_status") or "ineligible"
    ).replace("_", " ").title()
    demo_suffix = " [Demo Data]" if payment_item.get("is_demo") else ""
    return f"Transaction #{txn_id} · {amt} ({pay_status}) · {eligibility}{demo_suffix}"


def summarize_customer_order_eligibility(
    order_item: dict[str, Any],
    payment_item: dict[str, Any] | None,
) -> tuple[bool, str, str]:
    """Return `(is_eligible, banner_level, banner_message)` for the selected order/payment."""
    if payment_item is None:
        return (
            False,
            "warning",
            str(
                order_item.get("eligibility_reason")
                or "No payment transaction has been recorded for this order yet."
            ),
        )

    is_eligible = bool(payment_item.get("eligible"))
    e_status = str(payment_item.get("eligibility_status") or "").strip().lower()
    reason = str(payment_item.get("eligibility_reason") or "").strip()

    if is_eligible:
        return (True, "success", reason or "Order and payment verified for refund submission.")
    if e_status == "pending_payment":
        return (
            False,
            "info",
            reason or "Payment is still pending confirmation and cannot be refunded yet.",
        )
    if e_status == "already_refunded":
        return (
            False,
            "warning",
            reason or "An active or completed refund request already exists for this transaction.",
        )
    return (
        False,
        "warning",
        reason or "This order payment is not eligible for a refund.",
    )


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
        with col_info:
            st.markdown(
                """
                <div class="vira-card">
                    <div style="font-weight:600;margin-bottom:0.45rem;">How Review Works</div>
                    <div class="vira-muted" style="line-height:1.55;">
                        1. Select one of your verified orders and linked payments.<br>
                        2. Five AI agents check policy eligibility, duplicate risk, and evidence.<br>
                        3. Approved refunds always require authorized human sign-off before settlement.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_form:
            st.subheader("Request a Refund")
            orders_load_error: ViraAPIError | None = None
            orders_list: list[dict[str, Any]] = []
            with st.spinner("Loading your orders..."):
                try:
                    orders_payload = client.list_customer_orders()
                    orders_list = list(orders_payload.get("orders") or [])
                except ViraAPIError as exc:
                    if exc.is_unauthorized:
                        raise
                    orders_load_error = exc

            submitted = False
            order_id = 0
            transaction_id = 0
            refund_amount = "25.00"
            refund_reason = ""
            customer_message = ""
            idempotency_key = ""

            if orders_load_error is not None:
                render_api_error(orders_load_error)
            elif not orders_list:
                st.markdown(
                    """
                    <div class="vira-card">
                        <div style="font-size:1.02rem;font-weight:600;margin-bottom:0.35rem;">
                            No Orders Found for Your Account
                        </div>
                        <div class="vira-muted" style="line-height:1.55;">
                            You do not have any recorded orders yet. Once a completed order and
                            payment transaction are linked to your account, they will appear here
                            automatically so you can request a refund without typing IDs manually.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                order_indices = list(range(len(orders_list)))
                default_order_idx = next(
                    (idx for idx, item in enumerate(orders_list) if item.get("has_eligible_payment")),
                    0,
                )
                selected_order_idx = st.selectbox(
                    "Select Order",
                    options=order_indices,
                    index=default_order_idx,
                    format_func=lambda idx: format_customer_order_option(orders_list[idx]),
                    key="cust_selected_order_idx",
                )
                selected_order = orders_list[int(selected_order_idx)]
                order_payments: list[dict[str, Any]] = list(selected_order.get("payments") or [])

                selected_payment: dict[str, Any] | None = None
                if len(order_payments) == 1:
                    selected_payment = order_payments[0]
                elif len(order_payments) > 1:
                    pay_indices = list(range(len(order_payments)))
                    default_pay_idx = next(
                        (idx for idx, p in enumerate(order_payments) if p.get("eligible")),
                        0,
                    )
                    selected_pay_idx = st.selectbox(
                        "Select Payment Transaction",
                        options=pay_indices,
                        index=default_pay_idx,
                        format_func=lambda idx: format_customer_payment_option(order_payments[idx]),
                        key=f"cust_selected_pay_idx_{selected_order.get('order_id')}",
                    )
                    selected_payment = order_payments[int(selected_pay_idx)]

                is_eligible, banner_level, banner_msg = summarize_customer_order_eligibility(
                    selected_order,
                    selected_payment,
                )

                pay_currency = (
                    str(selected_payment.get("currency") or "").strip()
                    if selected_payment is not None
                    else ""
                )
                pay_amount_display = (
                    f"{pay_currency + ' ' if pay_currency else ''}{selected_payment.get('payment_amount')}"
                    if selected_payment is not None
                    else "—"
                )
                existing_ref_display = "None"
                if selected_payment is not None and selected_payment.get("existing_refund_id"):
                    existing_ref_display = (
                        f"#{selected_payment.get('existing_refund_id')} "
                        f"({selected_payment.get('existing_refund_status')})"
                    )

                kv_items: list[tuple[str, Any]] = [
                    ("Order ID", f"#{selected_order.get('order_id')}"),
                    ("Order Total", selected_order.get("total_amount")),
                    (
                        "Transaction ID",
                        f"#{selected_payment.get('transaction_id')}"
                        if selected_payment is not None
                        else "None",
                    ),
                    ("Payment Amount", pay_amount_display),
                    (
                        "Payment Status",
                        selected_payment.get("payment_status")
                        if selected_payment is not None
                        else "None",
                    ),
                    ("Refund Eligibility", "Eligible" if is_eligible else banner_msg),
                    ("Existing Refund", existing_ref_display),
                ]
                is_demo_record = bool(
                    selected_order.get("is_demo")
                    or (selected_payment is not None and selected_payment.get("is_demo"))
                )
                if is_demo_record:
                    kv_items.append(
                        (
                            "Record Type",
                            selected_order.get("demo_label")
                            or (selected_payment or {}).get("demo_label")
                            or "Demo Data (Synthetic)",
                        )
                    )

                render_key_value_grid(kv_items)
                if is_demo_record:
                    st.caption(
                        "Demo Mode: Synthetic order and mock completed payment provisioned for refund testing."
                    )

                if not is_eligible:
                    getattr(st, banner_level)(banner_msg)

                if selected_payment is not None:
                    selected_order_id = int(selected_order["order_id"])
                    selected_txn_id = int(selected_payment["transaction_id"])
                    default_amt_str = str(selected_payment.get("payment_amount") or "25.00")
                    submit_action_key = "cust_submit_refund"

                    with st.form("customer_refund_submit_form"):
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            order_id = st.number_input(
                                "Order ID",
                                min_value=1,
                                step=1,
                                value=selected_order_id,
                                key=f"cust_order_id_{selected_order_id}_{selected_txn_id}",
                            )
                        with col2:
                            transaction_id = st.number_input(
                                "Payment Transaction ID",
                                min_value=1,
                                step=1,
                                value=selected_txn_id,
                                key=f"cust_txn_id_{selected_order_id}_{selected_txn_id}",
                            )
                        with col3:
                            refund_amount = st.text_input(
                                "Requested Refund Amount",
                                value=default_amt_str,
                                key=f"cust_refund_amt_{selected_order_id}_{selected_txn_id}",
                            )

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
                        default_idem = (
                            st.session_state.get("_draft_idem_key")
                            or f"ui-{uuid.uuid4().hex[:12]}"
                        )
                        st.session_state["_draft_idem_key"] = default_idem
                        idempotency_key = st.text_input(
                            "Idempotency Key (prevents duplicate submissions on retry)",
                            value=default_idem,
                            max_chars=128,
                            key=f"cust_idem_key_{idem_nonce}",
                        )
                        submit_slot = st.empty()
                        submitted = submit_slot.form_submit_button(
                            "Submit Refund Request",
                            type="primary",
                            use_container_width=True,
                            key=get_action_key(submit_action_key),
                            disabled=is_action_busy(submit_action_key),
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
                if not try_begin_action(submit_action_key):
                    st.warning("Refund submission is already in progress. Please wait.")
                else:
                    next_gen = bump_action_generation(submit_action_key)
                    submit_slot.form_submit_button(
                        "Submit Refund Request",
                        type="primary",
                        use_container_width=True,
                        key=f"{submit_action_key}_busy_{next_gen}",
                        disabled=True,
                    )
                    res: dict[str, Any] | None = None
                    api_exc: ViraAPIError | None = None
                    with st.spinner("Submitting refund request and running review workflow..."):
                        try:
                            res = client.submit_refund(payload)
                        except ViraAPIError as exc:
                            if exc.is_unauthorized:
                                raise
                            api_exc = exc
                        finally:
                            finish_ui_action(submit_action_key)
                            submit_slot.form_submit_button(
                                "Submit Refund Request",
                                type="primary",
                                use_container_width=True,
                                key=get_action_key(submit_action_key),
                                disabled=False,
                            )

                    if api_exc is not None:
                        if api_exc.is_conflict:
                            st.warning(
                                f"Duplicate / Conflict ({api_exc.error_code}): {api_exc.message}"
                            )
                        else:
                            render_api_error(api_exc)
                    elif res is not None:
                        rid = res.get("refund_id")
                        if rid is not None:
                            recent = list(
                                st.session_state.get(SESSION_RECENT_REFUNDS_KEY) or []
                            )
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

        status_action_key = "cust_load_status"
        status_btn_slot = st.empty()
        if status_btn_slot.button(
            "Load Refund Status & Details",
            key=get_action_key(status_action_key),
            type="primary",
            disabled=is_action_busy(status_action_key),
        ):
            if not try_begin_action(status_action_key):
                st.warning("Already loading refund status. Please wait.")
            else:
                next_gen = bump_action_generation(status_action_key)
                status_btn_slot.button(
                    "Load Refund Status & Details",
                    key=f"{status_action_key}_busy_{next_gen}",
                    type="primary",
                    disabled=True,
                )
                status_data: dict[str, Any] | None = None
                detail_data: dict[str, Any] | None = None
                status_exc: ViraAPIError | None = None
                with st.spinner("Fetching refund status & details..."):
                    try:
                        status_data = client.get_refund_status(int(lookup_refund_id))
                        detail_data = client.get_refund_detail(int(lookup_refund_id))
                    except ViraAPIError as exc:
                        if exc.is_unauthorized:
                            raise
                        status_exc = exc
                    finally:
                        finish_ui_action(status_action_key)
                        status_btn_slot.button(
                            "Load Refund Status & Details",
                            key=get_action_key(status_action_key),
                            type="primary",
                            disabled=False,
                        )

                if status_exc is not None:
                    render_api_error(status_exc)
                elif status_data is not None and detail_data is not None:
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
        st.subheader("Upload & Submit Customer Evidence")
        st.info(
            "Selected files (PNG, JPG/JPEG, WEBP, PDF up to 5 MB each, max 5 per refund) are stored "
            "persistently for human reviewer inspection. Files are **not** marked as verified solely by "
            "uploading (`image_contents_verified=False`)."
        )
        ev_action_key = "cust_submit_evidence"
        upload_only_key = "cust_upload_evidence_files"

        col_ev_id, col_ev_load = st.columns([2, 1])
        with col_ev_id:
            ev_refund_id = st.number_input(
                "Refund ID",
                min_value=1,
                step=1,
                value=int(default_lookup),
                key="cust_ev_refund_id",
            )
        with col_ev_load:
            st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
            if st.button("Load Uploaded Files", key="cust_load_ev_files_btn", use_container_width=True):
                try:
                    ev_list = client.list_refund_evidence_files(int(ev_refund_id))
                    st.session_state[f"cust_ev_files_{int(ev_refund_id)}"] = ev_list
                except ViraAPIError as exc:
                    if exc.is_unauthorized:
                        raise
                    render_api_error(exc)

        cached_ev_list = st.session_state.get(f"cust_ev_files_{int(ev_refund_id)}")
        if isinstance(cached_ev_list, dict):
            atts = cached_ev_list.get("attachments") or []
            max_allowed = cached_ev_list.get("max_files_per_refund", 5)
            st.caption(f"Stored Attachments for Refund #{int(ev_refund_id)}: {len(atts)} / {max_allowed}")
            if atts:
                st.dataframe(
                    [
                        {
                            "ID": a.get("attachment_id"),
                            "Filename": a.get("filename"),
                            "Type": a.get("content_type"),
                            "Bytes": a.get("size_bytes"),
                            "SHA-256": str(a.get("sha256_hash") or "")[:12],
                            "Uploaded (UTC)": str(a.get("uploaded_at") or ""),
                        }
                        for a in atts
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No evidence files uploaded yet for this refund.")

        with st.form("customer_evidence_form"):
            uploaded_files = st.file_uploader(
                "Select Evidence Files (.png, .jpg, .jpeg, .webp, .pdf — max 5 MB each, max 5 files)",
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

            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                upload_only_slot = st.empty()
                upload_only_clicked = upload_only_slot.form_submit_button(
                    "Upload Files Only",
                    use_container_width=True,
                    key=get_action_key(upload_only_key),
                    disabled=is_action_busy(upload_only_key) or is_action_busy(ev_action_key),
                )
            with col_btn2:
                ev_submit_slot = st.empty()
                submit_ev = ev_submit_slot.form_submit_button(
                    "Upload Files & Submit Evidence Review",
                    type="primary",
                    use_container_width=True,
                    key=get_action_key(ev_action_key),
                    disabled=is_action_busy(ev_action_key) or is_action_busy(upload_only_key),
                )

        if upload_only_clicked:
            accepted, file_errors = validate_evidence_files(
                list(uploaded_files or []),
                max_file_bytes=config.max_evidence_file_bytes,
                allowed_extensions=config.allowed_evidence_extensions,
            )
            if file_errors:
                for err in file_errors:
                    st.error(err)
            elif not accepted:
                st.warning("Please choose at least one valid evidence file to upload.")
            elif not try_begin_action(upload_only_key):
                st.warning("File upload is already in progress. Please wait.")
            else:
                next_gen = bump_action_generation(upload_only_key)
                upload_only_slot.form_submit_button(
                    "Upload Files Only",
                    use_container_width=True,
                    key=f"{upload_only_key}_busy_{next_gen}",
                    disabled=True,
                )
                try:
                    with st.spinner("Uploading evidence files securely one by one..."):
                        up_ok, up_dups, up_errs = upload_evidence_files_one_by_one(
                            client,
                            refund_id=int(ev_refund_id),
                            validated_files=accepted,
                        )
                    for item in up_ok:
                        st.success(
                            f"Uploaded '{item.get('filename')}' ({item.get('content_type')}, {item.get('size_bytes')} bytes)."
                        )
                    for dup_msg in up_dups:
                        st.warning(dup_msg)
                    for err_msg in up_errs:
                        st.error(err_msg)
                    if up_ok:
                        try:
                            st.session_state[f"cust_ev_files_{int(ev_refund_id)}"] = (
                                client.list_refund_evidence_files(int(ev_refund_id))
                            )
                        except ViraAPIError:
                            pass
                finally:
                    finish_ui_action(upload_only_key)
                    upload_only_slot.form_submit_button(
                        "Upload Files Only",
                        use_container_width=True,
                        key=get_action_key(upload_only_key),
                        disabled=False,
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
                    if not try_begin_action(ev_action_key):
                        st.warning("Evidence submission is already in progress. Please wait.")
                    else:
                        next_gen = bump_action_generation(ev_action_key)
                        ev_submit_slot.form_submit_button(
                            "Upload Files & Submit Evidence Review",
                            type="primary",
                            use_container_width=True,
                            key=f"{ev_action_key}_busy_{next_gen}",
                            disabled=True,
                        )
                        ev_res: dict[str, Any] | None = None
                        ev_exc: ViraAPIError | None = None
                        up_errs: list[str] = []
                        with st.spinner("Uploading files and submitting evidence for human review..."):
                            try:
                                if accepted:
                                    up_ok, up_dups, up_errs = upload_evidence_files_one_by_one(
                                        client,
                                        refund_id=int(ev_refund_id),
                                        validated_files=accepted,
                                    )
                                    for item in up_ok:
                                        st.success(
                                            f"Uploaded '{item.get('filename')}' ({item.get('content_type')}, {item.get('size_bytes')} bytes)."
                                        )
                                    for dup_msg in up_dups:
                                        st.warning(dup_msg)
                                    for err_msg in up_errs:
                                        st.error(err_msg)
                                if not up_errs:
                                    ev_res = client.submit_evidence(int(ev_refund_id), ev_payload)
                            except ViraAPIError as exc:
                                if exc.is_unauthorized:
                                    raise
                                ev_exc = exc
                            finally:
                                finish_ui_action(ev_action_key)
                                ev_submit_slot.form_submit_button(
                                    "Upload Files & Submit Evidence Review",
                                    type="primary",
                                    use_container_width=True,
                                    key=get_action_key(ev_action_key),
                                    disabled=False,
                                )

                        if ev_exc is not None:
                            render_api_error(ev_exc)
                        elif ev_res is not None:
                            try:
                                st.session_state[f"cust_ev_files_{int(ev_refund_id)}"] = (
                                    client.list_refund_evidence_files(int(ev_refund_id))
                                )
                            except ViraAPIError:
                                pass
                            st.success("Evidence submitted successfully for human review.")
                            render_key_value_grid(
                                [
                                    ("Refund ID", ev_res.get("refund_id")),
                                    ("Workflow Status", ev_res.get("workflow_status")),
                                    ("image_contents_verified", ev_res.get("image_contents_verified")),
                                ]
                            )
