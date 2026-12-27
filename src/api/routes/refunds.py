from datetime import datetime
from decimal import Decimal
import hashlib
import json
import time
from typing import Any

from fastapi import APIRouter, Depends, File, Header, HTTPException, Path, Request, UploadFile
from fastapi.responses import JSONResponse
import psycopg
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.api.dependencies import (
    AuthenticatedCaller,
    get_db,
    get_thread_store,
    get_workflow,
    require_customer_caller,
    validate_razorpay_webhook_created_at,
    verify_razorpay_webhook_signature,
    verify_webhook_hmac_signature,
)
from src.api.schemas import (
    APIErrorResponse,
    CustomerNotificationSummary,
    CustomerOrderItem,
    CustomerOrderListResponse,
    CustomerOrderPaymentItem,
    CustomerPaymentAttemptSummary,
    EvidenceAttachmentListResponse,
    EvidenceAttachmentMetadataResponse,
    EvidenceSubmissionAPIRequest,
    RefundDetailResponse,
    RefundStatusResponse,
    RefundSubmitAPIRequest,
    RefundWorkflowResponse,
    WebhookRefundSubmitAPIRequest,
)
from src.api.thread_store import WorkflowThreadStoreProtocol
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import is_demo_payment_transaction
from src.database.crud.evidence import (
    DEFAULT_MAX_EVIDENCE_FILES_PER_REFUND,
    UPLOADABLE_REFUND_STATUSES,
    DuplicateEvidenceAttachmentError,
    EvidenceAttachmentLimitExceededError,
    EvidenceRefundNotFoundError,
    InvalidEvidenceStateError,
    create_evidence_attachment,
    list_evidence_attachment_metadata,
)
from src.database.crud.order import get_order_by_id, get_orders_by_customer_id
from src.database.crud.payment import get_payment_by_id, get_payment_by_provider_payment_id
from src.database.crud.payment_attempt import (
    get_payment_attempts_by_refund_id,
    update_payment_attempt_status,
)
from src.database.crud.refund import get_refund_by_id
from src.database.models import (
    PaymentAttempt,
    PaymentTransaction,
    ReconciliationCase,
    RefundRequest,
    WebhookEventRecord,
)
from src.graph.checkpointer import extract_checkpoint_ref
from src.graph.refund_workflow import resume_evidence_collection, run_refund_workflow
from src.graph.workflow_state import RefundWorkflowRequest
from src.services.approval_service import verify_authorized_approval
from src.services.audit_service import record_audit_event
from src.services.evidence_files import (
    DEFAULT_MAX_EVIDENCE_FILE_BYTES,
    EvidenceValidationError,
    validate_evidence_file,
)
from src.services.manual_reconciliation import (
    EVENT_GATEWAY_OUTCOME_VERIFIED,
    EVENT_RECONCILIATION_APPROVED,
    EVENT_RECONCILIATION_CASE_RESOLVED,
)
from src.services.notification_service import get_notifications_by_refund_id
from src.services.order_verification import verify_order
from src.services.payment_verification import ELIGIBLE_PAYMENT_STATUSES
from src.services.payment_gateway import (
    EVENT_PAYMENT_EXECUTION_FAILED,
    EVENT_PAYMENT_EXECUTION_SUCCEEDED,
)
from src.services.refund_status import transition_refund_status
from src.utils.currency import (
    DEFAULT_CURRENCY,
    decimal_amount_to_minor_units,
    normalize_and_validate_currency,
)
from src.services.refund_status import transition_refund_status
from src.utils.logger import get_logger, sanitize_log_text

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["refunds"])

_HUMAN_REVIEW_DB_STATUSES: frozenset[str] = frozenset(
    {"pending", "under_review", "awaiting_evidence", "pending_approval"}
)
_RECONCILIATION_DB_STATUSES: frozenset[str] = frozenset(
    {"manual_reconciliation", "escalated_to_finance"}
)


def _error_detail(
    error_code: str,
    message: str,
    details: list[str] | None = None,
) -> dict[str, Any]:
    return APIErrorResponse(
        error_code=error_code,
        message=message,
        details=details or [],
    ).model_dump()


def _inspect_state_snapshot(
    workflow: Any, thread_id: str | None
) -> tuple[dict[str, Any], bool, bool, str | None]:
    """Return `(state_values, checkpoint_available, interrupted, checkpoint_ref)`.

    Propagates database/connection failures rather than fabricating missing state,
    while handling missing or corrupt checkpoint deserializations safely.
    """
    if workflow is None or not thread_id:
        return {}, False, False, None
    try:
        snapshot = workflow.get_state({"configurable": {"thread_id": thread_id}})
    except (psycopg.Error, SQLAlchemyError):
        raise
    except Exception as exc:
        logger.warning("Checkpoint state lookup failed for thread %s: %s", thread_id, type(exc).__name__)
        return {}, False, False, None

    if snapshot is None:
        return {}, False, False, None
    values = getattr(snapshot, "values", None)
    if not isinstance(values, dict) or not values:
        return {}, False, False, None
    interrupted = bool(getattr(snapshot, "next", None))
    return values, True, interrupted, extract_checkpoint_ref(snapshot)


def _safe_get_state_values(workflow: Any, thread_id: str | None) -> tuple[dict[str, Any], bool, bool]:
    """Return `(state_values, checkpoint_available, interrupted)` without failing on missing checkpoints."""
    values, cp_available, interrupted, _ = _inspect_state_snapshot(workflow, thread_id)
    return values, cp_available, interrupted


def _collect_verification_codes(obj: Any, codes: list[str]) -> None:
    if obj is None:
        return
    if isinstance(obj, dict):
        single = obj.get("failure_code")
        if single:
            codes.append(str(single))
        many = obj.get("failure_codes")
        if isinstance(many, (list, tuple)):
            codes.extend(str(c) for c in many)
        _collect_verification_codes(obj.get("order_verification"), codes)
        _collect_verification_codes(obj.get("payment_verification"), codes)
        return

    single = getattr(obj, "failure_code", None)
    if single:
        codes.append(str(single))
    many = getattr(obj, "failure_codes", None)
    if isinstance(many, (list, tuple)):
        codes.extend(str(c) for c in many)
    _collect_verification_codes(getattr(obj, "order_verification", None), codes)
    _collect_verification_codes(getattr(obj, "payment_verification", None), codes)


def _is_verification_failed(result: Any, state_values: dict[str, Any]) -> bool:
    for candidate in (
        getattr(result, "verification_result", None),
        state_values.get("verification_result"),
    ):
        if isinstance(candidate, dict) and candidate.get("is_verified") is False:
            return True
        if candidate is not None and getattr(candidate, "is_verified", None) is False:
            return True
    return False


def _extract_failure_codes(result: Any, state_values: dict[str, Any]) -> list[str]:
    codes: list[str] = []
    direct_codes = getattr(result, "failure_codes", None)
    if isinstance(direct_codes, (list, tuple)):
        codes.extend(str(c) for c in direct_codes)

    _collect_verification_codes(getattr(result, "verification_result", None), codes)
    _collect_verification_codes(state_values.get("verification_result"), codes)
    _collect_verification_codes(getattr(result, "eligibility_result", None), codes)
    _collect_verification_codes(state_values.get("eligibility_result"), codes)

    return list(dict.fromkeys(codes))


def _resolve_image_verified_flag(
    submitted_evidence: Any,
    state_values: dict[str, Any],
) -> bool | None:
    evidence_result = state_values.get("evidence_result")
    if isinstance(evidence_result, dict) and "image_contents_verified" in evidence_result:
        val = evidence_result.get("image_contents_verified")
        if val is False:
            return False
    elif evidence_result is not None and hasattr(evidence_result, "image_contents_verified"):
        if getattr(evidence_result, "image_contents_verified") is False:
            return False

    if submitted_evidence is not None:
        if getattr(submitted_evidence, "has_photos", False) or bool(
            getattr(submitted_evidence, "photo_descriptions", ())
        ):
            return False
    return None


def _build_workflow_response(
    result: Any,
    thread_id: str | None,
    state_values: dict[str, Any],
    submitted_evidence: Any = None,
) -> RefundWorkflowResponse:
    refund_status = getattr(result, "refund_status", None)
    workflow_status = str(getattr(result, "workflow_status", "unknown"))
    interrupted = bool(getattr(result, "interrupted", False))

    requires_human_review = bool(
        state_values.get(
            "requires_human_review",
            workflow_status in {"awaiting_human_approval", "manual_review_required", "awaiting_customer_evidence"},
        )
    )
    requires_manual_reconciliation = bool(
        state_values.get(
            "requires_manual_reconciliation",
            workflow_status in {"manual_reconciliation_required", "escalated_to_finance"},
        )
    )
    missing_information = list(
        getattr(result, "missing_information", None)
        or state_values.get("missing_information")
        or []
    )
    message = str(
        getattr(result, "status_message", None)
        or state_values.get("status_message")
        or f"Workflow status: {workflow_status}"
    )

    return RefundWorkflowResponse(
        thread_id=thread_id,
        refund_id=getattr(result, "refund_id", None),
        order_id=getattr(result, "order_id", None),
        refund_status=refund_status,
        workflow_status=workflow_status,
        routing_decision=getattr(result, "routing_decision", None),
        interrupted=interrupted,
        requires_human_review=requires_human_review,
        requires_manual_reconciliation=requires_manual_reconciliation,
        missing_information=missing_information,
        image_contents_verified=_resolve_image_verified_flag(submitted_evidence, state_values),
        message=message,
        can_auto_approve=False,
        can_execute_refund=False,
    )


def _ingest_refund_request(
    *,
    request: Request,
    db: Session,
    customer_id: int,
    payload: RefundSubmitAPIRequest | WebhookRefundSubmitAPIRequest,
    workflow: Any,
    thread_store: WorkflowThreadStoreProtocol,
) -> JSONResponse:
    if workflow is None:
        raise HTTPException(
            status_code=503,
            detail=_error_detail(
                "WORKFLOW_UNAVAILABLE",
                "Refund workflow runtime is not initialized.",
            ),
        )

    order_check = verify_order(db, order_id=payload.order_id, customer_id=customer_id)
    if not order_check.is_verified:
        if order_check.failure_code in {"ORDER_NOT_FOUND", "CUSTOMER_NOT_FOUND"}:
            raise HTTPException(
                status_code=404,
                detail=_error_detail(
                    order_check.failure_code,
                    order_check.message,
                    [order_check.failure_code],
                ),
            )
        if order_check.failure_code == "CUSTOMER_MISMATCH":
            raise HTTPException(
                status_code=403,
                detail=_error_detail(
                    "CUSTOMER_OWNERSHIP_MISMATCH",
                    "Order does not belong to the authenticated customer.",
                    ["CUSTOMER_MISMATCH"],
                ),
            )
        raise HTTPException(
            status_code=503 if order_check.failure_code == "DATABASE_ERROR" else 400,
            detail=_error_detail(
                order_check.failure_code or "ORDER_VERIFICATION_FAILED",
                order_check.message,
                [order_check.failure_code] if order_check.failure_code else [],
            ),
        )

    workflow_req = RefundWorkflowRequest(
        customer_id=customer_id,
        order_id=payload.order_id,
        transaction_id=payload.transaction_id,
        refund_amount=payload.refund_amount,
        refund_reason=payload.refund_reason,
        idempotency_key=payload.idempotency_key,
        customer_message=payload.customer_message,
        submitted_evidence=payload.submitted_evidence,
    )

    invocation_thread_id = thread_store.generate_thread_id()
    reserved_idem_key: str | None = None
    if payload.idempotency_key:
        clean_idem = payload.idempotency_key.strip()
        if clean_idem:
            owner_tid = thread_store.register_idempotency_thread(
                clean_idem,
                invocation_thread_id,
                customer_id=customer_id,
                workflow_status="in_progress",
            )
            if owner_tid == invocation_thread_id:
                reserved_idem_key = clean_idem
            else:
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    meta = thread_store.get_thread_metadata(owner_tid)
                    if meta is None or meta.get("workflow_status") != "in_progress":
                        break
                    time.sleep(0.025)

    run_fn = getattr(request.app.state, "run_workflow_fn", run_refund_workflow)
    email_provider = getattr(request.app.state, "email_provider", None)
    session_factory = getattr(request.app.state, "session_factory", None)

    run_kwargs: dict[str, Any] = {
        "thread_id": invocation_thread_id,
        "compiled_workflow": workflow,
        "default_email_provider": email_provider,
    }
    if session_factory is not None:
        run_kwargs["session_factory"] = session_factory

    try:
        result = run_fn(workflow_req, **run_kwargs)
    except Exception:
        if reserved_idem_key is not None:
            thread_store.release_idempotency_reservation(invocation_thread_id)
        raise

    state_values, _, _, checkpoint_ref = _inspect_state_snapshot(workflow, invocation_thread_id)
    workflow_status = str(getattr(result, "workflow_status", ""))
    routing_decision = str(getattr(result, "routing_decision", "") or "")
    status_message = str(getattr(result, "status_message", "") or "")

    if workflow_status == "idempotent_replay":
        canonical_thread_id = (
            thread_store.get_thread_id_for_refund(result.refund_id)
            if getattr(result, "refund_id", None) is not None
            else None
        )
        if canonical_thread_id is None and payload.idempotency_key:
            canonical_thread_id = thread_store.get_thread_id_for_idempotency_key(
                payload.idempotency_key
            )
        if canonical_thread_id is None:
            canonical_thread_id = invocation_thread_id

        if getattr(result, "refund_id", None) is not None and (
            reserved_idem_key is not None or canonical_thread_id == invocation_thread_id
        ):
            try:
                canonical_thread_id = thread_store.register_refund_thread(
                    result.refund_id,
                    canonical_thread_id,
                    customer_id=customer_id,
                    idempotency_key=payload.idempotency_key,
                    workflow_status=workflow_status,
                    routing_decision=routing_decision or None,
                    checkpoint_ref=checkpoint_ref,
                )
            except ValueError:
                existing_tid = thread_store.get_thread_id_for_refund(result.refund_id)
                if existing_tid is None:
                    raise
                canonical_thread_id = existing_tid
                if reserved_idem_key is not None and existing_tid != invocation_thread_id:
                    thread_store.release_idempotency_reservation(invocation_thread_id)
        elif reserved_idem_key is not None and canonical_thread_id != invocation_thread_id:
            thread_store.release_idempotency_reservation(invocation_thread_id)
        elif getattr(result, "refund_id", None) is None and payload.idempotency_key and reserved_idem_key is not None:
            thread_store.register_idempotency_thread(
                payload.idempotency_key,
                canonical_thread_id,
                customer_id=customer_id,
                workflow_status=workflow_status,
            )

        canonical_values, _, _ = _safe_get_state_values(workflow, canonical_thread_id)
        response_payload = _build_workflow_response(
            result=result,
            thread_id=canonical_thread_id,
            state_values=canonical_values or state_values,
            submitted_evidence=payload.submitted_evidence,
        )
        return JSONResponse(status_code=200, content=response_payload.model_dump(mode="json"))

    if workflow_status in {"idempotency_conflict", "duplicate_blocked"}:
        if reserved_idem_key is not None:
            thread_store.release_idempotency_reservation(invocation_thread_id)
        raise HTTPException(
            status_code=409,
            detail=_error_detail(
                workflow_status.upper(),
                status_message or "Duplicate or conflicting refund request.",
            ),
        )

    if (
        workflow_status in {"verification_failed", "invalid_request"}
        or routing_decision == "reject_verification_failed"
        or _is_verification_failed(result, state_values)
    ):
        if reserved_idem_key is not None:
            thread_store.release_idempotency_reservation(invocation_thread_id)
        failure_codes = _extract_failure_codes(result, state_values)
        lower_msg = status_message.lower()
        if (
            "ORDER_NOT_FOUND" in failure_codes
            or "CUSTOMER_NOT_FOUND" in failure_codes
            or ("order" in lower_msg and "not found" in lower_msg)
        ):
            raise HTTPException(
                status_code=404,
                detail=_error_detail(
                    "ORDER_NOT_FOUND",
                    "Order not found.",
                    failure_codes,
                ),
            )
        if (
            "CUSTOMER_OWNERSHIP_MISMATCH" in failure_codes
            or "CUSTOMER_MISMATCH" in failure_codes
            or "does not belong" in lower_msg
            or "ownership" in lower_msg
        ):
            raise HTTPException(
                status_code=403,
                detail=_error_detail(
                    "CUSTOMER_OWNERSHIP_MISMATCH",
                    "Order does not belong to the authenticated customer.",
                    failure_codes,
                ),
            )
        raise HTTPException(
            status_code=400,
            detail=_error_detail(
                "VERIFICATION_FAILED",
                status_message or "Refund request failed validation or verification.",
                failure_codes,
            ),
        )

    if getattr(result, "refund_id", None) is not None:
        thread_store.register_refund_thread(
            result.refund_id,
            invocation_thread_id,
            customer_id=customer_id,
            idempotency_key=payload.idempotency_key,
            workflow_status=workflow_status or None,
            routing_decision=routing_decision or None,
            checkpoint_ref=checkpoint_ref,
        )
    elif payload.idempotency_key:
        thread_store.register_idempotency_thread(
            payload.idempotency_key,
            invocation_thread_id,
            customer_id=customer_id,
            workflow_status=workflow_status or None,
        )

    response_payload = _build_workflow_response(
        result=result,
        thread_id=invocation_thread_id,
        state_values=state_values,
        submitted_evidence=payload.submitted_evidence,
    )
    http_status = 202 if response_payload.interrupted else 200
    return JSONResponse(status_code=http_status, content=response_payload.model_dump(mode="json"))


_PENDING_PAYMENT_STATUSES: frozenset[str] = frozenset(
    {"pending", "processing", "authorized", "created", "initiated"}
)


def _evaluate_payment_refund_eligibility(
    *,
    order: Any,
    payment: PaymentTransaction,
    refunds: list[RefundRequest],
) -> tuple[bool, str, str, int | None, str | None]:
    """Evaluate customer-facing refund eligibility using authoritative payment & refund rules."""
    active_refund = next(
        (r for r in refunds if (r.refund_status or "").strip().lower() != "rejected"),
        None,
    )
    if active_refund is not None:
        return (
            False,
            "already_refunded",
            f"Refund request #{active_refund.refund_id} is already {active_refund.refund_status}.",
            active_refund.refund_id,
            active_refund.refund_status,
        )

    latest_rejected = refunds[-1] if refunds else None
    latest_id = latest_rejected.refund_id if latest_rejected is not None else None
    latest_status = latest_rejected.refund_status if latest_rejected is not None else None

    normalized_status = (payment.payment_status or "").strip().lower()
    if normalized_status in _PENDING_PAYMENT_STATUSES:
        return (
            False,
            "pending_payment",
            "Payment is still pending confirmation and cannot be refunded yet.",
            latest_id,
            latest_status,
        )
    if normalized_status not in ELIGIBLE_PAYMENT_STATUSES:
        return (
            False,
            "ineligible_payment_status",
            f"Payment status '{payment.payment_status}' is not eligible for a refund.",
            latest_id,
            latest_status,
        )

    if payment.payment_amount <= Decimal("0") or payment.payment_amount > order.total_amount:
        return (
            False,
            "ineligible_amount",
            "Payment amount is outside the eligible refund range for this order.",
            latest_id,
            latest_status,
        )

    return (
        True,
        "eligible",
        "Eligible for refund",
        latest_id,
        latest_status,
    )


@router.get(
    "/orders",
    response_model=CustomerOrderListResponse,
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        422: {"model": APIErrorResponse},
    },
)
def list_customer_orders(
    request: Request,
    caller: AuthenticatedCaller = Depends(require_customer_caller),
    db: Session = Depends(get_db),
) -> CustomerOrderListResponse:
    """List authenticated customer's orders and linked payment transactions."""
    if "customer_id" in request.query_params:
        raise HTTPException(
            status_code=422,
            detail=_error_detail(
                "VALIDATION_ERROR",
                "customer_id parameter is not accepted; identity is resolved from your authenticated session.",
            ),
        )

    assert caller.customer_id is not None
    orders = get_orders_by_customer_id(db, caller.customer_id)
    if not orders:
        return CustomerOrderListResponse(
            customer_id=caller.customer_id,
            orders=[],
            total=0,
        )

    order_ids = [o.order_id for o in orders]
    payments = (
        db.query(PaymentTransaction)
        .filter(PaymentTransaction.order_id.in_(order_ids))
        .order_by(PaymentTransaction.transaction_id)
        .all()
    )
    refunds = (
        db.query(RefundRequest)
        .filter(RefundRequest.order_id.in_(order_ids))
        .order_by(RefundRequest.refund_id)
        .all()
    )

    payments_by_order: dict[int, list[PaymentTransaction]] = {}
    for pay in payments:
        payments_by_order.setdefault(pay.order_id, []).append(pay)

    refunds_by_txn: dict[int, list[RefundRequest]] = {}
    for ref in refunds:
        refunds_by_txn.setdefault(ref.transaction_id, []).append(ref)

    status_priority = {
        "already_refunded": 0,
        "pending_payment": 1,
        "ineligible_payment_status": 2,
        "ineligible_amount": 3,
    }
    order_items: list[CustomerOrderItem] = []
    for order in orders:
        order_txns = payments_by_order.get(order.order_id, [])
        payment_items: list[CustomerOrderPaymentItem] = []
        for txn in order_txns:
            eligible, e_status, e_reason, ex_rid, ex_rstatus = (
                _evaluate_payment_refund_eligibility(
                    order=order,
                    payment=txn,
                    refunds=refunds_by_txn.get(txn.transaction_id, []),
                )
            )
            txn_is_demo = is_demo_payment_transaction(txn)
            payment_items.append(
                CustomerOrderPaymentItem(
                    transaction_id=txn.transaction_id,
                    order_id=order.order_id,
                    payment_amount=txn.payment_amount,
                    currency=txn.currency,
                    payment_status=txn.payment_status,
                    payment_method=txn.payment_method,
                    eligible=eligible,
                    eligibility_status=e_status,  # type: ignore[arg-type]
                    eligibility_reason=e_reason,
                    existing_refund_id=ex_rid,
                    existing_refund_status=ex_rstatus,
                    is_demo=txn_is_demo,
                    demo_label="Demo Data (Synthetic)" if txn_is_demo else None,
                )
            )

        has_eligible = any(item.eligible for item in payment_items)
        order_is_demo = bool(payment_items) and all(item.is_demo for item in payment_items)
        if not payment_items:
            order_status = "no_payment"
            order_reason = "No payment transaction has been recorded for this order yet."
        elif has_eligible:
            order_status = "eligible"
            order_reason = "Eligible for refund"
        else:
            primary_item = min(
                payment_items,
                key=lambda p: status_priority.get(p.eligibility_status, 99),
            )
            order_status = primary_item.eligibility_status
            order_reason = primary_item.eligibility_reason

        order_items.append(
            CustomerOrderItem(
                order_id=order.order_id,
                total_amount=order.total_amount,
                has_eligible_payment=has_eligible,
                eligibility_status=order_status,  # type: ignore[arg-type]
                eligibility_reason=order_reason,
                is_demo=order_is_demo,
                demo_label="Demo Data (Synthetic)" if order_is_demo else None,
                payments=payment_items,
            )
        )

    return CustomerOrderListResponse(
        customer_id=caller.customer_id,
        orders=order_items,
        total=len(order_items),
    )


def _load_owned_refund_or_raise(
    db: Session,
    refund_id: int,
    caller: AuthenticatedCaller,
) -> Any:
    refund = get_refund_by_id(db, refund_id)
    if refund is None:
        raise HTTPException(
            status_code=404,
            detail=_error_detail("REFUND_NOT_FOUND", f"Refund {refund_id} not found."),
        )

    order = get_order_by_id(db, refund.order_id)
    if order is None:
        raise HTTPException(
            status_code=404,
            detail=_error_detail("ORDER_NOT_FOUND", "Associated order not found."),
        )

    if order.customer_id != caller.customer_id:
        raise HTTPException(
            status_code=403,
            detail=_error_detail(
                "CUSTOMER_OWNERSHIP_MISMATCH",
                "You do not have permission to access this refund.",
            ),
        )
    return refund


@router.post(
    "/refunds",
    response_model=RefundWorkflowResponse,
    responses={
        202: {"model": RefundWorkflowResponse},
        400: {"model": APIErrorResponse},
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
    },
)
def submit_refund_request(
    payload: RefundSubmitAPIRequest,
    request: Request,
    caller: AuthenticatedCaller = Depends(require_customer_caller),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> JSONResponse:
    """Submit a customer refund request into the compiled LangGraph workflow."""
    assert caller.customer_id is not None
    return _ingest_refund_request(
        request=request,
        db=db,
        customer_id=caller.customer_id,
        payload=payload,
        workflow=workflow,
        thread_store=thread_store,
    )


@router.post(
    "/webhooks/refunds",
    response_model=RefundWorkflowResponse,
    responses={
        202: {"model": RefundWorkflowResponse},
        400: {"model": APIErrorResponse},
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
        422: {"model": APIErrorResponse},
        503: {"model": APIErrorResponse},
    },
)
async def ingest_refund_webhook(
    request: Request,
    x_webhook_signature: str | None = Header(default=None, alias="X-Webhook-Signature"),
    x_webhook_timestamp: str | None = Header(default=None, alias="X-Webhook-Timestamp"),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> JSONResponse:
    """Verify HMAC-SHA256 signature on raw body and ingest refund webhook idempotently."""
    raw_body = await request.body()
    verify_webhook_hmac_signature(
        raw_body=raw_body,
        signature_header=x_webhook_signature,
        webhook_secret=getattr(request.app.state, "webhook_secret", None),
        webhook_secrets=getattr(request.app.state, "webhook_secrets", None),
        timestamp_header=x_webhook_timestamp,
        replay_window_seconds=int(
            getattr(request.app.state, "webhook_replay_window_seconds", 300)
        ),
        require_timestamp=bool(
            getattr(request.app.state, "webhook_require_timestamp", False)
        ),
    )

    try:
        webhook_payload = WebhookRefundSubmitAPIRequest.model_validate_json(raw_body)
    except ValidationError as exc:
        details = [
            f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg', 'Invalid value')}"
            for err in exc.errors()
        ]
        raise HTTPException(
            status_code=422,
            detail=_error_detail(
                "VALIDATION_ERROR",
                "Invalid webhook payload.",
                details,
            ),
        ) from exc

    return _ingest_refund_request(
        request=request,
        db=db,
        customer_id=webhook_payload.customer_id,
        payload=webhook_payload,
        workflow=workflow,
        thread_store=thread_store,
    )


def _webhook_system_authorizer(reviewer_id: str) -> bool:
    """Authorized system actor identity for verified signed Razorpay webhook state transitions."""
    return reviewer_id == "razorpay_webhook_verifier"


@router.post(
    "/webhooks/razorpay",
    responses={
        200: {"description": "Razorpay webhook verified and processed or deduplicated"},
        401: {"model": APIErrorResponse},
        422: {"model": APIErrorResponse},
        503: {"model": APIErrorResponse},
    },
)
async def ingest_razorpay_webhook(
    request: Request,
    x_razorpay_signature: str | None = Header(default=None, alias="X-Razorpay-Signature"),
    x_razorpay_event_id: str | None = Header(default=None, alias="X-Razorpay-Event-Id"),
    db: Session = Depends(get_db),
) -> JSONResponse:
    """Verify Razorpay HMAC-SHA256 webhook signature on raw body, deduplicate safely, and update refund state."""
    raw_body = await request.body()

    # Always verify cryptographic HMAC-SHA256 signature BEFORE parsing JSON or headers.
    verify_razorpay_webhook_signature(
        raw_body=raw_body,
        signature_header=x_razorpay_signature,
        webhook_secret=getattr(request.app.state, "razorpay_webhook_secret", None),
    )

    try:
        parsed_body = json.loads(raw_body.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=_error_detail(
                "VALIDATION_ERROR",
                "Invalid JSON Razorpay webhook payload.",
            ),
        ) from exc

    if not isinstance(parsed_body, dict):
        raise HTTPException(
            status_code=422,
            detail=_error_detail("VALIDATION_ERROR", "Razorpay webhook body must be a JSON object."),
        )

    raw_created_at = parsed_body.get("created_at")
    parsed_created_at: int | None = None
    if isinstance(raw_created_at, int) and not isinstance(raw_created_at, bool):
        parsed_created_at = raw_created_at
    elif raw_created_at is not None:
        raise HTTPException(
            status_code=422,
            detail=_error_detail("VALIDATION_ERROR", "Razorpay webhook created_at must be an integer Unix timestamp."),
        )

    validate_razorpay_webhook_created_at(
        payload_created_at=parsed_created_at,
    )

    payload_sha256 = hashlib.sha256(raw_body).hexdigest()
    raw_event_id = (x_razorpay_event_id or "").strip()
    if len(raw_event_id) > 160:
        raise HTTPException(
            status_code=422,
            detail=_error_detail(
                "VALIDATION_ERROR",
                "X-Razorpay-Event-Id exceeds maximum allowed length.",
            ),
        )
    # Prefer X-Razorpay-Event-Id; fall back to deterministic raw-body SHA-256 when omitted by Razorpay.
    clean_event_id = raw_event_id or f"sha256:{payload_sha256}"

    event_type = str(parsed_body.get("event") or "").strip()
    if not event_type:
        raise HTTPException(
            status_code=422,
            detail=_error_detail("VALIDATION_ERROR", "Missing Razorpay webhook 'event' field."),
        )

    payload_obj = parsed_body.get("payload") if isinstance(parsed_body.get("payload"), dict) else {}
    refund_wrap = payload_obj.get("refund") if isinstance(payload_obj.get("refund"), dict) else {}
    refund_entity = refund_wrap.get("entity") if isinstance(refund_wrap.get("entity"), dict) else {}
    payment_wrap = payload_obj.get("payment") if isinstance(payload_obj.get("payment"), dict) else {}
    payment_entity = payment_wrap.get("entity") if isinstance(payment_wrap.get("entity"), dict) else {}

    rfnd_id = str(refund_entity.get("id") or "").strip()[:128] or None
    refund_pay_id = str(refund_entity.get("payment_id") or "").strip()[:128] or None
    payment_entity_id = str(payment_entity.get("id") or "").strip()[:128] or None
    if refund_pay_id and payment_entity_id and refund_pay_id != payment_entity_id:
        db.rollback()
        raise HTTPException(
            status_code=422,
            detail=_error_detail(
                "VALIDATION_ERROR",
                "Webhook payload.refund.entity.payment_id disagrees with payload.payment.entity.id.",
            ),
        )
    pay_id = refund_pay_id or payment_entity_id
    notes_obj = refund_entity.get("notes") if isinstance(refund_entity.get("notes"), dict) else {}
    note_refund_id_raw = notes_obj.get("refund_id")
    parsed_note_refund_id: int | None = None
    if isinstance(note_refund_id_raw, int) and not isinstance(note_refund_id_raw, bool) and note_refund_id_raw > 0:
        parsed_note_refund_id = note_refund_id_raw
    elif isinstance(note_refund_id_raw, str) and note_refund_id_raw.strip().isdigit():
        candidate_rid = int(note_refund_id_raw.strip())
        if candidate_rid > 0:
            parsed_note_refund_id = candidate_rid

    def _reject_reference_mismatch(reason: str) -> HTTPException:
        db.rollback()
        return HTTPException(
            status_code=422,
            detail=_error_detail("VALIDATION_ERROR", reason),
        )

    # Non-refund events (e.g., payment.captured, order.paid) bypass refund-specific ambiguity checks
    # and are recorded as unmatched events with durable deduplication.
    if not event_type.startswith("refund."):
        non_refund_event = WebhookEventRecord(
            event_id=clean_event_id,
            provider="razorpay",
            event_type=event_type[:100],
            payload_sha256=payload_sha256,
            refund_id=None,
        )
        try:
            db.add(non_refund_event)
            db.commit()
        except IntegrityError:
            db.rollback()
            return JSONResponse(
                status_code=200,
                content={
                    "status": "duplicate_ignored",
                    "event_id": clean_event_id,
                    "event_type": event_type,
                },
            )
        return JSONResponse(
            status_code=200,
            content={
                "status": "recorded_unmatched",
                "event_id": clean_event_id,
                "event_type": event_type,
            },
        )

    def _is_explicit_legacy_mock_tx(tx_obj: Any, attempt_list: list[PaymentAttempt]) -> bool:
        if tx_obj is None:
            return False
        raw_provider = getattr(tx_obj, "payment_provider", None)
        tx_provider = raw_provider.strip().lower() if isinstance(raw_provider, str) else ""
        att_providers = {
            p.strip().lower()
            for a in attempt_list
            for p in (getattr(a, "provider_name", None),)
            if isinstance(p, str) and p.strip()
        }
        raw_pid = getattr(tx_obj, "provider_payment_id", None)
        has_pid = bool(isinstance(raw_pid, str) and raw_pid.strip())
        return (
            tx_provider in {"mock", "legacy"}
            and not has_pid
            and "razorpay" not in att_providers
        )

    matched_attempt: PaymentAttempt | None = None
    refund_by_rfnd: RefundRequest | None = None
    if rfnd_id:
        matched_attempt = (
            db.query(PaymentAttempt)
            .filter(PaymentAttempt.gateway_reference == rfnd_id)
            .order_by(PaymentAttempt.attempt_number.desc(), PaymentAttempt.attempt_id.desc())
            .first()
        )
        if matched_attempt is not None:
            refund_by_rfnd = (
                db.query(RefundRequest)
                .filter(RefundRequest.refund_id == matched_attempt.refund_id)
                .with_for_update()
                .first()
            )

    refund_by_note: RefundRequest | None = None
    if parsed_note_refund_id is not None:
        refund_by_note = (
            db.query(RefundRequest)
            .filter(RefundRequest.refund_id == parsed_note_refund_id)
            .with_for_update()
            .first()
        )

    tx_by_pay_id = get_payment_by_provider_payment_id(db, pay_id) if pay_id else None

    if (
        refund_by_rfnd is not None
        and parsed_note_refund_id is not None
        and refund_by_rfnd.refund_id != parsed_note_refund_id
    ):
        raise _reject_reference_mismatch(
            "Webhook notes.refund_id does not match matched PaymentAttempt refund."
        )
    if (
        refund_by_rfnd is not None
        and tx_by_pay_id is not None
        and refund_by_rfnd.transaction_id != tx_by_pay_id.transaction_id
    ):
        raise _reject_reference_mismatch(
            "Webhook payment_id does not match matched PaymentAttempt transaction."
        )
    if (
        refund_by_note is not None
        and tx_by_pay_id is not None
        and refund_by_note.transaction_id != tx_by_pay_id.transaction_id
    ):
        raise _reject_reference_mismatch(
            "Webhook notes.refund_id does not match payment_id transaction."
        )

    matched_refund: RefundRequest | None = None
    if refund_by_rfnd is not None:
        matched_refund = refund_by_rfnd
    elif refund_by_note is not None:
        note_tx = get_payment_by_id(db, refund_by_note.transaction_id)
        note_attempts = get_payment_attempts_by_refund_id(db, refund_by_note.refund_id)
        if _is_explicit_legacy_mock_tx(note_tx, note_attempts):
            if pay_id is not None:
                raise _reject_reference_mismatch(
                    "Webhook payment_id cannot be verified against legacy mock transaction without provider_payment_id."
                )
            matched_refund = refund_by_note
        else:
            stored_note_pid = (
                note_tx.provider_payment_id.strip()
                if note_tx is not None and isinstance(note_tx.provider_payment_id, str)
                else ""
            )
            if not stored_note_pid or not pay_id or pay_id != stored_note_pid:
                raise _reject_reference_mismatch(
                    "Cannot match live transaction via notes.refund_id without verified payment_id cross-reference."
                )
            matched_refund = refund_by_note
    elif tx_by_pay_id is not None:
        if parsed_note_refund_id is not None:
            raise _reject_reference_mismatch(
                "Webhook notes.refund_id does not match a refund on the referenced payment transaction."
            )
        tx_refunds = (
            db.query(RefundRequest)
            .filter(RefundRequest.transaction_id == tx_by_pay_id.transaction_id)
            .order_by(RefundRequest.refund_id.desc())
            .with_for_update()
            .all()
        )
        if len(tx_refunds) > 1:
            raise _reject_reference_mismatch(
                "Multiple refunds exist for payment_id without unambiguous refund reference."
            )
        if len(tx_refunds) == 1:
            matched_refund = tx_refunds[0]

    attempts: list[PaymentAttempt] = []
    matched_tx: Any = None
    is_legacy_mock = False
    if matched_refund is not None:
        attempts = get_payment_attempts_by_refund_id(db, matched_refund.refund_id)
        matched_tx = get_payment_by_id(db, matched_refund.transaction_id)
        is_legacy_mock = _is_explicit_legacy_mock_tx(matched_tx, attempts)
        if is_legacy_mock:
            if pay_id is not None:
                raise _reject_reference_mismatch(
                    "Webhook payment_id cannot be verified against legacy mock transaction."
                )
        else:
            stored_pid = (
                matched_tx.provider_payment_id.strip()
                if matched_tx is not None and isinstance(matched_tx.provider_payment_id, str)
                else ""
            )
            if not stored_pid:
                raise _reject_reference_mismatch(
                    "Live payment transaction is missing verified provider_payment_id."
                )
            if not pay_id or pay_id != stored_pid:
                raise _reject_reference_mismatch(
                    "Webhook payment_id is missing or does not match PaymentTransaction.provider_payment_id."
                )
        if matched_attempt is None and attempts:
            matched_attempt = attempts[-1]
            if (
                event_type.startswith("refund.")
                and rfnd_id
                and matched_attempt.gateway_reference
                and matched_attempt.gateway_reference.strip() != rfnd_id
            ):
                raise _reject_reference_mismatch(
                    "Webhook refund id conflicts with existing PaymentAttempt gateway_reference."
                )

        if event_type == "refund.processed":
            raw_wh_amount = refund_entity.get("amount")
            raw_wh_currency = refund_entity.get("currency")
            raw_wh_pay_currency = payment_entity.get("currency")

            raw_tx_curr = getattr(matched_tx, "currency", None) if matched_tx is not None else None
            has_stored_tx_curr = bool(isinstance(raw_tx_curr, str) and raw_tx_curr.strip())

            if not is_legacy_mock and not has_stored_tx_curr:
                raise _reject_reference_mismatch(
                    "Live payment transaction is missing stored currency; manual resolution required."
                )

            if is_legacy_mock and not has_stored_tx_curr:
                if raw_wh_currency is not None or raw_wh_amount is not None:
                    raise _reject_reference_mismatch(
                        "Legacy mock transaction lacks stored currency to verify webhook financial identifiers."
                    )
                expected_currency = None
                expected_minor_units = None
            else:
                try:
                    expected_currency = normalize_and_validate_currency(
                        raw_tx_curr,
                        allow_none=False,
                        field_name="payment.currency",
                    )
                    assert expected_currency is not None
                    expected_minor_units = decimal_amount_to_minor_units(
                        matched_refund.refund_amount,
                        expected_currency,
                    )
                except ValueError as exc:
                    raise _reject_reference_mismatch(
                        f"Unable to validate refund currency/amount consistency: {exc}"
                    ) from exc

            if matched_tx is not None and matched_refund.refund_amount > matched_tx.payment_amount:
                raise _reject_reference_mismatch(
                    "Stored refund_amount exceeds PaymentTransaction.payment_amount."
                )

            if not is_legacy_mock:
                if not isinstance(raw_wh_currency, str) or not raw_wh_currency.strip():
                    raise _reject_reference_mismatch(
                        "Webhook payload.refund.entity.currency is required for refund.processed."
                    )
                if raw_wh_amount is None or isinstance(raw_wh_amount, bool) or not isinstance(raw_wh_amount, int) or raw_wh_amount <= 0:
                    raise _reject_reference_mismatch(
                        "Webhook payload.refund.entity.amount must be a positive integer minor-unit amount for refund.processed."
                    )

            if expected_currency is not None and raw_wh_currency is not None:
                try:
                    wh_currency = normalize_and_validate_currency(
                        raw_wh_currency,
                        allow_none=False,
                        field_name="webhook.refund.currency",
                    )
                except ValueError as exc:
                    raise _reject_reference_mismatch(str(exc)) from exc
                if wh_currency != expected_currency:
                    raise _reject_reference_mismatch(
                        f"Webhook currency '{wh_currency}' does not match expected currency '{expected_currency}'."
                    )

            if expected_currency is not None and raw_wh_pay_currency is not None:
                try:
                    wh_pay_currency = normalize_and_validate_currency(
                        raw_wh_pay_currency,
                        allow_none=False,
                        field_name="webhook.payment.currency",
                    )
                except ValueError as exc:
                    raise _reject_reference_mismatch(str(exc)) from exc
                if wh_pay_currency != expected_currency:
                    raise _reject_reference_mismatch(
                        f"Webhook payment currency '{wh_pay_currency}' does not match expected currency '{expected_currency}'."
                    )

            if expected_minor_units is not None and raw_wh_amount is not None:
                if isinstance(raw_wh_amount, bool) or not isinstance(raw_wh_amount, int) or raw_wh_amount <= 0:
                    raise _reject_reference_mismatch(
                        "Webhook payload.refund.entity.amount must be a positive integer minor-unit amount."
                    )
                if raw_wh_amount != expected_minor_units:
                    raise _reject_reference_mismatch(
                        f"Webhook amount '{raw_wh_amount}' minor units does not match expected '{expected_minor_units}' for {expected_currency}."
                    )

    event_record = WebhookEventRecord(
        event_id=clean_event_id,
        provider="razorpay",
        event_type=event_type[:100],
        payload_sha256=payload_sha256,
        refund_id=matched_refund.refund_id if matched_refund is not None else None,
    )
    try:
        db.add(event_record)
        db.flush()
    except IntegrityError:
        db.rollback()
        return JSONResponse(
            status_code=200,
            content={
                "status": "duplicate_ignored",
                "event_id": clean_event_id,
                "event_type": event_type,
            },
        )

    if matched_refund is None:
        db.commit()
        return JSONResponse(
            status_code=200,
            content={
                "status": "recorded_unmatched",
                "event_id": clean_event_id,
                "event_type": event_type,
            },
        )

    reviewer_auth = getattr(request.app.state, "reviewer_authorizer", None) or _webhook_system_authorizer
    status_after = matched_refund.refund_status

    if event_type in {"refund.created", "refund.speed_changed"}:
        if matched_attempt is not None and rfnd_id and not matched_attempt.gateway_reference:
            update_payment_attempt_status(
                db,
                attempt_id=matched_attempt.attempt_id,
                attempt_status=matched_attempt.attempt_status,
                gateway_reference=rfnd_id,
                provider_name="razorpay",
            )
        record_audit_event(
            db,
            event_type=EVENT_GATEWAY_OUTCOME_VERIFIED,
            description=(
                f"Razorpay webhook '{event_type}' recorded for refund {matched_refund.refund_id}"
                + (f" (gateway_reference={rfnd_id})" if rfnd_id else "")
            ),
            refund_id=matched_refund.refund_id,
        )
    elif event_type == "refund.processed":
        approval_check = verify_authorized_approval(
            db,
            refund_id=matched_refund.refund_id,
            authorizer=reviewer_auth,
        )
        if not approval_check.is_authorized:
            record_audit_event(
                db,
                event_type=EVENT_GATEWAY_OUTCOME_VERIFIED,
                description=(
                    f"Razorpay webhook 'refund.processed' received for refund {matched_refund.refund_id} "
                    "without valid HITL approval; state left unchanged for manual review"
                ),
                refund_id=matched_refund.refund_id,
            )
        else:
            if matched_attempt is not None and matched_attempt.attempt_status.strip().lower() in {"processing", "unknown"}:
                update_payment_attempt_status(
                    db,
                    attempt_id=matched_attempt.attempt_id,
                    attempt_status="succeeded",
                    gateway_reference=rfnd_id,
                    provider_name="razorpay",
                )
            elif matched_attempt is not None and rfnd_id and not matched_attempt.gateway_reference:
                update_payment_attempt_status(
                    db,
                    attempt_id=matched_attempt.attempt_id,
                    attempt_status=matched_attempt.attempt_status,
                    gateway_reference=rfnd_id,
                    provider_name="razorpay",
                )

            open_case = (
                db.query(ReconciliationCase)
                .filter(ReconciliationCase.refund_id == matched_refund.refund_id)
                .order_by(ReconciliationCase.case_id.desc())
                .with_for_update()
                .first()
            )
            if open_case is not None and open_case.reconciliation_status not in {"resolved", "rejected"}:
                open_case.verified_outcome = "payment_succeeded"
                if rfnd_id:
                    open_case.gateway_reference = rfnd_id
                open_case.resolution_decision = "payment_succeeded"
                open_case.reconciliation_status = "resolved"
                open_case.resolved_by = "razorpay_webhook_verifier"
                record_audit_event(
                    db,
                    event_type=EVENT_RECONCILIATION_APPROVED,
                    description=f"Razorpay webhook resolved reconciliation case {open_case.case_id} as payment_succeeded",
                    refund_id=matched_refund.refund_id,
                )
                record_audit_event(
                    db,
                    event_type=EVENT_RECONCILIATION_CASE_RESOLVED,
                    description=f"Reconciliation case {open_case.case_id} closed by verified Razorpay webhook",
                    refund_id=matched_refund.refund_id,
                )

            curr = matched_refund.refund_status.strip().lower()
            if curr == "failed":
                transition_refund_status(
                    db,
                    refund_id=matched_refund.refund_id,
                    target_status="manual_reconciliation",
                    authorizer=_webhook_system_authorizer,
                    reason="Verified Razorpay webhook confirmed settlement",
                )
                curr = "manual_reconciliation"
            if curr in {"manual_reconciliation", "escalated_to_finance", "resolved", "approved", "executing"}:
                res_tr = transition_refund_status(
                    db,
                    refund_id=matched_refund.refund_id,
                    target_status="completed",
                    authorizer=reviewer_auth,
                    reason="Verified Razorpay webhook confirmed refund.processed",
                )
                status_after = res_tr.new_status
            record_audit_event(
                db,
                event_type=EVENT_PAYMENT_EXECUTION_SUCCEEDED,
                description=(
                    f"Razorpay webhook confirmed refund {matched_refund.refund_id} processed"
                    + (f" (gateway_reference={rfnd_id})" if rfnd_id else "")
                ),
                refund_id=matched_refund.refund_id,
            )
    elif event_type == "refund.failed":
        error_obj = refund_entity.get("error") if isinstance(refund_entity.get("error"), dict) else {}
        raw_fail = error_obj.get("description") or refund_entity.get("status_reason") or "Razorpay webhook reported refund.failed"
        safe_fail = sanitize_log_text(str(raw_fail), redact_emails=True, max_length=400)
        if matched_attempt is not None and matched_attempt.attempt_status.strip().lower() in {"processing", "unknown"}:
            update_payment_attempt_status(
                db,
                attempt_id=matched_attempt.attempt_id,
                attempt_status="failed",
                failure_reason=safe_fail,
                gateway_reference=rfnd_id,
                provider_name="razorpay",
            )
        open_case = (
            db.query(ReconciliationCase)
            .filter(ReconciliationCase.refund_id == matched_refund.refund_id)
            .order_by(ReconciliationCase.case_id.desc())
            .with_for_update()
            .first()
        )
        if open_case is not None and open_case.reconciliation_status not in {"resolved", "rejected"}:
            open_case.verified_outcome = "payment_failed"
            if rfnd_id:
                open_case.gateway_reference = rfnd_id
        curr = matched_refund.refund_status.strip().lower()
        if curr == "executing":
            res_tr = transition_refund_status(
                db,
                refund_id=matched_refund.refund_id,
                target_status="failed",
                authorizer=_webhook_system_authorizer,
                reason="Verified Razorpay webhook reported refund.failed",
            )
            status_after = res_tr.new_status
        record_audit_event(
            db,
            event_type=EVENT_PAYMENT_EXECUTION_FAILED,
            description=f"Razorpay webhook reported refund {matched_refund.refund_id} failed: {safe_fail}",
            refund_id=matched_refund.refund_id,
        )
    else:
        record_audit_event(
            db,
            event_type=EVENT_GATEWAY_OUTCOME_VERIFIED,
            description=f"Razorpay webhook event '{event_type}' recorded for refund {matched_refund.refund_id}",
            refund_id=matched_refund.refund_id,
        )

    db.commit()
    return JSONResponse(
        status_code=200,
        content={
            "status": "processed",
            "event_id": clean_event_id,
            "event_type": event_type,
            "refund_id": matched_refund.refund_id,
            "refund_status": status_after,
            "gateway_reference": rfnd_id,
        },
    )


@router.get(
    "/refunds/{refund_id}/status",
    response_model=RefundStatusResponse,
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
    },
)
def get_refund_status(
    refund_id: int = Path(gt=0),
    caller: AuthenticatedCaller = Depends(require_customer_caller),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> RefundStatusResponse:
    """Return customer-safe refund status from PostgreSQL and optional live checkpoint state."""
    refund = _load_owned_refund_or_raise(db, refund_id, caller)
    attempts = get_payment_attempts_by_refund_id(db, refund_id)
    thread_id = thread_store.get_thread_id_for_refund(refund_id)

    state_values, checkpoint_available, interrupted = _safe_get_state_values(
        workflow, thread_id
    )

    if checkpoint_available:
        workflow_status = state_values.get("workflow_status")
        interrupted_flag: bool | None = interrupted
        missing_information = list(state_values.get("missing_information") or [])
        requires_human_review = bool(
            state_values.get(
                "requires_human_review",
                refund.refund_status in _HUMAN_REVIEW_DB_STATUSES,
            )
        )
        requires_manual_reconciliation = bool(
            state_values.get(
                "requires_manual_reconciliation",
                refund.refund_status in _RECONCILIATION_DB_STATUSES,
            )
        )
        message = str(
            state_values.get("status_message")
            or f"Refund status is '{refund.refund_status}'."
        )
    else:
        workflow_status = None
        interrupted_flag = None
        missing_information = []
        requires_human_review = refund.refund_status in _HUMAN_REVIEW_DB_STATUSES
        requires_manual_reconciliation = (
            refund.refund_status in _RECONCILIATION_DB_STATUSES
        )
        message = (
            f"Persisted refund status is '{refund.refund_status}'. "
            "Live workflow checkpoint state is currently unavailable."
        )

    return RefundStatusResponse(
        refund_id=refund.refund_id,
        order_id=refund.order_id,
        refund_status=refund.refund_status,
        workflow_status=workflow_status,
        thread_id=thread_id,
        checkpoint_available=checkpoint_available,
        interrupted=interrupted_flag,
        attempts_used=len(attempts),
        requires_human_review=requires_human_review,
        requires_manual_reconciliation=requires_manual_reconciliation,
        missing_information=missing_information,
        message=message,
    )


@router.get(
    "/refunds/{refund_id}",
    response_model=RefundDetailResponse,
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
    },
)
def get_refund_details(
    refund_id: int = Path(gt=0),
    caller: AuthenticatedCaller = Depends(require_customer_caller),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> RefundDetailResponse:
    """Return customer-safe refund details without private fraud, finance, or audit internals."""
    refund = _load_owned_refund_or_raise(db, refund_id, caller)
    attempts = get_payment_attempts_by_refund_id(db, refund_id)
    notifications = get_notifications_by_refund_id(db, refund_id)
    audits = get_audit_logs_by_refund_id(db, refund_id)

    created_at: datetime | None = audits[0].created_at if audits else None
    updated_at: datetime | None = audits[-1].created_at if audits else None

    thread_id = thread_store.get_thread_id_for_refund(refund_id)
    _, checkpoint_available, _ = _safe_get_state_values(workflow, thread_id)

    return RefundDetailResponse(
        refund_id=refund.refund_id,
        order_id=refund.order_id,
        refund_amount=refund.refund_amount,
        refund_reason=refund.refund_reason,
        refund_status=refund.refund_status,
        idempotency_key=refund.idempotency_key,
        created_at=created_at,
        updated_at=updated_at,
        checkpoint_available=checkpoint_available,
        payment_attempts=[
            CustomerPaymentAttemptSummary(
                attempt_number=att.attempt_number,
                attempt_status=att.attempt_status,
            )
            for att in attempts
        ],
        notifications=[
            CustomerNotificationSummary(
                event_type=notif.event_type,
                delivery_status=notif.delivery_status,
                created_at=notif.created_at,
                delivered_at=notif.delivered_at,
            )
            for notif in notifications
        ],
        image_contents_verified=False,
    )


@router.post(
    "/refunds/{refund_id}/evidence",
    response_model=RefundWorkflowResponse,
    responses={
        202: {"model": RefundWorkflowResponse},
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
    },
)
def submit_refund_evidence(
    payload: EvidenceSubmissionAPIRequest,
    request: Request,
    refund_id: int = Path(gt=0),
    caller: AuthenticatedCaller = Depends(require_customer_caller),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> JSONResponse:
    """Resume a paused awaiting_evidence workflow using submitted customer evidence."""
    refund = _load_owned_refund_or_raise(db, refund_id, caller)

    if refund.refund_status != "awaiting_evidence":
        raise HTTPException(
            status_code=409,
            detail=_error_detail(
                "INVALID_WORKFLOW_STATE",
                f"Refund {refund_id} is not awaiting evidence (status: '{refund.refund_status}').",
            ),
        )

    thread_id = thread_store.get_thread_id_for_refund(refund_id)
    if not thread_id:
        raise HTTPException(
            status_code=409,
            detail=_error_detail(
                "CHECKPOINT_UNAVAILABLE",
                "No live workflow thread mapping exists for this refund.",
            ),
        )

    resume_fn = getattr(request.app.state, "resume_evidence_fn", resume_evidence_collection)
    email_provider = getattr(request.app.state, "email_provider", None)
    session_factory = getattr(request.app.state, "session_factory", None)

    with thread_store.thread_execution_lock(thread_id):
        db.expire_all()
        refund = _load_owned_refund_or_raise(db, refund_id, caller)
        if refund.refund_status != "awaiting_evidence":
            raise HTTPException(
                status_code=409,
                detail=_error_detail(
                    "INVALID_WORKFLOW_STATE",
                    f"Refund {refund_id} is not awaiting evidence (status: '{refund.refund_status}').",
                ),
            )

        state_values, checkpoint_available, interrupted = _safe_get_state_values(
            workflow, thread_id
        )
        if not checkpoint_available or not interrupted:
            raise HTTPException(
                status_code=409,
                detail=_error_detail(
                    "CHECKPOINT_UNAVAILABLE",
                    "Live interrupted workflow checkpoint is unavailable; cannot resume.",
                ),
            )

        result = resume_fn(
            workflow,
            thread_id=thread_id,
            submitted_evidence=payload.submitted_evidence,
            customer_message=payload.customer_message,
            refund_reason=payload.refund_reason,
            email_provider=email_provider,
            session_factory=session_factory,
        )

        updated_values, _, _, updated_cp_ref = _inspect_state_snapshot(workflow, thread_id)
        thread_store.update_thread_metadata(
            thread_id,
            refund_id=refund_id,
            workflow_status=str(getattr(result, "workflow_status", "") or "") or None,
            routing_decision=str(getattr(result, "routing_decision", "") or "") or None,
            checkpoint_ref=updated_cp_ref,
        )
    response_payload = _build_workflow_response(
        result=result,
        thread_id=thread_id,
        state_values=updated_values or state_values,
        submitted_evidence=payload.submitted_evidence,
    )
    http_status = 202 if response_payload.interrupted else 200
    return JSONResponse(status_code=http_status, content=response_payload.model_dump(mode="json"))


def _resolve_evidence_upload_limits(request: Request) -> tuple[int, int]:
    raw_bytes = getattr(
        request.app.state, "max_evidence_file_bytes", DEFAULT_MAX_EVIDENCE_FILE_BYTES
    )
    raw_count = getattr(
        request.app.state, "max_evidence_files_per_refund", DEFAULT_MAX_EVIDENCE_FILES_PER_REFUND
    )
    max_file_bytes = max(1, min(int(raw_bytes), DEFAULT_MAX_EVIDENCE_FILE_BYTES))
    max_files = max(1, min(int(raw_count), DEFAULT_MAX_EVIDENCE_FILES_PER_REFUND))
    return max_file_bytes, max_files


def _evidence_meta_to_response(meta: Any) -> EvidenceAttachmentMetadataResponse:
    return EvidenceAttachmentMetadataResponse(
        attachment_id=meta.attachment_id,
        refund_id=meta.refund_id,
        customer_id=meta.customer_id,
        filename=meta.filename,
        content_type=meta.content_type,
        size_bytes=meta.size_bytes,
        sha256_hash=meta.sha256_hash,
        uploaded_at=meta.uploaded_at,
    )


@router.post(
    "/refunds/{refund_id}/evidence/files",
    status_code=201,
    response_model=EvidenceAttachmentMetadataResponse,
    responses={
        201: {"model": EvidenceAttachmentMetadataResponse},
        400: {"model": APIErrorResponse},
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
        413: {"model": APIErrorResponse},
    },
)
def upload_refund_evidence_file(
    request: Request,
    refund_id: int = Path(gt=0),
    file: UploadFile = File(...),
    caller: AuthenticatedCaller = Depends(require_customer_caller),
    db: Session = Depends(get_db),
) -> EvidenceAttachmentMetadataResponse:
    """Persist one validated customer evidence attachment for an owned non-final refund."""
    assert caller.customer_id is not None
    max_file_bytes, max_files_per_refund = _resolve_evidence_upload_limits(request)

    try:
        refund = _load_owned_refund_or_raise(db, refund_id, caller)
        if (refund.refund_status or "").strip().lower() not in UPLOADABLE_REFUND_STATUSES:
            raise HTTPException(
                status_code=409,
                detail=_error_detail(
                    "INVALID_WORKFLOW_STATE",
                    f"Evidence uploads are not permitted when refund {refund_id} is in status '{refund.refund_status}'.",
                ),
            )

        raw_bytes = file.file.read(max_file_bytes + 1)
    finally:
        try:
            file.file.close()
        except Exception:
            pass

    if len(raw_bytes) > max_file_bytes:
        raise HTTPException(
            status_code=413,
            detail=_error_detail(
                "FILE_TOO_LARGE",
                f"Evidence file exceeds maximum allowed size ({max_file_bytes} bytes).",
            ),
        )

    try:
        validated_file = validate_evidence_file(
            filename=file.filename or "",
            content=raw_bytes,
            max_bytes=max_file_bytes,
        )
    except EvidenceValidationError as exc:
        http_code = 413 if exc.error_code == "FILE_TOO_LARGE" else 400
        raise HTTPException(
            status_code=http_code,
            detail=_error_detail(exc.error_code, str(exc)),
        ) from exc

    try:
        stored = create_evidence_attachment(
            db,
            refund_id=refund_id,
            customer_id=caller.customer_id,
            validated_file=validated_file,
            max_files_per_refund=max_files_per_refund,
        )
    except EvidenceRefundNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=_error_detail("REFUND_NOT_FOUND", str(exc)),
        ) from exc
    except InvalidEvidenceStateError as exc:
        raise HTTPException(
            status_code=409,
            detail=_error_detail("INVALID_WORKFLOW_STATE", str(exc)),
        ) from exc
    except DuplicateEvidenceAttachmentError as exc:
        raise HTTPException(
            status_code=409,
            detail=_error_detail("DUPLICATE_EVIDENCE_FILE", str(exc)),
        ) from exc
    except EvidenceAttachmentLimitExceededError as exc:
        raise HTTPException(
            status_code=409,
            detail=_error_detail("EVIDENCE_ATTACHMENT_LIMIT_EXCEEDED", str(exc)),
        ) from exc

    return _evidence_meta_to_response(stored)


@router.get(
    "/refunds/{refund_id}/evidence/files",
    response_model=EvidenceAttachmentListResponse,
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
    },
)
def list_refund_evidence_files(
    request: Request,
    refund_id: int = Path(gt=0),
    caller: AuthenticatedCaller = Depends(require_customer_caller),
    db: Session = Depends(get_db),
) -> EvidenceAttachmentListResponse:
    """List persisted evidence attachment metadata for an owned refund (never loads BYTEA)."""
    _load_owned_refund_or_raise(db, refund_id, caller)
    _, max_files_per_refund = _resolve_evidence_upload_limits(request)
    items = list_evidence_attachment_metadata(db, refund_id=refund_id)
    return EvidenceAttachmentListResponse(
        refund_id=refund_id,
        attachments=[_evidence_meta_to_response(item) for item in items],
        total=len(items),
        max_files_per_refund=max_files_per_refund,
    )
