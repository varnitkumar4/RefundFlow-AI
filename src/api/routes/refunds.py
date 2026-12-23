from datetime import datetime
import time
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Request
from fastapi.responses import JSONResponse
import psycopg
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.api.dependencies import (
    AuthenticatedCaller,
    get_db,
    get_thread_store,
    get_workflow,
    require_customer_caller,
    verify_webhook_hmac_signature,
)
from src.api.schemas import (
    APIErrorResponse,
    CustomerNotificationSummary,
    CustomerPaymentAttemptSummary,
    EvidenceSubmissionAPIRequest,
    RefundDetailResponse,
    RefundStatusResponse,
    RefundSubmitAPIRequest,
    RefundWorkflowResponse,
    WebhookRefundSubmitAPIRequest,
)
from src.api.thread_store import WorkflowThreadStoreProtocol
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.order import get_order_by_id
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import get_refund_by_id
from src.graph.checkpointer import extract_checkpoint_ref
from src.graph.refund_workflow import resume_evidence_collection, run_refund_workflow
from src.graph.workflow_state import RefundWorkflowRequest
from src.services.notification_service import get_notifications_by_refund_id
from src.services.order_verification import verify_order
from src.utils.logger import get_logger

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
