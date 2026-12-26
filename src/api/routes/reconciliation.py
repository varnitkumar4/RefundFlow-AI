import contextlib
from typing import Any, Literal

from fastapi import APIRouter, Body, Depends, HTTPException, Path, Query, Request
import psycopg
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.api.dependencies import (
    AuthenticatedCaller,
    get_db,
    get_finance_authorizer,
    get_reviewer_authorizer,
    get_thread_store,
    get_workflow,
    require_finance_reviewer_caller,
)
from src.api.schemas import (
    APIErrorResponse,
    CustomerPaymentAttemptSummary,
    ReconciliationAssignAPIRequest,
    ReconciliationAuditEventSummary,
    ReconciliationCaseAPIResponse,
    ReconciliationCaseDetailResponse,
    ReconciliationCaseListResponse,
    ReconciliationEscalateAPIRequest,
    ReconciliationNoteAPIRequest,
    ReconciliationResolveAPIRequest,
    ReconciliationVerifyOutcomeAPIRequest,
)
from src.api.thread_store import WorkflowThreadStoreProtocol
from src.database.crud.approval import ReviewerAuthorizer
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import get_refund_by_id
from src.database.models import ReconciliationCase, RefundRequest
from src.graph.checkpointer import extract_checkpoint_ref
from src.graph.refund_workflow import resume_reconciliation
from src.services.approval_service import verify_authorized_approval
from src.services.audit_service import record_audit_event
from src.services.manual_reconciliation import (
    ALLOWED_RECONCILIATION_REASONS,
    EVENT_UNAUTHORIZED_RECONCILIATION_ATTEMPT,
    ReconciliationCaseResult,
    _verify_outcome_against_gateway,
    get_reconciliation_case_by_id,
    reenter_escalated_reconciliation_case,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/reconciliation", tags=["reconciliation"])

_ALLOWED_CASE_STATUSES = frozenset(
    {"open", "assigned", "investigating", "escalated", "resolved", "rejected"}
)
_CLOSED_CASE_STATUSES = frozenset({"resolved", "rejected"})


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


def _verify_finance_or_403(
    *,
    db: Session,
    reviewer_id: str,
    authorizer: ReviewerAuthorizer | None,
    refund_id: int | None = None,
) -> None:
    if authorizer is None or not authorizer(reviewer_id):
        record_audit_event(
            db,
            event_type=EVENT_UNAUTHORIZED_RECONCILIATION_ATTEMPT,
            description=(
                f"Unauthorized finance reconciliation attempt by '{reviewer_id}'"
            ),
            refund_id=refund_id,
        )
        raise HTTPException(
            status_code=403,
            detail=_error_detail(
                "FINANCE_NOT_AUTHORIZED",
                "Authenticated finance reviewer is not authorized for reconciliation actions.",
            ),
        )


def _inspect_thread_state(
    workflow: Any,
    thread_store: WorkflowThreadStoreProtocol,
    refund_id: int,
) -> tuple[str | None, dict[str, Any], bool, bool, tuple[str, ...]]:
    thread_id = thread_store.get_thread_id_for_refund(refund_id)
    if workflow is None or not thread_id:
        return thread_id, {}, False, False, ()
    try:
        snapshot = workflow.get_state({"configurable": {"thread_id": thread_id}})
    except (psycopg.Error, SQLAlchemyError):
        raise
    except Exception as exc:
        logger.warning(
            "Checkpoint state lookup failed for refund %s (%s)",
            refund_id,
            type(exc).__name__,
        )
        return thread_id, {}, False, False, ()

    if snapshot is None:
        return thread_id, {}, False, False, ()
    values = getattr(snapshot, "values", None)
    if not isinstance(values, dict) or not values:
        return thread_id, {}, False, False, ()
    next_raw = getattr(snapshot, "next", None) or ()
    next_nodes = tuple(str(n) for n in next_raw)
    return thread_id, values, True, bool(next_nodes), next_nodes


def _to_case_api_response(
    case_res: ReconciliationCaseResult,
    workflow: Any,
    thread_store: WorkflowThreadStoreProtocol,
    override_message: str | None = None,
    execution_mode: Literal["workflow_resume", "service_reentry"] | None = None,
) -> ReconciliationCaseAPIResponse:
    thread_id, state_values, cp_available, interrupted, _ = _inspect_thread_state(
        workflow, thread_store, case_res.refund_id
    )
    return ReconciliationCaseAPIResponse(
        case_id=case_res.case_id,
        refund_id=case_res.refund_id,
        order_id=case_res.order_id,
        customer_id=case_res.customer_id,
        reason=case_res.reason,
        reconciliation_status=case_res.reconciliation_status,
        refund_status=case_res.refund_status,
        assigned_reviewer_id=case_res.assigned_reviewer_id,
        gateway_reference=case_res.gateway_reference,
        investigation_notes=case_res.investigation_notes,
        verified_outcome=case_res.verified_outcome,
        resolution_decision=case_res.resolution_decision,
        resolved_by=case_res.resolved_by,
        attempts_used=case_res.attempts_used,
        payment_attempts=[
            CustomerPaymentAttemptSummary(
                attempt_number=att.attempt_number,
                attempt_status=att.attempt_status,
            )
            for att in case_res.attempt_history
        ],
        retry_permitted=case_res.retry_permitted,
        checkpoint_available=cp_available,
        interrupted=interrupted if cp_available else None,
        workflow_status=state_values.get("workflow_status") if cp_available else None,
        execution_mode=execution_mode,
        thread_id=thread_id,
        created_at=case_res.created_at,
        updated_at=case_res.updated_at,
        message=override_message or case_res.message,
    )


def _validate_reconciliation_preconditions(
    *,
    db: Session,
    case_res: ReconciliationCaseResult,
    authorizer: ReviewerAuthorizer | None,
    approval_authorizer: ReviewerAuthorizer | None = None,
    action: str,
    verified_outcome: str | None,
    decision: str | None,
    gateway_reference: str | None,
    gateway: Any = None,
    require_gateway_lookup: bool = False,
) -> None:
    """Validate transition & outcome invariants before resuming LangGraph interrupt().

    Pre-validating before `Command(resume=...)` guarantees that invalid transitions
    fail cleanly with HTTP 409/403 without poisoning the interrupted checkpoint state.
    """
    attempts = case_res.attempt_history
    effective_gateway_ref = (
        gateway_reference.strip()
        if gateway_reference and gateway_reference.strip()
        else case_res.gateway_reference
    )

    if action == "resolve" and decision == "payment_succeeded":
        # Strictly keep finance authorization separate from original HumanApproval authorization.
        if approval_authorizer is None:
            raise HTTPException(
                status_code=403,
                detail=_error_detail(
                    "REVIEWER_NOT_AUTHORIZED",
                    f"Human reviewer authorizer is required to confirm original HumanApproval for refund {case_res.refund_id}.",
                ),
            )
        approval_check = verify_authorized_approval(
            db,
            refund_id=case_res.refund_id,
            authorizer=approval_authorizer,
        )
        if not approval_check.is_authorized:
            raise HTTPException(
                status_code=403,
                detail=_error_detail(
                    "FINANCE_NOT_AUTHORIZED",
                    f"Cannot confirm refund {case_res.refund_id} succeeded without valid human approval: {approval_check.reason}",
                ),
            )

    if action == "verify_outcome" and verified_outcome in {"payment_succeeded", "payment_failed"}:
        case_row = db.query(ReconciliationCase).filter(ReconciliationCase.case_id == case_res.case_id).first()
        refund_row = get_refund_by_id(db, case_res.refund_id)
        raw_attempts = get_payment_attempts_by_refund_id(db, case_res.refund_id)
        if case_row is not None and refund_row is not None:
            try:
                verified_ref = _verify_outcome_against_gateway(
                    db,
                    case=case_row,
                    refund=refund_row,
                    attempts=raw_attempts,
                    claimed_outcome=verified_outcome,  # type: ignore[arg-type]
                    supplied_gateway_reference=gateway_reference,
                    gateway=gateway,
                    require_gateway_lookup=require_gateway_lookup,
                )
                if verified_ref and not effective_gateway_ref:
                    effective_gateway_ref = verified_ref
            except ValueError as exc:
                raise HTTPException(
                    status_code=409,
                    detail=_error_detail("INVALID_STATUS_TRANSITION", str(exc)),
                ) from exc

    if action == "verify_outcome" and verified_outcome == "payment_succeeded":
        if not attempts:
            raise HTTPException(
                status_code=409,
                detail=_error_detail(
                    "INVALID_STATUS_TRANSITION",
                    f"Cannot verify payment_succeeded for refund {case_res.refund_id}: no payment attempts exist.",
                ),
            )
        if not effective_gateway_ref:
            raise HTTPException(
                status_code=409,
                detail=_error_detail(
                    "INVALID_STATUS_TRANSITION",
                    "gateway_reference is required to verify payment_succeeded.",
                ),
            )

    if action == "resolve":
        if decision in {"payment_succeeded", "payment_failed", "reject_reconciliation"}:
            case_row = db.query(ReconciliationCase).filter(ReconciliationCase.case_id == case_res.case_id).first()
            refund_row = get_refund_by_id(db, case_res.refund_id)
            raw_attempts = get_payment_attempts_by_refund_id(db, case_res.refund_id)
            if case_row is not None and refund_row is not None:
                try:
                    verified_ref = _verify_outcome_against_gateway(
                        db,
                        case=case_row,
                        refund=refund_row,
                        attempts=raw_attempts,
                        claimed_outcome=decision,  # type: ignore[arg-type]
                        supplied_gateway_reference=gateway_reference,
                        gateway=gateway,
                        require_gateway_lookup=require_gateway_lookup,
                    )
                    if verified_ref and not effective_gateway_ref:
                        effective_gateway_ref = verified_ref
                except ValueError as exc:
                    raise HTTPException(
                        status_code=409,
                        detail=_error_detail("INVALID_STATUS_TRANSITION", str(exc)),
                    ) from exc
        if decision == "payment_succeeded":
            if not attempts:
                raise HTTPException(
                    status_code=409,
                    detail=_error_detail(
                        "INVALID_STATUS_TRANSITION",
                        f"Cannot resolve refund {case_res.refund_id} as payment_succeeded: no payment attempts exist.",
                    ),
                )
            if not effective_gateway_ref:
                raise HTTPException(
                    status_code=409,
                    detail=_error_detail(
                        "INVALID_STATUS_TRANSITION",
                        "gateway_reference is required before resolving reconciliation as payment_succeeded.",
                    ),
                )
            if case_res.refund_status.strip().lower() == "rejected":
                raise HTTPException(
                    status_code=409,
                    detail=_error_detail(
                        "INVALID_STATUS_TRANSITION",
                        f"Cannot resolve already rejected refund {case_res.refund_id} as payment_succeeded.",
                    ),
                )
            unresolved_attempts = [
                a
                for a in attempts
                if a.attempt_status.strip().lower() in {"processing", "unknown"}
            ]
            if len(unresolved_attempts) > 1:
                raise HTTPException(
                    status_code=409,
                    detail=_error_detail(
                        "INVALID_STATUS_TRANSITION",
                        f"Refund {case_res.refund_id} has {len(unresolved_attempts)} unresolved attempts; cannot resolve as succeeded.",
                    ),
                )
        elif decision == "reject_reconciliation":
            if any(
                a.attempt_status.strip().lower() in {"succeeded", "completed"}
                for a in attempts
            ):
                raise HTTPException(
                    status_code=409,
                    detail=_error_detail(
                        "INVALID_STATUS_TRANSITION",
                        f"Cannot reject reconciliation for refund {case_res.refund_id}: a payment attempt already succeeded.",
                    ),
                )
            if any(
                a.attempt_status.strip().lower() in {"processing", "unknown"}
                for a in attempts
            ):
                raise HTTPException(
                    status_code=409,
                    detail=_error_detail(
                        "INVALID_STATUS_TRANSITION",
                        f"Cannot reject reconciliation for refund {case_res.refund_id}: unresolved payment attempt outcome must be verified first.",
                    ),
                )
            if case_res.verified_outcome == "unknown" or (
                case_res.verified_outcome is None
                and case_res.reason
                in {
                    "UNKNOWN_PAYMENT_OUTCOME",
                    "GATEWAY_TIMEOUT",
                    "AMBIGUOUS_GATEWAY_RESPONSE",
                }
            ):
                raise HTTPException(
                    status_code=409,
                    detail=_error_detail(
                        "INVALID_STATUS_TRANSITION",
                        f"Cannot reject reconciliation for refund {case_res.refund_id} while gateway outcome is unverified or unknown.",
                    ),
                )


def _execute_reconciliation_action(
    *,
    request: Request,
    db: Session,
    workflow: Any,
    thread_store: WorkflowThreadStoreProtocol,
    case_id: int,
    caller: AuthenticatedCaller,
    authorizer: ReviewerAuthorizer | None,
    approval_authorizer: ReviewerAuthorizer | None = None,
    action: str,
    note: str | None = None,
    verified_outcome: str | None = None,
    decision: str | None = None,
    gateway_reference: str | None = None,
    escalation_reason: str | None = None,
) -> ReconciliationCaseAPIResponse:
    assert caller.reviewer_id is not None
    reviewer_id = caller.reviewer_id.strip()

    case_res = get_reconciliation_case_by_id(db, case_id)
    if case_res is None:
        raise HTTPException(
            status_code=404,
            detail=_error_detail(
                "RECONCILIATION_CASE_NOT_FOUND",
                f"Reconciliation case {case_id} not found.",
            ),
        )

    _verify_finance_or_403(
        db=db,
        reviewer_id=reviewer_id,
        authorizer=authorizer,
        refund_id=case_res.refund_id,
    )

    locked_thread_id = thread_store.get_thread_id_for_refund(case_res.refund_id)
    lock_cm = (
        thread_store.thread_execution_lock(locked_thread_id)
        if locked_thread_id
        else contextlib.nullcontext()
    )

    with lock_cm:
        db.expire_all()
        case_res = get_reconciliation_case_by_id(db, case_id)
        if case_res is None:
            raise HTTPException(
                status_code=404,
                detail=_error_detail(
                    "RECONCILIATION_CASE_NOT_FOUND",
                    f"Reconciliation case {case_id} not found.",
                ),
            )

        if case_res.reconciliation_status in _CLOSED_CASE_STATUSES:
            raise HTTPException(
                status_code=409,
                detail=_error_detail(
                    "INVALID_STATUS_TRANSITION",
                    f"Reconciliation case {case_id} is already closed ('{case_res.reconciliation_status}').",
                ),
            )

        active_gateway = getattr(request.app.state, "default_gateway", None)
        require_gw_lookup = bool(
            active_gateway is None and getattr(request.app.state, "require_configured_gateway", False)
        )
        _validate_reconciliation_preconditions(
            db=db,
            case_res=case_res,
            authorizer=authorizer,
            approval_authorizer=approval_authorizer,
            action=action,
            verified_outcome=verified_outcome,
            decision=decision,
            gateway_reference=gateway_reference,
            gateway=active_gateway,
            require_gateway_lookup=require_gw_lookup,
        )

        thread_id, _, cp_available, interrupted, next_nodes = _inspect_thread_state(
            workflow, thread_store, case_res.refund_id
        )

        if thread_id and cp_available and interrupted:
            if next_nodes and "manual_reconciliation_node" not in next_nodes:
                raise HTTPException(
                    status_code=409,
                    detail=_error_detail(
                        "INVALID_WORKFLOW_STATE",
                        "Workflow is not currently paused at manual reconciliation.",
                    ),
                )

            resume_fn = getattr(request.app.state, "resume_reconciliation_fn", resume_reconciliation)
            try:
                wf_result = resume_fn(
                    workflow,
                    thread_id=thread_id,
                    action=action,  # type: ignore[arg-type]
                    trusted_reviewer_id=reviewer_id,
                    authorizer=authorizer,
                    approval_authorizer=approval_authorizer,
                    note=note,
                    verified_outcome=verified_outcome,  # type: ignore[arg-type]
                    decision=decision,  # type: ignore[arg-type]
                    gateway_reference=gateway_reference,
                    escalation_reason=escalation_reason,
                    gateway=active_gateway,
                    email_provider=getattr(request.app.state, "email_provider", None),
                    session_factory=getattr(request.app.state, "session_factory", None),
                )
            except PermissionError as exc:
                raise HTTPException(
                    status_code=403,
                    detail=_error_detail("FINANCE_NOT_AUTHORIZED", str(exc)),
                ) from exc
            except ValueError as exc:
                raise _map_reconciliation_value_error(exc) from exc

            db.expire_all()
            updated_case = get_reconciliation_case_by_id(db, case_id)
            assert updated_case is not None
            result_case_obj = getattr(wf_result, "reconciliation_case", None)
            msg_override = getattr(wf_result, "status_message", None)
            retry_perm = (
                bool(getattr(result_case_obj, "retry_permitted", False))
                if result_case_obj is not None
                else False
            )
            updated_case.retry_permitted = retry_perm
            cp_ref = None
            try:
                cp_ref = extract_checkpoint_ref(
                    workflow.get_state({"configurable": {"thread_id": thread_id}})
                )
            except (psycopg.Error, SQLAlchemyError):
                raise
            except Exception:
                cp_ref = None
            thread_store.update_thread_metadata(
                thread_id,
                refund_id=case_res.refund_id,
                customer_id=case_res.customer_id,
                workflow_status=str(getattr(wf_result, "workflow_status", "") or "") or None,
                routing_decision=str(getattr(wf_result, "routing_decision", "") or "") or None,
                checkpoint_ref=cp_ref,
            )
            return _to_case_api_response(
                updated_case,
                workflow,
                thread_store,
                override_message=msg_override,
                execution_mode="workflow_resume",
            )

        workflow_ended_for_open_case = cp_available and not interrupted
        db_case_is_reenterable_escalated = (
            case_res.reconciliation_status == "escalated"
            or case_res.resolution_decision == "unknown_escalate"
        )
        if not workflow_ended_for_open_case and not db_case_is_reenterable_escalated:
            raise HTTPException(
                status_code=409,
                detail=_error_detail(
                    "CHECKPOINT_UNAVAILABLE",
                    "Paused manual reconciliation checkpoint is unavailable for this case.",
                ),
            )

        reenter_fn = getattr(
            request.app.state,
            "reenter_reconciliation_fn",
            reenter_escalated_reconciliation_case,
        )
        try:
            reentered_case = reenter_fn(
                db,
                case_id=case_id,
                reviewer_id=reviewer_id,
                action=action,  # type: ignore[arg-type]
                authorizer=authorizer,
                approval_authorizer=approval_authorizer,
                note=note,
                verified_outcome=verified_outcome,  # type: ignore[arg-type]
                decision=decision,  # type: ignore[arg-type]
                gateway_reference=gateway_reference,
                escalation_reason=escalation_reason,
                gateway=active_gateway,
                email_provider=getattr(request.app.state, "email_provider", None),
                require_gateway_lookup=require_gw_lookup,
            )
        except PermissionError as exc:
            raise HTTPException(
                status_code=403,
                detail=_error_detail("FINANCE_NOT_AUTHORIZED", str(exc)),
            ) from exc
        except ValueError as exc:
            raise _map_reconciliation_value_error(exc) from exc

        if thread_id:
            thread_store.update_thread_metadata(
                thread_id,
                refund_id=case_res.refund_id,
                customer_id=case_res.customer_id,
                workflow_status=(
                    "escalated_to_finance"
                    if reentered_case.refund_status == "escalated_to_finance"
                    else (
                        "completed"
                        if reentered_case.refund_status == "completed"
                        else reentered_case.refund_status
                    )
                ),
                routing_decision=f"service_reentry:{action}",
            )

        return _to_case_api_response(
            reentered_case,
            workflow,
            thread_store,
            execution_mode="service_reentry",
        )


def _map_reconciliation_value_error(exc: ValueError) -> HTTPException:
    msg = str(exc)
    lower_msg = msg.lower()
    is_conflict = any(
        kw in lower_msg
        for kw in (
            "closed",
            "cannot reject",
            "unresolved",
            "unknown",
            "already",
            "cannot resolve",
            "cannot assign",
            "cannot escalate",
            "cannot verify",
            "invalid",
            "eligible for service re-entry",
        )
    )
    return HTTPException(
        status_code=409 if is_conflict else 400,
        detail=_error_detail(
            "INVALID_STATUS_TRANSITION" if is_conflict else "RECONCILIATION_VALIDATION_ERROR",
            msg,
        ),
    )


@router.get(
    "/cases",
    response_model=ReconciliationCaseListResponse,
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        422: {"model": APIErrorResponse},
    },
)
def list_reconciliation_cases(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status: str | None = Query(default=None),
    reason: str | None = Query(default=None),
    assigned_reviewer_id: str | None = Query(default=None),
    caller: AuthenticatedCaller = Depends(require_finance_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_finance_authorizer),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> ReconciliationCaseListResponse:
    """List manual reconciliation cases for authorized finance reviewers."""
    assert caller.reviewer_id is not None
    _verify_finance_or_403(
        db=db, reviewer_id=caller.reviewer_id.strip(), authorizer=authorizer
    )

    query = db.query(ReconciliationCase, RefundRequest).join(
        RefundRequest, ReconciliationCase.refund_id == RefundRequest.refund_id
    )

    if status is not None:
        norm_status = status.strip().lower()
        if norm_status not in _ALLOWED_CASE_STATUSES:
            allowed = ", ".join(sorted(_ALLOWED_CASE_STATUSES))
            raise HTTPException(
                status_code=422,
                detail=_error_detail(
                    "INVALID_FILTER",
                    f"Invalid reconciliation status '{status}'. Allowed: {allowed}",
                ),
            )
        query = query.filter(ReconciliationCase.reconciliation_status == norm_status)

    if reason is not None:
        norm_reason = reason.strip().upper()
        if norm_reason not in ALLOWED_RECONCILIATION_REASONS:
            allowed = ", ".join(sorted(ALLOWED_RECONCILIATION_REASONS))
            raise HTTPException(
                status_code=422,
                detail=_error_detail(
                    "INVALID_FILTER",
                    f"Invalid reconciliation reason '{reason}'. Allowed: {allowed}",
                ),
            )
        query = query.filter(ReconciliationCase.reconciliation_reason == norm_reason)

    if assigned_reviewer_id is not None and assigned_reviewer_id.strip():
        query = query.filter(
            ReconciliationCase.assigned_reviewer_id == assigned_reviewer_id.strip()
        )

    total = query.count()
    rows = (
        query.order_by(ReconciliationCase.case_id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    items: list[ReconciliationCaseAPIResponse] = []
    for case, refund in rows:
        attempts = get_payment_attempts_by_refund_id(db, case.refund_id)
        thread_id, state_values, cp_available, interrupted, _ = _inspect_thread_state(
            workflow, thread_store, case.refund_id
        )
        items.append(
            ReconciliationCaseAPIResponse(
                case_id=case.case_id,
                refund_id=case.refund_id,
                order_id=case.order_id,
                customer_id=case.customer_id,
                reason=case.reconciliation_reason,
                reconciliation_status=case.reconciliation_status,
                refund_status=refund.refund_status,
                assigned_reviewer_id=case.assigned_reviewer_id,
                gateway_reference=case.gateway_reference,
                investigation_notes=case.investigation_notes,
                verified_outcome=case.verified_outcome,
                resolution_decision=case.resolution_decision,
                resolved_by=case.resolved_by,
                attempts_used=len(attempts),
                payment_attempts=[
                    CustomerPaymentAttemptSummary(
                        attempt_number=att.attempt_number,
                        attempt_status=att.attempt_status,
                    )
                    for att in attempts
                ],
                retry_permitted=False,
                checkpoint_available=cp_available,
                interrupted=interrupted if cp_available else None,
                workflow_status=state_values.get("workflow_status") if cp_available else None,
                thread_id=thread_id,
                created_at=case.created_at,
                updated_at=case.updated_at,
                message=f"Reconciliation case {case.case_id}",
            )
        )

    return ReconciliationCaseListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        has_more=(offset + len(items)) < total,
    )


@router.get(
    "/cases/{case_id}",
    response_model=ReconciliationCaseDetailResponse,
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
    },
)
def get_reconciliation_case(
    case_id: int = Path(gt=0),
    caller: AuthenticatedCaller = Depends(require_finance_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_finance_authorizer),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> ReconciliationCaseDetailResponse:
    """Retrieve a single reconciliation case with payment attempt and audit trail history."""
    assert caller.reviewer_id is not None
    case_res = get_reconciliation_case_by_id(db, case_id)
    if case_res is None:
        _verify_finance_or_403(
            db=db, reviewer_id=caller.reviewer_id.strip(), authorizer=authorizer
        )
        raise HTTPException(
            status_code=404,
            detail=_error_detail(
                "RECONCILIATION_CASE_NOT_FOUND",
                f"Reconciliation case {case_id} not found.",
            ),
        )

    _verify_finance_or_403(
        db=db,
        reviewer_id=caller.reviewer_id.strip(),
        authorizer=authorizer,
        refund_id=case_res.refund_id,
    )

    audits = get_audit_logs_by_refund_id(db, case_res.refund_id, limit=200)
    return ReconciliationCaseDetailResponse(
        case=_to_case_api_response(case_res, workflow, thread_store),
        audit_events=[
            ReconciliationAuditEventSummary(
                log_id=a.log_id,
                event_type=a.event_type,
                description=a.description,
                created_at=a.created_at,
            )
            for a in audits
        ],
    )


@router.post(
    "/cases/{case_id}/assign",
    response_model=ReconciliationCaseAPIResponse,
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
    },
)
def assign_case(
    request: Request,
    case_id: int = Path(gt=0),
    _payload: ReconciliationAssignAPIRequest | None = Body(default=None),
    caller: AuthenticatedCaller = Depends(require_finance_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_finance_authorizer),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> ReconciliationCaseAPIResponse:
    """Assign an open reconciliation case to the authenticated finance reviewer."""
    return _execute_reconciliation_action(
        request=request,
        db=db,
        workflow=workflow,
        thread_store=thread_store,
        case_id=case_id,
        caller=caller,
        authorizer=authorizer,
        action="assign",
    )


@router.post(
    "/cases/{case_id}/notes",
    response_model=ReconciliationCaseAPIResponse,
    responses={
        400: {"model": APIErrorResponse},
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
    },
)
def add_case_note(
    payload: ReconciliationNoteAPIRequest,
    request: Request,
    case_id: int = Path(gt=0),
    caller: AuthenticatedCaller = Depends(require_finance_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_finance_authorizer),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> ReconciliationCaseAPIResponse:
    """Append an audited investigation note from an authorized finance reviewer."""
    return _execute_reconciliation_action(
        request=request,
        db=db,
        workflow=workflow,
        thread_store=thread_store,
        case_id=case_id,
        caller=caller,
        authorizer=authorizer,
        action="add_note",
        note=payload.note,
    )


@router.post(
    "/cases/{case_id}/verify-outcome",
    response_model=ReconciliationCaseAPIResponse,
    responses={
        400: {"model": APIErrorResponse},
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
    },
)
def verify_case_outcome(
    payload: ReconciliationVerifyOutcomeAPIRequest,
    request: Request,
    case_id: int = Path(gt=0),
    caller: AuthenticatedCaller = Depends(require_finance_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_finance_authorizer),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> ReconciliationCaseAPIResponse:
    """Record a verified gateway payment outcome without triggering payment execution or retries."""
    return _execute_reconciliation_action(
        request=request,
        db=db,
        workflow=workflow,
        thread_store=thread_store,
        case_id=case_id,
        caller=caller,
        authorizer=authorizer,
        action="verify_outcome",
        verified_outcome=payload.verified_outcome,
        gateway_reference=payload.gateway_reference,
        note=payload.note,
    )


@router.post(
    "/cases/{case_id}/escalate",
    response_model=ReconciliationCaseAPIResponse,
    responses={
        400: {"model": APIErrorResponse},
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
    },
)
def escalate_case(
    payload: ReconciliationEscalateAPIRequest,
    request: Request,
    case_id: int = Path(gt=0),
    caller: AuthenticatedCaller = Depends(require_finance_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_finance_authorizer),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> ReconciliationCaseAPIResponse:
    """Escalate an unresolved reconciliation case to finance management (idempotent)."""
    return _execute_reconciliation_action(
        request=request,
        db=db,
        workflow=workflow,
        thread_store=thread_store,
        case_id=case_id,
        caller=caller,
        authorizer=authorizer,
        action="escalate",
        escalation_reason=payload.escalation_reason,
    )


@router.post(
    "/cases/{case_id}/resolve",
    response_model=ReconciliationCaseAPIResponse,
    responses={
        400: {"model": APIErrorResponse},
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
    },
)
def resolve_case(
    payload: ReconciliationResolveAPIRequest,
    request: Request,
    case_id: int = Path(gt=0),
    caller: AuthenticatedCaller = Depends(require_finance_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_finance_authorizer),
    approval_authorizer: ReviewerAuthorizer | None = Depends(get_reviewer_authorizer),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> ReconciliationCaseAPIResponse:
    """Resolve or keep open-escalated a reconciliation case via resume_reconciliation()."""
    return _execute_reconciliation_action(
        request=request,
        db=db,
        workflow=workflow,
        thread_store=thread_store,
        case_id=case_id,
        caller=caller,
        authorizer=authorizer,
        approval_authorizer=approval_authorizer,
        action="resolve",
        decision=payload.decision,
        gateway_reference=payload.gateway_reference,
        note=payload.notes,
    )
