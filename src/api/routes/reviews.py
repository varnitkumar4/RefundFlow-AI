import contextlib
import re
from typing import Any, Literal

from fastapi import APIRouter, Body, Depends, HTTPException, Path, Query, Request
from fastapi.responses import Response
import psycopg
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.api.dependencies import (
    AuthenticatedCaller,
    get_db,
    get_reviewer_authorizer,
    get_thread_store,
    get_workflow,
    require_human_reviewer_caller,
)
from src.api.schemas import (
    APIErrorResponse,
    ClaimReviewAPIRequest,
    ClaimReviewResponse,
    CustomerPaymentAttemptSummary,
    EvidenceAttachmentListResponse,
    EvidenceAttachmentMetadataResponse,
    ReviewContextSummary,
    ReviewDecisionAPIRequest,
    ReviewDecisionResponse,
    ReviewDetailResponse,
    ReviewQueueItemResponse,
    ReviewQueueListResponse,
)
from src.api.thread_store import WorkflowThreadStoreProtocol
from src.database.crud.approval import (
    ALLOWED_APPROVAL_DECISIONS,
    FINAL_APPROVAL_DECISIONS,
    ReviewerAuthorizer,
    get_approval_by_id,
)
from src.database.crud.evidence import (
    DEFAULT_MAX_EVIDENCE_FILES_PER_REFUND,
    get_evidence_attachment_content,
    list_evidence_attachment_metadata,
)
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import get_refund_by_id
from src.database.models import HumanApproval, RefundRequest
from src.graph.checkpointer import extract_checkpoint_ref
from src.graph.refund_workflow import resume_human_review
from src.services.approval_service import (
    DEFAULT_REVIEW_QUEUE_ID,
    claim_queued_approval,
)
from src.services.audit_service import (
    EVENT_APPROVAL_AUTHORIZATION_FAILED,
    record_audit_event,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/reviews", tags=["reviews"])


_INLINE_SAFE_IMAGE_TYPES: frozenset[str] = frozenset(
    {"image/png", "image/jpeg", "image/webp"}
)
_HEADER_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_content_disposition_filename(filename: str) -> str:
    cleaned = _HEADER_FILENAME_SAFE_RE.sub("_", (filename or "").strip()).strip("._-")
    return (cleaned or "evidence_file")[:255]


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


def _resolve_accessible_approval_for_evidence(
    *,
    db: Session,
    approval_id: int,
    reviewer_id: str,
    authorizer: ReviewerAuthorizer | None,
    require_assigned_to_caller: bool,
) -> HumanApproval:
    approval = get_approval_by_id(db, approval_id)
    if approval is None:
        raise HTTPException(
            status_code=404,
            detail=_error_detail("APPROVAL_NOT_FOUND", f"Approval {approval_id} not found."),
        )

    _verify_reviewer_or_403(
        db=db,
        reviewer_id=reviewer_id,
        authorizer=authorizer,
        refund_id=approval.refund_id,
    )

    if require_assigned_to_caller:
        if approval.reviewer_id == DEFAULT_REVIEW_QUEUE_ID:
            raise HTTPException(
                status_code=409,
                detail=_error_detail(
                    "APPROVAL_NOT_CLAIMED",
                    "Queued approval must be claimed by an authorized reviewer before accessing evidence files.",
                ),
            )
        if approval.reviewer_id != reviewer_id:
            raise HTTPException(
                status_code=403,
                detail=_error_detail(
                    "REVIEWER_ASSIGNMENT_MISMATCH",
                    "This approval is assigned to a different human reviewer.",
                ),
            )
    elif approval.reviewer_id not in {DEFAULT_REVIEW_QUEUE_ID, reviewer_id}:
        raise HTTPException(
            status_code=403,
            detail=_error_detail(
                "REVIEWER_ASSIGNMENT_MISMATCH",
                "This approval is assigned to a different human reviewer.",
            ),
        )
    return approval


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


def _verify_reviewer_or_403(
    *,
    db: Session,
    reviewer_id: str,
    authorizer: ReviewerAuthorizer | None,
    refund_id: int | None = None,
) -> None:
    if authorizer is None or not authorizer(reviewer_id):
        if refund_id is not None:
            record_audit_event(
                db,
                event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                description=(
                    f"Unauthorized reviewer '{reviewer_id}' attempted review operation on refund {refund_id}"
                ),
                refund_id=refund_id,
            )
        raise HTTPException(
            status_code=403,
            detail=_error_detail(
                "REVIEWER_NOT_AUTHORIZED",
                "Authenticated reviewer is not authorized for this operation.",
            ),
        )


def _inspect_workflow_state(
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


def _extract_review_context(state_values: dict[str, Any]) -> ReviewContextSummary | None:
    if not state_values:
        return None
    summary = state_values.get("approval_summary")
    policy_res = state_values.get("policy_result")

    cited_policies: list[str] = []
    if isinstance(policy_res, dict):
        raw_cited = policy_res.get("cited_policy_ids")
        if isinstance(raw_cited, (list, tuple)):
            cited_policies = [str(p) for p in raw_cited]
    elif policy_res is not None:
        raw_cited = getattr(policy_res, "cited_policy_ids", None)
        if isinstance(raw_cited, (list, tuple)):
            cited_policies = [str(p) for p in raw_cited]

    if isinstance(summary, dict):
        return ReviewContextSummary(
            routing_decision=summary.get("routing_decision"),
            policy_compliant=summary.get("policy_compliant"),
            fraud_risk_level=summary.get("fraud_risk_level"),
            duplicate_detected=summary.get("duplicate_detected"),
            duplicate_type=summary.get("duplicate_type"),
            evidence_status=summary.get("evidence_status"),
            sentiment=summary.get("sentiment"),
            urgency=summary.get("urgency"),
            escalation_recommended=bool(summary.get("escalation_recommended", False)),
            incomplete_analysis=bool(summary.get("incomplete_analysis", False)),
            review_reasons=[str(r) for r in (summary.get("review_reasons") or [])],
            risk_signals=[str(s) for s in (summary.get("risk_signals") or [])],
            policy_references=cited_policies,
            requires_human_review=True,
            can_auto_approve=False,
            can_execute_refund=False,
        )
    if summary is not None:
        return ReviewContextSummary(
            routing_decision=getattr(summary, "routing_decision", None),
            policy_compliant=getattr(summary, "policy_compliant", None),
            fraud_risk_level=getattr(summary, "fraud_risk_level", None),
            duplicate_detected=getattr(summary, "duplicate_detected", None),
            duplicate_type=getattr(summary, "duplicate_type", None),
            evidence_status=getattr(summary, "evidence_status", None),
            sentiment=getattr(summary, "sentiment", None),
            urgency=getattr(summary, "urgency", None),
            escalation_recommended=bool(getattr(summary, "escalation_recommended", False)),
            incomplete_analysis=bool(getattr(summary, "incomplete_analysis", False)),
            review_reasons=[str(r) for r in (getattr(summary, "review_reasons", None) or [])],
            risk_signals=[str(s) for s in (getattr(summary, "risk_signals", None) or [])],
            policy_references=cited_policies,
            requires_human_review=True,
            can_auto_approve=False,
            can_execute_refund=False,
        )
    return None


@router.get(
    "",
    response_model=ReviewQueueListResponse,
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        422: {"model": APIErrorResponse},
    },
)
def list_review_queue(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status: str | None = Query(default=None),
    refund_status: str | None = Query(default=None),
    queue_scope: Literal["accessible", "assigned_to_me", "unassigned_queue"] = Query(
        default="accessible"
    ),
    caller: AuthenticatedCaller = Depends(require_human_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_reviewer_authorizer),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> ReviewQueueListResponse:
    """List approval queue records visible to the authenticated authorized human reviewer."""
    assert caller.reviewer_id is not None
    reviewer_id = caller.reviewer_id.strip()
    _verify_reviewer_or_403(db=db, reviewer_id=reviewer_id, authorizer=authorizer)

    query = db.query(HumanApproval, RefundRequest).join(
        RefundRequest, HumanApproval.refund_id == RefundRequest.refund_id
    )

    if queue_scope == "assigned_to_me":
        query = query.filter(HumanApproval.reviewer_id == reviewer_id)
    elif queue_scope == "unassigned_queue":
        query = query.filter(HumanApproval.reviewer_id == DEFAULT_REVIEW_QUEUE_ID)
    else:
        query = query.filter(
            HumanApproval.reviewer_id.in_((reviewer_id, DEFAULT_REVIEW_QUEUE_ID))
        )

    if status is not None:
        normalized_status = status.strip().lower()
        if normalized_status not in ALLOWED_APPROVAL_DECISIONS:
            allowed = ", ".join(sorted(ALLOWED_APPROVAL_DECISIONS))
            raise HTTPException(
                status_code=422,
                detail=_error_detail(
                    "INVALID_FILTER",
                    f"Invalid approval status '{status}'. Allowed: {allowed}",
                ),
            )
        query = query.filter(HumanApproval.decision == normalized_status)

    if refund_status is not None and refund_status.strip():
        query = query.filter(RefundRequest.refund_status == refund_status.strip().lower())

    total = query.count()
    rows = (
        query.order_by(HumanApproval.approval_id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    items: list[ReviewQueueItemResponse] = []
    for approval, refund in rows:
        attempts = get_payment_attempts_by_refund_id(db, refund.refund_id)
        thread_id, state_values, cp_available, _, _ = _inspect_workflow_state(
            workflow, thread_store, refund.refund_id
        )
        items.append(
            ReviewQueueItemResponse(
                approval_id=approval.approval_id,
                refund_id=refund.refund_id,
                order_id=refund.order_id,
                refund_amount=refund.refund_amount,
                refund_reason=refund.refund_reason,
                refund_status=refund.refund_status,
                reviewer_id=approval.reviewer_id,
                decision=approval.decision,
                comments=approval.comments,
                is_claimed=approval.reviewer_id != DEFAULT_REVIEW_QUEUE_ID,
                is_assigned_to_caller=approval.reviewer_id == reviewer_id,
                attempts_used=len(attempts),
                thread_id=thread_id,
                checkpoint_available=cp_available,
                review_context=_extract_review_context(state_values),
                can_auto_approve=False,
                can_execute_refund=False,
            )
        )

    return ReviewQueueListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        has_more=(offset + len(items)) < total,
    )


@router.get(
    "/{approval_id}",
    response_model=ReviewDetailResponse,
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
    },
)
def get_review_detail(
    approval_id: int = Path(gt=0),
    caller: AuthenticatedCaller = Depends(require_human_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_reviewer_authorizer),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> ReviewDetailResponse:
    """Return structured review dossier for a single approval accessible to the reviewer."""
    assert caller.reviewer_id is not None
    reviewer_id = caller.reviewer_id.strip()

    approval = get_approval_by_id(db, approval_id)
    if approval is None:
        raise HTTPException(
            status_code=404,
            detail=_error_detail("APPROVAL_NOT_FOUND", f"Approval {approval_id} not found."),
        )

    _verify_reviewer_or_403(
        db=db,
        reviewer_id=reviewer_id,
        authorizer=authorizer,
        refund_id=approval.refund_id,
    )

    if approval.reviewer_id not in {DEFAULT_REVIEW_QUEUE_ID, reviewer_id}:
        raise HTTPException(
            status_code=403,
            detail=_error_detail(
                "REVIEWER_ASSIGNMENT_MISMATCH",
                "This approval is assigned to a different human reviewer.",
            ),
        )

    refund = get_refund_by_id(db, approval.refund_id)
    if refund is None:
        raise HTTPException(
            status_code=404,
            detail=_error_detail("REFUND_NOT_FOUND", "Associated refund not found."),
        )

    attempts = get_payment_attempts_by_refund_id(db, refund.refund_id)
    evidence_items = list_evidence_attachment_metadata(db, refund_id=refund.refund_id)
    thread_id, state_values, cp_available, interrupted, next_nodes = _inspect_workflow_state(
        workflow, thread_store, refund.refund_id
    )
    paused_at_human_review = (
        bool(cp_available and interrupted and (not next_nodes or "human_review_node" in next_nodes))
        if cp_available
        else None
    )

    return ReviewDetailResponse(
        approval_id=approval.approval_id,
        refund_id=refund.refund_id,
        order_id=refund.order_id,
        refund_amount=refund.refund_amount,
        refund_reason=refund.refund_reason,
        refund_status=refund.refund_status,
        reviewer_id=approval.reviewer_id,
        decision=approval.decision,
        comments=approval.comments,
        is_claimed=approval.reviewer_id != DEFAULT_REVIEW_QUEUE_ID,
        is_assigned_to_caller=approval.reviewer_id == reviewer_id,
        attempts_used=len(attempts),
        payment_attempts=[
            CustomerPaymentAttemptSummary(
                attempt_number=att.attempt_number,
                attempt_status=att.attempt_status,
            )
            for att in attempts
        ],
        thread_id=thread_id,
        checkpoint_available=cp_available,
        interrupted=interrupted if cp_available else None,
        paused_at_human_review=paused_at_human_review,
        workflow_status=state_values.get("workflow_status") if cp_available else None,
        review_context=_extract_review_context(state_values),
        evidence_attachments=[_evidence_meta_to_response(item) for item in evidence_items],
        can_auto_approve=False,
        can_execute_refund=False,
    )


@router.get(
    "/{approval_id}/evidence",
    response_model=EvidenceAttachmentListResponse,
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
    },
)
def list_review_evidence(
    request: Request,
    approval_id: int = Path(gt=0),
    caller: AuthenticatedCaller = Depends(require_human_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_reviewer_authorizer),
    db: Session = Depends(get_db),
) -> EvidenceAttachmentListResponse:
    """Return metadata for evidence attachments linked to an accessible approval (never loads BYTEA)."""
    assert caller.reviewer_id is not None
    reviewer_id = caller.reviewer_id.strip()
    approval = _resolve_accessible_approval_for_evidence(
        db=db,
        approval_id=approval_id,
        reviewer_id=reviewer_id,
        authorizer=authorizer,
        require_assigned_to_caller=False,
    )
    items = list_evidence_attachment_metadata(db, refund_id=approval.refund_id)
    max_files = int(
        getattr(
            request.app.state,
            "max_evidence_files_per_refund",
            DEFAULT_MAX_EVIDENCE_FILES_PER_REFUND,
        )
    )
    max_files = max(1, min(max_files, DEFAULT_MAX_EVIDENCE_FILES_PER_REFUND))
    return EvidenceAttachmentListResponse(
        refund_id=approval.refund_id,
        attachments=[_evidence_meta_to_response(item) for item in items],
        total=len(items),
        max_files_per_refund=max_files,
    )


@router.get(
    "/{approval_id}/evidence/{attachment_id}/content",
    responses={
        200: {"description": "Verified binary evidence attachment content"},
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
    },
)
def download_review_evidence_content(
    approval_id: int = Path(gt=0),
    attachment_id: int = Path(gt=0),
    disposition: Literal["attachment", "inline"] = Query(default="attachment"),
    caller: AuthenticatedCaller = Depends(require_human_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_reviewer_authorizer),
    db: Session = Depends(get_db),
) -> Response:
    """Stream one authenticated attachment's BYTEA bytes strictly to the assigned human reviewer."""
    assert caller.reviewer_id is not None
    reviewer_id = caller.reviewer_id.strip()
    approval = _resolve_accessible_approval_for_evidence(
        db=db,
        approval_id=approval_id,
        reviewer_id=reviewer_id,
        authorizer=authorizer,
        require_assigned_to_caller=True,
    )

    attachment = get_evidence_attachment_content(
        db,
        refund_id=approval.refund_id,
        attachment_id=attachment_id,
    )
    if attachment is None:
        raise HTTPException(
            status_code=404,
            detail=_error_detail(
                "EVIDENCE_ATTACHMENT_NOT_FOUND",
                f"Evidence attachment {attachment_id} not found for approval {approval_id}.",
            ),
        )

    safe_name = _safe_content_disposition_filename(attachment.filename)
    use_inline = (
        disposition == "inline"
        and attachment.content_type in _INLINE_SAFE_IMAGE_TYPES
    )
    cd_mode = "inline" if use_inline else "attachment"

    return Response(
        content=attachment.file_content,
        media_type=attachment.content_type,
        headers={
            "Content-Disposition": f'{cd_mode}; filename="{safe_name}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, no-store",
            "Content-Security-Policy": "default-src 'none'; sandbox",
        },
    )


@router.post(
    "/{approval_id}/claim",
    response_model=ClaimReviewResponse,
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
    },
)
def claim_review(
    approval_id: int = Path(gt=0),
    _payload: ClaimReviewAPIRequest | None = Body(default=None),
    caller: AuthenticatedCaller = Depends(require_human_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_reviewer_authorizer),
    db: Session = Depends(get_db),
) -> ClaimReviewResponse:
    """Claim a queued approval for the authenticated authorized human reviewer."""
    assert caller.reviewer_id is not None
    reviewer_id = caller.reviewer_id.strip()

    approval = get_approval_by_id(db, approval_id)
    if approval is None:
        raise HTTPException(
            status_code=404,
            detail=_error_detail("APPROVAL_NOT_FOUND", f"Approval {approval_id} not found."),
        )

    if approval.decision in FINAL_APPROVAL_DECISIONS:
        _verify_reviewer_or_403(
            db=db,
            reviewer_id=reviewer_id,
            authorizer=authorizer,
            refund_id=approval.refund_id,
        )
        raise HTTPException(
            status_code=409,
            detail=_error_detail(
                "APPROVAL_ALREADY_FINALIZED",
                f"Approval {approval_id} is already finalized ('{approval.decision}') and cannot be claimed.",
            ),
        )

    if approval.reviewer_id not in {DEFAULT_REVIEW_QUEUE_ID, reviewer_id}:
        raise HTTPException(
            status_code=403,
            detail=_error_detail(
                "REVIEWER_ASSIGNMENT_MISMATCH",
                "Approval is already claimed by another human reviewer.",
            ),
        )

    try:
        claimed = claim_queued_approval(
            db,
            refund_id=approval.refund_id,
            reviewer_id=reviewer_id,
            authorizer=authorizer,
        )
    except PermissionError as exc:
        raise HTTPException(
            status_code=403,
            detail=_error_detail("REVIEWER_NOT_AUTHORIZED", str(exc)),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=_error_detail("CLAIM_VALIDATION_ERROR", str(exc)),
        ) from exc

    if claimed is None:
        raise HTTPException(
            status_code=409,
            detail=_error_detail(
                "APPROVAL_NOT_CLAIMABLE",
                "Approval is no longer in a claimable pending state.",
            ),
        )

    if claimed.reviewer_id != reviewer_id:
        raise HTTPException(
            status_code=403,
            detail=_error_detail(
                "REVIEWER_ASSIGNMENT_MISMATCH",
                "Approval is already claimed by another human reviewer.",
            ),
        )

    return ClaimReviewResponse(
        approval_id=claimed.approval_id,
        refund_id=claimed.refund_id,
        reviewer_id=claimed.reviewer_id,
        decision=claimed.decision,
        claimed=True,
        message=f"Approval {claimed.approval_id} claimed by reviewer '{claimed.reviewer_id}'.",
    )


@router.post(
    "/{approval_id}/decision",
    response_model=ReviewDecisionResponse,
    responses={
        400: {"model": APIErrorResponse},
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
    },
)
def submit_review_decision(
    payload: ReviewDecisionAPIRequest,
    request: Request,
    approval_id: int = Path(gt=0),
    caller: AuthenticatedCaller = Depends(require_human_reviewer_caller),
    authorizer: ReviewerAuthorizer | None = Depends(get_reviewer_authorizer),
    db: Session = Depends(get_db),
    workflow: Any = Depends(get_workflow),
    thread_store: WorkflowThreadStoreProtocol = Depends(get_thread_store),
) -> ReviewDecisionResponse:
    """Record an authorized reviewer decision and resume the paused LangGraph HITL workflow."""
    assert caller.reviewer_id is not None
    reviewer_id = caller.reviewer_id.strip()

    approval = get_approval_by_id(db, approval_id)
    if approval is None:
        raise HTTPException(
            status_code=404,
            detail=_error_detail("APPROVAL_NOT_FOUND", f"Approval {approval_id} not found."),
        )

    _verify_reviewer_or_403(
        db=db,
        reviewer_id=reviewer_id,
        authorizer=authorizer,
        refund_id=approval.refund_id,
    )

    locked_thread_id = thread_store.get_thread_id_for_refund(approval.refund_id)
    lock_cm = (
        thread_store.thread_execution_lock(locked_thread_id)
        if locked_thread_id
        else contextlib.nullcontext()
    )

    with lock_cm:
        db.expire_all()
        approval = get_approval_by_id(db, approval_id)
        if approval is None:
            raise HTTPException(
                status_code=404,
                detail=_error_detail("APPROVAL_NOT_FOUND", f"Approval {approval_id} not found."),
            )

        if approval.decision in FINAL_APPROVAL_DECISIONS:
            if approval.reviewer_id != reviewer_id:
                raise HTTPException(
                    status_code=403,
                    detail=_error_detail(
                        "REVIEWER_ASSIGNMENT_MISMATCH",
                        "Approval was finalized by a different reviewer.",
                    ),
                )
            if approval.decision != payload.decision:
                raise HTTPException(
                    status_code=409,
                    detail=_error_detail(
                        "FINALIZED_DECISION_CONFLICT",
                        f"Approval {approval_id} already has finalized decision '{approval.decision}' and cannot be overwritten.",
                    ),
                )

            refund = get_refund_by_id(db, approval.refund_id)
            attempts = get_payment_attempts_by_refund_id(db, approval.refund_id)
            thread_id, state_values, cp_available, interrupted, _ = _inspect_workflow_state(
                workflow, thread_store, approval.refund_id
            )
            return ReviewDecisionResponse(
                approval_id=approval.approval_id,
                refund_id=approval.refund_id,
                thread_id=thread_id,
                reviewer_id=approval.reviewer_id,
                decision=approval.decision,
                refund_status=refund.refund_status if refund else "unknown",
                workflow_status=str(
                    state_values.get("workflow_status")
                    if cp_available and state_values.get("workflow_status")
                    else ("payment_succeeded" if approval.decision == "approved" else "rejected")
                ),
                interrupted=bool(interrupted) if cp_available else False,
                approval_verified=approval.decision == "approved",
                payment_attempts_count=len(attempts),
                gateway_reference=state_values.get("gateway_reference") if cp_available else None,
                requires_manual_reconciliation=bool(
                    state_values.get("requires_manual_reconciliation", False)
                )
                if cp_available
                else False,
                idempotent_replay=True,
                message=f"Idempotent replay of finalized decision '{approval.decision}'.",
                can_auto_approve=False,
                can_execute_refund=False,
            )

        if approval.reviewer_id == DEFAULT_REVIEW_QUEUE_ID:
            raise HTTPException(
                status_code=409,
                detail=_error_detail(
                    "APPROVAL_NOT_CLAIMED",
                    "Queued approval must be claimed by an authorized reviewer before submitting a decision.",
                ),
            )

        if approval.reviewer_id != reviewer_id:
            raise HTTPException(
                status_code=403,
                detail=_error_detail(
                    "REVIEWER_ASSIGNMENT_MISMATCH",
                    "Reviewer does not match assigned reviewer for this approval.",
                ),
            )

        thread_id, state_values, cp_available, interrupted, next_nodes = _inspect_workflow_state(
            workflow, thread_store, approval.refund_id
        )
        if not thread_id or not cp_available or not interrupted:
            raise HTTPException(
                status_code=409,
                detail=_error_detail(
                    "CHECKPOINT_UNAVAILABLE",
                    "Paused human review workflow checkpoint is unavailable; decision was not recorded.",
                ),
            )

        if next_nodes and "human_review_node" not in next_nodes:
            raise HTTPException(
                status_code=409,
                detail=_error_detail(
                    "INVALID_WORKFLOW_STATE",
                    "Workflow is not currently paused at human review.",
                ),
            )

        configured_gateway = getattr(request.app.state, "default_gateway", None)
        if (
            payload.decision == "approved"
            and getattr(request.app.state, "require_configured_gateway", False)
            and configured_gateway is None
        ):
            raise HTTPException(
                status_code=503,
                detail=_error_detail(
                    "RUNTIME_DEPENDENCY_MISSING",
                    "Payment gateway provider is not configured on this worker (fail-closed).",
                ),
            )

        resume_fn = getattr(request.app.state, "resume_human_review_fn", resume_human_review)
        try:
            wf_result = resume_fn(
                workflow,
                thread_id=thread_id,
                decision=payload.decision,
                trusted_reviewer_id=reviewer_id,
                authorizer=authorizer,
                comments=payload.comments,
                gateway=configured_gateway,
                email_provider=getattr(request.app.state, "email_provider", None),
                session_factory=getattr(request.app.state, "session_factory", None),
            )
        except PermissionError as exc:
            raise HTTPException(
                status_code=403,
                detail=_error_detail("REVIEWER_NOT_AUTHORIZED", str(exc)),
            ) from exc
        except ValueError as exc:
            msg = str(exc)
            status_code = 409 if "finalized" in msg.lower() or "overwritten" in msg.lower() else 400
            code = "FINALIZED_DECISION_CONFLICT" if status_code == 409 else "DECISION_VALIDATION_ERROR"
            raise HTTPException(
                status_code=status_code,
                detail=_error_detail(code, msg),
            ) from exc

        cp_ref: str | None = None
        try:
            snap_after = workflow.get_state({"configurable": {"thread_id": thread_id}})
            cp_ref = extract_checkpoint_ref(snap_after)
        except (psycopg.Error, SQLAlchemyError):
            raise
        except Exception:
            cp_ref = None
        thread_store.update_thread_metadata(
            thread_id,
            refund_id=getattr(wf_result, "refund_id", None) or approval.refund_id,
            workflow_status=str(getattr(wf_result, "workflow_status", "unknown")),
            routing_decision=str(getattr(wf_result, "routing_decision", "") or "") or None,
            checkpoint_ref=cp_ref,
        )

    return ReviewDecisionResponse(
        approval_id=getattr(wf_result, "human_approval_id", None) or approval.approval_id,
        refund_id=getattr(wf_result, "refund_id", None) or approval.refund_id,
        thread_id=thread_id,
        reviewer_id=reviewer_id,
        decision=payload.decision,
        refund_status=str(getattr(wf_result, "refund_status", None) or "unknown"),
        workflow_status=str(getattr(wf_result, "workflow_status", "unknown")),
        interrupted=bool(getattr(wf_result, "interrupted", False)),
        approval_verified=bool(getattr(wf_result, "approval_verified", False)),
        payment_attempts_count=int(getattr(wf_result, "payment_attempts_count", 0) or 0),
        gateway_reference=getattr(wf_result, "gateway_reference", None),
        requires_manual_reconciliation=bool(
            getattr(wf_result, "requires_manual_reconciliation", False)
        ),
        idempotent_replay=False,
        message=str(
            getattr(wf_result, "status_message", None)
            or f"Decision '{payload.decision}' recorded and workflow resumed."
        ),
        can_auto_approve=False,
        can_execute_refund=False,
    )
