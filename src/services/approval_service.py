from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.approval import (
    ReviewerAuthorizer,
    _validate_human_reviewer_identity,
    create_approval,
    get_approvals_by_refund_id,
    update_approval_decision,
)
from src.database.crud.refund import get_refund_by_id
from src.database.models import HumanApproval
from src.schemas.approval import HumanApprovalCreate
from src.services.audit_service import (
    EVENT_APPROVAL_AUTHORIZATION_FAILED,
    EVENT_APPROVAL_VERIFIED,
    EVENT_SENT_FOR_HUMAN_REVIEW,
    record_audit_event,
)
from src.services.refund_status import transition_refund_status
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_REVIEW_QUEUE_ID = "human_review_queue"
EVENT_APPROVAL_REVIEWER_CLAIMED = "APPROVAL_REVIEWER_CLAIMED"


class ApprovalVerificationResult(BaseModel):
    """Structured result for independent human approval verification."""

    is_authorized: bool
    refund_id: int
    approval_id: int | None = None
    reviewer_id: str | None = None
    decision: str | None = None
    reason: str


def submit_for_human_review(
    db: Session,
    refund_id: int,
    reviewer_id: str,
    comments: str | None = None,
) -> HumanApproval:
    """Route a refund request to human review by creating a pending approval and transitioning status."""

    refund = get_refund_by_id(db, refund_id)
    if refund is None:
        raise ValueError(f"Refund request with id {refund_id} does not exist")

    current_status = refund.refund_status.strip().lower()
    if current_status == "pending":
        transition_refund_status(
            db,
            refund_id=refund_id,
            target_status="under_review",
            reason="Routed for human review",
        )
        transition_refund_status(
            db,
            refund_id=refund_id,
            target_status="pending_approval",
            reason="Awaiting authorized human reviewer",
        )
    elif current_status in {"under_review", "awaiting_evidence"}:
        transition_refund_status(
            db,
            refund_id=refund_id,
            target_status="pending_approval",
            reason="Awaiting authorized human reviewer",
        )
    elif current_status != "pending_approval":
        raise ValueError(
            f"Refund {refund_id} in status '{current_status}' cannot be submitted for human review"
        )

    existing = [
        a
        for a in get_approvals_by_refund_id(db, refund_id)
        if a.decision in {"pending", "need_evidence"}
    ]
    if existing:
        approval = existing[0]
    else:
        approval = create_approval(
            db,
            HumanApprovalCreate(
                refund_id=refund_id,
                reviewer_id=reviewer_id,
                decision="pending",
                comments=comments,
            ),
        )

    record_audit_event(
        db,
        event_type=EVENT_SENT_FOR_HUMAN_REVIEW,
        description=(
            f"Refund {refund_id} sent for human review (approval_id={approval.approval_id}, "
            f"assigned_reviewer={approval.reviewer_id})"
        ),
        refund_id=refund_id,
    )
    return approval


def claim_queued_approval(
    db: Session,
    refund_id: int,
    reviewer_id: str,
    authorizer: ReviewerAuthorizer | None = None,
) -> HumanApproval | None:
    """Safely claim an unassigned queued approval (`human_review_queue`) for an authorized reviewer.

    Never reassigns approvals already assigned to a specific named human reviewer, and fails
    closed if authorization is missing or fails.
    """

    try:
        normalized_reviewer = _validate_human_reviewer_identity(reviewer_id)
    except (PermissionError, ValueError) as exc:
        if get_refund_by_id(db, refund_id) is not None:
            record_audit_event(
                db,
                event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                description=f"Rejected reviewer identity claiming refund {refund_id}: {exc}",
                refund_id=refund_id,
            )
        raise

    if authorizer is None or not authorizer(normalized_reviewer):
        if get_refund_by_id(db, refund_id) is not None:
            record_audit_event(
                db,
                event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                description=(
                    f"Unauthorized reviewer '{normalized_reviewer}' attempted to claim "
                    f"queued approval for refund {refund_id}"
                ),
                refund_id=refund_id,
            )
        raise PermissionError(
            f"Reviewer '{normalized_reviewer}' is not authorized to claim refund {refund_id}"
        )

    approval = (
        db.query(HumanApproval)
        .filter(
            HumanApproval.refund_id == refund_id,
            HumanApproval.decision.in_(("pending", "need_evidence")),
        )
        .order_by(HumanApproval.approval_id)
        .with_for_update()
        .first()
    )
    if approval is None:
        return None

    # Strictly preserve explicit named reviewer assignments so mismatch checks remain enforced.
    if approval.reviewer_id != DEFAULT_REVIEW_QUEUE_ID:
        return approval

    approval.reviewer_id = normalized_reviewer
    try:
        db.commit()
        db.refresh(approval)
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Failed claiming queued approval for refund %s", refund_id)
        raise

    record_audit_event(
        db,
        event_type=EVENT_APPROVAL_REVIEWER_CLAIMED,
        description=(
            f"Queued approval {approval.approval_id} for refund {refund_id} claimed by "
            f"authorized reviewer '{normalized_reviewer}'"
        ),
        refund_id=refund_id,
    )
    return approval


def authorize_and_record_decision(
    db: Session,
    refund_id: int,
    reviewer_id: str,
    decision: str,
    comments: str | None = None,
    authorizer: ReviewerAuthorizer | None = None,
) -> HumanApproval:
    """Verify reviewer authorization (fail-closed) and record a human approval decision.

    Never executes payment or bypasses human authorization.
    """

    try:
        normalized_reviewer = _validate_human_reviewer_identity(reviewer_id)
    except (PermissionError, ValueError) as exc:
        if get_refund_by_id(db, refund_id) is not None:
            record_audit_event(
                db,
                event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                description=f"Rejected reviewer identity for refund {refund_id}: {exc}",
                refund_id=refund_id,
            )
        raise

    if authorizer is None or not authorizer(normalized_reviewer):
        if get_refund_by_id(db, refund_id) is not None:
            record_audit_event(
                db,
                event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                description=(
                    f"Unauthorized approval attempt by reviewer '{normalized_reviewer}' "
                    f"on refund {refund_id}"
                ),
                refund_id=refund_id,
            )
        raise PermissionError(
            f"Reviewer '{normalized_reviewer}' is not authorized to decide refund {refund_id}"
        )

    refund = get_refund_by_id(db, refund_id)
    if refund is None:
        raise ValueError(f"Refund request with id {refund_id} does not exist")

    normalized_decision = decision.strip().lower()
    if normalized_decision not in {"approved", "rejected", "need_evidence"}:
        raise ValueError(
            f"Decision '{decision}' is not a valid human review decision"
        )

    existing_approvals = get_approvals_by_refund_id(db, refund_id)
    pending_or_evidence = [
        a for a in existing_approvals if a.decision in {"pending", "need_evidence"}
    ]

    if pending_or_evidence:
        approval = update_approval_decision(
            db,
            approval_id=pending_or_evidence[0].approval_id,
            decision=normalized_decision,
            reviewer_id=normalized_reviewer,
            comments=comments,
            authorizer=authorizer,
        )
        assert approval is not None
    else:
        approval = create_approval(
            db,
            HumanApprovalCreate(
                refund_id=refund_id,
                reviewer_id=normalized_reviewer,
                decision=normalized_decision,
                comments=comments,
            ),
            authorizer=authorizer,
        )

    current_status = refund.refund_status.strip().lower()
    if current_status == "pending":
        transition_refund_status(
            db,
            refund_id=refund_id,
            target_status="under_review",
            reason="Entered review for human decision",
        )

    target_status = {
        "approved": "approved",
        "rejected": "rejected",
        "need_evidence": "awaiting_evidence",
    }[normalized_decision]

    if refund.refund_status.strip().lower() != target_status:
        transition_refund_status(
            db,
            refund_id=refund_id,
            target_status=target_status,
            authorizer=authorizer,
            reason=f"Human decision '{normalized_decision}' by {normalized_reviewer}",
        )

    record_audit_event(
        db,
        event_type=EVENT_APPROVAL_VERIFIED,
        description=(
            f"Authorized human decision '{normalized_decision}' recorded for refund {refund_id} "
            f"by reviewer '{normalized_reviewer}' (approval_id={approval.approval_id})"
        ),
        refund_id=refund_id,
    )
    logger.info(
        "Authorized human decision '%s' recorded for refund %s by '%s'",
        normalized_decision,
        refund_id,
        normalized_reviewer,
    )
    return approval


def verify_authorized_approval(
    db: Session,
    refund_id: int,
    authorizer: ReviewerAuthorizer | None = None,
) -> ApprovalVerificationResult:
    """Independently verify that a refund has an authorized human approval before execution."""

    if authorizer is None:
        raise PermissionError(
            "Backend reviewer authorization callback is required (fail-closed)"
        )

    try:
        approvals = get_approvals_by_refund_id(db, refund_id)
        approved = [a for a in approvals if a.decision == "approved"]
        if not approved:
            return ApprovalVerificationResult(
                is_authorized=False,
                refund_id=refund_id,
                reason="No approved HumanApproval record found",
            )

        latest = approved[-1]
        _validate_human_reviewer_identity(latest.reviewer_id)
        if not authorizer(latest.reviewer_id):
            return ApprovalVerificationResult(
                is_authorized=False,
                refund_id=refund_id,
                approval_id=latest.approval_id,
                reviewer_id=latest.reviewer_id,
                decision=latest.decision,
                reason=f"Reviewer '{latest.reviewer_id}' is not authorized",
            )

        record_audit_event(
            db,
            event_type=EVENT_APPROVAL_VERIFIED,
            description=(
                f"Verified authorized approval {latest.approval_id} for refund {refund_id}"
            ),
            refund_id=refund_id,
        )
        return ApprovalVerificationResult(
            is_authorized=True,
            refund_id=refund_id,
            approval_id=latest.approval_id,
            reviewer_id=latest.reviewer_id,
            decision=latest.decision,
            reason="Authorized human approval verified",
        )
    except SQLAlchemyError:
        logger.exception("Database error verifying approval for refund %s", refund_id)
        raise
