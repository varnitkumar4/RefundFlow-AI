from collections.abc import Callable

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.refund import get_refund_by_id
from src.database.models import HumanApproval
from src.schemas.approval import HumanApprovalCreate
from src.utils.logger import get_logger

logger = get_logger(__name__)

ALLOWED_APPROVAL_DECISIONS = frozenset(
    {"pending", "approved", "rejected", "need_evidence"}
)
FINAL_APPROVAL_DECISIONS = frozenset({"approved", "rejected"})
_AI_ACTOR_EXACT_IDS = frozenset(
    {"ai", "agent", "bot", "llm", "system", "vira", "vira_ai", "auto", "automated"}
)
_AI_ACTOR_PREFIXES = (
    "ai_",
    "ai-",
    "agent_",
    "agent-",
    "bot_",
    "bot-",
    "llm_",
    "llm-",
    "vira_",
    "vira-",
    "system_",
    "system-",
    "auto_",
)

ReviewerAuthorizer = Callable[[str], bool]


def _normalize_decision(decision: str) -> str:
    normalized = decision.strip().lower()
    if normalized not in ALLOWED_APPROVAL_DECISIONS:
        allowed = ", ".join(sorted(ALLOWED_APPROVAL_DECISIONS))
        raise ValueError(
            f"Invalid approval decision '{decision}'. Allowed decisions: {allowed}"
        )
    return normalized


def _validate_human_reviewer_identity(reviewer_id: str) -> str:
    normalized = reviewer_id.strip()
    if not normalized:
        raise ValueError("Reviewer ID must not be empty")
    if len(normalized) > 100:
        raise ValueError("Reviewer ID must not exceed 100 characters")

    lowered = normalized.lower()
    if lowered in _AI_ACTOR_EXACT_IDS or lowered.startswith(_AI_ACTOR_PREFIXES):
        raise PermissionError(
            f"AI or automated actors ('{normalized}') cannot create or issue human approvals"
        )
    return normalized


def _verify_reviewer_authorization(
    reviewer_id: str,
    decision: str,
    authorizer: ReviewerAuthorizer | None,
) -> None:
    if decision == "pending":
        return

    if authorizer is None:
        raise PermissionError(
            "Backend reviewer authorization is required before recording a human approval decision"
        )

    if not authorizer(reviewer_id):
        raise PermissionError(
            f"Reviewer '{reviewer_id}' is not authorized to record decision '{decision}'"
        )


def create_approval(
    db: Session,
    approval_data: HumanApprovalCreate,
    authorizer: ReviewerAuthorizer | None = None,
) -> HumanApproval:
    """Create a human approval record for an existing refund request."""

    refund = get_refund_by_id(db, approval_data.refund_id)
    if refund is None:
        raise ValueError(
            f"Refund request with id {approval_data.refund_id} does not exist"
        )

    if refund.refund_status in {"completed", "executed", "refunded"}:
        raise ValueError(
            f"Cannot create approval for refund {refund.refund_id} with terminal status '{refund.refund_status}'"
        )

    normalized_reviewer = _validate_human_reviewer_identity(approval_data.reviewer_id)
    normalized_decision = _normalize_decision(approval_data.decision)
    _verify_reviewer_authorization(normalized_reviewer, normalized_decision, authorizer)

    existing_approvals = get_approvals_by_refund_id(db, approval_data.refund_id)
    for existing in existing_approvals:
        if existing.decision in FINAL_APPROVAL_DECISIONS:
            raise ValueError(
                f"Refund {approval_data.refund_id} already has a finalized approval decision '{existing.decision}'"
            )
        if existing.decision == "pending" and normalized_decision == "pending":
            raise ValueError(
                f"Refund {approval_data.refund_id} already has a pending approval record ({existing.approval_id})"
            )
        if existing.decision == "pending" and normalized_decision in FINAL_APPROVAL_DECISIONS:
            raise ValueError(
                f"Refund {approval_data.refund_id} has pending approval {existing.approval_id}; update it instead of creating a conflicting record"
            )

    comments = approval_data.comments.strip() if approval_data.comments is not None else None
    if comments is not None and len(comments) > 500:
        raise ValueError("Approval comments must not exceed 500 characters")

    approval = HumanApproval(
        refund_id=approval_data.refund_id,
        reviewer_id=normalized_reviewer,
        decision=normalized_decision,
        comments=comments,
    )

    try:
        db.add(approval)
        db.commit()
        db.refresh(approval)
        logger.info(
            "Created human approval %s for refund %s with decision '%s'",
            approval.approval_id,
            approval.refund_id,
            approval.decision,
        )
        return approval
    except SQLAlchemyError:
        db.rollback()
        logger.exception(
            "Failed to create human approval for refund %s",
            approval_data.refund_id,
        )
        raise


def get_approval_by_id(db: Session, approval_id: int) -> HumanApproval | None:
    """Fetch a human approval record by approval ID."""

    return (
        db.query(HumanApproval)
        .filter(HumanApproval.approval_id == approval_id)
        .first()
    )


def get_approvals_by_refund_id(db: Session, refund_id: int) -> list[HumanApproval]:
    """Fetch all human approval records for a refund request."""

    return (
        db.query(HumanApproval)
        .filter(HumanApproval.refund_id == refund_id)
        .order_by(HumanApproval.approval_id)
        .all()
    )


def update_approval_decision(
    db: Session,
    approval_id: int,
    decision: str,
    reviewer_id: str | None = None,
    comments: str | None = None,
    authorizer: ReviewerAuthorizer | None = None,
) -> HumanApproval | None:
    """Update an existing pending or evidence-requested approval decision."""

    approval = get_approval_by_id(db, approval_id)
    if approval is None:
        return None

    normalized_decision = _normalize_decision(decision)

    if approval.decision in FINAL_APPROVAL_DECISIONS:
        raise ValueError(
            f"Approval {approval_id} already has finalized decision '{approval.decision}' and cannot be overwritten"
        )

    acting_reviewer = (
        _validate_human_reviewer_identity(reviewer_id)
        if reviewer_id is not None
        else _validate_human_reviewer_identity(approval.reviewer_id)
    )

    if acting_reviewer != approval.reviewer_id:
        raise PermissionError(
            f"Reviewer '{acting_reviewer}' does not match assigned reviewer '{approval.reviewer_id}'"
        )

    _verify_reviewer_authorization(acting_reviewer, normalized_decision, authorizer)

    if comments is not None:
        cleaned_comments = comments.strip()
        if len(cleaned_comments) > 500:
            raise ValueError("Approval comments must not exceed 500 characters")
        if approval.comments and cleaned_comments and cleaned_comments != approval.comments:
            combined = f"{approval.comments} | {cleaned_comments}"
            if len(combined) > 500:
                raise ValueError(
                    "Combined approval comments exceed 500 characters while preserving history"
                )
            approval.comments = combined
        elif cleaned_comments:
            approval.comments = cleaned_comments

    approval.decision = normalized_decision

    try:
        db.commit()
        db.refresh(approval)
        logger.info(
            "Updated human approval %s for refund %s to decision '%s'",
            approval.approval_id,
            approval.refund_id,
            approval.decision,
        )
        return approval
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Failed to update human approval %s", approval_id)
        raise
