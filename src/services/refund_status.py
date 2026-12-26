from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.approval import (
    ReviewerAuthorizer,
    _validate_human_reviewer_identity,
)
from src.database.models import HumanApproval, RefundRequest
from src.services.audit_service import (
    EVENT_INVALID_STATUS_TRANSITION,
    EVENT_STATUS_TRANSITIONED,
    record_audit_event,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

ALLOWED_STATUS_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset(
        {"under_review", "pending_approval", "awaiting_evidence", "rejected"}
    ),
    "under_review": frozenset(
        {"pending_approval", "awaiting_evidence", "approved", "rejected"}
    ),
    "awaiting_evidence": frozenset(
        {"under_review", "pending_approval", "rejected"}
    ),
    "pending_approval": frozenset(
        {"awaiting_evidence", "approved", "rejected"}
    ),
    "approved": frozenset(
        {
            "executing",
            "executed",
            "completed",
            "refunded",
            "manual_reconciliation",
            "rejected",
        }
    ),
    "executing": frozenset(
        {"executed", "completed", "refunded", "failed", "manual_reconciliation"}
    ),
    "failed": frozenset(
        {"executing", "manual_reconciliation", "escalated_to_finance"}
    ),
    "manual_reconciliation": frozenset(
        {"resolved", "completed", "refunded", "escalated_to_finance", "failed"}
    ),
    "escalated_to_finance": frozenset(
        {"resolved", "completed", "refunded", "rejected", "failed"}
    ),
    "resolved": frozenset({"completed", "refunded"}),
    "executed": frozenset(),
    "completed": frozenset(),
    "refunded": frozenset(),
    "rejected": frozenset(),
}

APPROVAL_REQUIRED_STATUSES = frozenset(
    {"approved", "executing", "executed", "completed", "refunded"}
)
TERMINAL_REFUND_STATUSES = frozenset({"executed", "completed", "refunded", "rejected"})


class RefundStatusTransitionResult(BaseModel):
    """Structured result of a refund status transition."""

    refund_id: int
    previous_status: str
    new_status: str
    changed: bool


def transition_refund_status(
    db: Session,
    refund_id: int,
    target_status: str,
    authorizer: ReviewerAuthorizer | None = None,
    reason: str | None = None,
) -> RefundStatusTransitionResult:
    """Safely transition a refund's status using row locking, transition rules, and approval verification."""

    if refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")

    normalized_target = target_status.strip().lower()
    if not normalized_target or normalized_target not in ALLOWED_STATUS_TRANSITIONS:
        raise ValueError(f"Unknown target refund status '{target_status}'")

    try:
        query = db.query(RefundRequest)
        if isinstance(db, Session):
            query = query.populate_existing()
        refund = (
            query.filter(RefundRequest.refund_id == refund_id)
            .with_for_update()
            .first()
        )
        if refund is None:
            raise ValueError(f"Refund request with id {refund_id} does not exist")

        current_status = refund.refund_status.strip().lower()
        if current_status not in ALLOWED_STATUS_TRANSITIONS:
            raise ValueError(
                f"Refund {refund_id} has unrecognized current status '{refund.refund_status}'"
            )

        if normalized_target not in ALLOWED_STATUS_TRANSITIONS[current_status]:
            db.rollback()
            record_audit_event(
                db,
                event_type=EVENT_INVALID_STATUS_TRANSITION,
                description=(
                    f"Rejected invalid status transition for refund {refund_id}: "
                    f"'{current_status}' -> '{normalized_target}'"
                ),
                refund_id=refund_id,
            )
            raise ValueError(
                f"Invalid refund status transition from '{current_status}' to '{normalized_target}'"
            )

        if normalized_target in APPROVAL_REQUIRED_STATUSES:
            approved_record = (
                db.query(HumanApproval)
                .filter(
                    HumanApproval.refund_id == refund_id,
                    HumanApproval.decision == "approved",
                )
                .order_by(HumanApproval.approval_id.desc())
                .first()
            )
            if approved_record is None:
                db.rollback()
                record_audit_event(
                    db,
                    event_type=EVENT_INVALID_STATUS_TRANSITION,
                    description=(
                        f"Blocked unauthorized transition for refund {refund_id} "
                        f"to '{normalized_target}' without approved HumanApproval"
                    ),
                    refund_id=refund_id,
                )
                raise PermissionError(
                    f"Refund {refund_id} cannot transition to '{normalized_target}' without an approved HumanApproval record"
                )

            _validate_human_reviewer_identity(approved_record.reviewer_id)

            if authorizer is None or not authorizer(approved_record.reviewer_id):
                db.rollback()
                record_audit_event(
                    db,
                    event_type=EVENT_INVALID_STATUS_TRANSITION,
                    description=(
                        f"Blocked transition for refund {refund_id} to '{normalized_target}': "
                        "reviewer authorization failed"
                    ),
                    refund_id=refund_id,
                )
                raise PermissionError(
                    f"Reviewer '{approved_record.reviewer_id}' authorization could not be verified for transition to '{normalized_target}'"
                )

        refund.refund_status = normalized_target
        db.commit()
        db.refresh(refund)

        detail = f" ({reason.strip()})" if reason and reason.strip() else ""
        record_audit_event(
            db,
            event_type=EVENT_STATUS_TRANSITIONED,
            description=(
                f"Refund {refund_id} transitioned from '{current_status}' to "
                f"'{normalized_target}'{detail}"
            ),
            refund_id=refund_id,
        )
        logger.info(
            "Transitioned refund %s from '%s' to '%s'",
            refund_id,
            current_status,
            normalized_target,
        )
        return RefundStatusTransitionResult(
            refund_id=refund_id,
            previous_status=current_status,
            new_status=normalized_target,
            changed=True,
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception(
            "Database error transitioning refund %s to '%s'",
            refund_id,
            normalized_target,
        )
        raise
