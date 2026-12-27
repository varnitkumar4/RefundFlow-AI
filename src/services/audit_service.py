from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.audit import create_audit_log
from src.database.models import AuditLog
from src.schemas.audit import AuditLogCreate
from src.utils.logger import get_logger

logger = get_logger(__name__)

EVENT_ELIGIBILITY_EVALUATED = "REFUND_ELIGIBILITY_EVALUATED"
EVENT_REFUND_INELIGIBLE = "REFUND_MARKED_INELIGIBLE"
EVENT_SENT_FOR_HUMAN_REVIEW = "REFUND_SENT_FOR_HUMAN_REVIEW"
EVENT_APPROVAL_VERIFIED = "APPROVAL_VERIFIED"
EVENT_APPROVAL_AUTHORIZATION_FAILED = "APPROVAL_AUTHORIZATION_FAILED"
EVENT_STATUS_TRANSITIONED = "REFUND_STATUS_TRANSITIONED"
EVENT_INVALID_STATUS_TRANSITION = "INVALID_STATUS_TRANSITION_REJECTED"
EVENT_DUPLICATE_REFUND_DETECTED = "DUPLICATE_REFUND_DETECTED"
EVENT_IDEMPOTENCY_CONFLICT = "IDEMPOTENCY_CONFLICT_DETECTED"
EVENT_IDEMPOTENCY_REPLAY = "IDEMPOTENCY_REPLAY"
EVENT_EVIDENCE_ATTACHMENT_UPLOADED = "EVIDENCE_ATTACHMENT_UPLOADED"


def record_audit_event(
    db: Session,
    event_type: str,
    description: str,
    refund_id: int | None = None,
) -> AuditLog:
    """Persist a business audit event via AuditLog CRUD without exposing credentials."""

    audit_data = AuditLogCreate(
        refund_id=refund_id,
        event_type=event_type,
        description=description[:1000],
    )
    try:
        return create_audit_log(db, audit_data)
    except SQLAlchemyError:
        logger.exception(
            "Failed to persist audit event '%s' for refund_id=%s",
            event_type,
            refund_id,
        )
        raise
