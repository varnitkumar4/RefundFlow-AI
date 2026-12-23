from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.refund import get_refund_by_id
from src.database.models import AuditLog
from src.schemas.audit import AuditLogCreate
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_AUDIT_LIMIT = 100
MAX_AUDIT_LIMIT = 1000


def _validate_pagination(limit: int, offset: int) -> None:
    if limit < 1 or limit > MAX_AUDIT_LIMIT:
        raise ValueError(f"Limit must be between 1 and {MAX_AUDIT_LIMIT}")
    if offset < 0:
        raise ValueError("Offset must be non-negative")


def create_audit_log(db: Session, audit_data: AuditLogCreate) -> AuditLog:
    """Append an immutable audit log entry for a refund or system-level event."""

    if audit_data.refund_id is not None:
        refund = get_refund_by_id(db, audit_data.refund_id)
        if refund is None:
            raise ValueError(
                f"Refund request with id {audit_data.refund_id} does not exist"
            )

    event_type = audit_data.event_type.strip()
    if not event_type:
        raise ValueError("Event type must not be empty")
    if len(event_type) > 100:
        raise ValueError("Event type must not exceed 100 characters")

    description = audit_data.description.strip()
    if not description:
        raise ValueError("Audit description must not be empty")
    if len(description) > 1000:
        raise ValueError("Audit description must not exceed 1000 characters")

    audit_log = AuditLog(
        refund_id=audit_data.refund_id,
        event_type=event_type,
        description=description,
    )

    try:
        db.add(audit_log)
        db.commit()
        db.refresh(audit_log)
        logger.info(
            "Recorded audit log %s (event_type=%s, refund_id=%s)",
            audit_log.log_id,
            audit_log.event_type,
            audit_log.refund_id,
        )
        return audit_log
    except SQLAlchemyError:
        db.rollback()
        logger.exception(
            "Failed to record audit log (event_type=%s, refund_id=%s)",
            event_type,
            audit_data.refund_id,
        )
        raise


def get_audit_log_by_id(db: Session, log_id: int) -> AuditLog | None:
    """Fetch a single audit log entry by log ID."""

    return (
        db.query(AuditLog)
        .filter(AuditLog.log_id == log_id)
        .first()
    )


def get_audit_logs_by_refund_id(
    db: Session,
    refund_id: int,
    limit: int = DEFAULT_AUDIT_LIMIT,
    offset: int = 0,
) -> list[AuditLog]:
    """Fetch paginated audit log entries for a refund ordered chronologically."""

    _validate_pagination(limit, offset)

    return (
        db.query(AuditLog)
        .filter(AuditLog.refund_id == refund_id)
        .order_by(AuditLog.created_at.asc(), AuditLog.log_id.asc())
        .offset(offset)
        .limit(limit)
        .all()
    )


def get_audit_logs_by_event_type(
    db: Session,
    event_type: str,
    limit: int = DEFAULT_AUDIT_LIMIT,
    offset: int = 0,
) -> list[AuditLog]:
    """Fetch paginated audit log entries for an event type ordered chronologically."""

    normalized_event_type = event_type.strip()
    if not normalized_event_type:
        raise ValueError("Event type must not be empty")

    _validate_pagination(limit, offset)

    return (
        db.query(AuditLog)
        .filter(AuditLog.event_type == normalized_event_type)
        .order_by(AuditLog.created_at.asc(), AuditLog.log_id.asc())
        .offset(offset)
        .limit(limit)
        .all()
    )


def get_all_audit_logs(
    db: Session,
    limit: int = DEFAULT_AUDIT_LIMIT,
    offset: int = 0,
) -> list[AuditLog]:
    """Fetch paginated audit logs across all events ordered chronologically."""

    _validate_pagination(limit, offset)

    return (
        db.query(AuditLog)
        .order_by(AuditLog.created_at.asc(), AuditLog.log_id.asc())
        .offset(offset)
        .limit(limit)
        .all()
    )
