from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.models import AuditLog, EvidenceAttachment, RefundRequest
from src.services.audit_service import EVENT_EVIDENCE_ATTACHMENT_UPLOADED
from src.services.evidence_files import DEFAULT_MAX_EVIDENCE_FILE_BYTES, ValidatedEvidenceFile
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MAX_EVIDENCE_FILES_PER_REFUND: int = 5
UPLOADABLE_REFUND_STATUSES: frozenset[str] = frozenset(
    {"pending", "under_review", "awaiting_evidence", "pending_approval"}
)


class EvidenceRefundNotFoundError(ValueError):
    """Raised when the target refund request does not exist."""


class InvalidEvidenceStateError(ValueError):
    """Raised when a refund is finalized or not eligible for customer evidence uploads."""


class EvidenceAttachmentLimitExceededError(ValueError):
    """Raised when uploading another attachment would exceed the per-refund limit."""


class DuplicateEvidenceAttachmentError(ValueError):
    """Raised when the same SHA-256 file payload is already attached to this refund."""


@dataclass(frozen=True)
class EvidenceAttachmentMetadata:
    """Column-projected metadata for a stored evidence attachment (excludes BYTEA content)."""

    attachment_id: int
    refund_id: int
    customer_id: int
    filename: str
    content_type: str
    size_bytes: int
    sha256_hash: str
    uploaded_at: datetime


@dataclass(frozen=True)
class EvidenceAttachmentContent:
    """Single-attachment metadata plus BYTEA binary content scoped by refund_id and attachment_id."""

    attachment_id: int
    refund_id: int
    customer_id: int
    filename: str
    content_type: str
    size_bytes: int
    sha256_hash: str
    uploaded_at: datetime
    file_content: bytes


def _row_to_metadata(row: object) -> EvidenceAttachmentMetadata:
    return EvidenceAttachmentMetadata(
        attachment_id=int(row.attachment_id),  # type: ignore[attr-defined]
        refund_id=int(row.refund_id),  # type: ignore[attr-defined]
        customer_id=int(row.customer_id),  # type: ignore[attr-defined]
        filename=str(row.filename),  # type: ignore[attr-defined]
        content_type=str(row.content_type),  # type: ignore[attr-defined]
        size_bytes=int(row.size_bytes),  # type: ignore[attr-defined]
        sha256_hash=str(row.sha256_hash),  # type: ignore[attr-defined]
        uploaded_at=row.uploaded_at,  # type: ignore[attr-defined]
    )


def list_evidence_attachment_metadata(
    db: Session,
    *,
    refund_id: int,
) -> list[EvidenceAttachmentMetadata]:
    """List attachment metadata for a refund using explicit projection that never loads BYTEA."""
    if refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")

    rows = (
        db.query(
            EvidenceAttachment.attachment_id,
            EvidenceAttachment.refund_id,
            EvidenceAttachment.customer_id,
            EvidenceAttachment.filename,
            EvidenceAttachment.content_type,
            EvidenceAttachment.size_bytes,
            EvidenceAttachment.sha256_hash,
            EvidenceAttachment.uploaded_at,
        )
        .filter(EvidenceAttachment.refund_id == refund_id)
        .order_by(EvidenceAttachment.uploaded_at.asc(), EvidenceAttachment.attachment_id.asc())
        .all()
    )
    return [_row_to_metadata(row) for row in rows]


def count_evidence_attachments(
    db: Session,
    *,
    refund_id: int,
) -> int:
    """Count stored evidence attachments for a refund without reading BYTEA payloads."""
    if refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")

    count = (
        db.query(func.count(EvidenceAttachment.attachment_id))
        .filter(EvidenceAttachment.refund_id == refund_id)
        .scalar()
    )
    return int(count or 0)


def get_evidence_attachment_content(
    db: Session,
    *,
    refund_id: int,
    attachment_id: int,
) -> EvidenceAttachmentContent | None:
    """Fetch a single attachment's binary BYTEA payload scoped strictly by refund_id and attachment_id."""
    if refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")
    if attachment_id <= 0:
        raise ValueError("attachment_id must be a positive integer")

    row = (
        db.query(
            EvidenceAttachment.attachment_id,
            EvidenceAttachment.refund_id,
            EvidenceAttachment.customer_id,
            EvidenceAttachment.filename,
            EvidenceAttachment.content_type,
            EvidenceAttachment.size_bytes,
            EvidenceAttachment.sha256_hash,
            EvidenceAttachment.uploaded_at,
            EvidenceAttachment.file_content,
        )
        .filter(
            EvidenceAttachment.refund_id == refund_id,
            EvidenceAttachment.attachment_id == attachment_id,
        )
        .first()
    )
    if row is None:
        return None

    return EvidenceAttachmentContent(
        attachment_id=int(row.attachment_id),
        refund_id=int(row.refund_id),
        customer_id=int(row.customer_id),
        filename=str(row.filename),
        content_type=str(row.content_type),
        size_bytes=int(row.size_bytes),
        sha256_hash=str(row.sha256_hash),
        uploaded_at=row.uploaded_at,
        file_content=bytes(row.file_content),
    )


def create_evidence_attachment(
    db: Session,
    *,
    refund_id: int,
    customer_id: int,
    validated_file: ValidatedEvidenceFile,
    max_files_per_refund: int = DEFAULT_MAX_EVIDENCE_FILES_PER_REFUND,
) -> EvidenceAttachmentMetadata:
    """Persist validated file bytes + metadata + audit event atomically under refund row lock."""
    if refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")
    if customer_id <= 0:
        raise ValueError("customer_id must be a positive integer")
    if max_files_per_refund < 1 or max_files_per_refund > DEFAULT_MAX_EVIDENCE_FILES_PER_REFUND:
        raise ValueError(
            f"max_files_per_refund must be between 1 and {DEFAULT_MAX_EVIDENCE_FILES_PER_REFUND}"
        )
    if (
        validated_file.size_bytes <= 0
        or validated_file.size_bytes > DEFAULT_MAX_EVIDENCE_FILE_BYTES
        or len(validated_file.file_bytes) != validated_file.size_bytes
    ):
        raise ValueError("Invalid validated evidence file payload size.")

    try:
        bind = db.get_bind()
        dialect_name = getattr(getattr(bind, "dialect", None), "name", "")
        if dialect_name == "sqlite" and not db.in_transaction():
            db.execute(text("BEGIN IMMEDIATE"))

        refund = (
            db.query(RefundRequest)
            .populate_existing()
            .filter(RefundRequest.refund_id == refund_id)
            .with_for_update()
            .first()
        )
        if refund is None:
            raise EvidenceRefundNotFoundError(f"Refund {refund_id} not found.")

        normalized_status = (refund.refund_status or "").strip().lower()
        if normalized_status not in UPLOADABLE_REFUND_STATUSES:
            raise InvalidEvidenceStateError(
                f"Evidence uploads are not permitted when refund {refund_id} is in status '{refund.refund_status}'."
            )

        existing_dup = (
            db.query(EvidenceAttachment.attachment_id)
            .filter(
                EvidenceAttachment.refund_id == refund_id,
                EvidenceAttachment.sha256_hash == validated_file.sha256_hash,
            )
            .first()
        )
        if existing_dup is not None:
            raise DuplicateEvidenceAttachmentError(
                f"This exact file has already been attached to refund {refund_id}."
            )

        current_count = int(
            db.query(func.count(EvidenceAttachment.attachment_id))
            .filter(EvidenceAttachment.refund_id == refund_id)
            .scalar()
            or 0
        )
        if current_count >= max_files_per_refund:
            raise EvidenceAttachmentLimitExceededError(
                f"Refund {refund_id} already has the maximum of {max_files_per_refund} evidence attachment(s)."
            )

        attachment = EvidenceAttachment(
            refund_id=refund_id,
            customer_id=customer_id,
            filename=validated_file.sanitized_filename,
            content_type=validated_file.content_type,
            size_bytes=validated_file.size_bytes,
            sha256_hash=validated_file.sha256_hash,
            file_content=validated_file.file_bytes,
        )
        db.add(attachment)
        db.flush()

        audit_entry = AuditLog(
            refund_id=refund_id,
            event_type=EVENT_EVIDENCE_ATTACHMENT_UPLOADED,
            description=(
                f"Customer {customer_id} attached evidence file '{validated_file.sanitized_filename}' "
                f"(attachment_id={attachment.attachment_id}, content_type={validated_file.content_type}, "
                f"size_bytes={validated_file.size_bytes}, sha256={validated_file.sha256_hash[:12]})."
            )[:1000],
        )
        db.add(audit_entry)
        db.commit()
        db.refresh(attachment)

        logger.info(
            "Stored evidence attachment %s for refund %s (type=%s, size_bytes=%s)",
            attachment.attachment_id,
            refund_id,
            validated_file.content_type,
            validated_file.size_bytes,
        )
        return EvidenceAttachmentMetadata(
            attachment_id=attachment.attachment_id,
            refund_id=attachment.refund_id,
            customer_id=attachment.customer_id,
            filename=attachment.filename,
            content_type=attachment.content_type,
            size_bytes=attachment.size_bytes,
            sha256_hash=attachment.sha256_hash,
            uploaded_at=attachment.uploaded_at,
        )
    except (
        EvidenceRefundNotFoundError,
        InvalidEvidenceStateError,
        DuplicateEvidenceAttachmentError,
        EvidenceAttachmentLimitExceededError,
    ):
        db.rollback()
        raise
    except IntegrityError as exc:
        db.rollback()
        existing_after_race = (
            db.query(EvidenceAttachment.attachment_id)
            .filter(
                EvidenceAttachment.refund_id == refund_id,
                EvidenceAttachment.sha256_hash == validated_file.sha256_hash,
            )
            .first()
        )
        if existing_after_race is not None:
            raise DuplicateEvidenceAttachmentError(
                f"This exact file has already been attached to refund {refund_id}."
            ) from exc
        logger.exception("Integrity failure persisting evidence attachment for refund %s", refund_id)
        raise
    except (SQLAlchemyError, Exception):
        db.rollback()
        logger.exception("Failed to persist evidence attachment for refund %s", refund_id)
        raise
