from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.refund import get_refund_by_id
from src.database.models import PaymentAttempt
from src.schemas.payment_attempt import PaymentAttemptCreate
from src.utils.logger import get_logger

logger = get_logger(__name__)

MAX_PAYMENT_ATTEMPTS = 3


def _normalize_status(attempt_status: str) -> str:
    normalized = attempt_status.strip()
    if not normalized:
        raise ValueError("Attempt status must not be empty")
    if len(normalized) > 30:
        raise ValueError("Attempt status must not exceed 30 characters")
    return normalized


def create_payment_attempt(
    db: Session,
    attempt_data: PaymentAttemptCreate,
) -> PaymentAttempt:
    """Create a payment attempt record (1 to 3) for an existing refund request."""

    refund = get_refund_by_id(db, attempt_data.refund_id)
    if refund is None:
        raise ValueError(f"Refund request with id {attempt_data.refund_id} does not exist")

    if not 1 <= attempt_data.attempt_number <= MAX_PAYMENT_ATTEMPTS:
        raise ValueError(
            f"Attempt number must be between 1 and {MAX_PAYMENT_ATTEMPTS}; got {attempt_data.attempt_number}"
        )

    normalized_status = _normalize_status(attempt_data.attempt_status)

    existing_attempts = get_payment_attempts_by_refund_id(db, attempt_data.refund_id)
    if len(existing_attempts) >= MAX_PAYMENT_ATTEMPTS:
        raise ValueError(
            f"Refund {attempt_data.refund_id} already has the maximum of {MAX_PAYMENT_ATTEMPTS} payment attempts"
        )

    if any(a.attempt_number == attempt_data.attempt_number for a in existing_attempts):
        raise ValueError(
            f"Payment attempt {attempt_data.attempt_number} already exists for refund {attempt_data.refund_id}"
        )

    failure_reason = (
        attempt_data.failure_reason.strip()
        if attempt_data.failure_reason is not None
        else None
    )
    if failure_reason == "":
        failure_reason = None
    if failure_reason is not None and len(failure_reason) > 500:
        raise ValueError("Failure reason must not exceed 500 characters")

    gateway_reference = (
        attempt_data.gateway_reference.strip()
        if attempt_data.gateway_reference is not None
        else None
    )
    if gateway_reference == "":
        gateway_reference = None
    if gateway_reference is not None and len(gateway_reference) > 128:
        raise ValueError("Gateway reference must not exceed 128 characters")

    provider_name = (
        attempt_data.provider_name.strip().lower()
        if attempt_data.provider_name is not None
        else None
    )
    if provider_name == "":
        provider_name = None
    if provider_name is not None and len(provider_name) > 40:
        raise ValueError("Provider name must not exceed 40 characters")

    attempt = PaymentAttempt(
        refund_id=attempt_data.refund_id,
        attempt_number=attempt_data.attempt_number,
        attempt_status=normalized_status,
        failure_reason=failure_reason,
        gateway_reference=gateway_reference,
        provider_name=provider_name,
    )

    try:
        db.add(attempt)
        db.commit()
        db.refresh(attempt)
        logger.info(
            "Created payment attempt %s (number %s) for refund %s with status '%s'",
            attempt.attempt_id,
            attempt.attempt_number,
            attempt.refund_id,
            attempt.attempt_status,
        )
        return attempt
    except IntegrityError as exc:
        db.rollback()
        logger.exception(
            "Integrity error creating payment attempt %s for refund %s",
            attempt_data.attempt_number,
            attempt_data.refund_id,
        )
        raise ValueError(
            f"Payment attempt {attempt_data.attempt_number} violates database constraints for refund {attempt_data.refund_id}"
        ) from exc
    except SQLAlchemyError:
        db.rollback()
        logger.exception(
            "Failed to create payment attempt %s for refund %s",
            attempt_data.attempt_number,
            attempt_data.refund_id,
        )
        raise


def get_payment_attempt_by_id(
    db: Session,
    attempt_id: int,
) -> PaymentAttempt | None:
    """Fetch a payment attempt record by attempt ID."""

    return (
        db.query(PaymentAttempt)
        .filter(PaymentAttempt.attempt_id == attempt_id)
        .first()
    )


def get_payment_attempts_by_refund_id(
    db: Session,
    refund_id: int,
) -> list[PaymentAttempt]:
    """Fetch all payment attempts for a refund request ordered by attempt number."""

    return (
        db.query(PaymentAttempt)
        .filter(PaymentAttempt.refund_id == refund_id)
        .order_by(PaymentAttempt.attempt_number, PaymentAttempt.attempt_id)
        .all()
    )


def update_payment_attempt_status(
    db: Session,
    attempt_id: int,
    attempt_status: str,
    failure_reason: str | None = None,
    gateway_reference: str | None = None,
    provider_name: str | None = None,
) -> PaymentAttempt | None:
    """Update the status of an existing payment attempt while preserving failure history."""

    normalized_status = _normalize_status(attempt_status)

    attempt = get_payment_attempt_by_id(db, attempt_id)
    if attempt is None:
        return None

    if failure_reason is not None:
        cleaned_reason = failure_reason.strip()
        if len(cleaned_reason) > 500:
            raise ValueError("Failure reason must not exceed 500 characters")
        if (
            attempt.failure_reason
            and cleaned_reason
            and cleaned_reason != attempt.failure_reason
        ):
            combined = f"{attempt.failure_reason} | {cleaned_reason}"
            if len(combined) > 500:
                raise ValueError(
                    "Combined failure reasons exceed 500 characters while preserving history"
                )
            attempt.failure_reason = combined
        elif cleaned_reason:
            attempt.failure_reason = cleaned_reason

    if gateway_reference is not None:
        cleaned_ref = gateway_reference.strip()
        if len(cleaned_ref) > 128:
            raise ValueError("Gateway reference must not exceed 128 characters")
        if cleaned_ref:
            attempt.gateway_reference = cleaned_ref

    if provider_name is not None:
        cleaned_provider = provider_name.strip().lower()
        if len(cleaned_provider) > 40:
            raise ValueError("Provider name must not exceed 40 characters")
        if cleaned_provider:
            attempt.provider_name = cleaned_provider

    attempt.attempt_status = normalized_status

    try:
        db.commit()
        db.refresh(attempt)
        logger.info(
            "Updated payment attempt %s status to '%s'",
            attempt.attempt_id,
            attempt.attempt_status,
        )
        return attempt
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Failed to update payment attempt %s", attempt_id)
        raise
