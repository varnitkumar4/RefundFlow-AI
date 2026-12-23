from pydantic import BaseModel, ConfigDict
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.approval import ReviewerAuthorizer, _validate_human_reviewer_identity
from src.database.crud.payment_attempt import MAX_PAYMENT_ATTEMPTS
from src.database.models import (
    HumanApproval,
    PaymentAttempt,
    PaymentTransaction,
    RefundRequest,
)
from src.schemas.refund import RefundRequestCreate, RefundRequestResponse
from src.services.audit_service import (
    EVENT_DUPLICATE_REFUND_DETECTED,
    EVENT_IDEMPOTENCY_CONFLICT,
    EVENT_IDEMPOTENCY_REPLAY,
    record_audit_event,
)
from src.services.payment_verification import verify_order_and_payment
from src.utils.logger import get_logger

logger = get_logger(__name__)

_COMPLETED_STATUSES = frozenset({"executed", "completed", "refunded"})
_NON_EXECUTABLE_TERMINAL_STATUSES = frozenset({"rejected"})


class DuplicateRefundError(ValueError):
    """Raised when an active refund already exists for the same payment transaction."""


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency key is reused with mismatched request parameters."""


class IdempotentRefundResult(BaseModel):
    """Structured result for idempotent refund request creation."""

    model_config = ConfigDict(from_attributes=True)

    refund: RefundRequestResponse
    created: bool
    is_idempotent_replay: bool
    message: str


class ExecutionIdempotencyResult(BaseModel):
    """Structured check confirming whether refund execution can safely proceed."""

    can_execute: bool
    refund_id: int
    refund_status: str
    next_attempt_number: int | None = None
    reason: str


def _payload_matches(existing: RefundRequest, incoming: RefundRequestCreate) -> bool:
    return (
        existing.order_id == incoming.order_id
        and existing.transaction_id == incoming.transaction_id
        and existing.refund_amount == incoming.refund_amount
        and existing.refund_reason == incoming.refund_reason
    )


def create_refund_idempotently(
    db: Session,
    refund_data: RefundRequestCreate,
    customer_id: int | None = None,
) -> IdempotentRefundResult:
    """Create a refund request with row locking, idempotency-key replay, and duplicate protection."""

    normalized_key = (
        refund_data.idempotency_key.strip()
        if refund_data.idempotency_key is not None
        else None
    )
    if normalized_key == "":
        raise ValueError("idempotency_key must not be blank")

    verification = verify_order_and_payment(
        db,
        order_id=refund_data.order_id,
        transaction_id=refund_data.transaction_id,
        customer_id=customer_id,
        refund_amount=refund_data.refund_amount,
    )
    if not verification.is_verified:
        raise ValueError(verification.message)

    try:
        # Lock the parent PaymentTransaction row to serialize concurrent refund submissions.
        locked_payment = (
            db.query(PaymentTransaction)
            .filter(PaymentTransaction.transaction_id == refund_data.transaction_id)
            .with_for_update()
            .first()
        )
        if locked_payment is None:
            raise ValueError(
                f"Payment transaction with id {refund_data.transaction_id} does not exist"
            )

        if normalized_key is not None:
            existing_by_key = (
                db.query(RefundRequest)
                .filter(RefundRequest.idempotency_key == normalized_key)
                .first()
            )
            if existing_by_key is not None:
                if _payload_matches(existing_by_key, refund_data):
                    record_audit_event(
                        db,
                        event_type=EVENT_IDEMPOTENCY_REPLAY,
                        description=(
                            f"Idempotent replay returned existing refund {existing_by_key.refund_id}"
                        ),
                        refund_id=existing_by_key.refund_id,
                    )
                    return IdempotentRefundResult(
                        refund=RefundRequestResponse.model_validate(existing_by_key),
                        created=False,
                        is_idempotent_replay=True,
                        message="Idempotent replay: returning existing refund request",
                    )

                db.rollback()
                record_audit_event(
                    db,
                    event_type=EVENT_IDEMPOTENCY_CONFLICT,
                    description=(
                        f"Idempotency key conflict against existing refund {existing_by_key.refund_id}"
                    ),
                    refund_id=existing_by_key.refund_id,
                )
                raise IdempotencyConflictError(
                    "Idempotency key already used with different refund request parameters"
                )

        existing_active = (
            db.query(RefundRequest)
            .filter(
                RefundRequest.transaction_id == refund_data.transaction_id,
                RefundRequest.refund_status != "rejected",
            )
            .first()
        )
        if existing_active is not None:
            db.rollback()
            record_audit_event(
                db,
                event_type=EVENT_DUPLICATE_REFUND_DETECTED,
                description=(
                    f"Duplicate refund request blocked for transaction {refund_data.transaction_id}; "
                    f"active refund {existing_active.refund_id} already exists"
                ),
                refund_id=existing_active.refund_id,
            )
            raise DuplicateRefundError(
                f"An active refund request ({existing_active.refund_id}) already exists for transaction {refund_data.transaction_id}"
            )

        refund = RefundRequest(
            order_id=refund_data.order_id,
            transaction_id=refund_data.transaction_id,
            refund_amount=refund_data.refund_amount,
            refund_reason=refund_data.refund_reason,
            refund_status="pending",
            idempotency_key=normalized_key,
        )
        db.add(refund)
        db.commit()
        db.refresh(refund)
        logger.info(
            "Created idempotent refund %s for order %s, transaction %s",
            refund.refund_id,
            refund.order_id,
            refund.transaction_id,
        )
        return IdempotentRefundResult(
            refund=RefundRequestResponse.model_validate(refund),
            created=True,
            is_idempotent_replay=False,
            message="Refund request created",
        )
    except IntegrityError as exc:
        db.rollback()
        logger.warning(
            "Integrity conflict during refund creation for transaction %s",
            refund_data.transaction_id,
        )
        if normalized_key is not None:
            existing_by_key = (
                db.query(RefundRequest)
                .filter(RefundRequest.idempotency_key == normalized_key)
                .first()
            )
            if existing_by_key is not None and _payload_matches(existing_by_key, refund_data):
                return IdempotentRefundResult(
                    refund=RefundRequestResponse.model_validate(existing_by_key),
                    created=False,
                    is_idempotent_replay=True,
                    message="Idempotent replay: returning existing refund request",
                )
            if existing_by_key is not None:
                record_audit_event(
                    db,
                    event_type=EVENT_IDEMPOTENCY_CONFLICT,
                    description=(
                        f"Concurrent idempotency conflict against refund {existing_by_key.refund_id}"
                    ),
                    refund_id=existing_by_key.refund_id,
                )
                raise IdempotencyConflictError(
                    "Idempotency key already used with different refund request parameters"
                ) from exc

        record_audit_event(
            db,
            event_type=EVENT_DUPLICATE_REFUND_DETECTED,
            description=(
                f"Database uniqueness blocked duplicate refund for transaction {refund_data.transaction_id}"
            ),
            refund_id=None,
        )
        raise DuplicateRefundError(
            f"Duplicate active refund blocked for transaction {refund_data.transaction_id}"
        ) from exc
    except SQLAlchemyError:
        db.rollback()
        logger.exception(
            "Database error creating refund for transaction %s",
            refund_data.transaction_id,
        )
        raise


def check_execution_idempotency(
    db: Session,
    refund_id: int,
    authorizer: ReviewerAuthorizer | None = None,
) -> ExecutionIdempotencyResult:
    """Verify under row lock that a refund can safely begin a single payment attempt without duplicate execution."""

    if refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")

    try:
        refund = (
            db.query(RefundRequest)
            .filter(RefundRequest.refund_id == refund_id)
            .with_for_update()
            .first()
        )
        if refund is None:
            raise ValueError(f"Refund request with id {refund_id} does not exist")

        status = refund.refund_status.strip().lower()
        if status in _COMPLETED_STATUSES:
            db.rollback()
            record_audit_event(
                db,
                event_type=EVENT_IDEMPOTENCY_CONFLICT,
                description=(
                    f"Blocked repeated execution for refund {refund_id} already in status '{status}'"
                ),
                refund_id=refund_id,
            )
            return ExecutionIdempotencyResult(
                can_execute=False,
                refund_id=refund_id,
                refund_status=status,
                reason=f"Refund {refund_id} is already finalized with status '{status}'",
            )

        if status in _NON_EXECUTABLE_TERMINAL_STATUSES:
            db.rollback()
            record_audit_event(
                db,
                event_type=EVENT_IDEMPOTENCY_CONFLICT,
                description=(
                    f"Blocked execution for refund {refund_id} with status '{status}'"
                ),
                refund_id=refund_id,
            )
            return ExecutionIdempotencyResult(
                can_execute=False,
                refund_id=refund_id,
                refund_status=status,
                reason=f"Refund {refund_id} is finalized with status '{status}' and cannot be executed",
            )

        if status == "executing":
            db.rollback()
            record_audit_event(
                db,
                event_type=EVENT_IDEMPOTENCY_CONFLICT,
                description=f"Blocked concurrent execution while refund {refund_id} is executing",
                refund_id=refund_id,
            )
            return ExecutionIdempotencyResult(
                can_execute=False,
                refund_id=refund_id,
                refund_status=status,
                reason=f"Refund {refund_id} is already executing",
            )

        attempts = (
            db.query(PaymentAttempt)
            .filter(PaymentAttempt.refund_id == refund_id)
            .order_by(PaymentAttempt.attempt_number)
            .all()
        )

        if any(a.attempt_status.strip().lower() in {"succeeded", "completed"} for a in attempts):
            db.rollback()
            record_audit_event(
                db,
                event_type=EVENT_IDEMPOTENCY_CONFLICT,
                description=(
                    f"Blocked duplicate payment execution for refund {refund_id} with existing succeeded attempt"
                ),
                refund_id=refund_id,
            )
            return ExecutionIdempotencyResult(
                can_execute=False,
                refund_id=refund_id,
                refund_status=status,
                reason=f"Refund {refund_id} already has a succeeded payment attempt",
            )

        if len(attempts) >= MAX_PAYMENT_ATTEMPTS:
            return ExecutionIdempotencyResult(
                can_execute=False,
                refund_id=refund_id,
                refund_status=status,
                reason=f"Maximum {MAX_PAYMENT_ATTEMPTS} payment attempts exhausted; manual reconciliation required",
            )

        approved = (
            db.query(HumanApproval)
            .filter(
                HumanApproval.refund_id == refund_id,
                HumanApproval.decision == "approved",
            )
            .order_by(HumanApproval.approval_id.desc())
            .first()
        )
        if approved is None:
            return ExecutionIdempotencyResult(
                can_execute=False,
                refund_id=refund_id,
                refund_status=status,
                reason="Authorized human approval is required before execution",
            )

        _validate_human_reviewer_identity(approved.reviewer_id)
        if authorizer is None or not authorizer(approved.reviewer_id):
            return ExecutionIdempotencyResult(
                can_execute=False,
                refund_id=refund_id,
                refund_status=status,
                reason="Backend reviewer authorization is required before execution",
            )

        next_attempt_number = len(attempts) + 1
        db.commit()
        return ExecutionIdempotencyResult(
            can_execute=True,
            refund_id=refund_id,
            refund_status=status,
            next_attempt_number=next_attempt_number,
            reason="Execution permitted for next payment attempt",
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database error checking execution idempotency for refund %s", refund_id)
        raise
