from typing import Literal

from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.approval import (
    ReviewerAuthorizer,
    _validate_human_reviewer_identity,
)
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.payment_attempt import (
    MAX_PAYMENT_ATTEMPTS,
    get_payment_attempts_by_refund_id,
)
from src.database.models import RefundRequest
from src.services.approval_service import verify_authorized_approval
from src.services.audit_service import (
    EVENT_APPROVAL_AUTHORIZATION_FAILED,
    EVENT_IDEMPOTENCY_CONFLICT,
    EVENT_INVALID_STATUS_TRANSITION,
    record_audit_event,
)
from src.services.idempotency_service import check_execution_idempotency
from src.services.payment_gateway import (
    EVENT_PAYMENT_EXECUTION_ERROR,
    MissingPaymentCurrencyError,
    PaymentExecutionResult,
    PaymentGateway,
    execute_refund_payment,
)
from src.services.refund_status import transition_refund_status
from src.utils.logger import get_logger

logger = get_logger(__name__)

EVENT_RETRY_ELIGIBLE = "PAYMENT_RETRY_ELIGIBLE"
EVENT_RETRY_EXHAUSTED = "PAYMENT_RETRY_EXHAUSTED"
EVENT_UNKNOWN_PAYMENT_OUTCOME = "UNKNOWN_PAYMENT_OUTCOME_DETECTED"
EVENT_MANUAL_RECONCILIATION_REQUIRED = "MANUAL_RECONCILIATION_REQUIRED"

_SUCCEEDED_STATUSES = frozenset({"succeeded", "completed"})
_DEFINITE_FAILURE_STATUSES = frozenset({"failed"})
_TERMINAL_SUCCEEDED_REFUND_STATUSES = frozenset({"executed", "completed", "refunded"})
_RECONCILIATION_STATUSES = frozenset({"manual_reconciliation", "escalated_to_finance"})


class RetryManagementResult(BaseModel):
    """Structured result for a single retry-managed refund payment invocation."""

    refund_id: int
    attempts_used: int
    maximum_attempts: int = MAX_PAYMENT_ATTEMPTS
    next_attempt_number: int | None = None
    retry_status: Literal[
        "succeeded",
        "retry_available",
        "exhausted",
        "manual_reconciliation_required",
        "blocked",
    ]
    refund_status: str
    execution_result: PaymentExecutionResult | None = None
    requires_manual_reconciliation: bool = False
    failure_reason: str | None = None
    message: str


def _has_unknown_attempt_outcome(
    db: Session,
    refund_id: int,
    attempt_statuses: list[str],
) -> bool:
    for status in attempt_statuses:
        normalized = status.strip().lower()
        if normalized not in _DEFINITE_FAILURE_STATUSES and normalized not in _SUCCEEDED_STATUSES:
            return True

    audit_logs = get_audit_logs_by_refund_id(db, refund_id, limit=1000)
    return any(log.event_type == EVENT_PAYMENT_EXECUTION_ERROR for log in audit_logs)


def _route_to_manual_reconciliation(
    db: Session,
    refund_id: int,
    current_status: str,
    authorizer: ReviewerAuthorizer,
    reason: str,
) -> str:
    if current_status in {"failed", "approved", "executing"}:
        transition = transition_refund_status(
            db,
            refund_id=refund_id,
            target_status="manual_reconciliation",
            authorizer=authorizer,
            reason=reason,
        )
        return transition.new_status
    return current_status


def process_refund_with_retry(
    db: Session,
    refund_id: int,
    authorizer: ReviewerAuthorizer | None = None,
    gateway: PaymentGateway | None = None,
    actor_id: str | None = None,
) -> RetryManagementResult:
    """Evaluate retry eligibility and execute at most one authorized payment attempt.

    Transaction & rollback ownership:
    - Each underlying service (`verify_authorized_approval`, `check_execution_idempotency`,
      `execute_refund_payment`, `transition_refund_status`, `record_audit_event`) commits its
      step atomically; `rollback()` cannot undo steps that already committed earlier.
    - Concurrency is protected via `SELECT ... FOR UPDATE` row locking on `RefundRequest`,
      atomic transition to `executing`, DB `uq_refund_attempt_number`, and passing
      `expected_attempt_number` into `execute_refund_payment()`.
    - Database `SQLAlchemyError` exceptions trigger `db.rollback()` and are re-raised.
    """

    if refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")

    if actor_id is not None:
        _validate_human_reviewer_identity(actor_id)

    if authorizer is None:
        raise PermissionError(
            "Backend reviewer authorization callback is required before retry processing"
        )

    try:
        refund = (
            db.query(RefundRequest)
            .filter(RefundRequest.refund_id == refund_id)
            .with_for_update()
            .first()
        )
        if refund is None:
            raise ValueError(f"Refund request with id {refund_id} does not exist")

        db.commit()

        approval_check = verify_authorized_approval(
            db,
            refund_id=refund_id,
            authorizer=authorizer,
        )
        if not approval_check.is_authorized:
            record_audit_event(
                db,
                event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                description=(
                    f"Blocked retry processing for refund {refund_id}: {approval_check.reason}"
                ),
                refund_id=refund_id,
            )
            raise PermissionError(
                f"Cannot retry refund {refund_id}: {approval_check.reason}"
            )

        refund = (
            db.query(RefundRequest)
            .filter(RefundRequest.refund_id == refund_id)
            .with_for_update()
            .first()
        )
        assert refund is not None
        current_status = refund.refund_status.strip().lower()
        attempts = get_payment_attempts_by_refund_id(db, refund_id)
        attempts_used = len(attempts)
        attempt_statuses = [a.attempt_status.strip().lower() for a in attempts]
        db.commit()

        # 1. Block retry if refund or any attempt has already succeeded.
        if current_status in _TERMINAL_SUCCEEDED_REFUND_STATUSES or any(
            s in _SUCCEEDED_STATUSES for s in attempt_statuses
        ):
            record_audit_event(
                db,
                event_type=EVENT_IDEMPOTENCY_CONFLICT,
                description=(
                    f"Blocked retry for refund {refund_id}: payment already succeeded"
                ),
                refund_id=refund_id,
            )
            return RetryManagementResult(
                refund_id=refund_id,
                attempts_used=attempts_used,
                maximum_attempts=MAX_PAYMENT_ATTEMPTS,
                next_attempt_number=None,
                retry_status="blocked",
                refund_status=current_status,
                execution_result=None,
                requires_manual_reconciliation=False,
                failure_reason="Payment already succeeded",
                message=f"Refund {refund_id} has already succeeded; no retry permitted",
            )

        # 2. Block concurrent retry while another worker is currently executing.
        if current_status == "executing":
            record_audit_event(
                db,
                event_type=EVENT_IDEMPOTENCY_CONFLICT,
                description=(
                    f"Blocked concurrent retry while refund {refund_id} is executing"
                ),
                refund_id=refund_id,
            )
            return RetryManagementResult(
                refund_id=refund_id,
                attempts_used=attempts_used,
                maximum_attempts=MAX_PAYMENT_ATTEMPTS,
                next_attempt_number=None,
                retry_status="blocked",
                refund_status=current_status,
                execution_result=None,
                requires_manual_reconciliation=False,
                failure_reason="Refund is currently executing",
                message=f"Refund {refund_id} is currently executing; concurrent retry blocked",
            )

        # 3. Already routed to manual reconciliation or finance escalation.
        if current_status in _RECONCILIATION_STATUSES:
            return RetryManagementResult(
                refund_id=refund_id,
                attempts_used=attempts_used,
                maximum_attempts=MAX_PAYMENT_ATTEMPTS,
                next_attempt_number=None,
                retry_status="manual_reconciliation_required",
                refund_status=current_status,
                execution_result=None,
                requires_manual_reconciliation=True,
                failure_reason=f"Refund is in '{current_status}' status",
                message=f"Refund {refund_id} requires manual reconciliation and cannot be retried",
            )

        # 4. Unknown / unresolved outcomes must NOT be retried automatically.
        if attempts_used > 0 and _has_unknown_attempt_outcome(db, refund_id, attempt_statuses):
            final_status = _route_to_manual_reconciliation(
                db,
                refund_id=refund_id,
                current_status=current_status,
                authorizer=authorizer,
                reason="Unknown or unresolved payment outcome; automatic retry prohibited",
            )
            record_audit_event(
                db,
                event_type=EVENT_UNKNOWN_PAYMENT_OUTCOME,
                description=(
                    f"Blocked retry for refund {refund_id}: unknown or unresolved prior outcome"
                ),
                refund_id=refund_id,
            )
            record_audit_event(
                db,
                event_type=EVENT_MANUAL_RECONCILIATION_REQUIRED,
                description=(
                    f"Refund {refund_id} routed to manual reconciliation due to unknown outcome"
                ),
                refund_id=refund_id,
            )
            return RetryManagementResult(
                refund_id=refund_id,
                attempts_used=attempts_used,
                maximum_attempts=MAX_PAYMENT_ATTEMPTS,
                next_attempt_number=None,
                retry_status="manual_reconciliation_required",
                refund_status=final_status,
                execution_result=None,
                requires_manual_reconciliation=True,
                failure_reason="Unknown or unresolved payment outcome; manual reconciliation required",
                message=f"Refund {refund_id} has an unknown payment outcome and requires manual reconciliation",
            )

        # 5. Validate refund status permits execution/retry.
        if current_status not in {"approved", "failed"}:
            record_audit_event(
                db,
                event_type=EVENT_INVALID_STATUS_TRANSITION,
                description=(
                    f"Blocked retry for refund {refund_id} in status '{current_status}'"
                ),
                refund_id=refund_id,
            )
            raise ValueError(
                f"Refund {refund_id} in status '{current_status}' is not eligible for payment retry"
            )

        # 6. Enforce maximum 3 total attempts.
        if attempts_used >= MAX_PAYMENT_ATTEMPTS:
            final_status = _route_to_manual_reconciliation(
                db,
                refund_id=refund_id,
                current_status=current_status,
                authorizer=authorizer,
                reason="Maximum 3 payment attempts exhausted",
            )
            record_audit_event(
                db,
                event_type=EVENT_RETRY_EXHAUSTED,
                description=(
                    f"Retry exhausted for refund {refund_id} after {attempts_used} attempts"
                ),
                refund_id=refund_id,
            )
            record_audit_event(
                db,
                event_type=EVENT_MANUAL_RECONCILIATION_REQUIRED,
                description=(
                    f"Refund {refund_id} requires manual reconciliation after {attempts_used} failed attempts"
                ),
                refund_id=refund_id,
            )
            return RetryManagementResult(
                refund_id=refund_id,
                attempts_used=attempts_used,
                maximum_attempts=MAX_PAYMENT_ATTEMPTS,
                next_attempt_number=None,
                retry_status="exhausted",
                refund_status=final_status,
                execution_result=None,
                requires_manual_reconciliation=True,
                failure_reason="Maximum 3 payment attempts exhausted",
                message=f"Refund {refund_id} has exhausted all {MAX_PAYMENT_ATTEMPTS} payment attempts; manual reconciliation required",
            )

        # 7. Verify execution idempotency before allocating the next attempt.
        idem = check_execution_idempotency(
            db,
            refund_id=refund_id,
            authorizer=authorizer,
        )
        if not idem.can_execute or idem.next_attempt_number is None:
            return RetryManagementResult(
                refund_id=refund_id,
                attempts_used=attempts_used,
                maximum_attempts=MAX_PAYMENT_ATTEMPTS,
                next_attempt_number=None,
                retry_status="blocked",
                refund_status=idem.refund_status,
                execution_result=None,
                requires_manual_reconciliation=False,
                failure_reason=idem.reason,
                message=idem.reason,
            )

        expected_attempt = idem.next_attempt_number
        if attempts_used > 0:
            record_audit_event(
                db,
                event_type=EVENT_RETRY_ELIGIBLE,
                description=(
                    f"Retry approved for refund {refund_id}: executing attempt {expected_attempt} of {MAX_PAYMENT_ATTEMPTS}"
                ),
                refund_id=refund_id,
            )

        # 8. Execute exactly one attempt via existing execute_refund_payment().
        try:
            exec_res = execute_refund_payment(
                db,
                refund_id=refund_id,
                authorizer=authorizer,
                gateway=gateway,
                actor_id=actor_id,
                expected_attempt_number=expected_attempt,
            )
        except MissingPaymentCurrencyError as exc:
            final_status = _route_to_manual_reconciliation(
                db,
                refund_id=refund_id,
                current_status=current_status,
                authorizer=authorizer,
                reason="Live PaymentTransaction missing stored currency; manual resolution required",
            )
            record_audit_event(
                db,
                event_type=EVENT_MANUAL_RECONCILIATION_REQUIRED,
                description=(
                    f"Refund {refund_id} routed to manual reconciliation: live PaymentTransaction lacks stored currency"
                ),
                refund_id=refund_id,
            )
            return RetryManagementResult(
                refund_id=refund_id,
                attempts_used=attempts_used,
                maximum_attempts=MAX_PAYMENT_ATTEMPTS,
                next_attempt_number=None,
                retry_status="manual_reconciliation_required",
                refund_status=final_status,
                execution_result=None,
                requires_manual_reconciliation=True,
                failure_reason=str(exc),
                message=str(exc),
            )

        if exec_res.execution_status == "succeeded":
            return RetryManagementResult(
                refund_id=refund_id,
                attempts_used=exec_res.attempt_number or expected_attempt,
                maximum_attempts=MAX_PAYMENT_ATTEMPTS,
                next_attempt_number=None,
                retry_status="succeeded",
                refund_status=exec_res.refund_status,
                execution_result=exec_res,
                requires_manual_reconciliation=False,
                failure_reason=None,
                message=exec_res.message,
            )

        if exec_res.execution_status == "blocked":
            return RetryManagementResult(
                refund_id=refund_id,
                attempts_used=attempts_used,
                maximum_attempts=MAX_PAYMENT_ATTEMPTS,
                next_attempt_number=None,
                retry_status="blocked",
                refund_status=exec_res.refund_status,
                execution_result=exec_res,
                requires_manual_reconciliation=False,
                failure_reason=exec_res.failure_reason,
                message=exec_res.message,
            )

        if exec_res.execution_status == "error":
            final_status = _route_to_manual_reconciliation(
                db,
                refund_id=refund_id,
                current_status=exec_res.refund_status,
                authorizer=authorizer,
                reason="Gateway exception or ambiguous outcome; manual reconciliation required",
            )
            record_audit_event(
                db,
                event_type=EVENT_UNKNOWN_PAYMENT_OUTCOME,
                description=(
                    f"Attempt {exec_res.attempt_number or expected_attempt} for refund {refund_id} "
                    "produced an unknown payment outcome"
                ),
                refund_id=refund_id,
            )
            record_audit_event(
                db,
                event_type=EVENT_MANUAL_RECONCILIATION_REQUIRED,
                description=(
                    f"Refund {refund_id} routed to manual reconciliation after unknown outcome"
                ),
                refund_id=refund_id,
            )
            return RetryManagementResult(
                refund_id=refund_id,
                attempts_used=exec_res.attempt_number or expected_attempt,
                maximum_attempts=MAX_PAYMENT_ATTEMPTS,
                next_attempt_number=None,
                retry_status="manual_reconciliation_required",
                refund_status=final_status,
                execution_result=exec_res,
                requires_manual_reconciliation=True,
                failure_reason=exec_res.failure_reason,
                message=(
                    f"Attempt {exec_res.attempt_number or expected_attempt} produced an unknown outcome; "
                    "automatic retry prohibited and routed to manual reconciliation"
                ),
            )

        # Definite failure path.
        new_attempts_used = exec_res.attempt_number or expected_attempt
        if new_attempts_used >= MAX_PAYMENT_ATTEMPTS:
            final_status = _route_to_manual_reconciliation(
                db,
                refund_id=refund_id,
                current_status=exec_res.refund_status,
                authorizer=authorizer,
                reason="Third and final payment attempt failed",
            )
            record_audit_event(
                db,
                event_type=EVENT_RETRY_EXHAUSTED,
                description=(
                    f"Retry exhausted for refund {refund_id} after attempt {new_attempts_used}"
                ),
                refund_id=refund_id,
            )
            record_audit_event(
                db,
                event_type=EVENT_MANUAL_RECONCILIATION_REQUIRED,
                description=(
                    f"Refund {refund_id} requires manual reconciliation after 3 failed attempts"
                ),
                refund_id=refund_id,
            )
            return RetryManagementResult(
                refund_id=refund_id,
                attempts_used=new_attempts_used,
                maximum_attempts=MAX_PAYMENT_ATTEMPTS,
                next_attempt_number=None,
                retry_status="exhausted",
                refund_status=final_status,
                execution_result=exec_res,
                requires_manual_reconciliation=True,
                failure_reason=exec_res.failure_reason,
                message=(
                    f"Attempt {new_attempts_used} failed; maximum {MAX_PAYMENT_ATTEMPTS} attempts exhausted "
                    "and manual reconciliation is required"
                ),
            )

        record_audit_event(
            db,
            event_type=EVENT_RETRY_ELIGIBLE,
            description=(
                f"Attempt {new_attempts_used} failed definitely for refund {refund_id}; "
                f"attempt {new_attempts_used + 1} is permitted"
            ),
            refund_id=refund_id,
        )
        return RetryManagementResult(
            refund_id=refund_id,
            attempts_used=new_attempts_used,
            maximum_attempts=MAX_PAYMENT_ATTEMPTS,
            next_attempt_number=new_attempts_used + 1,
            retry_status="retry_available",
            refund_status=exec_res.refund_status,
            execution_result=exec_res,
            requires_manual_reconciliation=False,
            failure_reason=exec_res.failure_reason,
            message=(
                f"Attempt {new_attempts_used} definitely failed; attempt {new_attempts_used + 1} "
                f"of {MAX_PAYMENT_ATTEMPTS} is permitted"
            ),
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database error during retry management for refund %s", refund_id)
        raise
