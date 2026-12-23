from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.approval import (
    ReviewerAuthorizer,
    _validate_human_reviewer_identity,
)
from src.schemas.refund import RefundRequestCreate
from src.services.approval_service import (
    submit_for_human_review,
)
from src.services.audit_service import (
    EVENT_APPROVAL_AUTHORIZATION_FAILED,
    EVENT_REFUND_INELIGIBLE,
    record_audit_event,
)
from src.services.idempotency_service import (
    DuplicateRefundError,
    IdempotencyConflictError,
    create_refund_idempotently,
)
from src.services.payment_verification import verify_order_and_payment
from src.services.refund_eligibility import evaluate_refund_eligibility
from src.services.refund_status import transition_refund_status
from src.utils.logger import get_logger

logger = get_logger(__name__)

EVENT_ROUTED_TO_REJECTION = "REFUND_ROUTED_TO_REJECTION"
EVENT_ROUTED_TO_MANUAL_REVIEW = "REFUND_ROUTED_TO_MANUAL_REVIEW"

ProcessingStatus = Literal[
    "pending_approval",
    "manual_review_required",
    "rejected",
    "duplicate_blocked",
    "idempotency_conflict",
    "idempotent_replay",
]
VerificationStatus = Literal["verified", "failed"]


class RefundProcessingResult(BaseModel):
    """Structured result returned by the refund processing orchestration service."""

    refund_id: int | None = None
    approval_id: int | None = None
    processing_status: ProcessingStatus
    refund_status: str | None = None
    eligibility_status: str
    verification_status: VerificationStatus
    requires_human_review: bool
    is_duplicate: bool = False
    is_idempotent_replay: bool = False
    failure_codes: list[str] = Field(default_factory=list)
    message: str


def _validate_reviewer_routing_inputs(
    db: Session,
    assigned_reviewer_id: str,
    reviewer_authorizer: ReviewerAuthorizer | None,
    require_reviewer_authorization: bool,
) -> str:
    """Validate assigned reviewer identity and fail closed if authorization is required."""

    normalized_reviewer = _validate_human_reviewer_identity(assigned_reviewer_id)

    if require_reviewer_authorization:
        if reviewer_authorizer is None or not reviewer_authorizer(normalized_reviewer):
            record_audit_event(
                db,
                event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                description=(
                    f"Missing or failed reviewer authorization for '{normalized_reviewer}' "
                    "during refund processing"
                ),
                refund_id=None,
            )
            raise PermissionError(
                f"Reviewer '{normalized_reviewer}' authorization failed or authorizer was not provided"
            )
    elif reviewer_authorizer is not None and not reviewer_authorizer(normalized_reviewer):
        record_audit_event(
            db,
            event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
            description=(
                f"Assigned reviewer '{normalized_reviewer}' failed authorization check"
            ),
            refund_id=None,
        )
        raise PermissionError(
            f"Reviewer '{normalized_reviewer}' is not authorized to review refunds"
        )

    return normalized_reviewer


def process_refund_request(
    db: Session,
    refund_data: RefundRequestCreate,
    customer_id: int | None = None,
    assigned_reviewer_id: str = "human_review_queue",
    reviewer_authorizer: ReviewerAuthorizer | None = None,
    require_reviewer_authorization: bool = False,
    policy_compliant: bool | None = None,
    policy_reason: str | None = None,
) -> RefundProcessingResult:
    """Orchestrate refund validation, verification, idempotency, eligibility, and human-review routing.

    Never auto-approves or auto-executes refunds.
    """

    normalized_reviewer = _validate_reviewer_routing_inputs(
        db=db,
        assigned_reviewer_id=assigned_reviewer_id,
        reviewer_authorizer=reviewer_authorizer,
        require_reviewer_authorization=require_reviewer_authorization,
    )

    try:
        # 1. Verify order and payment before creating any refund record.
        verification = verify_order_and_payment(
            db,
            order_id=refund_data.order_id,
            transaction_id=refund_data.transaction_id,
            customer_id=customer_id,
            refund_amount=refund_data.refund_amount,
        )
        if not verification.is_verified:
            code = verification.failure_code or "VERIFICATION_FAILED"
            record_audit_event(
                db,
                event_type=EVENT_REFUND_INELIGIBLE,
                description=(
                    f"Refund processing rejected at verification for order {refund_data.order_id}, "
                    f"transaction {refund_data.transaction_id}: {code}"
                ),
                refund_id=None,
            )
            logger.info(
                "Refund processing failed verification (%s) for order %s, transaction %s",
                code,
                refund_data.order_id,
                refund_data.transaction_id,
            )
            return RefundProcessingResult(
                refund_id=None,
                approval_id=None,
                processing_status="rejected",
                refund_status=None,
                eligibility_status="ineligible",
                verification_status="failed",
                requires_human_review=False,
                failure_codes=[code],
                message=verification.message,
            )

        # 2. Enforce idempotency and duplicate refund protection.
        try:
            idempotent_result = create_refund_idempotently(
                db,
                refund_data=refund_data,
                customer_id=customer_id,
            )
        except IdempotencyConflictError as exc:
            return RefundProcessingResult(
                refund_id=None,
                approval_id=None,
                processing_status="idempotency_conflict",
                refund_status=None,
                eligibility_status="ineligible",
                verification_status="verified",
                requires_human_review=False,
                is_duplicate=True,
                failure_codes=["IDEMPOTENCY_CONFLICT"],
                message=str(exc),
            )
        except DuplicateRefundError as exc:
            return RefundProcessingResult(
                refund_id=None,
                approval_id=None,
                processing_status="duplicate_blocked",
                refund_status=None,
                eligibility_status="ineligible",
                verification_status="verified",
                requires_human_review=False,
                is_duplicate=True,
                failure_codes=["DUPLICATE_REFUND_EXISTS"],
                message=str(exc),
            )

        refund = idempotent_result.refund
        if idempotent_result.is_idempotent_replay:
            needs_review = refund.refund_status.strip().lower() in {
                "pending",
                "under_review",
                "pending_approval",
                "awaiting_evidence",
            }
            return RefundProcessingResult(
                refund_id=refund.refund_id,
                approval_id=None,
                processing_status="idempotent_replay",
                refund_status=refund.refund_status,
                eligibility_status="existing_request",
                verification_status="verified",
                requires_human_review=needs_review,
                is_duplicate=True,
                is_idempotent_replay=True,
                failure_codes=[],
                message=idempotent_result.message,
            )

        # 3. Evaluate eligibility (recommendation only, never approval).
        eligibility = evaluate_refund_eligibility(
            db,
            order_id=refund_data.order_id,
            transaction_id=refund_data.transaction_id,
            refund_amount=refund_data.refund_amount,
            customer_id=customer_id,
            refund_id=refund.refund_id,
            policy_compliant=policy_compliant,
            policy_reason=policy_reason,
        )

        # 4. Route based on eligibility outcome.
        if eligibility.eligibility_status == "ineligible":
            transition = transition_refund_status(
                db,
                refund_id=refund.refund_id,
                target_status="rejected",
                reason=eligibility.reason,
            )
            record_audit_event(
                db,
                event_type=EVENT_ROUTED_TO_REJECTION,
                description=(
                    f"Refund {refund.refund_id} routed to rejection: {eligibility.reason}"
                ),
                refund_id=refund.refund_id,
            )
            return RefundProcessingResult(
                refund_id=refund.refund_id,
                approval_id=None,
                processing_status="rejected",
                refund_status=transition.new_status,
                eligibility_status=eligibility.eligibility_status,
                verification_status="verified",
                requires_human_review=False,
                failure_codes=eligibility.failure_codes,
                message=eligibility.reason,
            )

        if eligibility.eligibility_status == "manual_review_required":
            approval = submit_for_human_review(
                db,
                refund_id=refund.refund_id,
                reviewer_id=normalized_reviewer,
                comments="Policy evaluation unavailable; routed for manual human review",
            )
            record_audit_event(
                db,
                event_type=EVENT_ROUTED_TO_MANUAL_REVIEW,
                description=(
                    f"Refund {refund.refund_id} routed to manual human review "
                    f"(approval_id={approval.approval_id})"
                ),
                refund_id=refund.refund_id,
            )
            return RefundProcessingResult(
                refund_id=refund.refund_id,
                approval_id=approval.approval_id,
                processing_status="manual_review_required",
                refund_status="pending_approval",
                eligibility_status=eligibility.eligibility_status,
                verification_status="verified",
                requires_human_review=True,
                failure_codes=eligibility.failure_codes,
                message=eligibility.reason,
            )

        # Eligible -> mandatory human review (never auto-approved or executed).
        approval = submit_for_human_review(
            db,
            refund_id=refund.refund_id,
            reviewer_id=normalized_reviewer,
            comments="Eligible per verification and policy evaluation; awaiting human approval",
        )
        logger.info(
            "Refund %s processed and routed for human approval (approval_id=%s)",
            refund.refund_id,
            approval.approval_id,
        )
        return RefundProcessingResult(
            refund_id=refund.refund_id,
            approval_id=approval.approval_id,
            processing_status="pending_approval",
            refund_status="pending_approval",
            eligibility_status=eligibility.eligibility_status,
            verification_status="verified",
            requires_human_review=True,
            failure_codes=[],
            message="Refund request verified, eligible, and routed for authorized human approval",
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception(
            "Database error orchestrating refund processing for order %s, transaction %s",
            refund_data.order_id,
            refund_data.transaction_id,
        )
        raise
