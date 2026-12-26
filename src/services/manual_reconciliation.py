from datetime import datetime
import os
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.approval import (
    ReviewerAuthorizer,
    _validate_human_reviewer_identity,
)
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.order import get_order_by_id
from src.database.crud.payment import get_payment_by_id
from src.database.crud.payment_attempt import (
    MAX_PAYMENT_ATTEMPTS,
    get_payment_attempts_by_refund_id,
    update_payment_attempt_status,
)
from src.database.models import PaymentAttempt, ReconciliationCase, RefundRequest
from src.schemas.audit import AuditLogResponse
from src.schemas.payment_attempt import PaymentAttemptResponse
from src.services.alerting import alert_manager
from src.services.approval_service import verify_authorized_approval
from src.services.audit_service import record_audit_event
from src.services.idempotency_service import check_execution_idempotency
from src.services.payment_gateway import (
    EVENT_PAYMENT_EXECUTION_SUCCEEDED,
    HTTPPaymentGateway,
    MockPaymentGateway,
    PaymentGateway,
    PaymentGatewayLookupRequest,
    RazorpayPaymentGateway,
)
from src.services.refund_status import transition_refund_status
from src.utils.logger import get_logger
from src.utils.metrics import metrics_registry

if TYPE_CHECKING:
    from src.services.notification_service import NotificationProvider

logger = get_logger(__name__)

ReconciliationReason = Literal[
    "UNKNOWN_PAYMENT_OUTCOME",
    "GATEWAY_TIMEOUT",
    "PAYMENT_ATTEMPTS_EXHAUSTED",
    "AMBIGUOUS_GATEWAY_RESPONSE",
    "OTHER_REQUIRES_REVIEW",
]
ALLOWED_RECONCILIATION_REASONS = frozenset(
    {
        "UNKNOWN_PAYMENT_OUTCOME",
        "GATEWAY_TIMEOUT",
        "PAYMENT_ATTEMPTS_EXHAUSTED",
        "AMBIGUOUS_GATEWAY_RESPONSE",
        "OTHER_REQUIRES_REVIEW",
    }
)

ReconciliationDecisionType = Literal[
    "payment_succeeded",
    "payment_failed",
    "unknown_escalate",
    "reject_reconciliation",
]
ALLOWED_RECONCILIATION_DECISIONS = frozenset(
    {
        "payment_succeeded",
        "payment_failed",
        "unknown_escalate",
        "reject_reconciliation",
    }
)
ALLOWED_VERIFIED_OUTCOMES = frozenset(
    {"payment_succeeded", "payment_failed", "unknown"}
)
_CLOSED_CASE_STATUSES = frozenset({"resolved", "rejected"})

EVENT_RECONCILIATION_CASE_CREATED = "RECONCILIATION_CASE_CREATED"
EVENT_RECONCILIATION_CASE_ASSIGNED = "RECONCILIATION_CASE_ASSIGNED"
EVENT_RECONCILIATION_NOTE_ADDED = "RECONCILIATION_NOTE_ADDED"
EVENT_GATEWAY_OUTCOME_VERIFIED = "GATEWAY_OUTCOME_VERIFIED"
EVENT_FINANCE_ESCALATION_INITIATED = "FINANCE_ESCALATION_INITIATED"
EVENT_RECONCILIATION_APPROVED = "RECONCILIATION_APPROVED"
EVENT_RECONCILIATION_REJECTED = "RECONCILIATION_REJECTED"
EVENT_RECONCILIATION_CASE_RESOLVED = "RECONCILIATION_CASE_RESOLVED"
EVENT_RECONCILIATION_SERVICE_REENTRY = "RECONCILIATION_SERVICE_REENTRY"
EVENT_UNAUTHORIZED_RECONCILIATION_ATTEMPT = "UNAUTHORIZED_RECONCILIATION_ATTEMPT"


class ReconciliationDecision(BaseModel):
    """Structured finance reviewer decision for resolving or escalating a reconciliation case."""

    decision: ReconciliationDecisionType
    gateway_reference: str | None = Field(default=None, max_length=128)
    notes: str | None = Field(default=None, max_length=1000)


class ReconciliationCaseResult(BaseModel):
    """Structured representation of a manual reconciliation case and its payment context."""

    case_id: int
    refund_id: int
    order_id: int
    customer_id: int
    reason: str
    reconciliation_status: str
    refund_status: str
    assigned_reviewer_id: str | None = None
    gateway_reference: str | None = None
    investigation_notes: str | None = None
    verified_outcome: str | None = None
    resolution_decision: str | None = None
    resolved_by: str | None = None
    attempts_used: int = 0
    attempt_history: list[PaymentAttemptResponse] = Field(default_factory=list)
    retry_permitted: bool = False
    created_at: datetime
    updated_at: datetime
    is_new_case: bool = False
    message: str


class ReconciliationHistoryResult(BaseModel):
    """Complete reconciliation case, payment attempt, and audit history for a refund."""

    refund_id: int
    cases: list[ReconciliationCaseResult] = Field(default_factory=list)
    attempts: list[PaymentAttemptResponse] = Field(default_factory=list)
    audit_events: list[AuditLogResponse] = Field(default_factory=list)


def _append_note(existing: str | None, reviewer_id: str, note: str) -> str:
    cleaned = note.strip()
    if not cleaned:
        raise ValueError("Investigation note must not be empty")
    entry = f"[{reviewer_id}] {cleaned}"
    combined = f"{existing}\n{entry}" if existing else entry
    if len(combined) > 2000:
        raise ValueError("Combined investigation notes exceed 2000 characters")
    return combined


def _verify_finance_reviewer(
    db: Session,
    reviewer_id: str,
    authorizer: ReviewerAuthorizer | None,
    refund_id: int | None = None,
) -> str:
    try:
        normalized_reviewer = _validate_human_reviewer_identity(reviewer_id)
    except (PermissionError, ValueError) as exc:
        record_audit_event(
            db,
            event_type=EVENT_UNAUTHORIZED_RECONCILIATION_ATTEMPT,
            description=f"Rejected reconciliation actor identity: {exc}",
            refund_id=refund_id,
        )
        raise

    if authorizer is None or not authorizer(normalized_reviewer):
        record_audit_event(
            db,
            event_type=EVENT_UNAUTHORIZED_RECONCILIATION_ATTEMPT,
            description=(
                f"Unauthorized reconciliation attempt by reviewer '{normalized_reviewer}'"
            ),
            refund_id=refund_id,
        )
        raise PermissionError(
            f"Finance reviewer '{normalized_reviewer}' is not authorized for reconciliation actions"
        )
    return normalized_reviewer


def _extract_gateway_reference_from_audit(db: Session, refund_id: int) -> str | None:
    logs = get_audit_logs_by_refund_id(db, refund_id, limit=1000)
    marker = "gateway_reference="
    for log in reversed(logs):
        if log.event_type == EVENT_PAYMENT_EXECUTION_SUCCEEDED and marker in log.description:
            raw = log.description.split(marker, maxsplit=1)[1]
            return raw.rstrip(")").strip()[:128]
    return None


def _build_case_result(
    db: Session,
    case: ReconciliationCase,
    refund_status: str,
    message: str,
    is_new_case: bool = False,
    retry_permitted: bool = False,
) -> ReconciliationCaseResult:
    attempts = get_payment_attempts_by_refund_id(db, case.refund_id)
    return ReconciliationCaseResult(
        case_id=case.case_id,
        refund_id=case.refund_id,
        order_id=case.order_id,
        customer_id=case.customer_id,
        reason=case.reconciliation_reason,
        reconciliation_status=case.reconciliation_status,
        refund_status=refund_status,
        assigned_reviewer_id=case.assigned_reviewer_id,
        gateway_reference=case.gateway_reference,
        investigation_notes=case.investigation_notes,
        verified_outcome=case.verified_outcome,
        resolution_decision=case.resolution_decision,
        resolved_by=case.resolved_by,
        attempts_used=len(attempts),
        attempt_history=[PaymentAttemptResponse.model_validate(a) for a in attempts],
        retry_permitted=retry_permitted,
        created_at=case.created_at,
        updated_at=case.updated_at,
        is_new_case=is_new_case,
        message=message,
    )


def create_or_get_reconciliation_case(
    db: Session,
    refund_id: int,
    reason: str,
    gateway_reference: str | None = None,
    actor_id: str | None = None,
) -> ReconciliationCaseResult:
    """Create a manual reconciliation case for a refund or return its existing active case."""

    if refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")

    normalized_reason = reason.strip().upper()
    if normalized_reason not in ALLOWED_RECONCILIATION_REASONS:
        allowed = ", ".join(sorted(ALLOWED_RECONCILIATION_REASONS))
        raise ValueError(
            f"Invalid reconciliation reason '{reason}'. Allowed: {allowed}"
        )

    if actor_id is not None:
        _validate_human_reviewer_identity(actor_id)

    try:
        refund = (
            db.query(RefundRequest)
            .filter(RefundRequest.refund_id == refund_id)
            .with_for_update()
            .first()
        )
        if refund is None:
            raise ValueError(f"Refund request with id {refund_id} does not exist")

        order = get_order_by_id(db, refund.order_id)
        if order is None:
            raise ValueError(f"Order {refund.order_id} for refund {refund_id} does not exist")

        existing_active = (
            db.query(ReconciliationCase)
            .filter(
                ReconciliationCase.refund_id == refund_id,
                ReconciliationCase.reconciliation_status.notin_(_CLOSED_CASE_STATUSES),
            )
            .first()
        )
        if existing_active is not None:
            db.commit()
            return _build_case_result(
                db,
                existing_active,
                refund_status=refund.refund_status,
                is_new_case=False,
                message=f"Existing active reconciliation case {existing_active.case_id} returned",
            )

        cleaned_ref = (
            gateway_reference.strip()[:128]
            if gateway_reference and gateway_reference.strip()
            else _extract_gateway_reference_from_audit(db, refund_id)
        )

        new_case = ReconciliationCase(
            refund_id=refund_id,
            order_id=order.order_id,
            customer_id=order.customer_id,
            reconciliation_reason=normalized_reason,
            reconciliation_status="open",
            gateway_reference=cleaned_ref,
        )
        db.add(new_case)
        db.commit()
        db.refresh(new_case)

        record_audit_event(
            db,
            event_type=EVENT_RECONCILIATION_CASE_CREATED,
            description=(
                f"Reconciliation case {new_case.case_id} created for refund {refund_id} "
                f"(reason={normalized_reason})"
            ),
            refund_id=refund_id,
        )
        logger.info(
            "Created reconciliation case %s for refund %s (%s)",
            new_case.case_id,
            refund_id,
            normalized_reason,
        )
        return _build_case_result(
            db,
            new_case,
            refund_status=refund.refund_status,
            is_new_case=True,
            message=f"Reconciliation case {new_case.case_id} created",
        )
    except IntegrityError:
        db.rollback()
        existing_active = (
            db.query(ReconciliationCase)
            .filter(
                ReconciliationCase.refund_id == refund_id,
                ReconciliationCase.reconciliation_status.notin_(_CLOSED_CASE_STATUSES),
            )
            .first()
        )
        refund = db.query(RefundRequest).filter(RefundRequest.refund_id == refund_id).first()
        if existing_active is not None and refund is not None:
            return _build_case_result(
                db,
                existing_active,
                refund_status=refund.refund_status,
                is_new_case=False,
                message=f"Concurrent creation resolved to existing active case {existing_active.case_id}",
            )
        raise
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database error creating reconciliation case for refund %s", refund_id)
        raise


def assign_reconciliation_case(
    db: Session,
    case_id: int,
    reviewer_id: str,
    authorizer: ReviewerAuthorizer | None = None,
) -> ReconciliationCaseResult:
    """Assign an open reconciliation case to an authorized human finance reviewer."""

    if case_id <= 0:
        raise ValueError("case_id must be a positive integer")

    try:
        case = (
            db.query(ReconciliationCase)
            .filter(ReconciliationCase.case_id == case_id)
            .with_for_update()
            .first()
        )
        if case is None:
            raise ValueError(f"Reconciliation case {case_id} does not exist")

        normalized_reviewer = _verify_finance_reviewer(
            db,
            reviewer_id=reviewer_id,
            authorizer=authorizer,
            refund_id=case.refund_id,
        )

        if case.reconciliation_status in _CLOSED_CASE_STATUSES:
            raise ValueError(
                f"Cannot assign closed reconciliation case {case_id} ('{case.reconciliation_status}')"
            )

        case.assigned_reviewer_id = normalized_reviewer
        if case.reconciliation_status == "open":
            case.reconciliation_status = "assigned"
        db.commit()
        db.refresh(case)

        refund = db.query(RefundRequest).filter(RefundRequest.refund_id == case.refund_id).first()
        record_audit_event(
            db,
            event_type=EVENT_RECONCILIATION_CASE_ASSIGNED,
            description=(
                f"Reconciliation case {case.case_id} assigned to finance reviewer '{normalized_reviewer}'"
            ),
            refund_id=case.refund_id,
        )
        return _build_case_result(
            db,
            case,
            refund_status=refund.refund_status if refund else "unknown",
            message=f"Reconciliation case {case.case_id} assigned to '{normalized_reviewer}'",
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database error assigning reconciliation case %s", case_id)
        raise


def add_investigation_note(
    db: Session,
    case_id: int,
    reviewer_id: str,
    note: str,
    authorizer: ReviewerAuthorizer | None = None,
) -> ReconciliationCaseResult:
    """Append an investigation note from an authorized finance reviewer."""

    if case_id <= 0:
        raise ValueError("case_id must be a positive integer")

    try:
        case = (
            db.query(ReconciliationCase)
            .filter(ReconciliationCase.case_id == case_id)
            .with_for_update()
            .first()
        )
        if case is None:
            raise ValueError(f"Reconciliation case {case_id} does not exist")

        normalized_reviewer = _verify_finance_reviewer(
            db,
            reviewer_id=reviewer_id,
            authorizer=authorizer,
            refund_id=case.refund_id,
        )

        if case.reconciliation_status in _CLOSED_CASE_STATUSES:
            raise ValueError(
                f"Cannot add investigation notes to closed reconciliation case {case_id}"
            )

        case.investigation_notes = _append_note(
            case.investigation_notes,
            reviewer_id=normalized_reviewer,
            note=note,
        )
        if case.reconciliation_status in {"open", "assigned"}:
            case.reconciliation_status = "investigating"
        db.commit()
        db.refresh(case)

        refund = db.query(RefundRequest).filter(RefundRequest.refund_id == case.refund_id).first()
        record_audit_event(
            db,
            event_type=EVENT_RECONCILIATION_NOTE_ADDED,
            description=(
                f"Investigation note added to reconciliation case {case.case_id} by '{normalized_reviewer}'"
            ),
            refund_id=case.refund_id,
        )
        return _build_case_result(
            db,
            case,
            refund_status=refund.refund_status if refund else "unknown",
            message=f"Investigation note added to reconciliation case {case.case_id}",
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database error adding note to reconciliation case %s", case_id)
        raise


def _verify_outcome_against_gateway(
    db: Session,
    *,
    case: ReconciliationCase,
    refund: RefundRequest,
    attempts: list[PaymentAttempt],
    claimed_outcome: Literal["payment_succeeded", "payment_failed", "reject_reconciliation"],
    supplied_gateway_reference: str | None,
    gateway: PaymentGateway | None,
    require_gateway_lookup: bool = False,
) -> str | None:
    """Verify claimed reconciliation outcome against authoritative gateway lookup."""
    refund_tx_id = getattr(refund, "transaction_id", None)
    payment_tx = (
        get_payment_by_id(db, refund_tx_id)
        if isinstance(refund_tx_id, int)
        else None
    )
    raw_tx_provider = getattr(payment_tx, "payment_provider", None) if payment_tx is not None else None
    tx_provider = raw_tx_provider.strip().lower() if isinstance(raw_tx_provider, str) else ""
    attempt_providers = {
        raw_p.strip().lower()
        for a in attempts
        for raw_p in (getattr(a, "provider_name", None),)
        if isinstance(raw_p, str) and raw_p.strip()
    }
    has_external_provider = bool(
        (tx_provider and tx_provider != "mock")
        or any(p != "mock" for p in attempt_providers)
    )
    env_app = (os.environ.get("APP_ENV") or "").strip().lower()
    env_gateway_provider = (os.environ.get("PAYMENT_GATEWAY_PROVIDER") or "").strip().lower()
    is_non_mock_env = bool(
        env_app == "production"
        or (env_gateway_provider and env_gateway_provider != "mock")
    )
    is_non_mock_gateway = gateway is not None and not isinstance(gateway, MockPaymentGateway)
    strict_lookup = bool(
        require_gateway_lookup
        or is_non_mock_gateway
        or has_external_provider
        or is_non_mock_env
    )

    candidate_ref = (
        supplied_gateway_reference.strip()[:128]
        if supplied_gateway_reference and supplied_gateway_reference.strip()
        else (
            case.gateway_reference
            or next((a.gateway_reference for a in reversed(attempts) if a.gateway_reference), None)
        )
    )

    if gateway is None:
        if strict_lookup:
            raise ValueError(
                "Payment gateway lookup is required before verifying reconciliation outcome"
            )
        return candidate_ref

    attempt_num = attempts[-1].attempt_number if attempts else 1
    raw_pid = getattr(payment_tx, "provider_payment_id", None) if payment_tx is not None else None
    provider_payment_id = raw_pid if isinstance(raw_pid, str) and raw_pid.strip() else None
    lookup_req = PaymentGatewayLookupRequest(
        refund_id=refund.refund_id,
        idempotency_key=f"vira-refund-{refund.refund_id}-att-{attempt_num}",
        gateway_reference=candidate_ref,
        provider_payment_id=provider_payment_id,
    )

    try:
        lookup_res = gateway.lookup_refund(lookup_req)
    except Exception as exc:
        record_audit_event(
            db,
            event_type=EVENT_GATEWAY_OUTCOME_VERIFIED,
            description=(
                f"Gateway lookup error on case {case.case_id} ({type(exc).__name__}); verification blocked"
            ),
            refund_id=refund.refund_id,
        )
        raise ValueError(
            f"Payment gateway lookup failed ({type(exc).__name__}); cannot verify outcome"
        ) from exc

    provider_status = (lookup_res.provider_status or "unknown").strip().lower()
    lookup_ref = (
        lookup_res.gateway_reference.strip()[:128]
        if lookup_res.gateway_reference and lookup_res.gateway_reference.strip()
        else None
    )
    is_mock_without_lookup_map = (
        isinstance(gateway, MockPaymentGateway)
        and not gateway.lookup_outcomes
        and not strict_lookup
    )
    is_unrecorded_mock = is_mock_without_lookup_map and (
        lookup_res.failure_reason == "No prior gateway invocation found for reconciliation lookup"
        or provider_status == "unknown"
    )

    record_audit_event(
        db,
        event_type=EVENT_GATEWAY_OUTCOME_VERIFIED,
        description=(
            f"Gateway lookup for case {case.case_id} returned provider_status='{provider_status}'"
            + (f" (gateway_reference={lookup_ref})" if lookup_ref else "")
        ),
        refund_id=refund.refund_id,
    )

    if claimed_outcome == "payment_succeeded":
        if provider_status in {"succeeded", "completed", "processed"}:
            if (
                lookup_ref
                and supplied_gateway_reference
                and supplied_gateway_reference.strip()
                and lookup_ref != supplied_gateway_reference.strip()
            ):
                raise ValueError(
                    "Supplied gateway_reference conflicts with authoritative payment gateway reference"
                )
            resolved_ref = lookup_ref or candidate_ref
            if not resolved_ref:
                raise ValueError(
                    "Cannot confirm payment_succeeded: payment gateway lookup did not return a gateway reference"
                )
            return resolved_ref
        if provider_status in {"failed", "declined"}:
            raise ValueError(
                "Cannot confirm payment_succeeded: payment gateway lookup reports refund failed"
            )
        if provider_status in {"pending", "created", "processing", "initiated"}:
            raise ValueError(
                "Cannot confirm payment_succeeded: payment gateway lookup reports refund is still pending"
            )
        if is_unrecorded_mock and candidate_ref:
            return candidate_ref
        raise ValueError(
            f"Cannot confirm payment_succeeded: payment gateway lookup returned '{provider_status}'"
        )

    if claimed_outcome == "payment_failed":
        if provider_status in {"succeeded", "completed", "processed"}:
            raise ValueError(
                "Cannot mark payment_failed: payment gateway lookup confirms refund succeeded"
            )
        if provider_status in {"pending", "created", "processing", "initiated"}:
            raise ValueError(
                "Cannot mark payment_failed: payment gateway lookup reports refund is still pending"
            )
        if provider_status in {"failed", "declined"}:
            return lookup_ref or candidate_ref
        if is_unrecorded_mock:
            return candidate_ref
        raise ValueError(
            f"Cannot mark payment_failed: payment gateway lookup returned '{provider_status}'"
        )

    # claimed_outcome == "reject_reconciliation"
    if provider_status in {"succeeded", "completed", "processed"}:
        raise ValueError(
            "Cannot reject reconciliation: payment gateway lookup confirms refund succeeded"
        )
    if provider_status in {"pending", "created", "processing", "initiated"}:
        raise ValueError(
            "Cannot reject reconciliation while payment gateway reports refund pending"
        )
    if provider_status in {"failed", "declined"}:
        return lookup_ref or candidate_ref
    if is_unrecorded_mock:
        return candidate_ref
    raise ValueError(
        f"Cannot reject reconciliation while payment gateway lookup returned '{provider_status}'"
    )


def record_verified_payment_outcome(
    db: Session,
    case_id: int,
    reviewer_id: str,
    verified_outcome: str,
    gateway_reference: str | None = None,
    notes: str | None = None,
    authorizer: ReviewerAuthorizer | None = None,
    gateway: PaymentGateway | None = None,
    require_gateway_lookup: bool = False,
) -> ReconciliationCaseResult:
    """Record a verified gateway/payment outcome on an active reconciliation case."""

    if case_id <= 0:
        raise ValueError("case_id must be a positive integer")

    normalized_outcome = verified_outcome.strip().lower()
    if normalized_outcome not in ALLOWED_VERIFIED_OUTCOMES:
        allowed = ", ".join(sorted(ALLOWED_VERIFIED_OUTCOMES))
        raise ValueError(
            f"Invalid verified outcome '{verified_outcome}'. Allowed: {allowed}"
        )

    try:
        case = (
            db.query(ReconciliationCase)
            .filter(ReconciliationCase.case_id == case_id)
            .with_for_update()
            .first()
        )
        if case is None:
            raise ValueError(f"Reconciliation case {case_id} does not exist")

        normalized_reviewer = _verify_finance_reviewer(
            db,
            reviewer_id=reviewer_id,
            authorizer=authorizer,
            refund_id=case.refund_id,
        )

        if case.reconciliation_status in _CLOSED_CASE_STATUSES:
            raise ValueError(
                f"Cannot modify closed reconciliation case {case_id}"
            )

        attempts = get_payment_attempts_by_refund_id(db, case.refund_id)

        if normalized_outcome == "payment_succeeded":
            if not attempts:
                raise ValueError(
                    f"Cannot verify payment_succeeded for refund {case.refund_id}: no payment attempts exist"
                )
            initial_ref = (
                gateway_reference.strip()[:128]
                if gateway_reference is not None and gateway_reference.strip()
                else case.gateway_reference
            )
            if not initial_ref and gateway is None and not require_gateway_lookup:
                raise ValueError(
                    "gateway_reference is required to verify payment_succeeded"
                )

        refund = db.query(RefundRequest).filter(RefundRequest.refund_id == case.refund_id).first()
        verified_ref: str | None = None
        if normalized_outcome in {"payment_succeeded", "payment_failed"}:
            if refund is None:
                raise ValueError(f"Refund {case.refund_id} does not exist")
            verified_ref = _verify_outcome_against_gateway(
                db,
                case=case,
                refund=refund,
                attempts=attempts,
                claimed_outcome=normalized_outcome,  # type: ignore[arg-type]
                supplied_gateway_reference=gateway_reference,
                gateway=gateway,
                require_gateway_lookup=require_gateway_lookup,
            )

        cleaned_ref = (
            verified_ref
            or (
                gateway_reference.strip()[:128]
                if gateway_reference is not None and gateway_reference.strip()
                else case.gateway_reference
            )
        )
        if normalized_outcome == "payment_succeeded":
            if not cleaned_ref:
                raise ValueError(
                    "gateway_reference is required to verify payment_succeeded"
                )

        case.verified_outcome = normalized_outcome
        if cleaned_ref:
            case.gateway_reference = cleaned_ref
        if notes is not None and notes.strip():
            case.investigation_notes = _append_note(
                case.investigation_notes,
                reviewer_id=normalized_reviewer,
                note=notes,
            )
        db.commit()
        db.refresh(case)

        refund = db.query(RefundRequest).filter(RefundRequest.refund_id == case.refund_id).first()
        record_audit_event(
            db,
            event_type=EVENT_GATEWAY_OUTCOME_VERIFIED,
            description=(
                f"Finance reviewer '{normalized_reviewer}' verified gateway outcome "
                f"'{normalized_outcome}' on case {case.case_id}"
            ),
            refund_id=case.refund_id,
        )
        return _build_case_result(
            db,
            case,
            refund_status=refund.refund_status if refund else "unknown",
            message=f"Verified outcome '{normalized_outcome}' recorded on case {case.case_id}",
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database error recording outcome on case %s", case_id)
        raise


def escalate_to_finance(
    db: Session,
    case_id: int,
    reviewer_id: str,
    escalation_reason: str,
    authorizer: ReviewerAuthorizer | None = None,
) -> ReconciliationCaseResult:
    """Escalate an unresolved reconciliation case to finance management."""

    if case_id <= 0:
        raise ValueError("case_id must be a positive integer")

    cleaned_reason = escalation_reason.strip()
    if not cleaned_reason:
        raise ValueError("Escalation reason must not be empty")

    try:
        case = (
            db.query(ReconciliationCase)
            .filter(ReconciliationCase.case_id == case_id)
            .with_for_update()
            .first()
        )
        if case is None:
            raise ValueError(f"Reconciliation case {case_id} does not exist")

        normalized_reviewer = _verify_finance_reviewer(
            db,
            reviewer_id=reviewer_id,
            authorizer=authorizer,
            refund_id=case.refund_id,
        )

        if case.reconciliation_status in _CLOSED_CASE_STATUSES:
            raise ValueError(
                f"Cannot escalate closed reconciliation case {case_id}"
            )

        refund = (
            db.query(RefundRequest)
            .filter(RefundRequest.refund_id == case.refund_id)
            .with_for_update()
            .first()
        )
        if refund is None:
            raise ValueError(f"Refund {case.refund_id} does not exist")

        was_escalated = (case.reconciliation_status or "").strip().lower() == "escalated"
        case.reconciliation_status = "escalated"
        case.investigation_notes = _append_note(
            case.investigation_notes,
            reviewer_id=normalized_reviewer,
            note=f"Escalated to finance management: {cleaned_reason}",
        )
        db.commit()
        db.refresh(case)

        current_refund_status = refund.refund_status.strip().lower()
        if current_refund_status in {"manual_reconciliation", "failed"}:
            transition = transition_refund_status(
                db,
                refund_id=case.refund_id,
                target_status="escalated_to_finance",
                authorizer=authorizer,
                reason=cleaned_reason,
            )
            final_refund_status = transition.new_status
        else:
            final_refund_status = current_refund_status

        record_audit_event(
            db,
            event_type=EVENT_FINANCE_ESCALATION_INITIATED,
            description=(
                f"Finance escalation initiated for case {case.case_id}, refund {case.refund_id} "
                f"by '{normalized_reviewer}'"
            ),
            refund_id=case.refund_id,
        )
        try:
            if not was_escalated:
                metrics_registry.record_reconciliation_event(
                    action="escalate",
                    status="escalated",
                    escalated=True,
                )
            alert_manager.emit_alert(
                alert_type="MANUAL_RECONCILIATION_ESCALATED",
                severity="critical",
                dedup_key=f"case:{case.case_id}",
                component="manual_reconciliation",
                summary="Reconciliation case escalated to finance management.",
                refund_id=case.refund_id,
                case_id=case.case_id,
            )
        except Exception:
            pass
        return _build_case_result(
            db,
            case,
            refund_status=final_refund_status,
            retry_permitted=False,
            message=f"Reconciliation case {case.case_id} escalated to finance management",
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database error escalating reconciliation case %s", case_id)
        raise


def resolve_reconciliation_case(
    db: Session,
    case_id: int,
    reviewer_id: str,
    decision: ReconciliationDecision | str,
    authorizer: ReviewerAuthorizer | None = None,
    approval_authorizer: ReviewerAuthorizer | None = None,
    gateway: PaymentGateway | None = None,
    require_gateway_lookup: bool = False,
) -> ReconciliationCaseResult:
    """Resolve or escalate a reconciliation case based on an authorized finance reviewer decision.

    Never executes payments or automatically triggers payment retries.
    """

    if case_id <= 0:
        raise ValueError("case_id must be a positive integer")

    if isinstance(decision, ReconciliationDecision):
        decision_obj = decision
    else:
        normalized_str = decision.strip().lower()
        if normalized_str not in ALLOWED_RECONCILIATION_DECISIONS:
            allowed = ", ".join(sorted(ALLOWED_RECONCILIATION_DECISIONS))
            raise ValueError(
                f"Invalid reconciliation decision '{decision}'. Allowed: {allowed}"
            )
        decision_obj = ReconciliationDecision(decision=normalized_str)  # type: ignore[arg-type]

    try:
        case = (
            db.query(ReconciliationCase)
            .filter(ReconciliationCase.case_id == case_id)
            .with_for_update()
            .first()
        )
        if case is None:
            raise ValueError(f"Reconciliation case {case_id} does not exist")

        normalized_reviewer = _verify_finance_reviewer(
            db,
            reviewer_id=reviewer_id,
            authorizer=authorizer,
            refund_id=case.refund_id,
        )

        if case.reconciliation_status in _CLOSED_CASE_STATUSES:
            raise ValueError(
                f"Reconciliation case {case_id} is already closed ('{case.reconciliation_status}')"
            )

        refund = (
            db.query(RefundRequest)
            .filter(RefundRequest.refund_id == case.refund_id)
            .with_for_update()
            .first()
        )
        if refund is None:
            raise ValueError(f"Refund {case.refund_id} does not exist")

        current_refund_status = refund.refund_status.strip().lower()
        attempts = get_payment_attempts_by_refund_id(db, case.refund_id)
        db.commit()

        effective_gateway_ref = (
            decision_obj.gateway_reference.strip()[:128]
            if decision_obj.gateway_reference and decision_obj.gateway_reference.strip()
            else case.gateway_reference
        )

        if decision_obj.decision == "payment_succeeded":
            verified_ref = _verify_outcome_against_gateway(
                db,
                case=case,
                refund=refund,
                attempts=attempts,
                claimed_outcome="payment_succeeded",
                supplied_gateway_reference=decision_obj.gateway_reference,
                gateway=gateway,
                require_gateway_lookup=require_gateway_lookup,
            )
            effective_gateway_ref = verified_ref or effective_gateway_ref
            if not attempts:
                raise ValueError(
                    f"Cannot resolve refund {case.refund_id} as payment_succeeded: no payment attempts exist"
                )
            if not effective_gateway_ref:
                raise ValueError(
                    "gateway_reference is required before resolving reconciliation as payment_succeeded"
                )
            if current_refund_status == "rejected":
                raise ValueError(
                    f"Cannot resolve already rejected refund {case.refund_id} as payment_succeeded"
                )

            unresolved_attempts = [
                a
                for a in attempts
                if a.attempt_status.strip().lower() in {"processing", "unknown"}
            ]
            if len(unresolved_attempts) > 1:
                raise ValueError(
                    f"Refund {case.refund_id} has {len(unresolved_attempts)} unresolved attempts; "
                    "cannot resolve multiple ambiguous attempts as succeeded"
                )

            effective_approval_authorizer = (
                approval_authorizer if approval_authorizer is not None else authorizer
            )
            approval_check = verify_authorized_approval(
                db,
                refund_id=case.refund_id,
                authorizer=effective_approval_authorizer,
            )
            if not approval_check.is_authorized:
                raise PermissionError(
                    f"Cannot confirm refund {case.refund_id} succeeded without valid human approval: {approval_check.reason}"
                )

            # Check execution idempotency before recording final settlement state.
            check_execution_idempotency(
                db,
                refund_id=case.refund_id,
                authorizer=effective_approval_authorizer,
            )

            if unresolved_attempts:
                update_payment_attempt_status(
                    db,
                    attempt_id=unresolved_attempts[0].attempt_id,
                    attempt_status="succeeded",
                )

            case.gateway_reference = effective_gateway_ref
            if decision_obj.notes and decision_obj.notes.strip():
                case.investigation_notes = _append_note(
                    case.investigation_notes,
                    reviewer_id=normalized_reviewer,
                    note=decision_obj.notes,
                )
            case.verified_outcome = "payment_succeeded"
            case.resolution_decision = "payment_succeeded"
            case.reconciliation_status = "resolved"
            case.resolved_by = normalized_reviewer
            db.commit()
            db.refresh(case)

            if current_refund_status == "failed":
                transition_refund_status(
                    db,
                    refund_id=case.refund_id,
                    target_status="manual_reconciliation",
                    authorizer=authorizer,
                    reason=f"Routing failed refund through reconciliation settlement (case {case.case_id})",
                )
                current_refund_status = "manual_reconciliation"

            if current_refund_status in {
                "manual_reconciliation",
                "escalated_to_finance",
                "resolved",
                "approved",
                "executing",
            }:
                transition = transition_refund_status(
                    db,
                    refund_id=case.refund_id,
                    target_status="completed",
                    authorizer=effective_approval_authorizer,
                    reason=f"Reconciliation confirmed payment succeeded (case {case.case_id})",
                )
                final_refund_status = transition.new_status
            elif current_refund_status in {"completed", "executed", "refunded"}:
                final_refund_status = current_refund_status
            else:
                raise ValueError(
                    f"Refund {case.refund_id} in status '{current_refund_status}' cannot be settled as completed"
                )

            record_audit_event(
                db,
                event_type=EVENT_GATEWAY_OUTCOME_VERIFIED,
                description=(
                    f"Reconciliation case {case.case_id} confirmed payment succeeded for refund {case.refund_id}"
                ),
                refund_id=case.refund_id,
            )
            record_audit_event(
                db,
                event_type=EVENT_RECONCILIATION_APPROVED,
                description=(
                    f"Reconciliation approved by '{normalized_reviewer}' on case {case.case_id}"
                ),
                refund_id=case.refund_id,
            )
            record_audit_event(
                db,
                event_type=EVENT_RECONCILIATION_CASE_RESOLVED,
                description=(
                    f"Reconciliation case {case.case_id} resolved (decision=payment_succeeded)"
                ),
                refund_id=case.refund_id,
            )
            return _build_case_result(
                db,
                case,
                refund_status=final_refund_status,
                retry_permitted=False,
                message=f"Reconciliation case {case.case_id} resolved: payment confirmed succeeded",
            )

        if decision_obj.decision == "payment_failed":
            verified_failed_ref = _verify_outcome_against_gateway(
                db,
                case=case,
                refund=refund,
                attempts=attempts,
                claimed_outcome="payment_failed",
                supplied_gateway_reference=decision_obj.gateway_reference,
                gateway=gateway,
                require_gateway_lookup=require_gateway_lookup,
            )
            effective_gateway_ref = verified_failed_ref or effective_gateway_ref
            if effective_gateway_ref:
                case.gateway_reference = effective_gateway_ref
            if decision_obj.notes and decision_obj.notes.strip():
                case.investigation_notes = _append_note(
                    case.investigation_notes,
                    reviewer_id=normalized_reviewer,
                    note=decision_obj.notes,
                )
            if attempts:
                latest_attempt = attempts[-1]
                if latest_attempt.attempt_status.strip().lower() in {"processing", "unknown"}:
                    update_payment_attempt_status(
                        db,
                        attempt_id=latest_attempt.attempt_id,
                        attempt_status="failed",
                        failure_reason="Verified failed during manual reconciliation",
                    )

            case.verified_outcome = "payment_failed"
            case.resolution_decision = "payment_failed"

            if len(attempts) >= MAX_PAYMENT_ATTEMPTS:
                case.reconciliation_status = "escalated"
                db.commit()
                db.refresh(case)

                if current_refund_status in {"manual_reconciliation", "failed"}:
                    transition = transition_refund_status(
                        db,
                        refund_id=case.refund_id,
                        target_status="escalated_to_finance",
                        authorizer=authorizer,
                        reason="Verified failure after exhausting all 3 payment attempts",
                    )
                    final_refund_status = transition.new_status
                else:
                    final_refund_status = current_refund_status

                record_audit_event(
                    db,
                    event_type=EVENT_GATEWAY_OUTCOME_VERIFIED,
                    description=(
                        f"Reconciliation case {case.case_id} confirmed payment failed; 3 attempts exhausted"
                    ),
                    refund_id=case.refund_id,
                )
                record_audit_event(
                    db,
                    event_type=EVENT_FINANCE_ESCALATION_INITIATED,
                    description=(
                        f"Case {case.case_id} retained in finance escalation after 3 exhausted attempts"
                    ),
                    refund_id=case.refund_id,
                )
                return _build_case_result(
                    db,
                    case,
                    refund_status=final_refund_status,
                    retry_permitted=False,
                    message=(
                        f"Verified payment failure on case {case.case_id}; all {MAX_PAYMENT_ATTEMPTS} "
                        "attempts exhausted and case escalated to finance"
                    ),
                )

            case.reconciliation_status = "resolved"
            case.resolved_by = normalized_reviewer
            db.commit()
            db.refresh(case)

            if current_refund_status in {"manual_reconciliation", "escalated_to_finance"}:
                transition = transition_refund_status(
                    db,
                    refund_id=case.refund_id,
                    target_status="failed",
                    authorizer=authorizer,
                    reason=f"Reconciliation verified payment failed; retry permitted ({len(attempts)}/{MAX_PAYMENT_ATTEMPTS} used)",
                )
                final_refund_status = transition.new_status
            else:
                final_refund_status = current_refund_status

            record_audit_event(
                db,
                event_type=EVENT_GATEWAY_OUTCOME_VERIFIED,
                description=(
                    f"Reconciliation case {case.case_id} confirmed payment failed "
                    f"({len(attempts)}/{MAX_PAYMENT_ATTEMPTS} attempts used)"
                ),
                refund_id=case.refund_id,
            )
            record_audit_event(
                db,
                event_type=EVENT_RECONCILIATION_APPROVED,
                description=(
                    f"Reconciliation approved return to authorized retry workflow for case {case.case_id}"
                ),
                refund_id=case.refund_id,
            )
            record_audit_event(
                db,
                event_type=EVENT_RECONCILIATION_CASE_RESOLVED,
                description=(
                    f"Reconciliation case {case.case_id} resolved (decision=payment_failed, retry_permitted=True)"
                ),
                refund_id=case.refund_id,
            )
            return _build_case_result(
                db,
                case,
                refund_status=final_refund_status,
                retry_permitted=True,
                message=(
                    f"Reconciliation case {case.case_id} resolved as definite failure; "
                    "authorized retry workflow permitted (no automatic retry executed)"
                ),
            )

        if decision_obj.decision == "unknown_escalate":
            if effective_gateway_ref:
                case.gateway_reference = effective_gateway_ref
            if decision_obj.notes and decision_obj.notes.strip():
                case.investigation_notes = _append_note(
                    case.investigation_notes,
                    reviewer_id=normalized_reviewer,
                    note=decision_obj.notes,
                )
            case.verified_outcome = "unknown"
            case.resolution_decision = "unknown_escalate"
            case.reconciliation_status = "escalated"
            db.commit()
            db.refresh(case)

            if current_refund_status in {"manual_reconciliation", "failed"}:
                transition = transition_refund_status(
                    db,
                    refund_id=case.refund_id,
                    target_status="escalated_to_finance",
                    authorizer=authorizer,
                    reason="Outcome remains unknown; escalated to finance management",
                )
                final_refund_status = transition.new_status
            else:
                final_refund_status = current_refund_status

            record_audit_event(
                db,
                event_type=EVENT_GATEWAY_OUTCOME_VERIFIED,
                description=(
                    f"Reconciliation case {case.case_id} outcome remains unknown; keeping open"
                ),
                refund_id=case.refund_id,
            )
            record_audit_event(
                db,
                event_type=EVENT_FINANCE_ESCALATION_INITIATED,
                description=(
                    f"Case {case.case_id} kept open and escalated to finance management by '{normalized_reviewer}'"
                ),
                refund_id=case.refund_id,
            )
            return _build_case_result(
                db,
                case,
                refund_status=final_refund_status,
                retry_permitted=False,
                message=(
                    f"Reconciliation case {case.case_id} remains open and escalated to finance "
                    "(outcome unknown; payment not retried)"
                ),
            )

        # decision_obj.decision == "reject_reconciliation"
        _verify_outcome_against_gateway(
            db,
            case=case,
            refund=refund,
            attempts=attempts,
            claimed_outcome="reject_reconciliation",
            supplied_gateway_reference=decision_obj.gateway_reference,
            gateway=gateway,
            require_gateway_lookup=require_gateway_lookup,
        )
        if any(
            a.attempt_status.strip().lower() in {"succeeded", "completed"}
            for a in attempts
        ):
            raise ValueError(
                f"Cannot reject reconciliation for refund {case.refund_id}: a payment attempt already succeeded"
            )
        if any(
            a.attempt_status.strip().lower() in {"processing", "unknown"}
            for a in attempts
        ):
            raise ValueError(
                f"Cannot reject reconciliation for refund {case.refund_id}: unresolved payment attempt outcome must be verified first"
            )
        if case.verified_outcome == "unknown" or (
            case.verified_outcome is None
            and case.reconciliation_reason
            in {
                "UNKNOWN_PAYMENT_OUTCOME",
                "GATEWAY_TIMEOUT",
                "AMBIGUOUS_GATEWAY_RESPONSE",
            }
        ):
            raise ValueError(
                f"Cannot reject reconciliation for refund {case.refund_id} while gateway outcome is unverified or unknown"
            )

        if effective_gateway_ref:
            case.gateway_reference = effective_gateway_ref
        if decision_obj.notes and decision_obj.notes.strip():
            case.investigation_notes = _append_note(
                case.investigation_notes,
                reviewer_id=normalized_reviewer,
                note=decision_obj.notes,
            )
        case.resolution_decision = "reject_reconciliation"
        case.reconciliation_status = "rejected"
        case.resolved_by = normalized_reviewer
        db.commit()
        db.refresh(case)

        final_refund_status = current_refund_status
        if current_refund_status == "manual_reconciliation":
            transition_refund_status(
                db,
                refund_id=case.refund_id,
                target_status="escalated_to_finance",
                authorizer=authorizer,
                reason="Reconciliation rejected; routing through finance escalation",
            )
            current_refund_status = "escalated_to_finance"

        if current_refund_status == "escalated_to_finance":
            transition = transition_refund_status(
                db,
                refund_id=case.refund_id,
                target_status="rejected",
                authorizer=authorizer,
                reason=f"Reconciliation rejected by '{normalized_reviewer}'",
            )
            final_refund_status = transition.new_status

        record_audit_event(
            db,
            event_type=EVENT_RECONCILIATION_REJECTED,
            description=(
                f"Reconciliation case {case.case_id} rejected by '{normalized_reviewer}'"
            ),
            refund_id=case.refund_id,
        )
        record_audit_event(
            db,
            event_type=EVENT_RECONCILIATION_CASE_RESOLVED,
            description=(
                f"Reconciliation case {case.case_id} closed (decision=reject_reconciliation)"
            ),
            refund_id=case.refund_id,
        )
        return _build_case_result(
            db,
            case,
            refund_status=final_refund_status,
            retry_permitted=False,
            message=f"Reconciliation case {case.case_id} rejected and closed",
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database error resolving reconciliation case %s", case_id)
        raise


def get_reconciliation_case_by_id(
    db: Session,
    case_id: int,
) -> ReconciliationCaseResult | None:
    """Retrieve a reconciliation case by its case ID."""

    if case_id <= 0:
        raise ValueError("case_id must be a positive integer")

    case = (
        db.query(ReconciliationCase)
        .filter(ReconciliationCase.case_id == case_id)
        .first()
    )
    if case is None:
        return None

    refund = db.query(RefundRequest).filter(RefundRequest.refund_id == case.refund_id).first()
    return _build_case_result(
        db,
        case,
        refund_status=refund.refund_status if refund else "unknown",
        message=f"Reconciliation case {case.case_id} retrieved",
    )


def get_reconciliation_case_history(
    db: Session,
    refund_id: int,
) -> ReconciliationHistoryResult:
    """Retrieve all reconciliation cases, payment attempts, and audit events for a refund."""

    if refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")

    refund = db.query(RefundRequest).filter(RefundRequest.refund_id == refund_id).first()
    if refund is None:
        raise ValueError(f"Refund request with id {refund_id} does not exist")

    cases = (
        db.query(ReconciliationCase)
        .filter(ReconciliationCase.refund_id == refund_id)
        .order_by(ReconciliationCase.created_at.asc(), ReconciliationCase.case_id.asc())
        .all()
    )
    attempts = get_payment_attempts_by_refund_id(db, refund_id)
    audit_logs = get_audit_logs_by_refund_id(db, refund_id, limit=1000)

    return ReconciliationHistoryResult(
        refund_id=refund_id,
        cases=[
            _build_case_result(
                db,
                case,
                refund_status=refund.refund_status,
                message=f"Reconciliation case {case.case_id}",
            )
            for case in cases
        ],
        attempts=[PaymentAttemptResponse.model_validate(a) for a in attempts],
        audit_events=[AuditLogResponse.model_validate(log) for log in audit_logs],
    )


def _send_reentry_notification_safely(
    db: Session,
    refund_id: int,
    event_type: str,
    email_provider: "NotificationProvider | None",
) -> None:
    if email_provider is None:
        return
    try:
        from src.services.notification_service import send_refund_notification

        send_refund_notification(
            db,
            refund_id=refund_id,
            event_type=event_type,
            provider=email_provider,
        )
    except Exception:
        logger.exception(
            "Notification delivery failed during reconciliation re-entry for refund %s (%s); financial outcome preserved",
            refund_id,
            event_type,
        )


def reenter_escalated_reconciliation_case(
    db: Session,
    case_id: int,
    reviewer_id: str,
    action: Literal["assign", "add_note", "verify_outcome", "escalate", "resolve"],
    authorizer: ReviewerAuthorizer | None = None,
    approval_authorizer: ReviewerAuthorizer | None = None,
    note: str | None = None,
    verified_outcome: Literal["payment_succeeded", "payment_failed", "unknown"] | None = None,
    decision: ReconciliationDecisionType | None = None,
    gateway_reference: str | None = None,
    escalation_reason: str | None = None,
    email_provider: "NotificationProvider | None" = None,
    gateway: PaymentGateway | None = None,
    require_gateway_lookup: bool = False,
) -> ReconciliationCaseResult:
    """Safely re-enter an open/escalated reconciliation case after the original workflow ended.

    This dedicated service-level path never fabricates a paused LangGraph checkpoint,
    never executes payments or creates PaymentAttempt rows, revalidates DB state and
    finance authorization on every call, preserves audit history, and enforces idempotency.
    """

    if case_id <= 0:
        raise ValueError("case_id must be a positive integer")

    case = (
        db.query(ReconciliationCase)
        .filter(ReconciliationCase.case_id == case_id)
        .first()
    )
    if case is None:
        raise ValueError(f"Reconciliation case {case_id} does not exist")

    normalized_reviewer = _verify_finance_reviewer(
        db,
        reviewer_id=reviewer_id,
        authorizer=authorizer,
        refund_id=case.refund_id,
    )

    if case.reconciliation_status in _CLOSED_CASE_STATUSES:
        raise ValueError(
            f"Reconciliation case {case_id} is already closed ('{case.reconciliation_status}') and cannot be modified"
        )

    refund = (
        db.query(RefundRequest)
        .filter(RefundRequest.refund_id == case.refund_id)
        .first()
    )
    if refund is None:
        raise ValueError(f"Refund request {case.refund_id} for case {case_id} does not exist")

    is_escalated_post_workflow = (
        case.reconciliation_status == "escalated"
        or case.resolution_decision == "unknown_escalate"
        or refund.refund_status.strip().lower() == "escalated_to_finance"
    )
    if not is_escalated_post_workflow:
        raise ValueError(
            f"Reconciliation case {case_id} in status '{case.reconciliation_status}' "
            "is not an escalated post-workflow case eligible for service re-entry"
        )

    if action == "assign":
        if case.assigned_reviewer_id == normalized_reviewer:
            return _build_case_result(
                db,
                case,
                refund_status=refund.refund_status,
                message=(
                    f"Reconciliation case {case.case_id} already assigned to "
                    f"'{normalized_reviewer}' (idempotent)"
                ),
            )
        record_audit_event(
            db,
            event_type=EVENT_RECONCILIATION_SERVICE_REENTRY,
            description=(
                f"Service-level reconciliation re-entry action='assign' on case {case.case_id} "
                f"by '{normalized_reviewer}'"
            ),
            refund_id=case.refund_id,
        )
        return assign_reconciliation_case(
            db,
            case_id=case_id,
            reviewer_id=normalized_reviewer,
            authorizer=authorizer,
        )

    if action == "add_note":
        if not note or not note.strip():
            raise ValueError("Investigation note must not be empty")
        cleaned_entry = f"[{normalized_reviewer}] {note.strip()}"
        existing_lines = (
            case.investigation_notes.splitlines() if case.investigation_notes else []
        )
        if existing_lines and existing_lines[-1] == cleaned_entry:
            return _build_case_result(
                db,
                case,
                refund_status=refund.refund_status,
                message=f"Investigation note already recorded on case {case.case_id} (idempotent)",
            )
        record_audit_event(
            db,
            event_type=EVENT_RECONCILIATION_SERVICE_REENTRY,
            description=(
                f"Service-level reconciliation re-entry action='add_note' on case {case.case_id} "
                f"by '{normalized_reviewer}'"
            ),
            refund_id=case.refund_id,
        )
        return add_investigation_note(
            db,
            case_id=case_id,
            reviewer_id=normalized_reviewer,
            note=note,
            authorizer=authorizer,
        )

    if action == "verify_outcome":
        if verified_outcome is None:
            raise ValueError("verified_outcome is required for action='verify_outcome'")
        norm_outcome = verified_outcome.strip().lower()
        cleaned_ref = (
            gateway_reference.strip()[:128]
            if gateway_reference is not None and gateway_reference.strip()
            else case.gateway_reference
        )
        no_new_note = note is None or not note.strip()
        if (
            case.verified_outcome == norm_outcome
            and cleaned_ref == case.gateway_reference
            and no_new_note
        ):
            return _build_case_result(
                db,
                case,
                refund_status=refund.refund_status,
                message=(
                    f"Verified outcome '{norm_outcome}' already recorded on case {case.case_id} (idempotent)"
                ),
            )
        record_audit_event(
            db,
            event_type=EVENT_RECONCILIATION_SERVICE_REENTRY,
            description=(
                f"Service-level reconciliation re-entry action='verify_outcome' "
                f"(outcome={norm_outcome}) on case {case.case_id} by '{normalized_reviewer}'"
            ),
            refund_id=case.refund_id,
        )
        return record_verified_payment_outcome(
            db,
            case_id=case_id,
            reviewer_id=normalized_reviewer,
            verified_outcome=norm_outcome,
            gateway_reference=gateway_reference,
            notes=note,
            authorizer=authorizer,
            gateway=gateway,
            require_gateway_lookup=require_gateway_lookup,
        )

    if action == "escalate":
        if not escalation_reason or not escalation_reason.strip():
            raise ValueError("Escalation reason must not be empty")
        if (
            case.reconciliation_status == "escalated"
            and refund.refund_status.strip().lower() == "escalated_to_finance"
        ):
            return _build_case_result(
                db,
                case,
                refund_status=refund.refund_status,
                retry_permitted=False,
                message=(
                    f"Reconciliation case {case.case_id} already escalated to finance management (idempotent)"
                ),
            )
        record_audit_event(
            db,
            event_type=EVENT_RECONCILIATION_SERVICE_REENTRY,
            description=(
                f"Service-level reconciliation re-entry action='escalate' on case {case.case_id} "
                f"by '{normalized_reviewer}'"
            ),
            refund_id=case.refund_id,
        )
        escalated = escalate_to_finance(
            db,
            case_id=case_id,
            reviewer_id=normalized_reviewer,
            escalation_reason=escalation_reason,
            authorizer=authorizer,
        )
        _send_reentry_notification_safely(
            db,
            refund_id=case.refund_id,
            event_type="FINANCE_ESCALATION",
            email_provider=email_provider,
        )
        return escalated

    if action == "resolve":
        if decision is None:
            raise ValueError("decision is required for action='resolve'")
        cleaned_ref = (
            gateway_reference.strip()[:128]
            if gateway_reference is not None and gateway_reference.strip()
            else case.gateway_reference
        )
        no_new_note = note is None or not note.strip()
        if (
            decision == "unknown_escalate"
            and case.reconciliation_status == "escalated"
            and case.resolution_decision == "unknown_escalate"
            and refund.refund_status.strip().lower() == "escalated_to_finance"
            and cleaned_ref == case.gateway_reference
            and no_new_note
        ):
            return _build_case_result(
                db,
                case,
                refund_status=refund.refund_status,
                retry_permitted=False,
                message=(
                    f"Reconciliation case {case.case_id} already escalated as unknown outcome (idempotent)"
                ),
            )

        record_audit_event(
            db,
            event_type=EVENT_RECONCILIATION_SERVICE_REENTRY,
            description=(
                f"Service-level reconciliation re-entry action='resolve' "
                f"(decision={decision}) on case {case.case_id} by '{normalized_reviewer}'"
            ),
            refund_id=case.refund_id,
        )
        resolved = resolve_reconciliation_case(
            db,
            case_id=case_id,
            reviewer_id=normalized_reviewer,
            decision=ReconciliationDecision(
                decision=decision,
                gateway_reference=gateway_reference,
                notes=note,
            ),
            authorizer=authorizer,
            approval_authorizer=approval_authorizer,
            gateway=gateway,
            require_gateway_lookup=require_gateway_lookup,
        )
        if decision == "payment_succeeded":
            _send_reentry_notification_safely(
                db,
                refund_id=case.refund_id,
                event_type="REFUND_COMPLETED",
                email_provider=email_provider,
            )
        elif decision == "reject_reconciliation":
            _send_reentry_notification_safely(
                db,
                refund_id=case.refund_id,
                event_type="REFUND_REJECTED",
                email_provider=email_provider,
            )
        elif decision == "payment_failed":
            _send_reentry_notification_safely(
                db,
                refund_id=case.refund_id,
                event_type="PAYMENT_EXECUTION_FAILED",
                email_provider=email_provider,
            )
        return resolved

    raise ValueError(f"Unsupported reconciliation re-entry action '{action}'")
