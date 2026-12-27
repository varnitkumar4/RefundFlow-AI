from collections.abc import Callable
from decimal import Decimal
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.agents.aggregator import aggregate_agent_results, collect_agent_results_from_state
from src.agents.base import (
    AgentContext,
    CustomerRefundSnapshot,
)
from src.agents.fraud_detection_agent import _load_snapshot_from_db
from src.database.connection import SessionLocal
from src.database.crud.approval import (
    ReviewerAuthorizer,
    _validate_human_reviewer_identity,
    get_approvals_by_refund_id,
)
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.refund import get_refund_by_id
from src.database.models import ReconciliationCase, RefundRequest
from src.graph.nodes.parallel_agents import map_aggregated_analysis_to_eligibility_inputs
from src.graph.state import GraphErrorEntry
from src.graph.workflow_state import (
    ApprovalReviewSummary,
    EvidenceResumePayload,
    HumanDecisionResumePayload,
    ReconciliationResumePayload,
    RefundWorkflowRequest,
    RefundWorkflowState,
    ValidationStageResult,
    WorkflowRoutingDecision,
    WorkflowRuntimeRegistry,
    WorkflowStatus,
)
from src.memory.customer_memory import record_customer_memory_update
from src.schemas.refund import RefundRequestCreate
from src.config.settings import settings
from src.services.alerting import alert_manager
from src.services.approval_service import (
    authorize_and_record_decision,
    claim_queued_approval,
    submit_for_human_review,
    verify_authorized_approval,
)
from src.services.audit_service import (
    EVENT_APPROVAL_AUTHORIZATION_FAILED,
    EVENT_IDEMPOTENCY_CONFLICT,
    EVENT_IDEMPOTENCY_REPLAY,
    EVENT_REFUND_INELIGIBLE,
    record_audit_event,
)
from src.services.manual_reconciliation import (
    ReconciliationDecision,
    add_investigation_note,
    assign_reconciliation_case,
    create_or_get_reconciliation_case,
    escalate_to_finance,
    get_reconciliation_case_by_id,
    record_verified_payment_outcome,
    resolve_reconciliation_case,
)
from src.services.notification_service import (
    MockEmailNotificationProvider,
    NotificationProvider,
    NotificationResult,
    send_refund_notification,
)
from src.services.payment_gateway import PaymentGateway
from src.services.payment_verification import (
    OrderPaymentVerificationResult,
    verify_order_and_payment,
)
from src.services.refund_eligibility import RefundEligibilityResult, evaluate_refund_eligibility
from src.services.refund_processing import (
    RefundProcessingResult,
    process_refund_request,
)
from src.services.refund_status import transition_refund_status
from src.services.retry_management import RetryManagementResult, process_refund_with_retry
from src.utils.logger import get_logger
from src.utils.metrics import metrics_registry

logger = get_logger(__name__)


def _observe_safely(fn: Callable[[], Any]) -> None:
    """Execute observability callbacks without ever affecting refund workflow logic."""
    try:
        fn()
    except Exception:
        pass

_UNTRUSTED_CUSTOMER_FIELDS: frozenset[str] = frozenset(
    {
        "reviewer_id",
        "approved_by",
        "is_approved",
        "approval_decision",
        "can_auto_approve",
        "can_execute_refund",
        "refund_status",
    }
)

VerificationFn = Callable[
    [Session, RefundWorkflowRequest], OrderPaymentVerificationResult
]
MemoryLoaderFn = Callable[
    [Session, RefundWorkflowRequest, OrderPaymentVerificationResult],
    CustomerRefundSnapshot | None,
]
ProcessRefundFn = Callable[
    [Session, RefundWorkflowState],
    RefundProcessingResult,
]


def _payload_matches_workflow_request(
    existing: RefundRequest,
    req: RefundWorkflowRequest,
) -> bool:
    return (
        existing.order_id == req.order_id
        and existing.transaction_id == req.transaction_id
        and existing.refund_amount == req.refund_amount
        and existing.refund_reason.strip() == req.refund_reason.strip()
    )


def receive_and_validate_node(state: RefundWorkflowState) -> dict[str, Any]:
    """Stage 1: Validate refund request payload and reject untrusted approval/reviewer fields."""

    raw_request = dict(state.get("raw_request") or {})
    ignored_fields = [
        k for k in raw_request.keys() if str(k).lower() in _UNTRUSTED_CUSTOMER_FIELDS
    ]
    cleaned_payload = {
        k: v
        for k, v in raw_request.items()
        if str(k).lower() not in _UNTRUSTED_CUSTOMER_FIELDS
    }

    errors: list[str] = []
    assigned_reviewer = state.get("assigned_reviewer_id") or "human_review_queue"
    try:
        assigned_reviewer = _validate_human_reviewer_identity(assigned_reviewer)
    except (ValueError, PermissionError) as exc:
        errors.append(f"Invalid backend reviewer queue/identity: {exc}")

    validated_req: RefundWorkflowRequest | None = None
    try:
        validated_req = RefundWorkflowRequest.model_validate(cleaned_payload)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = str(err.get("msg", "Invalid field"))
            errors.append(f"{loc}: {msg}" if loc else msg)

    if errors or validated_req is None:
        return {
            "request_input": None,
            "validation_result": ValidationStageResult(
                is_valid=False,
                errors=errors,
                ignored_untrusted_fields=ignored_fields,
                assigned_reviewer_id=str(assigned_reviewer),
                validated_request=None,
            ),
            "routing_decision": "invalid_request",
            "workflow_status": "invalid_request",
            "status_message": "; ".join(errors) or "Invalid refund request",
            "requires_human_review": False,
            "can_auto_approve": False,
            "can_execute_refund": False,
            "executed_nodes": ["receive_and_validate_node"],
        }

    return {
        "assigned_reviewer_id": assigned_reviewer,
        "request_input": validated_req,
        "validation_result": ValidationStageResult(
            is_valid=True,
            errors=[],
            ignored_untrusted_fields=ignored_fields,
            assigned_reviewer_id=assigned_reviewer,
            validated_request=validated_req,
        ),
        "status_message": "Refund request validated",
        "can_auto_approve": False,
        "can_execute_refund": False,
        "executed_nodes": ["receive_and_validate_node"],
    }


def make_verify_order_payment_node(
    session_factory: Callable[[], Session] | None = SessionLocal,
    verification_fn: VerificationFn | None = None,
) -> Callable[[RefundWorkflowState], dict[str, Any]]:
    """Create Stage 2 node verifying order ownership, payment validity, and idempotency."""

    def verify_order_payment_node(state: RefundWorkflowState) -> dict[str, Any]:
        req = state.get("request_input")
        if req is None:
            return {
                "routing_decision": "invalid_request",
                "workflow_status": "invalid_request",
                "status_message": "Missing validated request input",
                "executed_nodes": ["verify_order_payment_node"],
            }

        if session_factory is None:
            if verification_fn is None:
                return {
                    "routing_decision": "reject_verification_failed",
                    "workflow_status": "verification_failed",
                    "status_message": "Database session unavailable for verification",
                    "requires_human_review": True,
                    "can_auto_approve": False,
                    "can_execute_refund": False,
                    "executed_nodes": ["verify_order_payment_node"],
                }
            verification = verification_fn(None, req)  # type: ignore[arg-type]
            if not verification.is_verified:
                return {
                    "verification_result": verification,
                    "routing_decision": "reject_verification_failed",
                    "workflow_status": "verification_failed",
                    "status_message": verification.message,
                    "requires_human_review": False,
                    "can_auto_approve": False,
                    "can_execute_refund": False,
                    "executed_nodes": ["verify_order_payment_node"],
                }
            return {
                "verification_result": verification,
                "idempotency_status": "new",
                "status_message": "Order and payment verified",
                "executed_nodes": ["verify_order_payment_node"],
            }

        db: Session | None = None
        try:
            db = session_factory()
            if verification_fn is not None:
                verification = verification_fn(db, req)
            else:
                verification = verify_order_and_payment(
                    db,
                    order_id=req.order_id,
                    transaction_id=req.transaction_id,
                    customer_id=req.customer_id,
                    refund_amount=req.refund_amount,
                )

            if not verification.is_verified:
                return {
                    "verification_result": verification,
                    "routing_decision": "reject_verification_failed",
                    "workflow_status": "verification_failed",
                    "status_message": verification.message,
                    "requires_human_review": False,
                    "can_auto_approve": False,
                    "can_execute_refund": False,
                    "executed_nodes": ["verify_order_payment_node"],
                }

            # Read-only idempotency-key replay / conflict pre-check (never creates duplicate rows).
            if req.idempotency_key is not None:
                normalized_key = req.idempotency_key.strip()
                existing_by_key = (
                    db.query(RefundRequest)
                    .filter(RefundRequest.idempotency_key == normalized_key)
                    .first()
                )
                if existing_by_key is not None:
                    if _payload_matches_workflow_request(existing_by_key, req):
                        record_audit_event(
                            db,
                            event_type=EVENT_IDEMPOTENCY_REPLAY,
                            description=(
                                f"Workflow idempotent replay for existing refund {existing_by_key.refund_id}"
                            ),
                            refund_id=existing_by_key.refund_id,
                        )
                        needs_review = existing_by_key.refund_status.strip().lower() in {
                            "pending",
                            "under_review",
                            "pending_approval",
                            "awaiting_evidence",
                        }
                        return {
                            "verification_result": verification,
                            "idempotency_status": "replay",
                            "existing_refund_id": existing_by_key.refund_id,
                            "existing_refund_status": existing_by_key.refund_status,
                            "refund_id": existing_by_key.refund_id,
                            "refund_status": existing_by_key.refund_status,
                            "routing_decision": "idempotent_replay",
                            "workflow_status": "idempotent_replay",
                            "status_message": "Idempotent replay: returning existing refund request",
                            "requires_human_review": needs_review,
                            "can_auto_approve": False,
                            "can_execute_refund": False,
                            "executed_nodes": ["verify_order_payment_node"],
                        }

                    record_audit_event(
                        db,
                        event_type=EVENT_IDEMPOTENCY_CONFLICT,
                        description=(
                            f"Workflow idempotency key conflict against existing refund {existing_by_key.refund_id}"
                        ),
                        refund_id=existing_by_key.refund_id,
                    )
                    return {
                        "verification_result": verification,
                        "idempotency_status": "conflict",
                        "existing_refund_id": existing_by_key.refund_id,
                        "existing_refund_status": existing_by_key.refund_status,
                        "routing_decision": "idempotency_conflict",
                        "workflow_status": "idempotency_conflict",
                        "status_message": "Idempotency key already used with different refund request parameters",
                        "requires_human_review": False,
                        "can_auto_approve": False,
                        "can_execute_refund": False,
                        "executed_nodes": ["verify_order_payment_node"],
                    }

            return {
                "verification_result": verification,
                "idempotency_status": "new",
                "status_message": "Order and payment verified",
                "executed_nodes": ["verify_order_payment_node"],
            }
        except SQLAlchemyError as exc:
            logger.exception("Database error in verify_order_payment_node")
            return {
                "routing_decision": "human_review",
                "workflow_status": "manual_review_required",
                "status_message": "Database error during verification; manual review required",
                "requires_human_review": True,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "graph_errors": [
                    GraphErrorEntry(
                        node_name="verify_order_payment_node",
                        error_type=type(exc).__name__,
                        message=str(exc).strip()[:300] or "Verification DB error",
                        recoverable=True,
                    )
                ],
                "executed_nodes": ["verify_order_payment_node"],
            }
        finally:
            if db is not None:
                try:
                    db.rollback()
                except Exception:
                    pass
                db.close()

    return verify_order_payment_node


def make_load_customer_memory_node(
    session_factory: Callable[[], Session] | None = SessionLocal,
    memory_loader_fn: MemoryLoaderFn | None = None,
) -> Callable[[RefundWorkflowState], dict[str, Any]]:
    """Create Stage 2 node loading read-only CustomerRefundSnapshot and building AgentContext."""

    def load_customer_memory_node(state: RefundWorkflowState) -> dict[str, Any]:
        req = state["request_input"]
        assert req is not None
        verification = state.get("verification_result")
        payment_ver = verification.payment_verification if verification else None
        order_ver = verification.order_verification if verification else None

        customer_id = req.customer_id or (order_ver.customer_id if order_ver else None)
        payment_amount = payment_ver.payment_amount if payment_ver else None

        temp_ctx = AgentContext(
            refund_id=state.get("existing_refund_id"),
            customer_id=customer_id,
            order_id=req.order_id,
            transaction_id=req.transaction_id,
            refund_amount=req.refund_amount,
            payment_amount=payment_amount,
            refund_reason=req.refund_reason,
            customer_message=req.customer_message,
            idempotency_key=req.idempotency_key,
            order_verification=order_ver,
            payment_verification=payment_ver,
            customer_history=state.get("customer_history"),
            submitted_evidence=req.submitted_evidence,
        )

        snapshot: CustomerRefundSnapshot | None = state.get("customer_history")
        if snapshot is None:
            if session_factory is None:
                if memory_loader_fn is not None and verification is not None:
                    snapshot = memory_loader_fn(None, req, verification)  # type: ignore[arg-type]
            else:
                db: Session | None = None
                try:
                    db = session_factory()
                    if memory_loader_fn is not None and verification is not None:
                        snapshot = memory_loader_fn(db, req, verification)
                    else:
                        snapshot, loaded_payment_amount = _load_snapshot_from_db(db, temp_ctx)
                        if payment_amount is None:
                            payment_amount = loaded_payment_amount
                except SQLAlchemyError as exc:
                    logger.exception("Database error in load_customer_memory_node")
                    snapshot = None
                finally:
                    if db is not None:
                        try:
                            db.rollback()
                        except Exception:
                            pass
                        db.close()

        final_ctx = AgentContext(
            refund_id=state.get("existing_refund_id"),
            customer_id=customer_id,
            order_id=req.order_id,
            transaction_id=req.transaction_id,
            refund_amount=req.refund_amount,
            payment_amount=payment_amount,
            refund_reason=req.refund_reason,
            customer_message=req.customer_message,
            idempotency_key=req.idempotency_key,
            order_verification=order_ver,
            payment_verification=payment_ver,
            customer_history=snapshot,
            submitted_evidence=req.submitted_evidence,
        )

        return {
            "customer_history": snapshot,
            "agent_context": final_ctx,
            "status_message": "Customer memory snapshot loaded for parallel AI agents",
            "executed_nodes": ["load_customer_memory_node"],
        }

    return load_customer_memory_node


def make_calculate_eligibility_node(
    session_factory: Callable[[], Session] | None = SessionLocal,
    process_refund_fn: ProcessRefundFn | None = None,
) -> Callable[[RefundWorkflowState], dict[str, Any]]:
    """Create Stage 4 node mapping five-agent findings into single-pass service persistence."""

    def calculate_eligibility_node(state: RefundWorkflowState) -> dict[str, Any]:
        req = state["request_input"]
        assert req is not None

        aggregated = state.get("aggregated_analysis")
        if aggregated is None:
            collected = collect_agent_results_from_state(state)
            aggregated = aggregate_agent_results(collected)

        rec = state.get("eligibility_recommendation")
        if rec is None:
            rec = map_aggregated_analysis_to_eligibility_inputs(aggregated)

        missing_info: list[str] = []
        ev_res = state.get("evidence_result")
        if ev_res is not None:
            raw_missing = getattr(ev_res, "missing_items", None)
            if isinstance(raw_missing, list):
                missing_info.extend(str(item) for item in raw_missing)
        for missing_agent in aggregated.missing_agents:
            missing_info.append(f"missing_agent:{missing_agent}")

        if session_factory is None and process_refund_fn is None:
            # Offline unit-test mode without DB session factory
            return {
                "aggregated_analysis": aggregated,
                "eligibility_recommendation": rec,
                "missing_information": missing_info,
                "status_message": "Eligibility inputs prepared (no DB persistence configured)",
                "requires_human_review": True,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["calculate_eligibility_node"],
            }

        db: Session | None = None
        try:
            if process_refund_fn is not None and session_factory is None:
                proc_res = process_refund_fn(None, state)  # type: ignore[arg-type]
            else:
                assert session_factory is not None
                db = session_factory()
                existing_refund_id = state.get("refund_id")
                verification = state.get("verification_result")
                order_ver = verification.order_verification if verification else None
                eff_customer_id = req.customer_id or (
                    order_ver.customer_id if order_ver else None
                )

                if process_refund_fn is not None:
                    proc_res = process_refund_fn(db, state)
                elif existing_refund_id is not None:
                    # Resuming after evidence collection: never create a second RefundRequest.
                    elig_res = evaluate_refund_eligibility(
                        db,
                        order_id=req.order_id,
                        transaction_id=req.transaction_id,
                        refund_amount=req.refund_amount,
                        customer_id=eff_customer_id,
                        refund_id=existing_refund_id,
                        policy_compliant=rec.policy_compliant,
                        policy_reason=rec.policy_reason,
                    )
                    current_refund = get_refund_by_id(db, existing_refund_id)
                    cur_status = (
                        current_refund.refund_status
                        if current_refund is not None
                        else state.get("refund_status")
                    )

                    if _should_request_customer_evidence(rec, aggregated) and elig_res.eligibility_status != "ineligible":
                        proc_res = RefundProcessingResult(
                            refund_id=existing_refund_id,
                            approval_id=state.get("human_approval_id"),
                            processing_status="manual_review_required",
                            refund_status=cur_status,
                            eligibility_status=elig_res.eligibility_status,
                            verification_status="verified",
                            requires_human_review=True,
                            failure_codes=elig_res.failure_codes,
                            message="Evidence remains incomplete; requesting customer evidence.",
                        )
                    elif elig_res.eligibility_status == "ineligible":
                        if cur_status not in {"rejected", "executed", "completed", "refunded"}:
                            transition = transition_refund_status(
                                db,
                                refund_id=existing_refund_id,
                                target_status="rejected",
                                reason=elig_res.reason,
                            )
                            cur_status = transition.new_status
                        proc_res = RefundProcessingResult(
                            refund_id=existing_refund_id,
                            approval_id=None,
                            processing_status="rejected",
                            refund_status=cur_status,
                            eligibility_status="ineligible",
                            verification_status="verified",
                            requires_human_review=False,
                            failure_codes=elig_res.failure_codes,
                            message=elig_res.reason,
                        )
                    else:
                        approval = submit_for_human_review(
                            db,
                            refund_id=existing_refund_id,
                            reviewer_id=state.get("assigned_reviewer_id")
                            or "human_review_queue",
                            comments="Evidence re-evaluated; routed for human review",
                        )
                        cur_status = "pending_approval"
                        proc_res = RefundProcessingResult(
                            refund_id=existing_refund_id,
                            approval_id=approval.approval_id,
                            processing_status=(
                                "pending_approval"
                                if elig_res.eligibility_status == "eligible"
                                else "manual_review_required"
                            ),
                            refund_status=cur_status,
                            eligibility_status=elig_res.eligibility_status,
                            verification_status="verified",
                            requires_human_review=True,
                            failure_codes=elig_res.failure_codes,
                            message=elig_res.reason,
                        )
                else:
                    proc_res = process_refund_request(
                        db,
                        refund_data=RefundRequestCreate(
                            order_id=req.order_id,
                            transaction_id=req.transaction_id,
                            refund_amount=req.refund_amount,
                            refund_reason=req.refund_reason,
                            idempotency_key=req.idempotency_key,
                        ),
                        customer_id=eff_customer_id,
                        assigned_reviewer_id=state.get("assigned_reviewer_id")
                        or "human_review_queue",
                        reviewer_authorizer=None,
                        require_reviewer_authorization=False,
                        policy_compliant=rec.policy_compliant,
                        policy_reason=rec.policy_reason,
                    )

            elig_snapshot: RefundEligibilityResult | None = None
            if proc_res.processing_status in {
                "pending_approval",
                "manual_review_required",
                "rejected",
            }:
                verification = state.get("verification_result")
                elig_snapshot = RefundEligibilityResult(
                    is_eligible=(proc_res.eligibility_status == "eligible"),
                    eligibility_status=(
                        proc_res.eligibility_status  # type: ignore[arg-type]
                        if proc_res.eligibility_status
                        in {"eligible", "ineligible", "manual_review_required"}
                        else "manual_review_required"
                    ),
                    reason=proc_res.message,
                    failure_codes=list(proc_res.failure_codes),
                    requires_human_review=proc_res.requires_human_review,
                    policy_evaluated=(rec.policy_compliant is not None),
                    order_verification=verification.order_verification if verification else None,
                    payment_verification=verification.payment_verification if verification else None,
                )

            return {
                "aggregated_analysis": aggregated,
                "eligibility_recommendation": rec,
                "eligibility_result": elig_snapshot,
                "refund_processing_result": proc_res,
                "refund_id": proc_res.refund_id,
                "refund_status": proc_res.refund_status,
                "missing_information": missing_info,
                "status_message": proc_res.message,
                "requires_human_review": True,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["calculate_eligibility_node"],
            }
        except SQLAlchemyError as exc:
            logger.exception("Database error in calculate_eligibility_node")
            return {
                "aggregated_analysis": aggregated,
                "eligibility_recommendation": rec,
                "missing_information": missing_info,
                "routing_decision": "human_review",
                "workflow_status": "manual_review_required",
                "status_message": "Database error during eligibility persistence; manual review required",
                "requires_human_review": True,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "graph_errors": [
                    GraphErrorEntry(
                        node_name="calculate_eligibility_node",
                        error_type=type(exc).__name__,
                        message=str(exc).strip()[:300] or "Eligibility DB error",
                        recoverable=True,
                    )
                ],
                "executed_nodes": ["calculate_eligibility_node"],
            }
        finally:
            if db is not None:
                try:
                    db.rollback()
                except Exception:
                    pass
                db.close()

    return calculate_eligibility_node


def _should_request_customer_evidence(
    rec: Any,
    agg: Any,
) -> bool:
    high_or_unknown_fraud = rec.fraud_risk_level in {"high", "unknown"}
    has_core_agent_incomplete = (
        bool(agg.missing_agents or agg.failed_agents)
        or (
            agg.agent_results.get("policy_rag") is not None
            and agg.agent_results["policy_rag"].status == "insufficient_evidence"
        )
        if agg is not None
        else rec.incomplete_analysis
    )
    return (
        (
            rec.evidence_status == "missing_evidence"
            or rec.evidence_recommended_action == "request_customer_evidence"
        )
        and not high_or_unknown_fraud
        and not has_core_agent_incomplete
    )


def route_refund_node(state: RefundWorkflowState) -> dict[str, Any]:
    """Stage 4: Determine safe routing strictly from validated service + five-agent findings."""

    if state.get("graph_errors"):
        # Any unrecovered DB/node fault routes conservatively to human review unless already blocked.
        proc = state.get("refund_processing_result")
        if proc is None:
            return {
                "routing_decision": "human_review",
                "workflow_status": "manual_review_required",
                "requires_human_review": True,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["route_refund_node"],
            }

    proc = state.get("refund_processing_result")
    rec = state.get("eligibility_recommendation")
    agg = state.get("aggregated_analysis")

    if proc is not None:
        if proc.processing_status == "duplicate_blocked":
            return {
                "routing_decision": "duplicate_blocked",
                "workflow_status": "duplicate_blocked",
                "status_message": proc.message,
                "requires_human_review": False,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["route_refund_node"],
            }
        if proc.processing_status == "idempotency_conflict":
            return {
                "routing_decision": "idempotency_conflict",
                "workflow_status": "idempotency_conflict",
                "status_message": proc.message,
                "requires_human_review": False,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["route_refund_node"],
            }
        if proc.processing_status == "idempotent_replay":
            return {
                "routing_decision": "idempotent_replay",
                "workflow_status": "idempotent_replay",
                "status_message": proc.message,
                "requires_human_review": proc.requires_human_review,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["route_refund_node"],
            }
        if proc.processing_status == "rejected":
            return {
                "routing_decision": "reject_refund",
                "workflow_status": "rejected",
                "status_message": proc.message,
                "requires_human_review": False,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["route_refund_node"],
            }

    # Evaluate agent safety signals explicitly (even if processing_result came from mock/offline mode)
    if rec is not None:
        if rec.duplicate_type in {
            "active_refund_exists",
            "exact_transaction_duplicate",
            "completed_refund_exists",
        }:
            return {
                "routing_decision": "duplicate_blocked",
                "workflow_status": "duplicate_blocked",
                "status_message": f"Duplicate refund signal '{rec.duplicate_type}' detected; blocked safely.",
                "requires_human_review": False,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["route_refund_node"],
            }
        if rec.duplicate_type == "idempotency_conflict":
            return {
                "routing_decision": "idempotency_conflict",
                "workflow_status": "idempotency_conflict",
                "status_message": "Idempotency conflict detected; blocked safely.",
                "requires_human_review": False,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["route_refund_node"],
            }

        is_incomplete = bool(agg.incomplete_analysis) if agg is not None else rec.incomplete_analysis
        high_or_unknown_fraud = rec.fraud_risk_level in {"high", "unknown"}
        has_core_agent_incomplete = (
            bool(agg.missing_agents or agg.failed_agents)
            or (
                agg.agent_results.get("policy_rag") is not None
                and agg.agent_results["policy_rag"].status == "insufficient_evidence"
            )
            if agg is not None
            else rec.incomplete_analysis
        )

        if _should_request_customer_evidence(rec, agg):
            _observe_safely(lambda: metrics_registry.record_eligibility_outcome("request_customer_evidence"))
            return {
                "routing_decision": "request_customer_evidence",
                "workflow_status": "awaiting_customer_evidence",
                "status_message": "Missing required evidence; requesting customer evidence.",
                "requires_human_review": True,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["route_refund_node"],
            }

        if rec.policy_compliant is False and not is_incomplete and proc is None:
            _observe_safely(lambda: metrics_registry.record_eligibility_outcome("ineligible"))
            return {
                "routing_decision": "reject_refund",
                "workflow_status": "rejected",
                "status_message": rec.policy_reason or "Ineligible under explicit policy rule",
                "requires_human_review": False,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["route_refund_node"],
            }

        if high_or_unknown_fraud or is_incomplete or rec.policy_compliant is None:
            _observe_safely(lambda: metrics_registry.record_eligibility_outcome("manual_review_required"))
            return {
                "routing_decision": "human_review",
                "workflow_status": "manual_review_required",
                "status_message": (
                    "Routed for mandatory authorized human review due to risk, policy, "
                    "evidence, or completeness checks."
                ),
                "requires_human_review": True,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["route_refund_node"],
            }

        if rec.policy_compliant is True:
            _observe_safely(lambda: metrics_registry.record_eligibility_outcome("eligible"))
            return {
                "routing_decision": "prepare_approval_summary",
                "workflow_status": "awaiting_human_approval",
                "status_message": (
                    "Verified and policy-eligible; approval summary prepared for mandatory human approval."
                ),
                "requires_human_review": True,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["route_refund_node"],
            }

    return {
        "routing_decision": "human_review",
        "workflow_status": "manual_review_required",
        "status_message": "Fallback routing to mandatory human review.",
        "requires_human_review": True,
        "can_auto_approve": False,
        "can_execute_refund": False,
        "executed_nodes": ["route_refund_node"],
    }


def make_reject_refund_node(
    session_factory: Callable[[], Session] | None = SessionLocal,
) -> Callable[[RefundWorkflowState], dict[str, Any]]:
    """Create terminal rejection node for verification failures or explicit policy exclusions."""

    def reject_refund_node(state: RefundWorkflowState) -> dict[str, Any]:
        req = state.get("request_input")
        verification = state.get("verification_result")
        refund_id = state.get("refund_id")
        refund_status = state.get("refund_status")

        # When verification failed in Stage 2 before creating a RefundRequest, audit safely once.
        if (
            state.get("routing_decision") == "reject_verification_failed"
            and verification is not None
            and not verification.is_verified
            and session_factory is not None
            and req is not None
        ):
            db: Session | None = None
            try:
                db = session_factory()
                code = verification.failure_code or "VERIFICATION_FAILED"
                record_audit_event(
                    db,
                    event_type=EVENT_REFUND_INELIGIBLE,
                    description=(
                        f"Workflow rejected refund at verification for order {req.order_id}, "
                        f"transaction {req.transaction_id}: {code}"
                    ),
                    refund_id=None,
                )
            except SQLAlchemyError:
                logger.exception("Failed recording verification rejection audit log")
            finally:
                if db is not None:
                    try:
                        db.rollback()
                    except Exception:
                        pass
                    db.close()

        final_wf_status: WorkflowStatus = (
            "verification_failed"
            if state.get("routing_decision") == "reject_verification_failed"
            else "rejected"
        )
        return {
            "refund_id": refund_id,
            "refund_status": refund_status or ("rejected" if refund_id is not None else None),
            "workflow_status": final_wf_status,
            "requires_human_review": False,
            "can_auto_approve": False,
            "can_execute_refund": False,
            "executed_nodes": ["reject_refund_node"],
        }

    return reject_refund_node


def _send_notification_safely(
    db: Session,
    refund_id: int,
    event_type: str,
    provider: NotificationProvider | None = None,
    attempt_number: int | None = None,
) -> tuple[NotificationResult | None, list[GraphErrorEntry]]:
    """Send customer notification idempotently without ever reversing refund or payment state."""

    active_provider = provider if provider is not None else MockEmailNotificationProvider()
    try:
        notif = send_refund_notification(
            db,
            refund_id=refund_id,
            event_type=event_type,
            provider=active_provider,
            attempt_number=attempt_number,
        )
        _observe_safely(
            lambda: metrics_registry.record_notification_delivery(
                event_type=event_type,
                delivery_status=notif.delivery_status,
            )
        )
        if notif.delivery_status in {"failed", "unknown"}:
            _observe_safely(
                lambda: alert_manager.emit_alert(
                    alert_type="NOTIFICATION_DELIVERY_FAILED",
                    severity="warning",
                    dedup_key=f"{refund_id}:{event_type}",
                    component="notification_service",
                    summary=f"Notification delivery status '{notif.delivery_status}' for event {event_type}.",
                    refund_id=refund_id,
                )
            )
        return notif, []
    except Exception as exc:
        _observe_safely(
            lambda: metrics_registry.record_notification_delivery(
                event_type=event_type,
                delivery_status="failed",
            )
        )
        _observe_safely(
            lambda: alert_manager.emit_alert(
                alert_type="NOTIFICATION_DELIVERY_FAILED",
                severity="warning",
                dedup_key=f"{refund_id}:{event_type}:exc",
                component="notification_service",
                summary=f"Notification delivery exception ({type(exc).__name__}) for event {event_type}.",
                refund_id=refund_id,
            )
        )
        logger.warning(
            "Notification delivery/precondition issue for refund %s event '%s': %s",
            refund_id,
            event_type,
            type(exc).__name__,
        )
        return None, [
            GraphErrorEntry(
                node_name="send_notification_node",
                error_type=type(exc).__name__,
                message=str(exc).strip()[:300] or "Notification delivery failure",
                recoverable=True,
            )
        ]


def make_request_customer_evidence_node(
    session_factory: Callable[[], Session] | None = SessionLocal,
    runtime_registry: WorkflowRuntimeRegistry | None = None,
    default_email_provider: NotificationProvider | None = None,
) -> Callable[[RefundWorkflowState, RunnableConfig], dict[str, Any]]:
    """Create Stage 4/8 evidence-collection node moving refund to `awaiting_evidence` and notifying safely."""

    def request_customer_evidence_node(
        state: RefundWorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        refund_id = state.get("refund_id")
        refund_status = state.get("refund_status")
        missing = list(state.get("missing_information") or [])

        thread_id = (config.get("configurable") or {}).get("thread_id")
        runtime_ctx = (
            runtime_registry.get_context(thread_id)
            if runtime_registry is not None
            else None
        )
        active_sf = (
            runtime_ctx.session_factory
            if runtime_ctx is not None and runtime_ctx.session_factory is not None
            else session_factory
        )
        email_provider = (
            runtime_ctx.email_provider
            if runtime_ctx is not None and runtime_ctx.email_provider is not None
            else default_email_provider
        )

        sent_notifs = list(state.get("notifications_sent") or [])
        last_notif = state.get("last_notification_result")
        notif_status = state.get("notification_delivery_status")
        errors: list[GraphErrorEntry] = []

        if refund_id is not None and active_sf is not None:
            db: Session | None = None
            try:
                db = active_sf()
                if (
                    refund_status is not None
                    and refund_status.strip().lower()
                    in {"pending", "under_review", "pending_approval"}
                ):
                    transition = transition_refund_status(
                        db,
                        refund_id=refund_id,
                        target_status="awaiting_evidence",
                        reason=f"Missing customer evidence: {', '.join(missing) or 'additional documentation'}",
                    )
                    refund_status = transition.new_status

                notif_res, notif_errs = _send_notification_safely(
                    db,
                    refund_id=refund_id,
                    event_type="REFUND_AWAITING_EVIDENCE",
                    provider=email_provider,
                )
                errors.extend(notif_errs)
                if notif_res is not None:
                    last_notif = notif_res
                    notif_status = notif_res.delivery_status
                    if not notif_res.is_duplicate:
                        sent_notifs.append(notif_res)
            except SQLAlchemyError as exc:
                logger.exception(
                    "Database error transitioning refund %s to awaiting_evidence",
                    refund_id,
                )
            finally:
                if db is not None:
                    try:
                        db.rollback()
                    except Exception:
                        pass
                    db.close()

        evidence_prompt = {
            "type": "evidence_request",
            "refund_id": refund_id,
            "missing_information": missing or ["supporting_evidence"],
            "message": (
                f"Additional customer evidence required ({', '.join(missing) or 'documentation'}); "
                "must not auto-reject."
            ),
            "resumable": True,
        }

        return {
            "refund_status": refund_status,
            "evidence_request": evidence_prompt,
            "notifications_sent": sent_notifs,
            "last_notification_result": last_notif,
            "notification_delivery_status": notif_status,
            "workflow_status": "awaiting_customer_evidence",
            "status_message": evidence_prompt["message"],
            "requires_human_review": True,
            "can_auto_approve": False,
            "can_execute_refund": False,
            "graph_errors": errors,
            "executed_nodes": ["request_customer_evidence_node"],
        }

    return request_customer_evidence_node


def evidence_collection_node(state: RefundWorkflowState) -> dict[str, Any]:
    """Stage 8: Pause via LangGraph interrupt() for customer evidence and prepare re-evaluation."""

    req = state["request_input"]
    assert req is not None

    prompt_payload = state.get("evidence_request") or {
        "type": "evidence_request",
        "refund_id": state.get("refund_id"),
        "missing_information": list(state.get("missing_information") or ["supporting_evidence"]),
        "message": state.get("status_message") or "Additional evidence required.",
        "resumable": True,
    }
    raw_resume = interrupt(prompt_payload)

    if isinstance(raw_resume, EvidenceResumePayload):
        payload = raw_resume
    elif isinstance(raw_resume, dict):
        # Validate submitted evidence cleanly and ignore any untrusted approval/reviewer keys
        cleaned = {
            k: v
            for k, v in raw_resume.items()
            if str(k).lower() not in _UNTRUSTED_CUSTOMER_FIELDS
        }
        if "submitted_evidence" not in cleaned and any(
            field in cleaned
            for field in (
                "has_photos",
                "photo_descriptions",
                "has_packaging_evidence",
                "delivery_notes",
                "days_since_delivery",
                "days_since_issue_reported",
                "evidence_matches_order",
            )
        ):
            cleaned = {"submitted_evidence": cleaned}
        payload = EvidenceResumePayload.model_validate(cleaned)
    else:
        raise ValueError("Evidence resume payload must be an EvidenceResumePayload or dict")

    updated_reason = (
        payload.refund_reason.strip()
        if payload.refund_reason and payload.refund_reason.strip()
        else req.refund_reason
    )
    updated_message = (
        payload.customer_message
        if payload.customer_message is not None
        else req.customer_message
    )

    updated_request = RefundWorkflowRequest(
        order_id=req.order_id,
        transaction_id=req.transaction_id,
        refund_amount=req.refund_amount,
        refund_reason=updated_reason,
        customer_id=req.customer_id,
        idempotency_key=req.idempotency_key,
        customer_message=updated_message,
        submitted_evidence=payload.submitted_evidence,
    )

    existing_ctx = state.get("agent_context")
    verification = state.get("verification_result")
    order_ver = (
        existing_ctx.order_verification
        if existing_ctx is not None
        else (verification.order_verification if verification else None)
    )
    payment_ver = (
        existing_ctx.payment_verification
        if existing_ctx is not None
        else (verification.payment_verification if verification else None)
    )
    updated_ctx = AgentContext(
        refund_id=state.get("refund_id"),
        customer_id=(
            existing_ctx.customer_id
            if existing_ctx is not None
            else req.customer_id
        ),
        order_id=req.order_id,
        transaction_id=req.transaction_id,
        refund_amount=req.refund_amount,
        payment_amount=(
            existing_ctx.payment_amount
            if existing_ctx is not None
            else (payment_ver.payment_amount if payment_ver else None)
        ),
        refund_reason=updated_reason,
        customer_message=updated_message,
        idempotency_key=req.idempotency_key,
        order_verification=order_ver,
        payment_verification=payment_ver,
        customer_history=state.get("customer_history"),
        submitted_evidence=payload.submitted_evidence,
    )

    return {
        "request_input": updated_request,
        "agent_context": updated_ctx,
        "evidence_request": None,
        "policy_result": None,
        "evidence_result": None,
        "sentiment_result": None,
        "fraud_result": None,
        "duplicate_result": None,
        "aggregated_analysis": None,
        "eligibility_recommendation": None,
        "human_decision": None,
        "approval_verified": False,
        "workflow_status": "pending",
        "status_message": "Customer evidence received; re-running agent verification.",
        "requires_human_review": True,
        "can_auto_approve": False,
        "can_execute_refund": False,
        "executed_nodes": ["evidence_collection_node"],
    }


def make_human_review_node(
    runtime_registry: WorkflowRuntimeRegistry,
    default_session_factory: Callable[[], Session] | None = SessionLocal,
    default_authorizer: ReviewerAuthorizer | None = None,
) -> Callable[[RefundWorkflowState, RunnableConfig], dict[str, Any]]:
    """Stage 5: Pause via LangGraph interrupt() for mandatory authorized human approval."""

    def human_review_node(
        state: RefundWorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        refund_id = state.get("refund_id")
        summary = state.get("approval_summary")

        raw_decision = interrupt(
            {
                "type": "human_review_required",
                "refund_id": refund_id,
                "routing_decision": state.get("routing_decision"),
                "approval_summary": summary.model_dump() if summary else None,
            }
        )

        # Resolve trusted backend dependencies strictly from runtime registry (never from state/resume payload).
        thread_id = (config.get("configurable") or {}).get("thread_id")
        runtime_ctx = runtime_registry.get_context(thread_id)
        trusted_reviewer_id = runtime_ctx.trusted_reviewer_id if runtime_ctx else None
        authorizer = (
            runtime_ctx.authorizer
            if runtime_ctx is not None and runtime_ctx.authorizer is not None
            else default_authorizer
        )
        approval_authorizer = (
            runtime_ctx.approval_authorizer
            if runtime_ctx is not None and runtime_ctx.approval_authorizer is not None
            else authorizer
        )
        session_factory = (
            runtime_ctx.session_factory
            if runtime_ctx is not None and runtime_ctx.session_factory is not None
            else default_session_factory
        )

        # Reject spoofed or untrusted reviewer fields inside resume payload.
        if isinstance(raw_decision, dict):
            if "reviewer_id" in raw_decision:
                supplied_reviewer = str(raw_decision["reviewer_id"]).strip()
                if not trusted_reviewer_id or supplied_reviewer != trusted_reviewer_id.strip():
                    raise PermissionError(
                        "Untrusted or mismatched reviewer_id in resume payload; "
                        "reviewer identity must match trusted backend context"
                    )
            payload = HumanDecisionResumePayload.model_validate(raw_decision)
        elif isinstance(raw_decision, str):
            payload = HumanDecisionResumePayload(decision=raw_decision.strip().lower())  # type: ignore[arg-type]
        elif isinstance(raw_decision, HumanDecisionResumePayload):
            payload = raw_decision
        else:
            raise ValueError("Invalid human review resume payload")

        if not trusted_reviewer_id:
            if refund_id is not None and session_factory is not None:
                db_audit = session_factory()
                try:
                    record_audit_event(
                        db_audit,
                        event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                        description=(
                            f"Blocked human review resume for refund {refund_id}: missing trusted reviewer identity"
                        ),
                        refund_id=refund_id,
                    )
                finally:
                    db_audit.rollback()
                    db_audit.close()
            raise PermissionError(
                "Trusted backend reviewer identity is required to record a human review decision"
            )

        normalized_reviewer = _validate_human_reviewer_identity(trusted_reviewer_id)

        if authorizer is None or not authorizer(normalized_reviewer):
            if refund_id is not None and session_factory is not None:
                db_audit = session_factory()
                try:
                    record_audit_event(
                        db_audit,
                        event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                        description=(
                            f"Unauthorized human review resume attempt by '{normalized_reviewer}' on refund {refund_id}"
                        ),
                        refund_id=refund_id,
                    )
                finally:
                    db_audit.rollback()
                    db_audit.close()
            raise PermissionError(
                f"Reviewer '{normalized_reviewer}' authorization failed or authorizer was not provided"
            )

        approval_id: int | None = state.get("human_approval_id")
        refund_status: str | None = state.get("refund_status")
        approval_verified = False

        if session_factory is not None and refund_id is not None:
            db: Session | None = None
            try:
                db = session_factory()
                existing_approvals = get_approvals_by_refund_id(db, refund_id)
                finalized = [
                    a
                    for a in existing_approvals
                    if a.decision in {"approved", "rejected"}
                ]
                if finalized:
                    latest_final = finalized[-1]
                    if (
                        latest_final.decision != payload.decision
                        or latest_final.reviewer_id != normalized_reviewer
                    ):
                        raise ValueError(
                            f"Refund {refund_id} already has finalized decision '{latest_final.decision}' "
                            f"by '{latest_final.reviewer_id}' and cannot be overwritten"
                        )
                    approval_id = latest_final.approval_id
                    current_refund = get_refund_by_id(db, refund_id)
                    refund_status = (
                        current_refund.refund_status
                        if current_refund is not None
                        else refund_status
                    )
                else:
                    claim_queued_approval(
                        db,
                        refund_id=refund_id,
                        reviewer_id=normalized_reviewer,
                        authorizer=authorizer,
                    )
                    approval = authorize_and_record_decision(
                        db,
                        refund_id=refund_id,
                        reviewer_id=normalized_reviewer,
                        decision=payload.decision,
                        comments=payload.comments,
                        authorizer=authorizer,
                    )
                    approval_id = approval.approval_id
                    current_refund = get_refund_by_id(db, refund_id)
                    refund_status = (
                        current_refund.refund_status
                        if current_refund is not None
                        else refund_status
                    )

                if payload.decision == "approved":
                    ver = verify_authorized_approval(
                        db,
                        refund_id=refund_id,
                        authorizer=authorizer,
                    )
                    if not ver.is_authorized:
                        raise PermissionError(
                            f"Approved decision failed independent verification: {ver.reason}"
                        )
                    approval_verified = True
            except SQLAlchemyError:
                logger.exception(
                    "Database error during human_review_node for refund %s",
                    refund_id,
                )
                raise
            finally:
                if db is not None:
                    try:
                        db.rollback()
                    except Exception:
                        pass
                    db.close()
        elif payload.decision == "approved":
            approval_verified = True

        if payload.decision == "approved":
            return {
                "human_decision": "approved",
                "human_reviewer_id": normalized_reviewer,
                "human_approval_id": approval_id,
                "human_decision_comments": payload.comments,
                "approval_verified": approval_verified,
                "refund_status": refund_status or "approved",
                "routing_decision": "approved_for_execution",
                "workflow_status": "approved_pending_execution",
                "status_message": f"Refund {refund_id} approved by authorized reviewer '{normalized_reviewer}'.",
                "requires_human_review": False,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["human_review_node"],
            }

        if payload.decision == "rejected":
            return {
                "human_decision": "rejected",
                "human_reviewer_id": normalized_reviewer,
                "human_approval_id": approval_id,
                "human_decision_comments": payload.comments,
                "approval_verified": False,
                "refund_status": refund_status or "rejected",
                "routing_decision": "reject_refund",
                "workflow_status": "rejected",
                "status_message": f"Refund {refund_id} rejected by authorized reviewer '{normalized_reviewer}'.",
                "requires_human_review": False,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["human_review_node"],
            }

        evidence_prompt = {
            "type": "evidence_request",
            "refund_id": refund_id,
            "missing_information": list(state.get("missing_information") or [])
            or ["additional_supporting_evidence"],
            "message": payload.comments
            or "Authorized reviewer requested additional evidence from customer.",
            "resumable": True,
        }
        return {
            "human_decision": "need_evidence",
            "human_reviewer_id": normalized_reviewer,
            "human_approval_id": approval_id,
            "human_decision_comments": payload.comments,
            "approval_verified": False,
            "refund_status": refund_status or "awaiting_evidence",
            "evidence_request": evidence_prompt,
            "routing_decision": "request_customer_evidence",
            "workflow_status": "awaiting_customer_evidence",
            "status_message": evidence_prompt["message"],
            "requires_human_review": True,
            "can_auto_approve": False,
            "can_execute_refund": False,
            "executed_nodes": ["human_review_node"],
        }

    return human_review_node


PaymentExecutorFn = Callable[
    [Session | None, int, ReviewerAuthorizer, PaymentGateway | None, str],
    RetryManagementResult,
]


def make_payment_execution_node(
    runtime_registry: WorkflowRuntimeRegistry,
    default_session_factory: Callable[[], Session] | None = SessionLocal,
    default_gateway: PaymentGateway | None = None,
    default_authorizer: ReviewerAuthorizer | None = None,
    payment_executor_fn: PaymentExecutorFn | None = None,
) -> Callable[[RefundWorkflowState, RunnableConfig], dict[str, Any]]:
    """Stage 6: Execute at most one authorized payment attempt per iteration via `process_refund_with_retry()`."""

    def payment_execution_node(
        state: RefundWorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        refund_id = state.get("refund_id")
        if refund_id is None:
            raise ValueError("Cannot execute refund payment without a persisted refund_id")

        if state.get("human_decision") != "approved" or not state.get("approval_verified"):
            raise PermissionError(
                f"Cannot execute refund {refund_id} without verified authorized human approval"
            )

        thread_id = (config.get("configurable") or {}).get("thread_id")
        runtime_ctx = runtime_registry.get_context(thread_id)
        trusted_reviewer_id = (
            runtime_ctx.trusted_reviewer_id
            if runtime_ctx and runtime_ctx.trusted_reviewer_id
            else state.get("human_reviewer_id")
        )
        authorizer = (
            runtime_ctx.authorizer
            if runtime_ctx is not None and runtime_ctx.authorizer is not None
            else default_authorizer
        )
        approval_authorizer = (
            runtime_ctx.approval_authorizer
            if runtime_ctx is not None and runtime_ctx.approval_authorizer is not None
            else authorizer
        )
        gateway = (
            runtime_ctx.gateway
            if runtime_ctx is not None and runtime_ctx.gateway is not None
            else default_gateway
        )
        session_factory = (
            runtime_ctx.session_factory
            if runtime_ctx is not None and runtime_ctx.session_factory is not None
            else default_session_factory
        )

        if not trusted_reviewer_id:
            raise PermissionError(
                "Trusted reviewer identity required before executing refund payment"
            )
        normalized_reviewer = _validate_human_reviewer_identity(trusted_reviewer_id)

        if authorizer is None or not authorizer(normalized_reviewer):
            raise PermissionError(
                f"Backend reviewer authorization required before executing refund {refund_id}"
            )

        if session_factory is None and payment_executor_fn is None:
            raise RuntimeError(
                "Database session factory required for authorized payment execution"
            )

        db: Session | None = None
        try:
            if session_factory is not None:
                db = session_factory()
                approval_ver = verify_authorized_approval(
                    db,
                    refund_id=refund_id,
                    authorizer=authorizer,
                )
                if not approval_ver.is_authorized:
                    raise PermissionError(
                        f"Payment execution blocked for refund {refund_id}: {approval_ver.reason}"
                    )

            if payment_executor_fn is not None:
                retry_res = payment_executor_fn(
                    db,
                    refund_id,
                    authorizer,
                    gateway,
                    normalized_reviewer,
                )
            else:
                assert db is not None
                retry_res = process_refund_with_retry(
                    db,
                    refund_id=refund_id,
                    authorizer=authorizer,
                    gateway=gateway,
                    actor_id=normalized_reviewer,
                )
        except SQLAlchemyError:
            logger.exception(
                "Database error during payment_execution_node for refund %s",
                refund_id,
            )
            raise
        finally:
            if db is not None:
                try:
                    db.rollback()
                except Exception:
                    pass
                db.close()

        exec_res = retry_res.execution_result
        gateway_ref = exec_res.gateway_reference if exec_res is not None else state.get("gateway_reference")

        def _record_payment_observability() -> None:
            outcome_label = (
                "succeeded"
                if retry_res.retry_status == "succeeded"
                else (
                    "unknown"
                    if retry_res.retry_status == "manual_reconciliation_required"
                    else ("blocked" if retry_res.retry_status == "blocked" else "failed")
                )
            )
            metrics_registry.record_payment_attempt(outcome_label)
            alert_manager.record_gateway_outcome(
                outcome=outcome_label,
                refund_id=refund_id,
                threshold=settings.GATEWAY_FAILURE_ALERT_THRESHOLD,
            )
            if retry_res.retry_status == "manual_reconciliation_required":
                alert_manager.emit_alert(
                    alert_type="PAYMENT_OUTCOME_UNKNOWN",
                    severity="critical",
                    dedup_key=f"{refund_id}:{retry_res.attempts_used}",
                    component="payment_gateway",
                    summary=f"Payment outcome unknown/indeterminate at attempt {retry_res.attempts_used}.",
                    refund_id=refund_id,
                )
            elif retry_res.retry_status == "exhausted":
                alert_manager.emit_alert(
                    alert_type="PAYMENT_ATTEMPTS_EXHAUSTED",
                    severity="critical",
                    dedup_key=f"{refund_id}",
                    component="retry_management",
                    summary=f"Maximum {retry_res.attempts_used} payment attempts exhausted; routed to reconciliation.",
                    refund_id=refund_id,
                )

        _observe_safely(_record_payment_observability)

        if retry_res.retry_status == "succeeded":
            return {
                "refund_status": retry_res.refund_status,
                "payment_attempts_count": retry_res.attempts_used,
                "last_retry_result": retry_res,
                "last_payment_result": exec_res,
                "gateway_reference": gateway_ref,
                "failure_reason": None,
                "requires_manual_reconciliation": False,
                "routing_decision": "payment_succeeded",
                "workflow_status": "payment_succeeded",
                "status_message": retry_res.message,
                "requires_human_review": False,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["payment_execution_node"],
            }

        if retry_res.retry_status == "retry_available":
            return {
                "refund_status": retry_res.refund_status,
                "payment_attempts_count": retry_res.attempts_used,
                "last_retry_result": retry_res,
                "last_payment_result": exec_res,
                "failure_reason": retry_res.failure_reason,
                "requires_manual_reconciliation": False,
                "routing_decision": "retry_payment",
                "workflow_status": "approved_pending_execution",
                "status_message": retry_res.message,
                "requires_human_review": False,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["payment_execution_node"],
            }

        if retry_res.retry_status in {"exhausted", "manual_reconciliation_required"}:
            return {
                "refund_status": retry_res.refund_status,
                "payment_attempts_count": retry_res.attempts_used,
                "last_retry_result": retry_res,
                "last_payment_result": exec_res,
                "failure_reason": retry_res.failure_reason,
                "requires_manual_reconciliation": True,
                "routing_decision": "manual_reconciliation_required",
                "workflow_status": "manual_reconciliation_required",
                "status_message": retry_res.message,
                "requires_human_review": True,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["payment_execution_node"],
            }

        # Blocked (e.g., already finalized or concurrent execution attempt)
        return {
            "refund_status": retry_res.refund_status,
            "payment_attempts_count": retry_res.attempts_used,
            "last_retry_result": retry_res,
            "last_payment_result": exec_res,
            "failure_reason": retry_res.failure_reason,
            "requires_manual_reconciliation": retry_res.requires_manual_reconciliation,
            "routing_decision": "payment_blocked",
            "workflow_status": (
                "payment_succeeded"
                if retry_res.refund_status in {"executed", "completed", "refunded"}
                else "payment_blocked"
            ),
            "status_message": retry_res.message,
            "requires_human_review": retry_res.requires_manual_reconciliation,
            "can_auto_approve": False,
            "can_execute_refund": False,
            "executed_nodes": ["payment_execution_node"],
        }

    return payment_execution_node


EVENT_WORKFLOW_EXECUTION_CLOSED = "WORKFLOW_EXECUTION_CLOSED"


def _infer_reconciliation_reason(state: RefundWorkflowState) -> str:
    last_retry = state.get("last_retry_result")
    last_pay = state.get("last_payment_result")
    reason_text = (state.get("failure_reason") or "").lower()
    if (
        (last_retry is not None and last_retry.retry_status == "exhausted")
        or int(state.get("payment_attempts_count", 0) or 0) >= 3
    ):
        return "PAYMENT_ATTEMPTS_EXHAUSTED"
    if "timeout" in reason_text:
        return "GATEWAY_TIMEOUT"
    if last_pay is not None and "ambiguous" in (last_pay.failure_reason or "").lower():
        return "AMBIGUOUS_GATEWAY_RESPONSE"
    return "UNKNOWN_PAYMENT_OUTCOME"


def make_manual_reconciliation_handoff_node(
    runtime_registry: WorkflowRuntimeRegistry,
    default_session_factory: Callable[[], Session] | None = SessionLocal,
    default_email_provider: NotificationProvider | None = None,
) -> Callable[[RefundWorkflowState, RunnableConfig], dict[str, Any]]:
    """Create Stage 7 entry node: creates/retrieves ReconciliationCase & notifies customer safely."""

    def manual_reconciliation_handoff_node(
        state: RefundWorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        refund_id = state.get("refund_id")
        thread_id = (config.get("configurable") or {}).get("thread_id")
        runtime_ctx = runtime_registry.get_context(thread_id)
        session_factory = (
            runtime_ctx.session_factory
            if runtime_ctx is not None and runtime_ctx.session_factory is not None
            else default_session_factory
        )
        email_provider = (
            runtime_ctx.email_provider
            if runtime_ctx is not None and runtime_ctx.email_provider is not None
            else default_email_provider
        )

        reason = _infer_reconciliation_reason(state)
        case_res = state.get("reconciliation_case")
        case_id = state.get("reconciliation_case_id")
        case_status = state.get("reconciliation_status")
        sent_notifs = list(state.get("notifications_sent") or [])
        last_notif = state.get("last_notification_result")
        notif_status = state.get("notification_delivery_status")
        errors: list[GraphErrorEntry] = []

        if refund_id is not None and session_factory is not None:
            db: Session | None = None
            try:
                db = session_factory()
                case_res = create_or_get_reconciliation_case(
                    db,
                    refund_id=refund_id,
                    reason=reason,
                    gateway_reference=state.get("gateway_reference"),
                    actor_id=state.get("human_reviewer_id"),
                )
                case_id = case_res.case_id
                case_status = case_res.reconciliation_status
                _observe_safely(
                    lambda: metrics_registry.record_reconciliation_event(
                        action="handoff",
                        status=case_status or "open",
                        escalated=False,
                    )
                )

                notif_event = (
                    "PAYMENT_RETRY_EXHAUSTED"
                    if reason == "PAYMENT_ATTEMPTS_EXHAUSTED"
                    else "MANUAL_RECONCILIATION_REQUIRED"
                )
                notif_res, notif_errs = _send_notification_safely(
                    db,
                    refund_id=refund_id,
                    event_type=notif_event,
                    provider=email_provider,
                )
                errors.extend(notif_errs)
                if notif_res is not None:
                    last_notif = notif_res
                    notif_status = notif_res.delivery_status
                    if not notif_res.is_duplicate:
                        sent_notifs.append(notif_res)
            except SQLAlchemyError:
                logger.exception(
                    "Database error preparing reconciliation case for refund %s",
                    refund_id,
                )
                raise
            finally:
                if db is not None:
                    try:
                        db.rollback()
                    except Exception:
                        pass
                    db.close()

        return {
            "requires_manual_reconciliation": True,
            "reconciliation_case_id": case_id,
            "reconciliation_status": case_status or "open",
            "reconciliation_reason": reason,
            "reconciliation_case": case_res,
            "notifications_sent": sent_notifs,
            "last_notification_result": last_notif,
            "notification_delivery_status": notif_status,
            "workflow_status": "manual_reconciliation_required",
            "requires_human_review": True,
            "can_auto_approve": False,
            "can_execute_refund": False,
            "status_message": state.get("status_message")
            or "Refund requires authorized finance manual reconciliation.",
            "graph_errors": errors,
            "executed_nodes": ["manual_reconciliation_handoff_node"],
        }

    return manual_reconciliation_handoff_node


def make_manual_reconciliation_node(
    runtime_registry: WorkflowRuntimeRegistry,
    default_session_factory: Callable[[], Session] | None = SessionLocal,
    default_authorizer: ReviewerAuthorizer | None = None,
    default_email_provider: NotificationProvider | None = None,
    default_gateway: PaymentGateway | None = None,
) -> Callable[[RefundWorkflowState, RunnableConfig], dict[str, Any]]:
    """Stage 7: Pause via interrupt() for authorized finance reconciliation & escalation."""

    def manual_reconciliation_node(
        state: RefundWorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        refund_id = state.get("refund_id")
        case_id = state.get("reconciliation_case_id")

        raw_action = interrupt(
            {
                "type": "manual_reconciliation_required",
                "refund_id": refund_id,
                "case_id": case_id,
                "reason": state.get("reconciliation_reason"),
                "reconciliation_status": state.get("reconciliation_status"),
                "attempts_used": state.get("payment_attempts_count", 0),
                "failure_reason": state.get("failure_reason"),
            }
        )

        thread_id = (config.get("configurable") or {}).get("thread_id")
        runtime_ctx = runtime_registry.get_context(thread_id)
        trusted_reviewer_id = runtime_ctx.trusted_reviewer_id if runtime_ctx else None
        authorizer = (
            runtime_ctx.authorizer
            if runtime_ctx is not None and runtime_ctx.authorizer is not None
            else default_authorizer
        )
        approval_authorizer = (
            runtime_ctx.approval_authorizer
            if runtime_ctx is not None and runtime_ctx.approval_authorizer is not None
            else authorizer
        )
        session_factory = (
            runtime_ctx.session_factory
            if runtime_ctx is not None and runtime_ctx.session_factory is not None
            else default_session_factory
        )
        email_provider = (
            runtime_ctx.email_provider
            if runtime_ctx is not None and runtime_ctx.email_provider is not None
            else default_email_provider
        )
        gateway = (
            runtime_ctx.gateway
            if runtime_ctx is not None and runtime_ctx.gateway is not None
            else default_gateway
        )

        if isinstance(raw_action, dict):
            if "reviewer_id" in raw_action:
                supplied_reviewer = str(raw_action["reviewer_id"]).strip()
                if not trusted_reviewer_id or supplied_reviewer != trusted_reviewer_id.strip():
                    raise PermissionError(
                        "Untrusted or mismatched reviewer_id in reconciliation payload"
                    )
            payload = ReconciliationResumePayload.model_validate(raw_action)
        elif isinstance(raw_action, ReconciliationResumePayload):
            payload = raw_action
        else:
            raise ValueError("Invalid reconciliation resume payload")

        if not trusted_reviewer_id:
            raise PermissionError(
                "Trusted backend finance reviewer identity is required for reconciliation"
            )
        normalized_reviewer = _validate_human_reviewer_identity(trusted_reviewer_id)
        if authorizer is None or not authorizer(normalized_reviewer):
            if refund_id is not None and session_factory is not None:
                db_err = session_factory()
                try:
                    record_audit_event(
                        db_err,
                        event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                        description=(
                            f"Unauthorized reconciliation attempt by '{normalized_reviewer}' on refund {refund_id}"
                        ),
                        refund_id=refund_id,
                    )
                finally:
                    db_err.rollback()
                    db_err.close()
            raise PermissionError(
                f"Finance reviewer '{normalized_reviewer}' authorization failed or authorizer was not provided"
            )

        if case_id is None or session_factory is None:
            raise RuntimeError(
                "Persisted reconciliation case_id and session_factory are required for Stage 7 actions"
            )

        sent_notifs = list(state.get("notifications_sent") or [])
        last_notif = state.get("last_notification_result")
        notif_status = state.get("notification_delivery_status")
        errors: list[GraphErrorEntry] = []

        db: Session | None = None
        try:
            db = session_factory()
            current_case = get_reconciliation_case_by_id(db, case_id)
            if current_case is None:
                raise ValueError(f"Reconciliation case {case_id} does not exist")

            if payload.action == "assign":
                updated_case = assign_reconciliation_case(
                    db,
                    case_id=case_id,
                    reviewer_id=normalized_reviewer,
                    authorizer=authorizer,
                )
                return {
                    "reconciliation_case": updated_case,
                    "reconciliation_status": updated_case.reconciliation_status,
                    "refund_status": updated_case.refund_status,
                    "routing_decision": "reconciliation_in_progress",
                    "workflow_status": "manual_reconciliation_required",
                    "status_message": updated_case.message,
                    "requires_manual_reconciliation": True,
                    "requires_human_review": True,
                    "can_auto_approve": False,
                    "can_execute_refund": False,
                    "executed_nodes": ["manual_reconciliation_node"],
                }

            if payload.action == "add_note":
                if not payload.note or not payload.note.strip():
                    raise ValueError("note is required for action='add_note'")
                updated_case = add_investigation_note(
                    db,
                    case_id=case_id,
                    reviewer_id=normalized_reviewer,
                    note=payload.note,
                    authorizer=authorizer,
                )
                return {
                    "reconciliation_case": updated_case,
                    "reconciliation_status": updated_case.reconciliation_status,
                    "refund_status": updated_case.refund_status,
                    "routing_decision": "reconciliation_in_progress",
                    "workflow_status": "manual_reconciliation_required",
                    "status_message": updated_case.message,
                    "requires_manual_reconciliation": True,
                    "requires_human_review": True,
                    "can_auto_approve": False,
                    "can_execute_refund": False,
                    "executed_nodes": ["manual_reconciliation_node"],
                }

            if payload.action == "verify_outcome":
                if payload.verified_outcome is None:
                    raise ValueError("verified_outcome is required for action='verify_outcome'")
                updated_case = record_verified_payment_outcome(
                    db,
                    case_id=case_id,
                    reviewer_id=normalized_reviewer,
                    verified_outcome=payload.verified_outcome,
                    gateway_reference=payload.gateway_reference,
                    notes=payload.note,
                    authorizer=authorizer,
                    gateway=gateway,
                )
                return {
                    "reconciliation_case": updated_case,
                    "reconciliation_status": updated_case.reconciliation_status,
                    "gateway_reference": updated_case.gateway_reference,
                    "refund_status": updated_case.refund_status,
                    "routing_decision": "reconciliation_in_progress",
                    "workflow_status": "manual_reconciliation_required",
                    "status_message": updated_case.message,
                    "requires_manual_reconciliation": True,
                    "requires_human_review": True,
                    "can_auto_approve": False,
                    "can_execute_refund": False,
                    "executed_nodes": ["manual_reconciliation_node"],
                }

            if payload.action == "escalate":
                # Idempotent guard: repeated escalation does not create duplicate escalations/audit logs.
                if (
                    current_case.reconciliation_status == "escalated"
                    and current_case.refund_status == "escalated_to_finance"
                ):
                    updated_case = current_case
                else:
                    esc_reason = (
                        payload.escalation_reason
                        or payload.note
                        or state.get("reconciliation_reason")
                        or "Manual finance verification required"
                    )
                    updated_case = escalate_to_finance(
                        db,
                        case_id=case_id,
                        reviewer_id=normalized_reviewer,
                        escalation_reason=esc_reason,
                        authorizer=authorizer,
                    )
                    if refund_id is not None:
                        notif_res, notif_errs = _send_notification_safely(
                            db,
                            refund_id=refund_id,
                            event_type="FINANCE_ESCALATION",
                            provider=email_provider,
                        )
                        errors.extend(notif_errs)
                        if notif_res is not None:
                            last_notif = notif_res
                            notif_status = notif_res.delivery_status
                            if not notif_res.is_duplicate:
                                sent_notifs.append(notif_res)

                return {
                    "reconciliation_case": updated_case,
                    "reconciliation_status": updated_case.reconciliation_status,
                    "refund_status": updated_case.refund_status,
                    "finance_escalated": True,
                    "notifications_sent": sent_notifs,
                    "last_notification_result": last_notif,
                    "notification_delivery_status": notif_status,
                    "routing_decision": "reconciliation_in_progress",
                    "workflow_status": "escalated_to_finance",
                    "status_message": updated_case.message,
                    "requires_manual_reconciliation": True,
                    "requires_human_review": True,
                    "can_auto_approve": False,
                    "can_execute_refund": False,
                    "graph_errors": errors,
                    "executed_nodes": ["manual_reconciliation_node"],
                }

            # action == "resolve"
            if payload.decision is None:
                raise ValueError("decision is required for action='resolve'")
            resolved_case = resolve_reconciliation_case(
                db,
                case_id=case_id,
                reviewer_id=normalized_reviewer,
                decision=ReconciliationDecision(
                    decision=payload.decision,
                    gateway_reference=payload.gateway_reference,
                    notes=payload.note,
                ),
                authorizer=authorizer,
                approval_authorizer=approval_authorizer,
                gateway=gateway,
            )
        except SQLAlchemyError:
            logger.exception("Database error in manual_reconciliation_node for case %s", case_id)
            raise
        finally:
            if db is not None:
                try:
                    db.rollback()
                except Exception:
                    pass
                db.close()

        # Unknown escalate stays open for manual finance follow-up.
        if payload.decision == "unknown_escalate":
            return {
                "reconciliation_case": resolved_case,
                "reconciliation_status": resolved_case.reconciliation_status,
                "reconciliation_decision": payload.decision,
                "refund_status": resolved_case.refund_status,
                "finance_escalated": True,
                "routing_decision": "reconciliation_escalated",
                "workflow_status": "escalated_to_finance",
                "status_message": resolved_case.message,
                "requires_manual_reconciliation": True,
                "requires_human_review": True,
                "can_auto_approve": False,
                "can_execute_refund": False,
                "executed_nodes": ["manual_reconciliation_node"],
            }

        final_wf_status: WorkflowStatus = (
            "payment_succeeded"
            if payload.decision == "payment_succeeded"
            else (
                "rejected"
                if payload.decision == "reject_reconciliation"
                else (
                    "escalated_to_finance"
                    if resolved_case.refund_status == "escalated_to_finance"
                    else "reconciliation_resolved"
                )
            )
        )
        return {
            "reconciliation_case": resolved_case,
            "reconciliation_status": resolved_case.reconciliation_status,
            "reconciliation_decision": payload.decision,
            "gateway_reference": resolved_case.gateway_reference or state.get("gateway_reference"),
            "refund_status": resolved_case.refund_status,
            "finance_escalated": (
                state.get("finance_escalated", False)
                or resolved_case.reconciliation_status == "escalated"
                or resolved_case.refund_status == "escalated_to_finance"
            ),
            "requires_manual_reconciliation": (
                resolved_case.reconciliation_status != "resolved"
                and resolved_case.reconciliation_status != "rejected"
            ),
            "routing_decision": "reconciliation_resolved",
            "workflow_status": final_wf_status,
            "status_message": resolved_case.message,
            "requires_human_review": False,
            "can_auto_approve": False,
            "can_execute_refund": False,
            "executed_nodes": ["manual_reconciliation_node"],
        }

    return manual_reconciliation_node


def make_audit_closure_node(
    runtime_registry: WorkflowRuntimeRegistry,
    default_session_factory: Callable[[], Session] | None = SessionLocal,
) -> Callable[[RefundWorkflowState, RunnableConfig], dict[str, Any]]:
    """Stage 9: Append idempotent workflow closure audit log without modifying historical logs."""

    def audit_closure_node(
        state: RefundWorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        refund_id = state.get("refund_id")
        wf_status = state.get("workflow_status", "completed")
        refund_status = state.get("refund_status")

        thread_id = (config.get("configurable") or {}).get("thread_id")
        runtime_ctx = runtime_registry.get_context(thread_id)
        session_factory = (
            runtime_ctx.session_factory
            if runtime_ctx is not None and runtime_ctx.session_factory is not None
            else default_session_factory
        )

        if session_factory is None:
            return {
                "audit_closed": True,
                "executed_nodes": ["audit_closure_node"],
            }

        status_tag = f"[final_status={wf_status}]"
        db: Session | None = None
        try:
            db = session_factory()
            if refund_id is not None:
                existing_logs = get_audit_logs_by_refund_id(db, refund_id, limit=1000)
                already_closed = any(
                    log.event_type == EVENT_WORKFLOW_EXECUTION_CLOSED
                    and status_tag in log.description
                    for log in existing_logs
                )
                if not already_closed:
                    record_audit_event(
                        db,
                        event_type=EVENT_WORKFLOW_EXECUTION_CLOSED,
                        description=(
                            f"Refund workflow closed for refund {refund_id} {status_tag} "
                            f"(refund_status={refund_status}, attempts={state.get('payment_attempts_count', 0)})"
                        ),
                        refund_id=refund_id,
                    )
            else:
                req = state.get("request_input")
                order_id = req.order_id if req else None
                record_audit_event(
                    db,
                    event_type=EVENT_WORKFLOW_EXECUTION_CLOSED,
                    description=(
                        f"Refund workflow closed without persisted refund {status_tag} "
                        f"(order_id={order_id})"
                    ),
                    refund_id=None,
                )

            return {
                "audit_closed": True,
                "executed_nodes": ["audit_closure_node"],
            }
        except SQLAlchemyError as exc:
            logger.exception(
                "Audit closure failed for refund %s (%s)",
                refund_id,
                wf_status,
            )
            # Do not report audit_closed=True when persistence fails.
            return {
                "audit_closed": False,
                "graph_errors": [
                    GraphErrorEntry(
                        node_name="audit_closure_node",
                        error_type=type(exc).__name__,
                        message=str(exc).strip()[:300] or "Audit persistence failure",
                        recoverable=True,
                    )
                ],
                "executed_nodes": ["audit_closure_node"],
            }
        finally:
            if db is not None:
                try:
                    db.rollback()
                except Exception:
                    pass
                db.close()

    return audit_closure_node


def make_send_notification_node(
    runtime_registry: WorkflowRuntimeRegistry,
    default_session_factory: Callable[[], Session] | None = SessionLocal,
    default_email_provider: NotificationProvider | None = None,
) -> Callable[[RefundWorkflowState, RunnableConfig], dict[str, Any]]:
    """Stage 9: Deliver idempotent final customer notification without reversing financial outcomes."""

    def send_notification_node(
        state: RefundWorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        refund_id = state.get("refund_id")
        if refund_id is None:
            return {
                "executed_nodes": ["send_notification_node"],
            }

        thread_id = (config.get("configurable") or {}).get("thread_id")
        runtime_ctx = runtime_registry.get_context(thread_id)
        session_factory = (
            runtime_ctx.session_factory
            if runtime_ctx is not None and runtime_ctx.session_factory is not None
            else default_session_factory
        )
        email_provider = (
            runtime_ctx.email_provider
            if runtime_ctx is not None and runtime_ctx.email_provider is not None
            else default_email_provider
        )
        if session_factory is None:
            return {
                "executed_nodes": ["send_notification_node"],
            }

        wf_status = state.get("workflow_status")
        refund_status = (state.get("refund_status") or "").strip().lower()
        reconcil_decision = state.get("reconciliation_decision")

        if wf_status == "payment_succeeded" or refund_status in {"executed", "completed", "refunded"}:
            event_type = "REFUND_COMPLETED"
        elif wf_status == "rejected" or refund_status == "rejected":
            event_type = "REFUND_REJECTED"
        elif wf_status == "escalated_to_finance" or refund_status == "escalated_to_finance":
            event_type = "FINANCE_ESCALATION"
        elif reconcil_decision == "payment_failed":
            event_type = "PAYMENT_EXECUTION_FAILED"
        else:
            event_type = "MANUAL_RECONCILIATION_REQUIRED"

        sent_notifs = list(state.get("notifications_sent") or [])
        last_notif = state.get("last_notification_result")
        notif_status = state.get("notification_delivery_status")
        errors: list[GraphErrorEntry] = []

        db: Session | None = None
        try:
            db = session_factory()
            notif_res, notif_errs = _send_notification_safely(
                db,
                refund_id=refund_id,
                event_type=event_type,
                provider=email_provider,
            )
            errors.extend(notif_errs)
            if notif_res is not None:
                last_notif = notif_res
                notif_status = notif_res.delivery_status
                if not notif_res.is_duplicate:
                    sent_notifs.append(notif_res)
            elif notif_errs:
                notif_status = "failed"
        except SQLAlchemyError as exc:
            logger.exception("Database error sending final notification for refund %s", refund_id)
            notif_status = "failed"
            errors.append(
                GraphErrorEntry(
                    node_name="send_notification_node",
                    error_type=type(exc).__name__,
                    message=str(exc).strip()[:300] or "Notification DB error",
                    recoverable=True,
                )
            )
        finally:
            if db is not None:
                try:
                    db.rollback()
                except Exception:
                    pass
                db.close()

        return {
            "notifications_sent": sent_notifs,
            "last_notification_result": last_notif,
            "notification_delivery_status": notif_status,
            "graph_errors": errors,
            "executed_nodes": ["send_notification_node"],
        }

    return send_notification_node


def make_update_memory_analytics_node(
    runtime_registry: WorkflowRuntimeRegistry,
    default_session_factory: Callable[[], Session] | None = SessionLocal,
    memory_updater_fn: Callable[[Session, int, int | None, str | None], Any] | None = None,
) -> Callable[[RefundWorkflowState, RunnableConfig], dict[str, Any]]:
    """Stage 9: Update customer memory analytics safely without ever altering payment/refund state."""

    def update_memory_analytics_node(
        state: RefundWorkflowState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        req = state.get("request_input")
        verification = state.get("verification_result")
        customer_id = req.customer_id if req is not None else None
        if customer_id is None and verification is not None and verification.order_verification is not None:
            customer_id = verification.order_verification.customer_id

        refund_id = state.get("refund_id")
        wf_status = state.get("workflow_status")

        thread_id = (config.get("configurable") or {}).get("thread_id")
        runtime_ctx = runtime_registry.get_context(thread_id)
        session_factory = (
            runtime_ctx.session_factory
            if runtime_ctx is not None and runtime_ctx.session_factory is not None
            else default_session_factory
        )

        if customer_id is None or (session_factory is None and memory_updater_fn is None):
            return {
                "memory_updated": False,
                "executed_nodes": ["update_memory_analytics_node"],
            }

        db: Session | None = None
        try:
            if session_factory is not None:
                db = session_factory()
            if memory_updater_fn is not None:
                summary = memory_updater_fn(db, customer_id, refund_id, wf_status)  # type: ignore[arg-type]
            else:
                assert db is not None
                summary = record_customer_memory_update(
                    db,
                    customer_id=customer_id,
                    refund_id=refund_id,
                    outcome_status=wf_status,
                )
            return {
                "customer_memory_summary": summary,
                "customer_history": summary.snapshot,
                "memory_updated": True,
                "executed_nodes": ["update_memory_analytics_node"],
            }
        except Exception as exc:
            logger.warning(
                "Memory analytics update failed safely for customer %s without altering payment/refund state: %s",
                customer_id,
                type(exc).__name__,
            )
            return {
                "memory_updated": False,
                "graph_errors": [
                    GraphErrorEntry(
                        node_name="update_memory_analytics_node",
                        error_type=type(exc).__name__,
                        message=str(exc).strip()[:300] or "Memory update error",
                        recoverable=True,
                    )
                ],
                "executed_nodes": ["update_memory_analytics_node"],
            }
        finally:
            if db is not None:
                try:
                    db.rollback()
                except Exception:
                    pass
                db.close()

    return update_memory_analytics_node


def prepare_approval_summary_node(state: RefundWorkflowState) -> dict[str, Any]:
    """Prepare read-only advisory approval dossier before Milestone 2 HITL interrupt boundary."""

    req = state.get("request_input")
    rec = state.get("eligibility_recommendation")
    agg = state.get("aggregated_analysis")
    routing_decision: WorkflowRoutingDecision = (
        state.get("routing_decision") or "human_review"
    )

    summary = ApprovalReviewSummary(
        refund_id=state.get("refund_id"),
        refund_status=state.get("refund_status"),
        order_id=req.order_id if req else None,
        transaction_id=req.transaction_id if req else None,
        refund_amount=req.refund_amount if req else None,
        routing_decision=routing_decision,
        policy_compliant=rec.policy_compliant if rec else None,
        fraud_risk_level=rec.fraud_risk_level if rec else None,
        duplicate_detected=rec.duplicate_detected if rec else None,
        duplicate_type=rec.duplicate_type if rec else None,
        evidence_status=rec.evidence_status if rec else None,
        sentiment=rec.sentiment if rec else None,
        urgency=rec.urgency if rec else None,
        escalation_recommended=rec.escalation_recommended if rec else False,
        incomplete_analysis=bool(agg.incomplete_analysis) if agg else True,
        review_reasons=list(rec.review_reasons) if rec else [],
        risk_signals=list(rec.risk_signals) if rec else [],
        requires_human_review=True,
        can_auto_approve=False,
        can_execute_refund=False,
    )

    wf_status: WorkflowStatus = (
        "awaiting_human_approval"
        if routing_decision == "prepare_approval_summary"
        else "manual_review_required"
    )
    return {
        "approval_summary": summary,
        "workflow_status": wf_status,
        "requires_human_review": True,
        "can_auto_approve": False,
        "can_execute_refund": False,
        "executed_nodes": ["prepare_approval_summary_node"],
    }
