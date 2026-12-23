from collections.abc import Callable, Iterator
import contextlib
import contextvars
from dataclasses import dataclass
from decimal import Decimal
import operator
import threading
from typing import Annotated, Any, Literal, TypedDict
import uuid

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.orm import Session

from src.agents.aggregator import AggregatedAgentAnalysis
from src.agents.base import (
    AgentContext,
    BaseAgentResult,
    CustomerRefundSnapshot,
    SubmittedEvidenceMetadata,
)
from src.database.crud.approval import ReviewerAuthorizer
from src.graph.state import EligibilityInputRecommendation, GraphErrorEntry
from src.memory.customer_memory import CustomerMemorySummary
from src.services.manual_reconciliation import ReconciliationCaseResult
from src.services.notification_service import NotificationProvider, NotificationResult
from src.services.payment_gateway import PaymentExecutionResult, PaymentGateway
from src.services.payment_verification import OrderPaymentVerificationResult
from src.services.refund_eligibility import RefundEligibilityResult
from src.services.refund_processing import RefundProcessingResult
from src.services.retry_management import RetryManagementResult

WorkflowRoutingDecision = Literal[
    "invalid_request",
    "reject_verification_failed",
    "idempotent_replay",
    "idempotency_conflict",
    "duplicate_blocked",
    "reject_refund",
    "request_customer_evidence",
    "human_review",
    "prepare_approval_summary",
    "approved_for_execution",
    "retry_payment",
    "payment_succeeded",
    "manual_reconciliation_required",
    "reconciliation_in_progress",
    "reconciliation_escalated",
    "reconciliation_resolved",
    "payment_blocked",
    "workflow_completed",
]

WorkflowStatus = Literal[
    "pending",
    "invalid_request",
    "verification_failed",
    "idempotent_replay",
    "idempotency_conflict",
    "duplicate_blocked",
    "rejected",
    "awaiting_customer_evidence",
    "manual_review_required",
    "awaiting_human_approval",
    "approved_pending_execution",
    "payment_succeeded",
    "manual_reconciliation_required",
    "escalated_to_finance",
    "reconciliation_resolved",
    "completed",
    "payment_blocked",
]


@dataclass(frozen=True)
class TrustedRuntimeContext:
    """Ephemeral server-side runtime dependencies kept strictly outside checkpoint state.

    Never serialized by LangGraph checkpoints and never stored in `RefundWorkflowState`
    or `config['configurable']` metadata.
    """

    trusted_reviewer_id: str | None = None
    authorizer: ReviewerAuthorizer | None = None
    approval_authorizer: ReviewerAuthorizer | None = None
    gateway: PaymentGateway | None = None
    email_provider: NotificationProvider | None = None
    session_factory: Callable[[], Session] | None = None


_ACTIVE_RUNTIME_CONTEXT: contextvars.ContextVar[
    tuple[str, str, TrustedRuntimeContext] | None
] = contextvars.ContextVar("_vira_active_runtime_context", default=None)


class WorkflowRuntimeRegistry:
    """Context-isolated registry binding trusted runtime dependencies per invocation & thread_id.

    Uses `contextvars.ContextVar` inside `bind_context()` so concurrent async tasks and sync
    request threads on the same worker (even targeting the same `thread_id`) never overwrite
    or clear each other's runtime context, while preserving `set_context`/`clear_context`
    compatibility for isolated unit tests.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._registry_id = uuid.uuid4().hex
        self._entries: dict[str, TrustedRuntimeContext] = {}

    @contextlib.contextmanager
    def bind_context(self, thread_id: str, ctx: TrustedRuntimeContext) -> Iterator[None]:
        """Bind `ctx` strictly to the current execution context and `thread_id`."""
        clean_tid = thread_id.strip()
        if not clean_tid:
            raise ValueError("thread_id must not be empty")
        token = _ACTIVE_RUNTIME_CONTEXT.set((self._registry_id, clean_tid, ctx))
        try:
            yield
        finally:
            _ACTIVE_RUNTIME_CONTEXT.reset(token)

    def set_context(self, thread_id: str, ctx: TrustedRuntimeContext) -> None:
        with self._lock:
            self._entries[thread_id] = ctx

    def get_context(self, thread_id: str | None) -> TrustedRuntimeContext | None:
        if not thread_id:
            return None
        clean_tid = thread_id.strip()
        if not clean_tid:
            return None
        bound = _ACTIVE_RUNTIME_CONTEXT.get()
        if bound is not None:
            bound_reg_id, bound_tid, bound_ctx = bound
            if bound_reg_id == self._registry_id and bound_tid == clean_tid:
                return bound_ctx
        with self._lock:
            return self._entries.get(clean_tid)

    def clear_context(self, thread_id: str | None) -> None:
        if not thread_id:
            return
        with self._lock:
            self._entries.pop(thread_id, None)


class RefundWorkflowRequest(BaseModel):
    """Validated refund request payload accepted at Stage 1 of the full workflow."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order_id: int = Field(gt=0)
    transaction_id: int = Field(gt=0)
    refund_amount: Decimal = Field(gt=0, max_digits=10, decimal_places=2)
    refund_reason: str = Field(min_length=3, max_length=500)
    customer_id: int | None = Field(default=None, gt=0)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    customer_message: str | None = Field(default=None, max_length=2000)
    submitted_evidence: SubmittedEvidenceMetadata | None = None

    @model_validator(mode="after")
    def _validate_non_blank_strings(self) -> "RefundWorkflowRequest":
        if not self.refund_reason.strip() or len(self.refund_reason.strip()) < 3:
            raise ValueError("refund_reason must contain at least 3 non-whitespace characters")
        if self.idempotency_key is not None and not self.idempotency_key.strip():
            raise ValueError("idempotency_key must not be blank")
        return self


class HumanDecisionResumePayload(BaseModel):
    """Validated decision payload resumed after a human_review_node interrupt.

    Reviewer identity and authorization are NEVER taken from this payload; they
    are resolved exclusively from the trusted backend runtime context.
    """

    model_config = ConfigDict(extra="ignore")

    decision: Literal["approved", "rejected", "need_evidence"]
    comments: str | None = Field(default=None, max_length=500)


class EvidenceResumePayload(BaseModel):
    """Validated customer evidence payload resumed after an evidence_collection_node interrupt."""

    model_config = ConfigDict(extra="ignore")

    submitted_evidence: SubmittedEvidenceMetadata
    customer_message: str | None = Field(default=None, max_length=2000)
    refund_reason: str | None = Field(default=None, min_length=3, max_length=500)


class ReconciliationResumePayload(BaseModel):
    """Validated finance action payload resumed during Stage 7 manual reconciliation."""

    model_config = ConfigDict(extra="ignore")

    action: Literal["assign", "add_note", "verify_outcome", "escalate", "resolve"]
    note: str | None = Field(default=None, max_length=1000)
    verified_outcome: Literal["payment_succeeded", "payment_failed", "unknown"] | None = None
    decision: Literal[
        "payment_succeeded",
        "payment_failed",
        "unknown_escalate",
        "reject_reconciliation",
    ] | None = None
    gateway_reference: str | None = Field(default=None, max_length=128)
    escalation_reason: str | None = Field(default=None, max_length=500)


class ValidationStageResult(BaseModel):
    """Structured outcome of Stage 1 request ingestion and validation."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    errors: list[str] = Field(default_factory=list)
    ignored_untrusted_fields: list[str] = Field(default_factory=list)
    assigned_reviewer_id: str = "human_review_queue"
    validated_request: RefundWorkflowRequest | None = None


class ApprovalReviewSummary(BaseModel):
    """Advisory dossier prepared for human reviewers at the Stage 4->5 HITL boundary.

    Never approves, rejects, or executes refunds.
    """

    model_config = ConfigDict(extra="forbid")

    refund_id: int | None = None
    refund_status: str | None = None
    order_id: int | None = None
    transaction_id: int | None = None
    refund_amount: Decimal | None = None
    routing_decision: WorkflowRoutingDecision
    policy_compliant: bool | None = None
    fraud_risk_level: str | None = None
    duplicate_detected: bool | None = None
    duplicate_type: str | None = None
    evidence_status: str | None = None
    sentiment: str | None = None
    urgency: str | None = None
    escalation_recommended: bool = False
    incomplete_analysis: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    risk_signals: list[str] = Field(default_factory=list)
    requires_human_review: Literal[True] = True
    can_auto_approve: Literal[False] = False
    can_execute_refund: Literal[False] = False


class RefundWorkflowState(TypedDict):
    """Serializable LangGraph state for end-to-end refund workflow Stages 1–6 & 8.

    Never stores SQLAlchemy Sessions, API credentials, secrets, or ReviewerAuthorizer callables.
    """

    # Stage 1: Ingestion & validation
    raw_request: dict[str, Any]
    assigned_reviewer_id: str
    request_input: RefundWorkflowRequest | None
    validation_result: ValidationStageResult | None

    # Stage 2: Verification & immutable customer memory
    verification_result: OrderPaymentVerificationResult | None
    customer_history: CustomerRefundSnapshot | None
    agent_context: AgentContext | None
    idempotency_status: Literal["new", "replay", "conflict", "active_duplicate"] | None
    existing_refund_id: int | None
    existing_refund_status: str | None

    # Stage 3: Five-agent parallel subgraph outputs (disjoint keys matching AGENT_STATE_KEYS)
    policy_result: BaseAgentResult | None
    fraud_result: BaseAgentResult | None
    sentiment_result: BaseAgentResult | None
    duplicate_result: BaseAgentResult | None
    evidence_result: BaseAgentResult | None
    aggregated_analysis: AggregatedAgentAnalysis | None

    # Stage 4: Eligibility, single-pass persistence & routing
    eligibility_recommendation: EligibilityInputRecommendation | None
    eligibility_result: RefundEligibilityResult | None
    refund_processing_result: RefundProcessingResult | None
    refund_id: int | None
    refund_status: str | None
    routing_decision: WorkflowRoutingDecision | None
    approval_summary: ApprovalReviewSummary | None
    missing_information: list[str]
    workflow_status: WorkflowStatus
    status_message: str

    # Stage 5 & Stage 8: Mandatory HITL review & evidence collection
    human_decision: Literal["approved", "rejected", "need_evidence"] | None
    human_reviewer_id: str | None
    human_approval_id: int | None
    human_decision_comments: str | None
    approval_verified: bool
    evidence_request: dict[str, Any] | None

    # Stage 6: Payment execution & bounded retries (max 3 attempts enforced by DB + services)
    payment_attempts_count: int
    last_payment_result: PaymentExecutionResult | None
    last_retry_result: RetryManagementResult | None
    requires_manual_reconciliation: bool
    gateway_reference: str | None
    failure_reason: str | None

    # Stage 7: Manual reconciliation & finance escalation
    reconciliation_case_id: int | None
    reconciliation_status: str | None
    reconciliation_reason: str | None
    reconciliation_case: ReconciliationCaseResult | None
    finance_escalated: bool
    reconciliation_decision: str | None

    # Stage 9: Customer notifications, audit closure & customer memory analytics
    notifications_sent: list[NotificationResult]
    last_notification_result: NotificationResult | None
    notification_delivery_status: str | None
    audit_closed: bool
    customer_memory_summary: CustomerMemorySummary | None
    memory_updated: bool

    # Security flags (strictly enforced read-only / non-executing defaults)
    requires_human_review: bool
    can_auto_approve: bool
    can_execute_refund: bool

    # Reducers for execution tracing and isolated node errors
    graph_errors: Annotated[list[GraphErrorEntry], operator.add]
    executed_nodes: Annotated[list[str], operator.add]


_SENSITIVE_OR_UNTRUSTED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "db",
        "session",
        "engine",
        "authorizer",
        "reviewer_authorizer",
        "token",
        "auth_token",
        "api_key",
        "groq_api_key",
        "password",
        "secret",
    }
)


def create_initial_workflow_state(
    request: RefundWorkflowRequest | dict[str, Any],
    assigned_reviewer_id: str = "human_review_queue",
) -> RefundWorkflowState:
    """Create initial checkpoint-serializable workflow state without sessions or secrets."""

    if isinstance(request, RefundWorkflowRequest):
        raw_payload = request.model_dump()
    elif isinstance(request, dict):
        raw_payload = {
            k: v
            for k, v in request.items()
            if str(k).lower() not in _SENSITIVE_OR_UNTRUSTED_TOP_LEVEL_KEYS
        }
    else:
        raise TypeError("request must be a RefundWorkflowRequest or dict")

    return RefundWorkflowState(
        raw_request=raw_payload,
        assigned_reviewer_id=assigned_reviewer_id,
        request_input=None,
        validation_result=None,
        verification_result=None,
        customer_history=None,
        agent_context=None,
        idempotency_status=None,
        existing_refund_id=None,
        existing_refund_status=None,
        policy_result=None,
        fraud_result=None,
        sentiment_result=None,
        duplicate_result=None,
        evidence_result=None,
        aggregated_analysis=None,
        eligibility_recommendation=None,
        eligibility_result=None,
        refund_processing_result=None,
        refund_id=None,
        refund_status=None,
        routing_decision=None,
        approval_summary=None,
        missing_information=[],
        workflow_status="pending",
        status_message="Workflow initialized",
        human_decision=None,
        human_reviewer_id=None,
        human_approval_id=None,
        human_decision_comments=None,
        approval_verified=False,
        evidence_request=None,
        payment_attempts_count=0,
        last_payment_result=None,
        last_retry_result=None,
        requires_manual_reconciliation=False,
        gateway_reference=None,
        failure_reason=None,
        reconciliation_case_id=None,
        reconciliation_status=None,
        reconciliation_reason=None,
        reconciliation_case=None,
        finance_escalated=False,
        reconciliation_decision=None,
        notifications_sent=[],
        last_notification_result=None,
        notification_delivery_status=None,
        audit_closed=False,
        customer_memory_summary=None,
        memory_updated=False,
        requires_human_review=True,
        can_auto_approve=False,
        can_execute_refund=False,
        graph_errors=[],
        executed_nodes=[],
    )
