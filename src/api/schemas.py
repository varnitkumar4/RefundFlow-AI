from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.agents.base import SubmittedEvidenceMetadata


class APIErrorResponse(BaseModel):
    """Structured sanitized API error payload (never exposes stack traces or secrets)."""

    model_config = ConfigDict(extra="forbid")

    error_code: str
    message: str
    details: list[str] = Field(default_factory=list)


class CallerIdentityResponse(BaseModel):
    """Authenticated caller identity returned by GET /api/v1/auth/me (never exposes raw tokens)."""

    model_config = ConfigDict(extra="forbid")

    caller_id: str
    role: Literal["customer", "human_reviewer", "finance_reviewer", "admin"]
    roles: list[Literal["customer", "human_reviewer", "finance_reviewer", "admin"]] = Field(
        default_factory=list
    )
    customer_id: int | None = None
    reviewer_id: str | None = None
    is_dev_auth: bool = False

    @model_validator(mode="after")
    def _sync_roles(self) -> "CallerIdentityResponse":
        ordered: list[Literal["customer", "human_reviewer", "finance_reviewer", "admin"]] = []
        for item in self.roles or []:
            if item not in ordered:
                ordered.append(item)
        if self.role not in ordered:
            ordered.insert(0, self.role)
        self.roles = ordered
        return self


class HealthResponse(BaseModel):
    """Dependency readiness response without exposing DB URLs or local paths."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["healthy", "degraded", "unhealthy"]
    db_ok: bool
    chroma_ok: bool
    chroma_chunks: int = 0
    checkpointer_type: str


class RefundSubmitAPIRequest(BaseModel):
    """Validated customer refund request payload.

    Rejects extra fields so customer_id, reviewer_id, and approval booleans cannot be injected.
    """

    model_config = ConfigDict(extra="forbid")

    order_id: int = Field(gt=0)
    transaction_id: int = Field(gt=0)
    refund_amount: Decimal = Field(gt=0, max_digits=12, decimal_places=3)
    refund_reason: str = Field(min_length=3, max_length=500)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    customer_message: str | None = Field(default=None, max_length=2000)
    submitted_evidence: SubmittedEvidenceMetadata | None = None

    @model_validator(mode="after")
    def _validate_non_blank(self) -> "RefundSubmitAPIRequest":
        if len(self.refund_reason.strip()) < 3:
            raise ValueError("refund_reason must contain at least 3 non-whitespace characters")
        if self.idempotency_key is not None and not self.idempotency_key.strip():
            raise ValueError("idempotency_key must not be blank")
        return self


class WebhookRefundSubmitAPIRequest(BaseModel):
    """Validated signed-webhook refund ingestion payload (idempotency_key mandatory)."""

    model_config = ConfigDict(extra="forbid")

    customer_id: int = Field(gt=0)
    order_id: int = Field(gt=0)
    transaction_id: int = Field(gt=0)
    refund_amount: Decimal = Field(gt=0, max_digits=12, decimal_places=3)
    refund_reason: str = Field(min_length=3, max_length=500)
    idempotency_key: str = Field(min_length=1, max_length=128)
    customer_message: str | None = Field(default=None, max_length=2000)
    submitted_evidence: SubmittedEvidenceMetadata | None = None

    @model_validator(mode="after")
    def _validate_non_blank(self) -> "WebhookRefundSubmitAPIRequest":
        if len(self.refund_reason.strip()) < 3:
            raise ValueError("refund_reason must contain at least 3 non-whitespace characters")
        if not self.idempotency_key.strip():
            raise ValueError("idempotency_key must not be blank")
        return self


class EvidenceSubmissionAPIRequest(BaseModel):
    """Validated customer evidence submission payload for awaiting_evidence refunds."""

    model_config = ConfigDict(extra="forbid")

    submitted_evidence: SubmittedEvidenceMetadata
    customer_message: str | None = Field(default=None, max_length=2000)
    refund_reason: str | None = Field(default=None, min_length=3, max_length=500)


class EvidenceAttachmentMetadataResponse(BaseModel):
    """Sanitized metadata for a persisted evidence attachment (excludes binary BYTEA bytes)."""

    model_config = ConfigDict(extra="forbid")

    attachment_id: int
    refund_id: int
    customer_id: int
    filename: str
    content_type: str
    size_bytes: int
    sha256_hash: str
    uploaded_at: datetime


class EvidenceAttachmentListResponse(BaseModel):
    """Authenticated customer evidence attachment list for an owned refund."""

    model_config = ConfigDict(extra="forbid")

    refund_id: int
    attachments: list[EvidenceAttachmentMetadataResponse] = Field(default_factory=list)
    total: int = Field(ge=0)
    max_files_per_refund: int = Field(ge=1, le=5)


class RefundWorkflowResponse(BaseModel):
    """Sanitized customer-facing refund workflow response (no private fraud or reviewer notes)."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str | None = None
    refund_id: int | None = None
    order_id: int | None = None
    refund_status: str | None = None
    workflow_status: str
    routing_decision: str | None = None
    interrupted: bool = False
    requires_human_review: bool = True
    requires_manual_reconciliation: bool = False
    missing_information: list[str] = Field(default_factory=list)
    image_contents_verified: bool | None = None
    message: str
    can_auto_approve: Literal[False] = False
    can_execute_refund: Literal[False] = False


class RefundStatusResponse(BaseModel):
    """Customer-safe status response combining persisted DB record and optional checkpoint state."""

    model_config = ConfigDict(extra="forbid")

    refund_id: int
    order_id: int
    refund_status: str
    workflow_status: str | None = None
    thread_id: str | None = None
    checkpoint_available: bool
    interrupted: bool | None = None
    attempts_used: int = 0
    requires_human_review: bool
    requires_manual_reconciliation: bool
    missing_information: list[str] = Field(default_factory=list)
    message: str


class CustomerPaymentAttemptSummary(BaseModel):
    """Customer-safe summary of a payment attempt without internal gateway diagnostics."""

    model_config = ConfigDict(extra="forbid")

    attempt_number: int
    attempt_status: str


class CustomerNotificationSummary(BaseModel):
    """Customer-safe summary of sent customer notifications."""

    model_config = ConfigDict(extra="forbid")

    event_type: str
    delivery_status: str
    created_at: datetime
    delivered_at: datetime | None = None


class RefundDetailResponse(BaseModel):
    """Customer-safe refund details excluding internal fraud scores, finance notes, and secrets."""

    model_config = ConfigDict(extra="forbid")

    refund_id: int
    order_id: int
    refund_amount: Decimal
    refund_reason: str
    refund_status: str
    idempotency_key: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    checkpoint_available: bool = False
    payment_attempts: list[CustomerPaymentAttemptSummary] = Field(default_factory=list)
    notifications: list[CustomerNotificationSummary] = Field(default_factory=list)
    image_contents_verified: Literal[False] = False


# ---------------------------------------------------------------------------
# Phase 9 | API Milestone 2: Human Review & Manual Reconciliation Schemas
# ---------------------------------------------------------------------------


class ReviewContextSummary(BaseModel):
    """Structured non-sensitive agent findings & policy context for human reviewers."""

    model_config = ConfigDict(extra="forbid")

    routing_decision: str | None = None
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
    policy_references: list[str] = Field(default_factory=list)
    requires_human_review: Literal[True] = True
    can_auto_approve: Literal[False] = False
    can_execute_refund: Literal[False] = False


class ReviewQueueItemResponse(BaseModel):
    """Sanitized summary item for the reviewer queue list endpoint."""

    model_config = ConfigDict(extra="forbid")

    approval_id: int
    refund_id: int
    order_id: int
    refund_amount: Decimal
    refund_reason: str
    refund_status: str
    reviewer_id: str
    decision: str
    comments: str | None = None
    is_claimed: bool
    is_assigned_to_caller: bool
    attempts_used: int = 0
    thread_id: str | None = None
    checkpoint_available: bool = False
    review_context: ReviewContextSummary | None = None
    can_auto_approve: Literal[False] = False
    can_execute_refund: Literal[False] = False


class ReviewQueueListResponse(BaseModel):
    """Paginated human review queue list."""

    model_config = ConfigDict(extra="forbid")

    items: list[ReviewQueueItemResponse] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    has_more: bool


class ReviewDetailResponse(BaseModel):
    """Detailed reviewer dossier for a single approval item."""

    model_config = ConfigDict(extra="forbid")

    approval_id: int
    refund_id: int
    order_id: int
    refund_amount: Decimal
    refund_reason: str
    refund_status: str
    reviewer_id: str
    decision: str
    comments: str | None = None
    is_claimed: bool
    is_assigned_to_caller: bool
    attempts_used: int = 0
    payment_attempts: list[CustomerPaymentAttemptSummary] = Field(default_factory=list)
    thread_id: str | None = None
    checkpoint_available: bool = False
    interrupted: bool | None = None
    paused_at_human_review: bool | None = None
    workflow_status: str | None = None
    review_context: ReviewContextSummary | None = None
    evidence_attachments: list[EvidenceAttachmentMetadataResponse] = Field(default_factory=list)
    can_auto_approve: Literal[False] = False
    can_execute_refund: Literal[False] = False


class ClaimReviewAPIRequest(BaseModel):
    """Optional claim body; rejects spoofed reviewer_id or approval fields via extra='forbid'."""

    model_config = ConfigDict(extra="forbid")


class ClaimReviewResponse(BaseModel):
    """Structured response when claiming a queued human approval."""

    model_config = ConfigDict(extra="forbid")

    approval_id: int
    refund_id: int
    reviewer_id: str
    decision: str
    claimed: bool
    message: str


class ReviewDecisionAPIRequest(BaseModel):
    """Validated human reviewer decision payload; reviewer identity comes strictly from auth."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approved", "rejected", "need_evidence"]
    comments: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _validate_comments(self) -> "ReviewDecisionAPIRequest":
        if self.comments is not None and len(self.comments.strip()) == 0:
            raise ValueError("comments must not be blank whitespace when provided")
        return self


class ReviewDecisionResponse(BaseModel):
    """Structured result of an authorized reviewer decision and workflow resume."""

    model_config = ConfigDict(extra="forbid")

    approval_id: int
    refund_id: int
    thread_id: str | None = None
    reviewer_id: str
    decision: str
    refund_status: str
    workflow_status: str
    interrupted: bool = False
    approval_verified: bool = False
    payment_attempts_count: int = 0
    gateway_reference: str | None = None
    requires_manual_reconciliation: bool = False
    idempotent_replay: bool = False
    message: str
    can_auto_approve: Literal[False] = False
    can_execute_refund: Literal[False] = False


class ReconciliationAssignAPIRequest(BaseModel):
    """Optional assign body; finance reviewer identity comes strictly from auth."""

    model_config = ConfigDict(extra="forbid")


class ReconciliationNoteAPIRequest(BaseModel):
    """Validated investigation note payload for a reconciliation case."""

    model_config = ConfigDict(extra="forbid")

    note: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def _validate_note(self) -> "ReconciliationNoteAPIRequest":
        if not self.note.strip():
            raise ValueError("note must not be blank")
        return self


class ReconciliationVerifyOutcomeAPIRequest(BaseModel):
    """Validated gateway outcome verification payload."""

    model_config = ConfigDict(extra="forbid")

    verified_outcome: Literal["payment_succeeded", "payment_failed", "unknown"]
    gateway_reference: str | None = Field(default=None, min_length=1, max_length=128)
    note: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def _validate_fields(self) -> "ReconciliationVerifyOutcomeAPIRequest":
        if self.gateway_reference is not None and not self.gateway_reference.strip():
            raise ValueError("gateway_reference must not be blank")
        if self.note is not None and not self.note.strip():
            raise ValueError("note must not be blank")
        return self


class ReconciliationEscalateAPIRequest(BaseModel):
    """Validated finance escalation request payload."""

    model_config = ConfigDict(extra="forbid")

    escalation_reason: str = Field(min_length=3, max_length=500)

    @model_validator(mode="after")
    def _validate_reason(self) -> "ReconciliationEscalateAPIRequest":
        if len(self.escalation_reason.strip()) < 3:
            raise ValueError("escalation_reason must contain at least 3 non-whitespace characters")
        return self


class ReconciliationResolveAPIRequest(BaseModel):
    """Validated reconciliation case resolution payload."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal[
        "payment_succeeded",
        "payment_failed",
        "unknown_escalate",
        "reject_reconciliation",
    ]
    gateway_reference: str | None = Field(default=None, min_length=1, max_length=128)
    notes: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def _validate_fields(self) -> "ReconciliationResolveAPIRequest":
        if self.gateway_reference is not None and not self.gateway_reference.strip():
            raise ValueError("gateway_reference must not be blank")
        if self.notes is not None and not self.notes.strip():
            raise ValueError("notes must not be blank")
        return self


class ReconciliationAuditEventSummary(BaseModel):
    """Sanitized audit event summary for reconciliation case inspection."""

    model_config = ConfigDict(extra="forbid")

    log_id: int
    event_type: str
    description: str
    created_at: datetime


class ReconciliationCaseAPIResponse(BaseModel):
    """Structured reconciliation case summary/detail without internal credentials."""

    model_config = ConfigDict(extra="forbid")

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
    payment_attempts: list[CustomerPaymentAttemptSummary] = Field(default_factory=list)
    retry_permitted: bool = False
    checkpoint_available: bool = False
    interrupted: bool | None = None
    workflow_status: str | None = None
    execution_mode: Literal["workflow_resume", "service_reentry"] | None = None
    thread_id: str | None = None
    created_at: datetime
    updated_at: datetime
    message: str


class ReconciliationCaseDetailResponse(BaseModel):
    """Detailed reconciliation case view including audit events for the refund."""

    model_config = ConfigDict(extra="forbid")

    case: ReconciliationCaseAPIResponse
    audit_events: list[ReconciliationAuditEventSummary] = Field(default_factory=list)


class ReconciliationCaseListResponse(BaseModel):
    """Paginated reconciliation cases list."""

    model_config = ConfigDict(extra="forbid")

    items: list[ReconciliationCaseAPIResponse] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    has_more: bool


class LivenessResponse(BaseModel):
    """Process liveness response without exposing secrets or paths."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["alive"]
    service: str
    environment: str


class ReadinessResponse(BaseModel):
    """Detailed dependency readiness response without exposing DB URLs or credentials."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "not_ready"]
    db_ok: bool
    checkpointer_ok: bool
    checkpointer_type: str
    thread_store_ok: bool
    chroma_ok: bool
    chroma_chunks: int = 0
    auth_ok: bool
    rate_limiter_ok: bool
    pool_stats: dict[str, dict[str, int]] = Field(default_factory=dict)


class OperationalAlertSummary(BaseModel):
    """Sanitized operational alert record excluding customer PII and secrets."""

    model_config = ConfigDict(extra="forbid")

    alert_type: str
    severity: str
    dedup_key: str
    component: str
    summary: str
    refund_id: int | None = None
    case_id: int | None = None
    created_at: datetime
    delivery_status: str = "pending"
    delivery_attempts: int = 0
    occurrence_count: int = 1
    delivered_at: datetime | None = None
    last_error: str | None = None


class AlertRecoveryResponse(BaseModel):
    """Result of bounded outbox recovery for pending or failed operational alerts."""

    model_config = ConfigDict(extra="forbid")

    claimed_count: int = 0
    delivered_count: int = 0
    failed_count: int = 0
    exhausted_count: int = 0


class AgentMetricSummary(BaseModel):
    """Aggregate execution counts & failure rate for an AI analysis agent."""

    model_config = ConfigDict(extra="forbid")

    agent_name: str
    total_executions: int = 0
    failed_executions: int = 0
    failure_rate: float = 0.0


class OpsSummaryResponse(BaseModel):
    """Aggregate operational summary excluding customer names, emails, or request payloads."""

    model_config = ConfigDict(extra="forbid")

    environment: str
    auth_mode: str
    total_refunds: int = 0
    refund_status_counts: dict[str, int] = Field(default_factory=dict)
    pending_human_reviews: int = 0
    payment_attempt_counts: dict[str, int] = Field(default_factory=dict)
    reconciliation_status_counts: dict[str, int] = Field(default_factory=dict)
    overdue_reconciliation_count: int = 0
    notification_status_counts: dict[str, int] = Field(default_factory=dict)
    agent_metrics: list[AgentMetricSummary] = Field(default_factory=list)
    pool_stats: dict[str, dict[str, int]] = Field(default_factory=dict)
    recent_alerts: list[OperationalAlertSummary] = Field(default_factory=list)
    api_health: dict[str, object] = Field(default_factory=dict)


class RateLimitCleanupResponse(BaseModel):
    """Result of bounded multi-worker rate-limit table maintenance."""

    model_config = ConfigDict(extra="forbid")

    deleted_count: int
    cutoff_window: int
    batch_size: int
    skipped_locked: bool = False


class CustomerOrderPaymentItem(BaseModel):
    """Customer-safe summary of a payment transaction linked to a customer's order."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: int
    order_id: int
    payment_amount: Decimal
    currency: str | None = None
    payment_status: str
    payment_method: str
    eligible: bool
    eligibility_status: Literal[
        "eligible",
        "pending_payment",
        "already_refunded",
        "ineligible_payment_status",
        "ineligible_amount",
    ]
    eligibility_reason: str
    existing_refund_id: int | None = None
    existing_refund_status: str | None = None
    is_demo: bool = False
    demo_label: str | None = None


class CustomerOrderItem(BaseModel):
    """Customer-safe order summary with linked payments and refund eligibility."""

    model_config = ConfigDict(extra="forbid")

    order_id: int
    total_amount: Decimal
    has_eligible_payment: bool
    eligibility_status: Literal[
        "eligible",
        "pending_payment",
        "already_refunded",
        "ineligible_payment_status",
        "ineligible_amount",
        "no_payment",
    ]
    eligibility_reason: str
    is_demo: bool = False
    demo_label: str | None = None
    payments: list[CustomerOrderPaymentItem] = Field(default_factory=list)


class CustomerOrderListResponse(BaseModel):
    """Authenticated customer's orders scoped strictly to caller.customer_id."""

    model_config = ConfigDict(extra="forbid")

    customer_id: int
    orders: list[CustomerOrderItem] = Field(default_factory=list)
    total: int


class LogoutAuditResponse(BaseModel):
    """Sanitized confirmation for backend-verified logout or session-expiry recording."""

    model_config = ConfigDict(extra="forbid")

    recorded: bool = True
    event_type: Literal["logout", "session_expired"]
    caller_id: str


class LoginActivitySummaryResponse(BaseModel):
    """Aggregate authentication telemetry counts for the Operations Admin dashboard."""

    model_config = ConfigDict(extra="forbid")

    total_successful_logins: int = 0
    total_failed_logins: int = 0
    total_logouts: int = 0
    total_session_expiries: int = 0
    total_token_refreshes: int = 0
    recent_active_users_24h: int = 0


class LoginActivityItemResponse(BaseModel):
    """Sanitized login/session activity event excluding tokens, secrets, and raw headers."""

    model_config = ConfigDict(extra="forbid")

    event_id: int
    event_type: Literal[
        "login_success", "login_failure", "logout", "session_expired", "token_refresh"
    ]
    outcome: Literal["success", "failure"]
    caller_id: str | None = None
    customer_id: int | None = None
    reviewer_id: str | None = None
    display_name: str | None = None
    email: str | None = None
    role: str | None = None
    auth_provider: str
    failure_reason: str | None = None
    request_id: str | None = None
    occurred_at: datetime


class LoginActivityListResponse(BaseModel):
    """Paginated login activity response restricted strictly to authorized admin callers."""

    model_config = ConfigDict(extra="forbid")

    summary: LoginActivitySummaryResponse
    items: list[LoginActivityItemResponse] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    has_more: bool
