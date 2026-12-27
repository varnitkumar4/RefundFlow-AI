"""Privacy classification, policy-gated customer anonymization, and bounded retention maintenance."""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import hashlib
import re
import struct
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import inspect, or_, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.crud.approval import ReviewerAuthorizer, _validate_human_reviewer_identity
from src.database.crud.customer import anonymized_oidc_sub_tombstone, get_customer_by_id
from src.database.models import (
    AuditLog,
    Customer,
    HumanApproval,
    LoginActivityEvent,
    Notification,
    OperationalAlertRecord,
    Order,
    PaymentAttempt,
    PaymentTransaction,
    ReconciliationCase,
    RefundRequest,
    WorkflowThread,
)
from src.services.audit_service import record_audit_event
from src.utils.logger import get_logger, sanitize_log_text

logger = get_logger(__name__)

EVENT_CUSTOMER_ANONYMIZATION_DRY_RUN = "CUSTOMER_ANONYMIZATION_DRY_RUN"
EVENT_CUSTOMER_PII_ANONYMIZED = "CUSTOMER_PII_ANONYMIZED"
EVENT_CUSTOMER_ANONYMIZATION_DENIED = "CUSTOMER_ANONYMIZATION_DENIED"
EVENT_CHECKPOINT_RETENTION_DRY_RUN = "CHECKPOINT_RETENTION_DRY_RUN"
EVENT_CHECKPOINT_RETENTION_PRUNED = "CHECKPOINT_RETENTION_PRUNED"
EVENT_ALERT_RETENTION_DRY_RUN = "ALERT_RETENTION_DRY_RUN"
EVENT_ALERT_RETENTION_PRUNED = "ALERT_RETENTION_PRUNED"

TERMINAL_REFUND_STATUSES: frozenset[str] = frozenset(
    {"executed", "completed", "refunded", "rejected"}
)
CLOSED_RECONCILIATION_STATUSES: frozenset[str] = frozenset({"resolved", "rejected"})
TERMINAL_WORKFLOW_STATUSES: frozenset[str] = frozenset(
    {
        "payment_succeeded",
        "rejected",
        "reconciliation_resolved",
        "completed",
        "duplicate_blocked",
        "idempotency_conflict",
        "verification_failed",
        "invalid_request",
        "escalated_to_finance",
    }
)
_REDACTED_EMAIL_DOMAIN = "@redacted.invalid"

RetentionCategory = Literal[
    "customer_profile",
    "refund_operational",
    "financial_ledger",
    "immutable_audit",
    "workflow_checkpoint",
    "operational_alert",
    "rate_limit_transient",
    "metrics_aggregate",
    "static_policy_rag",
    "runtime_logs",
    "database_backup",
]


class TablePrivacyClassification(BaseModel):
    """Privacy & retention classification entry for a VIRA AI storage component."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    storage_name: str
    category: RetentionCategory
    contains_direct_pii: bool
    contains_contact_details: bool
    contains_free_text: bool
    contains_evidence_metadata: bool
    contains_payment_references: bool
    contains_financial_audit_data: bool
    contains_workflow_snapshots: bool
    sensitive_fields: tuple[str, ...]
    anonymizable_on_approved_request: bool
    deletable_after_retention: bool
    notes: str


DATA_CLASSIFICATION_INVENTORY: tuple[TablePrivacyClassification, ...] = (
    TablePrivacyClassification(
        storage_name="customers",
        category="customer_profile",
        contains_direct_pii=True,
        contains_contact_details=True,
        contains_free_text=False,
        contains_evidence_metadata=False,
        contains_payment_references=False,
        contains_financial_audit_data=False,
        contains_workflow_snapshots=False,
        sensitive_fields=("name", "email", "oidc_sub"),
        anonymizable_on_approved_request=True,
        deletable_after_retention=False,
        notes="Replace direct identifiers in-place after terminal closure & legal approval; never drop FK target.",
    ),
    TablePrivacyClassification(
        storage_name="orders",
        category="financial_ledger",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=False,
        contains_evidence_metadata=False,
        contains_payment_references=False,
        contains_financial_audit_data=True,
        contains_workflow_snapshots=False,
        sensitive_fields=(),
        anonymizable_on_approved_request=False,
        deletable_after_retention=False,
        notes="Immutable financial ledger record linked by customer_id.",
    ),
    TablePrivacyClassification(
        storage_name="payment_transactions",
        category="financial_ledger",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=False,
        contains_evidence_metadata=False,
        contains_payment_references=True,
        contains_financial_audit_data=True,
        contains_workflow_snapshots=False,
        sensitive_fields=(),
        anonymizable_on_approved_request=False,
        deletable_after_retention=False,
        notes="Stores payment amount, status, and method only (no raw card/PAN data).",
    ),
    TablePrivacyClassification(
        storage_name="refund_requests",
        category="refund_operational",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=True,
        contains_evidence_metadata=False,
        contains_payment_references=False,
        contains_financial_audit_data=True,
        contains_workflow_snapshots=False,
        sensitive_fields=("refund_reason",),
        anonymizable_on_approved_request=False,
        deletable_after_retention=False,
        notes="Core financial refund ledger; preserved for financial reconciliation and compliance.",
    ),
    TablePrivacyClassification(
        storage_name="human_approvals",
        category="financial_ledger",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=True,
        contains_evidence_metadata=False,
        contains_payment_references=False,
        contains_financial_audit_data=True,
        contains_workflow_snapshots=False,
        sensitive_fields=("reviewer_id", "comments"),
        anonymizable_on_approved_request=False,
        deletable_after_retention=False,
        notes="Preserves mandatory human-in-the-loop authorization provenance.",
    ),
    TablePrivacyClassification(
        storage_name="payment_attempts",
        category="financial_ledger",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=False,
        contains_evidence_metadata=False,
        contains_payment_references=True,
        contains_financial_audit_data=True,
        contains_workflow_snapshots=False,
        sensitive_fields=(),
        anonymizable_on_approved_request=False,
        deletable_after_retention=False,
        notes="Immutable payout attempt history enforcing maximum 3 attempts.",
    ),
    TablePrivacyClassification(
        storage_name="reconciliation_cases",
        category="financial_ledger",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=True,
        contains_evidence_metadata=False,
        contains_payment_references=True,
        contains_financial_audit_data=True,
        contains_workflow_snapshots=False,
        sensitive_fields=("gateway_reference", "investigation_notes", "resolved_by"),
        anonymizable_on_approved_request=False,
        deletable_after_retention=False,
        notes="Finance settlement & escalation ledger.",
    ),
    TablePrivacyClassification(
        storage_name="audit_logs",
        category="immutable_audit",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=True,
        contains_evidence_metadata=False,
        contains_payment_references=False,
        contains_financial_audit_data=True,
        contains_workflow_snapshots=False,
        sensitive_fields=("description",),
        anonymizable_on_approved_request=False,
        deletable_after_retention=False,
        notes="Append-only financial & security audit history.",
    ),
    TablePrivacyClassification(
        storage_name="login_activity_events",
        category="immutable_audit",
        contains_direct_pii=True,
        contains_contact_details=True,
        contains_free_text=False,
        contains_evidence_metadata=False,
        contains_payment_references=False,
        contains_financial_audit_data=False,
        contains_workflow_snapshots=False,
        sensitive_fields=("email", "display_name", "caller_id"),
        anonymizable_on_approved_request=True,
        deletable_after_retention=False,
        notes="Append-only authentication audit trail; redacts email/display_name on approved anonymization while preserving event counts and outcomes.",
    ),
    TablePrivacyClassification(
        storage_name="notifications",
        category="refund_operational",
        contains_direct_pii=True,
        contains_contact_details=True,
        contains_free_text=True,
        contains_evidence_metadata=False,
        contains_payment_references=True,
        contains_financial_audit_data=False,
        contains_workflow_snapshots=False,
        sensitive_fields=("recipient", "message"),
        anonymizable_on_approved_request=True,
        deletable_after_retention=False,
        notes="Email recipient & body redacted on approved anonymization while preserving delivery audit.",
    ),
    TablePrivacyClassification(
        storage_name="workflow_threads",
        category="workflow_checkpoint",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=False,
        contains_evidence_metadata=False,
        contains_payment_references=False,
        contains_financial_audit_data=False,
        contains_workflow_snapshots=False,
        sensitive_fields=("idempotency_key",),
        anonymizable_on_approved_request=False,
        deletable_after_retention=True,
        notes="Thread correlation metadata pruned together with expired terminal checkpoints.",
    ),
    TablePrivacyClassification(
        storage_name="langgraph_checkpoints",
        category="workflow_checkpoint",
        contains_direct_pii=True,
        contains_contact_details=False,
        contains_free_text=True,
        contains_evidence_metadata=True,
        contains_payment_references=True,
        contains_financial_audit_data=False,
        contains_workflow_snapshots=True,
        sensitive_fields=("checkpoints", "checkpoint_blobs", "checkpoint_writes"),
        anonymizable_on_approved_request=True,
        deletable_after_retention=True,
        notes="Stores serialized RefundWorkflowState; prune only for closed terminal threads after retention.",
    ),
    TablePrivacyClassification(
        storage_name="api_rate_limits",
        category="rate_limit_transient",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=False,
        contains_evidence_metadata=False,
        contains_payment_references=False,
        contains_financial_audit_data=False,
        contains_workflow_snapshots=False,
        sensitive_fields=("rate_key",),
        anonymizable_on_approved_request=False,
        deletable_after_retention=True,
        notes="Stores hashed token digest or client IP; bounded window cleanup already enforced.",
    ),
    TablePrivacyClassification(
        storage_name="operational_alerts",
        category="operational_alert",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=True,
        contains_evidence_metadata=False,
        contains_payment_references=False,
        contains_financial_audit_data=False,
        contains_workflow_snapshots=False,
        sensitive_fields=("summary", "last_error"),
        anonymizable_on_approved_request=False,
        deletable_after_retention=True,
        notes="Emails/secrets redacted before storage; delivered/permanent-failed alerts prunable after retention.",
    ),
    TablePrivacyClassification(
        storage_name="ops_metric_aggregates",
        category="metrics_aggregate",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=False,
        contains_evidence_metadata=False,
        contains_payment_references=False,
        contains_financial_audit_data=False,
        contains_workflow_snapshots=False,
        sensitive_fields=(),
        anonymizable_on_approved_request=False,
        deletable_after_retention=False,
        notes="Strictly low-cardinality counters and histograms; PII labels prohibited.",
    ),
    TablePrivacyClassification(
        storage_name="chromadb_policies",
        category="static_policy_rag",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=False,
        contains_evidence_metadata=False,
        contains_payment_references=False,
        contains_financial_audit_data=False,
        contains_workflow_snapshots=False,
        sensitive_fields=(),
        anonymizable_on_approved_request=False,
        deletable_after_retention=False,
        notes="Indexed sample Markdown policy documents only; zero customer records.",
    ),
    TablePrivacyClassification(
        storage_name="runtime_logs",
        category="runtime_logs",
        contains_direct_pii=False,
        contains_contact_details=False,
        contains_free_text=False,
        contains_evidence_metadata=False,
        contains_payment_references=False,
        contains_financial_audit_data=False,
        contains_workflow_snapshots=False,
        sensitive_fields=("logs/vira_ai.log",),
        anonymizable_on_approved_request=False,
        deletable_after_retention=True,
        notes="Sanitized via CorrelationSanitizingFilter (redacts secrets/emails); rotate externally.",
    ),
)


def get_data_classification_inventory() -> tuple[TablePrivacyClassification, ...]:
    """Return the complete storage privacy classification inventory."""
    return DATA_CLASSIFICATION_INVENTORY


class RetentionPolicyConfig(BaseModel):
    """Configurable data retention policy requiring explicit company/legal approval.

    All day counts are operational placeholders pending formal legal/tax approval.
    Financial ledger records and append-only audit logs are structurally locked
    (`preserve_financial_ledger=True`, `preserve_audit_logs=True`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    legal_policy_approved: bool = False
    policy_reference: str = Field(
        default="PENDING_COMPANY_LEGAL_APPROVAL", min_length=3, max_length=128
    )
    customer_profile_anonymize_after_days: int | None = Field(default=90, ge=1, le=3650)
    resolved_checkpoint_prune_after_days: int | None = Field(default=30, ge=1, le=3650)
    operational_alert_retention_days: int | None = Field(default=90, ge=1, le=3650)
    rate_limit_retention_seconds: int = Field(default=3600, ge=60, le=604800)
    backup_retention_days: int = Field(default=14, ge=1, le=3650)
    free_text_anonymization_mode: Literal[
        "preserve_with_restricted_access",
        "redact_pii_patterns",
        "redact_full",
    ] = "preserve_with_restricted_access"
    preserve_financial_ledger: Literal[True] = True
    preserve_audit_logs: Literal[True] = True

    @model_validator(mode="after")
    def _validate_policy_invariants(self) -> "RetentionPolicyConfig":
        if not self.policy_reference.strip():
            raise ValueError("policy_reference must not be blank")
        return self


class AnonymizationEligibilityResult(BaseModel):
    """Read-only assessment determining if customer PII can be safely anonymized."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    customer_id: int
    exists: bool
    already_anonymized: bool
    eligible: bool
    blocking_reasons: list[str] = Field(default_factory=list)
    active_refund_ids: list[int] = Field(default_factory=list)
    active_reconciliation_case_ids: list[int] = Field(default_factory=list)
    active_thread_ids: list[str] = Field(default_factory=list)
    total_orders: int = 0
    total_refunds: int = 0
    total_notifications: int = 0


class CustomerAnonymizationResult(BaseModel):
    """Structured result for dry-run or approved customer PII anonymization."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    customer_id: int
    dry_run: bool
    executed: bool
    already_anonymized: bool = False
    anonymized_name_preview: str
    anonymized_email_preview: str
    notifications_targeted: int = 0
    free_text_fields_redacted: int = 0
    terminal_threads_targeted: int = 0
    financial_records_preserved: int = 0
    audit_logs_preserved: int = 0
    message: str


class RetentionCleanupResult(BaseModel):
    """Structured result for bounded cross-worker checkpoint or alert cleanup."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target: Literal["workflow_checkpoints", "operational_alerts"]
    dry_run: bool
    executed: bool
    skipped_locked: bool = False
    eligible_count: int = 0
    pruned_count: int = 0
    cutoff_timestamp: datetime
    batch_size: int
    message: str


_PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[\s\-.]?)?(?:\(?\d{3}\)?[\s\-.]?)\d{3}[\s\-.]?\d{4}\b")


def is_customer_anonymized(customer: Customer) -> bool:
    return (customer.email or "").strip().lower().endswith(_REDACTED_EMAIL_DOMAIN)


def _anonymized_identity_for_customer(customer_id: int) -> tuple[str, str]:
    digest = hashlib.sha256(f"vira-anon-{customer_id}".encode("utf-8")).hexdigest()[:12]
    return (
        f"Anonymized Customer {customer_id}",
        f"anonymized-{customer_id}-{digest}{_REDACTED_EMAIL_DOMAIN}",
    )


def _scrub_customer_pii_in_text(
    text_val: str | None,
    *,
    original_name: str,
    original_email: str,
    max_length: int,
) -> tuple[str | None, bool]:
    """Scrub customer emails, phone numbers, and known direct identifiers from free text."""
    if text_val is None or not text_val.strip():
        return text_val, False
    updated = sanitize_log_text(text_val, redact_emails=True, max_length=max_length)
    updated = _PHONE_PATTERN.sub("[REDACTED_PHONE]", updated)
    clean_email = (original_email or "").strip()
    if clean_email and not clean_email.lower().endswith(_REDACTED_EMAIL_DOMAIN):
        updated = re.sub(re.escape(clean_email), "[REDACTED_EMAIL]", updated, flags=re.IGNORECASE)
    clean_name = (original_name or "").strip()
    if len(clean_name) >= 3 and not clean_name.startswith("Anonymized Customer "):
        updated = re.sub(
            rf"(?<!\w){re.escape(clean_name)}(?!\w)",
            "[REDACTED_NAME]",
            updated,
            flags=re.IGNORECASE,
        )
    updated = updated[:max_length]
    return updated, updated != text_val


def _collect_customer_workflow_threads(
    db: Session,
    *,
    customer_id: int,
    refund_ids: list[int],
) -> list[WorkflowThread]:
    if refund_ids:
        return (
            db.query(WorkflowThread)
            .filter(
                or_(
                    WorkflowThread.customer_id == customer_id,
                    WorkflowThread.refund_id.in_(refund_ids),
                )
            )
            .all()
        )
    return (
        db.query(WorkflowThread)
        .filter(WorkflowThread.customer_id == customer_id)
        .all()
    )


def evaluate_customer_anonymization_eligibility(
    db: Session,
    customer_id: int,
) -> AnonymizationEligibilityResult:
    """Verify no active refunds, open reconciliation cases, or active workflows block anonymization."""
    if customer_id <= 0:
        raise ValueError("customer_id must be a positive integer")

    customer = get_customer_by_id(db, customer_id)
    if customer is None:
        return AnonymizationEligibilityResult(
            customer_id=customer_id,
            exists=False,
            already_anonymized=False,
            eligible=False,
            blocking_reasons=[f"Customer {customer_id} does not exist."],
        )

    already_anon = is_customer_anonymized(customer)
    orders = db.query(Order).filter(Order.customer_id == customer_id).all()
    order_ids = [o.order_id for o in orders]

    refunds: list[RefundRequest] = (
        db.query(RefundRequest).filter(RefundRequest.order_id.in_(order_ids)).all()
        if order_ids
        else []
    )
    refund_ids = [r.refund_id for r in refunds]
    active_refund_ids = [
        r.refund_id
        for r in refunds
        if (r.refund_status or "").strip().lower() not in TERMINAL_REFUND_STATUSES
    ]

    cases = (
        db.query(ReconciliationCase)
        .filter(ReconciliationCase.customer_id == customer_id)
        .all()
    )
    active_case_ids = [
        c.case_id
        for c in cases
        if (c.reconciliation_status or "").strip().lower()
        not in CLOSED_RECONCILIATION_STATUSES
    ]

    threads = _collect_customer_workflow_threads(
        db,
        customer_id=customer_id,
        refund_ids=refund_ids,
    )
    active_thread_ids = [
        t.thread_id
        for t in threads
        if (t.workflow_status or "").strip().lower() not in TERMINAL_WORKFLOW_STATUSES
    ]

    notifications_count = int(
        db.query(Notification).filter(Notification.customer_id == customer_id).count()
    )

    blocking: list[str] = []
    if already_anon:
        blocking.append("Customer PII is already anonymized.")
    if active_refund_ids:
        blocking.append(
            f"Customer has {len(active_refund_ids)} active or non-terminal refund(s): {active_refund_ids}"
        )
    if active_case_ids:
        blocking.append(
            f"Customer has {len(active_case_ids)} unresolved reconciliation case(s): {active_case_ids}"
        )
    if active_thread_ids:
        blocking.append(
            f"Customer has {len(active_thread_ids)} active workflow thread(s)."
        )

    return AnonymizationEligibilityResult(
        customer_id=customer_id,
        exists=True,
        already_anonymized=already_anon,
        eligible=len(blocking) == 0,
        blocking_reasons=blocking,
        active_refund_ids=active_refund_ids,
        active_reconciliation_case_ids=active_case_ids,
        active_thread_ids=active_thread_ids,
        total_orders=len(orders),
        total_refunds=len(refunds),
        total_notifications=notifications_count,
    )


def _delete_langgraph_thread_checkpoints(db: Session, thread_ids: list[str]) -> int:
    """Atomically delete serialized workflow snapshots for terminal threads.

    Inspects table existence up front (for lightweight test schemas lacking PostgresSaver
    tables) rather than swallowing real SQL errors inside an active transaction.
    """
    if not thread_ids:
        return 0
    inspector = inspect(db.get_bind())
    cp_tables = tuple(
        tbl
        for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints")
        if inspector.has_table(tbl)
    )
    deleted_threads = 0
    for tid in thread_ids:
        for table_name in cp_tables:
            db.execute(
                text(f"DELETE FROM {table_name} WHERE thread_id = :tid"),
                {"tid": tid},
            )
        wt = (
            db.query(WorkflowThread)
            .filter(WorkflowThread.thread_id == tid)
            .first()
        )
        if wt is not None:
            db.delete(wt)
            deleted_threads += 1
    return deleted_threads


def anonymize_customer_pii(
    db: Session,
    *,
    customer_id: int,
    actor_id: str | None,
    authorizer: ReviewerAuthorizer | None,
    policy_config: RetentionPolicyConfig | None = None,
    dry_run: bool = True,
    prune_terminal_checkpoints: bool = True,
) -> CustomerAnonymizationResult:
    """Safely anonymize direct customer PII while preserving financial ledgers & audit logs.

    Enforces:
    - Non-AI human authorization via `authorizer`.
    - Active/pending/reconciliation workflow blocking.
    - Non-dry-run execution strictly requires `policy_config.legal_policy_approved=True`.
    - Explicit configurable free-text handling (`free_text_anonymization_mode`).
    - Notification `recipient`, `subject`, and `message` redaction.
    - Atomic commit/rollback across customer updates, checkpoint cleanup, and audit logging.
    """
    if not actor_id:
        raise PermissionError("Authorized actor identity is required for customer anonymization.")
    normalized_actor = _validate_human_reviewer_identity(actor_id)
    if authorizer is None or not authorizer(normalized_actor):
        record_audit_event(
            db,
            event_type=EVENT_CUSTOMER_ANONYMIZATION_DENIED,
            description=f"Unauthorized anonymization attempt by '{normalized_actor}' for customer_id={customer_id}",
            refund_id=None,
        )
        raise PermissionError(
            f"Actor '{normalized_actor}' is not authorized to perform privacy lifecycle actions."
        )

    cfg = policy_config or RetentionPolicyConfig()
    if not dry_run and not cfg.legal_policy_approved:
        raise PermissionError(
            "Non-dry-run customer anonymization is blocked until RetentionPolicyConfig.legal_policy_approved=True."
        )

    anon_name, anon_email = _anonymized_identity_for_customer(customer_id)

    try:
        locked_cust = (
            db.query(Customer)
            .filter(Customer.customer_id == customer_id)
            .with_for_update()
            .first()
        )
        eligibility = evaluate_customer_anonymization_eligibility(db, customer_id)
        if not eligibility.exists or locked_cust is None:
            raise ValueError(f"Customer {customer_id} does not exist")

        orders = db.query(Order).filter(Order.customer_id == customer_id).all()
        order_ids = [o.order_id for o in orders]
        refunds = (
            db.query(RefundRequest).filter(RefundRequest.order_id.in_(order_ids)).all()
            if order_ids
            else []
        )
        refund_ids = [r.refund_id for r in refunds]
        approvals = (
            db.query(HumanApproval).filter(HumanApproval.refund_id.in_(refund_ids)).all()
            if refund_ids
            else []
        )
        cases = (
            db.query(ReconciliationCase)
            .filter(ReconciliationCase.customer_id == customer_id)
            .all()
        )
        payments_count = (
            int(db.query(PaymentTransaction).filter(PaymentTransaction.order_id.in_(order_ids)).count())
            if order_ids
            else 0
        )
        attempts_count = (
            int(db.query(PaymentAttempt).filter(PaymentAttempt.refund_id.in_(refund_ids)).count())
            if refund_ids
            else 0
        )
        audits_count = (
            int(db.query(AuditLog).filter(AuditLog.refund_id.in_(refund_ids)).count())
            if refund_ids
            else 0
        )
        financial_count = len(orders) + payments_count + len(refunds) + attempts_count

        if not eligibility.eligible:
            if eligibility.already_anonymized:
                return CustomerAnonymizationResult(
                    customer_id=customer_id,
                    dry_run=dry_run,
                    executed=False,
                    already_anonymized=True,
                    anonymized_name_preview=locked_cust.name,
                    anonymized_email_preview=locked_cust.email,
                    financial_records_preserved=financial_count,
                    audit_logs_preserved=audits_count,
                    message="Customer PII is already anonymized.",
                )
            raise ValueError(
                "Cannot anonymize customer PII: " + "; ".join(eligibility.blocking_reasons)
            )

        notifications = (
            db.query(Notification)
            .filter(Notification.customer_id == customer_id)
            .all()
        )
        login_filter = LoginActivityEvent.customer_id == customer_id
        if locked_cust.oidc_sub:
            login_filter = or_(
                LoginActivityEvent.customer_id == customer_id,
                LoginActivityEvent.caller_id == locked_cust.oidc_sub,
            )
        login_events = db.query(LoginActivityEvent).filter(login_filter).all()
        threads = _collect_customer_workflow_threads(
            db,
            customer_id=customer_id,
            refund_ids=refund_ids,
        )
        terminal_tids = [t.thread_id for t in threads]

        planned_free_text_count = 0
        if cfg.free_text_anonymization_mode == "redact_full":
            planned_free_text_count = len(refunds)
        elif cfg.free_text_anonymization_mode == "redact_pii_patterns":
            for r in refunds:
                _, changed = _scrub_customer_pii_in_text(
                    r.refund_reason,
                    original_name=locked_cust.name,
                    original_email=locked_cust.email,
                    max_length=500,
                )
                if changed:
                    planned_free_text_count += 1
            for ap in approvals:
                _, changed = _scrub_customer_pii_in_text(
                    ap.comments,
                    original_name=locked_cust.name,
                    original_email=locked_cust.email,
                    max_length=500,
                )
                if changed:
                    planned_free_text_count += 1
            for rc in cases:
                _, changed = _scrub_customer_pii_in_text(
                    rc.investigation_notes,
                    original_name=locked_cust.name,
                    original_email=locked_cust.email,
                    max_length=2000,
                )
                if changed:
                    planned_free_text_count += 1

        if dry_run:
            db.rollback()
            record_audit_event(
                db,
                event_type=EVENT_CUSTOMER_ANONYMIZATION_DRY_RUN,
                description=(
                    f"Dry-run anonymization checked by '{normalized_actor}' for customer_id={customer_id}: "
                    f"notifications={len(notifications)}, free_text={planned_free_text_count}, "
                    f"threads={len(terminal_tids)}, financial_preserved={financial_count}, "
                    f"free_text_mode={cfg.free_text_anonymization_mode}, policy_ref={cfg.policy_reference}"
                ),
                refund_id=None,
            )
            return CustomerAnonymizationResult(
                customer_id=customer_id,
                dry_run=True,
                executed=False,
                anonymized_name_preview=anon_name,
                anonymized_email_preview=anon_email,
                notifications_targeted=len(notifications),
                free_text_fields_redacted=planned_free_text_count,
                terminal_threads_targeted=len(terminal_tids),
                financial_records_preserved=financial_count,
                audit_logs_preserved=audits_count,
                message="Dry-run completed; zero database records modified.",
            )

        orig_name = locked_cust.name
        orig_email = locked_cust.email
        locked_cust.name = anon_name
        locked_cust.email = anon_email
        locked_cust.oidc_sub = anonymized_oidc_sub_tombstone(locked_cust.oidc_sub)

        for notif in notifications:
            notif.recipient = anon_email
            notif.subject = f"[REDACTED Notification #{notif.notification_id} - {notif.event_type}]"
            notif.message = f"[REDACTED per privacy policy {cfg.policy_reference}]"

        for ev in login_events:
            if ev.email is not None:
                ev.email = anon_email
            if ev.display_name is not None:
                ev.display_name = anon_name
            if ev.caller_id and not ev.caller_id.startswith("redacted:"):
                ev.caller_id = locked_cust.oidc_sub

        redacted_free_text = 0
        if cfg.free_text_anonymization_mode == "redact_full":
            for r in refunds:
                r.refund_reason = f"[REDACTED per privacy policy {cfg.policy_reference}]"
                redacted_free_text += 1
            for ap in approvals:
                scrubbed, changed = _scrub_customer_pii_in_text(
                    ap.comments,
                    original_name=orig_name,
                    original_email=orig_email,
                    max_length=500,
                )
                if changed and scrubbed is not None:
                    ap.comments = scrubbed
                    redacted_free_text += 1
            for rc in cases:
                scrubbed, changed = _scrub_customer_pii_in_text(
                    rc.investigation_notes,
                    original_name=orig_name,
                    original_email=orig_email,
                    max_length=2000,
                )
                if changed and scrubbed is not None:
                    rc.investigation_notes = scrubbed
                    redacted_free_text += 1
        elif cfg.free_text_anonymization_mode == "redact_pii_patterns":
            for r in refunds:
                scrubbed, changed = _scrub_customer_pii_in_text(
                    r.refund_reason,
                    original_name=orig_name,
                    original_email=orig_email,
                    max_length=500,
                )
                if changed and scrubbed is not None:
                    r.refund_reason = scrubbed
                    redacted_free_text += 1
            for ap in approvals:
                scrubbed, changed = _scrub_customer_pii_in_text(
                    ap.comments,
                    original_name=orig_name,
                    original_email=orig_email,
                    max_length=500,
                )
                if changed and scrubbed is not None:
                    ap.comments = scrubbed
                    redacted_free_text += 1
            for rc in cases:
                scrubbed, changed = _scrub_customer_pii_in_text(
                    rc.investigation_notes,
                    original_name=orig_name,
                    original_email=orig_email,
                    max_length=2000,
                )
                if changed and scrubbed is not None:
                    rc.investigation_notes = scrubbed
                    redacted_free_text += 1

        pruned_threads = 0
        if prune_terminal_checkpoints and terminal_tids:
            pruned_threads = _delete_langgraph_thread_checkpoints(db, terminal_tids)

        db.add(
            AuditLog(
                refund_id=None,
                event_type=EVENT_CUSTOMER_PII_ANONYMIZED,
                description=(
                    f"Customer PII anonymized by '{normalized_actor}' for customer_id={customer_id} "
                    f"(notifications_redacted={len(notifications)}, free_text_redacted={redacted_free_text}, "
                    f"threads_pruned={pruned_threads}, financial_preserved={financial_count}, "
                    f"free_text_mode={cfg.free_text_anonymization_mode}, policy_ref={cfg.policy_reference})"
                )[:1000],
            )
        )
        db.commit()
        return CustomerAnonymizationResult(
            customer_id=customer_id,
            dry_run=False,
            executed=True,
            anonymized_name_preview=anon_name,
            anonymized_email_preview=anon_email,
            notifications_targeted=len(notifications),
            free_text_fields_redacted=redacted_free_text,
            terminal_threads_targeted=pruned_threads,
            financial_records_preserved=financial_count,
            audit_logs_preserved=audits_count,
            message="Customer direct PII anonymized; financial ledgers and audit logs preserved.",
        )
    except Exception:
        db.rollback()
        logger.exception("Transaction rolled back during customer anonymization for customer_id=%s", customer_id)
        raise


def _acquire_pg_advisory_lock(session_factory: Callable[[], Session], lock_name: str):
    lock_key = struct.unpack(
        ">q", hashlib.sha256(lock_name.encode("utf-8")).digest()[:8]
    )[0]
    probe_db = session_factory()
    bind = None
    try:
        bind = probe_db.get_bind()
    finally:
        probe_db.close()

    dialect_name = getattr(getattr(bind, "dialect", None), "name", "")
    if dialect_name == "postgresql" and bind is not None and hasattr(bind, "connect"):
        conn = bind.connect().execution_options(isolation_level="AUTOCOMMIT")
        acquired = bool(
            conn.execute(
                text("SELECT pg_try_advisory_lock(:lock_key)"),
                {"lock_key": lock_key},
            ).scalar()
        )
        return conn, lock_key, acquired, True
    return None, lock_key, True, False


def _release_pg_advisory_lock(conn: Any, lock_key: int, acquired: bool) -> None:
    if conn is not None:
        if acquired:
            try:
                conn.execute(
                    text("SELECT pg_advisory_unlock(:lock_key)"),
                    {"lock_key": lock_key},
                )
            except Exception:
                pass
        conn.close()


def cleanup_terminal_workflow_checkpoints(
    *,
    session_factory: Callable[[], Session],
    actor_id: str | None,
    authorizer: ReviewerAuthorizer | None,
    policy_config: RetentionPolicyConfig | None = None,
    batch_size: int = 100,
    dry_run: bool = True,
    now_fn: Callable[[], datetime] | None = None,
) -> RetentionCleanupResult:
    """Prune expired checkpoints strictly for closed terminal refunds under cross-worker lock."""
    if not actor_id:
        raise PermissionError("Authorized actor identity is required for retention maintenance.")
    normalized_actor = _validate_human_reviewer_identity(actor_id)
    if authorizer is None or not authorizer(normalized_actor):
        raise PermissionError(f"Actor '{normalized_actor}' is not authorized for retention maintenance.")

    cfg = policy_config or RetentionPolicyConfig()
    if not dry_run and not cfg.legal_policy_approved:
        raise PermissionError(
            "Non-dry-run checkpoint retention pruning requires RetentionPolicyConfig.legal_policy_approved=True."
        )

    days = cfg.resolved_checkpoint_prune_after_days
    if days is None:
        raise ValueError("resolved_checkpoint_prune_after_days must be configured for checkpoint cleanup.")

    safe_batch = max(1, min(1000, int(batch_size)))
    now_dt = (now_fn or (lambda: datetime.now(timezone.utc)))()
    cutoff = now_dt - timedelta(days=days)

    conn, lock_key, acquired, is_pg = _acquire_pg_advisory_lock(
        session_factory, "vira-checkpoint-retention-cleanup"
    )
    try:
        if is_pg and not acquired:
            return RetentionCleanupResult(
                target="workflow_checkpoints",
                dry_run=dry_run,
                executed=False,
                skipped_locked=True,
                cutoff_timestamp=cutoff,
                batch_size=safe_batch,
                message="Skipped cleanup because another worker holds the retention advisory lock.",
            )

        db = session_factory()
        try:
            # Eligible ONLY when workflow is terminal, updated before cutoff,
            # refund is in a terminal state, and no unresolved reconciliation case exists.
            rows = (
                db.query(WorkflowThread)
                .join(RefundRequest, WorkflowThread.refund_id == RefundRequest.refund_id)
                .filter(
                    WorkflowThread.updated_at < cutoff,
                    WorkflowThread.workflow_status.in_(tuple(TERMINAL_WORKFLOW_STATUSES)),
                    RefundRequest.refund_status.in_(tuple(TERMINAL_REFUND_STATUSES)),
                )
                .order_by(WorkflowThread.updated_at.asc())
                .limit(safe_batch)
                .all()
            )
            eligible_tids: list[str] = []
            for wt in rows:
                open_case = (
                    db.query(ReconciliationCase)
                    .filter(
                        ReconciliationCase.refund_id == wt.refund_id,
                        ReconciliationCase.reconciliation_status.notin_(
                            tuple(CLOSED_RECONCILIATION_STATUSES)
                        ),
                    )
                    .first()
                )
                if open_case is None:
                    eligible_tids.append(wt.thread_id)

            if dry_run:
                record_audit_event(
                    db,
                    event_type=EVENT_CHECKPOINT_RETENTION_DRY_RUN,
                    description=(
                        f"Dry-run checkpoint cleanup by '{normalized_actor}': "
                        f"eligible={len(eligible_tids)}, cutoff={cutoff.isoformat()}"
                    ),
                    refund_id=None,
                )
                return RetentionCleanupResult(
                    target="workflow_checkpoints",
                    dry_run=True,
                    executed=False,
                    eligible_count=len(eligible_tids),
                    pruned_count=0,
                    cutoff_timestamp=cutoff,
                    batch_size=safe_batch,
                    message="Dry-run completed; zero workflow checkpoints modified.",
                )

            pruned = _delete_langgraph_thread_checkpoints(db, eligible_tids)
            db.add(
                AuditLog(
                    refund_id=None,
                    event_type=EVENT_CHECKPOINT_RETENTION_PRUNED,
                    description=(
                        f"Pruned {pruned} terminal workflow checkpoint(s) by '{normalized_actor}' "
                        f"(cutoff={cutoff.isoformat()}, policy_ref={cfg.policy_reference})"
                    )[:1000],
                )
            )
            db.commit()
            return RetentionCleanupResult(
                target="workflow_checkpoints",
                dry_run=False,
                executed=True,
                eligible_count=len(eligible_tids),
                pruned_count=pruned,
                cutoff_timestamp=cutoff,
                batch_size=safe_batch,
                message=f"Pruned {pruned} expired terminal workflow checkpoint(s).",
            )
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
    finally:
        _release_pg_advisory_lock(conn, lock_key, acquired)


def cleanup_expired_operational_alerts(
    *,
    session_factory: Callable[[], Session],
    actor_id: str | None,
    authorizer: ReviewerAuthorizer | None,
    policy_config: RetentionPolicyConfig | None = None,
    batch_size: int = 100,
    dry_run: bool = True,
    now_fn: Callable[[], datetime] | None = None,
) -> RetentionCleanupResult:
    """Prune expired terminal operational alerts (`delivered`/`failed_permanent`) safely."""
    if not actor_id:
        raise PermissionError("Authorized actor identity is required for alert retention maintenance.")
    normalized_actor = _validate_human_reviewer_identity(actor_id)
    if authorizer is None or not authorizer(normalized_actor):
        raise PermissionError(f"Actor '{normalized_actor}' is not authorized for alert retention maintenance.")

    cfg = policy_config or RetentionPolicyConfig()
    if not dry_run and not cfg.legal_policy_approved:
        raise PermissionError(
            "Non-dry-run operational alert retention pruning requires RetentionPolicyConfig.legal_policy_approved=True."
        )

    days = cfg.operational_alert_retention_days
    if days is None:
        raise ValueError("operational_alert_retention_days must be configured for alert cleanup.")

    safe_batch = max(1, min(1000, int(batch_size)))
    now_dt = (now_fn or (lambda: datetime.now(timezone.utc)))()
    cutoff = now_dt - timedelta(days=days)

    conn, lock_key, acquired, is_pg = _acquire_pg_advisory_lock(
        session_factory, "vira-alert-retention-cleanup"
    )
    try:
        if is_pg and not acquired:
            return RetentionCleanupResult(
                target="operational_alerts",
                dry_run=dry_run,
                executed=False,
                skipped_locked=True,
                cutoff_timestamp=cutoff,
                batch_size=safe_batch,
                message="Skipped alert cleanup because another worker holds the advisory lock.",
            )

        db = session_factory()
        try:
            eligible_rows = (
                db.query(OperationalAlertRecord)
                .filter(
                    OperationalAlertRecord.created_at < cutoff,
                    OperationalAlertRecord.delivery_status.in_(("delivered", "failed_permanent")),
                )
                .order_by(OperationalAlertRecord.created_at.asc())
                .limit(safe_batch)
                .all()
            )
            eligible_ids = [row.alert_id for row in eligible_rows]

            if dry_run:
                record_audit_event(
                    db,
                    event_type=EVENT_ALERT_RETENTION_DRY_RUN,
                    description=(
                        f"Dry-run alert retention check by '{normalized_actor}': "
                        f"eligible={len(eligible_ids)}, cutoff={cutoff.isoformat()}"
                    ),
                    refund_id=None,
                )
                return RetentionCleanupResult(
                    target="operational_alerts",
                    dry_run=True,
                    executed=False,
                    eligible_count=len(eligible_ids),
                    pruned_count=0,
                    cutoff_timestamp=cutoff,
                    batch_size=safe_batch,
                    message="Dry-run completed; zero operational alerts modified.",
                )

            pruned = 0
            if eligible_ids:
                pruned = int(
                    db.query(OperationalAlertRecord)
                    .filter(OperationalAlertRecord.alert_id.in_(eligible_ids))
                    .delete(synchronize_session=False)
                )

            db.add(
                AuditLog(
                    refund_id=None,
                    event_type=EVENT_ALERT_RETENTION_PRUNED,
                    description=(
                        f"Pruned {pruned} terminal operational alert(s) by '{normalized_actor}' "
                        f"(cutoff={cutoff.isoformat()}, policy_ref={cfg.policy_reference})"
                    )[:1000],
                )
            )
            db.commit()
            return RetentionCleanupResult(
                target="operational_alerts",
                dry_run=False,
                executed=True,
                eligible_count=len(eligible_ids),
                pruned_count=pruned,
                cutoff_timestamp=cutoff,
                batch_size=safe_batch,
                message=f"Pruned {pruned} expired terminal operational alert(s).",
            )
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
    finally:
        _release_pg_advisory_lock(conn, lock_key, acquired)
