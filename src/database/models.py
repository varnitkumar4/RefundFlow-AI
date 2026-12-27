
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    Numeric,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


# Base class for all database models
class Base(DeclarativeBase):
    pass



class Customer(Base):
    __tablename__ = "customers"
    __table_args__ = (
        Index("uq_customers_lower_email", text("lower(email)"), unique=True),
    )

    customer_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    email: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False
    )

    oidc_sub: Mapped[str | None] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=True,
    )


class Order(Base):
    __tablename__ = "orders"

    order_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.customer_id"),
        nullable=False,
        index=True
    )

    total_amount: Mapped[Decimal] = mapped_column(
        Numeric(12, 3),
        nullable=False
    )




class PaymentTransaction(Base):
    __tablename__ = "payment_transactions"

    transaction_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.order_id"),
        nullable=False,
        index=True
    )

    payment_amount: Mapped[Decimal] = mapped_column(
        Numeric(12, 3),
        nullable=False
    )

    currency: Mapped[str | None] = mapped_column(
        String(3),
        nullable=True,
    )

    payment_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False
    )

    payment_method: Mapped[str] = mapped_column(
        String(50),
        nullable=False
    )

    provider_payment_id: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
        unique=True,
        index=True,
    )

    payment_provider: Mapped[str | None] = mapped_column(
        String(40),
        nullable=True,
    )




class RefundRequest(Base):
    __tablename__ = "refund_requests"

    __table_args__ = (
        Index(
            "uq_active_refund_per_transaction",
            "transaction_id",
            unique=True,
            postgresql_where=text("refund_status <> 'rejected'"),
        ),
    )

    refund_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.order_id"),
        nullable=False,
        index=True
    )

    transaction_id: Mapped[int] = mapped_column(
        ForeignKey("payment_transactions.transaction_id"),
        nullable=False
    )

    refund_amount: Mapped[Decimal] = mapped_column(
        Numeric(12, 3),
        nullable=False
    )

    refund_reason: Mapped[str] = mapped_column(
        String(500),
        nullable=False
    )

    refund_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="pending"
    )

    idempotency_key: Mapped[str | None] = mapped_column(
        String(128),
        unique=True,
        index=True,
        nullable=True
    )




class HumanApproval(Base):
    __tablename__ = "human_approvals"

    approval_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    refund_id: Mapped[int] = mapped_column(
        ForeignKey("refund_requests.refund_id"),
        nullable=False,
        index=True
    )

    reviewer_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    decision: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="pending"
    )

    comments: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True
    )




class PaymentAttempt(Base):
    __tablename__ = "payment_attempts"

    __table_args__ = (
        CheckConstraint(
            "attempt_number BETWEEN 1 AND 3",
            name="check_payment_attempt_number"
        ),
        UniqueConstraint(
            "refund_id",
            "attempt_number",
            name="uq_refund_attempt_number"
        ),
    )

    attempt_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    refund_id: Mapped[int] = mapped_column(
        ForeignKey("refund_requests.refund_id"),
        nullable=False,
        index=True
    )

    attempt_number: Mapped[int] = mapped_column(
        nullable=False
    )

    attempt_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False
    )

    failure_reason: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True
    )

    gateway_reference: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
        index=True,
    )

    provider_name: Mapped[str | None] = mapped_column(
        String(40),
        nullable=True,
    )




from datetime import datetime

from sqlalchemy import DateTime, func


class AuditLog(Base):
    __tablename__ = "audit_logs"

    log_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    refund_id: Mapped[int | None] = mapped_column(
        ForeignKey("refund_requests.refund_id"),
        nullable=True,
        index=True
    )

    event_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    description: Mapped[str] = mapped_column(
        String(1000),
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )


class ReconciliationCase(Base):
    __tablename__ = "reconciliation_cases"

    __table_args__ = (
        Index(
            "uq_active_reconciliation_per_refund",
            "refund_id",
            unique=True,
            postgresql_where=text(
                "reconciliation_status NOT IN ('resolved', 'rejected')"
            ),
        ),
    )

    case_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    refund_id: Mapped[int] = mapped_column(
        ForeignKey("refund_requests.refund_id"),
        nullable=False,
        index=True
    )

    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.order_id"),
        nullable=False,
        index=True
    )

    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.customer_id"),
        nullable=False,
        index=True
    )

    reconciliation_reason: Mapped[str] = mapped_column(
        String(60),
        nullable=False
    )

    reconciliation_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="open"
    )

    assigned_reviewer_id: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    gateway_reference: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True
    )

    investigation_notes: Mapped[str | None] = mapped_column(
        String(2000),
        nullable=True
    )

    verified_outcome: Mapped[str | None] = mapped_column(
        String(40),
        nullable=True
    )

    resolution_decision: Mapped[str | None] = mapped_column(
        String(40),
        nullable=True
    )

    resolved_by: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False
    )


class Notification(Base):
    __tablename__ = "notifications"

    notification_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    refund_id: Mapped[int] = mapped_column(
        ForeignKey("refund_requests.refund_id"),
        nullable=False,
        index=True
    )

    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.customer_id"),
        nullable=False,
        index=True
    )

    event_type: Mapped[str] = mapped_column(
        String(80),
        nullable=False,
        index=True
    )

    idempotency_key: Mapped[str] = mapped_column(
        String(160),
        unique=True,
        nullable=False,
        index=True
    )

    recipient: Mapped[str] = mapped_column(
        String(255),
        nullable=False
    )

    subject: Mapped[str] = mapped_column(
        String(255),
        nullable=False
    )

    message: Mapped[str] = mapped_column(
        String(2000),
        nullable=False
    )

    delivery_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="pending"
    )

    provider_reference: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True
    )

    failure_reason: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    delivered_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True
    )


class WorkflowThread(Base):
    """Durable mapping between workflow thread_id and refund lifecycle metadata.

    Stores non-sensitive correlation metadata only (never stores credentials,
    tokens, DB sessions, provider instances, or serialized state payloads).
    """

    __tablename__ = "workflow_threads"

    thread_id: Mapped[str] = mapped_column(
        String(128),
        primary_key=True,
        index=True,
    )

    refund_id: Mapped[int | None] = mapped_column(
        ForeignKey("refund_requests.refund_id", ondelete="CASCADE"),
        nullable=True,
        unique=True,
        index=True,
    )

    customer_id: Mapped[int | None] = mapped_column(
        ForeignKey("customers.customer_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    idempotency_key: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
        unique=True,
        index=True,
    )

    workflow_status: Mapped[str] = mapped_column(
        String(60),
        nullable=False,
        default="pending",
    )

    routing_decision: Mapped[str | None] = mapped_column(
        String(60),
        nullable=True,
    )

    checkpoint_ref: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class APIRateLimit(Base):
    """Shared fixed-window rate-limit counter table for multi-worker FastAPI deployments."""

    __tablename__ = "api_rate_limits"

    rate_key: Mapped[str] = mapped_column(
        String(160),
        primary_key=True,
    )

    window_start: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
    )

    request_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class OpsMetricAggregate(Base):
    """Cross-worker PostgreSQL metric aggregation store with low-cardinality labels only."""

    __tablename__ = "ops_metric_aggregates"

    metric_kind: Mapped[str] = mapped_column(
        String(20),
        primary_key=True,
    )

    metric_name: Mapped[str] = mapped_column(
        String(120),
        primary_key=True,
    )

    labels_key: Mapped[str] = mapped_column(
        String(512),
        primary_key=True,
    )

    labels_json: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
        default="[]",
    )

    counter_value: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
    )

    hist_count: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
        default=0,
    )

    hist_sum: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
    )

    buckets_json: Mapped[str] = mapped_column(
        String(1024),
        nullable=False,
        default="[]",
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
        index=True,
    )


class OperationalAlertRecord(Base):
    """Durable cross-worker operational alerts enforcing DB-level dedup_key uniqueness."""

    __tablename__ = "operational_alerts"

    alert_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True,
    )

    alert_type: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    severity: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    dedup_key: Mapped[str] = mapped_column(
        String(180),
        unique=True,
        nullable=False,
        index=True,
    )

    component: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    summary: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
    )

    refund_id: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        index=True,
    )

    case_id: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    occurrence_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    delivery_status: Mapped[str] = mapped_column(
        String(24),
        nullable=False,
        default="pending",
        index=True,
    )

    delivery_attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    max_delivery_attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=5,
    )

    next_retry_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )

    claimed_by: Mapped[str | None] = mapped_column(
        String(80),
        nullable=True,
    )

    claimed_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )

    delivered_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    last_error: Mapped[str | None] = mapped_column(
        String(300),
        nullable=True,
    )


class WebhookEventRecord(Base):
    """Durable deduplication ledger for inbound provider webhook events (e.g., Razorpay)."""

    __tablename__ = "webhook_events"

    provider: Mapped[str] = mapped_column(
        String(40),
        primary_key=True,
    )

    event_id: Mapped[str] = mapped_column(
        String(160),
        primary_key=True,
    )

    event_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
    )

    payload_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    refund_id: Mapped[int | None] = mapped_column(
        ForeignKey("refund_requests.refund_id"),
        nullable=True,
        index=True,
    )

    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class LoginActivityEvent(Base):
    """Append-only authentication & session lifecycle audit log (never stores credentials)."""

    __tablename__ = "login_activity_events"

    __table_args__ = (
        CheckConstraint(
            "event_type IN ('login_success', 'login_failure', 'logout', 'session_expired', 'token_refresh')",
            name="ck_login_activity_event_type",
        ),
        CheckConstraint(
            "outcome IN ('success', 'failure')",
            name="ck_login_activity_outcome",
        ),
        Index(
            "ix_login_activity_occurred_event",
            "occurred_at",
            "event_type",
        ),
        Index(
            "ix_login_activity_lower_email",
            text("lower(email)"),
        ),
    )

    event_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True,
    )

    event_type: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
        index=True,
    )

    outcome: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        index=True,
    )

    caller_id: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        index=True,
    )

    customer_id: Mapped[int | None] = mapped_column(
        ForeignKey("customers.customer_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    reviewer_id: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    email: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        index=True,
    )

    display_name: Mapped[str | None] = mapped_column(
        String(120),
        nullable=True,
    )

    role: Mapped[str | None] = mapped_column(
        String(40),
        nullable=True,
        index=True,
    )

    auth_provider: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
        default="unknown",
    )

    failure_reason: Mapped[str | None] = mapped_column(
        String(120),
        nullable=True,
    )

    request_id: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
        index=True,
    )

    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )


class EvidenceAttachment(Base):
    """Persistent customer evidence attachment stored in PostgreSQL BYTEA with deferred binary column."""

    __tablename__ = "evidence_attachments"

    __table_args__ = (
        CheckConstraint(
            "size_bytes > 0 AND size_bytes <= 5242880",
            name="ck_evidence_attachments_size_bytes",
        ),
        CheckConstraint(
            "content_type IN ('image/png', 'image/jpeg', 'image/webp', 'application/pdf')",
            name="ck_evidence_attachments_content_type",
        ),
        CheckConstraint(
            "length(sha256_hash) = 64",
            name="ck_evidence_attachments_sha256_len",
        ),
        UniqueConstraint(
            "refund_id",
            "sha256_hash",
            name="uq_evidence_attachments_refund_sha256",
        ),
        Index(
            "ix_evidence_attachments_refund_uploaded",
            "refund_id",
            "uploaded_at",
        ),
    )

    attachment_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True,
    )

    refund_id: Mapped[int] = mapped_column(
        ForeignKey("refund_requests.refund_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.customer_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    content_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    size_bytes: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    sha256_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    file_content: Mapped[bytes] = mapped_column(
        LargeBinary,
        nullable=False,
        deferred=True,
    )

    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )
