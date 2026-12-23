from collections.abc import Callable
from datetime import datetime, timezone
from decimal import Decimal
import time
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.config.settings import is_placeholder_secret, validate_external_https_url
from src.database.crud.approval import get_approvals_by_refund_id
from src.database.crud.customer import get_customer_by_id
from src.database.crud.order import get_order_by_id
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import get_refund_by_id
from src.database.models import Notification, ReconciliationCase
from src.services.audit_service import record_audit_event
from src.utils.logger import (
    get_correlation_context,
    get_logger,
    log_operation,
    sanitize_exception_message,
    sanitize_log_text,
)
from src.utils.metrics import metrics_registry

logger = get_logger(__name__)

NotificationEventType = Literal[
    "REFUND_REQUEST_RECEIVED",
    "REFUND_PENDING_APPROVAL",
    "REFUND_AWAITING_EVIDENCE",
    "REFUND_APPROVED",
    "REFUND_REJECTED",
    "PAYMENT_EXECUTION_SUCCEEDED",
    "PAYMENT_EXECUTION_FAILED",
    "PAYMENT_RETRY_AVAILABLE",
    "PAYMENT_RETRY_EXHAUSTED",
    "MANUAL_RECONCILIATION_REQUIRED",
    "FINANCE_ESCALATION",
    "REFUND_COMPLETED",
]

ALLOWED_NOTIFICATION_EVENTS = frozenset(
    {
        "REFUND_REQUEST_RECEIVED",
        "REFUND_PENDING_APPROVAL",
        "REFUND_AWAITING_EVIDENCE",
        "REFUND_APPROVED",
        "REFUND_REJECTED",
        "PAYMENT_EXECUTION_SUCCEEDED",
        "PAYMENT_EXECUTION_FAILED",
        "PAYMENT_RETRY_AVAILABLE",
        "PAYMENT_RETRY_EXHAUSTED",
        "MANUAL_RECONCILIATION_REQUIRED",
        "FINANCE_ESCALATION",
        "REFUND_COMPLETED",
    }
)

_AMBIGUOUS_DELIVERY_STATUSES = frozenset(
    {"unknown", "pending", "timeout", "ambiguous", "indeterminate"}
)

EVENT_CUSTOMER_NOTIFICATION_CREATED = "CUSTOMER_NOTIFICATION_CREATED"
EVENT_CUSTOMER_NOTIFICATION_DELIVERED = "CUSTOMER_NOTIFICATION_DELIVERED"
EVENT_CUSTOMER_NOTIFICATION_FAILED = "CUSTOMER_NOTIFICATION_FAILED"
EVENT_CUSTOMER_NOTIFICATION_DUPLICATE_BLOCKED = "CUSTOMER_NOTIFICATION_DUPLICATE_BLOCKED"


class NotificationProviderError(RuntimeError):
    """Raised when a notification provider encounters a simulated transport error."""


class NotificationRequest(BaseModel):
    """Sanitized email payload sent to a notification provider."""

    refund_id: int = Field(gt=0)
    event_type: NotificationEventType
    idempotency_key: str = Field(min_length=1, max_length=160)
    recipient: str = Field(min_length=3, max_length=255)
    subject: str = Field(min_length=1, max_length=255)
    message: str = Field(min_length=1, max_length=2000)


class OperationalAlertEmail(BaseModel):
    """Sanitized internal operations alert email payload decoupled from customer notifications."""

    refund_id: int | None = Field(default=None, ge=0)
    event_type: str = Field(min_length=1, max_length=80)
    idempotency_key: str = Field(min_length=1, max_length=160)
    recipient: str = Field(min_length=3, max_length=255)
    subject: str = Field(min_length=1, max_length=255)
    message: str = Field(min_length=1, max_length=2000)


class NotificationDeliveryResult(BaseModel):
    """Structured delivery outcome returned by a notification provider."""

    success: bool
    provider_status: str
    provider_reference: str | None = None
    failure_reason: str | None = None


class NotificationResult(BaseModel):
    """Structured result for persisted customer notifications."""

    notification_id: int
    refund_id: int
    customer_id: int
    event_type: str
    idempotency_key: str
    recipient: str
    subject: str
    message: str
    delivery_status: str
    provider_reference: str | None = None
    failure_reason: str | None = None
    created_at: datetime
    delivered_at: datetime | None = None
    is_duplicate: bool = False
    is_new_notification: bool = True
    status_message: str = ""


class NotificationProvider(Protocol):
    """Interface for customer email notification delivery adapters."""

    def send_email(
        self, request: NotificationRequest | OperationalAlertEmail
    ) -> NotificationDeliveryResult:
        """Send an email notification and return a structured delivery result."""
        ...


class EmailProviderConfig(BaseModel):
    """Validated configuration contract for an external HTTP email delivery provider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_url: str
    api_key: str = Field(repr=False)
    from_address: str
    timeout_seconds: float = Field(default=10.0, gt=0.0, le=120.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    allow_localhost_http: bool = False

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        return validate_external_https_url(
            value,
            name="EMAIL_PROVIDER_BASE_URL",
            allow_localhost_http=True,
        )

    @field_validator("api_key")
    @classmethod
    def _validate_api_key(cls, value: str) -> str:
        if is_placeholder_secret(value):
            raise ValueError("EMAIL_PROVIDER_API_KEY must be a non-empty valid credential")
        return value.strip()

    @field_validator("from_address")
    @classmethod
    def _validate_from_address(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if not _is_valid_email(cleaned):
            raise ValueError("EMAIL_FROM_ADDRESS must be a valid email address")
        return cleaned

    def model_post_init(self, __context: object) -> None:
        validate_external_https_url(
            self.base_url,
            name="EMAIL_PROVIDER_BASE_URL",
            allow_localhost_http=self.allow_localhost_http,
        )


class HTTPEmailNotificationProvider:
    """Production HTTP email adapter contract with bounded retries, idempotency, and PII protection."""

    def __init__(
        self,
        config: EmailProviderConfig,
        *,
        httpx_client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config
        self._injected_client = httpx_client
        self._transport = transport

    def _open_client(self) -> tuple[httpx.Client, bool]:
        if self._injected_client is not None:
            return self._injected_client, False
        kwargs: dict[str, object] = {
            "timeout": self.config.timeout_seconds,
            "follow_redirects": False,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.Client(**kwargs), True  # type: ignore[arg-type]

    def _headers(self, idempotency_key: str) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Idempotency-Key": idempotency_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        corr = get_correlation_context()
        if corr.get("request_id"):
            headers["X-Request-ID"] = str(corr["request_id"])
        return headers

    def _scrub(self, text: str) -> str:
        cleaned = sanitize_log_text(text, redact_emails=True, max_length=400)
        if self.config.api_key and self.config.api_key in cleaned:
            cleaned = cleaned.replace(self.config.api_key, "[REDACTED]")
        return cleaned

    def _record_failure_observability(
        self,
        *,
        outcome: str,
        duration_ms: float,
        request: NotificationRequest | OperationalAlertEmail,
        reason: str,
    ) -> None:
        safe_reason = self._scrub(reason)
        try:
            metrics_registry.record_external_provider_call(
                provider="email",
                operation="send",
                outcome=outcome,
                duration_ms=duration_ms,
            )
            log_operation(
                logger,
                30,
                f"HTTP email delivery {outcome} for event={request.event_type}: {safe_reason}",
                operation="email_send",
                outcome=outcome,
                duration_ms=duration_ms,
                refund_id=request.refund_id,
            )
            if not str(request.event_type).startswith("OPS_ALERT_"):
                from src.services.alerting import alert_manager

                alert_manager.emit_alert(
                    alert_type="NOTIFICATION_DELIVERY_FAILED",
                    severity="warning",
                    dedup_key=f"email-provider:{request.idempotency_key}:{outcome}",
                    component="notification_service.http",
                    summary=f"External email delivery {outcome} ({request.event_type}): {safe_reason}",
                    refund_id=request.refund_id,
                )
        except Exception:
            pass

    def send_email(
        self, request: NotificationRequest | OperationalAlertEmail
    ) -> NotificationDeliveryResult:
        """Deliver an email payload using bounded retries (never duplicating without Idempotency-Key)."""
        if not isinstance(request, (NotificationRequest, OperationalAlertEmail)):
            request = NotificationRequest.model_validate(request)
        if not _is_valid_email(request.recipient):
            return NotificationDeliveryResult(
                success=False,
                provider_status="failed",
                provider_reference=None,
                failure_reason="Invalid recipient email address",
            )

        payload = {
            "from": self.config.from_address,
            "to": request.recipient.strip(),
            "subject": request.subject,
            "text": request.message,
            "metadata": {
                "refund_id": request.refund_id,
                "event_type": request.event_type,
                "idempotency_key": request.idempotency_key,
            },
        }
        url = f"{self.config.base_url}/messages"
        headers = self._headers(request.idempotency_key)
        total_attempts = 1 + self.config.max_retries
        start = time.perf_counter()

        for attempt_idx in range(total_attempts):
            client, should_close = self._open_client()
            try:
                resp = client.post(url, json=payload, headers=headers)
                duration_ms = (time.perf_counter() - start) * 1000.0
                code = int(resp.status_code)

                if code in {401, 403}:
                    reason = f"Email provider authentication failed (HTTP {code})"
                    self._record_failure_observability(
                        outcome="authentication_error",
                        duration_ms=duration_ms,
                        request=request,
                        reason=reason,
                    )
                    return NotificationDeliveryResult(
                        success=False,
                        provider_status="failed",
                        provider_reference=None,
                        failure_reason=reason,
                    )

                if code in {400, 422}:
                    reason = f"Email provider rejected message payload (HTTP {code})"
                    self._record_failure_observability(
                        outcome="rejected",
                        duration_ms=duration_ms,
                        request=request,
                        reason=reason,
                    )
                    return NotificationDeliveryResult(
                        success=False,
                        provider_status="failed",
                        provider_reference=None,
                        failure_reason=reason,
                    )

                if code in {429, 500, 502, 503, 504}:
                    outcome = "rate_limited" if code == 429 else "outage"
                    if attempt_idx + 1 < total_attempts:
                        logger.warning(
                            "Email provider HTTP %s (%s) on attempt %s/%s; retrying with Idempotency-Key.",
                            code,
                            outcome,
                            attempt_idx + 1,
                            total_attempts,
                        )
                        continue
                    reason = f"Email provider {outcome} after {total_attempts} attempt(s) (HTTP {code})"
                    self._record_failure_observability(
                        outcome=outcome,
                        duration_ms=duration_ms,
                        request=request,
                        reason=reason,
                    )
                    return NotificationDeliveryResult(
                        success=False,
                        provider_status="failed",
                        provider_reference=None,
                        failure_reason=reason,
                    )

                if code in {200, 201, 202}:
                    try:
                        body = resp.json()
                    except Exception:
                        reason = f"Email provider returned malformed JSON (HTTP {code})"
                        self._record_failure_observability(
                            outcome="malformed_response",
                            duration_ms=duration_ms,
                            request=request,
                            reason=reason,
                        )
                        return NotificationDeliveryResult(
                            success=False,
                            provider_status="unknown",
                            provider_reference=None,
                            failure_reason=reason,
                        )
                    if not isinstance(body, dict):
                        reason = "Email provider response JSON must be an object"
                        self._record_failure_observability(
                            outcome="malformed_response",
                            duration_ms=duration_ms,
                            request=request,
                            reason=reason,
                        )
                        return NotificationDeliveryResult(
                            success=False,
                            provider_status="unknown",
                            provider_reference=None,
                            failure_reason=reason,
                        )
                    ref = body.get("provider_reference") or body.get("message_id") or body.get("id")
                    clean_ref = str(ref).strip()[:128] if isinstance(ref, str) and ref.strip() else None
                    raw_status = str(body.get("status") or "delivered").strip().lower()
                    if clean_ref is None or raw_status in _AMBIGUOUS_DELIVERY_STATUSES:
                        reason = "Email provider response missing reference or returned ambiguous status"
                        self._record_failure_observability(
                            outcome="unknown",
                            duration_ms=duration_ms,
                            request=request,
                            reason=reason,
                        )
                        return NotificationDeliveryResult(
                            success=False,
                            provider_status="unknown",
                            provider_reference=clean_ref,
                            failure_reason=reason,
                        )
                    try:
                        metrics_registry.record_external_provider_call(
                            provider="email",
                            operation="send",
                            outcome="success",
                            duration_ms=duration_ms,
                        )
                        log_operation(
                            logger,
                            20,
                            f"HTTP email delivery succeeded for event={request.event_type}",
                            operation="email_send",
                            outcome="success",
                            duration_ms=duration_ms,
                            refund_id=request.refund_id,
                        )
                    except Exception:
                        pass
                    return NotificationDeliveryResult(
                        success=True,
                        provider_status="delivered",
                        provider_reference=clean_ref,
                        failure_reason=None,
                    )

                reason = f"Unexpected HTTP status {code} from email provider"
                self._record_failure_observability(
                    outcome="unknown",
                    duration_ms=duration_ms,
                    request=request,
                    reason=reason,
                )
                return NotificationDeliveryResult(
                    success=False,
                    provider_status="unknown",
                    provider_reference=None,
                    failure_reason=reason,
                )
            except httpx.TimeoutException as exc:
                duration_ms = (time.perf_counter() - start) * 1000.0
                # Timeout after dispatch may have already delivered the email; report unknown rather than re-sending blindly.
                reason = f"Email provider request timed out ({self._scrub(sanitize_exception_message(exc))})"
                self._record_failure_observability(
                    outcome="timeout",
                    duration_ms=duration_ms,
                    request=request,
                    reason=reason,
                )
                return NotificationDeliveryResult(
                    success=False,
                    provider_status="unknown",
                    provider_reference=None,
                    failure_reason=reason[:500],
                )
            except httpx.HTTPError as exc:
                duration_ms = (time.perf_counter() - start) * 1000.0
                if attempt_idx + 1 < total_attempts:
                    logger.warning(
                        "Email provider transport error on attempt %s/%s; retrying.",
                        attempt_idx + 1,
                        total_attempts,
                    )
                    continue
                reason = f"Email provider outage ({self._scrub(sanitize_exception_message(exc))})"
                self._record_failure_observability(
                    outcome="outage",
                    duration_ms=duration_ms,
                    request=request,
                    reason=reason,
                )
                return NotificationDeliveryResult(
                    success=False,
                    provider_status="failed",
                    provider_reference=None,
                    failure_reason=reason[:500],
                )
            finally:
                if should_close:
                    client.close()

        return NotificationDeliveryResult(
            success=False,
            provider_status="failed",
            provider_reference=None,
            failure_reason="Email provider retry budget exhausted",
        )


class MockEmailNotificationProvider:
    """Deterministic mock email provider for local development and testing."""

    def __init__(
        self,
        outcome: Literal["success", "failure", "unknown", "exception"] = "success",
        failure_reason: str = "Mock email provider rejected delivery",
        exception_message: str = "Simulated mock email provider timeout",
        outcome_resolver: Callable[[NotificationRequest | OperationalAlertEmail], NotificationDeliveryResult] | None = None,
    ) -> None:
        self.outcome = outcome
        self.failure_reason = failure_reason
        self.exception_message = exception_message
        self.outcome_resolver = outcome_resolver
        self.sent_requests: list[NotificationRequest | OperationalAlertEmail] = []

    def send_email(
        self, request: NotificationRequest | OperationalAlertEmail
    ) -> NotificationDeliveryResult:
        """Simulate deterministic mock email delivery without external network calls."""

        self.sent_requests.append(request)

        if self.outcome_resolver is not None:
            return self.outcome_resolver(request)

        if self.outcome == "exception":
            raise NotificationProviderError(self.exception_message)

        if self.outcome == "failure":
            return NotificationDeliveryResult(
                success=False,
                provider_status="failed",
                provider_reference=None,
                failure_reason=self.failure_reason,
            )

        if self.outcome == "unknown":
            return NotificationDeliveryResult(
                success=False,
                provider_status="unknown",
                provider_reference=None,
                failure_reason="Indeterminate mock email delivery status",
            )

        ref_tag = request.refund_id if request.refund_id else "SYS"
        return NotificationDeliveryResult(
            success=True,
            provider_status="delivered",
            provider_reference=f"MOCK-EMAIL-{ref_tag}-{request.event_type}",
            failure_reason=None,
        )


def _is_valid_email(email: str | None) -> bool:
    if not email:
        return False
    cleaned = email.strip()
    if "@" not in cleaned or " " in cleaned:
        return False
    local, domain = cleaned.split("@", maxsplit=1)
    return bool(local) and "." in domain and not domain.startswith(".") and not domain.endswith(".")


def _has_verified_payment_success(db: Session, refund_id: int) -> bool:
    attempts = get_payment_attempts_by_refund_id(db, refund_id)
    if any(a.attempt_status.strip().lower() in {"succeeded", "completed"} for a in attempts):
        return True

    resolved_case = (
        db.query(ReconciliationCase)
        .filter(
            ReconciliationCase.refund_id == refund_id,
            ReconciliationCase.reconciliation_status == "resolved",
            ReconciliationCase.verified_outcome == "payment_succeeded",
        )
        .first()
    )
    return resolved_case is not None


def _validate_event_preconditions(
    db: Session,
    refund_id: int,
    refund_status: str,
    event_type: str,
) -> None:
    normalized_status = refund_status.strip().lower()

    if event_type == "REFUND_COMPLETED":
        if normalized_status not in {"completed", "executed", "refunded"}:
            raise ValueError(
                f"Cannot send REFUND_COMPLETED notification while refund {refund_id} status is '{refund_status}'"
            )
        if not _has_verified_payment_success(db, refund_id):
            raise ValueError(
                f"Cannot send REFUND_COMPLETED notification for refund {refund_id} without verified payment success"
            )
        return

    if event_type == "PAYMENT_EXECUTION_SUCCEEDED":
        if normalized_status not in {"executed", "completed", "refunded"} and not _has_verified_payment_success(
            db, refund_id
        ):
            raise ValueError(
                f"Cannot send PAYMENT_EXECUTION_SUCCEEDED notification for refund {refund_id} without confirmed payment success"
            )
        return

    if event_type == "REFUND_APPROVED":
        approvals = get_approvals_by_refund_id(db, refund_id)
        has_approved = any(a.decision == "approved" for a in approvals)
        if not has_approved and normalized_status not in {
            "approved",
            "executing",
            "executed",
            "completed",
            "refunded",
        }:
            raise ValueError(
                f"Cannot send REFUND_APPROVED notification for refund {refund_id} without an approved decision"
            )


def _render_email_content(
    customer_name: str,
    refund_id: int,
    order_id: int,
    refund_amount: Decimal,
    event_type: str,
) -> tuple[str, str]:
    """Render sanitized, customer-friendly email subject and body without internal data."""

    greeting = f"Hello {customer_name.strip() or 'Customer'},"
    ref_line = f"Refund Reference: #{refund_id} | Order Reference: #{order_id} | Amount: {refund_amount:.2f}"
    closing = "Thank you for your patience.\nVIRA AI – RefundFlow Support"

    templates: dict[str, tuple[str, str]] = {
        "REFUND_REQUEST_RECEIVED": (
            f"Refund Request Received (#{refund_id})",
            f"{greeting}\n\nWe have received your refund request for Order #{order_id} and it is currently under review.\n\n{ref_line}\n\n{closing}",
        ),
        "REFUND_PENDING_APPROVAL": (
            f"Refund Request Under Review (#{refund_id})",
            f"{greeting}\n\nYour refund request for Order #{order_id} is awaiting internal review. We will notify you once a decision has been made.\n\n{ref_line}\n\n{closing}",
        ),
        "REFUND_AWAITING_EVIDENCE": (
            f"Additional Supporting Evidence Requested (#{refund_id})",
            f"{greeting}\n\nTo continue reviewing your refund request for Order #{order_id}, please provide supporting documentation or clear photographs where applicable.\n\n{ref_line}\n\n{closing}",
        ),
        "REFUND_APPROVED": (
            f"Refund Request Approved (#{refund_id})",
            f"{greeting}\n\nYour refund request for Order #{order_id} has been approved for payment processing. We will send another update once the refund payment is processed.\n\n{ref_line}\n\n{closing}",
        ),
        "REFUND_REJECTED": (
            f"Update on Your Refund Request (#{refund_id})",
            f"{greeting}\n\nAfter review, your refund request for Order #{order_id} could not be approved.\n\n{ref_line}\n\n{closing}",
        ),
        "PAYMENT_EXECUTION_SUCCEEDED": (
            f"Refund Payment Processed (#{refund_id})",
            f"{greeting}\n\nThe refund payment for Order #{order_id} has been processed.\n\n{ref_line}\n\n{closing}",
        ),
        "PAYMENT_EXECUTION_FAILED": (
            f"Refund Payment Update (#{refund_id})",
            f"{greeting}\n\nThe refund payment for Order #{order_id} could not be completed and is being reviewed by our team.\n\n{ref_line}\n\n{closing}",
        ),
        "PAYMENT_RETRY_AVAILABLE": (
            f"Refund Payment Retry Scheduled (#{refund_id})",
            f"{greeting}\n\nOur previous attempt to process the refund payment for Order #{order_id} did not succeed, and the request remains open for another authorized payment attempt.\n\n{ref_line}\n\n{closing}",
        ),
        "PAYMENT_RETRY_EXHAUSTED": (
            f"Refund Payment Requires Verification (#{refund_id})",
            f"{greeting}\n\nAutomated payment attempts for your refund on Order #{order_id} did not complete. Your case has been routed for specialist verification.\n\n{ref_line}\n\n{closing}",
        ),
        "MANUAL_RECONCILIATION_REQUIRED": (
            f"Additional Verification Underway (#{refund_id})",
            f"{greeting}\n\nAdditional verification is underway for your refund on Order #{order_id}. You will receive an update as soon as verification is complete.\n\n{ref_line}\n\n{closing}",
        ),
        "FINANCE_ESCALATION": (
            f"Refund Under Specialist Review (#{refund_id})",
            f"{greeting}\n\nYour refund request for Order #{order_id} has been escalated to our finance review team for further verification. We will notify you with the outcome.\n\n{ref_line}\n\n{closing}",
        ),
        "REFUND_COMPLETED": (
            f"Refund Completed (#{refund_id})",
            f"{greeting}\n\nYour refund for Order #{order_id} is complete and the refund payment has been confirmed.\n\n{ref_line}\n\n{closing}",
        ),
    }

    return templates[event_type]


def _build_notification_result(
    notification: Notification,
    is_duplicate: bool = False,
    is_new_notification: bool = True,
    status_message: str = "",
) -> NotificationResult:
    return NotificationResult(
        notification_id=notification.notification_id,
        refund_id=notification.refund_id,
        customer_id=notification.customer_id,
        event_type=notification.event_type,
        idempotency_key=notification.idempotency_key,
        recipient=notification.recipient,
        subject=notification.subject,
        message=notification.message,
        delivery_status=notification.delivery_status,
        provider_reference=notification.provider_reference,
        failure_reason=notification.failure_reason,
        created_at=notification.created_at,
        delivered_at=notification.delivered_at,
        is_duplicate=is_duplicate,
        is_new_notification=is_new_notification,
        status_message=status_message,
    )


def _safe_error_reason(exc: Exception) -> str:
    return sanitize_exception_message(exc, max_length=500)


def send_refund_notification(
    db: Session,
    refund_id: int,
    event_type: str,
    provider: NotificationProvider | None = None,
    attempt_number: int | None = None,
    idempotency_key: str | None = None,
) -> NotificationResult:
    """Create, persist, and deliver a customer email notification for a refund event.

    Does not modify refund status, approve/reject refunds, or trigger payment execution/retries.
    """

    if refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")
    if attempt_number is not None and attempt_number <= 0:
        raise ValueError("attempt_number must be a positive integer")

    normalized_event = event_type.strip().upper()
    if normalized_event not in ALLOWED_NOTIFICATION_EVENTS:
        allowed = ", ".join(sorted(ALLOWED_NOTIFICATION_EVENTS))
        raise ValueError(
            f"Unsupported notification event '{event_type}'. Allowed: {allowed}"
        )

    active_provider: NotificationProvider = (
        provider if provider is not None else MockEmailNotificationProvider()
    )

    try:
        refund = get_refund_by_id(db, refund_id)
        if refund is None:
            raise ValueError(f"Refund request with id {refund_id} does not exist")

        order = get_order_by_id(db, refund.order_id)
        if order is None:
            raise ValueError(f"Order {refund.order_id} for refund {refund_id} does not exist")

        customer = get_customer_by_id(db, order.customer_id)
        if customer is None:
            raise ValueError(f"Customer {order.customer_id} for order {order.order_id} does not exist")

        if not _is_valid_email(customer.email):
            record_audit_event(
                db,
                event_type=EVENT_CUSTOMER_NOTIFICATION_FAILED,
                description=(
                    f"Cannot send {normalized_event} notification for refund {refund_id}: "
                    "customer notification email is missing or invalid"
                ),
                refund_id=refund_id,
            )
            raise ValueError(
                f"Customer {customer.customer_id} does not have a valid notification email"
            )

        _validate_event_preconditions(
            db,
            refund_id=refund_id,
            refund_status=refund.refund_status,
            event_type=normalized_event,
        )

        if idempotency_key is not None:
            resolved_key = idempotency_key.strip()
            if not resolved_key:
                raise ValueError("idempotency_key must not be blank")
            if len(resolved_key) > 160:
                raise ValueError("idempotency_key must not exceed 160 characters")
        elif attempt_number is not None:
            resolved_key = f"refund:{refund_id}:event:{normalized_event}:attempt:{attempt_number}"
        else:
            resolved_key = f"refund:{refund_id}:event:{normalized_event}"

        existing = (
            db.query(Notification)
            .filter(Notification.idempotency_key == resolved_key)
            .first()
        )
        if existing is not None:
            record_audit_event(
                db,
                event_type=EVENT_CUSTOMER_NOTIFICATION_DUPLICATE_BLOCKED,
                description=(
                    f"Duplicate notification blocked for refund {refund_id} "
                    f"(event={normalized_event}, notification_id={existing.notification_id})"
                ),
                refund_id=refund_id,
            )
            return _build_notification_result(
                existing,
                is_duplicate=True,
                is_new_notification=False,
                status_message=f"Duplicate notification blocked; returning notification {existing.notification_id}",
            )

        recipient = customer.email.strip()
        subject, message = _render_email_content(
            customer_name=customer.name,
            refund_id=refund.refund_id,
            order_id=order.order_id,
            refund_amount=refund.refund_amount,
            event_type=normalized_event,
        )

        notification = Notification(
            refund_id=refund.refund_id,
            customer_id=customer.customer_id,
            event_type=normalized_event,
            idempotency_key=resolved_key,
            recipient=recipient,
            subject=subject,
            message=message,
            delivery_status="pending",
        )

        try:
            db.add(notification)
            db.commit()
            db.refresh(notification)
        except IntegrityError:
            db.rollback()
            existing = (
                db.query(Notification)
                .filter(Notification.idempotency_key == resolved_key)
                .first()
            )
            if existing is not None:
                record_audit_event(
                    db,
                    event_type=EVENT_CUSTOMER_NOTIFICATION_DUPLICATE_BLOCKED,
                    description=(
                        f"Concurrent duplicate notification blocked for refund {refund_id} "
                        f"(event={normalized_event}, notification_id={existing.notification_id})"
                    ),
                    refund_id=refund_id,
                )
                return _build_notification_result(
                    existing,
                    is_duplicate=True,
                    is_new_notification=False,
                    status_message=f"Concurrent duplicate notification blocked; returning notification {existing.notification_id}",
                )
            raise

        record_audit_event(
            db,
            event_type=EVENT_CUSTOMER_NOTIFICATION_CREATED,
            description=(
                f"Notification {notification.notification_id} created for refund {refund_id} "
                f"(event={normalized_event})"
            ),
            refund_id=refund_id,
        )

        delivery_request = NotificationRequest(
            refund_id=refund.refund_id,
            event_type=normalized_event,  # type: ignore[arg-type]
            idempotency_key=resolved_key,
            recipient=recipient,
            subject=subject,
            message=message,
        )

        try:
            delivery = active_provider.send_email(delivery_request)
        except Exception as exc:
            db.rollback()
            safe_reason = _safe_error_reason(exc)
            notification_row = (
                db.query(Notification)
                .filter(Notification.notification_id == notification.notification_id)
                .first()
            )
            assert notification_row is not None
            notification_row.delivery_status = "unknown"
            notification_row.failure_reason = safe_reason
            db.commit()
            db.refresh(notification_row)

            record_audit_event(
                db,
                event_type=EVENT_CUSTOMER_NOTIFICATION_FAILED,
                description=(
                    f"Notification {notification_row.notification_id} delivery outcome unknown "
                    f"for refund {refund_id} ({type(exc).__name__})"
                ),
                refund_id=refund_id,
            )
            logger.exception(
                "Notification provider exception for notification %s (refund_id=%s)",
                notification_row.notification_id,
                refund_id,
            )
            return _build_notification_result(
                notification_row,
                is_duplicate=False,
                is_new_notification=True,
                status_message=f"Notification delivery outcome unknown: {safe_reason}",
            )

        provider_status = delivery.provider_status.strip().lower()
        if delivery.success and provider_status not in _AMBIGUOUS_DELIVERY_STATUSES:
            notification.delivery_status = "delivered"
            notification.provider_reference = (
                delivery.provider_reference.strip()[:128]
                if delivery.provider_reference and delivery.provider_reference.strip()
                else None
            )
            notification.delivered_at = datetime.now(timezone.utc)
            db.commit()
            db.refresh(notification)

            record_audit_event(
                db,
                event_type=EVENT_CUSTOMER_NOTIFICATION_DELIVERED,
                description=(
                    f"Notification {notification.notification_id} delivered for refund {refund_id} "
                    f"(event={normalized_event})"
                ),
                refund_id=refund_id,
            )
            return _build_notification_result(
                notification,
                is_duplicate=False,
                is_new_notification=True,
                status_message=f"Notification {notification.notification_id} delivered",
            )

        is_unknown = provider_status in _AMBIGUOUS_DELIVERY_STATUSES
        notification.delivery_status = "unknown" if is_unknown else "failed"
        notification.failure_reason = (
            delivery.failure_reason.strip()[:500]
            if delivery.failure_reason and delivery.failure_reason.strip()
            else f"Notification provider returned status '{delivery.provider_status}'"
        )
        db.commit()
        db.refresh(notification)

        record_audit_event(
            db,
            event_type=EVENT_CUSTOMER_NOTIFICATION_FAILED,
            description=(
                f"Notification {notification.notification_id} {notification.delivery_status} "
                f"for refund {refund_id} (event={normalized_event})"
            ),
            refund_id=refund_id,
        )
        return _build_notification_result(
            notification,
            is_duplicate=False,
            is_new_notification=True,
            status_message=(
                f"Notification {notification.notification_id} {notification.delivery_status}: "
                f"{notification.failure_reason}"
            ),
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception(
            "Database error sending %s notification for refund %s",
            normalized_event,
            refund_id,
        )
        raise


def get_notification_by_id(
    db: Session,
    notification_id: int,
) -> NotificationResult | None:
    """Retrieve a persisted notification record by ID."""

    if notification_id <= 0:
        raise ValueError("notification_id must be a positive integer")

    notification = (
        db.query(Notification)
        .filter(Notification.notification_id == notification_id)
        .first()
    )
    if notification is None:
        return None

    return _build_notification_result(
        notification,
        is_duplicate=False,
        is_new_notification=False,
        status_message="Retrieved notification",
    )


def get_notifications_by_refund_id(
    db: Session,
    refund_id: int,
) -> list[NotificationResult]:
    """Retrieve chronological notification history for a refund."""

    if refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")

    rows = (
        db.query(Notification)
        .filter(Notification.refund_id == refund_id)
        .order_by(Notification.created_at.asc(), Notification.notification_id.asc())
        .all()
    )
    return [
        _build_notification_result(
            row,
            is_duplicate=False,
            is_new_notification=False,
            status_message="Retrieved notification",
        )
        for row in rows
    ]
