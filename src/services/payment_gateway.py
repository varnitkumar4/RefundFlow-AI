from collections.abc import Callable
from decimal import Decimal
import re
import time
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.config.settings import is_placeholder_secret, validate_external_https_url
from src.database.crud.approval import (
    ReviewerAuthorizer,
    _validate_human_reviewer_identity,
)
from src.database.crud.payment import get_payment_by_id
from src.database.crud.payment_attempt import (
    create_payment_attempt,
    update_payment_attempt_status,
)
from src.database.models import RefundRequest
from src.schemas.payment_attempt import PaymentAttemptCreate
from src.services.approval_service import verify_authorized_approval
from src.services.audit_service import (
    EVENT_APPROVAL_AUTHORIZATION_FAILED,
    EVENT_INVALID_STATUS_TRANSITION,
    record_audit_event,
)
from src.services.idempotency_service import check_execution_idempotency
from src.services.refund_status import (
    transition_refund_status,
)
from src.utils.currency import (
    DEFAULT_CURRENCY,
    decimal_amount_to_minor_units,
    format_decimal_amount_for_currency,
    normalize_and_validate_currency,
    validate_decimal_amount_precision,
)
from src.utils.logger import (
    get_correlation_context,
    get_logger,
    log_operation,
    sanitize_exception_message,
    sanitize_log_text,
)
from src.utils.metrics import metrics_registry

logger = get_logger(__name__)

EVENT_PAYMENT_EXECUTION_SUCCEEDED = "PAYMENT_EXECUTION_SUCCEEDED"
EVENT_PAYMENT_EXECUTION_FAILED = "PAYMENT_EXECUTION_FAILED"
EVENT_PAYMENT_EXECUTION_ERROR = "PAYMENT_EXECUTION_ERROR"

EXECUTABLE_REFUND_STATUSES = frozenset({"approved", "failed"})
_CONCURRENT_BLOCKED_STATUSES = frozenset(
    {"executing", "executed", "completed", "refunded"}
)
_AMBIGUOUS_PROVIDER_STATUSES = frozenset(
    {"unknown", "ambiguous", "indeterminate", "pending", "timeout"}
)


class PaymentGatewayError(RuntimeError):
    """Raised when the mock payment gateway simulates an operational failure."""


class MissingPaymentCurrencyError(ValueError):
    """Raised fail-closed when a live non-mock PaymentTransaction lacks stored currency."""


class PaymentGatewayRequest(BaseModel):
    """Sanitized request payload sent to a payment gateway implementation."""

    refund_id: int = Field(gt=0)
    order_id: int = Field(gt=0)
    transaction_id: int = Field(gt=0)
    amount: Decimal = Field(gt=0, max_digits=12, decimal_places=3)
    attempt_number: int = Field(ge=1, le=3)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    provider_payment_id: str | None = Field(default=None, max_length=128)
    currency: str | None = Field(default=None, max_length=16)

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: Any) -> str | None:
        return normalize_and_validate_currency(value, allow_none=True, field_name="currency")

    @model_validator(mode="after")
    def _validate_amount_precision(self) -> "PaymentGatewayRequest":
        validate_decimal_amount_precision(
            self.amount,
            self.currency,
            field_name="amount",
        )
        return self


class PaymentGatewayResponse(BaseModel):
    """Structured response returned by a payment gateway implementation."""

    success: bool
    provider_status: str
    gateway_reference: str | None = None
    failure_reason: str | None = None


class PaymentGatewayLookupRequest(BaseModel):
    """Read-only reconciliation lookup request keyed by provider ref, payment ID, or idempotency key."""

    model_config = ConfigDict(extra="forbid")

    refund_id: int = Field(gt=0)
    idempotency_key: str | None = Field(default=None, max_length=128)
    gateway_reference: str | None = Field(default=None, max_length=128)
    provider_payment_id: str | None = Field(default=None, max_length=128)


class PaymentGatewayConfig(BaseModel):
    """Validated configuration contract for an external HTTP payment gateway adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_url: str
    api_key: str = Field(repr=False)
    timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    allow_localhost_http: bool = False

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str, info) -> str:
        allow_http = bool((info.data or {}).get("allow_localhost_http", False))
        # Validate base URL cleanly; strict production HTTPS is re-checked in model_post_init.
        return validate_external_https_url(
            value,
            name="PAYMENT_GATEWAY_BASE_URL",
            allow_localhost_http=True if allow_http else True,
        )

    @field_validator("api_key")
    @classmethod
    def _validate_api_key(cls, value: str) -> str:
        if is_placeholder_secret(value):
            raise ValueError("PAYMENT_GATEWAY_API_KEY must be a non-empty valid credential")
        return value.strip()

    def model_post_init(self, __context: object) -> None:
        validate_external_https_url(
            self.base_url,
            name="PAYMENT_GATEWAY_BASE_URL",
            allow_localhost_http=self.allow_localhost_http,
        )


class PaymentGateway(Protocol):
    """Interface for payment gateway adapters."""

    def execute_refund(self, request: PaymentGatewayRequest) -> PaymentGatewayResponse:
        """Execute a single refund attempt and return a structured gateway response."""
        ...

    def lookup_refund(self, request: PaymentGatewayLookupRequest) -> PaymentGatewayResponse:
        """Query the payment gateway for authoritative refund status during reconciliation."""
        ...


class MockPaymentGateway:
    """Deterministic mock payment gateway for local development and testing."""

    def __init__(
        self,
        outcome: Literal["success", "failure", "unknown", "pending", "exception"] = "success",
        failure_reason: str = "Mock gateway declined refund",
        exception_message: str = "Simulated mock gateway timeout",
        outcome_resolver: Callable[[PaymentGatewayRequest], PaymentGatewayResponse] | None = None,
        lookup_outcomes: dict[str, PaymentGatewayResponse] | None = None,
    ) -> None:
        self.outcome = outcome
        self.failure_reason = failure_reason
        self.exception_message = exception_message
        self.outcome_resolver = outcome_resolver
        self.lookup_outcomes: dict[str, PaymentGatewayResponse] = dict(lookup_outcomes or {})
        self.invocations: list[PaymentGatewayRequest] = []
        self._recorded_by_key: dict[str, PaymentGatewayResponse] = {}

    def execute_refund(self, request: PaymentGatewayRequest) -> PaymentGatewayResponse:
        """Simulate a single deterministic refund payout without external network calls."""

        self.invocations.append(request)

        if self.outcome_resolver is not None:
            res = self.outcome_resolver(request)
            if request.idempotency_key:
                self._recorded_by_key[request.idempotency_key] = res
            return res

        if self.outcome == "exception":
            raise PaymentGatewayError(self.exception_message)

        if self.outcome == "failure":
            res = PaymentGatewayResponse(
                success=False,
                provider_status="failed",
                gateway_reference=None,
                failure_reason=self.failure_reason,
            )
        elif self.outcome == "unknown":
            res = PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason="Mock gateway returned unknown outcome",
            )
        elif self.outcome == "pending":
            res = PaymentGatewayResponse(
                success=False,
                provider_status="pending",
                gateway_reference=f"MOCK-PEND-{request.refund_id}-ATT-{request.attempt_number}",
                failure_reason="Mock gateway payout pending settlement confirmation",
            )
        else:
            res = PaymentGatewayResponse(
                success=True,
                provider_status="succeeded",
                gateway_reference=f"MOCK-REF-{request.refund_id}-ATT-{request.attempt_number}",
                failure_reason=None,
            )

        if request.idempotency_key:
            self._recorded_by_key[request.idempotency_key] = res
        return res

    def lookup_refund(self, request: PaymentGatewayLookupRequest) -> PaymentGatewayResponse:
        """Return previously recorded or configured deterministic state for reconciliation verification."""
        if request.gateway_reference and request.gateway_reference in self.lookup_outcomes:
            return self.lookup_outcomes[request.gateway_reference]
        if request.idempotency_key and request.idempotency_key in self.lookup_outcomes:
            return self.lookup_outcomes[request.idempotency_key]
        if "__default__" in self.lookup_outcomes:
            return self.lookup_outcomes["__default__"]
        if request.idempotency_key and request.idempotency_key in self._recorded_by_key:
            return self._recorded_by_key[request.idempotency_key]
        return PaymentGatewayResponse(
            success=False,
            provider_status="unknown",
            gateway_reference=request.gateway_reference,
            failure_reason="No prior gateway invocation found for reconciliation lookup",
        )


class HTTPPaymentGateway:
    """Production HTTP REST payment gateway adapter contract with fail-safe unknown handling.

    Outgoing ``POST {base_url}/refunds`` JSON payload contract:
    - ``refund_id`` (int): Internal VIRA refund request identifier.
    - ``order_id`` (int): Internal order identifier.
    - ``transaction_id`` (int): Internal payment transaction identifier.
    - ``amount`` (str): Exact decimal string quantized to the currency's ISO 4217 minor-unit
      exponent (0 decimals e.g. ``"500"`` for JPY/KRW; 2 decimals e.g. ``"50.50"`` for
      INR/USD; 3 decimals e.g. ``"12.345"`` for KWD/BHD/OMR).
    - ``currency`` (str): Validated uppercase 3-letter ISO 4217 code from ``SUPPORTED_CURRENCIES``.
    - ``amount_minor_units`` (int): Exact positive integer minor-unit equivalent of ``amount``.
    - ``attempt_number`` (int): Bounded payout attempt index (``1..3``).
    - ``idempotency_key`` (str | None): Deterministic idempotency key forwarded both in body
      and in the ``Idempotency-Key`` HTTP header.

    Currency & Precision Behavior:
    - Live DB executions via ``execute_refund_payment()`` require ``PaymentTransaction.currency``
      to be stored explicitly and fail closed if missing or mismatched.
    - Direct standalone ``HTTPPaymentGateway.execute_refund(PaymentGatewayRequest)`` calls
      default omitted ``request.currency`` (``None``) to ``DEFAULT_CURRENCY`` (``"INR"``).
    - Unsupported ISO currency codes and precision exceeding the currency's minor-unit
      exponent are rejected fail-closed before any HTTP request is dispatched.

    Financial safety rules:
    - Always forwards deterministic ``Idempotency-Key`` header.
    - Never retries automatically on HTTP timeout, 408/409/429/5xx, or ambiguous JSON.
    - Never assumes a timeout after request dispatch means payment failed (``provider_status="unknown"``).
    - Never logs API keys or unredacted provider secrets.
    """

    def __init__(
        self,
        config: PaymentGatewayConfig,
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

    def _headers(self, idempotency_key: str | None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        corr = get_correlation_context()
        if corr.get("request_id"):
            headers["X-Request-ID"] = str(corr["request_id"])
        return headers

    def _scrub(self, text: str) -> str:
        cleaned = sanitize_log_text(text, redact_emails=True, max_length=400)
        if self.config.api_key and self.config.api_key in cleaned:
            cleaned = cleaned.replace(self.config.api_key, "[REDACTED]")
        return cleaned

    def _observe(self, *, operation: str, outcome: str, duration_ms: float, refund_id: int) -> None:
        try:
            metrics_registry.record_external_provider_call(
                provider="payment_gateway",
                operation=operation,
                outcome=outcome,
                duration_ms=duration_ms,
            )
            log_operation(
                logger,
                20 if outcome in {"success", "declined"} else 30,
                f"HTTP payment gateway {operation} -> {outcome}",
                operation=f"payment_gateway_{operation}",
                outcome=outcome,
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
        except Exception:
            pass

    def _parse_json_response(
        self,
        resp: httpx.Response,
        *,
        operation: str,
        duration_ms: float,
        refund_id: int,
    ) -> PaymentGatewayResponse:
        status_code = int(resp.status_code)

        if status_code in {401, 403}:
            self._observe(
                operation=operation,
                outcome="authentication_error",
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="failed",
                gateway_reference=None,
                failure_reason=f"Payment gateway authentication failed (HTTP {status_code})",
            )

        if status_code in {408, 429, 500, 502, 503, 504}:
            outcome_label = "rate_limited" if status_code == 429 else (
                "timeout" if status_code in {408, 504} else "outage"
            )
            self._observe(
                operation=operation,
                outcome=outcome_label,
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason=(
                    f"Payment gateway returned ambiguous/unavailable HTTP {status_code}; "
                    "manual reconciliation required"
                ),
            )

        try:
            body = resp.json()
        except Exception:
            self._observe(
                operation=operation,
                outcome="malformed_response",
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason=f"Malformed JSON from payment gateway (HTTP {status_code})",
            )

        if not isinstance(body, dict):
            self._observe(
                operation=operation,
                outcome="malformed_response",
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason="Payment gateway response JSON must be an object",
            )

        raw_status = str(body.get("status") or body.get("provider_status") or "").strip().lower()
        ref = body.get("gateway_reference") or body.get("id")
        clean_ref = str(ref).strip()[:128] if isinstance(ref, str) and ref.strip() else None
        raw_reason = body.get("failure_reason") or body.get("error") or body.get("message")
        clean_reason = (
            self._scrub(str(raw_reason))
            if raw_reason is not None and str(raw_reason).strip()
            else None
        )

        if status_code == 409:
            # Conflict/duplicate: preserve existing terminal succeeded status if supplied; otherwise unknown.
            if raw_status in {"succeeded", "completed"} and clean_ref is not None:
                self._observe(
                    operation=operation,
                    outcome="duplicate_conflict",
                    duration_ms=duration_ms,
                    refund_id=refund_id,
                )
                return PaymentGatewayResponse(
                    success=True,
                    provider_status="succeeded",
                    gateway_reference=clean_ref,
                    failure_reason=None,
                )
            self._observe(
                operation=operation,
                outcome="duplicate_conflict",
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=clean_ref,
                failure_reason=clean_reason or "Duplicate/idempotency conflict returned by gateway",
            )

        if status_code in {400, 402, 422} or raw_status in {"declined", "failed"}:
            self._observe(
                operation=operation,
                outcome="declined",
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="failed",
                gateway_reference=clean_ref,
                failure_reason=clean_reason or f"Payment gateway declined refund (HTTP {status_code})",
            )

        if status_code in {200, 201, 202}:
            if raw_status in {"succeeded", "completed"}:
                if clean_ref is None:
                    self._observe(
                        operation=operation,
                        outcome="malformed_response",
                        duration_ms=duration_ms,
                        refund_id=refund_id,
                    )
                    return PaymentGatewayResponse(
                        success=False,
                        provider_status="unknown",
                        gateway_reference=None,
                        failure_reason="Gateway claimed success without gateway_reference",
                    )
                self._observe(
                    operation=operation,
                    outcome="success",
                    duration_ms=duration_ms,
                    refund_id=refund_id,
                )
                return PaymentGatewayResponse(
                    success=True,
                    provider_status="succeeded",
                    gateway_reference=clean_ref,
                    failure_reason=None,
                )
            if raw_status in _AMBIGUOUS_PROVIDER_STATUSES:
                self._observe(
                    operation=operation,
                    outcome="unknown",
                    duration_ms=duration_ms,
                    refund_id=refund_id,
                )
                return PaymentGatewayResponse(
                    success=False,
                    provider_status=raw_status,
                    gateway_reference=clean_ref,
                    failure_reason=clean_reason or f"Gateway returned non-final status '{raw_status}'",
                )

        self._observe(
            operation=operation,
            outcome="malformed_response",
            duration_ms=duration_ms,
            refund_id=refund_id,
        )
        return PaymentGatewayResponse(
            success=False,
            provider_status="unknown",
            gateway_reference=clean_ref,
            failure_reason=f"Unexpected gateway response (HTTP {status_code}, status='{raw_status}')",
        )

    def execute_refund(self, request: PaymentGatewayRequest) -> PaymentGatewayResponse:
        """Send a single idempotent refund payout request without silent retries."""
        validated = (
            request
            if isinstance(request, PaymentGatewayRequest)
            else PaymentGatewayRequest.model_validate(request)
        )
        effective_currency = normalize_and_validate_currency(
            validated.currency or DEFAULT_CURRENCY,
            allow_none=False,
            field_name="currency",
        )
        assert effective_currency is not None
        amount_str = format_decimal_amount_for_currency(validated.amount, effective_currency)
        amount_minor_units = decimal_amount_to_minor_units(validated.amount, effective_currency)
        payload = {
            "refund_id": validated.refund_id,
            "order_id": validated.order_id,
            "transaction_id": validated.transaction_id,
            "amount": amount_str,
            "currency": effective_currency,
            "amount_minor_units": amount_minor_units,
            "attempt_number": validated.attempt_number,
            "idempotency_key": validated.idempotency_key,
        }
        url = f"{self.config.base_url}/refunds"
        start = time.perf_counter()
        client, should_close = self._open_client()
        try:
            resp = client.post(
                url,
                json=payload,
                headers=self._headers(validated.idempotency_key),
            )
            duration_ms = (time.perf_counter() - start) * 1000.0
            return self._parse_json_response(
                resp,
                operation="execute",
                duration_ms=duration_ms,
                refund_id=validated.refund_id,
            )
        except httpx.TimeoutException as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            self._observe(
                operation="execute",
                outcome="timeout",
                duration_ms=duration_ms,
                refund_id=validated.refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason=(
                    "Payment gateway timeout; provider-side execution may have occurred "
                    f"({self._scrub(sanitize_exception_message(exc))})"
                )[:500],
            )
        except httpx.HTTPError as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            self._observe(
                operation="execute",
                outcome="outage",
                duration_ms=duration_ms,
                refund_id=validated.refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason=(
                    "Payment gateway transport failure; outcome unknown "
                    f"({self._scrub(sanitize_exception_message(exc))})"
                )[:500],
            )
        finally:
            if should_close:
                client.close()

    def lookup_refund(self, request: PaymentGatewayLookupRequest) -> PaymentGatewayResponse:
        """Query the payment gateway during manual reconciliation by gateway_reference or idempotency_key."""
        validated = (
            request
            if isinstance(request, PaymentGatewayLookupRequest)
            else PaymentGatewayLookupRequest.model_validate(request)
        )
        lookup_token = validated.gateway_reference or validated.idempotency_key
        url = f"{self.config.base_url}/refunds/{lookup_token}"
        start = time.perf_counter()
        client, should_close = self._open_client()
        try:
            resp = client.get(url, headers=self._headers(None))
            duration_ms = (time.perf_counter() - start) * 1000.0
            if resp.status_code == 404:
                self._observe(
                    operation="lookup",
                    outcome="not_found",
                    duration_ms=duration_ms,
                    refund_id=validated.refund_id,
                )
                return PaymentGatewayResponse(
                    success=False,
                    provider_status="unknown",
                    gateway_reference=validated.gateway_reference,
                    failure_reason="Refund payout record not found at payment gateway",
                )
            return self._parse_json_response(
                resp,
                operation="lookup",
                duration_ms=duration_ms,
                refund_id=validated.refund_id,
            )
        except httpx.TimeoutException as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            self._observe(
                operation="lookup",
                outcome="timeout",
                duration_ms=duration_ms,
                refund_id=validated.refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=validated.gateway_reference,
                failure_reason=f"Gateway lookup timed out ({self._scrub(sanitize_exception_message(exc))})"[:500],
            )
        except httpx.HTTPError as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            self._observe(
                operation="lookup",
                outcome="outage",
                duration_ms=duration_ms,
                refund_id=validated.refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=validated.gateway_reference,
                failure_reason=f"Gateway lookup transport error ({self._scrub(sanitize_exception_message(exc))})"[:500],
            )
        finally:
            if should_close:
                client.close()


class RazorpayConfig(BaseModel):
    """Validated Razorpay Refunds API configuration (Test Mode by default)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key_id: str = Field(repr=False)
    key_secret: str = Field(repr=False)
    base_url: str = "https://api.razorpay.com"
    test_mode: bool = True
    currency: str = "INR"
    timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    allow_localhost_http: bool = False

    @field_validator("key_id")
    @classmethod
    def _validate_key_id(cls, value: str) -> str:
        if is_placeholder_secret(value):
            raise ValueError("RAZORPAY_KEY_ID must be a non-empty valid credential")
        return value.strip()

    @field_validator("key_secret")
    @classmethod
    def _validate_key_secret(cls, value: str) -> str:
        if is_placeholder_secret(value):
            raise ValueError("RAZORPAY_KEY_SECRET must be a non-empty valid credential")
        return value.strip()

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        clean = normalize_and_validate_currency(
            value,
            allow_none=False,
            field_name="RAZORPAY_CURRENCY",
        )
        assert clean is not None
        return clean

    def model_post_init(self, __context: object) -> None:
        validated_url = validate_external_https_url(
            self.base_url,
            name="RAZORPAY_BASE_URL",
            allow_localhost_http=self.allow_localhost_http,
        )
        object.__setattr__(self, "base_url", validated_url)
        if self.test_mode and self.key_id.startswith("rzp_live_"):
            raise ValueError("Live Razorpay key_id cannot be used when RAZORPAY_TEST_MODE=true")
        if not self.test_mode and self.key_id.startswith("rzp_test_"):
            raise ValueError("Test Razorpay key_id cannot be used when RAZORPAY_TEST_MODE=false")


def _decimal_amount_to_smallest_unit(amount: Decimal, currency: str) -> int:
    """Convert a positive Decimal amount to integer smallest minor units via centralized currency rules."""
    return decimal_amount_to_minor_units(amount, currency)


class RazorpayPaymentGateway:
    """Razorpay Refunds API adapter supporting Test Mode, fail-closed timeout handling, and GET lookups.

    Financial safety rules:
    - Uses Razorpay Basic Auth (`key_id:key_secret`) over HTTPS.
    - Sends provider-supported `X-Refund-Idempotency` header on mutating `POST` refund calls.
    - Sends `receipt` (max 40 chars) and structured `notes` (`refund_id`, `order_id`,
      `transaction_id`, `attempt_number`, `idempotency_key`) strictly as internal correlation metadata
      (Razorpay does NOT enforce idempotency from `notes` or `receipt`).
    - Executes ZERO automatic retries on mutating `POST /v1/payments/{id}/refund`.
    - Performs bounded retries ONLY on read-only `GET` refund status lookups.
    - Maps timeouts, 5xx, 429, 408, 409, and ambiguous payloads to `provider_status="unknown"` (never
      silently retried or auto-marked succeeded/failed).
    - Scrubs Razorpay key IDs, secrets, and Authorization values from errors and logs.
    """

    def __init__(
        self,
        config: RazorpayConfig,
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
            "auth": httpx.BasicAuth(self.config.key_id, self.config.key_secret),
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.Client(**kwargs), True  # type: ignore[arg-type]

    def _headers(self, *, idempotency_key: str | None = None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if idempotency_key:
            sanitized = re.sub(r"[^A-Za-z0-9_-]", "-", idempotency_key.strip())
            if len(sanitized) >= 10:
                headers["X-Refund-Idempotency"] = sanitized
        corr = get_correlation_context()
        if corr.get("request_id"):
            headers["X-Request-ID"] = str(corr["request_id"])
        return headers

    def _scrub(self, text: str) -> str:
        cleaned = sanitize_log_text(text, redact_emails=True, max_length=400)
        for secret in (self.config.key_id, self.config.key_secret):
            if secret and secret in cleaned:
                cleaned = cleaned.replace(secret, "[REDACTED]")
        return cleaned

    def _observe(self, *, operation: str, outcome: str, duration_ms: float, refund_id: int) -> None:
        try:
            metrics_registry.record_external_provider_call(
                provider="razorpay",
                operation=operation,
                outcome=outcome,
                duration_ms=duration_ms,
            )
            log_operation(
                logger,
                20 if outcome in {"success", "declined"} else 30,
                f"Razorpay gateway {operation} -> {outcome}",
                operation=f"razorpay_{operation}",
                outcome=outcome,
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
        except Exception:
            pass

    def _parse_razorpay_refund_object(
        self,
        body: dict[str, Any],
        *,
        operation: str,
        duration_ms: float,
        refund_id: int,
    ) -> PaymentGatewayResponse:
        ref = body.get("id")
        clean_ref = str(ref).strip()[:128] if isinstance(ref, str) and ref.strip() else None
        raw_status = str(body.get("status") or "").strip().lower()
        error_obj = body.get("error") if isinstance(body.get("error"), dict) else {}
        raw_reason = (
            error_obj.get("description")
            or body.get("failure_reason")
            or body.get("description")
            or body.get("status_reason")
        )
        clean_reason = self._scrub(str(raw_reason)) if raw_reason and str(raw_reason).strip() else None

        if raw_status == "processed":
            if clean_ref is None:
                self._observe(
                    operation=operation,
                    outcome="malformed_response",
                    duration_ms=duration_ms,
                    refund_id=refund_id,
                )
                return PaymentGatewayResponse(
                    success=False,
                    provider_status="unknown",
                    gateway_reference=None,
                    failure_reason="Razorpay reported status='processed' without refund id",
                )
            self._observe(
                operation=operation,
                outcome="success",
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=True,
                provider_status="succeeded",
                gateway_reference=clean_ref,
                failure_reason=None,
            )

        if raw_status in {"pending", "created"}:
            self._observe(
                operation=operation,
                outcome="pending",
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="pending",
                gateway_reference=clean_ref,
                failure_reason=clean_reason or f"Razorpay refund status is '{raw_status}'",
            )

        if raw_status == "failed":
            self._observe(
                operation=operation,
                outcome="declined",
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="failed",
                gateway_reference=clean_ref,
                failure_reason=clean_reason or "Razorpay refund failed",
            )

        self._observe(
            operation=operation,
            outcome="malformed_response",
            duration_ms=duration_ms,
            refund_id=refund_id,
        )
        return PaymentGatewayResponse(
            success=False,
            provider_status="unknown",
            gateway_reference=clean_ref,
            failure_reason=clean_reason or f"Unexpected Razorpay refund status '{raw_status}'",
        )

    def _parse_http_response(
        self,
        resp: httpx.Response,
        *,
        operation: str,
        duration_ms: float,
        refund_id: int,
    ) -> PaymentGatewayResponse:
        status_code = int(resp.status_code)
        if status_code in {401, 403}:
            self._observe(
                operation=operation,
                outcome="authentication_error",
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="failed" if operation == "execute" else "unknown",
                gateway_reference=None,
                failure_reason=f"Razorpay API authentication failed (HTTP {status_code})",
            )

        if status_code in {408, 409, 429, 500, 502, 503, 504}:
            outcome_label = (
                "rate_limited"
                if status_code == 429
                else ("timeout" if status_code in {408, 504} else "outage")
            )
            self._observe(
                operation=operation,
                outcome=outcome_label,
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason=(
                    f"Razorpay returned ambiguous/unavailable HTTP {status_code}; manual reconciliation required"
                ),
            )

        try:
            body = resp.json()
        except Exception:
            self._observe(
                operation=operation,
                outcome="malformed_response",
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason=f"Malformed JSON from Razorpay (HTTP {status_code})",
            )

        if not isinstance(body, dict):
            self._observe(
                operation=operation,
                outcome="malformed_response",
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason="Razorpay response JSON must be an object",
            )

        if status_code in {400, 422}:
            err = body.get("error") if isinstance(body.get("error"), dict) else {}
            err_msg = err.get("description") or err.get("reason") or body.get("message") or f"HTTP {status_code}"
            self._observe(
                operation=operation,
                outcome="declined",
                duration_ms=duration_ms,
                refund_id=refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="failed",
                gateway_reference=None,
                failure_reason=f"Razorpay declined refund: {self._scrub(str(err_msg))}"[:500],
            )

        if status_code in {200, 201, 202}:
            return self._parse_razorpay_refund_object(
                body,
                operation=operation,
                duration_ms=duration_ms,
                refund_id=refund_id,
            )

        self._observe(
            operation=operation,
            outcome="malformed_response",
            duration_ms=duration_ms,
            refund_id=refund_id,
        )
        return PaymentGatewayResponse(
            success=False,
            provider_status="unknown",
            gateway_reference=None,
            failure_reason=f"Unexpected Razorpay HTTP status {status_code}",
        )

    def execute_refund(self, request: PaymentGatewayRequest) -> PaymentGatewayResponse:
        """Create one Razorpay refund via `POST /v1/payments/{payment_id}/refund` with zero retries."""
        validated = (
            request
            if isinstance(request, PaymentGatewayRequest)
            else PaymentGatewayRequest.model_validate(request)
        )
        provider_payment_id = (validated.provider_payment_id or "").strip()
        if not provider_payment_id:
            self._observe(
                operation="execute",
                outcome="missing_provider_payment_id",
                duration_ms=0.0,
                refund_id=validated.refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="failed",
                gateway_reference=None,
                failure_reason=(
                    "Razorpay provider_payment_id (e.g., pay_...) is missing on PaymentTransaction"
                ),
            )

        currency = normalize_and_validate_currency(
            validated.currency or self.config.currency or DEFAULT_CURRENCY,
            allow_none=False,
            field_name="currency",
        )
        assert currency is not None
        amount_units = decimal_amount_to_minor_units(validated.amount, currency)
        receipt = f"vira-r{validated.refund_id}-a{validated.attempt_number}"[:40]
        raw_idem = (
            validated.idempotency_key.strip()
            if validated.idempotency_key and len(re.sub(r"[^A-Za-z0-9_-]", "-", validated.idempotency_key.strip())) >= 10
            else f"vira-refund-{validated.refund_id}-att-{validated.attempt_number}"
        )
        idem_header_val = re.sub(r"[^A-Za-z0-9_-]", "-", raw_idem)
        payload = {
            "amount": amount_units,
            "speed": "normal",
            "receipt": receipt,
            "notes": {
                "refund_id": str(validated.refund_id),
                "order_id": str(validated.order_id),
                "transaction_id": str(validated.transaction_id),
                "attempt_number": str(validated.attempt_number),
                "idempotency_key": idem_header_val,
                "mode": "test" if self.config.test_mode else "live",
            },
        }
        url = f"{self.config.base_url}/v1/payments/{provider_payment_id}/refund"
        start = time.perf_counter()
        client, should_close = self._open_client()
        try:
            resp = client.post(
                url,
                json=payload,
                headers=self._headers(idempotency_key=idem_header_val),
            )
            duration_ms = (time.perf_counter() - start) * 1000.0
            return self._parse_http_response(
                resp,
                operation="execute",
                duration_ms=duration_ms,
                refund_id=validated.refund_id,
            )
        except httpx.TimeoutException as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            self._observe(
                operation="execute",
                outcome="timeout",
                duration_ms=duration_ms,
                refund_id=validated.refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason=(
                    "Razorpay timeout; refund may have been processed remotely "
                    f"({self._scrub(sanitize_exception_message(exc))})"
                )[:500],
            )
        except httpx.HTTPError as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            self._observe(
                operation="execute",
                outcome="outage",
                duration_ms=duration_ms,
                refund_id=validated.refund_id,
            )
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason=(
                    "Razorpay transport failure; outcome unknown "
                    f"({self._scrub(sanitize_exception_message(exc))})"
                )[:500],
            )
        finally:
            if should_close:
                client.close()

    def lookup_refund(self, request: PaymentGatewayLookupRequest) -> PaymentGatewayResponse:
        """Read-only Razorpay refund lookup by `rfnd_...` or `pay_...` refund list (bounded GET retries)."""
        validated = (
            request
            if isinstance(request, PaymentGatewayLookupRequest)
            else PaymentGatewayLookupRequest.model_validate(request)
        )
        clean_ref = (validated.gateway_reference or "").strip()
        clean_pay_id = (validated.provider_payment_id or "").strip()
        if not clean_ref and not clean_pay_id:
            return PaymentGatewayResponse(
                success=False,
                provider_status="unknown",
                gateway_reference=None,
                failure_reason="Razorpay lookup requires gateway_reference (rfnd_...) or provider_payment_id (pay_...)",
            )

        max_attempts = 1 + int(self.config.max_retries)
        client, should_close = self._open_client()
        try:
            for idx in range(max_attempts):
                start = time.perf_counter()
                try:
                    if clean_ref:
                        url = (
                            f"{self.config.base_url}/v1/payments/{clean_pay_id}/refunds/{clean_ref}"
                            if clean_pay_id
                            else f"{self.config.base_url}/v1/refunds/{clean_ref}"
                        )
                        resp = client.get(url, headers=self._headers())
                        duration_ms = (time.perf_counter() - start) * 1000.0
                        if resp.status_code == 404:
                            self._observe(
                                operation="lookup",
                                outcome="not_found",
                                duration_ms=duration_ms,
                                refund_id=validated.refund_id,
                            )
                            return PaymentGatewayResponse(
                                success=False,
                                provider_status="unknown",
                                gateway_reference=clean_ref,
                                failure_reason=f"Razorpay refund '{clean_ref}' was not found",
                            )
                        if resp.status_code in {408, 429, 500, 502, 503, 504} and idx < max_attempts - 1:
                            continue
                        return self._parse_http_response(
                            resp,
                            operation="lookup",
                            duration_ms=duration_ms,
                            refund_id=validated.refund_id,
                        )

                    url = f"{self.config.base_url}/v1/payments/{clean_pay_id}/refunds"
                    resp = client.get(url, headers=self._headers())
                    duration_ms = (time.perf_counter() - start) * 1000.0
                    if resp.status_code in {408, 429, 500, 502, 503, 504} and idx < max_attempts - 1:
                        continue
                    if resp.status_code != 200:
                        return self._parse_http_response(
                            resp,
                            operation="lookup",
                            duration_ms=duration_ms,
                            refund_id=validated.refund_id,
                        )
                    body = resp.json()
                    items = body.get("items") if isinstance(body, dict) else None
                    if not isinstance(items, list):
                        return PaymentGatewayResponse(
                            success=False,
                            provider_status="unknown",
                            gateway_reference=None,
                            failure_reason="Razorpay payment refunds list response lacked items array",
                        )

                    attempt_suffix_match = re.search(r"-att-(\d+)$", validated.idempotency_key or "")
                    expected_receipt = (
                        f"vira-r{validated.refund_id}-a{attempt_suffix_match.group(1)}"[:40]
                        if attempt_suffix_match
                        else None
                    )
                    exact_attempt_matches: list[dict[str, Any]] = []
                    refund_level_matches: list[dict[str, Any]] = []
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        notes_map = item.get("notes") if isinstance(item.get("notes"), dict) else {}
                        receipt_str = str(item.get("receipt") or "").strip()
                        is_exact_attempt = (
                            (
                                validated.idempotency_key
                                and str(notes_map.get("idempotency_key") or "").strip()
                                == validated.idempotency_key
                            )
                            or (expected_receipt is not None and receipt_str == expected_receipt)
                        )
                        is_same_refund = (
                            str(notes_map.get("refund_id") or "").strip() == str(validated.refund_id)
                            or receipt_str.startswith(f"vira-r{validated.refund_id}-")
                        )
                        if is_exact_attempt:
                            exact_attempt_matches.append(item)
                        if is_exact_attempt or is_same_refund:
                            refund_level_matches.append(item)

                    processed_matches = [
                        m
                        for m in refund_level_matches
                        if str(m.get("status") or "").strip().lower() == "processed"
                    ]
                    if len(processed_matches) == 1:
                        return self._parse_razorpay_refund_object(
                            processed_matches[0],
                            operation="lookup",
                            duration_ms=duration_ms,
                            refund_id=validated.refund_id,
                        )
                    if len(processed_matches) > 1:
                        return PaymentGatewayResponse(
                            success=False,
                            provider_status="unknown",
                            gateway_reference=None,
                            failure_reason="Multiple processed Razorpay refunds found for this refund_id; manual verification required",
                        )

                    selected = (
                        exact_attempt_matches
                        if exact_attempt_matches
                        else refund_level_matches
                    )
                    if len(selected) == 1:
                        return self._parse_razorpay_refund_object(
                            selected[0],
                            operation="lookup",
                            duration_ms=duration_ms,
                            refund_id=validated.refund_id,
                        )
                    if len(selected) > 1:
                        return PaymentGatewayResponse(
                            success=False,
                            provider_status="unknown",
                            gateway_reference=None,
                            failure_reason="Multiple Razorpay refunds matched lookup metadata; manual verification required",
                        )
                    return PaymentGatewayResponse(
                        success=False,
                        provider_status="unknown",
                        gateway_reference=None,
                        failure_reason="No matching Razorpay refund found for this payment",
                    )
                except (httpx.TimeoutException, httpx.HTTPError) as exc:
                    duration_ms = (time.perf_counter() - start) * 1000.0
                    if idx < max_attempts - 1:
                        continue
                    self._observe(
                        operation="lookup",
                        outcome="timeout" if isinstance(exc, httpx.TimeoutException) else "outage",
                        duration_ms=duration_ms,
                        refund_id=validated.refund_id,
                    )
                    return PaymentGatewayResponse(
                        success=False,
                        provider_status="unknown",
                        gateway_reference=clean_ref or None,
                        failure_reason=(
                            f"Razorpay lookup error ({self._scrub(sanitize_exception_message(exc))})"
                        )[:500],
                    )
        finally:
            if should_close:
                client.close()

        return PaymentGatewayResponse(
            success=False,
            provider_status="unknown",
            gateway_reference=clean_ref or None,
            failure_reason="Razorpay lookup exhausted retries without conclusive status",
        )


class PaymentExecutionResult(BaseModel):
    """Structured result returned after executing one refund payment attempt."""

    refund_id: int
    attempt_id: int | None = None
    attempt_number: int | None = None
    execution_status: Literal["succeeded", "failed", "error", "blocked"]
    refund_status: str
    gateway_reference: str | None = None
    failure_reason: str | None = None
    message: str


def _safe_error_reason(exc: Exception) -> str:
    return sanitize_exception_message(exc, max_length=500)


def _safe_update_payment_attempt_status(
    db: Session,
    *,
    attempt_id: int,
    attempt_status: str,
    failure_reason: str | None = None,
    gateway_reference: str | None = None,
    provider_name: str | None = None,
) -> None:
    """Update payment attempt status while keeping compatibility with legacy 4-arg test mocks."""
    try:
        update_payment_attempt_status(
            db,
            attempt_id=attempt_id,
            attempt_status=attempt_status,
            failure_reason=failure_reason,
            gateway_reference=gateway_reference,
            provider_name=provider_name,
        )
    except TypeError:
        update_payment_attempt_status(
            db,
            attempt_id=attempt_id,
            attempt_status=attempt_status,
            failure_reason=failure_reason,
        )


def execute_refund_payment(
    db: Session,
    refund_id: int,
    authorizer: ReviewerAuthorizer | None = None,
    gateway: PaymentGateway | None = None,
    actor_id: str | None = None,
    expected_attempt_number: int | None = None,
    currency: str | None = None,
) -> PaymentExecutionResult:
    """Execute a single authorized refund payment attempt via the mock payment gateway.

    Transaction & rollback ownership:
    - Each underlying CRUD/service call (`transition_refund_status`, `create_payment_attempt`,
      `update_payment_attempt_status`, `record_audit_event`) commits its own step atomically.
    - Before invoking the gateway, `RefundRequest` is locked (`FOR UPDATE`) and transitioned to
      `executing`, and a `PaymentAttempt` row is persisted in `processing` status so concurrent
      execution is blocked and attempt history is preserved even if the gateway raises.
    - Any `SQLAlchemyError` triggers `db.rollback()` and is re-raised.
    - Any gateway exception rolls back uncommitted ORM state, records a failed attempt,
      transitions the refund to `failed`, logs an audit event, and returns an `error` result.
    """

    if refund_id <= 0:
        raise ValueError("refund_id must be a positive integer")

    if actor_id is not None:
        _validate_human_reviewer_identity(actor_id)

    if authorizer is None:
        raise PermissionError(
            "Backend reviewer authorization callback is required before refund execution"
        )

    active_gateway: PaymentGateway = gateway if gateway is not None else MockPaymentGateway()

    try:
        # 1. Load and lock the refund request to serialize concurrent execution checks.
        refund = (
            db.query(RefundRequest)
            .filter(RefundRequest.refund_id == refund_id)
            .with_for_update()
            .first()
        )
        if refund is None:
            raise ValueError(f"Refund request with id {refund_id} does not exist")

        current_status = refund.refund_status.strip().lower()

        # 2. If already executing or terminal-completed/rejected, check idempotency and block.
        if current_status in _CONCURRENT_BLOCKED_STATUSES:
            db.commit()
            idem_blocked = check_execution_idempotency(
                db,
                refund_id=refund_id,
                authorizer=authorizer,
            )
            return PaymentExecutionResult(
                refund_id=refund_id,
                attempt_id=None,
                attempt_number=None,
                execution_status="blocked",
                refund_status=current_status,
                gateway_reference=None,
                failure_reason=idem_blocked.reason,
                message=idem_blocked.reason,
            )

        # 3-5. Independently verify authorized human approval (missing/pending/rejected/AI fail closed).
        approval_check = verify_authorized_approval(
            db,
            refund_id=refund_id,
            authorizer=authorizer,
        )
        if not approval_check.is_authorized:
            db.rollback()
            record_audit_event(
                db,
                event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                description=(
                    f"Blocked payment execution for refund {refund_id}: {approval_check.reason}"
                ),
                refund_id=refund_id,
            )
            raise PermissionError(
                f"Cannot execute refund {refund_id}: {approval_check.reason}"
            )

        # Re-read status and confirm it permits execution.
        db.refresh(refund)
        current_status = refund.refund_status.strip().lower()
        if current_status not in EXECUTABLE_REFUND_STATUSES:
            db.rollback()
            record_audit_event(
                db,
                event_type=EVENT_INVALID_STATUS_TRANSITION,
                description=(
                    f"Blocked payment execution for refund {refund_id} in non-executable status '{current_status}'"
                ),
                refund_id=refund_id,
            )
            raise ValueError(
                f"Refund {refund_id} in status '{current_status}' does not permit payment execution"
            )

        # 6-7. Check execution idempotency and obtain next valid attempt number (1..3).
        idem_check = check_execution_idempotency(
            db,
            refund_id=refund_id,
            authorizer=authorizer,
        )
        if not idem_check.can_execute or idem_check.next_attempt_number is None:
            return PaymentExecutionResult(
                refund_id=refund_id,
                attempt_id=None,
                attempt_number=None,
                execution_status="blocked",
                refund_status=idem_check.refund_status,
                gateway_reference=None,
                failure_reason=idem_check.reason,
                message=idem_check.reason,
            )

        attempt_number = idem_check.next_attempt_number

        if (
            expected_attempt_number is not None
            and attempt_number != expected_attempt_number
        ):
            return PaymentExecutionResult(
                refund_id=refund_id,
                attempt_id=None,
                attempt_number=None,
                execution_status="blocked",
                refund_status=idem_check.refund_status,
                gateway_reference=None,
                failure_reason=(
                    f"Concurrent attempt mismatch: expected attempt {expected_attempt_number}, "
                    f"but next available attempt is {attempt_number}"
                ),
                message=(
                    f"Concurrent attempt mismatch for refund {refund_id}: "
                    f"expected attempt {expected_attempt_number}, got {attempt_number}"
                ),
            )

        payment_tx = get_payment_by_id(db, refund.transaction_id)
        raw_pid = getattr(payment_tx, "provider_payment_id", None) if payment_tx is not None else None
        safe_provider_payment_id = raw_pid if isinstance(raw_pid, str) and raw_pid.strip() else None
        raw_tx_provider = getattr(payment_tx, "payment_provider", None) if payment_tx is not None else None
        tx_provider = raw_tx_provider.strip().lower() if isinstance(raw_tx_provider, str) else ""
        raw_tx_currency = getattr(payment_tx, "currency", None) if payment_tx is not None else None
        normalized_tx_currency = normalize_and_validate_currency(
            raw_tx_currency if isinstance(raw_tx_currency, str) else None,
            allow_none=True,
            field_name="payment.currency",
        )
        normalized_caller_currency = normalize_and_validate_currency(
            currency,
            allow_none=True,
            field_name="currency",
        )

        if (
            normalized_tx_currency is not None
            and normalized_caller_currency is not None
            and normalized_caller_currency != normalized_tx_currency
        ):
            db.rollback()
            record_audit_event(
                db,
                event_type=EVENT_INVALID_STATUS_TRANSITION,
                description=(
                    f"Blocked payment execution for refund {refund_id}: caller currency "
                    f"'{normalized_caller_currency}' mismatches stored PaymentTransaction.currency '{normalized_tx_currency}'"
                ),
                refund_id=refund_id,
            )
            raise ValueError(
                f"Caller currency '{normalized_caller_currency}' does not match stored "
                f"PaymentTransaction.currency '{normalized_tx_currency}'"
            )

        is_live_payment = bool(
            isinstance(active_gateway, (RazorpayPaymentGateway, HTTPPaymentGateway))
            or not isinstance(active_gateway, MockPaymentGateway)
            or tx_provider in {"razorpay", "http"}
            or safe_provider_payment_id is not None
        )
        if is_live_payment and normalized_tx_currency is None:
            db.rollback()
            record_audit_event(
                db,
                event_type=EVENT_INVALID_STATUS_TRANSITION,
                description=(
                    f"Blocked payment execution for refund {refund_id}: live PaymentTransaction "
                    "is missing stored currency; manual resolution required"
                ),
                refund_id=refund_id,
            )
            raise MissingPaymentCurrencyError(
                f"Cannot execute live refund {refund_id}: PaymentTransaction.currency is missing; manual resolution required"
            )

        effective_currency = normalized_tx_currency or normalized_caller_currency
        if effective_currency is not None:
            validate_decimal_amount_precision(
                refund.refund_amount,
                effective_currency,
                field_name="refund_amount",
            )
        else:
            validate_decimal_amount_precision(
                refund.refund_amount,
                None,
                field_name="refund_amount",
            )

        # Build & validate sanitized gateway request BEFORE mutating refund/attempt state.
        gateway_request = PaymentGatewayRequest(
            refund_id=refund.refund_id,
            order_id=refund.order_id,
            transaction_id=refund.transaction_id,
            amount=refund.refund_amount,
            attempt_number=attempt_number,
            idempotency_key=f"vira-refund-{refund.refund_id}-att-{attempt_number}",
            provider_payment_id=safe_provider_payment_id,
            currency=effective_currency,
        )

        # Transition atomically to 'executing' under row lock; if another worker raced ahead, block safely.
        try:
            transition_refund_status(
                db,
                refund_id=refund_id,
                target_status="executing",
                authorizer=authorizer,
                reason=f"Starting mock payment attempt {attempt_number}",
            )
        except ValueError as exc:
            db.rollback()
            latest = (
                db.query(RefundRequest)
                .filter(RefundRequest.refund_id == refund_id)
                .first()
            )
            latest_status = latest.refund_status.strip().lower() if latest else current_status
            if latest_status in _CONCURRENT_BLOCKED_STATUSES:
                return PaymentExecutionResult(
                    refund_id=refund_id,
                    attempt_id=None,
                    attempt_number=None,
                    execution_status="blocked",
                    refund_status=latest_status,
                    gateway_reference=None,
                    failure_reason=f"Concurrent execution blocked while refund is '{latest_status}'",
                    message=f"Concurrent execution blocked while refund {refund_id} is '{latest_status}'",
                )
            raise exc

        provider_name = (
            "razorpay"
            if isinstance(active_gateway, RazorpayPaymentGateway)
            else ("http" if isinstance(active_gateway, HTTPPaymentGateway) else "mock")
        )

        # Persist single PaymentAttempt before calling the gateway.
        attempt = create_payment_attempt(
            db,
            PaymentAttemptCreate(
                refund_id=refund_id,
                attempt_number=attempt_number,
                attempt_status="processing",
                failure_reason=None,
                provider_name=provider_name,
            ),
        )

        try:
            gateway_response = active_gateway.execute_refund(gateway_request)
        except Exception as exc:
            db.rollback()
            safe_reason = _safe_error_reason(exc)
            update_payment_attempt_status(
                db,
                attempt_id=attempt.attempt_id,
                attempt_status="failed",
                failure_reason=safe_reason,
            )
            transition_refund_status(
                db,
                refund_id=refund_id,
                target_status="failed",
                authorizer=authorizer,
                reason=f"Gateway exception during attempt {attempt_number}",
            )
            record_audit_event(
                db,
                event_type=EVENT_PAYMENT_EXECUTION_ERROR,
                description=(
                    f"Payment attempt {attempt.attempt_id} (attempt #{attempt_number}) "
                    f"encountered {type(exc).__name__}"
                ),
                refund_id=refund_id,
            )
            logger.exception(
                "Gateway exception during refund %s attempt %s",
                refund_id,
                attempt_number,
            )
            return PaymentExecutionResult(
                refund_id=refund_id,
                attempt_id=attempt.attempt_id,
                attempt_number=attempt_number,
                execution_status="error",
                refund_status="failed",
                gateway_reference=None,
                failure_reason=safe_reason,
                message=f"Payment gateway error during attempt {attempt_number}: {safe_reason}",
            )

        if gateway_response.success:
            ref = gateway_response.gateway_reference
            _safe_update_payment_attempt_status(
                db,
                attempt_id=attempt.attempt_id,
                attempt_status="succeeded",
                gateway_reference=ref,
                provider_name=provider_name,
            )
            transition_refund_status(
                db,
                refund_id=refund_id,
                target_status="executed",
                authorizer=authorizer,
                reason=f"Payment attempt {attempt_number} ({provider_name}) succeeded",
            )
            record_audit_event(
                db,
                event_type=EVENT_PAYMENT_EXECUTION_SUCCEEDED,
                description=(
                    f"Payment attempt {attempt.attempt_id} (attempt #{attempt_number}) succeeded"
                    + (f" (gateway_reference={ref})" if ref else "")
                ),
                refund_id=refund_id,
            )
            logger.info(
                "Refund %s attempt %s succeeded (attempt_id=%s, ref=%s)",
                refund_id,
                attempt_number,
                attempt.attempt_id,
                ref,
            )
            return PaymentExecutionResult(
                refund_id=refund_id,
                attempt_id=attempt.attempt_id,
                attempt_number=attempt_number,
                execution_status="succeeded",
                refund_status="executed",
                gateway_reference=ref,
                failure_reason=None,
                message=f"Refund payment attempt {attempt_number} succeeded",
            )

        if gateway_response.provider_status.strip().lower() in _AMBIGUOUS_PROVIDER_STATUSES:
            safe_ambiguous = (
                gateway_response.failure_reason.strip()[:500]
                if gateway_response.failure_reason and gateway_response.failure_reason.strip()
                else f"Ambiguous gateway response status '{gateway_response.provider_status}'"
            )
            ambiguous_ref = gateway_response.gateway_reference
            _safe_update_payment_attempt_status(
                db,
                attempt_id=attempt.attempt_id,
                attempt_status="unknown",
                failure_reason=safe_ambiguous,
                gateway_reference=ambiguous_ref,
                provider_name=provider_name,
            )
            transition_refund_status(
                db,
                refund_id=refund_id,
                target_status="failed",
                authorizer=authorizer,
                reason=f"Ambiguous gateway outcome on attempt {attempt_number}",
            )
            record_audit_event(
                db,
                event_type=EVENT_PAYMENT_EXECUTION_ERROR,
                description=(
                    f"Payment attempt {attempt.attempt_id} (attempt #{attempt_number}) "
                    f"returned ambiguous status '{gateway_response.provider_status}'"
                    + (f" (gateway_reference={ambiguous_ref})" if ambiguous_ref else "")
                ),
                refund_id=refund_id,
            )
            return PaymentExecutionResult(
                refund_id=refund_id,
                attempt_id=attempt.attempt_id,
                attempt_number=attempt_number,
                execution_status="error",
                refund_status="failed",
                gateway_reference=ambiguous_ref,
                failure_reason=safe_ambiguous,
                message=f"Ambiguous gateway outcome during attempt {attempt_number}: {safe_ambiguous}",
            )

        safe_failure = (
            gateway_response.failure_reason.strip()[:500]
            if gateway_response.failure_reason and gateway_response.failure_reason.strip()
            else f"Payment gateway ({provider_name}) declined refund"
        )
        failed_ref = gateway_response.gateway_reference
        _safe_update_payment_attempt_status(
            db,
            attempt_id=attempt.attempt_id,
            attempt_status="failed",
            failure_reason=safe_failure,
            gateway_reference=failed_ref,
            provider_name=provider_name,
        )
        transition_refund_status(
            db,
            refund_id=refund_id,
            target_status="failed",
            authorizer=authorizer,
            reason=f"Mock payment attempt {attempt_number} failed",
        )
        record_audit_event(
            db,
            event_type=EVENT_PAYMENT_EXECUTION_FAILED,
            description=(
                f"Payment attempt {attempt.attempt_id} (attempt #{attempt_number}) failed: {safe_failure}"
            ),
            refund_id=refund_id,
        )
        logger.warning(
            "Refund %s attempt %s failed (attempt_id=%s): %s",
            refund_id,
            attempt_number,
            attempt.attempt_id,
            safe_failure,
        )
        return PaymentExecutionResult(
            refund_id=refund_id,
            attempt_id=attempt.attempt_id,
            attempt_number=attempt_number,
            execution_status="failed",
            refund_status="failed",
            gateway_reference=None,
            failure_reason=safe_failure,
            message=f"Mock refund payment attempt {attempt_number} failed: {safe_failure}",
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database error during payment execution for refund %s", refund_id)
        raise
