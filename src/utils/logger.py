"""Structured, secret-sanitized, correlation-aware logging utilities for VIRA AI."""

from collections.abc import Iterator
import contextlib
import contextvars
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
from typing import Any

# Create logs directory in the project root
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "vira_ai.log"

_CORRELATION_CTX: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "_vira_log_correlation",
    default={},
)

_BEARER_PATTERN = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/=]+", re.IGNORECASE)
_KV_SECRET_PATTERN = re.compile(
    r"((?:password|passwd|secret|api_key|groq_api_key|webhook_secret|auth_token|bearer|token|authorization)"
    r"\s*[=:]\s*['\"]?)([^\s,;'\"}]+)",
    re.IGNORECASE,
)
_DSN_CREDENTIAL_PATTERN = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://[^\s:/@]+:)([^\s@]+)(@)")
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def sanitize_log_text(value: Any, *, redact_emails: bool = False, max_length: int = 1000) -> str:
    """Redact credentials, DSN passwords, Bearer tokens, and optional emails from text."""
    text = str(value) if value is not None else ""
    text = _DSN_CREDENTIAL_PATTERN.sub(r"\1[REDACTED]\3", text)
    text = _BEARER_PATTERN.sub(r"\1[REDACTED]", text)
    text = _KV_SECRET_PATTERN.sub(r"\1[REDACTED]", text)
    if redact_emails:
        text = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    if len(text) > max_length:
        text = text[: max_length - 3] + "..."
    return text


def sanitize_exception_message(exc: Exception, max_length: int = 300) -> str:
    """Format an exception safely without stack traces or embedded credentials."""
    detail = sanitize_log_text(str(exc).strip(), redact_emails=True, max_length=max_length)
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


def get_correlation_context() -> dict[str, Any]:
    """Return a copy of the active request/workflow correlation context."""
    return dict(_CORRELATION_CTX.get())


@contextlib.contextmanager
def bind_correlation_context(
    *,
    request_id: str | None = None,
    thread_id: str | None = None,
    refund_id: int | None = None,
    operation: str | None = None,
) -> Iterator[None]:
    """Bind request/workflow correlation identifiers scoped safely to the current context."""
    current = dict(_CORRELATION_CTX.get())
    if request_id is not None:
        current["request_id"] = request_id
    if thread_id is not None:
        current["thread_id"] = thread_id
    if refund_id is not None:
        current["refund_id"] = refund_id
    if operation is not None:
        current["operation"] = operation
    token = _CORRELATION_CTX.set(current)
    try:
        yield
    finally:
        _CORRELATION_CTX.reset(token)


class CorrelationSanitizingFilter(logging.Filter):
    """Inject correlation metadata and sanitize formatted log strings on every record."""

    def __init__(self, *, service_name: str = "VIRA_AI", environment: str | None = None) -> None:
        super().__init__()
        self.service_name = service_name
        self.environment = environment

    def filter(self, record: logging.LogRecord) -> bool:
        ctx = _CORRELATION_CTX.get()
        record.service = getattr(record, "service", None) or self.service_name
        record.environment = (
            getattr(record, "environment", None)
            or self.environment
            or os.getenv("APP_ENV", "development")
        )
        record.request_id = getattr(record, "request_id", None) or ctx.get("request_id")
        record.thread_id = getattr(record, "thread_id", None) or ctx.get("thread_id")
        record.refund_id = (
            getattr(record, "refund_id")
            if getattr(record, "refund_id", None) is not None
            else ctx.get("refund_id")
        )
        record.operation = getattr(record, "operation", None) or ctx.get("operation")
        record.outcome = getattr(record, "outcome", None)
        record.duration_ms = getattr(record, "duration_ms", None)

        # Render args safely before sanitizing so no raw tokens leak in formatted message.
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = sanitize_log_text(rendered, redact_emails=True)
        record.args = ()
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Emit structured JSON log lines with consistent observability fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "service": getattr(record, "service", "VIRA_AI"),
            "environment": getattr(record, "environment", "development"),
            "logger": record.name,
            "request_id": getattr(record, "request_id", None),
            "thread_id": getattr(record, "thread_id", None),
            "refund_id": getattr(record, "refund_id", None),
            "operation": getattr(record, "operation", None),
            "outcome": getattr(record, "outcome", None),
            "duration_ms": getattr(record, "duration_ms", None),
            "message": sanitize_log_text(record.getMessage(), redact_emails=True),
        }
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)


class ReadableStructuredFormatter(logging.Formatter):
    """Readable local development formatter preserving request/thread correlation tags."""

    def format(self, record: logging.LogRecord) -> str:
        base = sanitize_log_text(super().format(record), redact_emails=True, max_length=2000)
        tags: list[str] = []
        req_id = getattr(record, "request_id", None)
        tid = getattr(record, "thread_id", None)
        rid = getattr(record, "refund_id", None)
        op = getattr(record, "operation", None)
        out = getattr(record, "outcome", None)
        dur = getattr(record, "duration_ms", None)
        if req_id:
            tags.append(f"req={req_id}")
        if tid:
            tags.append(f"thread={tid}")
        if rid is not None:
            tags.append(f"refund={rid}")
        if op:
            tags.append(f"op={op}")
        if out:
            tags.append(f"outcome={out}")
        if dur is not None:
            tags.append(f"duration_ms={dur}")
        return f"{base} [{' '.join(tags)}]" if tags else base


def configure_logging(
    *,
    log_format: str | None = None,
    log_level: str | None = None,
    service_name: str | None = None,
    environment: str | None = None,
) -> None:
    """Configure root logger with correlation filtering and JSON or readable text formatting."""
    resolved_fmt = (log_format or os.getenv("LOG_FORMAT") or "text").strip().lower()
    resolved_level = (log_level or os.getenv("LOG_LEVEL") or "INFO").strip().upper()
    resolved_service = (service_name or os.getenv("APP_NAME") or "VIRA_AI").strip()
    resolved_env = (environment or os.getenv("APP_ENV") or "development").strip()

    formatter: logging.Formatter = (
        StructuredJsonFormatter()
        if resolved_fmt == "json"
        else ReadableStructuredFormatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    corr_filter = CorrelationSanitizingFilter(
        service_name=resolved_service,
        environment=resolved_env,
    )

    root = logging.getLogger()
    root.setLevel(getattr(logging, resolved_level, logging.INFO))
    if not root.handlers:
        root.addHandler(logging.FileHandler(LOG_FILE, encoding="utf-8"))
        root.addHandler(logging.StreamHandler())

    for handler in root.handlers:
        handler.setFormatter(formatter)
        handler.filters = [f for f in handler.filters if not isinstance(f, CorrelationSanitizingFilter)]
        handler.addFilter(corr_filter)


configure_logging()


def log_operation(
    target_logger: logging.Logger,
    level: int,
    message: str,
    *,
    operation: str,
    outcome: str,
    duration_ms: float | None = None,
    refund_id: int | None = None,
    thread_id: str | None = None,
) -> None:
    """Emit a structured operational log without breaking on logger/context failures."""
    extra: dict[str, Any] = {
        "operation": operation,
        "outcome": outcome,
    }
    if duration_ms is not None:
        extra["duration_ms"] = round(float(duration_ms), 2)
    if refund_id is not None:
        extra["refund_id"] = refund_id
    if thread_id is not None:
        extra["thread_id"] = thread_id
    target_logger.log(level, message, extra=extra)


def get_logger(name: str) -> logging.Logger:
    """Return a logger for the requested module."""
    return logging.getLogger(name)
