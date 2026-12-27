"""Service helpers for secure, credential-free login and session activity auditing."""

from typing import Any

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.api.auth import (
    AuthenticatedCaller,
    DevTokenAuthenticator,
    OIDCJWTAuthenticator,
)
from src.database.crud.login_activity import create_login_activity_event
from src.utils.logger import get_correlation_context, get_logger, sanitize_log_text

logger = get_logger(__name__)

_FAILURE_REASON_RULES: tuple[tuple[str, str], ...] = (
    ("token_expired", "access_token_expired"),
    ("required", "missing_credentials"),
    ("unconfigured", "auth_not_configured"),
    ("jwks_unavailable", "jwks_unavailable"),
    ("untrusted_algorithm", "unsupported_algorithm"),
    ("malformed_jwt", "malformed_jwt_header"),
    ("invalid_jwt", "invalid_or_expired_token"),
    ("invalid or expired", "invalid_or_expired_token"),
    ("invalid authentication credentials", "invalid_credentials"),
    ("does not grant an authorized role", "unauthorized_role"),
    ("conflicting role claims", "conflicting_role_claims"),
    ("conflicting identity claims", "conflicting_identity_claims"),
    ("verified email is required", "unverified_email"),
    ("boolean true", "invalid_email_verified_claim"),
    ("manual linking", "identity_conflict"),
    ("customer identifier claim", "missing_customer_id"),
    ("reviewer identifier claim", "missing_reviewer_id"),
    ("reviewer identity rejected", "invalid_reviewer_identity"),
)


def resolve_auth_provider(
    caller_id: str | None,
    *,
    is_dev_auth: bool = False,
    auth_mode: str | None = None,
) -> str:
    """Derive a low-cardinality authentication provider label from verified backend identity."""
    if is_dev_auth:
        return "dev"
    sub = (caller_id or "").strip().lower()
    if sub.startswith("google-oauth2|") or sub.startswith("google|"):
        return "google"
    if sub.startswith("auth0|"):
        return "auth0"
    if sub:
        return "oidc"
    clean_mode = (auth_mode or "").strip().lower()
    if clean_mode in {"dev", "oidc"}:
        return clean_mode
    return "unknown"


def classify_auth_failure_reason(detail: Any, *, default: str = "auth_failed") -> str:
    """Map an auth error detail to a bounded, non-sensitive error category."""
    raw = str(detail or "").strip().lower()
    if not raw:
        return default
    for needle, label in _FAILURE_REASON_RULES:
        if needle in raw:
            return label
    sanitized = sanitize_log_text(raw, redact_emails=True, max_length=60)
    return sanitized or default


def record_login_activity_safely(
    db: Any,
    *,
    event_type: str,
    outcome: str,
    caller_id: str | None = None,
    customer_id: int | None = None,
    reviewer_id: str | None = None,
    email: str | None = None,
    display_name: str | None = None,
    role: str | None = None,
    auth_provider: str = "unknown",
    failure_reason: str | None = None,
    request_id: str | None = None,
) -> None:
    """Record a login activity event without breaking requests if DB is mocked or unavailable."""
    if not isinstance(db, Session):
        return
    resolved_req_id = request_id or get_correlation_context().get("request_id")
    try:
        create_login_activity_event(
            db,
            event_type=event_type,
            outcome=outcome,
            caller_id=caller_id,
            customer_id=customer_id,
            reviewer_id=reviewer_id,
            email=email,
            display_name=display_name,
            role=role,
            auth_provider=auth_provider,
            failure_reason=failure_reason,
            request_id=str(resolved_req_id) if resolved_req_id else None,
        )
    except (SQLAlchemyError, ValueError) as exc:
        logger.warning(
            "Skipped login activity persistence (%s)",
            type(exc).__name__,
        )


def record_caller_auth_event(
    db: Any,
    *,
    caller: AuthenticatedCaller,
    event_type: str,
    outcome: str = "success",
    failure_reason: str | None = None,
    request_id: str | None = None,
) -> None:
    """Persist an authenticated lifecycle event using strictly backend-verified caller context."""
    role_summary = ",".join(caller.roles) if getattr(caller, "roles", None) else caller.role
    record_login_activity_safely(
        db,
        event_type=event_type,
        outcome=outcome,
        caller_id=caller.caller_id,
        customer_id=caller.customer_id,
        reviewer_id=caller.reviewer_id,
        email=caller.oidc_email,
        display_name=caller.oidc_name,
        role=role_summary[:40],
        auth_provider=resolve_auth_provider(caller.caller_id, is_dev_auth=caller.is_dev_auth),
        failure_reason=failure_reason,
        request_id=request_id,
    )


def record_failed_auth_attempt(
    db: Any,
    *,
    authenticator: Any,
    bearer_token: str | None,
    failure_detail: Any,
    auth_mode: str | None = None,
    request_id: str | None = None,
) -> None:
    """Persist a failed login or expired session event without trusting unverified JWT claims."""
    if isinstance(authenticator, OIDCJWTAuthenticator):
        verified_info, audit_reason = authenticator.inspect_verified_claims_ignoring_expiry(
            bearer_token
        )
        if verified_info is not None:
            is_expired = audit_reason == "token_expired"
            event_type = "session_expired" if is_expired else "login_failure"
            reason = (
                "access_token_expired"
                if is_expired
                else classify_auth_failure_reason(failure_detail)
            )
            sub = verified_info.get("caller_id")
            record_login_activity_safely(
                db,
                event_type=event_type,
                outcome="failure",
                caller_id=sub,
                email=verified_info.get("email"),
                display_name=verified_info.get("display_name"),
                role=verified_info.get("role") or "unknown",
                auth_provider=resolve_auth_provider(sub, auth_mode="oidc"),
                failure_reason=reason,
                request_id=request_id,
            )
            return

        record_login_activity_safely(
            db,
            event_type="login_failure",
            outcome="failure",
            caller_id=None,
            role="unknown",
            auth_provider="oidc",
            failure_reason=classify_auth_failure_reason(audit_reason or failure_detail),
            request_id=request_id,
        )
        return

    provider = "dev" if isinstance(authenticator, DevTokenAuthenticator) else resolve_auth_provider(
        None, auth_mode=auth_mode
    )
    record_login_activity_safely(
        db,
        event_type="login_failure",
        outcome="failure",
        caller_id=None,
        role="unknown",
        auth_provider=provider,
        failure_reason=classify_auth_failure_reason(failure_detail),
        request_id=request_id,
    )
