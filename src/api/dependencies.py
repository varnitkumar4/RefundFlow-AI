from collections.abc import Generator, Mapping, Sequence
import hashlib
import hmac
import time
from typing import Any, Literal

from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.api.auth import (
    ALLOWED_OIDC_ALGORITHMS,
    AuthenticatedCaller,
    CallerAuthenticator,
    CallerRole,
    DevTokenAuthenticator,
    JWKSProvider,
    OIDCClaimsMapping,
    OIDCJWTAuthenticator,
)
from src.api.thread_store import WorkflowThreadStoreProtocol
from src.database.connection import SessionLocal
from src.database.crud.approval import (
    ReviewerAuthorizer,
    _validate_human_reviewer_identity,
)
from src.database.crud.customer import (
    CustomerIdentityConflictError,
    CustomerOnboardingError,
    UnverifiedCustomerEmailError,
    get_customer_by_id,
    get_or_create_customer_by_oidc_sub,
)
from src.services.approval_service import DEFAULT_REVIEW_QUEUE_ID
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_db(request: Request) -> Generator[Session, None, None]:
    """Provide a short-lived SQLAlchemy Session for API requests with safe rollback/close."""

    session_factory = getattr(request.app.state, "session_factory", SessionLocal)
    db: Session = session_factory()
    try:
        yield db
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass
        raise
    finally:
        db.close()


def get_workflow(request: Request) -> Any:
    """Return the single compiled LangGraph workflow initialized during FastAPI lifespan."""
    wf = getattr(request.app.state, "workflow", None)
    if wf is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Refund workflow engine is unavailable",
        )
    return wf


def get_thread_store(request: Request) -> WorkflowThreadStoreProtocol:
    """Return the shared WorkflowThreadStore from app state."""
    store = getattr(request.app.state, "thread_store", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Workflow thread store is unavailable",
        )
    return store


def _extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", maxsplit=1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    if not token or any(ch.isspace() for ch in token):
        return None
    return token


def get_current_caller(
    request: Request,
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> AuthenticatedCaller:
    """Fail-closed authentication dependency overridable cleanly in FastAPI tests."""

    authenticator = getattr(request.app.state, "authenticator", None)
    if authenticator is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication provider is not configured (fail-closed)",
        )
    token = _extract_bearer_token(authorization)
    caller = authenticator.authenticate(token)
    if (
        caller.has_role("customer")
        and len(caller.roles) == 1
        and not caller.is_dev_auth
        and caller.customer_id is None
    ):
        demo_mode_enabled = bool(getattr(request.app.state, "demo_mode", False))
        try:
            customer = get_or_create_customer_by_oidc_sub(
                db,
                sub=caller.caller_id,
                email=caller.oidc_email,
                email_verified=caller.oidc_email_verified,
                name=caller.oidc_name,
                demo_mode=demo_mode_enabled,
            )
        except UnverifiedCustomerEmailError as exc:
            logger.warning("Rejected OIDC customer onboarding: unverified or invalid email")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Verified email is required for customer onboarding",
            ) from exc
        except (CustomerIdentityConflictError, CustomerOnboardingError) as exc:
            logger.warning(
                "Rejected OIDC customer onboarding (%s): manual verification required",
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Customer account verification or manual linking is required",
            ) from exc
        return AuthenticatedCaller(
            caller_id=caller.caller_id,
            role="customer",
            roles=("customer",),
            customer_id=customer.customer_id,
            reviewer_id=None,
            is_dev_auth=False,
            oidc_email=customer.email,
            oidc_email_verified=caller.oidc_email_verified,
            oidc_name=customer.name,
        )
    if (
        caller.has_role("customer")
        and len(caller.roles) == 1
        and caller.customer_id is not None
        and caller.oidc_email is None
        and isinstance(db, Session)
    ):
        try:
            db_customer = get_customer_by_id(db, caller.customer_id)
        except SQLAlchemyError:
            db.rollback()
            db_customer = None
        if db_customer is not None:
            return AuthenticatedCaller(
                caller_id=caller.caller_id,
                role="customer",
                roles=("customer",),
                customer_id=caller.customer_id,
                reviewer_id=None,
                is_dev_auth=caller.is_dev_auth,
                oidc_email=db_customer.email,
                oidc_email_verified=caller.oidc_email_verified,
                oidc_name=db_customer.name,
            )
    return caller


def require_customer_caller(
    caller: AuthenticatedCaller = Depends(get_current_caller),
) -> AuthenticatedCaller:
    """Enforce exclusive `customer` role and a verified server-side customer_id."""

    if not caller.has_role("customer") or caller.customer_id is None or caller.customer_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Customer authentication is required for this endpoint",
        )
    if len(caller.roles) > 1 or caller.reviewer_id is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Conflicting privilege claims are not permitted for customer role",
        )
    return caller


def require_human_reviewer_caller(
    caller: AuthenticatedCaller = Depends(get_current_caller),
) -> AuthenticatedCaller:
    """Enforce human_reviewer role and a non-AI, non-queue reviewer identity."""

    if not caller.has_role("human_reviewer") or not caller.reviewer_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Human reviewer authentication is required for this endpoint",
        )
    if caller.has_role("customer") or caller.customer_id is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Conflicting privilege claims are not permitted for human reviewer role",
        )
    try:
        normalized = _validate_human_reviewer_identity(caller.reviewer_id)
    except (PermissionError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Reviewer identity rejected: {exc}",
        ) from exc
    if normalized == DEFAULT_REVIEW_QUEUE_ID:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Reviewers cannot impersonate the shared queue identity",
        )
    return caller


def require_finance_reviewer_caller(
    caller: AuthenticatedCaller = Depends(get_current_caller),
) -> AuthenticatedCaller:
    """Enforce finance_reviewer role and a non-AI, non-queue finance identity."""

    if not caller.has_role("finance_reviewer") or not caller.reviewer_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Finance reviewer authentication is required for this endpoint",
        )
    if caller.has_role("customer") or caller.customer_id is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Conflicting privilege claims are not permitted for finance reviewer role",
        )
    try:
        normalized = _validate_human_reviewer_identity(caller.reviewer_id)
    except (PermissionError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Finance identity rejected: {exc}",
        ) from exc
    if normalized == DEFAULT_REVIEW_QUEUE_ID:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Finance reviewers cannot impersonate the shared queue identity",
        )
    return caller


def get_reviewer_authorizer(request: Request) -> ReviewerAuthorizer | None:
    """Return the backend-configured human reviewer authorizer callback (or None -> fail closed)."""
    return getattr(request.app.state, "reviewer_authorizer", None)


def get_finance_authorizer(request: Request) -> ReviewerAuthorizer | None:
    """Return the backend-configured finance reviewer authorizer callback (or None -> fail closed)."""
    return getattr(request.app.state, "finance_authorizer", None)


def get_ops_authorizer(request: Request) -> ReviewerAuthorizer | None:
    """Return the backend-configured operations authorizer callback (or None -> fail closed)."""
    return getattr(request.app.state, "ops_authorizer", None)


def require_ops_caller(
    caller: AuthenticatedCaller = Depends(get_current_caller),
    ops_authorizer: ReviewerAuthorizer | None = Depends(get_ops_authorizer),
) -> AuthenticatedCaller:
    """Enforce `admin` role, non-AI identity, and server-side ops allowlist (fail closed)."""
    if not caller.has_role("admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Operations administrator authentication is required",
        )
    has_reviewer_role = caller.has_role("human_reviewer") or caller.has_role("finance_reviewer")
    if (
        caller.has_role("customer")
        or caller.customer_id is not None
        or (caller.reviewer_id is not None and not has_reviewer_role)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Conflicting privilege claims are not permitted for operations role",
        )
    try:
        normalized_ops_id = _validate_human_reviewer_identity(caller.caller_id)
    except (PermissionError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Operations identity rejected: {exc}",
        ) from exc
    if ops_authorizer is None or not ops_authorizer(normalized_ops_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated caller is not authorized for operations endpoints",
        )
    return caller


def verify_webhook_hmac_signature(
    raw_body: bytes,
    signature_header: str | None,
    webhook_secret: str | None = None,
    *,
    webhook_secrets: Sequence[str] | None = None,
    timestamp_header: str | None = None,
    replay_window_seconds: int = 300,
    require_timestamp: bool = False,
    now_ts: int | None = None,
) -> None:
    """Verify HMAC-SHA256 webhook signature over exact raw body (and optional timestamp).

    Supports multiple active secrets for key rotation, optional/required `X-Webhook-Timestamp`
    replay-window enforcement (`{timestamp}.{raw_body}` signing), constant-time comparison,
    and fail-closed rejection whenever secrets are missing or verification fails.
    """
    active_secrets: list[str] = []
    if webhook_secrets:
        for sec in webhook_secrets:
            clean = str(sec).strip()
            if clean and clean not in active_secrets:
                active_secrets.append(clean)
    if webhook_secret and webhook_secret.strip():
        clean_single = webhook_secret.strip()
        if clean_single not in active_secrets:
            active_secrets.append(clean_single)

    if not active_secrets:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Webhook signature verification is not configured (fail-closed)",
        )
    if not signature_header or not signature_header.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing webhook signature header",
        )

    clean_ts = timestamp_header.strip() if isinstance(timestamp_header, str) else ""
    if require_timestamp and not clean_ts:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing webhook timestamp header",
        )

    signed_payload = raw_body
    if clean_ts:
        try:
            parsed_ts = int(clean_ts)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid webhook timestamp header",
            ) from exc
        if parsed_ts <= 0:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid webhook timestamp header",
            )
        current_ts = int(now_ts) if now_ts is not None else int(time.time())
        max_skew = max(1, int(replay_window_seconds))
        if abs(current_ts - parsed_ts) > max_skew:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Webhook timestamp outside allowed replay window",
            )
        signed_payload = f"{parsed_ts}.".encode("utf-8") + raw_body

    provided = signature_header.strip()
    if provided.lower().startswith("sha256="):
        provided = provided.split("=", maxsplit=1)[1].strip()
    provided_lower = provided.lower()

    matched = False
    for secret in active_secrets:
        expected = hmac.new(
            secret.encode("utf-8"),
            signed_payload,
            hashlib.sha256,
        ).hexdigest()
        if hmac.compare_digest(provided_lower, expected.lower()):
            matched = True

    if not matched:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid webhook signature",
        )


def verify_razorpay_webhook_signature(
    *,
    raw_body: bytes,
    signature_header: str | None,
    webhook_secret: str | None,
) -> None:
    """Verify Razorpay `X-Razorpay-Signature` HMAC-SHA256 hex digest over exact raw body bytes.

    Razorpay signs webhooks using `HMAC_SHA256(raw_request_body, RAZORPAY_WEBHOOK_SECRET)`
    and does not send a separate custom timestamp header. Cryptographic verification runs before
    parsing JSON or checking optional `created_at` replay age.
    """
    clean_secret = (webhook_secret or "").strip()
    if not clean_secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Razorpay webhook signature verification is not configured (fail-closed)",
        )
    if not signature_header or not signature_header.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Razorpay webhook signature header",
        )

    provided = signature_header.strip()
    expected = hmac.new(
        clean_secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(provided.lower(), expected.lower()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Razorpay webhook signature",
        )


RAZORPAY_WEBHOOK_RETRY_WINDOW_SECONDS = 86_400
RAZORPAY_WEBHOOK_FUTURE_SKEW_SECONDS = 300


def validate_razorpay_webhook_created_at(
    *,
    payload_created_at: int | None,
    max_age_seconds: int = RAZORPAY_WEBHOOK_RETRY_WINDOW_SECONDS,
    future_skew_seconds: int = RAZORPAY_WEBHOOK_FUTURE_SKEW_SECONDS,
    now_ts: int | None = None,
) -> None:
    """Validate optional Razorpay `created_at` against Razorpay's 24-hour retry window.

    Does NOT reject legitimate delayed Razorpay retries (> 300s old) within the 24-hour
    exponential-backoff window; duplicate/replay protection rests primarily on durable
    `X-Razorpay-Event-Id` deduplication in `webhook_events`.
    """
    if payload_created_at is None:
        return
    if int(payload_created_at) <= 0:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Razorpay webhook created_at timestamp",
        )
    current_ts = int(now_ts) if now_ts is not None else int(time.time())
    age = current_ts - int(payload_created_at)
    if age > max(1, int(max_age_seconds)) or age < -max(0, int(future_skew_seconds)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Razorpay webhook event created_at outside allowed 24-hour retry window",
        )
