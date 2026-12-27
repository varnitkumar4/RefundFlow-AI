from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from sqlalchemy.orm import Session

from src.api.dependencies import (
    AuthenticatedCaller,
    _extract_bearer_token,
    get_current_caller,
    get_db,
)
from src.api.schemas import (
    APIErrorResponse,
    CallerIdentityResponse,
    LogoutAuditResponse,
)
from src.services.login_activity_service import (
    record_caller_auth_event,
    record_failed_auth_attempt,
)

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])

_AUTH_ACTION_TO_EVENT: dict[str, str] = {
    "login": "login_success",
    "refresh": "token_refresh",
}


def _resolve_caller_with_audit(
    *,
    request: Request,
    authorization: str | None,
    db: Session,
) -> AuthenticatedCaller:
    override = request.app.dependency_overrides.get(get_current_caller)
    try:
        if override is not None:
            return override()
        return get_current_caller(
            request=request,
            authorization=authorization,
            db=db,
        )
    except HTTPException as exc:
        record_failed_auth_attempt(
            db,
            authenticator=getattr(request.app.state, "authenticator", None),
            bearer_token=_extract_bearer_token(authorization),
            failure_detail=exc.detail,
            auth_mode=getattr(request.app.state, "auth_mode", None),
        )
        raise


@router.get(
    "/me",
    response_model=CallerIdentityResponse,
    responses={401: {"model": APIErrorResponse}, 403: {"model": APIErrorResponse}},
)
def get_authenticated_caller_identity(
    request: Request,
    auth_action: Literal["verify", "login", "refresh"] = Query(default="verify"),
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> CallerIdentityResponse:
    """Return server-verified caller identity/role and audit verified login/refresh/failure events."""
    caller = _resolve_caller_with_audit(
        request=request,
        authorization=authorization,
        db=db,
    )
    event_type = _AUTH_ACTION_TO_EVENT.get(auth_action)
    if event_type is not None:
        record_caller_auth_event(
            db,
            caller=caller,
            event_type=event_type,
            outcome="success",
        )
    return CallerIdentityResponse(
        caller_id=caller.caller_id,
        role=caller.role,
        roles=list(caller.roles),
        customer_id=caller.customer_id,
        reviewer_id=caller.reviewer_id,
        is_dev_auth=caller.is_dev_auth,
    )


@router.post(
    "/logout",
    response_model=LogoutAuditResponse,
    responses={401: {"model": APIErrorResponse}, 403: {"model": APIErrorResponse}},
)
def record_authenticated_logout(
    request: Request,
    reason: Literal["logout", "session_expired"] = Query(default="logout"),
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> LogoutAuditResponse:
    """Record a logout or session-expiry event strictly from a verified Bearer identity."""
    override = request.app.dependency_overrides.get(get_current_caller)
    try:
        if override is not None:
            caller = override()
        else:
            caller = get_current_caller(
                request=request,
                authorization=authorization,
                db=db,
            )
    except HTTPException:
        # Only attribute signature-verified expired JWTs as session_expired;
        # never let unauthenticated requests forge logout/login_failure rows here.
        authenticator = getattr(request.app.state, "authenticator", None)
        if authenticator.__class__.__name__ == "OIDCJWTAuthenticator":
            token = _extract_bearer_token(authorization)
            verified_info, audit_reason = authenticator.inspect_verified_claims_ignoring_expiry(
                token
            )
            if verified_info is not None and audit_reason == "token_expired":
                record_failed_auth_attempt(
                    db,
                    authenticator=authenticator,
                    bearer_token=token,
                    failure_detail="token_expired",
                    auth_mode=getattr(request.app.state, "auth_mode", None),
                )
        raise

    is_expiry = reason == "session_expired"
    event_type: Literal["logout", "session_expired"] = (
        "session_expired" if is_expiry else "logout"
    )
    record_caller_auth_event(
        db,
        caller=caller,
        event_type=event_type,
        outcome="failure" if is_expiry else "success",
        failure_reason="session_ttl_expired" if is_expiry else None,
    )
    return LogoutAuditResponse(
        recorded=True,
        event_type=event_type,
        caller_id=caller.caller_id,
    )
