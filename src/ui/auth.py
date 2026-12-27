from collections.abc import MutableMapping
import os
import time
from typing import Any, Callable

import httpx

from src.ui.api_client import ViraAPIClient
from src.ui.config import UIConfig
from src.ui.oidc import (
    OIDCAuthenticationError,
    OIDCDiscoveryMetadata,
    PKCETransactionStore,
    allow_localhost_http_for_ui_env,
    discover_keycloak_endpoints,
    exchange_authorization_code,
    get_shared_pkce_store,
    verify_id_token_nonce,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

SESSION_TOKEN_KEY = "_vira_auth_token"
SESSION_CALLER_KEY = "_vira_auth_caller"
SESSION_RECENT_REFUNDS_KEY = "_vira_recent_refund_ids"
SESSION_AUTH_EXPIRES_AT_KEY = "_vira_auth_expires_at"
SESSION_ID_TOKEN_KEY = "_vira_oidc_id_token"

ROLE_LABELS: dict[str, str] = {
    "customer": "Customer Portal",
    "human_reviewer": "Human Reviewer Dashboard",
    "finance_reviewer": "Finance & Reconciliation Dashboard",
    "admin": "Operations Dashboard",
}

ROLE_ALLOWED_PAGES: dict[str, tuple[str, ...]] = {
    "customer": ("customer_portal",),
    "human_reviewer": ("reviewer_dashboard",),
    "finance_reviewer": ("reconciliation_dashboard",),
    "admin": ("operations_dashboard",),
}


def init_auth_state(session_state: MutableMapping[str, Any]) -> None:
    session_state.setdefault(SESSION_TOKEN_KEY, None)
    session_state.setdefault(SESSION_CALLER_KEY, None)
    session_state.setdefault(SESSION_RECENT_REFUNDS_KEY, [])
    session_state.setdefault(SESSION_AUTH_EXPIRES_AT_KEY, None)
    session_state.setdefault(SESSION_ID_TOKEN_KEY, None)


def get_allowed_pages_for_role(role: str | None) -> tuple[str, ...]:
    """Return permitted UI page keys strictly from backend-verified role."""
    if not role:
        return ()
    return ROLE_ALLOWED_PAGES.get(role.strip(), ())


def has_page_access(role: str | None, page_key: str) -> bool:
    return page_key in get_allowed_pages_for_role(role)


def resolve_oidc_endpoints(
    config: UIConfig,
    *,
    transport: httpx.BaseTransport | None = None,
) -> OIDCDiscoveryMetadata:
    """Resolve explicit or discovered Keycloak OIDC endpoints."""
    allow_localhost = allow_localhost_http_for_ui_env()
    if config.oidc_auth_endpoint and config.oidc_token_endpoint:
        return OIDCDiscoveryMetadata(
            issuer=config.oidc_issuer or "",
            authorization_endpoint=config.oidc_auth_endpoint,
            token_endpoint=config.oidc_token_endpoint,
            end_session_endpoint=config.oidc_end_session_endpoint,
        )
    if not config.oidc_issuer:
        raise OIDCAuthenticationError(
            "Keycloak OIDC endpoints are not configured (set VIRA_OIDC_ISSUER or explicit endpoints)."
        )
    discovered = discover_keycloak_endpoints(
        config.oidc_issuer,
        timeout_seconds=config.api_timeout_seconds,
        allow_localhost_http=allow_localhost,
        transport=transport,
    )
    return OIDCDiscoveryMetadata(
        issuer=discovered.issuer,
        authorization_endpoint=config.oidc_auth_endpoint or discovered.authorization_endpoint,
        token_endpoint=config.oidc_token_endpoint or discovered.token_endpoint,
        end_session_endpoint=config.oidc_end_session_endpoint or discovered.end_session_endpoint,
    )


def login_with_token(
    *,
    api_client: ViraAPIClient,
    token: str,
    session_state: MutableMapping[str, Any],
    expires_in: int | None = None,
    id_token: str | None = None,
    now_fn: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Authenticate Bearer token via GET /api/v1/auth/me (fail closed if invalid/missing)."""
    cleaned = token.strip()
    if not cleaned:
        raise ValueError("Please enter a valid Bearer authentication token.")

    authed_client = api_client.with_token(cleaned)
    identity = authed_client.get_current_identity()

    role = str(identity.get("role") or "")
    if not get_allowed_pages_for_role(role):
        raise ValueError(
            f"Authenticated role '{role}' has no permitted dashboard in this UI."
        )

    session_state[SESSION_TOKEN_KEY] = cleaned
    session_state[SESSION_CALLER_KEY] = identity
    session_state[SESSION_ID_TOKEN_KEY] = id_token.strip() if isinstance(id_token, str) and id_token.strip() else None
    session_state[SESSION_AUTH_EXPIRES_AT_KEY] = (
        float(now_fn()) + int(expires_in) if isinstance(expires_in, int) and expires_in > 0 else None
    )
    return identity


def login_with_oidc_code(
    *,
    api_client: ViraAPIClient,
    code: str,
    state: str,
    config: UIConfig,
    session_state: MutableMapping[str, Any],
    pkce_store: PKCETransactionStore | None = None,
    transport: httpx.BaseTransport | None = None,
    now_fn: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Complete Keycloak Authorization Code + PKCE flow and verify identity on FastAPI backend."""
    if not config.oidc_client_id:
        raise OIDCAuthenticationError("VIRA_OIDC_CLIENT_ID is not configured")

    store = pkce_store or get_shared_pkce_store()
    try:
        pending = store.consume(state)
    except Exception as exc:
        logger.warning("OIDC login failed at stage=pkce_consume exc=%s", type(exc).__name__)
        raise

    try:
        endpoints = resolve_oidc_endpoints(config, transport=transport)
    except Exception as exc:
        logger.warning("OIDC login failed at stage=discovery exc=%s", type(exc).__name__)
        raise

    client_secret = (os.getenv("OIDC_CLIENT_SECRET") or "").strip() or None

    try:
        token_set = exchange_authorization_code(
            token_endpoint=endpoints.token_endpoint,
            client_id=config.oidc_client_id,
            code=code,
            redirect_uri=pending.redirect_uri,
            code_verifier=pending.code_verifier,
            client_secret=client_secret,
            timeout_seconds=config.api_timeout_seconds,
            allow_localhost_http=allow_localhost_http_for_ui_env(),
            transport=transport,
        )
    except Exception as exc:
        logger.warning("OIDC login failed at stage=token_exchange exc=%s", type(exc).__name__)
        raise

    try:
        verify_id_token_nonce(token_set.id_token, pending.nonce)
    except Exception as exc:
        logger.warning("OIDC login failed at stage=nonce_verify exc=%s", type(exc).__name__)
        raise

    try:
        return login_with_token(
            api_client=api_client,
            token=token_set.access_token,
            session_state=session_state,
            expires_in=token_set.expires_in,
            id_token=token_set.id_token,
            now_fn=now_fn,
        )
    except Exception as exc:
        logger.warning("OIDC login failed at stage=backend_auth_me exc=%s", type(exc).__name__)
        raise


def logout(session_state: MutableMapping[str, Any]) -> None:
    """Clear authentication token, caller identity, expiry, ID token, and draft customer form keys."""
    session_state[SESSION_TOKEN_KEY] = None
    session_state[SESSION_CALLER_KEY] = None
    session_state[SESSION_AUTH_EXPIRES_AT_KEY] = None
    session_state[SESSION_ID_TOKEN_KEY] = None
    session_state[SESSION_RECENT_REFUNDS_KEY] = []
    for k in [
        k
        for k in list(session_state.keys())
        if str(k).startswith("cust_idem_key_") or k in {"_draft_idem_key", "_draft_idem_nonce"}
    ]:
        session_state.pop(k, None)


def is_session_expired(
    session_state: MutableMapping[str, Any],
    *,
    now_fn: Callable[[], float] = time.time,
) -> bool:
    expires_at = session_state.get(SESSION_AUTH_EXPIRES_AT_KEY)
    if expires_at is None:
        return False
    return float(now_fn()) >= float(expires_at)


def get_authenticated_caller(
    session_state: MutableMapping[str, Any],
    *,
    now_fn: Callable[[], float] = time.time,
) -> dict[str, Any] | None:
    if is_session_expired(session_state, now_fn=now_fn):
        logout(session_state)
        return None
    caller = session_state.get(SESSION_CALLER_KEY)
    token = session_state.get(SESSION_TOKEN_KEY)
    if not isinstance(caller, dict) or not token:
        return None
    return caller


def get_auth_token(session_state: MutableMapping[str, Any]) -> str | None:
    token = session_state.get(SESSION_TOKEN_KEY)
    return str(token) if token else None


def get_id_token(session_state: MutableMapping[str, Any]) -> str | None:
    token = session_state.get(SESSION_ID_TOKEN_KEY)
    return str(token) if token else None
