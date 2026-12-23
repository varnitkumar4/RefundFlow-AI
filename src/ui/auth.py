from collections.abc import MutableMapping
from typing import Any

from src.ui.api_client import ViraAPIClient

SESSION_TOKEN_KEY = "_vira_auth_token"
SESSION_CALLER_KEY = "_vira_auth_caller"
SESSION_RECENT_REFUNDS_KEY = "_vira_recent_refund_ids"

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


def get_allowed_pages_for_role(role: str | None) -> tuple[str, ...]:
    """Return permitted UI page keys strictly from backend-verified role."""
    if not role:
        return ()
    return ROLE_ALLOWED_PAGES.get(role.strip(), ())


def has_page_access(role: str | None, page_key: str) -> bool:
    return page_key in get_allowed_pages_for_role(role)


def login_with_token(
    *,
    api_client: ViraAPIClient,
    token: str,
    session_state: MutableMapping[str, Any],
) -> dict[str, Any]:
    """Authenticate token via GET /api/v1/auth/me (fail closed if invalid/missing)."""
    cleaned = token.strip()
    if not cleaned:
        raise ValueError("Please enter a development API token.")

    authed_client = api_client.with_token(cleaned)
    identity = authed_client.get_current_identity()

    role = str(identity.get("role") or "")
    if not get_allowed_pages_for_role(role):
        raise ValueError(
            f"Authenticated role '{role}' has no permitted dashboard in this UI."
        )

    session_state[SESSION_TOKEN_KEY] = cleaned
    session_state[SESSION_CALLER_KEY] = identity
    return identity


def logout(session_state: MutableMapping[str, Any]) -> None:
    """Clear authentication token, caller identity, and draft customer form keys."""
    session_state[SESSION_TOKEN_KEY] = None
    session_state[SESSION_CALLER_KEY] = None
    session_state[SESSION_RECENT_REFUNDS_KEY] = []
    for k in [k for k in list(session_state.keys()) if str(k).startswith("cust_idem_key_") or k in {"_draft_idem_key", "_draft_idem_nonce"}]:
        session_state.pop(k, None)


def get_authenticated_caller(
    session_state: MutableMapping[str, Any],
) -> dict[str, Any] | None:
    caller = session_state.get(SESSION_CALLER_KEY)
    token = session_state.get(SESSION_TOKEN_KEY)
    if not isinstance(caller, dict) or not token:
        return None
    return caller


def get_auth_token(session_state: MutableMapping[str, Any]) -> str | None:
    token = session_state.get(SESSION_TOKEN_KEY)
    return str(token) if token else None
