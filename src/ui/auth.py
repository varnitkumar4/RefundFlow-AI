from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import hmac
import os
import secrets
import threading
import time
from typing import Any, Callable

import httpx

from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.config import UIConfig
from src.ui.oidc import (
    OIDCAuthenticationError,
    OIDCDiscoveryMetadata,
    PKCETransactionStore,
    allow_localhost_http_for_ui_env,
    discover_keycloak_endpoints,
    exchange_authorization_code,
    get_shared_pkce_store,
    refresh_access_token,
    verify_id_token_nonce,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

SESSION_TOKEN_KEY = "_vira_auth_token"
SESSION_CALLER_KEY = "_vira_auth_caller"
SESSION_RECENT_REFUNDS_KEY = "_vira_recent_refund_ids"
SESSION_AUTH_EXPIRES_AT_KEY = "_vira_auth_expires_at"
SESSION_ID_TOKEN_KEY = "_vira_oidc_id_token"
SESSION_HANDLE_KEY = "_vira_ui_session_handle"
SESSION_COOKIE_CLEAR_KEY = "_vira_cookie_clear_pending"
SESSION_NOTICE_KEY = "_vira_auth_notice"
UI_SESSION_COOKIE_NAME = "vira_ui_session"
_PROCESS_SESSION_HMAC_KEY = secrets.token_bytes(32)


def _resolve_session_hmac_key() -> bytes:
    configured = (os.getenv("VIRA_UI_SESSION_SECRET") or "").strip()
    if configured:
        return hashlib.sha256(configured.encode("utf-8")).digest()
    return _PROCESS_SESSION_HMAC_KEY


@dataclass(frozen=True)
class UISessionRecord:
    """Server-side authenticated UI session keeping bearer/refresh tokens off browser storage."""

    session_id: str
    access_token: str
    refresh_token: str | None
    id_token: str | None
    caller: dict[str, Any]
    access_expires_at: float | None
    session_expires_at: float
    auth_mode: str
    last_verified_at: float


class UISessionStore:
    """Thread-safe bounded server-side session store keyed by HMAC-signed opaque handles."""

    def __init__(
        self,
        *,
        max_entries: int = 4096,
        now_fn: Callable[[], float] | None = None,
        secret_key: bytes | None = None,
    ) -> None:
        self._max_entries = int(max_entries)
        self._now_fn = now_fn or time.time
        self._secret_key = secret_key
        self._lock = threading.Lock()
        self._sessions: dict[str, UISessionRecord] = {}
        self._refresh_locks: dict[str, tuple[threading.Lock, int]] = {}

    def _signing_key(self) -> bytes:
        return self._secret_key if self._secret_key is not None else _resolve_session_hmac_key()

    def _sign_session_id(self, session_id: str) -> str:
        sig = hmac.new(
            self._signing_key(),
            session_id.encode("ascii"),
            hashlib.sha256,
        ).hexdigest()
        return f"{session_id}.{sig}"

    def _verify_cookie_handle(self, cookie_handle: str | None) -> str | None:
        raw = (cookie_handle or "").strip()
        if not raw or "." not in raw or len(raw) > 256:
            return None
        session_id, presented_sig = raw.rsplit(".", 1)
        if not session_id or len(presented_sig) != 64:
            return None
        expected_sig = hmac.new(
            self._signing_key(),
            session_id.encode("ascii"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(presented_sig, expected_sig):
            return None
        return session_id

    def _prune_unlocked(self, now: float) -> None:
        expired = [
            sid
            for sid, rec in self._sessions.items()
            if now >= rec.session_expires_at
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
        while len(self._sessions) >= self._max_entries:
            oldest_sid = next(iter(self._sessions), None)
            if oldest_sid is None:
                break
            self._sessions.pop(oldest_sid, None)

    def create_session(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        id_token: str | None,
        caller: dict[str, Any],
        access_expires_at: float | None,
        session_ttl_seconds: int = 28800,
        auth_mode: str = "oidc",
    ) -> str:
        now = float(self._now_fn())
        session_id = secrets.token_urlsafe(32)
        ttl = max(60, int(session_ttl_seconds))
        rec = UISessionRecord(
            session_id=session_id,
            access_token=access_token,
            refresh_token=refresh_token,
            id_token=id_token,
            caller=dict(caller),
            access_expires_at=access_expires_at,
            session_expires_at=now + ttl,
            auth_mode=auth_mode,
            last_verified_at=now,
        )
        with self._lock:
            self._prune_unlocked(now)
            self._sessions[session_id] = rec
        return self._sign_session_id(session_id)

    def get_session(self, cookie_handle: str | None) -> UISessionRecord | None:
        session_id = self._verify_cookie_handle(cookie_handle)
        if session_id is None:
            return None
        now = float(self._now_fn())
        with self._lock:
            self._prune_unlocked(now)
            rec = self._sessions.get(session_id)
            if rec is None or now >= rec.session_expires_at:
                self._sessions.pop(session_id, None)
                return None
            return rec

    def update_session(
        self,
        cookie_handle: str | None,
        *,
        access_token: str | None = None,
        refresh_token: str | None = None,
        id_token: str | None = None,
        caller: dict[str, Any] | None = None,
        access_expires_at: float | None = None,
        update_access_expires_at: bool = False,
        last_verified_at: float | None = None,
    ) -> UISessionRecord | None:
        session_id = self._verify_cookie_handle(cookie_handle)
        if session_id is None:
            return None
        now = float(self._now_fn())
        with self._lock:
            self._prune_unlocked(now)
            rec = self._sessions.get(session_id)
            if rec is None or now >= rec.session_expires_at:
                self._sessions.pop(session_id, None)
                return None
            updated = replace(
                rec,
                access_token=access_token if access_token is not None else rec.access_token,
                refresh_token=refresh_token if refresh_token is not None else rec.refresh_token,
                id_token=id_token if id_token is not None else rec.id_token,
                caller=dict(caller) if caller is not None else rec.caller,
                access_expires_at=(
                    access_expires_at if update_access_expires_at else rec.access_expires_at
                ),
                last_verified_at=(
                    last_verified_at if last_verified_at is not None else rec.last_verified_at
                ),
            )
            self._sessions[session_id] = updated
            return updated

    def delete_session(self, cookie_handle: str | None) -> None:
        session_id = self._verify_cookie_handle(cookie_handle)
        if session_id is None:
            return
        with self._lock:
            self._sessions.pop(session_id, None)

    @contextmanager
    def refresh_lock(self, cookie_handle: str | None) -> Iterator[UISessionRecord | None]:
        """Serialize OIDC token refresh per session_id and yield the latest record."""
        session_id = self._verify_cookie_handle(cookie_handle)
        if session_id is None:
            yield None
            return
        with self._lock:
            entry = self._refresh_locks.get(session_id)
            if entry is None:
                session_lock = threading.Lock()
                self._refresh_locks[session_id] = (session_lock, 1)
            else:
                session_lock, waiters = entry
                self._refresh_locks[session_id] = (session_lock, waiters + 1)

        session_lock.acquire()
        try:
            yield self.get_session(cookie_handle)
        finally:
            session_lock.release()
            with self._lock:
                current = self._refresh_locks.get(session_id)
                if current is not None and current[0] is session_lock:
                    remaining = current[1] - 1
                    if remaining <= 0:
                        self._refresh_locks.pop(session_id, None)
                    else:
                        self._refresh_locks[session_id] = (session_lock, remaining)


_SHARED_UI_SESSION_STORE = UISessionStore()


def get_shared_ui_session_store() -> UISessionStore:
    """Return the process-wide server-side UI session store."""
    return _SHARED_UI_SESSION_STORE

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

PAGE_LABELS: dict[str, str] = {
    "customer_portal": "Customer Portal",
    "reviewer_dashboard": "Human Reviewer Dashboard",
    "reconciliation_dashboard": "Finance & Reconciliation Dashboard",
    "operations_dashboard": "Operations Dashboard",
}


def init_auth_state(session_state: MutableMapping[str, Any]) -> None:
    session_state.setdefault(SESSION_TOKEN_KEY, None)
    session_state.setdefault(SESSION_CALLER_KEY, None)
    session_state.setdefault(SESSION_RECENT_REFUNDS_KEY, [])
    session_state.setdefault(SESSION_AUTH_EXPIRES_AT_KEY, None)
    session_state.setdefault(SESSION_ID_TOKEN_KEY, None)
    session_state.setdefault(SESSION_HANDLE_KEY, None)
    session_state.setdefault(SESSION_COOKIE_CLEAR_KEY, False)


def get_caller_roles(caller: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Return deduplicated verified roles from backend `/auth/me` caller payload."""
    if not isinstance(caller, Mapping):
        return ()
    ordered: list[str] = []
    raw_roles = caller.get("roles")
    if isinstance(raw_roles, (list, tuple)):
        for item in raw_roles:
            clean = str(item or "").strip()
            if clean and clean not in ordered:
                ordered.append(clean)
    primary = str(caller.get("role") or "").strip()
    if primary and primary not in ordered:
        ordered.insert(0, primary)
    return tuple(ordered)


def get_allowed_pages_for_role(role: str | None) -> tuple[str, ...]:
    """Return permitted UI page keys strictly from backend-verified role."""
    if not role:
        return ()
    return ROLE_ALLOWED_PAGES.get(role.strip(), ())


def get_allowed_pages_for_roles(roles: Sequence[str] | str | None) -> tuple[str, ...]:
    """Return union of permitted UI page keys for a caller's verified roles."""
    if isinstance(roles, str) or roles is None:
        return get_allowed_pages_for_role(roles)
    ordered_pages: list[str] = []
    for role in roles:
        for page in get_allowed_pages_for_role(str(role)):
            if page not in ordered_pages:
                ordered_pages.append(page)
    return tuple(ordered_pages)


def has_page_access(role_or_roles: Sequence[str] | str | None, page_key: str) -> bool:
    return page_key in get_allowed_pages_for_roles(role_or_roles)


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


def _apply_authenticated_session_state(
    session_state: MutableMapping[str, Any],
    *,
    token: str,
    identity: dict[str, Any],
    id_token: str | None,
    expires_at: float | None,
    session_handle: str | None,
) -> None:
    session_state[SESSION_TOKEN_KEY] = token
    session_state[SESSION_CALLER_KEY] = identity
    session_state[SESSION_ID_TOKEN_KEY] = id_token
    session_state[SESSION_AUTH_EXPIRES_AT_KEY] = expires_at
    if session_handle:
        session_state[SESSION_HANDLE_KEY] = session_handle
    session_state[SESSION_COOKIE_CLEAR_KEY] = False


def login_with_token(
    *,
    api_client: ViraAPIClient,
    token: str,
    session_state: MutableMapping[str, Any],
    expires_in: int | None = None,
    id_token: str | None = None,
    refresh_token: str | None = None,
    session_store: UISessionStore | None = None,
    session_ttl_seconds: int = 28800,
    now_fn: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Authenticate Bearer token via GET /api/v1/auth/me (fail closed if invalid/missing)."""
    cleaned = token.strip()
    if not cleaned:
        raise ValueError("Please enter a valid Bearer authentication token.")

    authed_client = api_client.with_token(cleaned)
    identity = authed_client.get_current_identity(auth_action="login")

    roles = get_caller_roles(identity)
    if not get_allowed_pages_for_roles(roles):
        role = str(identity.get("role") or "")
        raise ValueError(
            f"Authenticated role '{role}' has no permitted dashboard in this UI."
        )

    cleaned_id_token = (
        id_token.strip() if isinstance(id_token, str) and id_token.strip() else None
    )
    cleaned_refresh = (
        refresh_token.strip()
        if isinstance(refresh_token, str) and refresh_token.strip()
        else None
    )
    expires_at = (
        float(now_fn()) + int(expires_in)
        if isinstance(expires_in, int) and expires_in > 0
        else None
    )
    store = session_store or get_shared_ui_session_store()
    previous_handle = session_state.get(SESSION_HANDLE_KEY)
    if isinstance(previous_handle, str) and previous_handle:
        store.delete_session(previous_handle)
    session_handle = store.create_session(
        access_token=cleaned,
        refresh_token=cleaned_refresh,
        id_token=cleaned_id_token,
        caller=identity,
        access_expires_at=expires_at,
        session_ttl_seconds=session_ttl_seconds,
        auth_mode="dev" if identity.get("is_dev_auth") else "oidc",
    )
    _apply_authenticated_session_state(
        session_state,
        token=cleaned,
        identity=identity,
        id_token=cleaned_id_token,
        expires_at=expires_at,
        session_handle=session_handle,
    )
    session_state.pop(SESSION_NOTICE_KEY, None)
    return identity


def login_with_oidc_code(
    *,
    api_client: ViraAPIClient,
    code: str,
    state: str,
    config: UIConfig,
    session_state: MutableMapping[str, Any],
    pkce_store: PKCETransactionStore | None = None,
    session_store: UISessionStore | None = None,
    transport: httpx.BaseTransport | None = None,
    now_fn: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Complete Keycloak / Auth0 Authorization Code + PKCE flow and verify identity on FastAPI backend."""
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
            refresh_token=token_set.refresh_token,
            session_store=session_store,
            session_ttl_seconds=config.session_ttl_seconds,
            now_fn=now_fn,
        )
    except Exception as exc:
        logger.warning("OIDC login failed at stage=backend_auth_me exc=%s", type(exc).__name__)
        raise


def logout(
    session_state: MutableMapping[str, Any],
    *,
    session_store: UISessionStore | None = None,
    notice: tuple[str, str] | None = None,
) -> None:
    """Revoke server-side session, schedule cookie removal, and clear UI state."""
    store = session_store or get_shared_ui_session_store()
    handle = session_state.get(SESSION_HANDLE_KEY)
    if isinstance(handle, str) and handle:
        store.delete_session(handle)
        session_state[SESSION_COOKIE_CLEAR_KEY] = True

    session_state[SESSION_TOKEN_KEY] = None
    session_state[SESSION_CALLER_KEY] = None
    session_state[SESSION_AUTH_EXPIRES_AT_KEY] = None
    session_state[SESSION_ID_TOKEN_KEY] = None
    session_state[SESSION_HANDLE_KEY] = None
    session_state[SESSION_RECENT_REFUNDS_KEY] = []
    if notice is not None:
        session_state[SESSION_NOTICE_KEY] = notice
    for k in [
        k
        for k in list(session_state.keys())
        if str(k).startswith(("cust_idem_key_", "_vira_busy_", "_vira_pending_", "_vira_result_"))
        or k in {"_draft_idem_key", "_draft_idem_nonce", "_vira_flash_feedback", "_vira_cookie_synced_handle"}
    ]:
        session_state.pop(k, None)


def _notify_session_end_safely(
    api_client: ViraAPIClient | None,
    token: str | None,
    *,
    reason: str,
) -> None:
    """Best-effort backend audit notification for explicit logout or session expiry."""
    if api_client is None or not token or not str(token).strip():
        return
    try:
        api_client.with_token(str(token).strip()).record_logout(reason=reason)
    except ViraAPIError:
        pass


def is_session_expired(
    session_state: MutableMapping[str, Any],
    *,
    leeway_seconds: float = 0.0,
    now_fn: Callable[[], float] = time.time,
) -> bool:
    expires_at = session_state.get(SESSION_AUTH_EXPIRES_AT_KEY)
    if expires_at is None:
        return False
    return float(now_fn()) >= (float(expires_at) - max(0.0, float(leeway_seconds)))


def _refresh_record_with_oidc(
    *,
    api_client: ViraAPIClient,
    config: UIConfig,
    session_store: UISessionStore,
    cookie_handle: str,
    record: UISessionRecord,
    transport: httpx.BaseTransport | None = None,
    now_fn: Callable[[], float] = time.time,
) -> UISessionRecord | None:
    """Silently refresh access token using server-stored OIDC refresh_token and verify via /auth/me."""
    if not config.is_oidc_enabled or not config.oidc_client_id or not record.refresh_token:
        return None
    client_secret = (os.getenv("OIDC_CLIENT_SECRET") or "").strip() or None

    with session_store.refresh_lock(cookie_handle) as current_record:
        if current_record is None or not current_record.refresh_token:
            return None

        now = float(now_fn())
        leeway = max(0, int(config.token_refresh_leeway_seconds))
        already_rotated_refresh = current_record.refresh_token != record.refresh_token
        already_refreshed_access = (
            current_record.access_token != record.access_token
            and (
                current_record.access_expires_at is None
                or now < (current_record.access_expires_at - leeway)
            )
        )
        if already_rotated_refresh or already_refreshed_access:
            return current_record

        try:
            endpoints = resolve_oidc_endpoints(config, transport=transport)
            token_set = refresh_access_token(
                token_endpoint=endpoints.token_endpoint,
                client_id=config.oidc_client_id,
                refresh_token=current_record.refresh_token,
                client_secret=client_secret,
                scopes=config.oidc_scopes,
                timeout_seconds=config.api_timeout_seconds,
                allow_localhost_http=allow_localhost_http_for_ui_env(),
                transport=transport,
            )
            identity = api_client.with_token(token_set.access_token).get_current_identity(
                auth_action="refresh"
            )
        except (OIDCAuthenticationError, ViraAPIError, ValueError) as exc:
            logger.warning("OIDC session refresh failed exc=%s", type(exc).__name__)
            return None

        roles = get_caller_roles(identity)
        if not get_allowed_pages_for_roles(roles):
            return None

        refresh_now = float(now_fn())
        new_expires_at = (
            refresh_now + int(token_set.expires_in)
            if isinstance(token_set.expires_in, int) and token_set.expires_in > 0
            else (
                None
                if current_record.access_expires_at is None
                else current_record.access_expires_at
            )
        )
        updated = session_store.update_session(
            cookie_handle,
            access_token=token_set.access_token,
            refresh_token=token_set.refresh_token,
            id_token=token_set.id_token,
            caller=identity,
            access_expires_at=new_expires_at,
            update_access_expires_at=True,
            last_verified_at=refresh_now,
        )
        return updated


def try_refresh_active_session(
    *,
    api_client: ViraAPIClient,
    config: UIConfig,
    session_state: MutableMapping[str, Any],
    session_store: UISessionStore | None = None,
    transport: httpx.BaseTransport | None = None,
    now_fn: Callable[[], float] = time.time,
) -> bool:
    """Attempt silent OIDC refresh for the active session; return True only when verified."""
    store = session_store or get_shared_ui_session_store()
    handle = session_state.get(SESSION_HANDLE_KEY)
    if not isinstance(handle, str) or not handle:
        return False
    record = store.get_session(handle)
    if record is None:
        return False
    updated = _refresh_record_with_oidc(
        api_client=api_client,
        config=config,
        session_store=store,
        cookie_handle=handle,
        record=record,
        transport=transport,
        now_fn=now_fn,
    )
    if updated is None:
        return False
    _apply_authenticated_session_state(
        session_state,
        token=updated.access_token,
        identity=updated.caller,
        id_token=updated.id_token,
        expires_at=updated.access_expires_at,
        session_handle=handle,
    )
    return True


def restore_session_from_cookie(
    *,
    api_client: ViraAPIClient,
    cookie_handle: str | None,
    config: UIConfig,
    session_state: MutableMapping[str, Any],
    session_store: UISessionStore | None = None,
    transport: httpx.BaseTransport | None = None,
    now_fn: Callable[[], float] = time.time,
) -> bool:
    """Hydrate fresh Streamlit session_state from an opaque server-side UI session cookie."""
    if not cookie_handle or not cookie_handle.strip():
        return False
    store = session_store or get_shared_ui_session_store()
    record = store.get_session(cookie_handle)
    if record is None:
        session_state[SESSION_COOKIE_CLEAR_KEY] = True
        session_state.setdefault(
            SESSION_NOTICE_KEY,
            ("warning", "Your session has expired or reset. Please sign in again."),
        )
        return False

    now = float(now_fn())
    leeway = max(0, int(config.token_refresh_leeway_seconds))
    if record.access_expires_at is not None and now >= (record.access_expires_at - leeway):
        refreshed = _refresh_record_with_oidc(
            api_client=api_client,
            config=config,
            session_store=store,
            cookie_handle=cookie_handle,
            record=record,
            transport=transport,
            now_fn=now_fn,
        )
        if refreshed is None:
            _notify_session_end_safely(
                api_client, record.access_token, reason="session_expired"
            )
            store.delete_session(cookie_handle)
            logout(
                session_state,
                session_store=store,
                notice=("warning", "Your session has expired. Please sign in again."),
            )
            session_state[SESSION_COOKIE_CLEAR_KEY] = True
            return False
        record = refreshed
    else:
        try:
            identity = api_client.with_token(record.access_token).get_current_identity()
        except ViraAPIError as exc:
            if exc.is_unauthorized:
                refreshed = _refresh_record_with_oidc(
                    api_client=api_client,
                    config=config,
                    session_store=store,
                    cookie_handle=cookie_handle,
                    record=record,
                    transport=transport,
                    now_fn=now_fn,
                )
                if refreshed is None:
                    _notify_session_end_safely(
                        api_client, record.access_token, reason="session_expired"
                    )
                    store.delete_session(cookie_handle)
                    logout(
                        session_state,
                        session_store=store,
                        notice=("warning", "Your session has expired. Please sign in again."),
                    )
                    session_state[SESSION_COOKIE_CLEAR_KEY] = True
                    return False
                record = refreshed
            elif exc.is_auth_error:
                store.delete_session(cookie_handle)
                logout(
                    session_state,
                    session_store=store,
                    notice=("error", "Your account permissions are no longer active. Please sign in again."),
                )
                session_state[SESSION_COOKIE_CLEAR_KEY] = True
                return False
            else:
                # Preserve valid local session during transient backend outages (503/504)
                logger.warning(
                    "Backend /auth/me check deferred during session restore (%s)",
                    exc.error_code,
                )
        else:
            roles = get_caller_roles(identity)
            if not get_allowed_pages_for_roles(roles):
                store.delete_session(cookie_handle)
                logout(
                    session_state,
                    session_store=store,
                    notice=("error", "No permitted dashboard is available for your role."),
                )
                session_state[SESSION_COOKIE_CLEAR_KEY] = True
                return False
            updated = store.update_session(
                cookie_handle,
                caller=identity,
                last_verified_at=now,
            )
            if updated is not None:
                record = updated

    _apply_authenticated_session_state(
        session_state,
        token=record.access_token,
        identity=record.caller,
        id_token=record.id_token,
        expires_at=record.access_expires_at,
        session_handle=cookie_handle,
    )
    return True


def ensure_active_session(
    *,
    api_client: ViraAPIClient,
    config: UIConfig,
    session_state: MutableMapping[str, Any],
    session_store: UISessionStore | None = None,
    transport: httpx.BaseTransport | None = None,
    now_fn: Callable[[], float] = time.time,
) -> bool:
    """Keep active sessions refreshed ahead of expiry; log out cleanly if unrefreshable."""
    caller = session_state.get(SESSION_CALLER_KEY)
    token = session_state.get(SESSION_TOKEN_KEY)
    if not isinstance(caller, dict) or not token:
        return False
    store = session_store or get_shared_ui_session_store()
    handle = session_state.get(SESSION_HANDLE_KEY)
    if isinstance(handle, str) and handle and store.get_session(handle) is None:
        _notify_session_end_safely(api_client, str(token), reason="session_expired")
        logout(
            session_state,
            session_store=store,
            notice=("warning", "Your session has expired or was signed out. Please sign in again."),
        )
        session_state[SESSION_COOKIE_CLEAR_KEY] = True
        return False

    leeway = max(0, int(config.token_refresh_leeway_seconds))
    if is_session_expired(session_state, leeway_seconds=leeway, now_fn=now_fn):
        if try_refresh_active_session(
            api_client=api_client,
            config=config,
            session_state=session_state,
            session_store=store,
            transport=transport,
            now_fn=now_fn,
        ):
            return True
        if is_session_expired(session_state, leeway_seconds=0.0, now_fn=now_fn):
            _notify_session_end_safely(api_client, str(token), reason="session_expired")
            logout(
                session_state,
                session_store=store,
                notice=("warning", "Your session has expired. Please sign in again."),
            )
            return False
    return True


def resolve_authenticated_session(
    *,
    api_client: ViraAPIClient,
    config: UIConfig,
    session_state: MutableMapping[str, Any],
    cookie_handle: str | None = None,
    has_oidc_callback: bool = False,
    session_store: UISessionStore | None = None,
    transport: httpx.BaseTransport | None = None,
    now_fn: Callable[[], float] = time.time,
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve active session, refreshing expired access tokens before destructive cleanup."""
    store = session_store or get_shared_ui_session_store()
    has_raw_session = (
        isinstance(session_state.get(SESSION_CALLER_KEY), dict)
        and bool(session_state.get(SESSION_TOKEN_KEY))
    )
    if has_raw_session:
        ensure_active_session(
            api_client=api_client,
            config=config,
            session_state=session_state,
            session_store=store,
            transport=transport,
            now_fn=now_fn,
        )
    elif (
        not has_oidc_callback
        and not session_state.get(SESSION_COOKIE_CLEAR_KEY)
        and cookie_handle
    ):
        restore_session_from_cookie(
            api_client=api_client,
            cookie_handle=cookie_handle,
            config=config,
            session_state=session_state,
            session_store=store,
            transport=transport,
            now_fn=now_fn,
        )

    caller = get_authenticated_caller(session_state, now_fn=now_fn)
    token = get_auth_token(session_state) if caller is not None else None
    return caller, token


def get_authenticated_caller(
    session_state: MutableMapping[str, Any],
    *,
    now_fn: Callable[[], float] = time.time,
) -> dict[str, Any] | None:
    if is_session_expired(session_state, now_fn=now_fn):
        logout(
            session_state,
            notice=("warning", "Your session has expired. Please sign in again."),
        )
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


def get_session_handle(session_state: MutableMapping[str, Any]) -> str | None:
    handle = session_state.get(SESSION_HANDLE_KEY)
    return str(handle) if handle else None
