"""Keycloak / OIDC Authorization Code + PKCE client helpers for the Streamlit UI.

Security guarantees:
- Uses RFC 7636 PKCE (`S256`) with cryptographically random `code_verifier`, `state`, and `nonce`.
- Stores pending PKCE transactions in a bounded, expiring, single-use server-side store
  to prevent authorization code replay and CSRF/login-swap attacks across browser redirects.
- Never assigns or trusts authorization roles client-side: every obtained token is
  verified authoritatively by the FastAPI backend via `GET /api/v1/auth/me`.
- Never logs access tokens, ID tokens, refresh tokens, client secrets, or code verifiers.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import hmac
import secrets
import threading
import time
from typing import Any, Callable
from urllib.parse import urlencode

import httpx
import jwt

from src.config.validation import is_dev_or_test_env, validate_external_https_url
from src.utils.logger import get_logger

logger = get_logger(__name__)


class OIDCAuthenticationError(Exception):
    """Sanitized OIDC client error carrying no tokens, verifiers, or secrets."""


@dataclass(frozen=True)
class OIDCDiscoveryMetadata:
    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    end_session_endpoint: str | None = None


@dataclass(frozen=True)
class PKCEPendingAuth:
    state: str
    nonce: str
    code_verifier: str
    redirect_uri: str
    created_at: float


@dataclass(frozen=True)
class OIDCTokenSet:
    access_token: str
    token_type: str = "Bearer"
    expires_in: int | None = None
    id_token: str | None = None
    refresh_token: str | None = None


def generate_pkce_pair() -> tuple[str, str]:
    """Generate an RFC 7636 compliant `(code_verifier, code_challenge)` pair using S256."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


class PKCETransactionStore:
    """Thread-safe, bounded, TTL-expiring single-use store for PKCE auth states."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 600.0,
        max_entries: int = 1024,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self._ttl_seconds = float(ttl_seconds)
        self._max_entries = int(max_entries)
        self._time_fn = time_fn or time.monotonic
        self._lock = threading.Lock()
        self._pending: dict[str, PKCEPendingAuth] = {}

    def _prune_unlocked(self, now: float) -> None:
        expired = [
            key
            for key, item in self._pending.items()
            if (now - item.created_at) > self._ttl_seconds
        ]
        for key in expired:
            self._pending.pop(key, None)

        while len(self._pending) >= self._max_entries:
            oldest_key = next(iter(self._pending), None)
            if oldest_key is None:
                break
            self._pending.pop(oldest_key, None)

    def create(self, *, redirect_uri: str) -> PKCEPendingAuth:
        now = self._time_fn()
        state = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(32)
        verifier, _ = generate_pkce_pair()
        entry = PKCEPendingAuth(
            state=state,
            nonce=nonce,
            code_verifier=verifier,
            redirect_uri=redirect_uri,
            created_at=now,
        )
        with self._lock:
            self._prune_unlocked(now)
            self._pending[state] = entry
        return entry

    def consume(self, state: str | None) -> PKCEPendingAuth:
        clean_state = (state or "").strip()
        if not clean_state:
            raise OIDCAuthenticationError("Missing OIDC login state parameter")

        now = self._time_fn()
        with self._lock:
            self._prune_unlocked(now)
            entry = self._pending.pop(clean_state, None)

        if entry is None:
            raise OIDCAuthenticationError(
                "Invalid or expired OIDC login state; please start sign-in again"
            )
        if not hmac.compare_digest(clean_state, entry.state):
            raise OIDCAuthenticationError("OIDC state mismatch")
        return entry


_SHARED_PKCE_STORE = PKCETransactionStore()


def get_shared_pkce_store() -> PKCETransactionStore:
    """Return the process-wide single-use PKCE transaction store."""
    return _SHARED_PKCE_STORE


def pkce_challenge_from_verifier(code_verifier: str) -> str:
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def discover_keycloak_endpoints(
    issuer: str,
    *,
    timeout_seconds: float = 10.0,
    allow_localhost_http: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> OIDCDiscoveryMetadata:
    """Fetch and validate OIDC discovery metadata from Keycloak (`/.well-known/openid-configuration`)."""
    clean_issuer = validate_external_https_url(
        issuer,
        name="VIRA_OIDC_ISSUER",
        allow_localhost_http=allow_localhost_http,
    )
    discovery_url = f"{clean_issuer}/.well-known/openid-configuration"
    try:
        with httpx.Client(
            timeout=timeout_seconds,
            follow_redirects=False,
            transport=transport,
        ) as client:
            resp = client.get(discovery_url, headers={"Accept": "application/json"})
    except httpx.HTTPError as exc:
        logger.warning("OIDC discovery request failed (%s)", type(exc).__name__)
        raise OIDCAuthenticationError(
            "Unable to contact identity provider discovery endpoint"
        ) from exc

    if resp.status_code != 200:
        logger.warning(
            "OIDC discovery rejected at stage=discovery http_status=%s",
            resp.status_code,
        )
        raise OIDCAuthenticationError(
            f"Identity provider discovery returned HTTP {resp.status_code}"
        )

    try:
        doc = resp.json()
    except ValueError as exc:
        logger.warning("OIDC discovery failed at stage=discovery exc=%s", type(exc).__name__)
        raise OIDCAuthenticationError(
            "Identity provider discovery returned invalid JSON"
        ) from exc

    if not isinstance(doc, dict):
        logger.warning("OIDC discovery failed at stage=discovery reason=invalid_payload")
        raise OIDCAuthenticationError("Identity provider discovery payload is invalid")

    auth_ep = validate_external_https_url(
        str(doc.get("authorization_endpoint") or ""),
        name="authorization_endpoint",
        allow_localhost_http=allow_localhost_http,
    )
    token_ep = validate_external_https_url(
        str(doc.get("token_endpoint") or ""),
        name="token_endpoint",
        allow_localhost_http=allow_localhost_http,
    )
    raw_end_session = doc.get("end_session_endpoint")
    end_session_ep = (
        validate_external_https_url(
            str(raw_end_session),
            name="end_session_endpoint",
            allow_localhost_http=allow_localhost_http,
        )
        if isinstance(raw_end_session, str) and raw_end_session.strip()
        else None
    )
    return OIDCDiscoveryMetadata(
        issuer=clean_issuer,
        authorization_endpoint=auth_ep,
        token_endpoint=token_ep,
        end_session_endpoint=end_session_ep,
    )


def build_authorization_url(
    *,
    authorization_endpoint: str,
    client_id: str,
    pending: PKCEPendingAuth,
    scopes: str = "openid profile email",
    allow_localhost_http: bool = False,
) -> str:
    """Build Keycloak / OIDC Authorization Code + PKCE (`S256`) login redirect URL."""
    clean_auth_ep = validate_external_https_url(
        authorization_endpoint,
        name="authorization_endpoint",
        allow_localhost_http=allow_localhost_http,
    )
    clean_client_id = (client_id or "").strip()
    if not clean_client_id:
        raise OIDCAuthenticationError("OIDC client_id is not configured")

    params = {
        "response_type": "code",
        "client_id": clean_client_id,
        "redirect_uri": pending.redirect_uri,
        "scope": (scopes or "openid profile email").strip(),
        "state": pending.state,
        "nonce": pending.nonce,
        "code_challenge": pkce_challenge_from_verifier(pending.code_verifier),
        "code_challenge_method": "S256",
    }
    return f"{clean_auth_ep}?{urlencode(params)}"


def verify_id_token_nonce(id_token: str | None, expected_nonce: str) -> None:
    """Verify OIDC nonce claim matches the local PKCE login transaction when `id_token` is returned.

    Note: Cryptographic signature verification of `access_token` is performed authoritatively
    by the FastAPI backend (`OIDCJWTAuthenticator`) via `GET /api/v1/auth/me`.
    """
    if not id_token or not id_token.strip():
        return
    try:
        claims = jwt.decode(
            id_token.strip(),
            options={
                "verify_signature": False,
                "verify_exp": False,
                "verify_aud": False,
                "verify_iss": False,
                "verify_nbf": False,
            },
        )
    except Exception as exc:
        logger.warning("OIDC nonce check failed at stage=nonce_verify exc=%s", type(exc).__name__)
        raise OIDCAuthenticationError("Identity provider returned malformed ID token") from exc

    presented_nonce = claims.get("nonce")
    if not isinstance(presented_nonce, str) or not hmac.compare_digest(
        presented_nonce, expected_nonce
    ):
        logger.warning("OIDC nonce mismatch at stage=nonce_verify")
        raise OIDCAuthenticationError("OIDC nonce validation failed")


def exchange_authorization_code(
    *,
    token_endpoint: str,
    client_id: str,
    code: str,
    redirect_uri: str,
    code_verifier: str,
    client_secret: str | None = None,
    timeout_seconds: float = 10.0,
    allow_localhost_http: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> OIDCTokenSet:
    """Exchange an OIDC authorization code + PKCE `code_verifier` for tokens."""
    clean_token_ep = validate_external_https_url(
        token_endpoint,
        name="token_endpoint",
        allow_localhost_http=allow_localhost_http,
    )
    clean_client_id = (client_id or "").strip()
    clean_code = (code or "").strip()
    if not clean_client_id or not clean_code or not code_verifier.strip():
        raise OIDCAuthenticationError("Missing required authorization code exchange fields")

    form_data: dict[str, str] = {
        "grant_type": "authorization_code",
        "code": clean_code,
        "redirect_uri": redirect_uri,
        "client_id": clean_client_id,
        "code_verifier": code_verifier,
    }
    if client_secret and client_secret.strip():
        form_data["client_secret"] = client_secret.strip()

    try:
        with httpx.Client(
            timeout=timeout_seconds,
            follow_redirects=False,
            transport=transport,
        ) as client:
            resp = client.post(
                clean_token_ep,
                data=form_data,
                headers={"Accept": "application/json"},
            )
    except httpx.HTTPError as exc:
        logger.warning("OIDC token exchange network failure (%s)", type(exc).__name__)
        raise OIDCAuthenticationError(
            "Unable to exchange authorization code with identity provider"
        ) from exc

    if resp.status_code != 200:
        logger.warning("OIDC token exchange rejected with HTTP %s", resp.status_code)
        raise OIDCAuthenticationError(
            f"Identity provider rejected authorization code (HTTP {resp.status_code})"
        )

    try:
        payload = resp.json()
    except ValueError as exc:
        logger.warning("OIDC token parse failed at stage=token_exchange exc=%s", type(exc).__name__)
        raise OIDCAuthenticationError(
            "Identity provider returned invalid token response"
        ) from exc

    if not isinstance(payload, dict):
        logger.warning("OIDC token payload invalid at stage=token_exchange")
        raise OIDCAuthenticationError("Identity provider token payload is invalid")

    access_token = payload.get("access_token")
    if not isinstance(access_token, str) or not access_token.strip():
        logger.warning("OIDC token missing access_token at stage=token_exchange")
        raise OIDCAuthenticationError(
            "Identity provider response did not include an access_token"
        )

    raw_exp = payload.get("expires_in")
    expires_in: int | None = None
    if isinstance(raw_exp, int) and not isinstance(raw_exp, bool) and raw_exp > 0:
        expires_in = raw_exp
    elif isinstance(raw_exp, str) and raw_exp.strip().isdigit():
        candidate_exp = int(raw_exp.strip())
        if candidate_exp > 0:
            expires_in = candidate_exp

    raw_id_token = payload.get("id_token")
    id_token = raw_id_token.strip() if isinstance(raw_id_token, str) and raw_id_token.strip() else None

    raw_refresh_token = payload.get("refresh_token")
    refresh_token = (
        raw_refresh_token.strip()
        if isinstance(raw_refresh_token, str) and raw_refresh_token.strip()
        else None
    )

    return OIDCTokenSet(
        access_token=access_token.strip(),
        token_type=str(payload.get("token_type") or "Bearer"),
        expires_in=expires_in,
        id_token=id_token,
        refresh_token=refresh_token,
    )


def refresh_access_token(
    *,
    token_endpoint: str,
    client_id: str,
    refresh_token: str,
    client_secret: str | None = None,
    scopes: str | None = None,
    timeout_seconds: float = 10.0,
    allow_localhost_http: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> OIDCTokenSet:
    """Exchange an OIDC refresh token (`grant_type=refresh_token`) for a fresh token set."""
    clean_token_ep = validate_external_https_url(
        token_endpoint,
        name="token_endpoint",
        allow_localhost_http=allow_localhost_http,
    )
    clean_client_id = (client_id or "").strip()
    clean_refresh = (refresh_token or "").strip()
    if not clean_client_id or not clean_refresh:
        raise OIDCAuthenticationError("Missing required refresh token exchange fields")

    form_data: dict[str, str] = {
        "grant_type": "refresh_token",
        "refresh_token": clean_refresh,
        "client_id": clean_client_id,
    }
    if scopes and scopes.strip():
        form_data["scope"] = scopes.strip()
    if client_secret and client_secret.strip():
        form_data["client_secret"] = client_secret.strip()

    try:
        with httpx.Client(
            timeout=timeout_seconds,
            follow_redirects=False,
            transport=transport,
        ) as client:
            resp = client.post(
                clean_token_ep,
                data=form_data,
                headers={"Accept": "application/json"},
            )
    except httpx.HTTPError as exc:
        logger.warning("OIDC refresh token network failure (%s)", type(exc).__name__)
        raise OIDCAuthenticationError(
            "Unable to refresh session with identity provider"
        ) from exc

    if resp.status_code != 200:
        logger.warning("OIDC token refresh rejected with HTTP %s", resp.status_code)
        raise OIDCAuthenticationError(
            f"Identity provider rejected refresh token (HTTP {resp.status_code})"
        )

    try:
        payload = resp.json()
    except ValueError as exc:
        logger.warning("OIDC token refresh parse failed exc=%s", type(exc).__name__)
        raise OIDCAuthenticationError(
            "Identity provider returned invalid token refresh response"
        ) from exc

    if not isinstance(payload, dict):
        logger.warning("OIDC token refresh payload invalid")
        raise OIDCAuthenticationError("Identity provider refresh payload is invalid")

    access_token = payload.get("access_token")
    if not isinstance(access_token, str) or not access_token.strip():
        logger.warning("OIDC refresh response missing access_token")
        raise OIDCAuthenticationError(
            "Identity provider refresh response did not include an access_token"
        )

    raw_exp = payload.get("expires_in")
    expires_in: int | None = None
    if isinstance(raw_exp, int) and not isinstance(raw_exp, bool) and raw_exp > 0:
        expires_in = raw_exp
    elif isinstance(raw_exp, str) and raw_exp.strip().isdigit():
        candidate_exp = int(raw_exp.strip())
        if candidate_exp > 0:
            expires_in = candidate_exp

    raw_id_token = payload.get("id_token")
    id_token = raw_id_token.strip() if isinstance(raw_id_token, str) and raw_id_token.strip() else None

    raw_rt = payload.get("refresh_token")
    rotated_refresh = (
        raw_rt.strip()
        if isinstance(raw_rt, str) and raw_rt.strip()
        else clean_refresh
    )

    return OIDCTokenSet(
        access_token=access_token.strip(),
        token_type=str(payload.get("token_type") or "Bearer"),
        expires_in=expires_in,
        id_token=id_token,
        refresh_token=rotated_refresh,
    )


def build_logout_url(
    *,
    end_session_endpoint: str | None,
    post_logout_redirect_uri: str | None = None,
    client_id: str | None = None,
    id_token_hint: str | None = None,
    allow_localhost_http: bool = False,
) -> str | None:
    """Build Keycloak RP-initiated logout URL when configured."""
    if not end_session_endpoint or not end_session_endpoint.strip():
        return None
    clean_ep = validate_external_https_url(
        end_session_endpoint,
        name="end_session_endpoint",
        allow_localhost_http=allow_localhost_http,
    )
    params: dict[str, str] = {}
    if post_logout_redirect_uri and post_logout_redirect_uri.strip():
        params["post_logout_redirect_uri"] = post_logout_redirect_uri.strip()
    if client_id and client_id.strip():
        params["client_id"] = client_id.strip()
    if id_token_hint and id_token_hint.strip():
        params["id_token_hint"] = id_token_hint.strip()
    if not params:
        return clean_ep
    return f"{clean_ep}?{urlencode(params)}"


def allow_localhost_http_for_ui_env() -> bool:
    import os

    app_env = (os.getenv("APP_ENV") or "development").strip().lower()
    return is_dev_or_test_env(app_env)
