"""Lightweight URL and environment validation helpers shared by UI and backend.

This module intentionally has zero dependency on ``pydantic_settings``, database drivers,
LLM clients, or global ``Settings()`` initialization so the Streamlit UI container can
import OIDC helpers without requiring backend credentials.
"""

from urllib.parse import urlparse

DEV_OR_TEST_ENVS: frozenset[str] = frozenset({"dev", "development", "test", "testing", "local"})
LOCALHOST_JWKS_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


def is_dev_or_test_env(app_env: str | None) -> bool:
    """Return True when the configured APP_ENV represents a local development or test mode."""
    return (app_env or "development").strip().lower() in DEV_OR_TEST_ENVS


def validate_external_https_url(
    raw_url: str | None,
    *,
    name: str,
    allow_localhost_http: bool = False,
) -> str:
    """Validate an external adapter endpoint URL (HTTPS required in production)."""
    clean = (raw_url or "").strip()
    if not clean:
        raise ValueError(f"{name} must not be empty")
    parsed = urlparse(clean)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError(f"{name} must be a valid URL with a host")
    if parsed.username or parsed.password:
        raise ValueError(f"{name} must not contain embedded credentials")
    if scheme == "https":
        return clean.rstrip("/")
    if scheme == "http":
        if allow_localhost_http and host in LOCALHOST_JWKS_HOSTS:
            return clean.rstrip("/")
        if not allow_localhost_http:
            raise ValueError(
                f"{name} must use https:// in production mode (plain HTTP URLs are rejected)."
            )
        raise ValueError(
            f"{name} must use https:// (plain HTTP is allowed only for localhost/127.0.0.1/::1 in development/test mode)."
        )
    raise ValueError(f"{name} must use https://")
