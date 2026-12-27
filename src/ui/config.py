from dataclasses import dataclass
import os


def _read_float_env(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        parsed = float(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def _read_int_env(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


@dataclass(frozen=True)
class UIConfig:
    """Environment-driven configuration for the Streamlit frontend (never embeds secrets)."""

    api_base_url: str = "http://127.0.0.1:8000"
    api_timeout_seconds: float = 30.0
    max_evidence_file_bytes: int = 5 * 1024 * 1024
    allowed_evidence_extensions: tuple[str, ...] = (
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".pdf",
    )
    auth_mode: str = "dev"
    oidc_client_id: str | None = None
    oidc_issuer: str | None = None
    oidc_auth_endpoint: str | None = None
    oidc_token_endpoint: str | None = None
    oidc_end_session_endpoint: str | None = None
    oidc_redirect_uri: str = "http://127.0.0.1:8501"
    oidc_scopes: str = "openid profile email"
    session_ttl_seconds: int = 28800
    token_refresh_leeway_seconds: int = 60

    @property
    def is_oidc_enabled(self) -> bool:
        return (self.auth_mode or "dev").strip().lower() == "oidc"

    @classmethod
    def from_env(cls) -> "UIConfig":
        raw_url = (os.getenv("VIRA_API_BASE_URL") or "http://127.0.0.1:8000").strip()
        cleaned_url = raw_url.rstrip("/") or "http://127.0.0.1:8000"
        raw_mode = (
            os.getenv("VIRA_UI_AUTH_MODE") or os.getenv("AUTH_MODE") or "dev"
        ).strip().lower()
        return cls(
            api_base_url=cleaned_url,
            api_timeout_seconds=_read_float_env("VIRA_API_TIMEOUT_SECONDS", 30.0),
            max_evidence_file_bytes=_read_int_env(
                "VIRA_EVIDENCE_MAX_FILE_BYTES", 5 * 1024 * 1024
            ),
            auth_mode=raw_mode if raw_mode in {"dev", "oidc"} else "dev",
            oidc_client_id=(os.getenv("VIRA_OIDC_CLIENT_ID") or os.getenv("OIDC_CLIENT_ID") or "").strip() or None,
            oidc_issuer=(os.getenv("VIRA_OIDC_ISSUER") or os.getenv("OIDC_ISSUER") or "").strip() or None,
            oidc_auth_endpoint=(os.getenv("VIRA_OIDC_AUTH_ENDPOINT") or "").strip() or None,
            oidc_token_endpoint=(os.getenv("VIRA_OIDC_TOKEN_ENDPOINT") or "").strip() or None,
            oidc_end_session_endpoint=(
                os.getenv("VIRA_OIDC_END_SESSION_ENDPOINT")
                or os.getenv("OIDC_END_SESSION_ENDPOINT")
                or ""
            ).strip()
            or None,
            oidc_redirect_uri=(
                os.getenv("VIRA_OIDC_REDIRECT_URI")
                or os.getenv("OIDC_REDIRECT_URI")
                or "http://127.0.0.1:8501"
            ).strip(),
            oidc_scopes=(
                os.getenv("VIRA_OIDC_SCOPES")
                or os.getenv("OIDC_SCOPES")
                or "openid profile email"
            ).strip(),
            session_ttl_seconds=_read_int_env("VIRA_UI_SESSION_TTL_SECONDS", 28800),
            token_refresh_leeway_seconds=_read_int_env(
                "VIRA_UI_TOKEN_REFRESH_LEEWAY_SECONDS", 60
            ),
        )
