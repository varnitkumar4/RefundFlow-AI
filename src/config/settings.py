
from collections.abc import Sequence
import ipaddress
import json
import math
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pydantic import model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from src.utils.currency import normalize_and_validate_currency

DEV_OR_TEST_ENVS: frozenset[str] = frozenset({"dev", "development", "test", "testing", "local"})
LOCALHOST_JWKS_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
ALLOWED_OIDC_ALGORITHMS: frozenset[str] = frozenset(
    {
        "RS256",
        "RS384",
        "RS512",
        "ES256",
        "ES384",
        "ES512",
        "PS256",
        "PS384",
        "PS512",
        "EdDSA",
    }
)


_PLACEHOLDER_SECRETS: frozenset[str] = frozenset(
    {
        "",
        "placeholder",
        "changeme",
        "none",
        "null",
        "your_groq_api_key",
        "your-groq-api-key",
        "your_api_key",
        "your-api-key",
        "your_secret",
        "your-secret",
    }
)

ALLOWED_LLM_PROVIDERS: frozenset[str] = frozenset({"mock", "groq"})
ALLOWED_EMBEDDING_PROVIDERS: frozenset[str] = frozenset({"mock", "huggingface"})
ALLOWED_PAYMENT_GATEWAY_PROVIDERS: frozenset[str] = frozenset({"mock", "http", "razorpay"})
ALLOWED_EMAIL_PROVIDERS: frozenset[str] = frozenset({"mock", "http"})


def is_placeholder_secret(value: str | None) -> bool:
    """Return True when a secret/API-key value is missing or still set to a placeholder."""
    if not isinstance(value, str):
        return True
    cleaned = value.strip()
    if not cleaned:
        return True
    lowered = cleaned.lower()
    if lowered in _PLACEHOLDER_SECRETS:
        return True
    if lowered.startswith(("your_", "your-", "placeholder-", "<replace", "replace_with")):
        return True
    return False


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


def parse_trusted_proxy_networks(
    raw_ips: str | Sequence[str] | None,
) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    """Parse and validate trusted reverse-proxy IPs or CIDR ranges."""
    if raw_ips is None:
        return ()
    if isinstance(raw_ips, str):
        items = [part.strip() for part in raw_ips.split(",") if part.strip()]
    else:
        items = [str(part).strip() for part in raw_ips if str(part).strip()]
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for item in items:
        if "*" in item:
            raise ValueError("Wildcard '*' TRUSTED_PROXY_IPS is prohibited")
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError as exc:
            raise ValueError(f"Invalid TRUSTED_PROXY_IPS entry '{item}': {exc}") from exc
    return tuple(networks)


class MountedSecretSettingsSource(PydanticBaseSettingsSource):
    """Load credentials safely from Docker/Kubernetes mounted secret files (`*_FILE` or `VIRA_SECRETS_DIR`)."""

    def get_field_value(
        self, field: FieldInfo, field_name: str
    ) -> tuple[Any, str, bool]:
        pointer = os.environ.get(f"{field_name}_FILE")
        if pointer and pointer.strip():
            secret_path = Path(pointer.strip())
            if not secret_path.is_file():
                raise ValueError(
                    f"Mounted secret file configured by {field_name}_FILE does not exist"
                )
            return secret_path.read_text(encoding="utf-8").strip(), field_name, False

        raw_dir = os.environ.get("VIRA_SECRETS_DIR")
        candidates: list[Path] = []
        if raw_dir and raw_dir.strip():
            candidates.append(Path(raw_dir.strip()))
        else:
            default_dir = Path("/run/secrets")
            if default_dir.is_dir():
                candidates.append(default_dir)

        for secret_dir in candidates:
            for name_variant in (field_name, field_name.lower()):
                candidate_file = secret_dir / name_variant
                if candidate_file.is_file():
                    return candidate_file.read_text(encoding="utf-8").strip(), field_name, False

        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for field_name, field in self.settings_cls.model_fields.items():
            val, key, value_is_complex = self.get_field_value(field, field_name)
            if val is not None:
                val = self.prepare_field_value(field_name, field, val, value_is_complex)
                values[key] = val
        return values


def is_dev_or_test_env(app_env: str | None) -> bool:
    return (app_env or "development").strip().lower() in DEV_OR_TEST_ENVS


def validate_oidc_jwks_url(
    jwks_url: str,
    *,
    allow_localhost_http: bool = False,
) -> str:
    """Validate OIDC JWKS URL: require HTTPS, allowing localhost HTTP only in dev/test."""
    clean = (jwks_url or "").strip()
    if not clean:
        raise ValueError("OIDC_JWKS_URL must not be empty")
    parsed = urlparse(clean)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("OIDC_JWKS_URL must be a valid URL with a host")
    if parsed.username or parsed.password:
        raise ValueError("OIDC_JWKS_URL must not contain embedded credentials")
    if scheme == "https":
        return clean
    if scheme == "http":
        if allow_localhost_http and host in LOCALHOST_JWKS_HOSTS:
            return clean
        if not allow_localhost_http:
            raise ValueError(
                "OIDC_JWKS_URL must use https:// in production mode (HTTP URLs are rejected)."
            )
        raise ValueError(
            "OIDC_JWKS_URL must use https:// (plain HTTP is allowed only for localhost/127.0.0.1/::1 in development/test mode)."
        )
    raise ValueError("OIDC_JWKS_URL must use an https:// URL")


def validate_oidc_issuer_and_audience(
    issuer: str | None,
    audience: str | None,
    *,
    allow_localhost_http: bool = False,
) -> tuple[str, str]:
    clean_issuer = (issuer or "").strip()
    clean_audience = (audience or "").strip()
    if not clean_issuer or not clean_audience:
        raise ValueError("OIDC_ISSUER and OIDC_AUDIENCE must be non-empty")
    if any(ch.isspace() for ch in clean_issuer) or "*" in clean_issuer:
        raise ValueError("OIDC_ISSUER contains invalid whitespace or wildcard characters")
    if any(ch.isspace() for ch in clean_audience) or "*" in clean_audience:
        raise ValueError("OIDC_AUDIENCE contains invalid whitespace or wildcard characters")
    if "://" in clean_issuer:
        parsed_iss = urlparse(clean_issuer)
        iss_scheme = (parsed_iss.scheme or "").lower()
        iss_host = (parsed_iss.hostname or "").lower()
        if not iss_host or iss_scheme not in {"https", "http"}:
            raise ValueError("OIDC_ISSUER URL must use https:// (or localhost http:// in dev/test)")
        if iss_scheme == "http" and not (allow_localhost_http and iss_host in LOCALHOST_JWKS_HOSTS):
            raise ValueError("OIDC_ISSUER URL must use https://")
    return clean_issuer, clean_audience


def parse_and_validate_oidc_algorithms(
    algorithms: str | Sequence[str] | None,
) -> tuple[str, ...]:
    if isinstance(algorithms, str):
        raw_items = [item.strip() for item in algorithms.split(",") if item.strip()]
    elif algorithms is not None:
        raw_items = [str(item).strip() for item in algorithms if str(item).strip()]
    else:
        raw_items = []

    parsed: list[str] = []
    for alg in raw_items:
        if alg not in ALLOWED_OIDC_ALGORITHMS:
            raise ValueError(f"Unsupported or insecure OIDC signing algorithm '{alg}'")
        if alg not in parsed:
            parsed.append(alg)
    if not parsed:
        raise ValueError("At least one permitted asymmetric OIDC algorithm is required")
    return tuple(parsed)


def validate_oidc_timeouts_and_skew(
    *,
    timeout_seconds: float,
    cache_ttl_seconds: int = 300,
    clock_skew_seconds: int = 30,
) -> tuple[float, int, int]:
    timeout_f = float(timeout_seconds)
    if not math.isfinite(timeout_f) or timeout_f <= 0.0 or timeout_f > 60.0:
        raise ValueError("OIDC_JWKS_TIMEOUT_SECONDS must be > 0 and <= 60 seconds")
    ttl_i = int(cache_ttl_seconds)
    if ttl_i <= 0:
        raise ValueError("OIDC_JWKS_CACHE_TTL_SECONDS must be a positive integer")
    skew_i = int(clock_skew_seconds)
    if skew_i < 0 or skew_i > 300:
        raise ValueError("OIDC_CLOCK_SKEW_SECONDS must be between 0 and 300 seconds")
    return timeout_f, ttl_i, skew_i


class Settings(BaseSettings):
    # Application settings
    APP_NAME: str = "VIRA_AI"
    APP_ENV: str = "development"
    DEBUG: bool = True

    # Groq LLM
    LLM_PROVIDER: str = "mock"
    LLM_MODEL_NAME: str = "llama-3.3-70b-versatile"
    LLM_TIMEOUT_SECONDS: float = 30.0
    LLM_MAX_RETRIES: int = 2
    GROQ_API_KEY: str

    # PostgreSQL configuration
    POSTGRES_DB: str
    POSTGRES_USER: str
    POSTGRES_PASSWORD: str
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_TIMEOUT: int = 30

    # Durable LangGraph workflow checkpointer
    WORKFLOW_CHECKPOINTER_BACKEND: str = "postgres"
    WORKFLOW_CHECKPOINTER_AUTO_SETUP: bool = True
    WORKFLOW_CHECKPOINTER_POOL_MIN_SIZE: int = 1
    WORKFLOW_CHECKPOINTER_POOL_MAX_SIZE: int = 10
    WORKFLOW_CHECKPOINTER_POOL_TIMEOUT: float = 30.0

    # LangSmith configuration
    LANGSMITH_TRACING: bool = False
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_PROJECT: str = "VIRA_AI"

    # ChromaDB configuration
    CHROMA_PERSIST_DIRECTORY: str = "./chroma_db"
    CHROMA_POLICY_COLLECTION: str = "refund_policies"

    # Policy RAG embedding configuration
    RAG_EMBEDDING_PROVIDER: str = "mock"
    RAG_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    RAG_EMBEDDING_DIMENSION: int = 128
    RAG_LOCAL_MODEL_PATH: str | None = None
    RAG_HF_CACHE_DIR: str | None = None

    # Trusted FastAPI worker runtime configuration (fail closed when empty)
    VIRA_DEV_TOKENS_JSON: str | None = None
    VIRA_WEBHOOK_SECRET: str | None = None
    VIRA_WEBHOOK_SECRETS: str | None = None
    WEBHOOK_REPLAY_WINDOW_SECONDS: int = 300
    WEBHOOK_REQUIRE_TIMESTAMP: bool = False
    VIRA_AUTHORIZED_REVIEWERS: str | None = None
    VIRA_AUTHORIZED_FINANCE_REVIEWERS: str | None = None
    VIRA_MOCK_GATEWAY_MODE: str | None = None
    VIRA_MOCK_EMAIL_MODE: str | None = None

    # External provider adapters (dev defaults stay offline/mock; production requires explicit 'http' or 'razorpay')
    PAYMENT_GATEWAY_PROVIDER: str = "mock"
    PAYMENT_GATEWAY_BASE_URL: str | None = None
    PAYMENT_GATEWAY_API_KEY: str | None = None
    PAYMENT_GATEWAY_TIMEOUT_SECONDS: float = 15.0

    # Razorpay Payment Gateway integration (Test Mode default; secrets injected at runtime only)
    RAZORPAY_KEY_ID: str | None = None
    RAZORPAY_KEY_SECRET: str | None = None
    RAZORPAY_WEBHOOK_SECRET: str | None = None
    RAZORPAY_BASE_URL: str = "https://api.razorpay.com"
    RAZORPAY_TEST_MODE: bool = True
    RAZORPAY_CURRENCY: str = "INR"
    RAZORPAY_TIMEOUT_SECONDS: float = 15.0
    RAZORPAY_MAX_RETRIES: int = 2

    EMAIL_PROVIDER: str = "mock"
    EMAIL_PROVIDER_BASE_URL: str | None = None
    EMAIL_PROVIDER_API_KEY: str | None = None
    EMAIL_FROM_ADDRESS: str | None = None
    EMAIL_PROVIDER_TIMEOUT_SECONDS: float = 10.0
    EMAIL_PROVIDER_MAX_RETRIES: int = 2

    # Authentication & API security configuration (OIDC/JWT + Keycloak PKCE + hardening)
    AUTH_MODE: str = "dev"
    OIDC_ISSUER: str | None = None
    OIDC_AUDIENCE: str | None = None
    OIDC_JWKS_URL: str | None = None
    OIDC_ALGORITHMS: str = "RS256,ES256"
    OIDC_JWKS_CACHE_TTL_SECONDS: int = 300
    OIDC_JWKS_TIMEOUT_SECONDS: float = 5.0
    OIDC_CLOCK_SKEW_SECONDS: int = 30
    OIDC_ROLE_CLAIM: str = "roles"
    OIDC_CUSTOMER_ID_CLAIM: str = "customer_id"
    OIDC_REVIEWER_ID_CLAIM: str = "reviewer_id"
    OIDC_EMAIL_CLAIM: str = "https://refundflow-ai/email,email"
    OIDC_EMAIL_VERIFIED_CLAIM: str = "https://refundflow-ai/email_verified,email_verified"
    OIDC_NAME_CLAIM: str = "https://refundflow-ai/name,name"
    OIDC_JIT_CUSTOMER_ONBOARDING: bool = True
    OIDC_ROLE_MAP_JSON: str | None = None
    OIDC_CLIENT_ID: str | None = None
    OIDC_CLIENT_SECRET: str | None = None
    OIDC_REDIRECT_URI: str | None = None
    OIDC_END_SESSION_ENDPOINT: str | None = None
    OIDC_SCOPES: str = "openid profile email"
    CORS_ALLOWED_ORIGINS: str = ""
    TRUSTED_HOSTS: str = ""
    TRUSTED_PROXY_IPS: str = ""
    REQUIRE_HTTPS_PROXY: bool = False
    MAX_REQUEST_BODY_BYTES: int = 8_388_608
    EXPOSE_API_DOCS: bool | None = None
    RATE_LIMIT_ENABLED: bool = False
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = 60
    RATE_LIMIT_BACKEND: str = "memory"

    # Observability, operations & maintenance settings
    LOG_FORMAT: str = "text"
    LOG_LEVEL: str = "INFO"
    RATE_LIMIT_RETENTION_SECONDS: int = 3600
    RATE_LIMIT_CLEANUP_BATCH_SIZE: int = 500
    RECONCILIATION_OVERDUE_HOURS: int = 24
    GATEWAY_FAILURE_ALERT_THRESHOLD: int = 3
    VIRA_AUTHORIZED_OPS_USERS: str | None = None
    VIRA_METRICS_TOKEN: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            MountedSecretSettingsSource(settings_cls),
            dotenv_settings,
            file_secret_settings,
        )

    @model_validator(mode="after")
    def _validate_security_configuration(self) -> "Settings":
        app_env = (self.APP_ENV or "development").strip().lower()
        auth_mode = (self.AUTH_MODE or "dev").strip().lower()
        if auth_mode not in {"dev", "oidc"}:
            raise ValueError(f"Unsupported AUTH_MODE '{auth_mode}'; use 'dev' or 'oidc'")

        if app_env == "production" and auth_mode != "oidc":
            raise ValueError(
                "Production mode (APP_ENV=production) requires AUTH_MODE='oidc'; dev authentication is forbidden."
            )

        allow_localhost_http = is_dev_or_test_env(app_env)
        if auth_mode == "oidc":
            validate_oidc_issuer_and_audience(
                self.OIDC_ISSUER,
                self.OIDC_AUDIENCE,
                allow_localhost_http=allow_localhost_http,
            )
            if not self.OIDC_JWKS_URL or not self.OIDC_JWKS_URL.strip():
                raise ValueError("OIDC_JWKS_URL is mandatory when AUTH_MODE='oidc'")
            validate_oidc_jwks_url(
                self.OIDC_JWKS_URL,
                allow_localhost_http=allow_localhost_http,
            )
            parse_and_validate_oidc_algorithms(self.OIDC_ALGORITHMS)
            validate_oidc_timeouts_and_skew(
                timeout_seconds=self.OIDC_JWKS_TIMEOUT_SECONDS,
                cache_ttl_seconds=self.OIDC_JWKS_CACHE_TTL_SECONDS,
                clock_skew_seconds=self.OIDC_CLOCK_SKEW_SECONDS,
            )
            if not self.OIDC_ROLE_MAP_JSON or not self.OIDC_ROLE_MAP_JSON.strip():
                raise ValueError("OIDC_ROLE_MAP_JSON is mandatory when AUTH_MODE='oidc'")
            parsed_map = json.loads(self.OIDC_ROLE_MAP_JSON)
            if not isinstance(parsed_map, dict) or not parsed_map:
                raise ValueError("OIDC_ROLE_MAP_JSON must be a non-empty JSON object")
        elif self.OIDC_JWKS_URL and self.OIDC_JWKS_URL.strip():
            validate_oidc_jwks_url(
                self.OIDC_JWKS_URL,
                allow_localhost_http=allow_localhost_http,
            )

        cors_items = [x.strip() for x in (self.CORS_ALLOWED_ORIGINS or "").split(",") if x.strip()]
        if "*" in cors_items:
            raise ValueError("Wildcard '*' CORS_ALLOWED_ORIGINS is prohibited")
        parse_trusted_proxy_networks(self.TRUSTED_PROXY_IPS)
        if self.MAX_REQUEST_BODY_BYTES < 1024 or self.MAX_REQUEST_BODY_BYTES > 52_428_800:
            raise ValueError("MAX_REQUEST_BODY_BYTES must be between 1024 and 52428800 bytes")

        if self.RATE_LIMIT_RETENTION_SECONDS < 60 or self.RATE_LIMIT_RETENTION_SECONDS > 604800:
            raise ValueError("RATE_LIMIT_RETENTION_SECONDS must be between 60 and 604800")
        if self.RATE_LIMIT_CLEANUP_BATCH_SIZE < 1 or self.RATE_LIMIT_CLEANUP_BATCH_SIZE > 10000:
            raise ValueError("RATE_LIMIT_CLEANUP_BATCH_SIZE must be between 1 and 10000")
        if self.RECONCILIATION_OVERDUE_HOURS < 1:
            raise ValueError("RECONCILIATION_OVERDUE_HOURS must be >= 1")
        if self.GATEWAY_FAILURE_ALERT_THRESHOLD < 2:
            raise ValueError("GATEWAY_FAILURE_ALERT_THRESHOLD must be >= 2")

        llm_provider = (self.LLM_PROVIDER or "mock").strip().lower()
        if llm_provider not in ALLOWED_LLM_PROVIDERS:
            raise ValueError(f"Unsupported LLM_PROVIDER '{llm_provider}'; use 'mock' or 'groq'")
        if self.LLM_TIMEOUT_SECONDS <= 0.0 or self.LLM_TIMEOUT_SECONDS > 120.0:
            raise ValueError("LLM_TIMEOUT_SECONDS must be > 0 and <= 120")
        if self.LLM_MAX_RETRIES < 0 or self.LLM_MAX_RETRIES > 5:
            raise ValueError("LLM_MAX_RETRIES must be between 0 and 5")

        emb_provider = (self.RAG_EMBEDDING_PROVIDER or "mock").strip().lower()
        if emb_provider not in ALLOWED_EMBEDDING_PROVIDERS:
            raise ValueError(
                f"Unsupported RAG_EMBEDDING_PROVIDER '{emb_provider}'; use 'mock' or 'huggingface'"
            )
        if self.RAG_EMBEDDING_DIMENSION <= 0:
            raise ValueError("RAG_EMBEDDING_DIMENSION must be positive")

        gw_provider = (self.PAYMENT_GATEWAY_PROVIDER or "mock").strip().lower()
        if gw_provider not in ALLOWED_PAYMENT_GATEWAY_PROVIDERS:
            raise ValueError(
                f"Unsupported PAYMENT_GATEWAY_PROVIDER '{gw_provider}'; use 'mock', 'http', or 'razorpay'"
            )
        if not math.isfinite(float(self.PAYMENT_GATEWAY_TIMEOUT_SECONDS)) or self.PAYMENT_GATEWAY_TIMEOUT_SECONDS <= 0.0 or self.PAYMENT_GATEWAY_TIMEOUT_SECONDS > 120.0:
            raise ValueError("PAYMENT_GATEWAY_TIMEOUT_SECONDS must be > 0 and <= 120")
        if self.PAYMENT_GATEWAY_BASE_URL and self.PAYMENT_GATEWAY_BASE_URL.strip():
            validate_external_https_url(
                self.PAYMENT_GATEWAY_BASE_URL,
                name="PAYMENT_GATEWAY_BASE_URL",
                allow_localhost_http=allow_localhost_http,
            )

        if not math.isfinite(float(self.RAZORPAY_TIMEOUT_SECONDS)) or self.RAZORPAY_TIMEOUT_SECONDS <= 0.0 or self.RAZORPAY_TIMEOUT_SECONDS > 120.0:
            raise ValueError("RAZORPAY_TIMEOUT_SECONDS must be > 0 and <= 120")
        if self.RAZORPAY_MAX_RETRIES < 0 or self.RAZORPAY_MAX_RETRIES > 5:
            raise ValueError("RAZORPAY_MAX_RETRIES must be between 0 and 5")
        if self.RAZORPAY_BASE_URL and self.RAZORPAY_BASE_URL.strip():
            validate_external_https_url(
                self.RAZORPAY_BASE_URL,
                name="RAZORPAY_BASE_URL",
                allow_localhost_http=allow_localhost_http,
            )
        clean_currency = normalize_and_validate_currency(
            self.RAZORPAY_CURRENCY,
            allow_none=False,
            field_name="RAZORPAY_CURRENCY",
        )
        assert clean_currency is not None
        self.RAZORPAY_CURRENCY = clean_currency

        if is_dev_or_test_env(app_env):
            if not self.RAZORPAY_TEST_MODE:
                raise ValueError(
                    "RAZORPAY_TEST_MODE cannot be disabled in non-production environments"
                )
            if (self.RAZORPAY_KEY_ID or "").strip().startswith("rzp_live_"):
                raise ValueError(
                    "Live Razorpay credentials ('rzp_live_*') are prohibited in non-production environments"
                )

        if self.OIDC_REDIRECT_URI and self.OIDC_REDIRECT_URI.strip():
            validate_external_https_url(
                self.OIDC_REDIRECT_URI,
                name="OIDC_REDIRECT_URI",
                allow_localhost_http=allow_localhost_http,
            )
        if self.OIDC_END_SESSION_ENDPOINT and self.OIDC_END_SESSION_ENDPOINT.strip():
            validate_external_https_url(
                self.OIDC_END_SESSION_ENDPOINT,
                name="OIDC_END_SESSION_ENDPOINT",
                allow_localhost_http=allow_localhost_http,
            )

        email_provider = (self.EMAIL_PROVIDER or "mock").strip().lower()
        if email_provider not in ALLOWED_EMAIL_PROVIDERS:
            raise ValueError(
                f"Unsupported EMAIL_PROVIDER '{email_provider}'; use 'mock' or 'http'"
            )
        if self.EMAIL_PROVIDER_TIMEOUT_SECONDS <= 0.0 or self.EMAIL_PROVIDER_TIMEOUT_SECONDS > 120.0:
            raise ValueError("EMAIL_PROVIDER_TIMEOUT_SECONDS must be > 0 and <= 120")
        if self.EMAIL_PROVIDER_MAX_RETRIES < 0 or self.EMAIL_PROVIDER_MAX_RETRIES > 5:
            raise ValueError("EMAIL_PROVIDER_MAX_RETRIES must be between 0 and 5")
        if self.EMAIL_PROVIDER_BASE_URL and self.EMAIL_PROVIDER_BASE_URL.strip():
            validate_external_https_url(
                self.EMAIL_PROVIDER_BASE_URL,
                name="EMAIL_PROVIDER_BASE_URL",
                allow_localhost_http=allow_localhost_http,
            )
        return self


def validate_production_deployment_settings(target: Settings) -> None:
    """Strict startup checklist enforced for real production deployments (`APP_ENV=production`)."""
    app_env = (target.APP_ENV or "").strip().lower()
    if app_env != "production":
        return
    if target.DEBUG:
        raise ValueError("DEBUG must be false when APP_ENV='production'")
    if (target.AUTH_MODE or "").strip().lower() != "oidc":
        raise ValueError("AUTH_MODE must be 'oidc' when APP_ENV='production'")
    if (target.WORKFLOW_CHECKPOINTER_BACKEND or "").strip().lower() != "postgres":
        raise ValueError(
            "WORKFLOW_CHECKPOINTER_BACKEND must be 'postgres' when APP_ENV='production'"
        )
    if not target.RATE_LIMIT_ENABLED:
        raise ValueError("RATE_LIMIT_ENABLED must be true when APP_ENV='production'")
    if (target.RATE_LIMIT_BACKEND or "").strip().lower() != "postgres":
        raise ValueError(
            "RATE_LIMIT_BACKEND must be 'postgres' when rate limiting is enabled in production"
        )
    if int(target.RATE_LIMIT_REQUESTS_PER_MINUTE) <= 0:
        raise ValueError(
            "RATE_LIMIT_REQUESTS_PER_MINUTE must be > 0 when APP_ENV='production'"
        )
    if is_placeholder_secret(target.POSTGRES_PASSWORD):
        raise ValueError(
            "POSTGRES_PASSWORD must be configured with a non-placeholder credential in production"
        )
    if not target.REQUIRE_HTTPS_PROXY:
        raise ValueError("REQUIRE_HTTPS_PROXY must be true when APP_ENV='production'")
    trusted = [h.strip() for h in (target.TRUSTED_HOSTS or "").split(",") if h.strip()]
    if not trusted or "*" in trusted:
        raise ValueError("TRUSTED_HOSTS must list explicit hostnames (not wildcard '*') in production")
    if target.EXPOSE_API_DOCS is True:
        raise ValueError("EXPOSE_API_DOCS must not be true when APP_ENV='production'")
    if not target.WEBHOOK_REQUIRE_TIMESTAMP:
        raise ValueError("WEBHOOK_REQUIRE_TIMESTAMP must be true when APP_ENV='production'")

    webhook_candidates: list[str] = []
    if target.VIRA_WEBHOOK_SECRET is not None and target.VIRA_WEBHOOK_SECRET.strip():
        webhook_candidates.append(target.VIRA_WEBHOOK_SECRET.strip())
    if target.VIRA_WEBHOOK_SECRETS is not None and target.VIRA_WEBHOOK_SECRETS.strip():
        webhook_candidates.extend(
            item.strip()
            for item in target.VIRA_WEBHOOK_SECRETS.split(",")
            if item.strip()
        )
    if not webhook_candidates:
        raise ValueError(
            "Webhook HMAC secret (VIRA_WEBHOOK_SECRET or VIRA_WEBHOOK_SECRETS) must be configured in production"
        )
    if any(is_placeholder_secret(secret) for secret in webhook_candidates):
        raise ValueError(
            "Webhook HMAC secret must not use a placeholder credential in production"
        )

    if (target.VIRA_MOCK_GATEWAY_MODE or "").strip():
        raise ValueError("VIRA_MOCK_GATEWAY_MODE must not be set when APP_ENV='production'")
    gw_provider = (target.PAYMENT_GATEWAY_PROVIDER or "mock").strip().lower()
    if gw_provider not in {"http", "razorpay"}:
        raise ValueError(
            "PAYMENT_GATEWAY_PROVIDER must be explicitly set to 'http' or 'razorpay' when APP_ENV='production' (mock payment gateways are forbidden)"
        )
    if gw_provider == "http":
        validate_external_https_url(
            target.PAYMENT_GATEWAY_BASE_URL,
            name="PAYMENT_GATEWAY_BASE_URL",
            allow_localhost_http=False,
        )
        if is_placeholder_secret(target.PAYMENT_GATEWAY_API_KEY):
            raise ValueError("PAYMENT_GATEWAY_API_KEY must be configured with a non-placeholder credential in production")
    elif gw_provider == "razorpay":
        normalize_and_validate_currency(
            target.RAZORPAY_CURRENCY,
            allow_none=False,
            field_name="RAZORPAY_CURRENCY",
        )
        validate_external_https_url(
            target.RAZORPAY_BASE_URL,
            name="RAZORPAY_BASE_URL",
            allow_localhost_http=False,
        )
        if is_placeholder_secret(target.RAZORPAY_KEY_ID):
            raise ValueError("RAZORPAY_KEY_ID must be configured with a non-placeholder credential in production")
        if is_placeholder_secret(target.RAZORPAY_KEY_SECRET):
            raise ValueError("RAZORPAY_KEY_SECRET must be configured with a non-placeholder credential in production")
        if is_placeholder_secret(target.RAZORPAY_WEBHOOK_SECRET):
            raise ValueError("RAZORPAY_WEBHOOK_SECRET must be configured with a non-placeholder credential in production")
        clean_key_id = (target.RAZORPAY_KEY_ID or "").strip()
        if not target.RAZORPAY_TEST_MODE and clean_key_id.startswith("rzp_test_"):
            raise ValueError("RAZORPAY_TEST_MODE=false requires a non-test Razorpay key ID")
        if target.RAZORPAY_TEST_MODE and clean_key_id.startswith("rzp_live_"):
            raise ValueError("RAZORPAY_TEST_MODE=true cannot be paired with a live Razorpay key ID")

    if (target.VIRA_MOCK_EMAIL_MODE or "").strip():
        raise ValueError("VIRA_MOCK_EMAIL_MODE must not be set when APP_ENV='production'")
    if (target.EMAIL_PROVIDER or "mock").strip().lower() != "http":
        raise ValueError(
            "EMAIL_PROVIDER must be explicitly set to 'http' when APP_ENV='production' (mock email providers are forbidden)"
        )
    validate_external_https_url(
        target.EMAIL_PROVIDER_BASE_URL,
        name="EMAIL_PROVIDER_BASE_URL",
        allow_localhost_http=False,
    )
    if is_placeholder_secret(target.EMAIL_PROVIDER_API_KEY):
        raise ValueError("EMAIL_PROVIDER_API_KEY must be configured with a non-placeholder credential in production")
    from_addr = (target.EMAIL_FROM_ADDRESS or "").strip()
    if "@" not in from_addr or " " in from_addr or "." not in from_addr.split("@", maxsplit=1)[1]:
        raise ValueError("EMAIL_FROM_ADDRESS must be a valid sender email address in production")

    if (target.LLM_PROVIDER or "mock").strip().lower() == "groq" and is_placeholder_secret(target.GROQ_API_KEY):
        raise ValueError("GROQ_API_KEY must be configured when LLM_PROVIDER='groq' in production")
    if target.LANGSMITH_TRACING and is_placeholder_secret(target.LANGSMITH_API_KEY):
        raise ValueError("LANGSMITH_API_KEY must be configured when LANGSMITH_TRACING=true in production")


# Single settings instance for the application
settings = Settings()
