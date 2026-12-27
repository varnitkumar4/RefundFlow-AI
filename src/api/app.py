from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
import hashlib
import json
import os
import re
import struct
import time
from typing import Any, Literal
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
import psycopg
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.agents.llm import AgentLLM, GroqLLMClient, create_llm_client
from src.api.auth import (
    AuthenticatedCaller,
    DevTokenAuthenticator,
    JWKSProvider,
    OIDCClaimsMapping,
    OIDCJWTAuthenticator,
)
from src.api.rate_limiter import (
    InMemoryRateLimiter,
    PostgresRateLimiter,
    RateLimiterProtocol,
    derive_rate_limit_key,
    is_trusted_proxy_peer,
)
from src.api.routes import (
    auth_router,
    health_router,
    ops_router,
    reconciliation_router,
    refunds_router,
    reviews_router,
)
from src.api.schemas import APIErrorResponse
from src.api.thread_store import (
    PostgresWorkflowThreadStore,
    WorkflowThreadStore,
    WorkflowThreadStoreProtocol,
)
from src.config.settings import (
    is_dev_or_test_env,
    is_placeholder_secret,
    parse_and_validate_oidc_algorithms,
    parse_trusted_proxy_networks,
    settings,
    validate_oidc_issuer_and_audience,
    validate_oidc_jwks_url,
    validate_oidc_timeouts_and_skew,
    validate_production_deployment_settings,
)
from src.database.connection import SessionLocal, get_sqlalchemy_pool_stats
from src.database.crud.approval import ReviewerAuthorizer
from src.database.schema_guard import verify_database_schema_compatibility
from src.graph.checkpointer import (
    PostgresCheckpointerManager,
    create_memory_checkpointer,
)
from src.graph.refund_workflow import build_refund_workflow
from src.rag.document_loader import DEFAULT_POLICIES_DIR, load_policy_documents
from src.rag.embeddings import create_embedding_provider
from src.rag.text_chunker import chunk_policy_documents
from src.rag.vector_store import get_policy_collection_stats, index_policy_chunks
from src.services.alerting import alert_manager
from src.services.notification_service import (
    EmailProviderConfig,
    HTTPEmailNotificationProvider,
    MockEmailNotificationProvider,
    NotificationProvider,
)
from src.services.payment_gateway import (
    HTTPPaymentGateway,
    MockPaymentGateway,
    PaymentGateway,
    PaymentGatewayConfig,
    RazorpayConfig,
    RazorpayPaymentGateway,
)
from src.utils.logger import (
    bind_correlation_context,
    configure_logging,
    get_logger,
    log_operation,
    sanitize_exception_message,
)
from src.utils.metrics import metrics_registry

logger = get_logger(__name__)
_ACTIVE_SHARED_OBS_APPS: set[int] = set()


def _get_env_or_setting(name: str) -> str:
    env_val = os.getenv(name)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    setting_val = getattr(settings, name, None)
    if setting_val is not None and str(setting_val).strip():
        return str(setting_val).strip()
    return ""


def _resolve_dev_authenticator_from_env() -> DevTokenAuthenticator | None:
    """Optionally load DEV-ONLY token mappings from VIRA_DEV_TOKENS_JSON.

    Never hardcodes tokens; returns None (fail-closed 401) when unset.
    """
    raw = _get_env_or_setting("VIRA_DEV_TOKENS_JSON")
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            logger.warning("VIRA_DEV_TOKENS_JSON must be a JSON object; failing closed.")
            return None
        token_map: dict[str, AuthenticatedCaller] = {}
        for tok, info in parsed.items():
            if not isinstance(info, dict):
                continue
            raw_roles = info.get("roles")
            extra_roles = tuple(str(r) for r in raw_roles if r) if isinstance(raw_roles, list) else ()
            token_map[str(tok)] = AuthenticatedCaller(
                caller_id=str(info["caller_id"]),
                role=info["role"],
                roles=extra_roles,
                customer_id=info.get("customer_id"),
                reviewer_id=info.get("reviewer_id"),
                is_dev_auth=True,
            )
        return DevTokenAuthenticator(token_map)
    except Exception as exc:
        logger.warning("Invalid VIRA_DEV_TOKENS_JSON configuration (%s); failing closed.", type(exc).__name__)
        return None


def _resolve_authorizer_from_env(env_var: str) -> ReviewerAuthorizer | None:
    raw = _get_env_or_setting(env_var)
    if not raw:
        return None
    allowed = frozenset(item.strip() for item in raw.split(",") if item.strip())
    if not allowed:
        return None
    return lambda reviewer_id, _allowed=allowed: reviewer_id in _allowed


def _resolve_mock_gateway_from_env() -> PaymentGateway | None:
    mode = _get_env_or_setting("VIRA_MOCK_GATEWAY_MODE").lower()
    if mode in {"success", "failure", "unknown", "pending", "exception"}:
        return MockPaymentGateway(outcome=mode)  # type: ignore[arg-type]
    return None


def _resolve_mock_email_from_env() -> NotificationProvider | None:
    mode = _get_env_or_setting("VIRA_MOCK_EMAIL_MODE").lower()
    if mode in {"success", "failure", "unknown", "exception"}:
        return MockEmailNotificationProvider(outcome=mode)  # type: ignore[arg-type]
    return None


def _resolve_payment_gateway_from_settings(
    *,
    app_env: str,
    explicit_gateway: PaymentGateway | None = None,
    enforce_production: bool = True,
) -> PaymentGateway | None:
    is_prod = app_env == "production"
    allow_localhost = is_dev_or_test_env(app_env)
    provider = (_get_env_or_setting("PAYMENT_GATEWAY_PROVIDER") or "mock").lower()
    mock_mode = _get_env_or_setting("VIRA_MOCK_GATEWAY_MODE")

    if is_prod and enforce_production:
        if mock_mode:
            raise ValueError("VIRA_MOCK_GATEWAY_MODE must not be set when APP_ENV='production'")
        if explicit_gateway is not None and isinstance(explicit_gateway, MockPaymentGateway):
            raise ValueError(
                "MockPaymentGateway cannot be configured as default_gateway when APP_ENV='production'"
            )
        if explicit_gateway is None and provider not in {"http", "razorpay"}:
            raise ValueError(
                "PAYMENT_GATEWAY_PROVIDER must be explicitly set to 'http' or 'razorpay' when APP_ENV='production' "
                "(mock payment gateways are prohibited in production)."
            )

    if explicit_gateway is not None:
        return explicit_gateway

    if provider == "http":
        raw_timeout = _get_env_or_setting("PAYMENT_GATEWAY_TIMEOUT_SECONDS")
        timeout_val = float(raw_timeout) if raw_timeout else float(settings.PAYMENT_GATEWAY_TIMEOUT_SECONDS)
        cfg = PaymentGatewayConfig(
            base_url=_get_env_or_setting("PAYMENT_GATEWAY_BASE_URL"),
            api_key=_get_env_or_setting("PAYMENT_GATEWAY_API_KEY"),
            timeout_seconds=timeout_val,
            allow_localhost_http=allow_localhost,
        )
        return HTTPPaymentGateway(cfg)
    if provider == "razorpay":
        raw_timeout = _get_env_or_setting("RAZORPAY_TIMEOUT_SECONDS")
        timeout_val = float(raw_timeout) if raw_timeout else float(settings.RAZORPAY_TIMEOUT_SECONDS)
        raw_retries = _get_env_or_setting("RAZORPAY_MAX_RETRIES")
        max_retries = int(raw_retries) if raw_retries else int(settings.RAZORPAY_MAX_RETRIES)
        raw_test_mode = _get_env_or_setting("RAZORPAY_TEST_MODE")
        test_mode = (
            raw_test_mode.strip().lower() in {"1", "true", "yes", "on"}
            if raw_test_mode is not None
            else bool(settings.RAZORPAY_TEST_MODE)
        )
        if allow_localhost and not test_mode:
            raise ValueError("RAZORPAY_TEST_MODE cannot be disabled in non-production environments")
        rzp_cfg = RazorpayConfig(
            key_id=_get_env_or_setting("RAZORPAY_KEY_ID") or "",
            key_secret=_get_env_or_setting("RAZORPAY_KEY_SECRET") or "",
            base_url=_get_env_or_setting("RAZORPAY_BASE_URL") or settings.RAZORPAY_BASE_URL,
            test_mode=test_mode,
            currency=_get_env_or_setting("RAZORPAY_CURRENCY") or settings.RAZORPAY_CURRENCY,
            timeout_seconds=timeout_val,
            max_retries=max_retries,
            allow_localhost_http=allow_localhost,
        )
        return RazorpayPaymentGateway(rzp_cfg)
    if provider == "mock":
        return _resolve_mock_gateway_from_env()
    raise ValueError(
        f"Unsupported PAYMENT_GATEWAY_PROVIDER '{provider}'; use 'mock', 'http', or 'razorpay'"
    )


def _resolve_email_provider_from_settings(
    *,
    app_env: str,
    explicit_provider: NotificationProvider | None = None,
    enforce_production: bool = True,
) -> NotificationProvider | None:
    is_prod = app_env == "production"
    allow_localhost = is_dev_or_test_env(app_env)
    provider = (_get_env_or_setting("EMAIL_PROVIDER") or "mock").lower()
    mock_mode = _get_env_or_setting("VIRA_MOCK_EMAIL_MODE")

    if is_prod and enforce_production:
        if mock_mode:
            raise ValueError("VIRA_MOCK_EMAIL_MODE must not be set when APP_ENV='production'")
        if explicit_provider is not None and isinstance(explicit_provider, MockEmailNotificationProvider):
            raise ValueError(
                "MockEmailNotificationProvider cannot be configured as default_email_provider when APP_ENV='production'"
            )
        if explicit_provider is None and provider != "http":
            raise ValueError(
                "EMAIL_PROVIDER must be explicitly set to 'http' when APP_ENV='production' "
                "(mock email providers are prohibited in production)."
            )

    if explicit_provider is not None:
        return explicit_provider

    if provider == "http":
        raw_timeout = _get_env_or_setting("EMAIL_PROVIDER_TIMEOUT_SECONDS")
        raw_retries = _get_env_or_setting("EMAIL_PROVIDER_MAX_RETRIES")
        cfg = EmailProviderConfig(
            base_url=_get_env_or_setting("EMAIL_PROVIDER_BASE_URL"),
            api_key=_get_env_or_setting("EMAIL_PROVIDER_API_KEY"),
            from_address=_get_env_or_setting("EMAIL_FROM_ADDRESS"),
            timeout_seconds=float(raw_timeout) if raw_timeout else float(settings.EMAIL_PROVIDER_TIMEOUT_SECONDS),
            max_retries=int(raw_retries) if raw_retries else int(settings.EMAIL_PROVIDER_MAX_RETRIES),
            allow_localhost_http=allow_localhost,
        )
        return HTTPEmailNotificationProvider(cfg)
    if provider == "mock":
        return _resolve_mock_email_from_env()
    raise ValueError(f"Unsupported EMAIL_PROVIDER '{provider}'; use 'mock' or 'http'")


def _resolve_default_embedding_provider() -> Any | None:
    selected = (_get_env_or_setting("RAG_EMBEDDING_PROVIDER") or "mock").lower()
    if selected not in {"mock", "huggingface"}:
        raise ValueError(
            f"Unsupported RAG_EMBEDDING_PROVIDER '{selected}'. Supported providers: mock, huggingface"
        )
    raw_dim = _get_env_or_setting("RAG_EMBEDDING_DIMENSION")
    if raw_dim:
        try:
            configured_dim = int(raw_dim)
        except ValueError as exc:
            raise ValueError(
                f"RAG_EMBEDDING_DIMENSION must be a positive integer, got '{raw_dim}'"
            ) from exc
    else:
        configured_dim = settings.RAG_EMBEDDING_DIMENSION
    if configured_dim <= 0:
        raise ValueError(
            f"RAG_EMBEDDING_DIMENSION must be a positive integer, got {configured_dim}"
        )
    provider = create_embedding_provider(
        provider_name=selected,
        model_name=_get_env_or_setting("RAG_EMBEDDING_MODEL") or settings.RAG_EMBEDDING_MODEL,
        dimension=configured_dim if selected == "mock" else None,
        local_model_path=_get_env_or_setting("RAG_LOCAL_MODEL_PATH") or settings.RAG_LOCAL_MODEL_PATH,
        cache_dir=_get_env_or_setting("RAG_HF_CACHE_DIR") or settings.RAG_HF_CACHE_DIR,
    )
    if selected == "huggingface" and provider.dimension != configured_dim:
        raise ValueError(
            f"RAG_EMBEDDING_DIMENSION ({configured_dim}) does not match loaded Hugging Face "
            f"model dimension ({provider.dimension})"
        )
    return provider


def _resolve_llm_client_from_settings(
    *,
    explicit_llm_client: AgentLLM | None = None,
    validate_credentials: bool = True,
) -> AgentLLM:
    """Resolve the runtime AgentLLM client from centralized settings without exposing secrets."""
    if explicit_llm_client is not None:
        return explicit_llm_client

    env_provider = os.getenv("LLM_PROVIDER")
    if env_provider is not None:
        selected = env_provider.strip().lower()
        if not selected:
            raise ValueError(
                "LLM_PROVIDER must not be empty; supported providers: mock, groq"
            )
    else:
        selected = (settings.LLM_PROVIDER or "mock").strip().lower()
    if selected == "mock":
        return create_llm_client(provider="mock")

    if selected == "groq":
        # Check explicit environment override first so blank env vars cannot fall back to stale settings.
        env_key = os.getenv("GROQ_API_KEY")
        raw_api_key = env_key.strip() if env_key is not None else settings.GROQ_API_KEY
        if validate_credentials and is_placeholder_secret(raw_api_key):
            raise ValueError(
                "GROQ_API_KEY must be configured with a non-placeholder API key when LLM_PROVIDER='groq'."
            )

        env_model = os.getenv("LLM_MODEL_NAME")
        raw_model = env_model.strip() if env_model is not None else settings.LLM_MODEL_NAME
        if not raw_model or any(ch.isspace() for ch in raw_model):
            raise ValueError(
                "LLM_MODEL_NAME must be a non-empty identifier without spaces when LLM_PROVIDER='groq'."
            )

        raw_timeout = _get_env_or_setting("LLM_TIMEOUT_SECONDS")
        try:
            timeout_val = (
                float(raw_timeout)
                if raw_timeout
                else float(settings.LLM_TIMEOUT_SECONDS)
            )
        except ValueError as exc:
            raise ValueError("LLM_TIMEOUT_SECONDS must be a valid number.") from exc

        raw_retries = _get_env_or_setting("LLM_MAX_RETRIES")
        try:
            retries_val = (
                int(raw_retries)
                if raw_retries
                else int(settings.LLM_MAX_RETRIES)
            )
        except ValueError as exc:
            raise ValueError("LLM_MAX_RETRIES must be a valid integer.") from exc

        return create_llm_client(
            provider="groq",
            model_name=raw_model,
            timeout=timeout_val,
            max_retries=retries_val,
            api_key=raw_api_key if raw_api_key else None,
        )

    return create_llm_client(provider=selected)


def _ensure_policy_collection_indexed(
    *,
    persist_directory: str,
    collection_name: str,
    embedding_provider: Any,
    session_factory: Callable[[], Session] | None = None,
) -> None:
    """Idempotently populate the ChromaDB policy collection at startup (multi-worker safe)."""
    lock_conn = None
    lock_acquired = False
    lock_key = struct.unpack(
        ">q", hashlib.sha256(f"vira-chroma:{collection_name}".encode("utf-8")).digest()[:8]
    )[0]
    try:
        if session_factory is not None:
            bind = None
            lock_db = None
            try:
                lock_db = session_factory()
                bind = lock_db.get_bind()
            except Exception:
                bind = None
            finally:
                if lock_db is not None:
                    lock_db.close()

            if (
                bind is not None
                and getattr(getattr(bind, "dialect", None), "name", "") == "postgresql"
                and hasattr(bind, "connect")
            ):
                try:
                    lock_conn = bind.connect().execution_options(isolation_level="AUTOCOMMIT")
                    lock_conn.execute(
                        text("SELECT pg_advisory_lock(:lock_key)"), {"lock_key": lock_key}
                    )
                    lock_acquired = True
                except Exception:
                    if lock_conn is not None:
                        lock_conn.close()
                        lock_conn = None

        stats = get_policy_collection_stats(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_provider=embedding_provider,
        )
        if stats.total_chunks > 0:
            return
        if not DEFAULT_POLICIES_DIR.exists():
            logger.warning("Default policies directory not found; skipping startup indexing.")
            return
        docs = load_policy_documents(DEFAULT_POLICIES_DIR)
        chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
        index_policy_chunks(
            chunks,
            embedding_provider=embedding_provider,
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
        logger.info("Indexed %s refund policy chunks into ChromaDB collection '%s'.", len(chunks), collection_name)
    except Exception as exc:
        logger.warning("Startup policy indexing skipped/failed: %s", type(exc).__name__)
    finally:
        if lock_conn is not None:
            if lock_acquired:
                try:
                    lock_conn.execute(
                        text("SELECT pg_advisory_unlock(:lock_key)"), {"lock_key": lock_key}
                    )
                except Exception:
                    pass
            lock_conn.close()


def _get_effective_secret_or_setting(name: str) -> str:
    """Read raw env override first (preserving intentional blanks) before falling back to Settings."""
    env_val = os.getenv(name)
    if env_val is not None:
        return env_val.strip()
    setting_val = getattr(settings, name, None)
    return str(setting_val).strip() if setting_val is not None else ""


def _parse_csv_setting(name: str, explicit: Sequence[str] | None = None) -> list[str]:
    if explicit is not None:
        return [str(item).strip() for item in explicit if str(item).strip()]
    raw = _get_env_or_setting(name)
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_bool_env_or_setting(name: str, explicit: bool | None = None) -> bool | None:
    if explicit is not None:
        return bool(explicit)
    raw = _get_env_or_setting(name).lower()
    if not raw:
        return None
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean setting value for {name}")


def _resolve_oidc_authenticator_from_env(*, app_env: str) -> OIDCJWTAuthenticator:
    allow_localhost_http = is_dev_or_test_env(app_env)
    issuer, audience = validate_oidc_issuer_and_audience(
        _get_env_or_setting("OIDC_ISSUER"),
        _get_env_or_setting("OIDC_AUDIENCE"),
        allow_localhost_http=allow_localhost_http,
    )
    jwks_url = validate_oidc_jwks_url(
        _get_env_or_setting("OIDC_JWKS_URL"),
        allow_localhost_http=allow_localhost_http,
    )

    raw_role_map = _get_env_or_setting("OIDC_ROLE_MAP_JSON")
    if not raw_role_map:
        raise ValueError("OIDC_ROLE_MAP_JSON is mandatory when AUTH_MODE='oidc'")
    parsed_role_map = json.loads(raw_role_map)
    if not isinstance(parsed_role_map, dict) or not parsed_role_map:
        raise ValueError("OIDC_ROLE_MAP_JSON must be a non-empty JSON object")

    raw_env_algs = os.getenv("OIDC_ALGORITHMS")
    algs_input = (
        raw_env_algs
        if raw_env_algs is not None
        else settings.OIDC_ALGORITHMS
    )
    algs = parse_and_validate_oidc_algorithms(algs_input)

    raw_timeout = os.getenv("OIDC_JWKS_TIMEOUT_SECONDS")
    raw_ttl = os.getenv("OIDC_JWKS_CACHE_TTL_SECONDS")
    raw_skew = os.getenv("OIDC_CLOCK_SKEW_SECONDS")
    timeout_s, ttl_s, skew_s = validate_oidc_timeouts_and_skew(
        timeout_seconds=(
            float(raw_timeout)
            if raw_timeout is not None and raw_timeout.strip()
            else (
                settings.OIDC_JWKS_TIMEOUT_SECONDS
                if raw_timeout is None
                else 0.0
            )
        ),
        cache_ttl_seconds=(
            int(raw_ttl)
            if raw_ttl is not None and raw_ttl.strip()
            else (settings.OIDC_JWKS_CACHE_TTL_SECONDS if raw_ttl is None else 0)
        ),
        clock_skew_seconds=(
            int(raw_skew)
            if raw_skew is not None and raw_skew.strip()
            else (settings.OIDC_CLOCK_SKEW_SECONDS if raw_skew is None else -1)
        ),
    )

    jwks_provider = JWKSProvider(
        jwks_url=jwks_url,
        cache_ttl_seconds=ttl_s,
        timeout_seconds=timeout_s,
        allow_localhost_http=allow_localhost_http,
    )
    claims_mapping = OIDCClaimsMapping(
        role_claim=_get_env_or_setting("OIDC_ROLE_CLAIM") or settings.OIDC_ROLE_CLAIM,
        customer_id_claim=(
            _get_env_or_setting("OIDC_CUSTOMER_ID_CLAIM") or settings.OIDC_CUSTOMER_ID_CLAIM
        ),
        reviewer_id_claim=(
            _get_env_or_setting("OIDC_REVIEWER_ID_CLAIM") or settings.OIDC_REVIEWER_ID_CLAIM
        ),
        email_claim=_get_env_or_setting("OIDC_EMAIL_CLAIM") or settings.OIDC_EMAIL_CLAIM,
        email_verified_claim=(
            _get_env_or_setting("OIDC_EMAIL_VERIFIED_CLAIM")
            or settings.OIDC_EMAIL_VERIFIED_CLAIM
        ),
        name_claim=_get_env_or_setting("OIDC_NAME_CLAIM") or settings.OIDC_NAME_CLAIM,
        role_map=parsed_role_map,
    )
    jit_setting = _parse_bool_env_or_setting("OIDC_JIT_CUSTOMER_ONBOARDING")
    allow_jit = settings.OIDC_JIT_CUSTOMER_ONBOARDING if jit_setting is None else jit_setting
    return OIDCJWTAuthenticator(
        issuer=issuer,
        audience=audience,
        jwks_provider=jwks_provider,
        allowed_algorithms=algs,
        claims_mapping=claims_mapping,
        clock_skew_seconds=skew_s,
        allow_localhost_http=allow_localhost_http,
        allow_jit_customer_onboarding=allow_jit,
    )


def _resolve_worker_authenticator(
    *,
    auth_mode: str,
    app_env: str,
    explicit_authenticator: Any | None,
) -> Any | None:
    if explicit_authenticator is not None:
        return explicit_authenticator
    if app_env == "production" and auth_mode != "oidc":
        raise ValueError(
            "Production mode requires AUTH_MODE='oidc'; DevTokenAuthenticator is strictly disabled."
        )
    if auth_mode == "oidc":
        return _resolve_oidc_authenticator_from_env(app_env=app_env)
    return _resolve_dev_authenticator_from_env()


def create_app(
    *,
    session_factory: Callable[[], Session] | None = None,
    workflow: Any | None = None,
    persist_directory: str | None = None,
    collection_name: str | None = None,
    embedding_provider: Any | None = None,
    llm_client: AgentLLM | None = None,
    min_similarity: float | None = None,
    auto_index_policies: bool = True,
    authenticator: Any | None = None,
    auth_mode: Literal["dev", "oidc"] | None = None,
    app_env: str | None = None,
    webhook_secret: str | None = None,
    webhook_secrets: Sequence[str] | None = None,
    razorpay_webhook_secret: str | None = None,
    webhook_replay_window_seconds: int | None = None,
    webhook_require_timestamp: bool | None = None,
    cors_allowed_origins: Sequence[str] | None = None,
    trusted_hosts: Sequence[str] | None = None,
    trusted_proxy_ips: Sequence[str] | str | None = None,
    require_https_proxy: bool | None = None,
    max_request_body_bytes: int | None = None,
    max_evidence_file_bytes: int | None = None,
    max_evidence_files_per_refund: int | None = None,
    expose_api_docs: bool | None = None,
    rate_limiter: RateLimiterProtocol | None = None,
    rate_limit_enabled: bool | None = None,
    rate_limit_requests_per_minute: int | None = None,
    rate_limit_backend: Literal["memory", "postgres"] | None = None,
    reviewer_authorizer: ReviewerAuthorizer | None = None,
    finance_authorizer: ReviewerAuthorizer | None = None,
    ops_authorizer: ReviewerAuthorizer | None = None,
    metrics_token: str | None = None,
    default_gateway: PaymentGateway | None = None,
    default_email_provider: NotificationProvider | None = None,
    thread_store: WorkflowThreadStoreProtocol | None = None,
    checkpointer: Any | None = None,
    checkpointer_backend: Literal["postgres", "memory"] | None = None,
    postgres_conninfo: str | None = None,
    db_health_check_fn: Callable[..., bool] | None = None,
    chroma_health_check_fn: Callable[[], Any] | None = None,
    verify_schema_on_startup: bool | None = None,
    demo_mode: bool | None = None,
) -> FastAPI:
    """Create and configure the RefundFlow AI FastAPI application.

    By default (`WORKFLOW_CHECKPOINTER_BACKEND="postgres"`), application startup
    initializes a durable PostgreSQL `PostgresSaver` checkpointer and
    `PostgresWorkflowThreadStore`. Pass `workflow=...` or
    `checkpointer_backend="memory"` for isolated in-memory unit tests.
    """
    resolved_session_factory = session_factory or SessionLocal
    resolved_app_env = (app_env or _get_env_or_setting("APP_ENV") or "development").strip().lower()
    resolved_auth_mode = (auth_mode or _get_env_or_setting("AUTH_MODE") or "dev").strip().lower()
    if resolved_auth_mode not in {"dev", "oidc"}:
        raise ValueError(
            f"Unsupported AUTH_MODE '{resolved_auth_mode}'; use 'dev' or 'oidc'"
        )

    resolved_cors_origins = _parse_csv_setting("CORS_ALLOWED_ORIGINS", cors_allowed_origins)
    if "*" in resolved_cors_origins:
        raise ValueError("Wildcard '*' CORS_ALLOWED_ORIGINS is prohibited")

    resolved_trusted_hosts = _parse_csv_setting("TRUSTED_HOSTS", trusted_hosts)
    if (resolved_app_env == "production" or resolved_auth_mode == "oidc") and "*" in resolved_trusted_hosts:
        raise ValueError("Wildcard '*' TRUSTED_HOSTS is prohibited in production/OIDC mode")
    if resolved_app_env == "production" and not resolved_trusted_hosts and authenticator is None:
        raise ValueError("TRUSTED_HOSTS must be configured when APP_ENV='production'")

    resolved_trusted_proxy_networks = parse_trusted_proxy_networks(
        trusted_proxy_ips
        if trusted_proxy_ips is not None
        else (_get_env_or_setting("TRUSTED_PROXY_IPS") or settings.TRUSTED_PROXY_IPS)
    )
    explicit_https_proxy = _parse_bool_env_or_setting(
        "REQUIRE_HTTPS_PROXY", require_https_proxy
    )
    resolved_require_https_proxy = bool(
        explicit_https_proxy if explicit_https_proxy is not None else settings.REQUIRE_HTTPS_PROXY
    )
    resolved_max_body_bytes = int(
        max_request_body_bytes
        if max_request_body_bytes is not None
        else (_get_env_or_setting("MAX_REQUEST_BODY_BYTES") or settings.MAX_REQUEST_BODY_BYTES)
    )
    if resolved_max_body_bytes < 1024 or resolved_max_body_bytes > 52_428_800:
        raise ValueError("MAX_REQUEST_BODY_BYTES must be between 1024 and 52428800 bytes")

    resolved_max_evidence_file_bytes = int(
        max_evidence_file_bytes
        if max_evidence_file_bytes is not None
        else (_get_env_or_setting("MAX_EVIDENCE_FILE_BYTES") or settings.MAX_EVIDENCE_FILE_BYTES)
    )
    if resolved_max_evidence_file_bytes < 1 or resolved_max_evidence_file_bytes > 5_242_880:
        raise ValueError("MAX_EVIDENCE_FILE_BYTES must be between 1 and 5242880 bytes")

    resolved_max_evidence_files_per_refund = int(
        max_evidence_files_per_refund
        if max_evidence_files_per_refund is not None
        else (
            _get_env_or_setting("MAX_EVIDENCE_FILES_PER_REFUND")
            or settings.MAX_EVIDENCE_FILES_PER_REFUND
        )
    )
    if resolved_max_evidence_files_per_refund < 1 or resolved_max_evidence_files_per_refund > 5:
        raise ValueError("MAX_EVIDENCE_FILES_PER_REFUND must be between 1 and 5")

    explicit_docs = _parse_bool_env_or_setting("EXPOSE_API_DOCS", expose_api_docs)
    if resolved_app_env == "production" and explicit_docs is True:
        raise ValueError("EXPOSE_API_DOCS must not be true when APP_ENV='production'")
    resolved_expose_docs = (
        explicit_docs
        if explicit_docs is not None
        else not (resolved_app_env == "production" or resolved_auth_mode == "oidc")
    )

    explicit_demo = _parse_bool_env_or_setting("DEMO_MODE", demo_mode)
    resolved_demo_mode = bool(
        explicit_demo if explicit_demo is not None else settings.DEMO_MODE
    )
    if resolved_demo_mode:
        if resolved_app_env == "production":
            raise ValueError("DEMO_MODE must be false when APP_ENV='production'")
        effective_gw = (_get_env_or_setting("PAYMENT_GATEWAY_PROVIDER") or "mock").strip().lower()
        if effective_gw != "mock":
            raise ValueError("DEMO_MODE=true requires PAYMENT_GATEWAY_PROVIDER='mock'")
        if default_gateway is not None and not isinstance(default_gateway, MockPaymentGateway):
            raise ValueError("DEMO_MODE=true requires MockPaymentGateway")

    env_cp_backend = os.getenv("WORKFLOW_CHECKPOINTER_BACKEND")
    resolved_backend = (
        checkpointer_backend
        if checkpointer_backend is not None
        else (
            "memory"
            if (workflow is not None or checkpointer is not None)
            else (
                env_cp_backend
                if env_cp_backend is not None
                else settings.WORKFLOW_CHECKPOINTER_BACKEND
            )
        )
    ).strip().lower()
    if resolved_backend not in {"postgres", "memory"}:
        raise ValueError(
            f"Unsupported WORKFLOW_CHECKPOINTER_BACKEND '{resolved_backend}'; use 'postgres' or 'memory'"
        )
    resolved_verify_schema = (
        verify_schema_on_startup
        if verify_schema_on_startup is not None
        else (resolved_backend == "postgres" and workflow is None and db_health_check_fn is None)
    )

    resolved_persist_dir = persist_directory or settings.CHROMA_PERSIST_DIRECTORY
    resolved_collection = collection_name or settings.CHROMA_POLICY_COLLECTION
    resolved_embedding = (
        embedding_provider
        if embedding_provider is not None
        else _resolve_default_embedding_provider()
    )
    resolved_webhook_secret = (
        webhook_secret
        if webhook_secret is not None
        else (_get_effective_secret_or_setting("VIRA_WEBHOOK_SECRET") or None)
    )
    resolved_webhook_secrets = (
        [str(item).strip() for item in webhook_secrets if str(item).strip()]
        if webhook_secrets is not None
        else [
            item.strip()
            for item in _get_effective_secret_or_setting("VIRA_WEBHOOK_SECRETS").split(",")
            if item.strip()
        ]
    )
    resolved_razorpay_webhook_secret = (
        razorpay_webhook_secret
        if razorpay_webhook_secret is not None
        else (_get_effective_secret_or_setting("RAZORPAY_WEBHOOK_SECRET") or None)
    )
    resolved_webhook_window = int(
        webhook_replay_window_seconds
        if webhook_replay_window_seconds is not None
        else (
            _get_env_or_setting("WEBHOOK_REPLAY_WINDOW_SECONDS")
            or settings.WEBHOOK_REPLAY_WINDOW_SECONDS
        )
    )
    explicit_req_ts = _parse_bool_env_or_setting(
        "WEBHOOK_REQUIRE_TIMESTAMP", webhook_require_timestamp
    )
    resolved_webhook_require_ts = bool(
        explicit_req_ts if explicit_req_ts is not None else settings.WEBHOOK_REQUIRE_TIMESTAMP
    )
    resolved_authenticator = _resolve_worker_authenticator(
        auth_mode=resolved_auth_mode,
        app_env=resolved_app_env,
        explicit_authenticator=authenticator,
    )
    explicit_rl_enabled = _parse_bool_env_or_setting("RATE_LIMIT_ENABLED", rate_limit_enabled)
    resolved_rl_enabled = bool(
        explicit_rl_enabled if explicit_rl_enabled is not None else settings.RATE_LIMIT_ENABLED
    )
    env_rl_limit = os.getenv("RATE_LIMIT_REQUESTS_PER_MINUTE")
    raw_rl_limit = (
        rate_limit_requests_per_minute
        if rate_limit_requests_per_minute is not None
        else (
            env_rl_limit.strip()
            if env_rl_limit is not None
            else settings.RATE_LIMIT_REQUESTS_PER_MINUTE
        )
    )
    try:
        resolved_rl_limit = int(raw_rl_limit)
    except (TypeError, ValueError) as exc:
        raise ValueError("RATE_LIMIT_REQUESTS_PER_MINUTE must be a positive integer") from exc
    if resolved_rl_limit <= 0:
        raise ValueError("RATE_LIMIT_REQUESTS_PER_MINUTE must be > 0")
    resolved_rl_backend = (
        rate_limit_backend
        or _get_env_or_setting("RATE_LIMIT_BACKEND")
        or settings.RATE_LIMIT_BACKEND
    ).strip().lower()
    if resolved_rl_backend not in {"memory", "postgres"}:
        raise ValueError(
            f"Unsupported RATE_LIMIT_BACKEND '{resolved_rl_backend}'; use 'memory' or 'postgres'"
        )
    if (
        resolved_app_env == "production"
        and resolved_rl_enabled
        and rate_limiter is None
        and resolved_rl_backend != "postgres"
    ):
        raise ValueError(
            "RATE_LIMIT_BACKEND must be 'postgres' when rate limiting is enabled in production"
        )
    resolved_rate_limiter: RateLimiterProtocol | None = rate_limiter
    if resolved_rate_limiter is None and resolved_rl_enabled:
        if resolved_rl_backend == "postgres":
            resolved_rate_limiter = PostgresRateLimiter(
                session_factory=resolved_session_factory,
                limit_per_minute=resolved_rl_limit,
            )
        else:
            resolved_rate_limiter = InMemoryRateLimiter(limit_per_minute=resolved_rl_limit)

    resolved_reviewer_authorizer = (
        reviewer_authorizer
        if reviewer_authorizer is not None
        else _resolve_authorizer_from_env("VIRA_AUTHORIZED_REVIEWERS")
    )
    resolved_finance_authorizer = (
        finance_authorizer
        if finance_authorizer is not None
        else _resolve_authorizer_from_env("VIRA_AUTHORIZED_FINANCE_REVIEWERS")
    )
    resolved_ops_authorizer = (
        ops_authorizer
        if ops_authorizer is not None
        else _resolve_authorizer_from_env("VIRA_AUTHORIZED_OPS_USERS")
    )
    resolved_metrics_token = (
        metrics_token
        if metrics_token is not None
        else (_get_env_or_setting("VIRA_METRICS_TOKEN") or None)
    )
    resolved_gateway = _resolve_payment_gateway_from_settings(
        app_env=resolved_app_env,
        explicit_gateway=default_gateway,
        enforce_production=(workflow is None),
    )
    resolved_email_provider = _resolve_email_provider_from_settings(
        app_env=resolved_app_env,
        explicit_provider=default_email_provider,
        enforce_production=(workflow is None),
    )
    resolved_llm_client = _resolve_llm_client_from_settings(
        explicit_llm_client=llm_client,
        validate_credentials=(workflow is None),
    )

    explicit_debug = _parse_bool_env_or_setting("DEBUG")
    resolved_debug = bool(explicit_debug if explicit_debug is not None else settings.DEBUG)

    if resolved_app_env == "production" and workflow is None:
        explicit_ls_tracing = _parse_bool_env_or_setting("LANGSMITH_TRACING")
        resolved_ls_tracing = bool(
            explicit_ls_tracing if explicit_ls_tracing is not None else settings.LANGSMITH_TRACING
        )
        prod_updates: dict[str, Any] = {
            "APP_ENV": "production",
            "DEBUG": resolved_debug,
            "AUTH_MODE": resolved_auth_mode,
            "WORKFLOW_CHECKPOINTER_BACKEND": resolved_backend,
            "RATE_LIMIT_ENABLED": resolved_rl_enabled,
            "RATE_LIMIT_BACKEND": resolved_rl_backend,
            "RATE_LIMIT_REQUESTS_PER_MINUTE": resolved_rl_limit,
            "POSTGRES_PASSWORD": _get_effective_secret_or_setting("POSTGRES_PASSWORD"),
            "TRUSTED_HOSTS": ",".join(resolved_trusted_hosts),
            "CORS_ALLOWED_ORIGINS": ",".join(resolved_cors_origins),
            "EXPOSE_API_DOCS": explicit_docs,
            "VIRA_WEBHOOK_SECRET": resolved_webhook_secret,
            "VIRA_WEBHOOK_SECRETS": ",".join(resolved_webhook_secrets),
            "WEBHOOK_REQUIRE_TIMESTAMP": resolved_webhook_require_ts,
            "REQUIRE_HTTPS_PROXY": resolved_require_https_proxy,
            "VIRA_MOCK_GATEWAY_MODE": _get_effective_secret_or_setting("VIRA_MOCK_GATEWAY_MODE") or None,
            "VIRA_MOCK_EMAIL_MODE": _get_effective_secret_or_setting("VIRA_MOCK_EMAIL_MODE") or None,
            "LANGSMITH_TRACING": resolved_ls_tracing,
            "LANGSMITH_API_KEY": _get_effective_secret_or_setting("LANGSMITH_API_KEY"),
            "LLM_PROVIDER": (
                resolved_llm_client.provider_name
                if resolved_llm_client is not None
                else (_get_env_or_setting("LLM_PROVIDER") or settings.LLM_PROVIDER)
            ),
        }
        if isinstance(resolved_gateway, HTTPPaymentGateway):
            prod_updates.update(
                {
                    "PAYMENT_GATEWAY_PROVIDER": "http",
                    "PAYMENT_GATEWAY_BASE_URL": resolved_gateway.config.base_url,
                    "PAYMENT_GATEWAY_API_KEY": resolved_gateway.config.api_key,
                }
            )
        elif isinstance(resolved_gateway, RazorpayPaymentGateway):
            prod_updates.update(
                {
                    "PAYMENT_GATEWAY_PROVIDER": "razorpay",
                    "RAZORPAY_BASE_URL": resolved_gateway.config.base_url,
                    "RAZORPAY_KEY_ID": resolved_gateway.config.key_id,
                    "RAZORPAY_KEY_SECRET": resolved_gateway.config.key_secret,
                    "RAZORPAY_TEST_MODE": resolved_gateway.config.test_mode,
                    "RAZORPAY_CURRENCY": resolved_gateway.config.currency,
                    "RAZORPAY_WEBHOOK_SECRET": resolved_razorpay_webhook_secret,
                }
            )
        elif resolved_razorpay_webhook_secret is not None:
            prod_updates["RAZORPAY_WEBHOOK_SECRET"] = resolved_razorpay_webhook_secret
        if isinstance(resolved_email_provider, HTTPEmailNotificationProvider):
            prod_updates.update(
                {
                    "EMAIL_PROVIDER": "http",
                    "EMAIL_PROVIDER_BASE_URL": resolved_email_provider.config.base_url,
                    "EMAIL_PROVIDER_API_KEY": resolved_email_provider.config.api_key,
                    "EMAIL_FROM_ADDRESS": resolved_email_provider.config.from_address,
                }
            )
        if isinstance(resolved_llm_client, GroqLLMClient):
            prod_updates["GROQ_API_KEY"] = (
                resolved_llm_client._explicit_api_key
                if resolved_llm_client._explicit_api_key is not None
                else _get_effective_secret_or_setting("GROQ_API_KEY")
            )
        validate_production_deployment_settings(settings.model_copy(update=prod_updates))

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        configure_logging(
            log_format=_get_env_or_setting("LOG_FORMAT") or settings.LOG_FORMAT,
            log_level=_get_env_or_setting("LOG_LEVEL") or settings.LOG_LEVEL,
            environment=resolved_app_env,
        )
        # Reconstruct worker-local trusted runtime dependencies per worker startup when not overridden.
        worker_webhook_secret = (
            webhook_secret
            if webhook_secret is not None
            else (_get_env_or_setting("VIRA_WEBHOOK_SECRET") or resolved_webhook_secret)
        )
        worker_webhook_secrets = (
            _parse_csv_setting("VIRA_WEBHOOK_SECRETS", webhook_secrets)
            or resolved_webhook_secrets
        )
        worker_razorpay_webhook_secret = (
            razorpay_webhook_secret
            if razorpay_webhook_secret is not None
            else (_get_effective_secret_or_setting("RAZORPAY_WEBHOOK_SECRET") or resolved_razorpay_webhook_secret)
        )
        worker_authenticator = _resolve_worker_authenticator(
            auth_mode=resolved_auth_mode,
            app_env=resolved_app_env,
            explicit_authenticator=authenticator,
        )
        worker_reviewer_auth = (
            reviewer_authorizer
            if reviewer_authorizer is not None
            else (_resolve_authorizer_from_env("VIRA_AUTHORIZED_REVIEWERS") or resolved_reviewer_authorizer)
        )
        worker_finance_auth = (
            finance_authorizer
            if finance_authorizer is not None
            else (_resolve_authorizer_from_env("VIRA_AUTHORIZED_FINANCE_REVIEWERS") or resolved_finance_authorizer)
        )
        worker_ops_auth = (
            ops_authorizer
            if ops_authorizer is not None
            else (_resolve_authorizer_from_env("VIRA_AUTHORIZED_OPS_USERS") or resolved_ops_authorizer)
        )
        worker_metrics_token = (
            metrics_token
            if metrics_token is not None
            else (_get_env_or_setting("VIRA_METRICS_TOKEN") or resolved_metrics_token)
        )
        worker_gateway = _resolve_payment_gateway_from_settings(
            app_env=resolved_app_env,
            explicit_gateway=default_gateway,
            enforce_production=(workflow is None),
        ) or resolved_gateway
        worker_email = _resolve_email_provider_from_settings(
            app_env=resolved_app_env,
            explicit_provider=default_email_provider,
            enforce_production=(workflow is None),
        ) or resolved_email_provider

        fastapi_app.state.session_factory = resolved_session_factory
        fastapi_app.state.auth_mode = resolved_auth_mode
        fastapi_app.state.app_env = resolved_app_env
        fastapi_app.state.demo_mode = resolved_demo_mode
        fastapi_app.state.authenticator = worker_authenticator
        fastapi_app.state.webhook_secret = worker_webhook_secret
        fastapi_app.state.webhook_secrets = worker_webhook_secrets
        fastapi_app.state.razorpay_webhook_secret = worker_razorpay_webhook_secret
        fastapi_app.state.webhook_replay_window_seconds = resolved_webhook_window
        fastapi_app.state.webhook_require_timestamp = resolved_webhook_require_ts
        fastapi_app.state.trusted_proxy_networks = resolved_trusted_proxy_networks
        fastapi_app.state.require_https_proxy = resolved_require_https_proxy
        fastapi_app.state.max_request_body_bytes = resolved_max_body_bytes
        fastapi_app.state.max_evidence_file_bytes = resolved_max_evidence_file_bytes
        fastapi_app.state.max_evidence_files_per_refund = resolved_max_evidence_files_per_refund
        fastapi_app.state.rate_limiter = resolved_rate_limiter
        fastapi_app.state.chroma_persist_directory = resolved_persist_dir
        fastapi_app.state.chroma_collection_name = resolved_collection
        fastapi_app.state.embedding_provider = resolved_embedding
        fastapi_app.state.llm_client = resolved_llm_client
        fastapi_app.state.email_provider = worker_email
        fastapi_app.state.default_gateway = worker_gateway
        fastapi_app.state.require_configured_gateway = workflow is None
        fastapi_app.state.reviewer_authorizer = worker_reviewer_auth
        fastapi_app.state.finance_authorizer = worker_finance_auth
        fastapi_app.state.ops_authorizer = worker_ops_auth
        fastapi_app.state.metrics_token = worker_metrics_token
        fastapi_app.state.db_health_check_fn = db_health_check_fn
        fastapi_app.state.chroma_health_check_fn = chroma_health_check_fn
        fastapi_app.state.checkpointer_manager = None

        checkpointer_manager: PostgresCheckpointerManager | None = None

        try:
            if resolved_verify_schema:
                verify_database_schema_compatibility(
                    resolved_session_factory,
                    require_alembic_head=True,
                )

            if thread_store is not None:
                fastapi_app.state.thread_store = thread_store
            elif resolved_backend == "postgres":
                fastapi_app.state.thread_store = PostgresWorkflowThreadStore(
                    session_factory=resolved_session_factory
                )
            else:
                fastapi_app.state.thread_store = WorkflowThreadStore()

            if workflow is not None:
                fastapi_app.state.workflow = workflow
            else:
                if auto_index_policies:
                    _ensure_policy_collection_indexed(
                        persist_directory=resolved_persist_dir,
                        collection_name=resolved_collection,
                        embedding_provider=resolved_embedding,
                        session_factory=(
                            resolved_session_factory if resolved_backend == "postgres" else None
                        ),
                    )

                if checkpointer is not None:
                    active_checkpointer = checkpointer
                elif resolved_backend == "postgres":
                    checkpointer_manager = PostgresCheckpointerManager(
                        conninfo=postgres_conninfo,
                    )
                    fastapi_app.state.checkpointer_manager = checkpointer_manager
                    active_checkpointer = checkpointer_manager.checkpointer
                else:
                    active_checkpointer = create_memory_checkpointer()

                wf_kwargs: dict[str, Any] = {
                    "session_factory": resolved_session_factory,
                    "persist_directory": resolved_persist_dir,
                    "collection_name": resolved_collection,
                    "embedding_provider": resolved_embedding,
                    "llm_client": resolved_llm_client,
                    "default_gateway": worker_gateway,
                    "default_authorizer": worker_reviewer_auth,
                    "default_email_provider": worker_email,
                    "checkpointer": active_checkpointer,
                }
                if min_similarity is not None:
                    wf_kwargs["min_similarity"] = min_similarity
                fastapi_app.state.workflow = build_refund_workflow(**wf_kwargs)

            if resolved_backend == "postgres":
                _ACTIVE_SHARED_OBS_APPS.add(id(fastapi_app))
                metrics_registry.configure_shared_store(resolved_session_factory)
                alert_manager.configure_shared_store(resolved_session_factory)
            elif not _ACTIVE_SHARED_OBS_APPS:
                metrics_registry.configure_shared_store(None)
                alert_manager.configure_shared_store(None)

            def _publish_pool_gauges(reg: Any) -> None:
                if getattr(fastapi_app.state, "workflow", None) is None:
                    return
                bind = None
                session_kw = getattr(resolved_session_factory, "kw", None)
                if isinstance(session_kw, dict) and "bind" in session_kw:
                    bind = session_kw["bind"]
                sqla_stats = get_sqlalchemy_pool_stats(bind) if bind is not None else get_sqlalchemy_pool_stats()
                worker_tag = f"pid-{os.getpid()}"
                for metric_key, metric_val in sqla_stats.items():
                    if isinstance(metric_val, int):
                        reg.set_gauge(
                            "vira_db_pool_connections",
                            float(metric_val),
                            {"pool": "sqlalchemy", "state": metric_key, "worker": worker_tag},
                        )
                active_cp_mgr = getattr(fastapi_app.state, "checkpointer_manager", None)
                if active_cp_mgr is not None:
                    cp_stats = active_cp_mgr.get_pool_stats()
                    for metric_key, metric_val in cp_stats.items():
                        if isinstance(metric_val, int):
                            reg.set_gauge(
                                "vira_db_pool_connections",
                                float(metric_val),
                                {"pool": "checkpointer", "state": metric_key, "worker": worker_tag},
                            )

            metrics_registry.register_gauge_provider(_publish_pool_gauges)

            logger.info(
                "RefundFlow AI FastAPI worker initialized (pid=%s, checkpointer_backend=%s).",
                os.getpid(),
                resolved_backend,
            )
            yield
        finally:
            if resolved_backend == "postgres":
                metrics_registry.flush(timeout_seconds=2.0)
                _ACTIVE_SHARED_OBS_APPS.discard(id(fastapi_app))
                if not _ACTIVE_SHARED_OBS_APPS:
                    metrics_registry.configure_shared_store(None)
                    alert_manager.configure_shared_store(None)
            fastapi_app.state.workflow = None
            if checkpointer_manager is not None:
                checkpointer_manager.close()
                fastapi_app.state.checkpointer_manager = None
            logger.info("RefundFlow AI FastAPI application shut down cleanly.")

    fastapi_app = FastAPI(
        title="RefundFlow AI – VIRA API",
        version="0.2.0",
        description="RefundFlow AI (VIRA AI) FastAPI Backend with Durable PostgreSQL Persistence",
        debug=False if resolved_app_env == "production" else settings.DEBUG,
        docs_url="/docs" if resolved_expose_docs else None,
        redoc_url="/redoc" if resolved_expose_docs else None,
        openapi_url="/openapi.json" if resolved_expose_docs else None,
        lifespan=lifespan,
    )

    if resolved_rate_limiter is not None:
        @fastapi_app.middleware("http")
        async def _rate_limit_middleware(request: Request, call_next: Callable[[Request], Any]):
            if request.url.path in {"/health", "/health/live"} or request.method == "OPTIONS":
                return await call_next(request)
            limiter: RateLimiterProtocol = getattr(
                request.app.state, "rate_limiter", resolved_rate_limiter
            )
            rate_key = derive_rate_limit_key(
                request,
                trusted_proxy_networks=resolved_trusted_proxy_networks,
            )
            try:
                decision = limiter.check_and_consume(rate_key)
            except (SQLAlchemyError, psycopg.Error) as exc:
                logger.error("Shared rate-limiter backend error (%s)", type(exc).__name__)
                try:
                    alert_manager.emit_alert(
                        alert_type="DATABASE_UNAVAILABLE",
                        severity="critical",
                        dedup_key=f"api-ratelimit-db:{type(exc).__name__}",
                        component="api.rate_limiter",
                        summary=f"Rate limiter database error ({type(exc).__name__}).",
                    )
                except Exception:
                    pass
                err = APIErrorResponse(
                    error_code="DATABASE_UNAVAILABLE",
                    message="Rate limiter backend is temporarily unavailable.",
                    details=[],
                )
                return JSONResponse(status_code=503, content=err.model_dump())

            if not decision.allowed:
                try:
                    metrics_registry.record_rate_limit_rejection(
                        backend="postgres" if isinstance(limiter, PostgresRateLimiter) else "memory"
                    )
                except Exception:
                    pass
                err = APIErrorResponse(
                    error_code="RATE_LIMIT_EXCEEDED",
                    message="Too many requests; please retry after the rate-limit window resets.",
                    details=[],
                )
                return JSONResponse(
                    status_code=429,
                    content=err.model_dump(),
                    headers={
                        "Retry-After": str(decision.retry_after_seconds),
                        "X-RateLimit-Limit": str(decision.limit),
                        "X-RateLimit-Remaining": "0",
                    },
                )
            response = await call_next(request)
            response.headers["X-RateLimit-Limit"] = str(decision.limit)
            response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
            return response

    @fastapi_app.middleware("http")
    async def _proxy_and_payload_guard_middleware(request: Request, call_next: Callable[[Request], Any]):
        if resolved_require_https_proxy and request.url.path not in {"/health/live", "/health", "/health/ready"}:
            scheme = request.url.scheme.lower()
            if scheme != "https":
                peer_host = request.client.host if request.client else None
                fwd_proto = request.headers.get("x-forwarded-proto", "").strip().lower()
                if not (
                    is_trusted_proxy_peer(peer_host, resolved_trusted_proxy_networks)
                    and fwd_proto == "https"
                ):
                    err = APIErrorResponse(
                        error_code="HTTPS_REQUIRED",
                        message="HTTPS transport via a trusted reverse proxy is required.",
                        details=[],
                    )
                    return JSONResponse(status_code=403, content=err.model_dump())

        raw_cl = request.headers.get("content-length")
        if raw_cl is not None:
            try:
                content_length = int(raw_cl)
            except ValueError:
                err = APIErrorResponse(
                    error_code="INVALID_CONTENT_LENGTH",
                    message="Malformed Content-Length header.",
                    details=[],
                )
                return JSONResponse(status_code=400, content=err.model_dump())
            if content_length > resolved_max_body_bytes:
                err = APIErrorResponse(
                    error_code="PAYLOAD_TOO_LARGE",
                    message=f"Request body exceeds maximum allowed size ({resolved_max_body_bytes} bytes).",
                    details=[],
                )
                return JSONResponse(status_code=413, content=err.model_dump())

        if request.method in {"POST", "PUT", "PATCH"}:
            body_bytes = await request.body()
            if len(body_bytes) > resolved_max_body_bytes:
                err = APIErrorResponse(
                    error_code="PAYLOAD_TOO_LARGE",
                    message=f"Request body exceeds maximum allowed size ({resolved_max_body_bytes} bytes).",
                    details=[],
                )
                return JSONResponse(status_code=413, content=err.model_dump())

        return await call_next(request)

    _safe_request_id_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")

    @fastapi_app.middleware("http")
    async def _observability_middleware(request: Request, call_next: Callable[[Request], Any]):
        raw_req_id = request.headers.get("X-Request-ID", "").strip()
        request_id = (
            raw_req_id if _safe_request_id_re.match(raw_req_id) else f"req-{uuid.uuid4().hex[:16]}"
        )
        start = time.perf_counter()
        with bind_correlation_context(request_id=request_id):
            try:
                response = await call_next(request)
            except Exception as exc:
                duration_ms = (time.perf_counter() - start) * 1000.0
                route_obj = request.scope.get("route")
                path_template = getattr(route_obj, "path", None) or "/unmatched"
                try:
                    metrics_registry.record_http_request(
                        method=request.method,
                        path_template=path_template,
                        status_code=500,
                        duration_ms=duration_ms,
                    )
                    log_operation(
                        logger,
                        40,
                        f"HTTP {request.method} {path_template} failed ({sanitize_exception_message(exc)})",
                        operation="http_request",
                        outcome="error",
                        duration_ms=duration_ms,
                    )
                    metrics_registry.flush()
                except Exception:
                    pass
                raise

            duration_ms = (time.perf_counter() - start) * 1000.0
            status_code = int(response.status_code)
            route_obj = request.scope.get("route")
            path_template = getattr(route_obj, "path", None) or "/unmatched"
            try:
                response.headers["X-Request-ID"] = request_id
                metrics_registry.record_http_request(
                    method=request.method,
                    path_template=path_template,
                    status_code=status_code,
                    duration_ms=duration_ms,
                )
                if path_template != "/metrics":
                    metrics_registry.flush()
                if path_template not in {"/health/live", "/health", "/metrics"}:
                    log_operation(
                        logger,
                        20 if status_code < 400 else 30,
                        f"HTTP {request.method} {path_template} -> {status_code}",
                        operation="http_request",
                        outcome="ok" if status_code < 400 else "http_error",
                        duration_ms=duration_ms,
                    )
            except Exception:
                pass
            return response

    if resolved_cors_origins:
        fastapi_app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=[
                "Authorization",
                "Content-Type",
                "X-Metrics-Token",
                "X-Request-ID",
                "X-Webhook-Signature",
                "X-Webhook-Timestamp",
                "X-Razorpay-Signature",
                "X-Razorpay-Event-Id",
            ],
            expose_headers=["X-Request-ID"],
        )

    if resolved_trusted_hosts:
        fastapi_app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=resolved_trusted_hosts,
        )

    @fastapi_app.exception_handler(HTTPException)
    async def _http_exception_handler(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        if isinstance(exc.detail, dict) and "error_code" in exc.detail and "message" in exc.detail:
            if exc.detail.get("error_code") == "CHECKPOINT_UNAVAILABLE":
                try:
                    alert_manager.emit_alert(
                        alert_type="WORKFLOW_CHECKPOINT_UNAVAILABLE",
                        severity="critical",
                        dedup_key="api-checkpoint-unavailable",
                        component="api.checkpointer",
                        summary="Workflow checkpoint could not be loaded cleanly.",
                    )
                except Exception:
                    pass
            payload = APIErrorResponse(
                error_code=str(exc.detail["error_code"]),
                message=str(exc.detail["message"]),
                details=[str(item) for item in exc.detail.get("details", [])],
            )
        else:
            payload = APIErrorResponse(
                error_code=f"HTTP_{exc.status_code}",
                message=str(exc.detail or "Request failed."),
                details=[],
            )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @fastapi_app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = [
            f"{'.'.join(str(part) for part in err.get('loc', ()))}: {err.get('msg', 'Invalid field')}"
            for err in exc.errors()
        ]
        payload = APIErrorResponse(
            error_code="VALIDATION_ERROR",
            message="Request validation failed.",
            details=details,
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @fastapi_app.exception_handler(SQLAlchemyError)
    async def _sqlalchemy_exception_handler(
        request: Request, exc: SQLAlchemyError
    ) -> JSONResponse:
        logger.error("Database operation error in API handler: %s", type(exc).__name__)
        try:
            alert_manager.emit_alert(
                alert_type="DATABASE_UNAVAILABLE",
                severity="critical",
                dedup_key=f"api-sqla:{type(exc).__name__}",
                component="api.database",
                summary=f"Database error in API handler ({type(exc).__name__}).",
            )
        except Exception:
            pass
        payload = APIErrorResponse(
            error_code="DATABASE_UNAVAILABLE",
            message="Database operation failed; state was not fabricated.",
            details=[],
        )
        return JSONResponse(status_code=503, content=payload.model_dump())

    @fastapi_app.exception_handler(psycopg.Error)
    async def _psycopg_exception_handler(
        request: Request, exc: psycopg.Error
    ) -> JSONResponse:
        logger.error("PostgreSQL checkpointer/driver error: %s", type(exc).__name__)
        try:
            alert_manager.emit_alert(
                alert_type="DATABASE_UNAVAILABLE",
                severity="critical",
                dedup_key=f"api-psycopg:{type(exc).__name__}",
                component="api.postgres",
                summary=f"PostgreSQL driver error in API handler ({type(exc).__name__}).",
            )
        except Exception:
            pass
        payload = APIErrorResponse(
            error_code="DATABASE_UNAVAILABLE",
            message="Database connection is temporarily unavailable.",
            details=[],
        )
        return JSONResponse(status_code=503, content=payload.model_dump())

    @fastapi_app.exception_handler(Exception)
    async def _unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled exception in FastAPI request: %s", type(exc).__name__)
        payload = APIErrorResponse(
            error_code="INTERNAL_SERVER_ERROR",
            message="An internal server error occurred.",
            details=[],
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    fastapi_app.include_router(health_router)
    fastapi_app.include_router(auth_router)
    fastapi_app.include_router(refunds_router)
    fastapi_app.include_router(reviews_router)
    fastapi_app.include_router(reconciliation_router)
    fastapi_app.include_router(ops_router)
    return fastapi_app


app = create_app()
