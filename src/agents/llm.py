import json
from collections.abc import Callable
import math
import time
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.config.settings import (
    is_placeholder_secret,
    settings,
)
from src.utils.logger import (
    get_logger,
    log_operation,
    sanitize_exception_message,
    sanitize_log_text,
)
from src.utils.metrics import metrics_registry

logger = get_logger(__name__)

LLMErrorCategory = Literal[
    "configuration",
    "authentication",
    "rate_limit",
    "timeout",
    "outage",
    "malformed_response",
    "provider_error",
]


class LLMProviderError(RuntimeError):
    """Sanitized exception raised when an external LLM provider call fails safely."""

    def __init__(
        self,
        message: str,
        *,
        error_category: LLMErrorCategory = "provider_error",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.error_category = error_category
        self.retryable = retryable


class LLMRequest(BaseModel):
    """Structured prompt request passed to an AgentLLM implementation."""

    model_config = ConfigDict(extra="forbid")

    system_prompt: str = Field(min_length=1, max_length=4000)
    user_prompt: str = Field(min_length=1, max_length=8000)
    task_name: str = Field(default="general", min_length=1, max_length=100)
    response_format: Literal["text", "json"] = "json"


class LLMResponse(BaseModel):
    """Structured response returned by an AgentLLM implementation."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1, max_length=50)
    model_name: str = Field(min_length=1, max_length=120)
    content: str
    parsed_json: dict[str, Any] | None = None
    is_mock: bool = False


class AgentLLM(Protocol):
    """Protocol decoupling RefundFlow AI agents from specific LLM providers."""

    provider_name: str
    model_name: str

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a structured response for the given prompt request."""
        ...


class MockLLMClient:
    """Deterministic offline mock LLM client for local development and testing.

    WARNING: Intended strictly for deterministic offline development and automated tests.
    Not suitable for production semantic reasoning.
    """

    provider_name = "mock"

    def __init__(
        self,
        model_name: str = "deterministic-mock-llm",
        default_json: dict[str, Any] | None = None,
        default_text: str = "Deterministic mock analysis completed; manual human review required.",
        response_resolver: Callable[[LLMRequest], LLMResponse | dict[str, Any] | str] | None = None,
    ) -> None:
        self.model_name = model_name
        self._default_json = (
            dict(default_json)
            if default_json is not None
            else {
                "summary": "Deterministic mock response; requires authorized human review.",
                "requires_human_review": True,
            }
        )
        self._default_text = default_text
        self._response_resolver = response_resolver
        self.requests: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Return a predictable response without network access or API credentials."""

        validated = (
            request
            if isinstance(request, LLMRequest)
            else LLMRequest.model_validate(request)
        )
        self.requests.append(validated)

        if self._response_resolver is not None:
            resolved = self._response_resolver(validated)
            if isinstance(resolved, LLMResponse):
                return resolved
            if isinstance(resolved, dict):
                return LLMResponse(
                    provider=self.provider_name,
                    model_name=self.model_name,
                    content=json.dumps(resolved, sort_keys=True),
                    parsed_json=resolved,
                    is_mock=True,
                )
            if isinstance(resolved, str):
                parsed = None
                if validated.response_format == "json":
                    try:
                        maybe = json.loads(resolved)
                        if isinstance(maybe, dict):
                            parsed = maybe
                    except json.JSONDecodeError:
                        parsed = None
                return LLMResponse(
                    provider=self.provider_name,
                    model_name=self.model_name,
                    content=resolved,
                    parsed_json=parsed,
                    is_mock=True,
                )
            raise TypeError(
                f"MockLLMClient resolver returned unsupported type {type(resolved).__name__}"
            )

        if validated.response_format == "json":
            payload = {
                "task_name": validated.task_name,
                **self._default_json,
            }
            return LLMResponse(
                provider=self.provider_name,
                model_name=self.model_name,
                content=json.dumps(payload, sort_keys=True),
                parsed_json=payload,
                is_mock=True,
            )

        return LLMResponse(
            provider=self.provider_name,
            model_name=self.model_name,
            content=f"[{validated.task_name}] {self._default_text}",
            parsed_json=None,
            is_mock=True,
        )


class GroqLLMClient:
    """Optional lazy-loaded Groq LLM adapter backed by centralized Settings.

    Does not require GROQ_API_KEY at import time, enforces bounded timeout and retries,
    sanitizes error messages, and never falls back silently to mock mode.
    """

    provider_name = "groq"

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float = 0.0,
        timeout: float | None = None,
        max_retries: int | None = None,
        api_key: str | None = None,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        resolved_model = (
            model_name if model_name is not None else settings.LLM_MODEL_NAME
        )
        if not resolved_model or not resolved_model.strip() or any(
            ch.isspace() for ch in resolved_model.strip()
        ):
            raise ValueError("model_name must be a non-empty identifier without spaces")
        if temperature < 0.0 or temperature > 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
        resolved_timeout = (
            float(timeout) if timeout is not None else float(settings.LLM_TIMEOUT_SECONDS)
        )
        if not math.isfinite(resolved_timeout) or resolved_timeout <= 0.0 or resolved_timeout > 120.0:
            raise ValueError("timeout must be > 0 and <= 120 seconds")
        resolved_retries = (
            int(max_retries) if max_retries is not None else int(settings.LLM_MAX_RETRIES)
        )
        if resolved_retries < 0 or resolved_retries > 5:
            raise ValueError("max_retries must be between 0 and 5")

        self.model_name = resolved_model.strip()
        self.temperature = temperature
        self.timeout = resolved_timeout
        self.max_retries = resolved_retries
        self._explicit_api_key = api_key
        self._client_factory = client_factory
        self._client: Any = None

    def _resolve_api_key(self) -> str:
        raw_key = (
            self._explicit_api_key
            if self._explicit_api_key is not None
            else settings.GROQ_API_KEY
        )
        if is_placeholder_secret(raw_key):
            raise LLMProviderError(
                "GROQ_API_KEY is not configured. Configure a valid GROQ_API_KEY in .env "
                "or select MockLLMClient for offline development.",
                error_category="configuration",
                retryable=False,
            )
        return str(raw_key).strip()

    def _sanitize_error(self, exc: Exception, secret: str | None = None) -> str:
        text = sanitize_exception_message(exc, max_length=300)
        if secret and secret in text:
            text = text.replace(secret, "[REDACTED]")
        return text

    @staticmethod
    def _classify_exception(exc: Exception) -> tuple[LLMErrorCategory, bool]:
        if isinstance(exc, LLMProviderError):
            return exc.error_category, exc.retryable
        cls_name = type(exc).__name__.lower()
        status_code = getattr(exc, "status_code", None)
        msg = str(exc).lower()
        if status_code in {401, 403} or "auth" in cls_name or "invalid api key" in msg or "401" in msg:
            return "authentication", False
        if status_code == 429 or "ratelimit" in cls_name or "rate limit" in msg or "429" in msg:
            return "rate_limit", True
        if isinstance(exc, TimeoutError) or "timeout" in cls_name or "timed out" in msg:
            return "timeout", True
        if (
            (isinstance(status_code, int) and status_code >= 500)
            or "connection" in cls_name
            or "unavailable" in cls_name
            or "internalserver" in cls_name
            or "outage" in msg
            or "503" in msg
            or "502" in msg
        ):
            return "outage", True
        return "provider_error", False

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        api_key = self._resolve_api_key()
        if self._client_factory is not None:
            self._client = self._client_factory(
                model=self.model_name,
                temperature=self.temperature,
                timeout=self.timeout,
                max_retries=0,
                api_key=api_key,
            )
            logger.info("Initialized GroqLLMClient (injected) for model '%s'", self.model_name)
            return self._client

        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            raise LLMProviderError(
                "GroqLLMClient requires 'langchain-groq', which is not available in this environment.",
                error_category="configuration",
                retryable=False,
            ) from exc

        self._client = ChatGroq(
            model=self.model_name,
            temperature=self.temperature,
            timeout=self.timeout,
            max_retries=0,
            api_key=api_key,
        )
        logger.info("Initialized GroqLLMClient for model '%s'", self.model_name)
        return self._client

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Invoke Groq chat completion lazily with bounded retries and sanitized errors."""

        validated = (
            request
            if isinstance(request, LLMRequest)
            else LLMRequest.model_validate(request)
        )
        api_key_for_redaction = (
            self._explicit_api_key
            if self._explicit_api_key is not None
            else settings.GROQ_API_KEY
        )
        secret_val = str(api_key_for_redaction).strip() if api_key_for_redaction else None

        start = time.perf_counter()
        try:
            client = self._get_client()
        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            try:
                metrics_registry.record_external_provider_call(
                    provider="groq",
                    operation="generate",
                    outcome="configuration_error",
                    duration_ms=duration_ms,
                )
            except Exception:
                pass
            if isinstance(exc, LLMProviderError):
                raise
            raise LLMProviderError(
                self._sanitize_error(exc, secret_val),
                error_category="configuration",
                retryable=False,
            ) from exc

        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [
            SystemMessage(content=validated.system_prompt),
            HumanMessage(content=validated.user_prompt),
        ]

        total_attempts = 1 + self.max_retries
        last_exc: Exception | None = None
        last_category: LLMErrorCategory = "provider_error"
        raw_result: Any = None

        for attempt_idx in range(total_attempts):
            try:
                raw_result = client.invoke(messages)
                break
            except Exception as exc:
                category, retryable = self._classify_exception(exc)
                last_exc = exc
                last_category = category
                if retryable and attempt_idx + 1 < total_attempts:
                    logger.warning(
                        "Groq LLM transient %s on attempt %s/%s; retrying cleanly.",
                        category,
                        attempt_idx + 1,
                        total_attempts,
                    )
                    continue
                duration_ms = (time.perf_counter() - start) * 1000.0
                safe_msg = sanitize_log_text(
                    self._sanitize_error(exc, secret_val),
                    redact_emails=True,
                    max_length=300,
                )
                try:
                    metrics_registry.record_external_provider_call(
                        provider="groq",
                        operation="generate",
                        outcome=category,
                        duration_ms=duration_ms,
                    )
                    log_operation(
                        logger,
                        40,
                        f"Groq LLM call failed ({category}): {safe_msg}",
                        operation="groq_generate",
                        outcome=category,
                        duration_ms=duration_ms,
                    )
                except Exception:
                    pass
                raise LLMProviderError(
                    f"Groq LLM {category}: {safe_msg}",
                    error_category=category,
                    retryable=retryable,
                ) from exc

        if last_exc is not None and raw_result is None:
            raise LLMProviderError(
                f"Groq LLM {last_category}: {self._sanitize_error(last_exc, secret_val)}",
                error_category=last_category,
                retryable=False,
            )

        raw_content = getattr(raw_result, "content", raw_result)
        content = str(raw_content) if raw_content is not None else ""
        if not content.strip():
            duration_ms = (time.perf_counter() - start) * 1000.0
            try:
                metrics_registry.record_external_provider_call(
                    provider="groq",
                    operation="generate",
                    outcome="malformed_response",
                    duration_ms=duration_ms,
                )
                log_operation(
                    logger,
                    40,
                    "Groq LLM returned empty response content.",
                    operation="groq_generate",
                    outcome="malformed_response",
                    duration_ms=duration_ms,
                )
            except Exception:
                pass
            raise LLMProviderError(
                "Groq LLM returned empty response content.",
                error_category="malformed_response",
                retryable=False,
            )

        parsed_json: dict[str, Any] | None = None
        if validated.response_format == "json":
            try:
                candidate = json.loads(content)
            except json.JSONDecodeError as exc:
                duration_ms = (time.perf_counter() - start) * 1000.0
                try:
                    metrics_registry.record_external_provider_call(
                        provider="groq",
                        operation="generate",
                        outcome="malformed_response",
                        duration_ms=duration_ms,
                    )
                    log_operation(
                        logger,
                        40,
                        "Groq LLM returned invalid JSON for structured response.",
                        operation="groq_generate",
                        outcome="malformed_response",
                        duration_ms=duration_ms,
                    )
                except Exception:
                    pass
                raise LLMProviderError(
                    "Groq LLM returned malformed JSON content for structured response.",
                    error_category="malformed_response",
                    retryable=False,
                ) from exc
            if not isinstance(candidate, dict):
                raise LLMProviderError(
                    "Groq LLM JSON response must be a JSON object.",
                    error_category="malformed_response",
                    retryable=False,
                )
            parsed_json = candidate

        duration_ms = (time.perf_counter() - start) * 1000.0
        try:
            metrics_registry.record_external_provider_call(
                provider="groq",
                operation="generate",
                outcome="success",
                duration_ms=duration_ms,
            )
            log_operation(
                logger,
                20,
                f"Groq LLM generate completed for task '{validated.task_name}'.",
                operation="groq_generate",
                outcome="success",
                duration_ms=duration_ms,
            )
        except Exception:
            pass

        return LLMResponse(
            provider=self.provider_name,
            model_name=self.model_name,
            content=content,
            parsed_json=parsed_json,
            is_mock=False,
        )


def create_llm_client(
    provider: str | None = None,
    model_name: str | None = None,
    *,
    timeout: float | None = None,
    max_retries: int | None = None,
    api_key: str | None = None,
) -> AgentLLM:
    """Factory for creating an AgentLLM instance without silent fallback."""

    selected = (provider or settings.LLM_PROVIDER or "mock").strip().lower()
    if selected == "mock":
        return MockLLMClient(
            model_name=model_name or "deterministic-mock-llm",
        )
    if selected == "groq":
        return GroqLLMClient(
            model_name=model_name or settings.LLM_MODEL_NAME,
            timeout=timeout if timeout is not None else settings.LLM_TIMEOUT_SECONDS,
            max_retries=max_retries if max_retries is not None else settings.LLM_MAX_RETRIES,
            api_key=api_key,
        )
    raise ValueError(
        f"Unsupported LLM provider '{selected}'. Supported providers: mock, groq"
    )
