import pytest

from src.agents import (
    GroqLLMClient,
    LLMRequest,
    MockLLMClient,
    create_llm_client,
)
from src.agents import llm as llm_mod


def test_deterministic_mock_llm_json_and_text():
    client = MockLLMClient()
    req_json = LLMRequest(
        system_prompt="You are a refund assistant.",
        user_prompt="Analyze refund request.",
        task_name="sentiment_analysis",
        response_format="json",
    )
    res1 = client.generate(req_json)
    res2 = client.generate(req_json)

    assert res1 == res2
    assert res1.provider == "mock"
    assert res1.is_mock is True
    assert res1.parsed_json is not None
    assert res1.parsed_json["task_name"] == "sentiment_analysis"

    req_text = LLMRequest(
        system_prompt="You are a refund assistant.",
        user_prompt="Summarize.",
        task_name="summary",
        response_format="text",
    )
    res_text = client.generate(req_text)
    assert res_text.parsed_json is None
    assert "[summary]" in res_text.content


def test_mock_llm_injection_resolver():
    client = MockLLMClient(
        response_resolver=lambda req: {
            "sentiment": "frustrated",
            "urgency": "high",
            "echo_task": req.task_name,
        }
    )
    res = client.generate(
        LLMRequest(
            system_prompt="Classify sentiment",
            user_prompt="I am upset about the delay.",
            task_name="sentiment",
            response_format="json",
        )
    )
    assert res.parsed_json == {
        "sentiment": "frustrated",
        "urgency": "high",
        "echo_task": "sentiment",
    }
    assert res.is_mock is True


def test_groq_adapter_imports_without_key_and_fails_cleanly_without_credentials(monkeypatch):
    # Instantiation and factory creation work without credentials or network calls.
    groq_client = create_llm_client("groq")
    assert isinstance(groq_client, GroqLLMClient)
    assert groq_client.provider_name == "groq"

    # Explicit empty or placeholder key raises clear RuntimeError without silent mock fallback.
    monkeypatch.setattr(llm_mod.settings, "GROQ_API_KEY", "")
    req = LLMRequest(
        system_prompt="System",
        user_prompt="User",
        response_format="text",
    )
    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not configured"):
        groq_client.generate(req)

    placeholder_client = GroqLLMClient(api_key="your_groq_api_key")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not configured"):
        placeholder_client.generate(req)

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_llm_client("openai")


def test_create_app_wires_mock_and_groq_llm_clients_into_workflow(
    tmp_path, monkeypatch, caplog
):
    import importlib
    from types import SimpleNamespace
    from fastapi.testclient import TestClient

    app_mod = importlib.import_module("src.api.app")
    from src.rag.embeddings import MockEmbeddingProvider

    captured_wf_calls: list[dict] = []
    real_build_wf = app_mod.build_refund_workflow

    def _spy_build_wf(**kwargs):
        captured_wf_calls.append(kwargs)
        return real_build_wf(**kwargs)

    monkeypatch.setattr(app_mod, "build_refund_workflow", _spy_build_wf)

    # 1. Mock mode continues using MockLLMClient
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    mock_app = app_mod.create_app(
        auto_index_policies=False,
        checkpointer_backend="memory",
        persist_directory=str(tmp_path / "chroma_mock"),
        collection_name="test_llm_mock",
        embedding_provider=MockEmbeddingProvider(dimension=128),
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 1),
    )
    with TestClient(mock_app):
        assert isinstance(mock_app.state.llm_client, MockLLMClient)
        assert len(captured_wf_calls) == 1
        assert captured_wf_calls[0]["llm_client"] is mock_app.state.llm_client

    # 2. Groq mode constructs GroqLLMClient using centralized settings and hides API key in logs
    captured_wf_calls.clear()
    secret_key = "gsk_unit_test_secret_do_not_leak"
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL_NAME", "openai/gpt-oss-120b")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    monkeypatch.setenv("GROQ_API_KEY", secret_key)

    caplog.clear()
    with caplog.at_level("INFO"):
        groq_app = app_mod.create_app(
            auto_index_policies=False,
            checkpointer_backend="memory",
            persist_directory=str(tmp_path / "chroma_groq"),
            collection_name="test_llm_groq",
            embedding_provider=MockEmbeddingProvider(dimension=128),
            db_health_check_fn=lambda _db=None: True,
            chroma_health_check_fn=lambda: (True, 1),
        )
        with TestClient(groq_app):
            injected = groq_app.state.llm_client
            assert isinstance(injected, GroqLLMClient)
            assert injected.model_name == "openai/gpt-oss-120b"
            assert injected.timeout == 12.5
            assert injected.max_retries == 1
            assert len(captured_wf_calls) == 1
            assert captured_wf_calls[0]["llm_client"] is injected

    assert secret_key not in caplog.text

    # 3. Explicitly injected GroqLLMClient via create_app(llm_client=...) is forwarded intact and executes offline
    captured_wf_calls.clear()
    factory_calls: list[dict] = []

    def _fake_chat_factory(**kwargs):
        factory_calls.append(kwargs)
        return SimpleNamespace(
            invoke=lambda _msgs: SimpleNamespace(
                content='{"summary": "Mocked Groq advisory", "requires_human_review": true}'
            )
        )

    custom_groq = GroqLLMClient(
        model_name="llama-3.3-70b-versatile",
        api_key=secret_key,
        client_factory=_fake_chat_factory,
    )
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "")
    explicit_app = app_mod.create_app(
        llm_client=custom_groq,
        auto_index_policies=False,
        checkpointer_backend="memory",
        persist_directory=str(tmp_path / "chroma_explicit_groq"),
        collection_name="test_llm_explicit_groq",
        embedding_provider=MockEmbeddingProvider(dimension=128),
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 1),
    )
    with TestClient(explicit_app):
        assert explicit_app.state.llm_client is custom_groq
        assert len(captured_wf_calls) == 1
        assert captured_wf_calls[0]["llm_client"] is custom_groq

    resp = custom_groq.generate(
        LLMRequest(
            system_prompt="Analyze refund",
            user_prompt="Customer says item arrived broken",
            task_name="fraud_advisory",
            response_format="json",
        )
    )
    assert resp.provider == "groq"
    assert resp.is_mock is False
    assert factory_calls and factory_calls[0]["api_key"] == secret_key
    assert secret_key not in caplog.text


def test_create_app_rejects_missing_or_invalid_groq_configuration(tmp_path, monkeypatch):
    import importlib
    from langgraph.checkpoint.memory import MemorySaver

    app_mod = importlib.import_module("src.api.app")
    from src.rag.embeddings import MockEmbeddingProvider

    base_kwargs = {
        "auto_index_policies": False,
        "checkpointer_backend": "memory",
        "persist_directory": str(tmp_path / "chroma_bad_groq"),
        "collection_name": "test_llm_bad_groq",
        "embedding_provider": MockEmbeddingProvider(dimension=128),
        "db_health_check_fn": lambda _db=None: True,
        "chroma_health_check_fn": lambda: (True, 1),
    }

    # Missing or placeholder GROQ_API_KEY fails fast without exposing secrets
    for bad_key in ("", "your_groq_api_key", "placeholder"):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("GROQ_API_KEY", bad_key)
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            app_mod.create_app(**base_kwargs)

    # Invalid or explicitly empty LLM_PROVIDER fails clearly without silent fallback
    monkeypatch.setenv("GROQ_API_KEY", "gsk_valid_non_placeholder_value")
    monkeypatch.setenv("LLM_PROVIDER", "")
    with pytest.raises(ValueError, match="LLM_PROVIDER must not be empty"):
        app_mod.create_app(**base_kwargs)

    monkeypatch.setenv("LLM_PROVIDER", "unknown_provider")
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        app_mod.create_app(**base_kwargs)

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL_NAME", "bad model with spaces")
    with pytest.raises(ValueError, match="LLM_MODEL_NAME"):
        app_mod.create_app(**base_kwargs)

    monkeypatch.setenv("LLM_MODEL_NAME", "llama-3.3-70b-versatile")
    for bad_timeout in ("not_a_number", "0", "-1", "nan", "inf", "-inf", "999"):
        monkeypatch.setenv("LLM_TIMEOUT_SECONDS", bad_timeout)
        with pytest.raises(ValueError):
            app_mod.create_app(**base_kwargs)
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "30")

    for bad_retries in ("abc", "-1", "10"):
        monkeypatch.setenv("LLM_MAX_RETRIES", bad_retries)
        with pytest.raises(ValueError):
            app_mod.create_app(**base_kwargs)
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")

    # Backward compatibility: pre-built custom workflow does not fail if GROQ_API_KEY is missing
    class _StubWF:
        checkpointer = MemorySaver()

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "")
    app_with_custom_wf = app_mod.create_app(workflow=_StubWF(), **base_kwargs)
    assert app_with_custom_wf is not None
