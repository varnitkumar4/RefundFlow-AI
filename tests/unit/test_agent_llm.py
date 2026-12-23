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
