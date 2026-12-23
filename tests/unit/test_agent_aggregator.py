import pytest
from pydantic import ValidationError

from src.agents import (
    AGENT_STATE_KEYS,
    REQUIRED_AGENT_NAMES,
    AgentErrorInfo,
    AggregatedAgentAnalysis,
    BaseAgentResult,
    aggregate_agent_results,
    collect_agent_results_from_state,
)


def _make_result(
    agent_name: str,
    status: str = "completed",
    risk_signals: list[str] | None = None,
    requires_human_review: bool = True,
    error: AgentErrorInfo | None = None,
) -> BaseAgentResult:
    return BaseAgentResult(
        agent_name=agent_name,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        reasoning=f"Result from {agent_name}",
        confidence=0.8 if status == "completed" else 0.0,
        risk_signals=risk_signals or [],
        error=error,
        requires_human_review=requires_human_review,
    )


def test_aggregate_five_successful_agent_results():
    results = {
        "policy_rag": _make_result("policy_rag", risk_signals=["within_30_days"]),
        "fraud_detection": _make_result("fraud_detection", risk_signals=["low_risk"]),
        "sentiment_analysis": _make_result("sentiment_analysis", requires_human_review=False),
        "duplicate_refund": _make_result("duplicate_refund"),
        "evidence_verification": _make_result("evidence_verification"),
    }

    agg = aggregate_agent_results(results)
    assert isinstance(agg, AggregatedAgentAnalysis)
    assert agg.total_expected_agents == 5
    assert agg.present_agent_count == 5
    assert agg.successful_agent_count == 5
    assert agg.missing_agents == []
    assert agg.failed_agents == []
    assert agg.incomplete_analysis is False
    assert agg.overall_status == "complete"
    assert agg.requires_human_review is True
    assert agg.can_auto_approve is False
    assert agg.can_execute_refund is False
    assert set(agg.agent_results.keys()) == REQUIRED_AGENT_NAMES
    assert agg.agent_results["policy_rag"] == results["policy_rag"]
    assert "within_30_days" in agg.risk_signals
    assert "low_risk" in agg.risk_signals


def test_aggregate_missing_and_failed_agents_detected_and_not_fabricated():
    partial = [
        _make_result("policy_rag"),
        _make_result(
            "fraud_detection",
            status="failed",
            error=AgentErrorInfo(error_type="RuntimeError", message="Timeout"),
        ),
        _make_result("sentiment_analysis", status="insufficient_evidence"),
    ]

    agg = aggregate_agent_results(partial)
    assert agg.present_agent_count == 3
    assert agg.successful_agent_count == 2
    assert agg.missing_agents == ["duplicate_refund", "evidence_verification"]
    assert agg.failed_agents == ["fraud_detection"]
    assert agg.incomplete_analysis is True
    assert agg.overall_status == "incomplete_manual_review_required"
    assert agg.requires_human_review is True
    assert agg.can_auto_approve is False
    assert agg.can_execute_refund is False

    # Missing agents must never be invented inside agent_results.
    assert "duplicate_refund" not in agg.agent_results
    assert "evidence_verification" not in agg.agent_results
    assert "missing_agent:duplicate_refund" in agg.risk_signals
    assert any("duplicate_refund" in reason for reason in agg.human_review_reasons)
    assert any("fraud_detection" in reason for reason in agg.human_review_reasons)


def test_collect_agent_results_from_disjoint_langgraph_state():
    state = {
        AGENT_STATE_KEYS["policy_rag"]: _make_result("policy_rag"),
        AGENT_STATE_KEYS["fraud_detection"]: _make_result("fraud_detection"),
        AGENT_STATE_KEYS["sentiment_analysis"]: None,
        AGENT_STATE_KEYS["duplicate_refund"]: _make_result("duplicate_refund"),
        AGENT_STATE_KEYS["evidence_verification"]: _make_result("evidence_verification"),
    }
    collected = collect_agent_results_from_state(state)
    agg = aggregate_agent_results(collected)

    assert agg.missing_agents == ["sentiment_analysis"]
    assert agg.incomplete_analysis is True


def test_aggregator_validation_and_security_invariants():
    with pytest.raises(TypeError, match="BaseAgentResult"):
        aggregate_agent_results(["not_a_result"])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="Duplicate result"):
        aggregate_agent_results(
            [_make_result("policy_rag"), _make_result("policy_rag")]
        )

    with pytest.raises(ValueError, match="does not match"):
        aggregate_agent_results({"policy_rag": _make_result("fraud_detection")})

    with pytest.raises(ValidationError):
        AggregatedAgentAnalysis(
            total_expected_agents=5,
            present_agent_count=5,
            successful_agent_count=5,
            incomplete_analysis=False,
            overall_status="complete",
            can_auto_approve=True,  # type: ignore[arg-type]
            summary="bad",
        )

    with pytest.raises(ValidationError):
        AggregatedAgentAnalysis(
            total_expected_agents=5,
            present_agent_count=5,
            successful_agent_count=5,
            incomplete_analysis=False,
            overall_status="complete",
            can_execute_refund=True,  # type: ignore[arg-type]
            summary="bad",
        )

    with pytest.raises(ValidationError):
        AggregatedAgentAnalysis(
            total_expected_agents=5,
            present_agent_count=5,
            successful_agent_count=5,
            incomplete_analysis=False,
            overall_status="complete",
            requires_human_review=False,
            summary="bad",
        )
