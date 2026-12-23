from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.agents.base import (
    AGENT_STATE_KEYS,
    REQUIRED_AGENT_NAMES,
    AgentName,
    BaseAgentResult,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

_ORDERED_AGENT_NAMES: tuple[AgentName, ...] = (
    "policy_rag",
    "fraud_detection",
    "sentiment_analysis",
    "duplicate_refund",
    "evidence_verification",
)


class AggregatedAgentAnalysis(BaseModel):
    """Structured aggregation of outputs from the five parallel RefundFlow AI agents.

    Advisory summary only: never authorizes approval, rejection, or payment execution,
    and does not replace `evaluate_refund_eligibility()`.
    """

    model_config = ConfigDict(extra="forbid")

    total_expected_agents: int = Field(ge=1)
    present_agent_count: int = Field(ge=0)
    successful_agent_count: int = Field(ge=0)
    failed_agents: list[AgentName] = Field(default_factory=list)
    missing_agents: list[AgentName] = Field(default_factory=list)
    incomplete_analysis: bool
    overall_status: Literal["complete", "incomplete_manual_review_required"]
    agent_results: dict[AgentName, BaseAgentResult] = Field(default_factory=dict)
    risk_signals: list[str] = Field(default_factory=list)
    human_review_reasons: list[str] = Field(default_factory=list)
    requires_human_review: bool = True
    can_auto_approve: Literal[False] = False
    can_execute_refund: Literal[False] = False
    summary: str

    @model_validator(mode="after")
    def _enforce_aggregator_invariants(self) -> "AggregatedAgentAnalysis":
        if self.can_auto_approve is not False:
            raise ValueError("AggregatedAgentAnalysis cannot set can_auto_approve=True")
        if self.can_execute_refund is not False:
            raise ValueError("AggregatedAgentAnalysis cannot set can_execute_refund=True")
        if not self.requires_human_review:
            raise ValueError("AggregatedAgentAnalysis must always require human review")
        return self


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return ordered


def collect_agent_results_from_state(
    state: Mapping[str, Any],
) -> dict[AgentName, BaseAgentResult]:
    """Extract present agent results from a LangGraph state dictionary by disjoint state keys."""

    if not isinstance(state, Mapping):
        raise TypeError("state must be a mapping")

    collected: dict[AgentName, BaseAgentResult] = {}
    for agent_name, state_key in AGENT_STATE_KEYS.items():
        if state_key in state and state[state_key] is not None:
            raw_val = state[state_key]
            if not isinstance(raw_val, BaseAgentResult):
                raise TypeError(
                    f"State key '{state_key}' must hold a BaseAgentResult, got {type(raw_val).__name__}"
                )
            if raw_val.agent_name != agent_name:
                raise ValueError(
                    f"State key '{state_key}' expected agent '{agent_name}', got '{raw_val.agent_name}'"
                )
            collected[agent_name] = raw_val
    return collected


def aggregate_agent_results(
    results: Mapping[str, BaseAgentResult] | Sequence[BaseAgentResult],
    expected_agents: frozenset[AgentName] = REQUIRED_AGENT_NAMES,
) -> AggregatedAgentAnalysis:
    """Validate and combine parallel agent results without inventing missing outputs.

    Missing or failed agent results always mark the analysis incomplete and require
    manual human review. Never approves, rejects, or executes refunds.
    """

    normalized_map: dict[AgentName, BaseAgentResult] = {}

    if isinstance(results, Mapping):
        for key, value in results.items():
            if not isinstance(value, BaseAgentResult):
                raise TypeError(
                    f"Agent result for '{key}' must be a BaseAgentResult, got {type(value).__name__}"
                )
            if key != value.agent_name:
                raise ValueError(
                    f"Mapping key '{key}' does not match result.agent_name '{value.agent_name}'"
                )
            if value.agent_name in normalized_map:
                raise ValueError(f"Duplicate result for agent '{value.agent_name}'")
            normalized_map[value.agent_name] = value
    elif isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
        for idx, item in enumerate(results):
            if not isinstance(item, BaseAgentResult):
                raise TypeError(
                    f"Agent result at index {idx} must be a BaseAgentResult, got {type(item).__name__}"
                )
            if item.agent_name in normalized_map:
                raise ValueError(f"Duplicate result for agent '{item.agent_name}'")
            normalized_map[item.agent_name] = item
    else:
        raise TypeError("results must be a mapping or sequence of BaseAgentResult")

    ordered_expected = [name for name in _ORDERED_AGENT_NAMES if name in expected_agents]
    missing_agents = [name for name in ordered_expected if name not in normalized_map]

    failed_agents: list[AgentName] = []
    successful_count = 0
    raw_signals: list[str] = []
    raw_reasons: list[str] = []

    for missing in missing_agents:
        raw_signals.append(f"missing_agent:{missing}")
        raw_reasons.append(f"Missing result from required agent '{missing}'")

    insufficient_present = False
    for name in ordered_expected:
        if name not in normalized_map:
            continue
        res = normalized_map[name]
        raw_signals.extend(res.risk_signals)

        if res.status in {"failed", "unavailable"} or res.error is not None:
            failed_agents.append(name)
            err_msg = res.error.message if res.error is not None else res.reasoning
            raw_reasons.append(f"Agent '{name}' {res.status}: {err_msg}")
        else:
            successful_count += 1
            if res.status == "insufficient_evidence":
                insufficient_present = True
                raw_reasons.append(f"Agent '{name}' reported insufficient_evidence: {res.reasoning}")
            elif res.status == "manual_review_required":
                raw_reasons.append(f"Agent '{name}' requires manual review: {res.reasoning}")
            elif res.requires_human_review:
                raw_reasons.append(f"Agent '{name}' flagged for human review")

    incomplete_analysis = bool(missing_agents or failed_agents or insufficient_present)
    overall_status: Literal["complete", "incomplete_manual_review_required"] = (
        "incomplete_manual_review_required" if incomplete_analysis else "complete"
    )

    if incomplete_analysis:
        summary = (
            f"Incomplete agent analysis ({len(normalized_map)}/{len(ordered_expected)} present, "
            f"{len(missing_agents)} missing, {len(failed_agents)} failed); "
            "manual human review is required before proceeding."
        )
    else:
        summary = (
            f"All {len(ordered_expected)} analysis agents completed; "
            "aggregated advisory findings ready for eligibility evaluation and mandatory human review."
        )

    logger.info(
        "Aggregated %d/%d agent results (missing=%s, failed=%s, status=%s)",
        len(normalized_map),
        len(ordered_expected),
        missing_agents,
        failed_agents,
        overall_status,
    )

    return AggregatedAgentAnalysis(
        total_expected_agents=len(ordered_expected),
        present_agent_count=len(normalized_map),
        successful_agent_count=successful_count,
        failed_agents=failed_agents,
        missing_agents=missing_agents,
        incomplete_analysis=incomplete_analysis,
        overall_status=overall_status,
        agent_results=normalized_map,
        risk_signals=_dedupe_preserve_order(raw_signals),
        human_review_reasons=_dedupe_preserve_order(raw_reasons),
        requires_human_review=True,
        can_auto_approve=False,
        can_execute_refund=False,
        summary=summary,
    )
