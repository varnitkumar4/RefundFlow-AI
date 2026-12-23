from collections.abc import Callable
import logging
import time
from typing import Any

from src.agents.aggregator import (
    AggregatedAgentAnalysis,
    aggregate_agent_results,
    collect_agent_results_from_state,
)
from src.agents.base import (
    AGENT_STATE_KEYS,
    AgentContext,
    AgentErrorInfo,
    AgentName,
    BaseAgentResult,
    BaseRefundAgent,
)
from src.agents.duplicate_refund_agent import DuplicateAgentResult
from src.agents.evidence_verification_agent import EvidenceAgentResult
from src.agents.fraud_detection_agent import FraudAgentResult
from src.agents.policy_rag_agent import PolicyAgentResult
from src.agents.sentiment_analysis_agent import SentimentAgentResult
from src.graph.state import EligibilityInputRecommendation, GraphErrorEntry, RefundAgentGraphState
from src.utils.logger import get_logger, log_operation
from src.utils.metrics import metrics_registry

logger = get_logger(__name__)

AgentRunner = BaseRefundAgent | Callable[[AgentContext], BaseAgentResult]


def _invoke_agent_safely(
    runner: AgentRunner,
    agent_name: AgentName,
    node_name: str,
    context: AgentContext,
) -> tuple[BaseAgentResult, list[GraphErrorEntry]]:
    """Invoke a single agent runner safely and isolate any unexpected exception."""

    state_key = AGENT_STATE_KEYS[agent_name]
    t0 = time.perf_counter()
    try:
        raw_result = runner.run(context) if isinstance(runner, BaseRefundAgent) else runner(context)

        if not isinstance(raw_result, BaseAgentResult):
            raise TypeError(
                f"Node '{node_name}' expected BaseAgentResult, got {type(raw_result).__name__}"
            )
        if raw_result.agent_name != agent_name:
            raise ValueError(
                f"Node '{node_name}' expected agent_name '{agent_name}', "
                f"got '{raw_result.agent_name}'"
            )

        graph_errors: list[GraphErrorEntry] = []
        if raw_result.status in {"failed", "unavailable"} and raw_result.error is not None:
            graph_errors.append(
                GraphErrorEntry(
                    node_name=node_name,
                    agent_name=agent_name,
                    error_type=raw_result.error.error_type,
                    message=raw_result.error.message,
                    recoverable=raw_result.error.recoverable,
                )
            )
        duration_ms = (time.perf_counter() - t0) * 1000.0
        try:
            metrics_registry.record_agent_execution(
                agent_name=agent_name,
                status=raw_result.status,
                duration_ms=duration_ms,
            )
            log_operation(
                logger,
                logging.INFO,
                f"Agent '{agent_name}' finished with status '{raw_result.status}'",
                operation=f"agent:{agent_name}",
                outcome=raw_result.status,
                duration_ms=duration_ms,
            )
        except Exception:
            pass
        return raw_result, graph_errors
    except Exception as exc:
        duration_ms = (time.perf_counter() - t0) * 1000.0
        try:
            metrics_registry.record_agent_execution(
                agent_name=agent_name,
                status="failed",
                duration_ms=duration_ms,
            )
        except Exception:
            pass
        logger.exception(
            "Parallel LangGraph node '%s' caught isolated failure for agent '%s' (state_key='%s')",
            node_name,
            agent_name,
            state_key,
            extra={"operation": f"agent:{agent_name}", "outcome": "failed", "duration_ms": round(duration_ms, 2)},
        )
        safe_msg = str(exc).strip()[:300] or "Unhandled agent node error"
        failed_result = BaseAgentResult(
            agent_name=agent_name,
            status="failed",
            reasoning=(
                f"Node '{node_name}' encountered an isolated execution failure; "
                "sibling agent outputs are preserved and manual human review is required."
            ),
            confidence=0.0,
            risk_signals=[f"agent_error:{agent_name}"],
            findings={"isolated_node_failure": True, "node_name": node_name},
            error=AgentErrorInfo(
                error_type=type(exc).__name__,
                message=safe_msg,
                recoverable=True,
            ),
            requires_human_review=True,
            can_auto_approve=False,
            can_execute_refund=False,
        )
        err_entry = GraphErrorEntry(
            node_name=node_name,
            agent_name=agent_name,
            error_type=type(exc).__name__,
            message=safe_msg,
            recoverable=True,
        )
        return failed_result, [err_entry]


def make_policy_retrieval_node(
    runner: AgentRunner,
) -> Callable[[RefundAgentGraphState], dict[str, Any]]:
    """Create the parallel policy_retrieval_node writing strictly to `policy_result`."""

    def policy_retrieval_node(state: RefundAgentGraphState) -> dict[str, Any]:
        result, errors = _invoke_agent_safely(
            runner=runner,
            agent_name="policy_rag",
            node_name="policy_retrieval_node",
            context=state["agent_context"],
        )
        return {
            AGENT_STATE_KEYS["policy_rag"]: result,
            "executed_nodes": ["policy_retrieval_node"],
            "graph_errors": errors,
        }

    return policy_retrieval_node


def make_fraud_detection_node(
    runner: AgentRunner,
) -> Callable[[RefundAgentGraphState], dict[str, Any]]:
    """Create the parallel fraud_detection_node writing strictly to `fraud_result`."""

    def fraud_detection_node(state: RefundAgentGraphState) -> dict[str, Any]:
        result, errors = _invoke_agent_safely(
            runner=runner,
            agent_name="fraud_detection",
            node_name="fraud_detection_node",
            context=state["agent_context"],
        )
        return {
            AGENT_STATE_KEYS["fraud_detection"]: result,
            "executed_nodes": ["fraud_detection_node"],
            "graph_errors": errors,
        }

    return fraud_detection_node


def make_sentiment_analysis_node(
    runner: AgentRunner,
) -> Callable[[RefundAgentGraphState], dict[str, Any]]:
    """Create the parallel sentiment_analysis_node writing strictly to `sentiment_result`."""

    def sentiment_analysis_node(state: RefundAgentGraphState) -> dict[str, Any]:
        result, errors = _invoke_agent_safely(
            runner=runner,
            agent_name="sentiment_analysis",
            node_name="sentiment_analysis_node",
            context=state["agent_context"],
        )
        return {
            AGENT_STATE_KEYS["sentiment_analysis"]: result,
            "executed_nodes": ["sentiment_analysis_node"],
            "graph_errors": errors,
        }

    return sentiment_analysis_node


def make_duplicate_refund_check_node(
    runner: AgentRunner,
) -> Callable[[RefundAgentGraphState], dict[str, Any]]:
    """Create the parallel duplicate_refund_check_node writing strictly to `duplicate_result`."""

    def duplicate_refund_check_node(state: RefundAgentGraphState) -> dict[str, Any]:
        result, errors = _invoke_agent_safely(
            runner=runner,
            agent_name="duplicate_refund",
            node_name="duplicate_refund_check_node",
            context=state["agent_context"],
        )
        return {
            AGENT_STATE_KEYS["duplicate_refund"]: result,
            "executed_nodes": ["duplicate_refund_check_node"],
            "graph_errors": errors,
        }

    return duplicate_refund_check_node


def make_evidence_verification_node(
    runner: AgentRunner,
) -> Callable[[RefundAgentGraphState], dict[str, Any]]:
    """Create the parallel evidence_verification_node writing strictly to `evidence_result`."""

    def evidence_verification_node(state: RefundAgentGraphState) -> dict[str, Any]:
        result, errors = _invoke_agent_safely(
            runner=runner,
            agent_name="evidence_verification",
            node_name="evidence_verification_node",
            context=state["agent_context"],
        )
        return {
            AGENT_STATE_KEYS["evidence_verification"]: result,
            "executed_nodes": ["evidence_verification_node"],
            "graph_errors": errors,
        }

    return evidence_verification_node


def map_aggregated_analysis_to_eligibility_inputs(
    aggregated: AggregatedAgentAnalysis,
) -> EligibilityInputRecommendation:
    """Translate AggregatedAgentAnalysis into conservative inputs for `evaluate_refund_eligibility()`.

    Rules enforced at this boundary:
    - Missing, failed, or insufficient Policy RAG output never yields `policy_compliant=True`.
    - Incomplete analysis always holds `policy_compliant=None` unless an explicit completed policy exclusion holds.
    - Evidence insufficiency never automatically rejects a refund (`policy_compliant=False`) and forces review.
    - High/unknown fraud risk or active/potential duplicates hold `policy_compliant=None` for human review.
    - Sentiment analysis never influences `policy_compliant`.
    """

    results = aggregated.agent_results
    review_reasons = list(aggregated.human_review_reasons)
    risk_signals = list(aggregated.risk_signals)

    policy_res = results.get("policy_rag")
    fraud_res = results.get("fraud_detection")
    sentiment_res = results.get("sentiment_analysis")
    dup_res = results.get("duplicate_refund")
    ev_res = results.get("evidence_verification")

    fraud_risk_level: str | None = (
        fraud_res.risk_level if isinstance(fraud_res, FraudAgentResult) else None
    )
    if fraud_risk_level is None and fraud_res is not None:
        raw_level = fraud_res.findings.get("risk_level")
        fraud_risk_level = str(raw_level) if raw_level is not None else None

    duplicate_detected: bool | None = (
        dup_res.is_duplicate if isinstance(dup_res, DuplicateAgentResult) else None
    )
    duplicate_type: str | None = (
        dup_res.duplicate_type if isinstance(dup_res, DuplicateAgentResult) else None
    )

    evidence_status: str | None = (
        ev_res.evidence_status if isinstance(ev_res, EvidenceAgentResult) else None
    )
    evidence_recommended_action: str | None = (
        ev_res.recommended_action if isinstance(ev_res, EvidenceAgentResult) else None
    )

    sentiment: str | None = (
        sentiment_res.sentiment if isinstance(sentiment_res, SentimentAgentResult) else None
    )
    urgency: str | None = (
        sentiment_res.urgency if isinstance(sentiment_res, SentimentAgentResult) else None
    )
    escalation_recommended: bool = (
        sentiment_res.escalation_recommended
        if isinstance(sentiment_res, SentimentAgentResult)
        else False
    )

    # Determine explicit Policy RAG support without fabricating compliance.
    explicit_policy_compliant: bool | None = None
    policy_reason: str | None = None

    if policy_res is None:
        review_reasons.append("Policy RAG result missing; cannot assume policy compliance.")
    elif policy_res.status in {"failed", "unavailable", "insufficient_evidence"}:
        review_reasons.append(
            f"Policy RAG status '{policy_res.status}'; manual policy evaluation required."
        )
    elif isinstance(policy_res, PolicyAgentResult):
        if policy_res.policy_outcome == "eligible_per_policy" and policy_res.policy_compliant is True:
            explicit_policy_compliant = True
            policy_reason = policy_res.reasoning
        elif policy_res.policy_outcome == "ineligible_per_policy" and policy_res.policy_compliant is False:
            explicit_policy_compliant = False
            policy_reason = policy_res.reasoning
        else:
            explicit_policy_compliant = None
            policy_reason = policy_res.reasoning
    else:
        # Fallback for generic BaseAgentResult test doubles representing policy output
        raw_compliant = policy_res.findings.get("policy_compliant")
        if policy_res.status == "completed" and isinstance(raw_compliant, bool):
            explicit_policy_compliant = raw_compliant
            policy_reason = policy_res.reasoning

    # Guardrails across sibling agents & incomplete swarm outputs:
    mapped_compliant: bool | None = explicit_policy_compliant

    if aggregated.incomplete_analysis:
        # Incomplete analysis cannot certify policy compliance as True.
        if mapped_compliant is True:
            mapped_compliant = None
        review_reasons.append(
            "Agent analysis incomplete; manual human review required before eligibility confirmation."
        )

    if fraud_risk_level in {"high", "unknown"}:
        if mapped_compliant is True:
            mapped_compliant = None
        review_reasons.append(
            f"Fraud agent reported risk_level='{fraud_risk_level}'; requires authorized human review."
        )

    if duplicate_detected or (
        duplicate_type is not None and duplicate_type not in {"none"}
    ):
        if mapped_compliant is True:
            mapped_compliant = None
        review_reasons.append(
            f"Duplicate check flagged duplicate_type='{duplicate_type}'; preserve duplicate controls."
        )

    if evidence_status in {
        "missing_evidence",
        "inconclusive",
        "mismatched_or_suspicious",
        "unknown",
    }:
        # Missing/inconclusive evidence must NEVER automatically reject nor auto-pass.
        mapped_compliant = None
        review_reasons.append(
            f"Evidence verification status '{evidence_status}' requires evidence request or manual review (no auto-rejection)."
        )

    if mapped_compliant is None and policy_reason is None:
        policy_reason = (
            "Agent findings require authorized human and policy review before final eligibility."
        )

    # Deduplicate reasons cleanly while preserving order.
    deduped_reasons: list[str] = []
    seen_reasons: set[str] = set()
    for reason in review_reasons:
        cleaned = reason.strip()
        if cleaned and cleaned not in seen_reasons:
            seen_reasons.add(cleaned)
            deduped_reasons.append(cleaned)

    return EligibilityInputRecommendation(
        policy_compliant=mapped_compliant,
        policy_reason=policy_reason,
        incomplete_analysis=aggregated.incomplete_analysis,
        requires_human_review=True,
        review_reasons=deduped_reasons,
        risk_signals=risk_signals,
        fraud_risk_level=fraud_risk_level,
        duplicate_detected=duplicate_detected,
        duplicate_type=duplicate_type,
        evidence_status=evidence_status,
        evidence_recommended_action=evidence_recommended_action,
        sentiment=sentiment,
        urgency=urgency,
        escalation_recommended=escalation_recommended,
        sentiment_determines_eligibility=False,
        can_auto_approve=False,
        can_execute_refund=False,
    )


def build_eligibility_kwargs(
    context: AgentContext,
    recommendation: EligibilityInputRecommendation,
) -> dict[str, Any]:
    """Build keyword arguments compatible with `evaluate_refund_eligibility()` without invoking DB."""

    return {
        "order_id": context.order_id,
        "transaction_id": context.transaction_id,
        "refund_amount": context.refund_amount,
        "customer_id": context.customer_id,
        "refund_id": context.refund_id,
        "policy_compliant": recommendation.policy_compliant,
        "policy_reason": recommendation.policy_reason,
    }


def aggregate_analysis_node(state: RefundAgentGraphState) -> dict[str, Any]:
    """Fan-in LangGraph node executing after all five parallel agent nodes complete."""

    collected = collect_agent_results_from_state(state)
    aggregated = aggregate_agent_results(collected)
    recommendation = map_aggregated_analysis_to_eligibility_inputs(aggregated)

    return {
        "aggregated_analysis": aggregated,
        "eligibility_recommendation": recommendation,
        "executed_nodes": ["aggregate_analysis_node"],
    }
