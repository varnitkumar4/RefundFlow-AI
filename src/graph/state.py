import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.agents.aggregator import AggregatedAgentAnalysis
from src.agents.base import (
    AgentContext,
    AgentName,
    BaseAgentResult,
)


class GraphErrorEntry(BaseModel):
    """Sanitized node or graph execution error captured during LangGraph execution."""

    model_config = ConfigDict(extra="forbid")

    node_name: str = Field(min_length=1, max_length=100)
    agent_name: AgentName | None = None
    error_type: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=500)
    recoverable: bool = True


class EligibilityInputRecommendation(BaseModel):
    """Safe integration boundary mapping aggregated agent analysis to eligibility inputs.

    Strictly advisory: never authorizes approval, rejection, or payment execution,
    and never modifies refund statuses.
    """

    model_config = ConfigDict(extra="forbid")

    policy_compliant: bool | None = None
    policy_reason: str | None = None
    incomplete_analysis: bool
    requires_human_review: bool = True
    review_reasons: list[str] = Field(default_factory=list)
    risk_signals: list[str] = Field(default_factory=list)
    fraud_risk_level: str | None = None
    duplicate_detected: bool | None = None
    duplicate_type: str | None = None
    evidence_status: str | None = None
    evidence_recommended_action: str | None = None
    sentiment: str | None = None
    urgency: str | None = None
    escalation_recommended: bool = False
    sentiment_determines_eligibility: Literal[False] = False
    can_auto_approve: Literal[False] = False
    can_execute_refund: Literal[False] = False

    @model_validator(mode="after")
    def _enforce_boundary_invariants(self) -> "EligibilityInputRecommendation":
        if self.can_auto_approve is not False:
            raise ValueError(
                "EligibilityInputRecommendation cannot set can_auto_approve=True"
            )
        if self.can_execute_refund is not False:
            raise ValueError(
                "EligibilityInputRecommendation cannot set can_execute_refund=True"
            )
        if self.sentiment_determines_eligibility is not False:
            raise ValueError("Sentiment must never determine refund eligibility")
        if not self.requires_human_review:
            raise ValueError(
                "EligibilityInputRecommendation must always require human review"
            )
        return self


class RefundAgentGraphState(TypedDict):
    """LangGraph StateGraph schema with disjoint per-agent state keys.

    Each parallel agent node writes exclusively to its own key matching
    `AGENT_STATE_KEYS`, while shared trace fields use append-only `operator.add`
    reducers. No SQLAlchemy Session is ever stored in graph state.
    """

    agent_context: AgentContext

    # Disjoint per-agent keys matching src.agents.base.AGENT_STATE_KEYS
    policy_result: BaseAgentResult | None
    fraud_result: BaseAgentResult | None
    sentiment_result: BaseAgentResult | None
    duplicate_result: BaseAgentResult | None
    evidence_result: BaseAgentResult | None

    # Written strictly by aggregate_analysis_node after fan-in completes
    aggregated_analysis: AggregatedAgentAnalysis | None
    eligibility_recommendation: EligibilityInputRecommendation | None

    # Safe parallel reducers for execution metadata and isolated errors
    graph_errors: Annotated[list[GraphErrorEntry], operator.add]
    executed_nodes: Annotated[list[str], operator.add]


def create_initial_graph_state(context: AgentContext | dict[str, Any]) -> RefundAgentGraphState:
    """Validate immutable AgentContext and construct clean initial graph state."""

    validated_context = (
        context
        if isinstance(context, AgentContext)
        else AgentContext.model_validate(context)
    )
    return RefundAgentGraphState(
        agent_context=validated_context,
        policy_result=None,
        fraud_result=None,
        sentiment_result=None,
        duplicate_result=None,
        evidence_result=None,
        aggregated_analysis=None,
        eligibility_recommendation=None,
        graph_errors=[],
        executed_nodes=[],
    )
