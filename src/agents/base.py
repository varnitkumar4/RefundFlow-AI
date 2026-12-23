from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.services.order_verification import OrderVerificationResult
from src.services.payment_verification import PaymentVerificationResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

AgentName = Literal[
    "policy_rag",
    "fraud_detection",
    "sentiment_analysis",
    "duplicate_refund",
    "evidence_verification",
]

REQUIRED_AGENT_NAMES: frozenset[AgentName] = frozenset(
    {
        "policy_rag",
        "fraud_detection",
        "sentiment_analysis",
        "duplicate_refund",
        "evidence_verification",
    }
)

AGENT_STATE_KEYS: dict[AgentName, str] = {
    "policy_rag": "policy_result",
    "fraud_detection": "fraud_result",
    "sentiment_analysis": "sentiment_result",
    "duplicate_refund": "duplicate_result",
    "evidence_verification": "evidence_result",
}

AgentExecutionStatus = Literal[
    "completed",
    "manual_review_required",
    "insufficient_evidence",
    "failed",
    "unavailable",
]


class CustomerRefundSnapshot(BaseModel):
    """Immutable read-only snapshot of a customer's refund history for parallel agents."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_orders: int = Field(default=0, ge=0)
    total_refunds: int = Field(default=0, ge=0)
    active_refund_count: int = Field(default=0, ge=0)
    rejected_refund_count: int = Field(default=0, ge=0)
    completed_refund_count: int = Field(default=0, ge=0)
    total_refunded_amount: Decimal = Field(default=Decimal("0.00"), ge=Decimal("0.00"))
    prior_refund_ids_for_order: tuple[int, ...] = ()
    prior_refund_ids_for_transaction: tuple[int, ...] = ()
    has_active_transaction_refund: bool = False


class SubmittedEvidenceMetadata(BaseModel):
    """Immutable read-only metadata describing customer-submitted refund evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    has_photos: bool = False
    photo_descriptions: tuple[str, ...] = ()
    has_packaging_evidence: bool = False
    delivery_notes: str | None = Field(default=None, max_length=1000)
    days_since_delivery: int | None = Field(default=None, ge=0)
    days_since_issue_reported: int | None = Field(default=None, ge=0)
    item_category: str | None = Field(default=None, max_length=100)
    is_final_sale: bool | None = None
    evidence_matches_order: bool | None = None


class AgentContext(BaseModel):
    """Immutable shared input context passed to all five parallel analysis agents.

    Contains only serializable data snapshots and never carries a SQLAlchemy Session.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    refund_id: int | None = Field(default=None, gt=0)
    customer_id: int | None = Field(default=None, gt=0)
    order_id: int = Field(gt=0)
    transaction_id: int = Field(gt=0)
    refund_amount: Decimal = Field(gt=0, max_digits=10, decimal_places=2)
    payment_amount: Decimal | None = Field(
        default=None, gt=0, max_digits=10, decimal_places=2
    )
    refund_reason: str = Field(min_length=1, max_length=500)
    customer_message: str | None = Field(default=None, max_length=2000)
    idempotency_key: str | None = Field(default=None, max_length=128)
    order_verification: OrderVerificationResult | None = None
    payment_verification: PaymentVerificationResult | None = None
    customer_history: CustomerRefundSnapshot | None = None
    submitted_evidence: SubmittedEvidenceMetadata | None = None


class AgentErrorInfo(BaseModel):
    """Sanitized error details captured when an agent fails or is unavailable."""

    model_config = ConfigDict(extra="forbid")

    error_type: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=500)
    recoverable: bool = True


class BaseAgentResult(BaseModel):
    """Common validated output contract returned by every RefundFlow AI analysis agent."""

    model_config = ConfigDict(extra="forbid")

    agent_name: AgentName
    status: AgentExecutionStatus
    reasoning: str = Field(min_length=1, max_length=2000)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    risk_signals: list[str] = Field(default_factory=list)
    findings: dict[str, Any] = Field(default_factory=dict)
    error: AgentErrorInfo | None = None
    requires_human_review: bool = True
    can_auto_approve: Literal[False] = False
    can_execute_refund: Literal[False] = False

    @model_validator(mode="after")
    def _enforce_security_and_failure_invariants(self) -> "BaseAgentResult":
        if self.can_auto_approve is not False:
            raise ValueError("AI agent results cannot set can_auto_approve=True")
        if self.can_execute_refund is not False:
            raise ValueError("AI agent results cannot set can_execute_refund=True")
        if self.status in {
            "failed",
            "unavailable",
            "manual_review_required",
            "insufficient_evidence",
        } and not self.requires_human_review:
            raise ValueError(
                f"Agent status '{self.status}' must require human review"
            )
        if self.status in {"failed", "unavailable"} and self.error is None:
            raise ValueError(
                f"Agent status '{self.status}' must include error details"
            )
        return self


class BaseRefundAgent(ABC):
    """Reusable base interface for independent, parallelizable RefundFlow AI agents."""

    agent_name: AgentName

    @property
    def state_key(self) -> str:
        """Return the dedicated LangGraph state key owned by this agent."""
        return AGENT_STATE_KEYS[self.agent_name]

    @abstractmethod
    def _execute(self, context: AgentContext) -> BaseAgentResult:
        """Run agent-specific analysis on an immutable AgentContext."""
        ...

    def run(self, context: AgentContext) -> BaseAgentResult:
        """Validate context, run agent analysis safely, and enforce security invariants."""

        validated_context = (
            context
            if isinstance(context, AgentContext)
            else AgentContext.model_validate(context)
        )

        try:
            result = self._execute(validated_context)
            if not isinstance(result, BaseAgentResult):
                raise TypeError(
                    f"Agent '{self.agent_name}' returned {type(result).__name__}, expected BaseAgentResult"
                )
            if result.agent_name != self.agent_name:
                raise ValueError(
                    f"Agent '{self.agent_name}' returned mismatched agent_name '{result.agent_name}'"
                )
            return result
        except Exception as exc:
            logger.exception(
                "Agent '%s' failed safely for order_id=%s, refund_id=%s",
                self.agent_name,
                validated_context.order_id,
                validated_context.refund_id,
            )
            safe_detail = str(exc).strip()[:300] or "Unexpected agent execution error"
            return BaseAgentResult(
                agent_name=self.agent_name,
                status="failed",
                reasoning=(
                    f"Agent '{self.agent_name}' encountered an error and could not complete analysis; "
                    "manual human review is required."
                ),
                confidence=0.0,
                risk_signals=[f"agent_error:{self.agent_name}"],
                findings={},
                error=AgentErrorInfo(
                    error_type=type(exc).__name__,
                    message=safe_detail,
                    recoverable=True,
                ),
                requires_human_review=True,
                can_auto_approve=False,
                can_execute_refund=False,
            )
