from collections.abc import Callable
from decimal import Decimal
import json
from typing import Any, Literal

from pydantic import Field, model_validator
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.agents.base import (
    AgentContext,
    AgentErrorInfo,
    AgentName,
    BaseAgentResult,
    BaseRefundAgent,
    CustomerRefundSnapshot,
)
from src.agents.llm import AgentLLM, LLMRequest
from src.database.connection import SessionLocal
from src.database.crud.order import get_order_by_id, get_orders_by_customer_id
from src.database.crud.payment import get_payment_by_id
from src.database.crud.refund import get_refunds_by_order_id
from src.utils.logger import get_logger

logger = get_logger(__name__)

FraudRiskLevel = Literal["low", "medium", "high", "unknown"]
FraudRecommendedRoute = Literal[
    "standard_human_review",
    "senior_fraud_review",
    "insufficient_info_manual_review",
]

_COMPLETED_STATUSES = frozenset({"completed", "executed", "refunded"})
_HIGH_VALUE_THRESHOLD = Decimal("1000.00")


class FraudAgentResult(BaseAgentResult):
    """Structured advisory fraud-risk output returned by FraudDetectionAgent."""

    agent_name: AgentName = "fraud_detection"
    risk_level: FraudRiskLevel = "unknown"
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    signal_explanations: dict[str, str] = Field(default_factory=dict)
    recommended_route: FraudRecommendedRoute = "standard_human_review"

    @model_validator(mode="after")
    def _enforce_fraud_review_rules(self) -> "FraudAgentResult":
        if self.risk_level in {"high", "unknown"} and not self.requires_human_review:
            raise ValueError(
                f"Fraud risk_level '{self.risk_level}' must require human review"
            )
        return self


def _load_snapshot_from_db(
    db: Session,
    context: AgentContext,
) -> tuple[CustomerRefundSnapshot | None, Decimal | None]:
    """Load a read-only CustomerRefundSnapshot and payment amount using existing CRUDs."""

    order = get_order_by_id(db, context.order_id)
    payment = get_payment_by_id(db, context.transaction_id)
    payment_amount = (
        payment.payment_amount if payment is not None else context.payment_amount
    )

    customer_id = context.customer_id
    if customer_id is None and context.order_verification is not None:
        customer_id = context.order_verification.customer_id
    if customer_id is None and order is not None:
        customer_id = order.customer_id

    if customer_id is None:
        return None, payment_amount

    orders = get_orders_by_customer_id(db, customer_id)
    if not orders:
        return None, payment_amount

    total_refunds = 0
    active_refund_count = 0
    rejected_refund_count = 0
    completed_refund_count = 0
    total_refunded_amount = Decimal("0.00")
    order_refund_ids: list[int] = []
    tx_refund_ids: list[int] = []
    has_active_tx_refund = False

    for cust_order in orders:
        refunds = get_refunds_by_order_id(db, cust_order.order_id)
        for refund in refunds:
            if context.refund_id is not None and refund.refund_id == context.refund_id:
                continue
            total_refunds += 1
            status_norm = refund.refund_status.strip().lower()
            if status_norm == "rejected":
                rejected_refund_count += 1
            else:
                active_refund_count += 1
                total_refunded_amount += refund.refund_amount
                if status_norm in _COMPLETED_STATUSES:
                    completed_refund_count += 1

            if refund.order_id == context.order_id:
                order_refund_ids.append(refund.refund_id)
            if refund.transaction_id == context.transaction_id:
                tx_refund_ids.append(refund.refund_id)
                if status_norm != "rejected":
                    has_active_tx_refund = True

    snapshot = CustomerRefundSnapshot(
        total_orders=len(orders),
        total_refunds=total_refunds,
        active_refund_count=active_refund_count,
        rejected_refund_count=rejected_refund_count,
        completed_refund_count=completed_refund_count,
        total_refunded_amount=total_refunded_amount,
        prior_refund_ids_for_order=tuple(order_refund_ids),
        prior_refund_ids_for_transaction=tuple(tx_refund_ids),
        has_active_transaction_refund=has_active_tx_refund,
    )
    return snapshot, payment_amount


def _detect_contradictory_evidence(context: AgentContext) -> tuple[bool, str | None]:
    evidence = context.submitted_evidence
    if evidence is None:
        return False, None

    if evidence.evidence_matches_order is False:
        return True, "Submitted evidence metadata indicates a mismatch with the order."

    reason_lower = context.refund_reason.lower()
    if (
        evidence.days_since_delivery is not None
        and evidence.days_since_issue_reported is not None
        and evidence.days_since_issue_reported > evidence.days_since_delivery
    ):
        return (
            True,
            f"Reported issue timing ({evidence.days_since_issue_reported} days post-delivery) "
            f"exceeds days since delivery ({evidence.days_since_delivery}).",
        )

    photo_text = " ".join(evidence.photo_descriptions).lower()
    if (
        any(kw in reason_lower for kw in ("never received", "not delivered", "missing package"))
        and any(kw in photo_text for kw in ("opened box", "used item", "worn", "scratched screen"))
    ):
        return (
            True,
            "Claim states item was not delivered, yet submitted photo metadata depicts an opened/used product.",
        )

    return False, None


class FraudDetectionAgent(BaseRefundAgent):
    """Advisory Fraud Detection Agent using deterministic rules and read-only snapshots.

    A fraud indicator is never proof of fraud. Never auto-approves, auto-rejects,
    blacklists customers, or executes payments.
    """

    agent_name: AgentName = "fraud_detection"

    def __init__(
        self,
        session_factory: Callable[[], Session] | None = SessionLocal,
        llm_client: AgentLLM | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._llm_client = llm_client

    def _run_optional_llm_advisory(
        self,
        context: AgentContext,
        risk_score: float,
        risk_level: FraudRiskLevel,
        signals: list[str],
    ) -> dict[str, Any] | None:
        if self._llm_client is None:
            return None
        try:
            prompt_payload = {
                "order_id": context.order_id,
                "refund_amount": str(context.refund_amount),
                "payment_amount": str(context.payment_amount) if context.payment_amount else None,
                "deterministic_risk_level": risk_level,
                "deterministic_risk_score": risk_score,
                "risk_signals": signals,
            }
            resp = self._llm_client.generate(
                LLMRequest(
                    system_prompt=(
                        "Provide concise advisory fraud-review context only. "
                        "Do not approve, reject, or blacklist any customer."
                    ),
                    user_prompt=json.dumps(prompt_payload, sort_keys=True),
                    task_name="fraud_advisory",
                    response_format="json",
                )
            )
            return {
                "provider": resp.provider,
                "model_name": resp.model_name,
                "is_mock": resp.is_mock,
                "content": resp.content[:500],
            }
        except Exception as exc:
            logger.warning(
                "Optional LLM fraud advisory failed cleanly for order_id=%s: %s",
                context.order_id,
                type(exc).__name__,
            )
            return {"advisory_error": type(exc).__name__}

    def _execute(self, context: AgentContext) -> FraudAgentResult:
        snapshot = context.customer_history
        payment_amount = context.payment_amount
        if payment_amount is None and context.payment_verification is not None:
            payment_amount = context.payment_verification.payment_amount

        if snapshot is None and self._session_factory is not None:
            db: Session | None = None
            try:
                db = self._session_factory()
                snapshot, loaded_payment_amount = _load_snapshot_from_db(db, context)
                if payment_amount is None:
                    payment_amount = loaded_payment_amount
            except SQLAlchemyError as exc:
                logger.exception(
                    "Database error during fraud history lookup for order_id=%s",
                    context.order_id,
                )
                return FraudAgentResult(
                    agent_name="fraud_detection",
                    status="failed",
                    risk_level="unknown",
                    risk_score=0.0,
                    risk_signals=["fraud_history_db_error"],
                    signal_explanations={
                        "fraud_history_db_error": "Database lookup for customer refund history failed."
                    },
                    recommended_route="insufficient_info_manual_review",
                    reasoning=(
                        "Database error prevented fraud history verification; "
                        "manual human review is required."
                    ),
                    confidence=0.0,
                    findings={},
                    error=AgentErrorInfo(
                        error_type=type(exc).__name__,
                        message=str(exc).strip()[:300] or "Database error",
                        recoverable=True,
                    ),
                    requires_human_review=True,
                    can_auto_approve=False,
                    can_execute_refund=False,
                )
            finally:
                if db is not None:
                    try:
                        db.rollback()
                    except Exception:
                        pass
                    db.close()

        # Missing or empty customer history must never be treated as clean low risk.
        if snapshot is None or (snapshot.total_orders == 0 and snapshot.total_refunds == 0):
            signals = ["missing_customer_history"]
            explanations = {
                "missing_customer_history": (
                    "Customer order and refund history is unavailable or empty; "
                    "missing history cannot be interpreted as low fraud risk."
                )
            }
            if payment_amount is not None and context.refund_amount > payment_amount:
                signals.append("refund_exceeds_payment_amount")
                explanations["refund_exceeds_payment_amount"] = (
                    f"Requested refund amount ({context.refund_amount}) exceeds "
                    f"verified payment amount ({payment_amount})."
                )
            return FraudAgentResult(
                agent_name="fraud_detection",
                status="insufficient_evidence",
                risk_level="unknown",
                risk_score=0.5,
                risk_signals=signals,
                signal_explanations=explanations,
                recommended_route="insufficient_info_manual_review",
                reasoning=(
                    "Customer refund history is missing or empty; risk cannot be reliably "
                    "established and requires authorized manual human review."
                ),
                confidence=0.2,
                findings={
                    "history_available": False,
                    "signals_count": len(signals),
                },
                error=None,
                requires_human_review=True,
                can_auto_approve=False,
                can_execute_refund=False,
            )

        score = 0.0
        signals: list[str] = []
        explanations: dict[str, str] = {}

        def _add_signal(code: str, weight: float, explanation: str) -> None:
            nonlocal score
            if code not in explanations:
                signals.append(code)
                explanations[code] = explanation
                score += weight

        # 1. Refund frequency relative to order volume
        refund_rate = snapshot.total_refunds / max(snapshot.total_orders, 1)
        if snapshot.total_refunds >= 5 or (
            snapshot.total_refunds >= 3 and refund_rate >= 0.5
        ):
            _add_signal(
                "frequent_refund_requests",
                0.35,
                (
                    f"Customer has {snapshot.total_refunds} prior refunds across "
                    f"{snapshot.total_orders} orders (ratio {refund_rate:.2f})."
                ),
            )
        elif snapshot.total_refunds >= 3:
            _add_signal(
                "elevated_refund_frequency",
                0.20,
                f"Customer has {snapshot.total_refunds} prior refunds across {snapshot.total_orders} orders.",
            )

        if snapshot.active_refund_count >= 2:
            _add_signal(
                "multiple_active_refunds",
                0.20,
                f"Customer currently has {snapshot.active_refund_count} concurrent active refunds.",
            )

        # 2. Repeated rejected claims
        if snapshot.rejected_refund_count >= 2:
            _add_signal(
                "repeated_rejected_claims",
                0.35,
                f"Customer history contains {snapshot.rejected_refund_count} previously rejected refund claims.",
            )
        elif snapshot.rejected_refund_count == 1:
            _add_signal(
                "prior_rejected_claim",
                0.15,
                "Customer history contains 1 previously rejected refund claim.",
            )

        # 3. Repeated claims for the same order or transaction
        if (
            snapshot.has_active_transaction_refund
            or len(snapshot.prior_refund_ids_for_transaction) > 0
        ):
            _add_signal(
                "repeated_transaction_claim",
                0.35,
                (
                    f"Transaction {context.transaction_id} has prior refund claim(s) "
                    f"{list(snapshot.prior_refund_ids_for_transaction)}."
                ),
            )

        if len(snapshot.prior_refund_ids_for_order) >= 2:
            _add_signal(
                "repeated_order_claims",
                0.25,
                f"Order {context.order_id} has {len(snapshot.prior_refund_ids_for_order)} prior refund claims.",
            )

        # 4. Unusual refund amount relative to payment or high-value thin history
        if payment_amount is None:
            _add_signal(
                "missing_payment_amount_context",
                0.15,
                "Payment amount is unavailable to verify refund-to-payment ratio.",
            )
        else:
            if context.refund_amount > payment_amount:
                _add_signal(
                    "refund_exceeds_payment_amount",
                    0.45,
                    (
                        f"Requested refund ({context.refund_amount}) exceeds "
                        f"payment amount ({payment_amount})."
                    ),
                )
            elif (
                context.refund_amount >= _HIGH_VALUE_THRESHOLD
                and snapshot.total_orders <= 2
                and snapshot.total_refunds >= 1
            ):
                _add_signal(
                    "high_value_refund_thin_history",
                    0.30,
                    (
                        f"High-value refund request ({context.refund_amount}) on limited "
                        f"history ({snapshot.total_orders} orders, {snapshot.total_refunds} prior refunds)."
                    ),
                )
            elif (
                snapshot.total_refunded_amount + context.refund_amount
                > payment_amount * Decimal("3")
                and snapshot.total_refunds >= 2
            ):
                _add_signal(
                    "unusual_cumulative_refund_volume",
                    0.30,
                    (
                        f"Cumulative customer refunded volume ({snapshot.total_refunded_amount}) plus "
                        f"current request ({context.refund_amount}) is high relative to this payment ({payment_amount})."
                    ),
                )

        # 5. Contradictory evidence metadata
        contradictory, contradiction_reason = _detect_contradictory_evidence(context)
        if contradictory and contradiction_reason is not None:
            _add_signal("contradictory_evidence_metadata", 0.35, contradiction_reason)

        # 6. Incomplete verification / evidence context
        if (
            context.order_verification is not None
            and not context.order_verification.is_verified
        ):
            _add_signal(
                "unverified_order_context",
                0.20,
                f"Order verification failed ({context.order_verification.failure_code}).",
            )
        if (
            context.payment_verification is not None
            and not context.payment_verification.is_verified
        ):
            _add_signal(
                "unverified_payment_context",
                0.20,
                f"Payment verification failed ({context.payment_verification.failure_code}).",
            )

        clamped_score = round(min(1.0, max(0.0, score)), 4)

        if clamped_score >= 0.60:
            risk_level: FraudRiskLevel = "high"
            status = "manual_review_required"
            route: FraudRecommendedRoute = "senior_fraud_review"
            reasoning = (
                f"Elevated fraud risk indicators detected (score={clamped_score:.2f}); "
                "advisory signals are not proof of fraud and require authorized human review."
            )
        elif clamped_score >= 0.25:
            risk_level = "medium"
            status = "manual_review_required"
            route = "standard_human_review"
            reasoning = (
                f"Moderate fraud risk indicators detected (score={clamped_score:.2f}); "
                "routed for authorized human review without automatic rejection."
            )
        else:
            risk_level = "low"
            status = "completed"
            route = "standard_human_review"
            reasoning = (
                f"Low fraud risk based on available history (score={clamped_score:.2f}); "
                "advisory analysis only, subject to mandatory human approval."
            )

        llm_advisory = self._run_optional_llm_advisory(
            context=context,
            risk_score=clamped_score,
            risk_level=risk_level,
            signals=signals,
        )

        confidence = 0.85 if payment_amount is not None else 0.7
        findings: dict[str, Any] = {
            "history_available": True,
            "total_orders": snapshot.total_orders,
            "total_refunds": snapshot.total_refunds,
            "rejected_refund_count": snapshot.rejected_refund_count,
            "active_refund_count": snapshot.active_refund_count,
            "payment_amount": str(payment_amount) if payment_amount is not None else None,
            "signal_explanations": explanations,
        }
        if llm_advisory is not None:
            findings["llm_advisory"] = llm_advisory

        return FraudAgentResult(
            agent_name="fraud_detection",
            status=status,
            risk_level=risk_level,
            risk_score=clamped_score,
            risk_signals=signals,
            signal_explanations=explanations,
            recommended_route=route,
            reasoning=reasoning,
            confidence=confidence,
            findings=findings,
            error=None,
            requires_human_review=True,
            can_auto_approve=False,
            can_execute_refund=False,
        )


def run_fraud_detection_agent(
    context: AgentContext,
    session_factory: Callable[[], Session] | None = SessionLocal,
    llm_client: AgentLLM | None = None,
) -> FraudAgentResult:
    """Execute FraudDetectionAgent safely for an immutable AgentContext."""

    agent = FraudDetectionAgent(session_factory=session_factory, llm_client=llm_client)
    result = agent.run(context)
    if isinstance(result, FraudAgentResult):
        return result
    return FraudAgentResult(
        agent_name="fraud_detection",
        status=result.status,
        risk_level="unknown",
        risk_score=0.0,
        risk_signals=result.risk_signals,
        recommended_route="insufficient_info_manual_review",
        reasoning=result.reasoning,
        confidence=result.confidence,
        findings=result.findings,
        error=result.error,
        requires_human_review=True,
        can_auto_approve=False,
        can_execute_refund=False,
    )
