from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from src.agents.base import (
    AgentContext,
    AgentErrorInfo,
    AgentName,
    BaseAgentResult,
    BaseRefundAgent,
)
from src.rag import (
    DEFAULT_MIN_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    EmbeddingProvider,
    PolicyAnalysisResult,
    PolicyVectorStore,
    analyze_policy_query,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

PolicyOutcome = Literal[
    "eligible_per_policy",
    "ineligible_per_policy",
    "manual_review_required",
    "insufficient_evidence",
    "retrieval_error",
]

_DAMAGE_DEFECT_KEYWORDS = (
    "damaged",
    "damage",
    "defective",
    "defect",
    "broken",
    "incorrect",
    "wrong item",
    "seller error",
)
_EXCLUDED_CATEGORY_KEYWORDS = (
    "custom-made",
    "custom",
    "personalized",
    "perishable",
    "digital download",
    "opened hygiene",
    "hygiene",
    "gift card",
    "gift cards",
)


class PolicyAgentResult(BaseAgentResult):
    """Structured output returned by PolicyRAGAgent preserving full policy citations."""

    agent_name: AgentName = "policy_rag"
    policy_outcome: PolicyOutcome
    policy_compliant: bool | None = None
    policy_analysis: PolicyAnalysisResult | None = None
    cited_policy_ids: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    preserves_window_distinction: bool = False


def build_policy_query(context: AgentContext) -> str:
    """Build a grounded search query from refund reason, amount, and evidence context."""

    parts: list[str] = [f"refund reason: {context.refund_reason.strip()}"]
    parts.append(f"refund amount: {context.refund_amount}")

    if context.customer_message and context.customer_message.strip():
        parts.append(f"customer details: {context.customer_message.strip()[:300]}")

    evidence = context.submitted_evidence
    if evidence is not None:
        if evidence.item_category:
            parts.append(f"item category: {evidence.item_category.strip()}")
        if evidence.is_final_sale is True:
            parts.append("final sale item")
        if evidence.days_since_delivery is not None:
            parts.append(f"{evidence.days_since_delivery} calendar days from delivery")
        if evidence.days_since_issue_reported is not None:
            parts.append(
                f"issue reported {evidence.days_since_issue_reported} calendar days of delivery"
            )
        if evidence.has_photos:
            parts.append("product photographs submitted")
        elif _is_damage_or_seller_claim(context):
            parts.append("evidence requirements missing photos")

    return " | ".join(parts)


def _is_damage_or_seller_claim(context: AgentContext) -> bool:
    text = context.refund_reason.lower()
    if context.customer_message:
        text = f"{text} {context.customer_message.lower()}"
    return any(keyword in text for keyword in _DAMAGE_DEFECT_KEYWORDS)


def _matches_excluded_category(context: AgentContext) -> str | None:
    candidates: list[str] = [context.refund_reason.lower()]
    if context.submitted_evidence and context.submitted_evidence.item_category:
        candidates.append(context.submitted_evidence.item_category.lower())

    combined = " ".join(candidates)
    for keyword in _EXCLUDED_CATEGORY_KEYWORDS:
        if keyword in combined:
            return keyword
    return None


class PolicyRAGAgent(BaseRefundAgent):
    """Policy RAG Agent that retrieves and grounds refund analysis in policy documents."""

    agent_name: AgentName = "policy_rag"

    def __init__(
        self,
        vector_store: PolicyVectorStore | None = None,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float = DEFAULT_MIN_SIMILARITY_THRESHOLD,
    ) -> None:
        self._vector_store = vector_store
        self._persist_directory = persist_directory
        self._collection_name = collection_name
        self._embedding_provider = embedding_provider
        self._top_k = top_k
        self._min_similarity = min_similarity

    def _execute(self, context: AgentContext) -> PolicyAgentResult:
        query = build_policy_query(context)
        analysis = analyze_policy_query(
            query=query,
            top_k=self._top_k,
            min_similarity=self._min_similarity,
            vector_store=self._vector_store,
            persist_directory=self._persist_directory,
            collection_name=self._collection_name,
            embedding_provider=self._embedding_provider,
        )

        cited_policy_ids = sorted({ref.policy_id for ref in analysis.policy_references})
        cited_chunk_ids = [ref.chunk_id for ref in analysis.policy_references]
        combined_text = " ".join(e.content.lower() for e in analysis.supporting_evidence)
        preserves_window_distinction = (
            "30 calendar days" in combined_text and "7 calendar days" in combined_text
        )

        findings_payload: dict[str, Any] = {
            "query": query,
            "analysis_status": analysis.status,
            "cited_policy_ids": cited_policy_ids,
            "cited_chunk_ids": cited_chunk_ids,
            "quotations": [f.quotation for f in analysis.policy_findings],
            "conflicts": [c.model_dump() for c in analysis.conflicts],
            "preserves_window_distinction": preserves_window_distinction,
        }

        if analysis.status == "retrieval_error":
            err_msg = analysis.manual_review_reason or "Policy retrieval service error"
            return PolicyAgentResult(
                agent_name="policy_rag",
                status="unavailable",
                policy_outcome="retrieval_error",
                policy_compliant=None,
                policy_analysis=analysis,
                cited_policy_ids=[],
                cited_chunk_ids=[],
                preserves_window_distinction=False,
                reasoning=(
                    "Policy retrieval failed; no rules fabricated and manual human review is required."
                ),
                confidence=0.0,
                risk_signals=["policy_retrieval_error"],
                findings=findings_payload,
                error=AgentErrorInfo(
                    error_type="PolicyRetrievalError",
                    message=err_msg,
                    recoverable=True,
                ),
                requires_human_review=True,
                can_auto_approve=False,
                can_execute_refund=False,
            )

        if analysis.status == "insufficient_evidence" or analysis.insufficient_evidence:
            return PolicyAgentResult(
                agent_name="policy_rag",
                status="insufficient_evidence",
                policy_outcome="insufficient_evidence",
                policy_compliant=None,
                policy_analysis=analysis,
                cited_policy_ids=cited_policy_ids,
                cited_chunk_ids=cited_chunk_ids,
                preserves_window_distinction=preserves_window_distinction,
                reasoning=analysis.summary,
                confidence=0.0,
                risk_signals=["insufficient_policy_evidence"],
                findings=findings_payload,
                error=None,
                requires_human_review=True,
                can_auto_approve=False,
                can_execute_refund=False,
            )

        if analysis.status == "manual_review_required":
            return PolicyAgentResult(
                agent_name="policy_rag",
                status="manual_review_required",
                policy_outcome="manual_review_required",
                policy_compliant=None,
                policy_analysis=analysis,
                cited_policy_ids=cited_policy_ids,
                cited_chunk_ids=cited_chunk_ids,
                preserves_window_distinction=preserves_window_distinction,
                reasoning=analysis.summary,
                confidence=analysis.confidence,
                risk_signals=["policy_conflict_or_review_required"],
                findings=findings_payload,
                error=None,
                requires_human_review=True,
                can_auto_approve=False,
                can_execute_refund=False,
            )

        # Policy evidence is supported and consistent; evaluate explicit rule matches.
        is_damage_claim = _is_damage_or_seller_claim(context)
        excluded_keyword = _matches_excluded_category(context)
        evidence = context.submitted_evidence
        is_final_sale = bool(evidence and evidence.is_final_sale is True)

        if (is_final_sale or excluded_keyword is not None) and not any(
            term in combined_text
            for term in ("non-refundable", "excluded from standard returns")
        ):
            exclusion_query = " ".join(
                part
                for part in (
                    "excluded items non-returnable categories",
                    excluded_keyword or "",
                    "final sale non-refundable excluded from standard returns",
                )
                if part
            )
            excl_analysis = analyze_policy_query(
                query=exclusion_query,
                top_k=self._top_k,
                min_similarity=self._min_similarity,
                vector_store=self._vector_store,
                persist_directory=self._persist_directory,
                collection_name=self._collection_name,
                embedding_provider=self._embedding_provider,
            )
            if excl_analysis.status == "supported":
                excl_text = " ".join(
                    e.content.lower() for e in excl_analysis.supporting_evidence
                )
                if any(
                    term in excl_text
                    for term in ("non-refundable", "excluded from standard returns")
                ):
                    analysis = excl_analysis
                    cited_policy_ids = sorted(
                        {ref.policy_id for ref in analysis.policy_references}
                    )
                    cited_chunk_ids = [
                        ref.chunk_id for ref in analysis.policy_references
                    ]
                    combined_text = excl_text
                    findings_payload["exclusion_query"] = exclusion_query
                    findings_payload["cited_policy_ids"] = cited_policy_ids
                    findings_payload["cited_chunk_ids"] = cited_chunk_ids
                    findings_payload["quotations"] = [
                        f.quotation for f in analysis.policy_findings
                    ]

        if is_final_sale or excluded_keyword is not None:
            if not any(
                term in combined_text
                for term in ("non-refundable", "excluded from standard returns")
            ):
                return PolicyAgentResult(
                    agent_name="policy_rag",
                    status="manual_review_required",
                    policy_outcome="manual_review_required",
                    policy_compliant=None,
                    policy_analysis=analysis,
                    cited_policy_ids=cited_policy_ids,
                    cited_chunk_ids=cited_chunk_ids,
                    preserves_window_distinction=preserves_window_distinction,
                    reasoning=(
                        "Request indicates a final-sale or potential excluded category, but retrieved "
                        "policy chunks did not confirm explicit exclusion text; routing for manual review."
                    ),
                    confidence=analysis.confidence,
                    risk_signals=["unconfirmed_excluded_or_final_sale_category"],
                    findings=findings_payload,
                    error=None,
                    requires_human_review=True,
                    can_auto_approve=False,
                    can_execute_refund=False,
                )

            if is_damage_claim:
                return PolicyAgentResult(
                    agent_name="policy_rag",
                    status="manual_review_required",
                    policy_outcome="manual_review_required",
                    policy_compliant=None,
                    policy_analysis=analysis,
                    cited_policy_ids=cited_policy_ids,
                    cited_chunk_ids=cited_chunk_ids,
                    preserves_window_distinction=preserves_window_distinction,
                    reasoning=(
                        "Item matches a final-sale or excluded category, but claim alleges damage/defect "
                        "or seller responsibility; routed for authorized manual review per policy exceptions."
                    ),
                    confidence=analysis.confidence,
                    risk_signals=["excluded_category_with_seller_claim"],
                    findings=findings_payload,
                    error=None,
                    requires_human_review=True,
                    can_auto_approve=False,
                    can_execute_refund=False,
                )

            return PolicyAgentResult(
                agent_name="policy_rag",
                status="completed",
                policy_outcome="ineligible_per_policy",
                policy_compliant=False,
                policy_analysis=analysis,
                cited_policy_ids=cited_policy_ids,
                cited_chunk_ids=cited_chunk_ids,
                preserves_window_distinction=preserves_window_distinction,
                reasoning=(
                    "Retrieved policy evidence explicitly marks this category or final-sale item "
                    "non-refundable / excluded from standard returns without seller-error exception."
                ),
                confidence=analysis.confidence,
                risk_signals=["policy_exclusion_matched"],
                findings=findings_payload,
                error=None,
                requires_human_review=True,
                can_auto_approve=False,
                can_execute_refund=False,
            )

        if evidence is not None:
            if evidence.days_since_delivery is not None and evidence.days_since_delivery > 30:
                return PolicyAgentResult(
                    agent_name="policy_rag",
                    status="manual_review_required",
                    policy_outcome="manual_review_required",
                    policy_compliant=None,
                    policy_analysis=analysis,
                    cited_policy_ids=cited_policy_ids,
                    cited_chunk_ids=cited_chunk_ids,
                    preserves_window_distinction=preserves_window_distinction,
                    reasoning=(
                        f"Request is {evidence.days_since_delivery} calendar days after delivery, "
                        "exceeding the 30-calendar-day standard window; manual review is required for exceptions."
                    ),
                    confidence=analysis.confidence,
                    risk_signals=["outside_30_day_standard_window"],
                    findings=findings_payload,
                    error=None,
                    requires_human_review=True,
                    can_auto_approve=False,
                    can_execute_refund=False,
                )

            if (
                is_damage_claim
                and evidence.days_since_issue_reported is not None
                and evidence.days_since_issue_reported > 7
            ):
                return PolicyAgentResult(
                    agent_name="policy_rag",
                    status="manual_review_required",
                    policy_outcome="manual_review_required",
                    policy_compliant=None,
                    policy_analysis=analysis,
                    cited_policy_ids=cited_policy_ids,
                    cited_chunk_ids=cited_chunk_ids,
                    preserves_window_distinction=preserves_window_distinction,
                    reasoning=(
                        f"Damage/defect was reported {evidence.days_since_issue_reported} calendar days after delivery, "
                        "beyond the 7-calendar-day reporting window; manual review is required."
                    ),
                    confidence=analysis.confidence,
                    risk_signals=["outside_7_day_damage_reporting_window"],
                    findings=findings_payload,
                    error=None,
                    requires_human_review=True,
                    can_auto_approve=False,
                    can_execute_refund=False,
                )

            if is_damage_claim and not evidence.has_photos:
                return PolicyAgentResult(
                    agent_name="policy_rag",
                    status="manual_review_required",
                    policy_outcome="manual_review_required",
                    policy_compliant=None,
                    policy_analysis=analysis,
                    cited_policy_ids=cited_policy_ids,
                    cited_chunk_ids=cited_chunk_ids,
                    preserves_window_distinction=preserves_window_distinction,
                    reasoning=(
                        "Damage/defect policy requires photo evidence or manual review; missing evidence "
                        "must not trigger automatic rejection."
                    ),
                    confidence=analysis.confidence,
                    risk_signals=["missing_damage_photo_evidence"],
                    findings=findings_payload,
                    error=None,
                    requires_human_review=True,
                    can_auto_approve=False,
                    can_execute_refund=False,
                )

        return PolicyAgentResult(
            agent_name="policy_rag",
            status="completed",
            policy_outcome="eligible_per_policy",
            policy_compliant=True,
            policy_analysis=analysis,
            cited_policy_ids=cited_policy_ids,
            cited_chunk_ids=cited_chunk_ids,
            preserves_window_distinction=preserves_window_distinction,
            reasoning=analysis.summary,
            confidence=analysis.confidence,
            risk_signals=[],
            findings=findings_payload,
            error=None,
            requires_human_review=True,
            can_auto_approve=False,
            can_execute_refund=False,
        )


def run_policy_rag_agent(
    context: AgentContext,
    vector_store: PolicyVectorStore | None = None,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY_THRESHOLD,
) -> PolicyAgentResult:
    """Execute PolicyRAGAgent safely for a validated AgentContext."""

    agent = PolicyRAGAgent(
        vector_store=vector_store,
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_provider=embedding_provider,
        top_k=top_k,
        min_similarity=min_similarity,
    )
    result = agent.run(context)
    if isinstance(result, PolicyAgentResult):
        return result
    return PolicyAgentResult(
        agent_name="policy_rag",
        status=result.status,
        policy_outcome="retrieval_error",
        policy_compliant=None,
        reasoning=result.reasoning,
        confidence=result.confidence,
        risk_signals=result.risk_signals,
        findings=result.findings,
        error=result.error,
        requires_human_review=True,
        can_auto_approve=False,
        can_execute_refund=False,
    )
