from pathlib import Path
import re
from typing import Any, Literal

from pydantic import Field, model_validator

from src.agents.base import (
    AgentContext,
    AgentErrorInfo,
    AgentName,
    BaseAgentResult,
    BaseRefundAgent,
)
from src.rag.embeddings import EmbeddingProvider
from src.rag.policy_analyzer import PolicyAnalysisResult, PolicyReference, analyze_policy_query
from src.rag.policy_retriever import DEFAULT_MIN_SIMILARITY_THRESHOLD, DEFAULT_TOP_K
from src.rag.vector_store import PolicyVectorStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

EvidenceStatus = Literal[
    "sufficient",
    "missing_evidence",
    "inconclusive",
    "mismatched_or_suspicious",
    "unknown",
]

EvidenceRecommendedAction = Literal[
    "proceed_to_review",
    "request_customer_evidence",
    "manual_review_required",
]

_DAMAGE_CLAIM_KEYWORDS: tuple[str, ...] = (
    "damaged",
    "damage",
    "defective",
    "defect",
    "broken",
    "cracked",
    "scratched",
    "malfunction",
    "not working",
    "wrong item",
    "incorrect item",
    "missing component",
    "missing part",
)

_PACKAGING_RELEVANT_KEYWORDS: tuple[str, ...] = (
    "transit",
    "shipping damage",
    "carrier",
    "box",
    "packaging",
    "package",
    "missing item",
    "wrong item",
    "incorrect item",
    "arrived open",
)

_SUSPICIOUS_MARKERS: tuple[str, ...] = (
    "stock image",
    "stock photo",
    "edited",
    "photoshop",
    "altered",
    "tampered",
    "different order",
    "another order",
    "wrong product",
    "unrelated",
    "serial mismatch",
)

_INCONCLUSIVE_MARKERS: tuple[str, ...] = (
    "blurry",
    "unreadable",
    "out of focus",
    "too dark",
    "cropped",
    "inconclusive",
    "cannot verify",
    "unclear",
)

_VAGUE_REASON_TOKENS: frozenset[str] = frozenset(
    {
        "refund",
        "return",
        "issue",
        "problem",
        "broken",
        "damaged",
        "defective",
        "bad",
        "help",
        "item",
    }
)

_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "item",
        "order",
        "photo",
        "image",
        "picture",
        "showing",
        "refund",
        "return",
    }
)


class EvidenceAgentResult(BaseAgentResult):
    """Structured evidence-completeness and relevance output from EvidenceVerificationAgent."""

    agent_name: AgentName = "evidence_verification"
    evidence_status: EvidenceStatus = "unknown"
    missing_items: list[str] = Field(default_factory=list)
    evidence_relevant: bool | None = None
    evidence_findings: list[str] = Field(default_factory=list)
    policy_references: list[PolicyReference] = Field(default_factory=list)
    recommended_action: EvidenceRecommendedAction = "manual_review_required"
    image_contents_verified: Literal[False] = False
    preserves_window_distinction: bool = False
    makes_eligibility_decision: Literal[False] = False

    @model_validator(mode="after")
    def _enforce_evidence_safety_invariants(self) -> "EvidenceAgentResult":
        if self.image_contents_verified is not False:
            raise ValueError(
                "EvidenceAgentResult cannot claim actual image contents were verified"
            )
        if self.evidence_status != "sufficient" and not self.requires_human_review:
            raise ValueError(
                f"Evidence status '{self.evidence_status}' must require human review"
            )
        return self


def _extract_meaningful_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _WORD_RE.findall(text.lower())
        if tok not in _STOPWORDS
    }


def _dedupe_policy_refs(refs: list[PolicyReference]) -> list[PolicyReference]:
    seen: set[str] = set()
    ordered: list[PolicyReference] = []
    for ref in refs:
        if ref.chunk_id not in seen:
            seen.add(ref.chunk_id)
            ordered.append(ref)
    return ordered


def _is_vague_description(context: AgentContext) -> bool:
    reason_clean = context.refund_reason.strip()
    msg_clean = (context.customer_message or "").strip()
    combined = f"{reason_clean} {msg_clean}".strip()
    words = _WORD_RE.findall(combined.lower())
    if len(combined) < 12 or len(words) < 3:
        return True
    non_generic = [w for w in words if w not in _VAGUE_REASON_TOKENS]
    return len(non_generic) == 0


class EvidenceVerificationAgent(BaseRefundAgent):
    """Evidence Verification Agent grounded in POL-EVD-004 and POL-DMG-003.

    Never fabricates image inspection results, never auto-rejects on missing
    evidence, and never determines final refund eligibility or payment approval.
    """

    agent_name: AgentName = "evidence_verification"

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

    def _retrieve_evidence_policies(
        self,
        is_damage_claim: bool,
    ) -> tuple[list[PolicyAnalysisResult], list[PolicyReference], bool, str | None]:
        queries = [
            "refund evidence requirements order verification issue description "
            "product photographs delivery packaging missing inconclusive",
        ]
        if is_damage_claim:
            queries.append(
                "damaged defective incorrect items 7 calendar days reporting window "
                "30 calendar days standard window clear photographs missing evidence manual review"
            )

        analyses: list[PolicyAnalysisResult] = []
        refs: list[PolicyReference] = []
        combined_text_parts: list[str] = []

        for q in queries:
            res = analyze_policy_query(
                query=q,
                top_k=self._top_k,
                min_similarity=self._min_similarity,
                vector_store=self._vector_store,
                persist_directory=self._persist_directory,
                collection_name=self._collection_name,
                embedding_provider=self._embedding_provider,
            )
            analyses.append(res)
            if res.status == "retrieval_error":
                return analyses, [], False, res.manual_review_reason or "Policy RAG retrieval error"
            refs.extend(res.policy_references)
            combined_text_parts.extend(chunk.content.lower() for chunk in res.supporting_evidence)

        combined_text = " ".join(combined_text_parts)
        preserves_window = (
            "30 calendar days" in combined_text and "7 calendar days" in combined_text
        ) or ("7 calendar days" in combined_text and is_damage_claim)
        return analyses, _dedupe_policy_refs(refs), preserves_window, None

    def _execute(self, context: AgentContext) -> EvidenceAgentResult:
        combined_claim_text = context.refund_reason.lower()
        if context.customer_message:
            combined_claim_text = f"{combined_claim_text} {context.customer_message.lower()}"

        is_damage_claim = any(kw in combined_claim_text for kw in _DAMAGE_CLAIM_KEYWORDS)
        requires_packaging = any(
            kw in combined_claim_text for kw in _PACKAGING_RELEVANT_KEYWORDS
        ) or (
            context.submitted_evidence is not None
            and context.submitted_evidence.delivery_notes is not None
            and any(
                kw in context.submitted_evidence.delivery_notes.lower()
                for kw in ("damaged box", "crushed", "torn", "opened", "carrier")
            )
        )

        analyses, policy_refs, preserves_window, retrieval_err = self._retrieve_evidence_policies(
            is_damage_claim=is_damage_claim
        )
        if retrieval_err is not None:
            return EvidenceAgentResult(
                agent_name="evidence_verification",
                status="unavailable",
                evidence_status="unknown",
                missing_items=[],
                evidence_relevant=None,
                evidence_findings=[
                    "Policy RAG retrieval failed while loading POL-EVD-004 / POL-DMG-003 requirements."
                ],
                policy_references=[],
                recommended_action="manual_review_required",
                image_contents_verified=False,
                preserves_window_distinction=False,
                reasoning=(
                    "Policy retrieval failed; evidence policy rules cannot be fabricated "
                    "and authorized manual review is required."
                ),
                confidence=0.0,
                risk_signals=["evidence_policy_retrieval_error"],
                findings={"retrieval_error": retrieval_err, "image_contents_verified": False},
                error=AgentErrorInfo(
                    error_type="PolicyRetrievalError",
                    message=retrieval_err[:300],
                    recoverable=True,
                ),
                requires_human_review=True,
                can_auto_approve=False,
                can_execute_refund=False,
            )

        has_policy_grounding = len(policy_refs) > 0
        cited_policy_ids = sorted({ref.policy_id for ref in policy_refs})

        missing_items: list[str] = []
        evidence_findings: list[str] = []
        risk_signals: list[str] = []

        if not has_policy_grounding:
            evidence_findings.append(
                "No policy chunks were retrieved from the vector store; deterministic verification checks "
                "ran without fabricating policy citations."
            )
            risk_signals.append("insufficient_evidence_policy_grounding")

        # 1. Order & Payment verification status (POL-EVD-004 Section 2)
        order_ver = context.order_verification
        payment_ver = context.payment_verification

        if order_ver is None:
            missing_items.append("order_verification")
            evidence_findings.append(
                "Order verification result is missing from context; cannot confirm customer/order ownership."
            )
            risk_signals.append("missing_order_verification")
        elif not order_ver.is_verified:
            missing_items.append("verified_order")
            evidence_findings.append(
                f"Order verification failed ({order_ver.failure_code or 'UNVERIFIED'}): {order_ver.message}"
            )
            risk_signals.append("order_verification_failed")
        else:
            evidence_findings.append(
                f"Order {order_ver.order_id} and customer ownership verified."
            )

        if payment_ver is None:
            missing_items.append("payment_verification")
            evidence_findings.append(
                "Payment verification result is missing from context; cannot confirm settled payment."
            )
            risk_signals.append("missing_payment_verification")
        elif not payment_ver.is_verified:
            missing_items.append("verified_payment")
            evidence_findings.append(
                f"Payment verification failed ({payment_ver.failure_code or 'UNVERIFIED'}): {payment_ver.message}"
            )
            risk_signals.append("payment_verification_failed")
        else:
            evidence_findings.append(
                f"Payment transaction {payment_ver.transaction_id} verified as settled."
            )

        # 2. Issue description completeness (POL-EVD-004 Section 3.1)
        if _is_vague_description(context):
            missing_items.append("detailed_issue_description")
            evidence_findings.append(
                "Issue description is too brief or generic; a specific explanation of the problem is needed."
            )
            risk_signals.append("incomplete_issue_description")
        else:
            evidence_findings.append("Customer issue description provided.")

        # 3. Submitted evidence metadata checks (POL-EVD-004 Sections 3-5, POL-DMG-003 Sections 2-5)
        evidence = context.submitted_evidence
        suspicious = False
        inconclusive = False
        relevant: bool | None = True

        if evidence is None:
            missing_items.append("submitted_evidence_metadata")
            if is_damage_claim:
                missing_items.append("product_photographs")
            if requires_packaging:
                missing_items.append("delivery_or_packaging_evidence")
            evidence_findings.append(
                "No submitted evidence metadata was provided; missing evidence requires customer request or manual review."
            )
            risk_signals.append("missing_submitted_evidence")
            relevant = None
        else:
            metadata_text = " ".join(
                list(evidence.photo_descriptions)
                + ([evidence.delivery_notes] if evidence.delivery_notes else [])
                + ([evidence.item_category] if evidence.item_category else [])
            ).lower()

            if evidence.evidence_matches_order is False:
                suspicious = True
                relevant = False
                evidence_findings.append(
                    "Submitted evidence metadata does not match the referenced order."
                )
                risk_signals.append("evidence_order_mismatch")

            matched_suspicious = [m for m in _SUSPICIOUS_MARKERS if m in metadata_text]
            if matched_suspicious:
                suspicious = True
                relevant = False
                evidence_findings.append(
                    f"Submitted evidence contains mismatched or suspicious indicators: {', '.join(matched_suspicious)}."
                )
                risk_signals.append("suspicious_or_mismatched_evidence")

            matched_inconclusive = [m for m in _INCONCLUSIVE_MARKERS if m in metadata_text]
            if matched_inconclusive:
                inconclusive = True
                if relevant is True:
                    relevant = None
                evidence_findings.append(
                    f"Submitted evidence descriptions indicate inconclusive quality ({', '.join(matched_inconclusive)})."
                )
                risk_signals.append("inconclusive_evidence_quality")

            if evidence.has_photos:
                evidence_findings.append(
                    "Customer photo metadata is present, but actual image contents have NOT been verified."
                )
                if not evidence.photo_descriptions:
                    inconclusive = True
                    if relevant is True:
                        relevant = None
                    evidence_findings.append(
                        "Photos were marked present without descriptive metadata; visual verification requires human review."
                    )
                    risk_signals.append("unannotated_photo_evidence")
                else:
                    # Relevance check between photo descriptions and issue/category context
                    claim_tokens = _extract_meaningful_tokens(combined_claim_text)
                    if evidence.item_category:
                        claim_tokens |= _extract_meaningful_tokens(evidence.item_category)
                    photo_tokens = _extract_meaningful_tokens(" ".join(evidence.photo_descriptions))
                    if claim_tokens and photo_tokens and not (claim_tokens & photo_tokens):
                        # Lack of shared vocabulary may reflect wording differences or off-topic photos; mark inconclusive unless explicitly mismatched.
                        if not suspicious:
                            inconclusive = True
                            if relevant is True:
                                relevant = None
                            evidence_findings.append(
                                "Photo description wording does not clearly reference the claimed item or defect; manual relevance review needed."
                            )
                            risk_signals.append("unclear_evidence_relevance")
            elif is_damage_claim:
                missing_items.append("product_photographs")
                evidence_findings.append(
                    "Product photographs are missing for a damaged, defective, or incorrect item claim; "
                    "per POL-DMG-003 and POL-EVD-004, request evidence or route to manual review rather than rejecting."
                )
                risk_signals.append("missing_damage_photographs")

            if requires_packaging and not evidence.has_packaging_evidence:
                missing_items.append("delivery_or_packaging_evidence")
                evidence_findings.append(
                    "Delivery or packaging evidence is missing for a transit/packaging/fulfillment claim."
                )
                risk_signals.append("missing_packaging_evidence")

            if is_damage_claim and evidence.days_since_issue_reported is not None:
                if evidence.days_since_issue_reported > 7:
                    inconclusive = True
                    evidence_findings.append(
                        f"Damage/defect was reported {evidence.days_since_issue_reported} calendar days after delivery, "
                        "outside the 7-calendar-day damaged-item reporting window (distinct from the 30-day standard window); "
                        "manual review is required."
                    )
                    risk_signals.append("late_damage_report_manual_review")
                else:
                    evidence_findings.append(
                        f"Damage/defect reported within the 7-calendar-day reporting window ({evidence.days_since_issue_reported} days)."
                    )

        # Determine final structured evidence_status, agent status, and recommended_action.
        verification_failed = bool(
            (order_ver is not None and not order_ver.is_verified)
            or (payment_ver is not None and not payment_ver.is_verified)
        )

        if suspicious:
            evidence_status: EvidenceStatus = "mismatched_or_suspicious"
            agent_status = "manual_review_required"
            recommended_action: EvidenceRecommendedAction = "manual_review_required"
            reasoning = (
                "Submitted evidence appears mismatched or suspicious against order metadata; "
                "requires authorized human review and must not be auto-approved."
            )
            confidence = 0.85
        elif verification_failed:
            evidence_status = "missing_evidence"
            agent_status = "manual_review_required"
            recommended_action = "manual_review_required"
            reasoning = (
                "Mandatory order or payment verification failed; per POL-EVD-004, the request "
                "cannot proceed to approval and requires manual review."
            )
            confidence = 0.9
        elif "product_photographs" in missing_items or "delivery_or_packaging_evidence" in missing_items or "detailed_issue_description" in missing_items or "submitted_evidence_metadata" in missing_items:
            evidence_status = "missing_evidence"
            agent_status = "manual_review_required"
            recommended_action = "request_customer_evidence"
            reasoning = (
                f"Required evidence item(s) missing ({', '.join(missing_items)}); "
                "missing evidence must result in an evidence request or manual review, never automatic rejection."
            )
            confidence = 0.82
        elif missing_items:
            evidence_status = "missing_evidence"
            agent_status = "manual_review_required"
            recommended_action = "manual_review_required"
            reasoning = (
                f"Verification context item(s) missing ({', '.join(missing_items)}); "
                "manual human review is required before proceeding."
            )
            confidence = 0.75
        elif inconclusive:
            evidence_status = "inconclusive"
            agent_status = "manual_review_required"
            recommended_action = "manual_review_required"
            reasoning = (
                "Available evidence metadata is inconclusive or timing requires exception review; "
                "authorized human review is required."
            )
            confidence = 0.7
        elif not has_policy_grounding:
            evidence_status = "unknown"
            agent_status = "insufficient_evidence"
            recommended_action = "manual_review_required"
            reasoning = (
                "Policy RAG returned insufficient evidence for POL-EVD-004 / POL-DMG-003; "
                "cannot certify evidence sufficiency without policy grounding."
            )
            confidence = 0.4
        else:
            evidence_status = "sufficient"
            agent_status = "completed"
            recommended_action = "proceed_to_review"
            reasoning = (
                "Order/payment verification and submitted evidence metadata satisfy documentation checks "
                "for human review. Note: actual photo image contents have not been visually verified."
            )
            confidence = 0.88

        findings: dict[str, Any] = {
            "evidence_status": evidence_status,
            "recommended_action": recommended_action,
            "missing_items": missing_items,
            "evidence_relevant": relevant,
            "image_contents_verified": False,
            "cited_policy_ids": cited_policy_ids,
            "preserves_window_distinction": preserves_window,
            "makes_eligibility_decision": False,
            "policy_analysis_statuses": [a.status for a in analyses],
        }

        return EvidenceAgentResult(
            agent_name="evidence_verification",
            status=agent_status,
            evidence_status=evidence_status,
            missing_items=missing_items,
            evidence_relevant=relevant,
            evidence_findings=evidence_findings,
            policy_references=policy_refs,
            recommended_action=recommended_action,
            image_contents_verified=False,
            preserves_window_distinction=preserves_window,
            reasoning=reasoning,
            confidence=confidence,
            risk_signals=risk_signals,
            findings=findings,
            error=None,
            requires_human_review=True,
            can_auto_approve=False,
            can_execute_refund=False,
        )


def run_evidence_verification_agent(
    context: AgentContext,
    vector_store: PolicyVectorStore | None = None,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY_THRESHOLD,
) -> EvidenceAgentResult:
    """Execute EvidenceVerificationAgent safely for an immutable AgentContext."""

    agent = EvidenceVerificationAgent(
        vector_store=vector_store,
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_provider=embedding_provider,
        top_k=top_k,
        min_similarity=min_similarity,
    )
    result = agent.run(context)
    if isinstance(result, EvidenceAgentResult):
        return result
    return EvidenceAgentResult(
        agent_name="evidence_verification",
        status=result.status,
        evidence_status="unknown",
        recommended_action="manual_review_required",
        reasoning=result.reasoning,
        confidence=result.confidence,
        risk_signals=result.risk_signals,
        findings=result.findings,
        error=result.error,
        requires_human_review=True,
        can_auto_approve=False,
        can_execute_refund=False,
    )
