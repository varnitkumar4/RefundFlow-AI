import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.rag.embeddings import EmbeddingProvider, validate_query_text
from src.rag.policy_retriever import (
    DEFAULT_MIN_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    PolicyEvidenceChunk,
    PolicyRetrievalResult,
    PolicyRetriever,
)
from src.rag.vector_store import PolicyVectorStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

_WORD_PATTERN = re.compile(r"[a-z0-9]+")
_DAY_WINDOW_PATTERN = re.compile(r"\b(\d+)\s+calendar\s+days?\b", re.IGNORECASE)

PolicyAnalysisStatus = Literal[
    "supported",
    "insufficient_evidence",
    "manual_review_required",
    "retrieval_error",
]


class PolicyFinding(BaseModel):
    """Single policy finding strictly linked to a retrieved evidence chunk."""

    finding_id: str
    statement_type: Literal["direct_policy_statement", "grounded_interpretation"]
    statement: str
    policy_id: str
    version: str
    source_filename: str
    section_title: str
    chunk_id: str
    quotation: str
    similarity_score: float


class PolicyReference(BaseModel):
    """Source attribution metadata for a policy chunk cited in analysis."""

    policy_id: str
    version: str
    effective_date: str
    source_filename: str
    section_title: str
    heading_path: str
    chunk_id: str


class PolicyConflict(BaseModel):
    """Represents a detected version conflict, contradiction, or metadata integrity issue."""

    conflict_type: str
    description: str
    chunk_ids: list[str] = Field(default_factory=list)


class PolicyAnalysisResult(BaseModel):
    """Structured, grounded policy analysis output (never approves or executes refunds)."""

    status: PolicyAnalysisStatus
    query: str
    summary: str
    policy_findings: list[PolicyFinding] = Field(default_factory=list)
    supporting_evidence: list[PolicyEvidenceChunk] = Field(default_factory=list)
    policy_references: list[PolicyReference] = Field(default_factory=list)
    conflicts: list[PolicyConflict] = Field(default_factory=list)
    confidence: float = 0.0
    requires_human_review: bool = True
    manual_review_reason: str | None = None
    insufficient_evidence: bool = False
    can_auto_approve: bool = False
    can_execute_refund: bool = False


def _extract_verbatim_quotation(content: str, query_tokens: set[str]) -> str:
    """Select the highest-overlap verbatim line(s) from chunk content without altering text."""

    lines = [
        line.strip()
        for line in content.split("\n")
        if line.strip() and not line.strip().startswith("#")
    ]
    if not lines:
        lines = [line.strip() for line in content.split("\n") if line.strip()]
    if not lines:
        return content.strip()[:300]

    scored: list[tuple[int, int, str]] = []
    for idx, line in enumerate(lines):
        line_tokens = set(_WORD_PATTERN.findall(line.lower()))
        overlap = len(query_tokens & line_tokens)
        scored.append((overlap, -idx, line))

    scored.sort(reverse=True)
    best_line = scored[0][2]
    return best_line[:400]


def _is_scoped_standard_vs_exclusion_pair(
    prohibitive_chunk: PolicyEvidenceChunk,
    permissive_chunk: PolicyEvidenceChunk,
) -> bool:
    """Return True when both chunks share an active policy_id+version and pair a general
    baseline standard-return rule against an explicit standard-return exclusion carve-out."""

    if not prohibitive_chunk.policy_id or prohibitive_chunk.policy_id != permissive_chunk.policy_id:
        return False
    if not prohibitive_chunk.version or prohibitive_chunk.version != permissive_chunk.version:
        return False

    p_lower = prohibitive_chunk.content.lower()
    a_lower = permissive_chunk.content.lower()
    is_standard_baseline = "qualify for a full standard refund" in a_lower or (
        "standard return" in permissive_chunk.section_title.lower()
        and "generally" in a_lower
    )
    is_exclusion_carve_out = (
        "excluded from standard returns" in p_lower
        or "non-refundable under standard return conditions" in p_lower
    )
    return is_standard_baseline and is_exclusion_carve_out


def _detect_conflicts(valid_chunks: list[PolicyEvidenceChunk]) -> list[PolicyConflict]:
    """Detect policy version conflicts and contradictory statements across retrieved chunks."""

    conflicts: list[PolicyConflict] = []

    # 1. Version mismatch for the same policy_id
    versions_by_policy: dict[str, list[PolicyEvidenceChunk]] = {}
    for chunk in valid_chunks:
        versions_by_policy.setdefault(chunk.policy_id, []).append(chunk)

    for pid, group in versions_by_policy.items():
        distinct_versions = sorted({c.version for c in group if c.version})
        if len(distinct_versions) > 1:
            conflicts.append(
                PolicyConflict(
                    conflict_type="conflicting_policy_versions",
                    description=(
                        f"Policy '{pid}' appeared with multiple conflicting versions "
                        f"({', '.join(distinct_versions)}) in retrieved evidence."
                    ),
                    chunk_ids=[c.chunk_id for c in group],
                )
            )

    # 2. Direct opposing refundability claims across retrieved chunks
    prohibitive_chunks: list[PolicyEvidenceChunk] = []
    permissive_chunks: list[PolicyEvidenceChunk] = []
    for chunk in valid_chunks:
        lower = chunk.content.lower()
        is_exception_section = "exception" in chunk.section_title.lower() or "seller responsibility" in lower
        has_prohibitive = any(
            phrase in lower
            for phrase in (
                "non-refundable",
                "strictly non-refundable",
                "not eligible for refund",
                "ineligible for refund",
                "excluded from standard returns",
            )
        )
        has_permissive = any(
            phrase in lower
            for phrase in (
                "eligible for full refund",
                "fully refundable",
                "always refundable",
                "qualify for a full standard refund",
            )
        )
        if has_prohibitive and not is_exception_section:
            prohibitive_chunks.append(chunk)
        if has_permissive and not is_exception_section:
            permissive_chunks.append(chunk)

    if prohibitive_chunks and permissive_chunks:
        # Check if they conflict on overlapping subject terms without an exception qualifier
        for p_chunk in prohibitive_chunks:
            p_tokens = set(_WORD_PATTERN.findall(p_chunk.content.lower())) - {
                "the",
                "and",
                "for",
                "are",
                "not",
                "with",
                "under",
                "this",
                "policy",
                "refund",
            }
            for a_chunk in permissive_chunks:
                if p_chunk.chunk_id == a_chunk.chunk_id:
                    continue
                if _is_scoped_standard_vs_exclusion_pair(p_chunk, a_chunk):
                    continue
                a_tokens = set(_WORD_PATTERN.findall(a_chunk.content.lower()))
                shared = p_tokens & a_tokens
                if len(shared) >= 2:
                    conflicts.append(
                        PolicyConflict(
                            conflict_type="contradictory_policy_statements",
                            description=(
                                f"Retrieved chunks '{p_chunk.chunk_id}' ({p_chunk.policy_id}) and "
                                f"'{a_chunk.chunk_id}' ({a_chunk.policy_id}) contain potentially "
                                "contradictory eligibility statements requiring human review."
                            ),
                            chunk_ids=[p_chunk.chunk_id, a_chunk.chunk_id],
                        )
                    )
                    break

    # 3. Conflicting day-window numbers within the same policy scope (excluding known 30d vs 7d split)
    standard_window_days: dict[str, list[PolicyEvidenceChunk]] = {}
    for chunk in valid_chunks:
        lower = chunk.content.lower()
        if "standard refund" in lower or "standard return" in lower:
            for match in _DAY_WINDOW_PATTERN.findall(lower):
                standard_window_days.setdefault(match, []).append(chunk)

    if len(standard_window_days) > 1:
        all_ids = sorted(
            {c.chunk_id for group in standard_window_days.values() for c in group}
        )
        conflicts.append(
            PolicyConflict(
                conflict_type="conflicting_refund_windows",
                description=(
                    "Retrieved standard-refund chunks cite conflicting calendar-day windows "
                    f"({', '.join(sorted(standard_window_days.keys()))} days)."
                ),
                chunk_ids=all_ids,
            )
        )

    return conflicts


class PolicyAnalyzer:
    """Produces deterministic, citation-backed policy analysis from retrieved ChromaDB evidence.

    This analyzer never fabricates policy rules, never approves refunds, and never executes payments.
    """

    def __init__(self, retriever: PolicyRetriever | None = None) -> None:
        self._retriever = retriever

    def _get_retriever(
        self,
        vector_store: PolicyVectorStore | None = None,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> PolicyRetriever:
        if self._retriever is not None:
            return self._retriever
        return PolicyRetriever(
            vector_store=vector_store,
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_provider=embedding_provider,
        )

    def analyze(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float = DEFAULT_MIN_SIMILARITY_THRESHOLD,
        policy_id: str | None = None,
        source_filename: str | None = None,
        version: str | None = None,
        vector_store: PolicyVectorStore | None = None,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> PolicyAnalysisResult:
        """Retrieve relevant policy evidence and produce a structured, grounded analysis."""

        cleaned_query = validate_query_text(query)
        retriever = self._get_retriever(
            vector_store=vector_store,
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_provider=embedding_provider,
        )

        retrieval: PolicyRetrievalResult = retriever.retrieve(
            query=cleaned_query,
            top_k=top_k,
            min_similarity=min_similarity,
            policy_id=policy_id,
            source_filename=source_filename,
            version=version,
        )

        if retrieval.status == "retrieval_error":
            return PolicyAnalysisResult(
                status="retrieval_error",
                query=cleaned_query,
                summary=(
                    "Policy retrieval failed due to an underlying vector-store or embedding error. "
                    "No policy rules were invented; human review is required."
                ),
                policy_findings=[],
                supporting_evidence=[],
                policy_references=[],
                conflicts=[],
                confidence=0.0,
                requires_human_review=True,
                manual_review_reason=retrieval.error_message
                or "Policy retrieval service error",
                insufficient_evidence=True,
                can_auto_approve=False,
                can_execute_refund=False,
            )

        if retrieval.status in {"empty_collection", "no_relevant_results"} or not retrieval.evidence:
            reason = (
                "Policy collection is empty; no policy evidence is indexed."
                if retrieval.status == "empty_collection"
                else "No indexed policy chunks met the minimum relevance threshold."
            )
            return PolicyAnalysisResult(
                status="insufficient_evidence",
                query=cleaned_query,
                summary=(
                    f"{reason} Insufficient policy information to make a rule determination; "
                    "human review is required."
                ),
                policy_findings=[],
                supporting_evidence=[],
                policy_references=[],
                conflicts=[],
                confidence=0.0,
                requires_human_review=True,
                manual_review_reason=reason,
                insufficient_evidence=True,
                can_auto_approve=False,
                can_execute_refund=False,
            )

        valid_chunks = [c for c in retrieval.evidence if c.has_valid_metadata]
        invalid_meta_chunks = [c for c in retrieval.evidence if not c.has_valid_metadata]

        if not valid_chunks:
            return PolicyAnalysisResult(
                status="manual_review_required",
                query=cleaned_query,
                summary=(
                    "Retrieved policy chunks lack required source metadata (policy_id, "
                    "source_filename, or section_title). Cannot cite reliable policy sources; "
                    "manual human review is required."
                ),
                policy_findings=[],
                supporting_evidence=retrieval.evidence,
                policy_references=[],
                conflicts=[
                    PolicyConflict(
                        conflict_type="missing_source_metadata",
                        description="All retrieved chunks are missing required source metadata.",
                        chunk_ids=[c.chunk_id for c in invalid_meta_chunks],
                    )
                ],
                confidence=0.0,
                requires_human_review=True,
                manual_review_reason="Retrieved chunks lack required source provenance metadata",
                insufficient_evidence=True,
                can_auto_approve=False,
                can_execute_refund=False,
            )

        query_tokens = set(_WORD_PATTERN.findall(cleaned_query.lower()))
        findings: list[PolicyFinding] = []
        references: list[PolicyReference] = []
        seen_ref_ids: set[str] = set()

        for idx, chunk in enumerate(valid_chunks, start=1):
            quotation = _extract_verbatim_quotation(chunk.content, query_tokens)
            findings.append(
                PolicyFinding(
                    finding_id=f"F-{idx:02d}",
                    statement_type="direct_policy_statement",
                    statement=(
                        f"Policy {chunk.policy_id} (v{chunk.version or 'unknown'}, "
                        f"section '{chunk.section_title}') states: \"{quotation}\""
                    ),
                    policy_id=chunk.policy_id,
                    version=chunk.version,
                    source_filename=chunk.source_filename,
                    section_title=chunk.section_title,
                    chunk_id=chunk.chunk_id,
                    quotation=quotation,
                    similarity_score=chunk.similarity_score,
                )
            )
            if chunk.chunk_id not in seen_ref_ids:
                seen_ref_ids.add(chunk.chunk_id)
                references.append(
                    PolicyReference(
                        policy_id=chunk.policy_id,
                        version=chunk.version,
                        effective_date=chunk.effective_date,
                        source_filename=chunk.source_filename,
                        section_title=chunk.section_title,
                        heading_path=chunk.heading_path,
                        chunk_id=chunk.chunk_id,
                    )
                )

        # Distinguish general 30-day window vs. 7-day damaged-item reporting window if both appear
        thirty_day_chunks = [
            c for c in valid_chunks if "30 calendar days" in c.content.lower()
        ]
        seven_day_chunks = [
            c for c in valid_chunks if "7 calendar days" in c.content.lower()
        ]
        if thirty_day_chunks and seven_day_chunks:
            gen_chunk = thirty_day_chunks[0]
            dmg_chunk = seven_day_chunks[0]
            findings.append(
                PolicyFinding(
                    finding_id=f"F-{len(findings) + 1:02d}",
                    statement_type="grounded_interpretation",
                    statement=(
                        f"The 30-calendar-day standard refund window ({gen_chunk.policy_id}) "
                        f"and the 7-calendar-day reporting window for visible damage, defects, "
                        f"or incorrect items ({dmg_chunk.policy_id}) apply to distinct scopes and "
                        "should be evaluated separately by a human reviewer."
                    ),
                    policy_id=dmg_chunk.policy_id,
                    version=dmg_chunk.version,
                    source_filename=dmg_chunk.source_filename,
                    section_title=dmg_chunk.section_title,
                    chunk_id=dmg_chunk.chunk_id,
                    quotation=_extract_verbatim_quotation(dmg_chunk.content, query_tokens),
                    similarity_score=dmg_chunk.similarity_score,
                )
            )

        conflicts = _detect_conflicts(valid_chunks)
        if invalid_meta_chunks:
            conflicts.append(
                PolicyConflict(
                    conflict_type="partial_missing_metadata",
                    description=(
                        f"{len(invalid_meta_chunks)} retrieved chunk(s) lacked complete metadata "
                        "and were excluded from direct policy citations."
                    ),
                    chunk_ids=[c.chunk_id for c in invalid_meta_chunks],
                )
            )

        top_confidence = round(max(c.similarity_score for c in valid_chunks), 4)

        if conflicts:
            conflict_summary = "; ".join(c.description for c in conflicts)
            return PolicyAnalysisResult(
                status="manual_review_required",
                query=cleaned_query,
                summary=(
                    f"Retrieved {len(valid_chunks)} attributed policy chunk(s), but detected "
                    f"conflicts or metadata gaps requiring manual human review: {conflict_summary}"
                ),
                policy_findings=findings,
                supporting_evidence=valid_chunks,
                policy_references=references,
                conflicts=conflicts,
                confidence=round(min(top_confidence, 0.49), 4),
                requires_human_review=True,
                manual_review_reason=conflict_summary,
                insufficient_evidence=False,
                can_auto_approve=False,
                can_execute_refund=False,
            )

        policy_ids_cited = sorted({r.policy_id for r in references})
        return PolicyAnalysisResult(
            status="supported",
            query=cleaned_query,
            summary=(
                f"Retrieved {len(valid_chunks)} grounded policy chunk(s) from "
                f"{', '.join(policy_ids_cited)}. Findings are advisory recommendations only "
                "and require authorized human review before any refund approval or execution."
            ),
            policy_findings=findings,
            supporting_evidence=valid_chunks,
            policy_references=references,
            conflicts=[],
            confidence=top_confidence,
            requires_human_review=True,
            manual_review_reason=None,
            insufficient_evidence=False,
            can_auto_approve=False,
            can_execute_refund=False,
        )


def analyze_policy_query(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY_THRESHOLD,
    policy_id: str | None = None,
    source_filename: str | None = None,
    version: str | None = None,
    vector_store: PolicyVectorStore | None = None,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> PolicyAnalysisResult:
    """Analyze a refund policy query against ChromaDB evidence without fabricating rules."""

    analyzer = PolicyAnalyzer()
    return analyzer.analyze(
        query=query,
        top_k=top_k,
        min_similarity=min_similarity,
        policy_id=policy_id,
        source_filename=source_filename,
        version=version,
        vector_store=vector_store,
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_provider=embedding_provider,
    )
