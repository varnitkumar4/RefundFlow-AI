from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.orm import Session

from src.agents.aggregator import (
    AggregatedAgentAnalysis,
    aggregate_agent_results,
    collect_agent_results_from_state,
)
from src.agents.base import (
    AGENT_STATE_KEYS,
    AgentContext,
    AgentName,
    BaseAgentResult,
)
from src.agents.duplicate_refund_agent import DuplicateRefundAgent
from src.agents.evidence_verification_agent import EvidenceVerificationAgent
from src.agents.fraud_detection_agent import FraudDetectionAgent
from src.agents.llm import AgentLLM
from src.agents.policy_rag_agent import PolicyRAGAgent
from src.agents.sentiment_analysis_agent import SentimentAnalysisAgent
from src.database.connection import SessionLocal
from src.graph.nodes.parallel_agents import (
    AgentRunner,
    aggregate_analysis_node,
    make_duplicate_refund_check_node,
    make_evidence_verification_node,
    make_fraud_detection_node,
    make_policy_retrieval_node,
    make_sentiment_analysis_node,
    map_aggregated_analysis_to_eligibility_inputs,
)
from src.graph.state import (
    EligibilityInputRecommendation,
    GraphErrorEntry,
    RefundAgentGraphState,
    create_initial_graph_state,
)
from src.config.settings import settings
from src.rag.embeddings import EmbeddingProvider
from src.rag.policy_retriever import DEFAULT_MIN_SIMILARITY_THRESHOLD, DEFAULT_TOP_K
from src.rag.vector_store import PolicyVectorStore
from src.utils.logger import get_logger, sanitize_exception_message

logger = get_logger(__name__)

PARALLEL_AGENT_NODE_NAMES: tuple[str, ...] = (
    "policy_retrieval_node",
    "fraud_detection_node",
    "sentiment_analysis_node",
    "duplicate_refund_check_node",
    "evidence_verification_node",
)

AGGREGATE_NODE_NAME = "aggregate_analysis_node"


class ParallelAgentExecutionResult(BaseModel):
    """Structured result returned by `run_parallel_agent_analysis()`.

    Advisory analysis only: never approves, rejects, or executes refunds.
    """

    model_config = ConfigDict(extra="forbid")

    agent_context: AgentContext
    agent_results: dict[AgentName, BaseAgentResult] = Field(default_factory=dict)
    aggregated_analysis: AggregatedAgentAnalysis
    eligibility_recommendation: EligibilityInputRecommendation
    graph_errors: list[GraphErrorEntry] = Field(default_factory=list)
    executed_nodes: list[str] = Field(default_factory=list)
    state: dict[str, Any] = Field(default_factory=dict)
    requires_human_review: bool = True
    can_auto_approve: Literal[False] = False
    can_execute_refund: Literal[False] = False

    @model_validator(mode="after")
    def _enforce_execution_safety(self) -> "ParallelAgentExecutionResult":
        if self.can_auto_approve is not False:
            raise ValueError(
                "ParallelAgentExecutionResult cannot set can_auto_approve=True"
            )
        if self.can_execute_refund is not False:
            raise ValueError(
                "ParallelAgentExecutionResult cannot set can_execute_refund=True"
            )
        if not self.requires_human_review:
            raise ValueError(
                "ParallelAgentExecutionResult must always require human review"
            )
        return self


class _UnavailableSharedVectorStore:
    """Fail-closed shared vector store sentinel returned when shared pre-init fails.

    Ensures `PolicyRAGAgent` and `EvidenceVerificationAgent` receive a non-None
    `vector_store` handle so neither agent falls back to independently calling
    `PolicyVectorStore()` / `chromadb.PersistentClient()` across parallel nodes.
    """

    def __init__(self, collection_name: str, error_type: str, error_message: str) -> None:
        self.collection_name = collection_name
        self._error_type = error_type
        self._error_message = error_message

    def _raise_unavailable(self) -> None:
        raise RuntimeError(
            f"Shared PolicyVectorStore initialization failed ({self._error_type}): "
            f"{self._error_message}"
        )

    def get_stats(self) -> Any:
        self._raise_unavailable()

    def search(self, *args: Any, **kwargs: Any) -> Any:
        self._raise_unavailable()


def _resolve_shared_vector_store(
    vector_store: PolicyVectorStore | None,
    persist_directory: str | Path | None,
    collection_name: str | None,
    embedding_provider: EmbeddingProvider | None,
    needs_rag: bool,
) -> Any | None:
    if not needs_rag:
        return vector_store
    if vector_store is not None:
        return vector_store
    # Always pre-initialize one shared PolicyVectorStore up front so parallel RAG nodes
    # (policy_retrieval_node & evidence_verification_node) never concurrently initialize
    # ChromaDB PersistentClient or duplicate-load Hugging Face weights.
    try:
        return PolicyVectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_provider=embedding_provider,
        )
    except Exception as exc:
        resolved_col = (collection_name or settings.CHROMA_POLICY_COLLECTION).strip() or "unknown"
        safe_msg = sanitize_exception_message(exc, max_length=200)
        logger.error(
            "Shared PolicyVectorStore initialization failed (%s); wiring fail-closed shared sentinel "
            "for collection '%s' so parallel RAG agents do not independently initialize ChromaDB.",
            type(exc).__name__,
            resolved_col,
        )
        return _UnavailableSharedVectorStore(
            collection_name=resolved_col,
            error_type=type(exc).__name__,
            error_message=safe_msg,
        )


def build_agent_graph(
    policy_agent: AgentRunner | None = None,
    fraud_agent: AgentRunner | None = None,
    sentiment_agent: AgentRunner | None = None,
    duplicate_agent: AgentRunner | None = None,
    evidence_agent: AgentRunner | None = None,
    vector_store: PolicyVectorStore | None = None,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY_THRESHOLD,
    session_factory: Callable[[], Session] | None = SessionLocal,
    llm_client: AgentLLM | None = None,
) -> Any:
    """Build and compile the parallel five-agent LangGraph StateGraph.

    Topology:
        START -> [5 parallel agent nodes] -> aggregate_analysis_node -> END
    """

    needs_default_rag = policy_agent is None or evidence_agent is None
    resolved_store = _resolve_shared_vector_store(
        vector_store=vector_store,
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_provider=embedding_provider,
        needs_rag=needs_default_rag,
    )

    resolved_policy_agent: AgentRunner = (
        policy_agent
        if policy_agent is not None
        else PolicyRAGAgent(
            vector_store=resolved_store,
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_provider=embedding_provider,
            top_k=top_k,
            min_similarity=min_similarity,
        )
    )
    resolved_fraud_agent: AgentRunner = (
        fraud_agent
        if fraud_agent is not None
        else FraudDetectionAgent(
            session_factory=session_factory,
            llm_client=llm_client,
        )
    )
    resolved_sentiment_agent: AgentRunner = (
        sentiment_agent
        if sentiment_agent is not None
        else SentimentAnalysisAgent(llm_client=llm_client)
    )
    resolved_duplicate_agent: AgentRunner = (
        duplicate_agent
        if duplicate_agent is not None
        else DuplicateRefundAgent(
            session_factory=(
                session_factory if session_factory is not None else SessionLocal
            ),
        )
    )
    resolved_evidence_agent: AgentRunner = (
        evidence_agent
        if evidence_agent is not None
        else EvidenceVerificationAgent(
            vector_store=resolved_store,
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_provider=embedding_provider,
            top_k=top_k,
            min_similarity=min_similarity,
        )
    )

    builder = StateGraph(RefundAgentGraphState)

    builder.add_node(
        "policy_retrieval_node", make_policy_retrieval_node(resolved_policy_agent)
    )
    builder.add_node(
        "fraud_detection_node", make_fraud_detection_node(resolved_fraud_agent)
    )
    builder.add_node(
        "sentiment_analysis_node",
        make_sentiment_analysis_node(resolved_sentiment_agent),
    )
    builder.add_node(
        "duplicate_refund_check_node",
        make_duplicate_refund_check_node(resolved_duplicate_agent),
    )
    builder.add_node(
        "evidence_verification_node",
        make_evidence_verification_node(resolved_evidence_agent),
    )
    builder.add_node(AGGREGATE_NODE_NAME, aggregate_analysis_node)

    for node_name in PARALLEL_AGENT_NODE_NAMES:
        builder.add_edge(START, node_name)
        builder.add_edge(node_name, AGGREGATE_NODE_NAME)

    builder.add_edge(AGGREGATE_NODE_NAME, END)

    compiled = builder.compile()
    logger.info(
        "Compiled parallel LangGraph agent workflow with %d fan-out nodes -> '%s'",
        len(PARALLEL_AGENT_NODE_NAMES),
        AGGREGATE_NODE_NAME,
    )
    return compiled


def run_parallel_agent_analysis(
    context: AgentContext | dict[str, Any],
    compiled_graph: Any | None = None,
    policy_agent: AgentRunner | None = None,
    fraud_agent: AgentRunner | None = None,
    sentiment_agent: AgentRunner | None = None,
    duplicate_agent: AgentRunner | None = None,
    evidence_agent: AgentRunner | None = None,
    vector_store: PolicyVectorStore | None = None,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY_THRESHOLD,
    session_factory: Callable[[], Session] | None = SessionLocal,
    llm_client: AgentLLM | None = None,
) -> ParallelAgentExecutionResult:
    """Execute all five agents in parallel via LangGraph and return aggregated analysis."""

    initial_state = create_initial_graph_state(context)
    validated_context = initial_state["agent_context"]

    graph = (
        compiled_graph
        if compiled_graph is not None
        else build_agent_graph(
            policy_agent=policy_agent,
            fraud_agent=fraud_agent,
            sentiment_agent=sentiment_agent,
            duplicate_agent=duplicate_agent,
            evidence_agent=evidence_agent,
            vector_store=vector_store,
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_provider=embedding_provider,
            top_k=top_k,
            min_similarity=min_similarity,
            session_factory=session_factory,
            llm_client=llm_client,
        )
    )

    try:
        final_state: dict[str, Any] = graph.invoke(initial_state)
        collected = collect_agent_results_from_state(final_state)
        aggregated = final_state.get("aggregated_analysis")
        if not isinstance(aggregated, AggregatedAgentAnalysis):
            aggregated = aggregate_agent_results(collected)

        recommendation = final_state.get("eligibility_recommendation")
        if not isinstance(recommendation, EligibilityInputRecommendation):
            recommendation = map_aggregated_analysis_to_eligibility_inputs(aggregated)

        disjoint_state = {
            state_key: final_state.get(state_key)
            for state_key in AGENT_STATE_KEYS.values()
        }

        return ParallelAgentExecutionResult(
            agent_context=validated_context,
            agent_results=collected,
            aggregated_analysis=aggregated,
            eligibility_recommendation=recommendation,
            graph_errors=list(final_state.get("graph_errors") or []),
            executed_nodes=list(final_state.get("executed_nodes") or []),
            state=disjoint_state,
            requires_human_review=True,
            can_auto_approve=False,
            can_execute_refund=False,
        )
    except Exception as exc:
        logger.exception(
            "Graph-level exception during parallel LangGraph execution for order_id=%s",
            validated_context.order_id,
        )
        safe_msg = str(exc).strip()[:300] or "Graph execution error"
        fallback_aggregated = aggregate_agent_results({})
        fallback_recommendation = map_aggregated_analysis_to_eligibility_inputs(
            fallback_aggregated
        )
        return ParallelAgentExecutionResult(
            agent_context=validated_context,
            agent_results={},
            aggregated_analysis=fallback_aggregated,
            eligibility_recommendation=fallback_recommendation,
            graph_errors=[
                GraphErrorEntry(
                    node_name="agent_graph",
                    agent_name=None,
                    error_type=type(exc).__name__,
                    message=safe_msg,
                    recoverable=True,
                )
            ],
            executed_nodes=[],
            state={state_key: None for state_key in AGENT_STATE_KEYS.values()},
            requires_human_review=True,
            can_auto_approve=False,
            can_execute_refund=False,
        )
