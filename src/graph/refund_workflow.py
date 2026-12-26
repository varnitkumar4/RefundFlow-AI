from collections.abc import Callable, Sequence
import logging
from pathlib import Path
import time
from typing import Any, Literal
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.orm import Session

from src.agents.aggregator import AggregatedAgentAnalysis
from src.agents.base import (
    AGENT_STATE_KEYS,
    AgentName,
    BaseAgentResult,
    SubmittedEvidenceMetadata,
)
from src.agents.llm import AgentLLM
from src.database.connection import SessionLocal
from src.database.crud.approval import (
    ReviewerAuthorizer,
    _validate_human_reviewer_identity,
    get_approvals_by_refund_id,
)
from src.graph.agent_graph import build_agent_graph
from src.graph.checkpointer import create_memory_checkpointer
from src.graph.nodes.parallel_agents import AgentRunner
from src.graph.nodes.workflow_stages import (
    MemoryLoaderFn,
    PaymentExecutorFn,
    ProcessRefundFn,
    VerificationFn,
    evidence_collection_node,
    make_audit_closure_node,
    make_calculate_eligibility_node,
    make_human_review_node,
    make_load_customer_memory_node,
    make_manual_reconciliation_handoff_node,
    make_manual_reconciliation_node,
    make_payment_execution_node,
    make_reject_refund_node,
    make_request_customer_evidence_node,
    make_send_notification_node,
    make_update_memory_analytics_node,
    make_verify_order_payment_node,
    prepare_approval_summary_node,
    receive_and_validate_node,
    route_refund_node,
)
from src.graph.state import EligibilityInputRecommendation, GraphErrorEntry
from src.graph.workflow_state import (
    ApprovalReviewSummary,
    EvidenceResumePayload,
    HumanDecisionResumePayload,
    ReconciliationResumePayload,
    RefundWorkflowRequest,
    RefundWorkflowState,
    TrustedRuntimeContext,
    ValidationStageResult,
    WorkflowRoutingDecision,
    WorkflowRuntimeRegistry,
    WorkflowStatus,
    create_initial_workflow_state,
)
from src.memory.customer_memory import CustomerMemorySummary
from src.rag.embeddings import EmbeddingProvider
from src.rag.policy_retriever import DEFAULT_MIN_SIMILARITY_THRESHOLD, DEFAULT_TOP_K
from src.rag.vector_store import PolicyVectorStore
from src.services.approval_service import DEFAULT_REVIEW_QUEUE_ID
from src.services.audit_service import (
    EVENT_APPROVAL_AUTHORIZATION_FAILED,
    record_audit_event,
)
from src.services.manual_reconciliation import ReconciliationCaseResult
from src.services.notification_service import NotificationProvider, NotificationResult
from src.services.payment_gateway import PaymentExecutionResult, PaymentGateway
from src.services.payment_verification import OrderPaymentVerificationResult
from src.services.refund_eligibility import RefundEligibilityResult
from src.services.refund_processing import RefundProcessingResult
from src.services.retry_management import RetryManagementResult
from src.utils.logger import bind_correlation_context, get_logger, log_operation
from src.utils.metrics import metrics_registry

logger = get_logger(__name__)


def _record_workflow_trace(
    *,
    stage: str,
    result: "RefundWorkflowResult",
    duration_ms: float,
    is_submission: bool = False,
) -> None:
    """Emit structured workflow trace logs & low-cardinality metrics safely."""
    try:
        outcome = "interrupted" if result.interrupted else result.workflow_status
        if is_submission:
            metrics_registry.record_workflow_submission(outcome)
        metrics_registry.record_workflow_stage(
            stage=stage,
            outcome=outcome,
            duration_ms=duration_ms,
        )
        if not result.interrupted:
            metrics_registry.record_workflow_completion(
                workflow_status=result.workflow_status,
                routing_decision=result.routing_decision,
            )
        metrics_registry.flush()
        log_operation(
            logger,
            logging.INFO,
            f"Workflow stage '{stage}' completed with status '{result.workflow_status}' (interrupted={result.interrupted})",
            operation=f"workflow:{stage}",
            outcome=outcome,
            duration_ms=duration_ms,
            refund_id=result.refund_id,
            thread_id=result.thread_id,
        )
    except Exception:
        pass

WORKFLOW_PARALLEL_SUBGRAPH_NAME = "parallel_agent_analysis"


class RefundWorkflowResult(BaseModel):
    """Structured output returned across Stages 1–9 of the RefundFlow LangGraph workflow.

    Note: `MemorySaver` provides in-memory thread checkpointing only and is not durable
    across application restarts. Refund execution never occurs without verified human
    approval through `verify_authorized_approval()`.
    """

    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(min_length=1, max_length=128)
    workflow_status: WorkflowStatus
    routing_decision: WorkflowRoutingDecision | None = None
    refund_id: int | None = None
    refund_status: str | None = None
    assigned_reviewer_id: str = "human_review_queue"
    status_message: str
    interrupted: bool = False
    interrupt_payload: Any | None = None
    validation_result: ValidationStageResult | None = None
    verification_result: OrderPaymentVerificationResult | None = None
    agent_results: dict[AgentName, BaseAgentResult] = Field(default_factory=dict)
    aggregated_analysis: AggregatedAgentAnalysis | None = None
    eligibility_recommendation: EligibilityInputRecommendation | None = None
    eligibility_result: RefundEligibilityResult | None = None
    refund_processing_result: RefundProcessingResult | None = None
    approval_summary: ApprovalReviewSummary | None = None
    missing_information: list[str] = Field(default_factory=list)
    human_decision: Literal["approved", "rejected", "need_evidence"] | None = None
    human_reviewer_id: str | None = None
    human_approval_id: int | None = None
    approval_verified: bool = False
    payment_attempts_count: int = 0
    last_payment_result: PaymentExecutionResult | None = None
    last_retry_result: RetryManagementResult | None = None
    requires_manual_reconciliation: bool = False
    gateway_reference: str | None = None
    failure_reason: str | None = None
    reconciliation_case_id: int | None = None
    reconciliation_status: str | None = None
    reconciliation_reason: str | None = None
    reconciliation_case: ReconciliationCaseResult | None = None
    finance_escalated: bool = False
    reconciliation_decision: str | None = None
    notifications_sent: list[NotificationResult] = Field(default_factory=list)
    last_notification_result: NotificationResult | None = None
    notification_delivery_status: str | None = None
    audit_closed: bool = False
    customer_memory_summary: CustomerMemorySummary | None = None
    memory_updated: bool = False
    graph_errors: list[GraphErrorEntry] = Field(default_factory=list)
    executed_nodes: list[str] = Field(default_factory=list)
    requires_human_review: bool = True
    can_auto_approve: Literal[False] = False
    can_execute_refund: Literal[False] = False

    @model_validator(mode="after")
    def _enforce_workflow_safety(self) -> "RefundWorkflowResult":
        if self.can_auto_approve is not False:
            raise ValueError("RefundWorkflowResult cannot set can_auto_approve=True")
        if self.can_execute_refund is not False:
            raise ValueError("RefundWorkflowResult cannot set can_execute_refund=True")
        return self


def _route_after_validation(state: RefundWorkflowState) -> str:
    validation = state.get("validation_result")
    if validation is not None and validation.is_valid:
        return "verify_order_payment_node"
    return END


def _route_after_verification(state: RefundWorkflowState) -> str:
    decision = state.get("routing_decision")
    if decision == "reject_verification_failed":
        return "reject_refund_node"
    if decision in {"idempotent_replay", "idempotency_conflict", "invalid_request"}:
        return END
    if decision == "human_review":
        return "prepare_approval_summary_node"
    return "load_customer_memory_node"


def _route_after_stage4_routing(state: RefundWorkflowState) -> str:
    decision = state.get("routing_decision")
    if decision in {"duplicate_blocked", "idempotency_conflict", "idempotent_replay"}:
        return END
    if decision == "reject_refund":
        return "reject_refund_node"
    if decision == "request_customer_evidence":
        return "request_customer_evidence_node"
    return "prepare_approval_summary_node"


def _route_after_human_review(state: RefundWorkflowState) -> str:
    decision = state.get("routing_decision")
    if decision == "approved_for_execution":
        return "payment_execution_node"
    if decision == "request_customer_evidence":
        return "request_customer_evidence_node"
    return "reject_refund_node"


def _route_after_payment_execution(
    auto_retry_definite_failures: bool,
) -> Callable[[RefundWorkflowState], str]:
    def _router(state: RefundWorkflowState) -> str:
        decision = state.get("routing_decision")
        if decision == "retry_payment":
            if auto_retry_definite_failures:
                return "payment_execution_node"
            return "audit_closure_node"
        if decision == "manual_reconciliation_required":
            return "manual_reconciliation_handoff_node"
        return "audit_closure_node"

    return _router


def _route_after_manual_reconciliation(state: RefundWorkflowState) -> str:
    decision = state.get("routing_decision")
    if decision == "reconciliation_in_progress":
        return "manual_reconciliation_node"
    return "audit_closure_node"


def _get_runtime_registry(compiled_workflow: Any) -> WorkflowRuntimeRegistry | None:
    return getattr(compiled_workflow, "_vira_runtime_registry", None)


def build_refund_workflow(
    session_factory: Callable[[], Session] | None = SessionLocal,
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
    llm_client: AgentLLM | None = None,
    verification_fn: VerificationFn | None = None,
    memory_loader_fn: MemoryLoaderFn | None = None,
    process_refund_fn: ProcessRefundFn | None = None,
    payment_executor_fn: PaymentExecutorFn | None = None,
    memory_updater_fn: Callable[[Session, int, int | None, str | None], Any] | None = None,
    default_gateway: PaymentGateway | None = None,
    default_authorizer: ReviewerAuthorizer | None = None,
    default_email_provider: NotificationProvider | None = None,
    auto_retry_definite_failures: bool = True,
    checkpointer: Any | None = None,
    use_default_checkpointer: bool = True,
    interrupt_before: Sequence[str] | None = None,
    runtime_registry: WorkflowRuntimeRegistry | None = None,
) -> Any:
    """Build and compile the complete Stages 1–9 RefundFlow LangGraph workflow.

    Reuses `build_agent_graph()` directly as a native parallel subgraph node,
    uses LangGraph `interrupt()` / `Command(resume=...)` for Stage 5 HITL, Stage 8
    evidence collection, and Stage 7 manual reconciliation, followed by Stage 9
    audit closure, customer notification, and customer memory analytics updates.
    """

    active_registry = (
        runtime_registry
        if runtime_registry is not None
        else WorkflowRuntimeRegistry()
    )

    agent_subgraph = build_agent_graph(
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

    builder = StateGraph(RefundWorkflowState)

    builder.add_node("receive_and_validate_node", receive_and_validate_node)
    builder.add_node(
        "verify_order_payment_node",
        make_verify_order_payment_node(
            session_factory=session_factory,
            verification_fn=verification_fn,
        ),
    )
    builder.add_node(
        "load_customer_memory_node",
        make_load_customer_memory_node(
            session_factory=session_factory,
            memory_loader_fn=memory_loader_fn,
        ),
    )
    builder.add_node(WORKFLOW_PARALLEL_SUBGRAPH_NAME, agent_subgraph)
    builder.add_node(
        "calculate_eligibility_node",
        make_calculate_eligibility_node(
            session_factory=session_factory,
            process_refund_fn=process_refund_fn,
        ),
    )
    builder.add_node("route_refund_node", route_refund_node)
    builder.add_node(
        "reject_refund_node",
        make_reject_refund_node(session_factory=session_factory),
    )
    builder.add_node(
        "request_customer_evidence_node",
        make_request_customer_evidence_node(
            session_factory=session_factory,
            runtime_registry=active_registry,
            default_email_provider=default_email_provider,
        ),
    )
    builder.add_node("evidence_collection_node", evidence_collection_node)
    builder.add_node("prepare_approval_summary_node", prepare_approval_summary_node)
    builder.add_node(
        "human_review_node",
        make_human_review_node(
            runtime_registry=active_registry,
            default_session_factory=session_factory,
            default_authorizer=default_authorizer,
        ),
    )
    builder.add_node(
        "payment_execution_node",
        make_payment_execution_node(
            runtime_registry=active_registry,
            default_session_factory=session_factory,
            default_gateway=default_gateway,
            default_authorizer=default_authorizer,
            payment_executor_fn=payment_executor_fn,
        ),
    )
    builder.add_node(
        "manual_reconciliation_handoff_node",
        make_manual_reconciliation_handoff_node(
            runtime_registry=active_registry,
            default_session_factory=session_factory,
            default_email_provider=default_email_provider,
        ),
    )
    builder.add_node(
        "manual_reconciliation_node",
        make_manual_reconciliation_node(
            runtime_registry=active_registry,
            default_session_factory=session_factory,
            default_authorizer=default_authorizer,
            default_email_provider=default_email_provider,
            default_gateway=default_gateway,
        ),
    )
    builder.add_node(
        "audit_closure_node",
        make_audit_closure_node(
            runtime_registry=active_registry,
            default_session_factory=session_factory,
        ),
    )
    builder.add_node(
        "send_notification_node",
        make_send_notification_node(
            runtime_registry=active_registry,
            default_session_factory=session_factory,
            default_email_provider=default_email_provider,
        ),
    )
    builder.add_node(
        "update_memory_analytics_node",
        make_update_memory_analytics_node(
            runtime_registry=active_registry,
            default_session_factory=session_factory,
            memory_updater_fn=memory_updater_fn,
        ),
    )

    builder.add_edge(START, "receive_and_validate_node")
    builder.add_conditional_edges(
        "receive_and_validate_node",
        _route_after_validation,
        {
            "verify_order_payment_node": "verify_order_payment_node",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "verify_order_payment_node",
        _route_after_verification,
        {
            "reject_refund_node": "reject_refund_node",
            "load_customer_memory_node": "load_customer_memory_node",
            "prepare_approval_summary_node": "prepare_approval_summary_node",
            END: END,
        },
    )
    builder.add_edge("load_customer_memory_node", WORKFLOW_PARALLEL_SUBGRAPH_NAME)
    builder.add_edge(WORKFLOW_PARALLEL_SUBGRAPH_NAME, "calculate_eligibility_node")
    builder.add_edge("calculate_eligibility_node", "route_refund_node")
    builder.add_conditional_edges(
        "route_refund_node",
        _route_after_stage4_routing,
        {
            "reject_refund_node": "reject_refund_node",
            "request_customer_evidence_node": "request_customer_evidence_node",
            "prepare_approval_summary_node": "prepare_approval_summary_node",
            END: END,
        },
    )
    builder.add_edge("request_customer_evidence_node", "evidence_collection_node")
    builder.add_edge("evidence_collection_node", WORKFLOW_PARALLEL_SUBGRAPH_NAME)
    builder.add_edge("prepare_approval_summary_node", "human_review_node")
    builder.add_conditional_edges(
        "human_review_node",
        _route_after_human_review,
        {
            "payment_execution_node": "payment_execution_node",
            "request_customer_evidence_node": "request_customer_evidence_node",
            "reject_refund_node": "reject_refund_node",
        },
    )
    builder.add_conditional_edges(
        "payment_execution_node",
        _route_after_payment_execution(auto_retry_definite_failures),
        {
            "payment_execution_node": "payment_execution_node",
            "manual_reconciliation_handoff_node": "manual_reconciliation_handoff_node",
            "audit_closure_node": "audit_closure_node",
        },
    )
    builder.add_edge("manual_reconciliation_handoff_node", "manual_reconciliation_node")
    builder.add_conditional_edges(
        "manual_reconciliation_node",
        _route_after_manual_reconciliation,
        {
            "manual_reconciliation_node": "manual_reconciliation_node",
            "audit_closure_node": "audit_closure_node",
        },
    )
    builder.add_edge("reject_refund_node", "audit_closure_node")
    builder.add_edge("audit_closure_node", "send_notification_node")
    builder.add_edge("send_notification_node", "update_memory_analytics_node")
    builder.add_edge("update_memory_analytics_node", END)

    active_checkpointer = (
        checkpointer
        if checkpointer is not None
        else (create_memory_checkpointer() if use_default_checkpointer else None)
    )
    compile_kwargs: dict[str, Any] = {}
    if active_checkpointer is not None:
        compile_kwargs["checkpointer"] = active_checkpointer
    if interrupt_before:
        compile_kwargs["interrupt_before"] = list(interrupt_before)

    compiled = builder.compile(**compile_kwargs)
    setattr(compiled, "_vira_runtime_registry", active_registry)
    setattr(compiled, "_vira_default_session_factory", session_factory)
    setattr(compiled, "_vira_default_authorizer", default_authorizer)
    logger.info(
        "Compiled complete Stages 1-9 refund workflow (checkpointer=%s)",
        type(active_checkpointer).__name__ if active_checkpointer is not None else "None",
    )
    return compiled


def workflow_result_from_state(
    final_state: dict[str, Any],
    thread_id: str,
) -> RefundWorkflowResult:
    """Convert raw workflow state dictionary into a validated `RefundWorkflowResult`."""

    agent_results: dict[AgentName, BaseAgentResult] = {}
    for agent_name, state_key in AGENT_STATE_KEYS.items():
        val = final_state.get(state_key)
        if isinstance(val, BaseAgentResult):
            agent_results[agent_name] = val

    raw_interrupts = final_state.get("__interrupt__")
    interrupted = bool(raw_interrupts)
    interrupt_payload: Any | None = None
    if isinstance(raw_interrupts, (list, tuple)) and len(raw_interrupts) > 0:
        first_interrupt = raw_interrupts[0]
        interrupt_payload = getattr(first_interrupt, "value", first_interrupt)

    return RefundWorkflowResult(
        thread_id=thread_id,
        workflow_status=final_state.get("workflow_status", "manual_review_required"),
        routing_decision=final_state.get("routing_decision"),
        refund_id=final_state.get("refund_id"),
        refund_status=final_state.get("refund_status"),
        assigned_reviewer_id=final_state.get(
            "assigned_reviewer_id", "human_review_queue"
        ),
        status_message=final_state.get("status_message", ""),
        interrupted=interrupted,
        interrupt_payload=interrupt_payload,
        validation_result=final_state.get("validation_result"),
        verification_result=final_state.get("verification_result"),
        agent_results=agent_results,
        aggregated_analysis=final_state.get("aggregated_analysis"),
        eligibility_recommendation=final_state.get("eligibility_recommendation"),
        eligibility_result=final_state.get("eligibility_result"),
        refund_processing_result=final_state.get("refund_processing_result"),
        approval_summary=final_state.get("approval_summary"),
        missing_information=list(final_state.get("missing_information") or []),
        human_decision=final_state.get("human_decision"),
        human_reviewer_id=final_state.get("human_reviewer_id"),
        human_approval_id=final_state.get("human_approval_id"),
        approval_verified=bool(final_state.get("approval_verified", False)),
        payment_attempts_count=int(final_state.get("payment_attempts_count", 0) or 0),
        last_payment_result=final_state.get("last_payment_result"),
        last_retry_result=final_state.get("last_retry_result"),
        requires_manual_reconciliation=bool(
            final_state.get("requires_manual_reconciliation", False)
        ),
        gateway_reference=final_state.get("gateway_reference"),
        failure_reason=final_state.get("failure_reason"),
        reconciliation_case_id=final_state.get("reconciliation_case_id"),
        reconciliation_status=final_state.get("reconciliation_status"),
        reconciliation_reason=final_state.get("reconciliation_reason"),
        reconciliation_case=final_state.get("reconciliation_case"),
        finance_escalated=bool(final_state.get("finance_escalated", False)),
        reconciliation_decision=final_state.get("reconciliation_decision"),
        notifications_sent=list(final_state.get("notifications_sent") or []),
        last_notification_result=final_state.get("last_notification_result"),
        notification_delivery_status=final_state.get("notification_delivery_status"),
        audit_closed=bool(final_state.get("audit_closed", False)),
        customer_memory_summary=final_state.get("customer_memory_summary"),
        memory_updated=bool(final_state.get("memory_updated", False)),
        graph_errors=list(final_state.get("graph_errors") or []),
        executed_nodes=list(final_state.get("executed_nodes") or []),
        requires_human_review=bool(final_state.get("requires_human_review", True)),
        can_auto_approve=False,
        can_execute_refund=False,
    )


def run_refund_workflow(
    request: RefundWorkflowRequest | dict[str, Any],
    thread_id: str | None = None,
    assigned_reviewer_id: str = "human_review_queue",
    compiled_workflow: Any | None = None,
    session_factory: Callable[[], Session] | None = SessionLocal,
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
    llm_client: AgentLLM | None = None,
    verification_fn: VerificationFn | None = None,
    memory_loader_fn: MemoryLoaderFn | None = None,
    process_refund_fn: ProcessRefundFn | None = None,
    payment_executor_fn: PaymentExecutorFn | None = None,
    memory_updater_fn: Callable[[Session, int, int | None, str | None], Any] | None = None,
    default_gateway: PaymentGateway | None = None,
    default_authorizer: ReviewerAuthorizer | None = None,
    default_email_provider: NotificationProvider | None = None,
    auto_retry_definite_failures: bool = True,
    checkpointer: Any | None = None,
) -> RefundWorkflowResult:
    """Start (or pause at HITL/evidence interrupt) the complete RefundFlow LangGraph workflow."""

    active_thread_id = (thread_id or f"refund-wf-{uuid.uuid4().hex}").strip()
    if not active_thread_id:
        raise ValueError("thread_id must not be empty")

    initial_state = create_initial_workflow_state(
        request=request,
        assigned_reviewer_id=assigned_reviewer_id,
    )

    workflow = (
        compiled_workflow
        if compiled_workflow is not None
        else build_refund_workflow(
            session_factory=session_factory,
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
            llm_client=llm_client,
            verification_fn=verification_fn,
            memory_loader_fn=memory_loader_fn,
            process_refund_fn=process_refund_fn,
            payment_executor_fn=payment_executor_fn,
            memory_updater_fn=memory_updater_fn,
            default_gateway=default_gateway,
            default_authorizer=default_authorizer,
            default_email_provider=default_email_provider,
            auto_retry_definite_failures=auto_retry_definite_failures,
            checkpointer=checkpointer,
        )
    )

    registry = _get_runtime_registry(workflow)
    config = {"configurable": {"thread_id": active_thread_id}}
    compiled_default_sf = getattr(workflow, "_vira_default_session_factory", None)
    effective_runtime_sf = (
        session_factory
        if (compiled_workflow is None or session_factory is not SessionLocal)
        else compiled_default_sf
    )
    t0 = time.perf_counter()
    with bind_correlation_context(thread_id=active_thread_id, operation="workflow:submit"):
        if registry is not None and (
            default_email_provider is not None
            or default_gateway is not None
            or default_authorizer is not None
            or (compiled_workflow is not None and session_factory is not SessionLocal)
        ):
            runtime_ctx = TrustedRuntimeContext(
                authorizer=default_authorizer,
                gateway=default_gateway,
                email_provider=default_email_provider,
                session_factory=effective_runtime_sf,
            )
            with registry.bind_context(active_thread_id, runtime_ctx):
                final_state: dict[str, Any] = workflow.invoke(initial_state, config=config)
        else:
            final_state = workflow.invoke(initial_state, config=config)
    result = workflow_result_from_state(final_state, thread_id=active_thread_id)
    _record_workflow_trace(
        stage="submit",
        result=result,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        is_submission=True,
    )
    return result


def resume_human_review(
    compiled_workflow: Any,
    thread_id: str,
    decision: str,
    trusted_reviewer_id: str | None = None,
    authorizer: ReviewerAuthorizer | None = None,
    comments: str | None = None,
    gateway: PaymentGateway | None = None,
    email_provider: NotificationProvider | None = None,
    session_factory: Callable[[], Session] | None = None,
    raw_resume_payload: dict[str, Any] | None = None,
) -> RefundWorkflowResult:
    """Resume a paused workflow at `human_review_node` using trusted backend runtime injection."""

    clean_thread_id = thread_id.strip()
    if not clean_thread_id:
        raise ValueError("thread_id must not be empty")

    if raw_resume_payload is not None and "reviewer_id" in raw_resume_payload:
        supplied_reviewer = str(raw_resume_payload["reviewer_id"]).strip()
        if not trusted_reviewer_id or supplied_reviewer != trusted_reviewer_id.strip():
            raise PermissionError(
                "Untrusted or mismatched reviewer_id in resume payload; "
                "reviewer identity must match trusted backend context"
            )

    payload: dict[str, Any] = (
        dict(raw_resume_payload)
        if raw_resume_payload is not None
        else HumanDecisionResumePayload(
            decision=decision.strip().lower(),  # type: ignore[arg-type]
            comments=comments,
        ).model_dump()
    )
    if not isinstance(payload.get("decision"), str) or payload["decision"].strip().lower() not in {
        "approved",
        "rejected",
        "need_evidence",
    }:
        HumanDecisionResumePayload.model_validate(payload)

    effective_authorizer = (
        authorizer
        if authorizer is not None
        else getattr(compiled_workflow, "_vira_default_authorizer", None)
    )
    effective_sf = (
        session_factory
        if session_factory is not None
        else getattr(compiled_workflow, "_vira_default_session_factory", None)
    )

    config = {"configurable": {"thread_id": clean_thread_id}}
    snapshot_values: dict[str, Any] = {}
    if getattr(compiled_workflow, "checkpointer", None) is not None:
        snap = compiled_workflow.get_state(config)
        if snap is not None and isinstance(snap.values, dict):
            snapshot_values = snap.values

    refund_id_for_audit = snapshot_values.get("refund_id")
    if not trusted_reviewer_id:
        raise PermissionError(
            "Trusted backend reviewer identity is required to record a human review decision"
        )
    normalized_reviewer = _validate_human_reviewer_identity(trusted_reviewer_id)

    if effective_authorizer is None or not effective_authorizer(normalized_reviewer):
        if refund_id_for_audit is not None and effective_sf is not None:
            db_audit = effective_sf()
            try:
                record_audit_event(
                    db_audit,
                    event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                    description=(
                        f"Unauthorized human review attempt by '{normalized_reviewer}' on refund {refund_id_for_audit}"
                    ),
                    refund_id=refund_id_for_audit,
                )
            finally:
                db_audit.rollback()
                db_audit.close()
        raise PermissionError(
            f"Reviewer '{normalized_reviewer}' authorization failed or authorizer was not provided"
        )

    assigned_in_state = snapshot_values.get("assigned_reviewer_id")
    if (
        isinstance(assigned_in_state, str)
        and assigned_in_state.strip()
        and assigned_in_state != DEFAULT_REVIEW_QUEUE_ID
        and normalized_reviewer != assigned_in_state
    ):
        raise PermissionError(
            f"Reviewer '{normalized_reviewer}' does not match assigned reviewer '{assigned_in_state}'"
        )

    if refund_id_for_audit is not None and effective_sf is not None:
        db_check = effective_sf()
        try:
            approvals = get_approvals_by_refund_id(db_check, refund_id_for_audit)
            finalized = [a for a in approvals if a.decision in {"approved", "rejected"}]
            if finalized:
                latest_final = finalized[-1]
                if (
                    latest_final.decision != payload["decision"]
                    or latest_final.reviewer_id != normalized_reviewer
                ):
                    raise ValueError(
                        f"Refund {refund_id_for_audit} already has finalized decision '{latest_final.decision}' "
                        f"by '{latest_final.reviewer_id}' and cannot be overwritten"
                    )
            pending_or_ev = [
                a for a in approvals if a.decision in {"pending", "need_evidence"}
            ]
            if (
                pending_or_ev
                and pending_or_ev[0].reviewer_id != DEFAULT_REVIEW_QUEUE_ID
                and pending_or_ev[0].reviewer_id != normalized_reviewer
            ):
                raise PermissionError(
                    f"Reviewer '{normalized_reviewer}' does not match assigned reviewer '{pending_or_ev[0].reviewer_id}'"
                )
        finally:
            db_check.rollback()
            db_check.close()

    registry = _get_runtime_registry(compiled_workflow)
    runtime_ctx = TrustedRuntimeContext(
        trusted_reviewer_id=normalized_reviewer,
        authorizer=effective_authorizer,
        gateway=gateway,
        email_provider=email_provider,
        session_factory=session_factory,
    )

    t0 = time.perf_counter()
    with bind_correlation_context(
        thread_id=clean_thread_id,
        refund_id=refund_id_for_audit,
        operation="workflow:human_review",
    ):
        if registry is not None:
            with registry.bind_context(clean_thread_id, runtime_ctx):
                final_state: dict[str, Any] = compiled_workflow.invoke(
                    Command(resume=payload),
                    config=config,
                )
        else:
            final_state = compiled_workflow.invoke(
                Command(resume=payload),
                config=config,
            )
    result = workflow_result_from_state(final_state, thread_id=clean_thread_id)
    _record_workflow_trace(
        stage="human_review",
        result=result,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return result


def resume_evidence_collection(
    compiled_workflow: Any,
    thread_id: str,
    submitted_evidence: SubmittedEvidenceMetadata | dict[str, Any],
    customer_message: str | None = None,
    refund_reason: str | None = None,
    email_provider: NotificationProvider | None = None,
    session_factory: Callable[[], Session] | None = None,
) -> RefundWorkflowResult:
    """Resume a paused workflow at `evidence_collection_node` on the exact same thread_id."""

    clean_thread_id = thread_id.strip()
    if not clean_thread_id:
        raise ValueError("thread_id must not be empty")

    ev_model = (
        submitted_evidence
        if isinstance(submitted_evidence, SubmittedEvidenceMetadata)
        else SubmittedEvidenceMetadata.model_validate(submitted_evidence)
    )
    payload = EvidenceResumePayload(
        submitted_evidence=ev_model,
        customer_message=customer_message,
        refund_reason=refund_reason,
    )

    registry = _get_runtime_registry(compiled_workflow)
    config = {"configurable": {"thread_id": clean_thread_id}}
    t0 = time.perf_counter()
    with bind_correlation_context(thread_id=clean_thread_id, operation="workflow:evidence"):
        if registry is not None and (session_factory is not None or email_provider is not None):
            with registry.bind_context(
                clean_thread_id,
                TrustedRuntimeContext(
                    email_provider=email_provider,
                    session_factory=session_factory,
                ),
            ):
                final_state: dict[str, Any] = compiled_workflow.invoke(
                    Command(resume=payload),
                    config=config,
                )
        else:
            final_state = compiled_workflow.invoke(
                Command(resume=payload),
                config=config,
            )
    result = workflow_result_from_state(final_state, thread_id=clean_thread_id)
    _record_workflow_trace(
        stage="evidence",
        result=result,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return result


def resume_reconciliation(
    compiled_workflow: Any,
    thread_id: str,
    action: Literal["assign", "add_note", "verify_outcome", "escalate", "resolve"],
    trusted_reviewer_id: str | None = None,
    authorizer: ReviewerAuthorizer | None = None,
    approval_authorizer: ReviewerAuthorizer | None = None,
    note: str | None = None,
    verified_outcome: Literal["payment_succeeded", "payment_failed", "unknown"] | None = None,
    decision: Literal[
        "payment_succeeded",
        "payment_failed",
        "unknown_escalate",
        "reject_reconciliation",
    ] | None = None,
    gateway_reference: str | None = None,
    escalation_reason: str | None = None,
    gateway: PaymentGateway | None = None,
    email_provider: NotificationProvider | None = None,
    session_factory: Callable[[], Session] | None = None,
    raw_resume_payload: dict[str, Any] | None = None,
) -> RefundWorkflowResult:
    """Resume a paused workflow at `manual_reconciliation_node` using trusted finance authorization."""

    clean_thread_id = thread_id.strip()
    if not clean_thread_id:
        raise ValueError("thread_id must not be empty")

    if raw_resume_payload is not None and "reviewer_id" in raw_resume_payload:
        supplied_reviewer = str(raw_resume_payload["reviewer_id"]).strip()
        if not trusted_reviewer_id or supplied_reviewer != trusted_reviewer_id.strip():
            raise PermissionError(
                "Untrusted or mismatched reviewer_id in reconciliation resume payload"
            )

    payload_obj = (
        ReconciliationResumePayload.model_validate(raw_resume_payload)
        if raw_resume_payload is not None
        else ReconciliationResumePayload(
            action=action,
            note=note,
            verified_outcome=verified_outcome,
            decision=decision,
            gateway_reference=gateway_reference,
            escalation_reason=escalation_reason,
        )
    )

    effective_authorizer = (
        authorizer
        if authorizer is not None
        else getattr(compiled_workflow, "_vira_default_authorizer", None)
    )
    effective_sf = (
        session_factory
        if session_factory is not None
        else getattr(compiled_workflow, "_vira_default_session_factory", None)
    )

    config = {"configurable": {"thread_id": clean_thread_id}}
    snapshot_values: dict[str, Any] = {}
    if getattr(compiled_workflow, "checkpointer", None) is not None:
        snap = compiled_workflow.get_state(config)
        if snap is not None and isinstance(snap.values, dict):
            snapshot_values = snap.values

    refund_id_for_audit = snapshot_values.get("refund_id")
    if not trusted_reviewer_id:
        raise PermissionError(
            "Trusted backend finance reviewer identity is required for reconciliation"
        )
    normalized_reviewer = _validate_human_reviewer_identity(trusted_reviewer_id)

    if effective_authorizer is None or not effective_authorizer(normalized_reviewer):
        if refund_id_for_audit is not None and effective_sf is not None:
            db_audit = effective_sf()
            try:
                record_audit_event(
                    db_audit,
                    event_type=EVENT_APPROVAL_AUTHORIZATION_FAILED,
                    description=(
                        f"Unauthorized reconciliation attempt by '{normalized_reviewer}' on refund {refund_id_for_audit}"
                    ),
                    refund_id=refund_id_for_audit,
                )
            finally:
                db_audit.rollback()
                db_audit.close()
        raise PermissionError(
            f"Finance reviewer '{normalized_reviewer}' authorization failed or authorizer was not provided"
        )

    registry = _get_runtime_registry(compiled_workflow)
    runtime_ctx = TrustedRuntimeContext(
        trusted_reviewer_id=normalized_reviewer,
        authorizer=effective_authorizer,
        approval_authorizer=approval_authorizer,
        gateway=gateway,
        email_provider=email_provider,
        session_factory=session_factory,
    )

    t0 = time.perf_counter()
    with bind_correlation_context(
        thread_id=clean_thread_id,
        refund_id=refund_id_for_audit,
        operation=f"workflow:reconciliation:{payload_obj.action}",
    ):
        if registry is not None:
            with registry.bind_context(clean_thread_id, runtime_ctx):
                final_state: dict[str, Any] = compiled_workflow.invoke(
                    Command(resume=payload_obj.model_dump()),
                    config=config,
                )
        else:
            final_state = compiled_workflow.invoke(
                Command(resume=payload_obj.model_dump()),
                config=config,
            )
    result = workflow_result_from_state(final_state, thread_id=clean_thread_id)
    _record_workflow_trace(
        stage="reconciliation",
        result=result,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return result
