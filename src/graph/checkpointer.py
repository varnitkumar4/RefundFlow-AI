from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from src.config.settings import settings
from src.database.connection import get_psycopg_conninfo
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Explicit allowlist of non-sensitive RefundFlow workflow state & value types.
# Never includes SQLAlchemy Sessions, authorizer callables, gateways, or credentials.
ALLOWED_WORKFLOW_MSGPACK_MODULES: tuple[tuple[str, str], ...] = (
    ("decimal", "Decimal"),
    ("src.graph.workflow_state", "RefundWorkflowRequest"),
    ("src.graph.workflow_state", "ValidationStageResult"),
    ("src.graph.workflow_state", "ApprovalReviewSummary"),
    ("src.graph.workflow_state", "EvidenceResumePayload"),
    ("src.graph.workflow_state", "HumanDecisionResumePayload"),
    ("src.graph.workflow_state", "ReconciliationResumePayload"),
    ("src.graph.state", "EligibilityInputRecommendation"),
    ("src.graph.state", "GraphErrorEntry"),
    ("src.services.order_verification", "OrderVerificationResult"),
    ("src.services.payment_verification", "PaymentVerificationResult"),
    ("src.services.payment_verification", "OrderPaymentVerificationResult"),
    ("src.services.refund_eligibility", "RefundEligibilityResult"),
    ("src.services.refund_processing", "RefundProcessingResult"),
    ("src.services.payment_gateway", "PaymentExecutionResult"),
    ("src.services.retry_management", "RetryManagementResult"),
    ("src.services.manual_reconciliation", "ReconciliationCaseResult"),
    ("src.services.manual_reconciliation", "ReconciliationDecision"),
    ("src.services.notification_service", "NotificationResult"),
    ("src.schemas.payment_attempt", "PaymentAttemptResponse"),
    ("src.schemas.audit", "AuditLogResponse"),
    ("src.agents.base", "CustomerRefundSnapshot"),
    ("src.agents.base", "SubmittedEvidenceMetadata"),
    ("src.agents.base", "AgentContext"),
    ("src.agents.base", "AgentErrorInfo"),
    ("src.agents.base", "BaseAgentResult"),
    ("src.agents.policy_rag_agent", "PolicyAgentResult"),
    ("src.agents.fraud_detection_agent", "FraudAgentResult"),
    ("src.agents.sentiment_analysis_agent", "SentimentAgentResult"),
    ("src.agents.duplicate_refund_agent", "DuplicateAgentResult"),
    ("src.agents.evidence_verification_agent", "EvidenceAgentResult"),
    ("src.agents.aggregator", "AggregatedAgentAnalysis"),
    ("src.rag.policy_analyzer", "PolicyAnalysisResult"),
    ("src.rag.policy_analyzer", "PolicyFinding"),
    ("src.rag.policy_analyzer", "PolicyReference"),
    ("src.rag.policy_analyzer", "PolicyConflict"),
    ("src.rag.policy_retriever", "PolicyEvidenceChunk"),
    ("src.memory.customer_memory", "CustomerMemorySummary"),
)


def create_workflow_serializer() -> JsonPlusSerializer:
    """Create strict msgpack serializer restricted to explicit workflow domain types."""
    return JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_WORKFLOW_MSGPACK_MODULES)


def create_memory_checkpointer() -> MemorySaver:
    """Create an in-memory checkpointer strictly for isolated unit tests."""
    return MemorySaver(serde=create_workflow_serializer())


class PostgresCheckpointerManager:
    """Lifecycle-managed PostgreSQL LangGraph checkpointer backed by psycopg ConnectionPool."""

    def __init__(
        self,
        *,
        conninfo: str | None = None,
        min_size: int | None = None,
        max_size: int | None = None,
        timeout: float | None = None,
        auto_setup: bool | None = None,
        serde: JsonPlusSerializer | None = None,
    ) -> None:
        from langgraph.checkpoint.postgres import PostgresSaver

        resolved_conninfo = conninfo or get_psycopg_conninfo()
        resolved_min = (
            min_size
            if min_size is not None
            else settings.WORKFLOW_CHECKPOINTER_POOL_MIN_SIZE
        )
        resolved_max = (
            max_size
            if max_size is not None
            else settings.WORKFLOW_CHECKPOINTER_POOL_MAX_SIZE
        )
        resolved_timeout = (
            timeout
            if timeout is not None
            else settings.WORKFLOW_CHECKPOINTER_POOL_TIMEOUT
        )
        resolved_setup = (
            auto_setup
            if auto_setup is not None
            else settings.WORKFLOW_CHECKPOINTER_AUTO_SETUP
        )

        self._pool = ConnectionPool(
            conninfo=resolved_conninfo,
            min_size=resolved_min,
            max_size=resolved_max,
            timeout=resolved_timeout,
            open=True,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
        )
        try:
            self.checkpointer = PostgresSaver(
                conn=self._pool,
                serde=serde or create_workflow_serializer(),
            )
            if resolved_setup:
                self.checkpointer.setup()
        except Exception:
            try:
                self._pool.close()
            except Exception:
                pass
            raise

        logger.info(
            "Initialized durable PostgresSaver checkpointer (pool min=%s, max=%s)",
            resolved_min,
            resolved_max,
        )

    def is_healthy(self) -> bool:
        """Probe pool connectivity without logging connection credentials."""
        try:
            with self._pool.connection(timeout=5.0) as conn:
                conn.execute("SELECT 1")
            return True
        except Exception as exc:
            logger.warning("PostgresSaver pool health probe failed: %s", type(exc).__name__)
            return False

    def get_pool_stats(self) -> dict[str, int]:
        """Return safe psycopg ConnectionPool counters without credentials."""
        try:
            raw = self._pool.get_stats()
            return {
                str(k): int(v)
                for k, v in raw.items()
                if isinstance(v, (int, float))
            }
        except Exception:
            return {}

    def close(self) -> None:
        """Close the underlying psycopg ConnectionPool cleanly."""
        try:
            self._pool.close()
            logger.info("Closed PostgresSaver connection pool cleanly.")
        except Exception as exc:
            logger.warning("Error closing PostgresSaver pool: %s", type(exc).__name__)


def extract_checkpoint_ref(snapshot: Any) -> str | None:
    """Extract non-sensitive checkpoint_id string from a LangGraph StateSnapshot."""
    if snapshot is None:
        return None
    cfg = getattr(snapshot, "config", None)
    if isinstance(cfg, dict):
        configurable = cfg.get("configurable")
        if isinstance(configurable, dict):
            cp_id = configurable.get("checkpoint_id")
            if cp_id:
                return str(cp_id)[:128]
    return None
