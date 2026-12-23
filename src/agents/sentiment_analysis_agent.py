import json
import re
from typing import Any, Literal

from pydantic import Field

from src.agents.base import (
    AgentContext,
    AgentName,
    BaseAgentResult,
    BaseRefundAgent,
)
from src.agents.llm import AgentLLM, LLMRequest
from src.utils.logger import get_logger

logger = get_logger(__name__)

SentimentCategory = Literal[
    "positive",
    "neutral",
    "frustrated",
    "angry",
    "distressed",
    "unknown",
]

UrgencyLevel = Literal["low", "normal", "high", "critical", "unknown"]
CommunicationPriority = Literal["low", "standard", "high", "urgent", "unknown"]

_CHARGEBACK_PHRASES: tuple[str, ...] = (
    "chargeback",
    "charge back",
    "credit card dispute",
    "bank dispute",
    "dispute with my bank",
    "dispute the charge",
    "file a dispute",
)

_LEGAL_PHRASES: tuple[str, ...] = (
    "lawyer",
    "attorney",
    "legal action",
    "lawsuit",
    "small claims",
    "take legal",
    "sue",
    "consumer protection",
    "regulatory complaint",
    "ftc",
    "bbb complaint",
)

_REPEATED_COMPLAINT_PHRASES: tuple[str, ...] = (
    "third time",
    "fourth time",
    "multiple times",
    "several times",
    "still waiting",
    "nobody responded",
    "no response",
    "ignored",
    "unresolved",
    "weeks ago",
    "days without",
    "again and again",
)

_SEVERE_DISSATISFACTION_PHRASES: tuple[str, ...] = (
    "unacceptable",
    "outrageous",
    "furious",
    "disgusted",
    "worst service",
    "worst experience",
    "terrible service",
    "scam",
    "ripoff",
    "rip off",
    "never buying again",
)

_URGENT_COMM_PHRASES: tuple[str, ...] = (
    "urgent",
    "immediately",
    "asap",
    "right now",
    "today",
    "emergency",
    "deadline",
    "call me back now",
)

_ANGRY_PHRASES: tuple[str, ...] = (
    "furious",
    "angry",
    "unacceptable",
    "outrageous",
    "ridiculous",
    "sick of",
    "fed up",
    "terrible",
    "awful",
    "scam",
    "disgusted",
    "incompetent",
    "garbage",
)

_DISTRESSED_PHRASES: tuple[str, ...] = (
    "desperate",
    "devastated",
    "panicking",
    "panic",
    "stressed",
    "overwhelmed",
    "ruined",
    "cannot afford",
    "can't afford",
    "stranded",
    "hospital",
    "medical",
    "rent",
    "wedding",
    "funeral",
    "crying",
    "worried sick",
    "please help",
)

_FRUSTRATED_PHRASES: tuple[str, ...] = (
    "frustrated",
    "disappointed",
    "annoying",
    "annoyed",
    "inconvenient",
    "inconvenience",
    "taking too long",
    "still waiting",
    "not happy",
    "unhappy",
    "let down",
    "delay",
    "delayed",
    "hassle",
)

_POSITIVE_PHRASES: tuple[str, ...] = (
    "thank you",
    "thanks",
    "appreciate",
    "grateful",
    "great service",
    "wonderful",
    "helpful",
    "kindly",
    "no rush",
    "love your",
    "happy to",
    "pleasure",
    "understanding",
)

_LOW_URGENCY_PHRASES: tuple[str, ...] = (
    "no rush",
    "whenever you can",
    "when convenient",
    "no hurry",
)

_ALPHA_PATTERN = re.compile(r"[a-zA-Z]")


class SentimentAgentResult(BaseAgentResult):
    """Structured advisory sentiment and escalation output from SentimentAnalysisAgent.

    Informs communication tone and escalation priority only; never determines
    refund eligibility and never equates threats with fraud.
    """

    agent_name: AgentName = "sentiment_analysis"
    sentiment: SentimentCategory = "unknown"
    urgency: UrgencyLevel = "unknown"
    escalation_recommended: bool = False
    escalation_indicators: list[str] = Field(default_factory=list)
    communication_priority: CommunicationPriority = "unknown"
    key_phrases: list[str] = Field(default_factory=list)
    determines_eligibility: Literal[False] = False


def _find_phrases(lower_text: str, phrases: tuple[str, ...]) -> list[str]:
    matches: list[str] = []
    for phrase in phrases:
        if " " in phrase:
            if phrase in lower_text:
                matches.append(phrase)
        else:
            if re.search(rf"\b{re.escape(phrase)}\b", lower_text):
                matches.append(phrase)
    return matches


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


class SentimentAnalysisAgent(BaseRefundAgent):
    """Deterministic advisory Sentiment Analysis Agent with optional LLM enrichment."""

    agent_name: AgentName = "sentiment_analysis"

    def __init__(self, llm_client: AgentLLM | None = None) -> None:
        self._llm_client = llm_client

    def _run_optional_llm_advisory(
        self,
        context: AgentContext,
        sentiment: SentimentCategory,
        urgency: UrgencyLevel,
        escalation_indicators: list[str],
    ) -> dict[str, Any] | None:
        if self._llm_client is None:
            return None
        try:
            payload = {
                "order_id": context.order_id,
                "deterministic_sentiment": sentiment,
                "deterministic_urgency": urgency,
                "escalation_indicators": escalation_indicators,
                "message_length": len((context.customer_message or "").strip()),
            }
            resp = self._llm_client.generate(
                LLMRequest(
                    system_prompt=(
                        "Provide concise advisory customer-tone guidance only. "
                        "Sentiment must never decide refund eligibility or payment approval."
                    ),
                    user_prompt=json.dumps(payload, sort_keys=True),
                    task_name="sentiment_advisory",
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
                "Optional LLM sentiment advisory failed safely for order_id=%s: %s",
                context.order_id,
                type(exc).__name__,
            )
            return {"advisory_error": type(exc).__name__}

    def _execute(self, context: AgentContext) -> SentimentAgentResult:
        raw_message = context.customer_message or ""
        cleaned = raw_message.strip()

        if not cleaned or not _ALPHA_PATTERN.search(cleaned):
            logger.info(
                "Sentiment analysis insufficient message for order_id=%s",
                context.order_id,
            )
            return SentimentAgentResult(
                agent_name="sentiment_analysis",
                status="insufficient_evidence",
                sentiment="unknown",
                urgency="unknown",
                escalation_recommended=False,
                escalation_indicators=[],
                communication_priority="unknown",
                key_phrases=[],
                confidence=0.0,
                reasoning=(
                    "Customer message is missing or contains insufficient linguistic content; "
                    "sentiment and urgency remain unknown and do not affect refund eligibility."
                ),
                risk_signals=["missing_customer_message"],
                findings={"message_present": False, "determines_eligibility": False},
                error=None,
                requires_human_review=True,
                can_auto_approve=False,
                can_execute_refund=False,
            )

        lower_text = cleaned.lower()

        chargeback_hits = _find_phrases(lower_text, _CHARGEBACK_PHRASES)
        legal_hits = _find_phrases(lower_text, _LEGAL_PHRASES)
        repeated_hits = _find_phrases(lower_text, _REPEATED_COMPLAINT_PHRASES)
        severe_hits = _find_phrases(lower_text, _SEVERE_DISSATISFACTION_PHRASES)
        urgent_hits = _find_phrases(lower_text, _URGENT_COMM_PHRASES)

        angry_hits = _find_phrases(lower_text, _ANGRY_PHRASES)
        distressed_hits = _find_phrases(lower_text, _DISTRESSED_PHRASES)
        frustrated_hits = _find_phrases(lower_text, _FRUSTRATED_PHRASES)
        positive_hits = _find_phrases(lower_text, _POSITIVE_PHRASES)
        low_urgency_hits = _find_phrases(lower_text, _LOW_URGENCY_PHRASES)

        alpha_chars = [c for c in cleaned if c.isalpha()]
        uppercase_ratio = (
            sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
            if len(alpha_chars) >= 10
            else 0.0
        )
        exclamations = cleaned.count("!")

        escalation_indicators: list[str] = []
        if chargeback_hits:
            escalation_indicators.append("chargeback_threat")
        if legal_hits:
            escalation_indicators.append("legal_threat")
        if repeated_hits:
            escalation_indicators.append("repeated_unresolved_complaint")
        if severe_hits:
            escalation_indicators.append("severe_dissatisfaction")
        if urgent_hits:
            escalation_indicators.append("urgent_communication_request")

        # Classify sentiment tone cleanly without letting positive greetings mask anger/threats.
        angry_score = len(angry_hits) + len(severe_hits)
        if chargeback_hits or legal_hits:
            angry_score += 1
        if uppercase_ratio >= 0.55 or exclamations >= 3:
            angry_score += 1

        distressed_score = len(distressed_hits)
        frustrated_score = len(frustrated_hits) + len(repeated_hits)
        positive_score = len(positive_hits)

        if distressed_score >= 1 and distressed_score >= angry_score:
            sentiment: SentimentCategory = "distressed"
        elif angry_score >= 2 or (angry_score >= 1 and (chargeback_hits or legal_hits or severe_hits)):
            sentiment = "angry"
        elif frustrated_score >= 1 or (angry_score == 1 and positive_score == 0):
            sentiment = "frustrated"
        elif positive_score >= 1:
            sentiment = "positive"
        else:
            sentiment = "neutral"

        # Classify urgency and communication priority.
        if chargeback_hits or legal_hits:
            urgency: UrgencyLevel = "critical"
            priority: CommunicationPriority = "urgent"
        elif sentiment == "distressed" and (urgent_hits or len(distressed_hits) >= 2):
            urgency = "critical"
            priority = "urgent"
        elif (
            sentiment in {"angry", "distressed"}
            or repeated_hits
            or urgent_hits
            or severe_hits
        ):
            urgency = "high"
            priority = "high"
        elif sentiment == "frustrated":
            urgency = "normal"
            priority = "standard"
        elif sentiment == "positive" and (low_urgency_hits or len(cleaned) < 200):
            urgency = "low"
            priority = "low"
        elif low_urgency_hits:
            urgency = "low"
            priority = "low"
        else:
            urgency = "normal"
            priority = "standard"

        escalation_recommended = bool(
            chargeback_hits
            or legal_hits
            or repeated_hits
            or severe_hits
            or urgency in {"high", "critical"}
        )

        key_phrases = _dedupe(
            chargeback_hits
            + legal_hits
            + repeated_hits
            + severe_hits
            + urgent_hits
            + angry_hits
            + distressed_hits
            + frustrated_hits
            + positive_hits
        )

        risk_signals: list[str] = [f"escalation:{ind}" for ind in escalation_indicators]
        if escalation_recommended and not risk_signals:
            risk_signals.append(f"priority_communication:{sentiment}")

        confidence = 0.88 if key_phrases else 0.72
        reasoning = (
            f"Customer message classified as sentiment='{sentiment}', urgency='{urgency}', "
            f"communication_priority='{priority}', escalation_recommended={escalation_recommended}. "
            "Sentiment analysis informs communication priority only; it never determines refund "
            "eligibility and legal/chargeback threats do not constitute fraud proof."
        )

        findings: dict[str, Any] = {
            "message_present": True,
            "sentiment": sentiment,
            "urgency": urgency,
            "communication_priority": priority,
            "escalation_indicators": escalation_indicators,
            "determines_eligibility": False,
        }
        llm_advisory = self._run_optional_llm_advisory(
            context=context,
            sentiment=sentiment,
            urgency=urgency,
            escalation_indicators=escalation_indicators,
        )
        if llm_advisory is not None:
            findings["llm_advisory"] = llm_advisory

        logger.info(
            "Sentiment analysis completed for order_id=%s (sentiment=%s, urgency=%s, escalation=%s)",
            context.order_id,
            sentiment,
            urgency,
            escalation_recommended,
        )

        return SentimentAgentResult(
            agent_name="sentiment_analysis",
            status="completed",
            sentiment=sentiment,
            urgency=urgency,
            escalation_recommended=escalation_recommended,
            escalation_indicators=escalation_indicators,
            communication_priority=priority,
            key_phrases=key_phrases,
            confidence=confidence,
            reasoning=reasoning,
            risk_signals=risk_signals,
            findings=findings,
            error=None,
            requires_human_review=True,
            can_auto_approve=False,
            can_execute_refund=False,
        )


def run_sentiment_analysis_agent(
    context: AgentContext,
    llm_client: AgentLLM | None = None,
) -> SentimentAgentResult:
    """Execute SentimentAnalysisAgent safely for an immutable AgentContext."""

    agent = SentimentAnalysisAgent(llm_client=llm_client)
    result = agent.run(context)
    if isinstance(result, SentimentAgentResult):
        return result
    return SentimentAgentResult(
        agent_name="sentiment_analysis",
        status=result.status,
        sentiment="unknown",
        urgency="unknown",
        escalation_recommended=True,
        communication_priority="unknown",
        confidence=result.confidence,
        reasoning=result.reasoning,
        risk_signals=result.risk_signals,
        findings=result.findings,
        error=result.error,
        requires_human_review=True,
        can_auto_approve=False,
        can_execute_refund=False,
    )
