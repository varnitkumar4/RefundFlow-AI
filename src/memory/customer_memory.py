from collections import Counter
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.agents.base import CustomerRefundSnapshot
from src.database.crud.approval import get_approvals_by_refund_id
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import get_customer_by_id
from src.database.crud.order import get_orders_by_customer_id
from src.database.crud.refund import get_refunds_by_order_id
from src.services.audit_service import record_audit_event
from src.utils.logger import get_logger

logger = get_logger(__name__)

EVENT_CUSTOMER_MEMORY_UPDATED = "CUSTOMER_MEMORY_UPDATED"

_SUCCESSFUL_REFUND_STATUSES = frozenset({"executed", "completed", "refunded"})
_RECONCILIATION_REFUND_STATUSES = frozenset(
    {"manual_reconciliation", "escalated_to_finance"}
)


class CustomerMemorySummary(BaseModel):
    """Derived database-backed customer refund analytics strictly isolated by customer_id.

    Stored / derived data:
    - Order counts, refund counts by outcome/status, historical & successful refund totals,
      prior refund IDs scoped solely to `customer_id`, reconciliation count, and
      evidence-request counts.

    Never stores or infers:
    - Secrets, API keys, passwords, emails, payment credentials, or reviewer tokens.
    - Authorization decisions, automatic approvals/rejections, or sentiment-based fraud flags.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    customer_id: int = Field(gt=0)
    refund_id: int | None = None
    total_orders: int = Field(default=0, ge=0)
    total_refund_requests: int = Field(default=0, ge=0)
    successful_refund_count: int = Field(default=0, ge=0)
    rejected_refund_count: int = Field(default=0, ge=0)
    active_refund_count: int = Field(default=0, ge=0)
    manual_reconciliation_count: int = Field(default=0, ge=0)
    evidence_requests_count: int = Field(default=0, ge=0)
    historical_refund_amount: Decimal = Field(
        default=Decimal("0.00"), ge=Decimal("0.00")
    )
    successful_refund_amount: Decimal = Field(
        default=Decimal("0.00"), ge=Decimal("0.00")
    )
    previous_refund_ids: tuple[int, ...] = ()
    previous_outcomes: dict[str, int] = Field(default_factory=dict)
    snapshot: CustomerRefundSnapshot
    advisory_only: Literal[True] = True
    can_auto_approve: Literal[False] = False
    can_execute_refund: Literal[False] = False


def load_customer_memory_analytics(
    db: Session,
    customer_id: int,
    exclude_refund_id: int | None = None,
) -> CustomerMemorySummary:
    """Compute read-only customer refund memory analytics strictly scoped to `customer_id`."""

    if customer_id <= 0:
        raise ValueError("customer_id must be a positive integer")

    try:
        customer = get_customer_by_id(db, customer_id)
        if customer is None:
            raise ValueError(f"Customer with id {customer_id} does not exist")

        orders = get_orders_by_customer_id(db, customer_id)
        outcomes: Counter[str] = Counter()
        previous_refund_ids: list[int] = []
        successful_count = 0
        rejected_count = 0
        active_count = 0
        reconciliation_count = 0
        evidence_requests_count = 0
        historical_amount = Decimal("0.00")
        successful_amount = Decimal("0.00")

        # Only include refunds belonging strictly to this customer's verified orders.
        for order in orders:
            refunds = get_refunds_by_order_id(db, order.order_id)
            for refund in refunds:
                if exclude_refund_id is not None and refund.refund_id == exclude_refund_id:
                    continue
                status_norm = refund.refund_status.strip().lower()
                outcomes[status_norm] += 1
                previous_refund_ids.append(refund.refund_id)

                if status_norm == "rejected":
                    rejected_count += 1
                else:
                    historical_amount += refund.refund_amount
                    if status_norm in _SUCCESSFUL_REFUND_STATUSES:
                        successful_count += 1
                        successful_amount += refund.refund_amount
                    else:
                        active_count += 1
                    if status_norm in _RECONCILIATION_REFUND_STATUSES:
                        reconciliation_count += 1

                approvals = get_approvals_by_refund_id(db, refund.refund_id)
                if status_norm == "awaiting_evidence" or any(
                    a.decision == "need_evidence" for a in approvals
                ):
                    evidence_requests_count += 1

        snapshot = CustomerRefundSnapshot(
            total_orders=len(orders),
            total_refunds=len(previous_refund_ids),
            active_refund_count=active_count,
            rejected_refund_count=rejected_count,
            completed_refund_count=successful_count,
            total_refunded_amount=historical_amount,
        )

        return CustomerMemorySummary(
            customer_id=customer_id,
            refund_id=exclude_refund_id,
            total_orders=len(orders),
            total_refund_requests=len(previous_refund_ids),
            successful_refund_count=successful_count,
            rejected_refund_count=rejected_count,
            active_refund_count=active_count,
            manual_reconciliation_count=reconciliation_count,
            evidence_requests_count=evidence_requests_count,
            historical_refund_amount=historical_amount,
            successful_refund_amount=successful_amount,
            previous_refund_ids=tuple(sorted(previous_refund_ids)),
            previous_outcomes=dict(outcomes),
            snapshot=snapshot,
        )
    except SQLAlchemyError:
        logger.exception(
            "Database error loading customer memory analytics for customer_id=%s",
            customer_id,
        )
        raise


def record_customer_memory_update(
    db: Session,
    customer_id: int,
    refund_id: int | None = None,
    outcome_status: str | None = None,
) -> CustomerMemorySummary:
    """Refresh customer memory analytics and record an idempotent audit event without modifying refund/payment state."""

    summary = load_customer_memory_analytics(
        db,
        customer_id=customer_id,
        exclude_refund_id=None,
    )
    updated_summary = summary.model_copy(update={"refund_id": refund_id})

    marker = (
        f"[outcome={outcome_status.strip().lower()}]"
        if outcome_status and outcome_status.strip()
        else "[outcome=closed]"
    )

    if refund_id is not None:
        existing_audits = get_audit_logs_by_refund_id(db, refund_id, limit=1000)
        already_recorded = any(
            a.event_type == EVENT_CUSTOMER_MEMORY_UPDATED and marker in a.description
            for a in existing_audits
        )
        if already_recorded:
            return updated_summary

    record_audit_event(
        db,
        event_type=EVENT_CUSTOMER_MEMORY_UPDATED,
        description=(
            f"Customer {customer_id} memory analytics refreshed {marker}: "
            f"total_orders={updated_summary.total_orders}, "
            f"total_refunds={updated_summary.total_refund_requests}, "
            f"successful={updated_summary.successful_refund_count}"
        ),
        refund_id=refund_id,
    )
    return updated_summary
