"""Protected operational metrics, aggregate dashboard summary, alerts, and maintenance APIs."""

from datetime import datetime, timedelta, timezone
import hmac
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.responses import PlainTextResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.api.dependencies import (
    AuthenticatedCaller,
    _extract_bearer_token,
    get_db,
    require_ops_caller,
)
from src.api.rate_limiter import cleanup_expired_rate_limits
from src.api.routes.health import _collect_pool_stats, readiness_check
from src.api.schemas import (
    AgentMetricSummary,
    AlertRecoveryResponse,
    APIErrorResponse,
    LoginActivityItemResponse,
    LoginActivityListResponse,
    LoginActivitySummaryResponse,
    OperationalAlertSummary,
    OpsSummaryResponse,
    RateLimitCleanupResponse,
)
from src.config.settings import settings
from src.database.connection import SessionLocal
from src.database.crud.login_activity import (
    get_login_activity_summary,
    list_login_activity_events,
)
from src.database.models import (
    HumanApproval,
    Notification,
    PaymentAttempt,
    ReconciliationCase,
    RefundRequest,
)
from src.services.alerting import alert_manager
from src.utils.metrics import metrics_registry

router = APIRouter(tags=["operations"])


def _authorize_metrics_access(
    request: Request,
    authorization: str | None = Header(default=None),
    x_metrics_token: str | None = Header(default=None, alias="X-Metrics-Token"),
) -> None:
    """Protect /metrics via configured VIRA_METRICS_TOKEN or authorized admin caller."""
    configured_token = getattr(request.app.state, "metrics_token", None)
    presented_metrics = (
        x_metrics_token.strip()
        if isinstance(x_metrics_token, str) and x_metrics_token.strip()
        else _extract_bearer_token(authorization)
    )
    if configured_token and presented_metrics:
        if hmac.compare_digest(presented_metrics, str(configured_token)):
            return

    authenticator = getattr(request.app.state, "authenticator", None)
    ops_authorizer = getattr(request.app.state, "ops_authorizer", None)
    bearer = _extract_bearer_token(authorization)
    if authenticator is None or not bearer:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Metrics authentication required",
        )
    caller = authenticator.authenticate(bearer)
    if (
        not caller.has_role("admin")
        or caller.has_role("customer")
        or caller.customer_id is not None
        or ops_authorizer is None
        or not ops_authorizer(caller.caller_id)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authorized operations role required for /metrics",
        )


@router.get(
    "/metrics",
    response_class=PlainTextResponse,
    responses={401: {"model": APIErrorResponse}, 403: {"model": APIErrorResponse}},
)
def prometheus_metrics(
    _auth: None = Depends(_authorize_metrics_access),
) -> PlainTextResponse:
    """Export low-cardinality Prometheus metrics text exposition without PII."""
    content = metrics_registry.render_prometheus()
    return PlainTextResponse(
        content=content,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


def _group_counts(db: Session, column: Any) -> dict[str, int]:
    rows = db.query(column, func.count()).group_by(column).all()
    return {str(k or "unknown"): int(cnt) for k, cnt in rows}


def _aggregate_agent_metrics() -> list[AgentMetricSummary]:
    snap = metrics_registry.snapshot()
    by_agent: dict[str, dict[str, int]] = {}
    for item in snap.get("counters", []):
        if item.get("name") != "vira_agent_executions_total":
            continue
        labels = item.get("labels") or {}
        agent = str(labels.get("agent_name") or "unknown")
        status_val = str(labels.get("status") or "unknown")
        cnt = int(item.get("value") or 0)
        entry = by_agent.setdefault(agent, {"total": 0, "failed": 0})
        entry["total"] += cnt
        if status_val in {"failed", "unavailable"}:
            entry["failed"] += cnt

    result: list[AgentMetricSummary] = []
    for agent_name in sorted(by_agent):
        total = by_agent[agent_name]["total"]
        failed = by_agent[agent_name]["failed"]
        rate = round(failed / total, 4) if total > 0 else 0.0
        result.append(
            AgentMetricSummary(
                agent_name=agent_name,
                total_executions=total,
                failed_executions=failed,
                failure_rate=rate,
            )
        )
    return result


@router.get(
    "/api/v1/ops/summary",
    response_model=OpsSummaryResponse,
    responses={401: {"model": APIErrorResponse}, 403: {"model": APIErrorResponse}},
)
def get_operations_summary(
    request: Request,
    _caller: AuthenticatedCaller = Depends(require_ops_caller),
    db: Session = Depends(get_db),
) -> OpsSummaryResponse:
    """Return strictly aggregate operational metrics (zero customer PII or payloads)."""
    refund_counts = _group_counts(db, RefundRequest.refund_status)
    total_refunds = sum(refund_counts.values())

    pending_reviews = int(
        db.query(func.count(HumanApproval.approval_id))
        .filter(HumanApproval.decision.in_(("pending", "need_evidence")))
        .scalar()
        or 0
    )

    attempt_counts = _group_counts(db, PaymentAttempt.attempt_status)
    recon_counts = _group_counts(db, ReconciliationCase.reconciliation_status)
    notif_counts = _group_counts(db, Notification.delivery_status)

    overdue_hours = max(1, int(settings.RECONCILIATION_OVERDUE_HOURS))
    overdue_cutoff = datetime.now(timezone.utc) - timedelta(hours=overdue_hours)
    overdue_count = int(
        db.query(func.count(ReconciliationCase.case_id))
        .filter(
            ReconciliationCase.reconciliation_status.notin_(("resolved", "rejected")),
            ReconciliationCase.created_at < overdue_cutoff,
        )
        .scalar()
        or 0
    )
    if overdue_count > 0:
        alert_manager.emit_alert(
            alert_type="RECONCILIATION_CASE_OVERDUE",
            severity="warning",
            dedup_key=f"overdue-{overdue_hours}h-{overdue_count}",
            component="manual_reconciliation",
            summary=f"{overdue_count} open reconciliation case(s) exceeded {overdue_hours}h SLA.",
        )

    ready_res = readiness_check(request, db)
    if hasattr(ready_res, "model_dump"):
        api_health = ready_res.model_dump()
    else:
        api_health = {
            "status": "not_ready",
            "status_code": getattr(ready_res, "status_code", 503),
        }

    alerts = [
        OperationalAlertSummary(
            alert_type=a.alert_type,
            severity=a.severity,
            dedup_key=a.dedup_key,
            component=a.component,
            summary=a.summary,
            refund_id=a.refund_id,
            case_id=a.case_id,
            created_at=a.created_at,
            delivery_status=a.delivery_status,
            delivery_attempts=a.delivery_attempts,
            occurrence_count=a.occurrence_count,
            delivered_at=a.delivered_at,
            last_error=a.last_error,
        )
        for a in alert_manager.list_recent_alerts(limit=25)
    ]

    return OpsSummaryResponse(
        environment=str(getattr(request.app.state, "app_env", "development")),
        auth_mode=str(getattr(request.app.state, "auth_mode", "dev")),
        total_refunds=total_refunds,
        refund_status_counts=refund_counts,
        pending_human_reviews=pending_reviews,
        payment_attempt_counts=attempt_counts,
        reconciliation_status_counts=recon_counts,
        overdue_reconciliation_count=overdue_count,
        notification_status_counts=notif_counts,
        agent_metrics=_aggregate_agent_metrics(),
        pool_stats=_collect_pool_stats(request),
        recent_alerts=alerts,
        api_health=api_health,
    )


@router.get(
    "/api/v1/ops/alerts",
    response_model=list[OperationalAlertSummary],
    responses={401: {"model": APIErrorResponse}, 403: {"model": APIErrorResponse}},
)
def get_operations_alerts(
    limit: int = Query(default=25, ge=1, le=200),
    _caller: AuthenticatedCaller = Depends(require_ops_caller),
) -> list[OperationalAlertSummary]:
    """Return recent deduplicated, sanitized operational alerts with delivery status."""
    return [
        OperationalAlertSummary(
            alert_type=a.alert_type,
            severity=a.severity,
            dedup_key=a.dedup_key,
            component=a.component,
            summary=a.summary,
            refund_id=a.refund_id,
            case_id=a.case_id,
            created_at=a.created_at,
            delivery_status=a.delivery_status,
            delivery_attempts=a.delivery_attempts,
            occurrence_count=a.occurrence_count,
            delivered_at=a.delivered_at,
            last_error=a.last_error,
        )
        for a in alert_manager.list_recent_alerts(limit=limit)
    ]


@router.post(
    "/api/v1/ops/alerts/recover",
    response_model=AlertRecoveryResponse,
    responses={401: {"model": APIErrorResponse}, 403: {"model": APIErrorResponse}},
)
def recover_operational_alerts(
    limit: int = Query(default=25, ge=1, le=100),
    _caller: AuthenticatedCaller = Depends(require_ops_caller),
) -> AlertRecoveryResponse:
    """Safely retry pending or lease-expired outbox alerts across workers."""
    res = alert_manager.recover_pending_alerts(limit=limit)
    return AlertRecoveryResponse(
        claimed_count=res.claimed_count,
        delivered_count=res.delivered_count,
        failed_count=res.failed_count,
        exhausted_count=res.exhausted_count,
    )


@router.post(
    "/api/v1/ops/maintenance/rate-limits/cleanup",
    response_model=RateLimitCleanupResponse,
    responses={401: {"model": APIErrorResponse}, 403: {"model": APIErrorResponse}},
)
def trigger_rate_limit_cleanup(
    request: Request,
    retention_seconds: int = Query(
        default=settings.RATE_LIMIT_RETENTION_SECONDS, ge=60, le=604800
    ),
    batch_size: int = Query(
        default=settings.RATE_LIMIT_CLEANUP_BATCH_SIZE, ge=1, le=5000
    ),
    _caller: AuthenticatedCaller = Depends(require_ops_caller),
) -> RateLimitCleanupResponse:
    """Safely prune expired `api_rate_limits` rows in bounded batches with PG lock.

    Runs only when invoked by an authorized operator or an external scheduler (not per-request).
    """
    session_factory = getattr(request.app.state, "session_factory", SessionLocal)
    result = cleanup_expired_rate_limits(
        session_factory=session_factory,
        retention_seconds=retention_seconds,
        batch_size=batch_size,
    )
    return RateLimitCleanupResponse(
        deleted_count=result.deleted_count,
        cutoff_window=result.cutoff_window,
        batch_size=result.batch_size,
        skipped_locked=result.skipped_locked,
    )


@router.get(
    "/api/v1/ops/login-activity",
    response_model=LoginActivityListResponse,
    responses={
        400: {"model": APIErrorResponse},
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
    },
)
def get_admin_login_activity(
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    start_date: datetime | None = Query(default=None),
    end_date: datetime | None = Query(default=None),
    email: str | None = Query(default=None, max_length=255),
    role: Literal["customer", "human_reviewer", "finance_reviewer", "admin", "unknown"] | None = Query(
        default=None
    ),
    event_type: Literal[
        "login_success", "login_failure", "logout", "session_expired", "token_refresh"
    ] | None = Query(default=None),
    outcome: Literal["success", "failure"] | None = Query(default=None),
    _caller: AuthenticatedCaller = Depends(require_ops_caller),
    db: Session = Depends(get_db),
) -> LoginActivityListResponse:
    """Return paginated authentication activity & summary KPIs strictly for authorized admins."""
    try:
        rows, total = list_login_activity_events(
            db,
            limit=limit,
            offset=offset,
            start_date=start_date,
            end_date=end_date,
            email=email,
            role=role,
            event_type=event_type,
            outcome=outcome,
        )
        summary_counts = get_login_activity_summary(
            db,
            start_date=start_date,
            end_date=end_date,
            email=email,
            role=role,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return LoginActivityListResponse(
        summary=LoginActivitySummaryResponse(**summary_counts),
        items=[
            LoginActivityItemResponse(
                event_id=row.event_id,
                event_type=row.event_type,  # type: ignore[arg-type]
                outcome=row.outcome,  # type: ignore[arg-type]
                caller_id=row.caller_id,
                customer_id=row.customer_id,
                reviewer_id=row.reviewer_id,
                display_name=row.display_name,
                email=row.email,
                role=row.role,
                auth_provider=row.auth_provider,
                failure_reason=row.failure_reason,
                request_id=row.request_id,
                occurred_at=row.occurred_at,
            )
            for row in rows
        ],
        total=total,
        limit=limit,
        offset=offset,
        has_more=(offset + len(rows)) < total,
    )
