"""Operational alerting with PostgreSQL outbox deduplication, bounded retry, and PII sanitization."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import os
import threading
from typing import Any, Literal, Protocol, runtime_checkable
import uuid

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.services.notification_service import NotificationProvider, OperationalAlertEmail
from src.utils.logger import (
    get_logger,
    sanitize_exception_message,
    sanitize_log_text,
)
from src.utils.metrics import metrics_registry

logger = get_logger(__name__)

AlertEventType = Literal[
    "PAYMENT_OUTCOME_UNKNOWN",
    "PAYMENT_ATTEMPTS_EXHAUSTED",
    "MANUAL_RECONCILIATION_ESCALATED",
    "RECONCILIATION_CASE_OVERDUE",
    "REPEATED_GATEWAY_FAILURES",
    "WORKFLOW_CHECKPOINT_UNAVAILABLE",
    "DATABASE_UNAVAILABLE",
    "NOTIFICATION_DELIVERY_FAILED",
]
AlertSeverity = Literal["warning", "critical"]
AlertDeliveryStatus = Literal["pending", "delivering", "delivered", "failed_permanent"]


@dataclass(frozen=True)
class OperationalAlert:
    """Sanitized operational alert payload excluding customer PII and secrets."""

    alert_type: AlertEventType
    severity: AlertSeverity
    dedup_key: str
    component: str
    summary: str
    refund_id: int | None = None
    case_id: int | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    delivery_status: AlertDeliveryStatus = "pending"
    delivery_attempts: int = 0
    max_delivery_attempts: int = 5
    occurrence_count: int = 1
    delivered_at: datetime | None = None
    last_error: str | None = None


@dataclass(frozen=True)
class AlertRecoveryResult:
    """Result summary for bounded outbox alert delivery recovery."""

    claimed_count: int = 0
    delivered_count: int = 0
    failed_count: int = 0
    exhausted_count: int = 0


@runtime_checkable
class AlertSinkProtocol(Protocol):
    """Sink interface for emitting operational alerts to monitoring channels."""

    def publish(self, alert: OperationalAlert) -> bool:
        """Deliver an alert safely; return True when accepted."""
        ...


class LoggingAlertSink:
    """Default structured log sink for operational alerts (always sanitized)."""

    def publish(self, alert: OperationalAlert) -> bool:
        log_fn = logger.error if alert.severity == "critical" else logger.warning
        log_fn(
            "OPERATIONAL_ALERT type=%s severity=%s component=%s dedup_key=%s summary=%s",
            alert.alert_type,
            alert.severity,
            alert.component,
            alert.dedup_key,
            sanitize_log_text(alert.summary, redact_emails=True, max_length=400),
            extra={
                "operation": f"alert:{alert.alert_type.lower()}",
                "outcome": alert.severity,
                "refund_id": alert.refund_id,
            },
        )
        return True


class InMemoryAlertSink:
    """Thread-safe ring-buffer sink used for tests and local operational inspection."""

    def __init__(self, *, max_items: int = 200) -> None:
        self._lock = threading.Lock()
        self._items: deque[OperationalAlert] = deque(maxlen=max(1, max_items))

    def publish(self, alert: OperationalAlert) -> bool:
        with self._lock:
            self._items.append(alert)
        return True

    def list_alerts(self, *, limit: int = 50) -> list[OperationalAlert]:
        with self._lock:
            items = list(self._items)
        return list(reversed(items))[: max(1, limit)]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


class NotificationChannelAlertSink:
    """Adapter sending non-PII operational alerts via existing `NotificationProvider`."""

    def __init__(
        self,
        *,
        provider: NotificationProvider,
        ops_recipient: str = "ops-alerts@refundflow.local",
    ) -> None:
        self._provider = provider
        self._ops_recipient = ops_recipient

    def publish(self, alert: OperationalAlert) -> bool:
        safe_summary = sanitize_log_text(alert.summary, redact_emails=True, max_length=500)
        req = OperationalAlertEmail(
            refund_id=alert.refund_id,
            event_type=f"OPS_ALERT_{alert.alert_type}",
            idempotency_key=f"ops-alert:{alert.dedup_key}",
            recipient=self._ops_recipient,
            subject=f"[{alert.severity.upper()}] VIRA AI Operational Alert: {alert.alert_type}",
            message=(
                f"Component: {alert.component}\n"
                f"Summary: {safe_summary}\n"
                f"RefundRef: {alert.refund_id if alert.refund_id is not None else 'n/a'}\n"
                f"CaseRef: {alert.case_id if alert.case_id is not None else 'n/a'}"
            ),
        )
        res = self._provider.send_email(req)
        return bool(res.success)


class OperationalAlertManager:
    """PostgreSQL outbox-backed alert manager guaranteeing cross-worker dedup & recoverable delivery.

    Delivery Guarantee:
        At-least-once delivery for deliverable alerts up to `max_delivery_attempts` retries,
        coordinated across workers via PostgreSQL row leases (`claimed_by`/`claimed_until`) and
        `FOR UPDATE SKIP LOCKED`. Deduplication state and delivery status remain strictly separate:
        a duplicate `dedup_key` updates `occurrence_count`/`last_seen_at` without marking a failed
        alert as delivered. When PostgreSQL is unavailable, falls back safely to in-memory dedup
        and best-effort local logging so workflows never break.
    """

    def __init__(
        self,
        *,
        sinks: list[AlertSinkProtocol] | None = None,
        dedup_capacity: int = 2000,
        worker_id: str | None = None,
        max_delivery_attempts: int = 5,
        claim_lease_seconds: float = 30.0,
        retry_backoff_seconds: float = 5.0,
    ) -> None:
        self._lock = threading.Lock()
        self._sinks: list[AlertSinkProtocol] = list(
            sinks if sinks is not None else [LoggingAlertSink(), InMemoryAlertSink()]
        )
        self._seen_keys: deque[str] = deque(maxlen=max(50, dedup_capacity))
        self._seen_set: set[str] = set()
        self._recent_alerts: deque[OperationalAlert] = deque(maxlen=200)
        self._consecutive_gateway_failures = 0
        self._session_factory: Callable[[], Session] | None = None
        self._worker_id = (worker_id or f"pid-{os.getpid()}-{uuid.uuid4().hex[:8]}")[:80]
        self._max_delivery_attempts = max(1, int(max_delivery_attempts))
        self._claim_lease_seconds = max(1.0, float(claim_lease_seconds))
        self._retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))

    def configure_shared_store(self, session_factory: Callable[[], Session] | None) -> None:
        """Attach (or detach) PostgreSQL session factory for cross-worker outbox persistence."""
        with self._lock:
            self._session_factory = session_factory

    def configure_delivery_policy(
        self,
        *,
        max_delivery_attempts: int | None = None,
        claim_lease_seconds: float | None = None,
        retry_backoff_seconds: float | None = None,
    ) -> None:
        """Update delivery retry/lease parameters safely (primarily for deterministic tests)."""
        with self._lock:
            if max_delivery_attempts is not None:
                self._max_delivery_attempts = max(1, int(max_delivery_attempts))
            if claim_lease_seconds is not None:
                self._claim_lease_seconds = max(0.5, float(claim_lease_seconds))
            if retry_backoff_seconds is not None:
                self._retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))

    def replace_sinks(self, sinks: list[AlertSinkProtocol]) -> None:
        """Swap active alert sinks cleanly (thread-safe)."""
        with self._lock:
            self._sinks = list(sinks)

    def reset(self, *, clear_shared_store: bool = False) -> None:
        with self._lock:
            self._seen_keys.clear()
            self._seen_set.clear()
            self._recent_alerts.clear()
            self._consecutive_gateway_failures = 0
            for sink in self._sinks:
                if hasattr(sink, "clear"):
                    try:
                        sink.clear()  # type: ignore[attr-defined]
                    except Exception:
                        pass
            sf = self._session_factory

        if clear_shared_store and sf is not None:
            db: Session | None = None
            try:
                db = sf()
                db.execute(text("DELETE FROM operational_alerts"))
                db.execute(
                    text("DELETE FROM ops_metric_aggregates WHERE metric_kind = 'state'")
                )
                db.commit()
            except Exception as exc:
                if db is not None:
                    try:
                        db.rollback()
                    except Exception:
                        pass
                logger.debug("Operational alerts shared reset skipped: %s", type(exc).__name__)
            finally:
                if db is not None:
                    db.close()

    def _record_local_seen(self, clean_key: str, alert: OperationalAlert | None) -> bool:
        """Track dedup key locally; return True if newly added locally."""
        with self._lock:
            if clean_key in self._seen_set:
                return False
            if len(self._seen_keys) == self._seen_keys.maxlen:
                evicted = self._seen_keys.popleft()
                self._seen_set.discard(evicted)
            self._seen_keys.append(clean_key)
            self._seen_set.add(clean_key)
            if alert is not None:
                self._recent_alerts.append(alert)
            return True

    def _publish_to_sinks(self, alert: OperationalAlert) -> tuple[bool, str | None]:
        """Execute all configured sinks outside DB locks; capture sanitized failures."""
        with self._lock:
            sinks = list(self._sinks)

        if not sinks:
            return True, None

        failures: list[str] = []
        for sink in sinks:
            sink_name = type(sink).__name__
            try:
                accepted = bool(sink.publish(alert))
                if not accepted:
                    failures.append(f"{sink_name} returned False")
            except Exception as exc:
                failures.append(f"{sink_name}: {sanitize_exception_message(exc, max_length=150)}")

        if failures:
            return False, sanitize_log_text("; ".join(failures), redact_emails=True, max_length=300)
        return True, None

    def _upsert_outbox_record(self, alert: OperationalAlert) -> tuple[int, bool, bool] | None:
        """Atomically create or increment occurrence_count in PostgreSQL outbox.

        Returns `(alert_id, is_new, should_attempt_delivery)` or `None` if shared DB is unavailable.
        """
        with self._lock:
            sf = self._session_factory
            max_attempts = self._max_delivery_attempts
        if sf is None:
            return None

        db: Session | None = None
        try:
            db = sf()
            bind = db.get_bind()
            if getattr(getattr(bind, "dialect", None), "name", "") != "postgresql":
                return None

            row = (
                db.execute(
                    text(
                        """
                        INSERT INTO operational_alerts (
                            alert_type, severity, dedup_key, component, summary,
                            refund_id, case_id, occurrence_count,
                            delivery_status, delivery_attempts, max_delivery_attempts,
                            next_retry_at, created_at, last_seen_at
                        ) VALUES (
                            :alert_type, :severity, :dedup_key, :component, :summary,
                            :refund_id, :case_id, 1,
                            'pending', 0, :max_attempts,
                            now(), now(), now()
                        )
                        ON CONFLICT (dedup_key) DO UPDATE SET
                            occurrence_count = operational_alerts.occurrence_count + 1,
                            last_seen_at = now()
                        RETURNING alert_id, occurrence_count, delivery_status,
                                  (
                                      delivery_attempts < max_delivery_attempts
                                      AND (
                                          (delivery_status = 'pending' AND (next_retry_at IS NULL OR next_retry_at <= now()))
                                          OR (delivery_status = 'delivering' AND claimed_until IS NOT NULL AND claimed_until < now())
                                      )
                                  ) AS is_deliverable
                        """
                    ),
                    {
                        "alert_type": alert.alert_type[:64],
                        "severity": alert.severity[:20],
                        "dedup_key": alert.dedup_key[:180],
                        "component": alert.component[:64],
                        "summary": alert.summary[:500],
                        "refund_id": alert.refund_id,
                        "case_id": alert.case_id,
                        "max_attempts": max_attempts,
                    },
                )
                .mappings()
                .first()
            )
            db.commit()
            if row is None:
                return None

            alert_id = int(row["alert_id"])
            is_new = int(row["occurrence_count"]) == 1
            should_deliver = bool(is_new or row["is_deliverable"])
            return alert_id, is_new, should_deliver
        except Exception as exc:
            if db is not None:
                try:
                    db.rollback()
                except Exception:
                    pass
            logger.warning(
                "Cross-worker alert persistence unavailable (%s); falling back locally.",
                type(exc).__name__,
            )
            return None
        finally:
            if db is not None:
                db.close()

    def _claim_alert_lease_by_id(self, alert_id: int) -> dict[str, Any] | None:
        """Atomically lease one deliverable alert row so only one worker delivers it."""
        with self._lock:
            sf = self._session_factory
            worker_id = self._worker_id
            lease_s = self._claim_lease_seconds
        if sf is None:
            return None

        db: Session | None = None
        try:
            db = sf()
            bind = db.get_bind()
            if getattr(getattr(bind, "dialect", None), "name", "") != "postgresql":
                return None

            row = (
                db.execute(
                    text(
                        """
                        UPDATE operational_alerts
                        SET delivery_status = 'delivering',
                            claimed_by = :worker_id,
                            claimed_until = now() + (:lease_s * interval '1 second'),
                            last_seen_at = now()
                        WHERE alert_id = :alert_id
                          AND delivery_attempts < max_delivery_attempts
                          AND (
                              (delivery_status = 'pending' AND (next_retry_at IS NULL OR next_retry_at <= now()))
                              OR (delivery_status = 'delivering' AND claimed_until IS NOT NULL AND claimed_until < now())
                          )
                        RETURNING alert_id, alert_type, severity, dedup_key, component, summary,
                                  refund_id, case_id, delivery_attempts, max_delivery_attempts,
                                  occurrence_count, created_at
                        """
                    ),
                    {
                        "alert_id": alert_id,
                        "worker_id": worker_id,
                        "lease_s": float(lease_s),
                    },
                )
                .mappings()
                .first()
            )
            db.commit()
            return dict(row) if row is not None else None
        except Exception as exc:
            if db is not None:
                try:
                    db.rollback()
                except Exception:
                    pass
            logger.debug("Alert lease claim skipped (%s)", type(exc).__name__)
            return None
        finally:
            if db is not None:
                db.close()

    def _claim_pending_batch(self, *, limit: int) -> list[dict[str, Any]]:
        """Atomically lease up to `limit` recoverable alerts across workers via SKIP LOCKED."""
        with self._lock:
            sf = self._session_factory
            worker_id = self._worker_id
            lease_s = self._claim_lease_seconds
        if sf is None:
            return []

        safe_limit = max(1, min(100, int(limit)))
        db: Session | None = None
        try:
            db = sf()
            bind = db.get_bind()
            if getattr(getattr(bind, "dialect", None), "name", "") != "postgresql":
                return []

            rows = (
                db.execute(
                    text(
                        """
                        WITH candidates AS (
                            SELECT alert_id
                            FROM operational_alerts
                            WHERE delivery_attempts < max_delivery_attempts
                              AND (
                                  (delivery_status = 'pending' AND (next_retry_at IS NULL OR next_retry_at <= now()))
                                  OR (delivery_status = 'delivering' AND claimed_until IS NOT NULL AND claimed_until < now())
                              )
                            ORDER BY created_at ASC, alert_id ASC
                            LIMIT :lim
                            FOR UPDATE SKIP LOCKED
                        )
                        UPDATE operational_alerts a
                        SET delivery_status = 'delivering',
                            claimed_by = :worker_id,
                            claimed_until = now() + (:lease_s * interval '1 second')
                        FROM candidates
                        WHERE a.alert_id = candidates.alert_id
                        RETURNING a.alert_id, a.alert_type, a.severity, a.dedup_key,
                                  a.component, a.summary, a.refund_id, a.case_id,
                                  a.delivery_attempts, a.max_delivery_attempts,
                                  a.occurrence_count, a.created_at
                        """
                    ),
                    {
                        "lim": safe_limit,
                        "worker_id": worker_id,
                        "lease_s": float(lease_s),
                    },
                )
                .mappings()
                .all()
            )
            db.commit()
            return [dict(r) for r in rows]
        except Exception as exc:
            if db is not None:
                try:
                    db.rollback()
                except Exception:
                    pass
            logger.debug("Batch alert lease claim skipped (%s)", type(exc).__name__)
            return []
        finally:
            if db is not None:
                db.close()

    def _finalize_delivery_outcome(
        self,
        *,
        row: dict[str, Any],
        succeeded: bool,
        error_text: str | None,
    ) -> str:
        """Persist delivery success or bounded retry/permanent-failure state safely."""
        with self._lock:
            sf = self._session_factory
            worker_id = self._worker_id
            base_backoff = self._retry_backoff_seconds

        alert_id = int(row["alert_id"])
        alert_type = str(row["alert_type"])
        prev_attempts = int(row.get("delivery_attempts") or 0)
        new_attempts = prev_attempts + 1
        max_attempts = max(1, int(row.get("max_delivery_attempts") or self._max_delivery_attempts))

        if succeeded:
            final_status: AlertDeliveryStatus = "delivered"
            delay_s = 0.0
        elif new_attempts >= max_attempts:
            final_status = "failed_permanent"
            delay_s = 0.0
        else:
            final_status = "pending"
            delay_s = min(300.0, base_backoff * (2 ** prev_attempts))

        if sf is not None:
            db: Session | None = None
            try:
                db = sf()
                if succeeded:
                    db.execute(
                        text(
                            """
                            UPDATE operational_alerts
                            SET delivery_status = 'delivered',
                                delivery_attempts = :attempts,
                                delivered_at = now(),
                                next_retry_at = NULL,
                                claimed_by = NULL,
                                claimed_until = NULL,
                                last_error = NULL
                            WHERE alert_id = :alert_id
                              AND claimed_by = :worker_id
                            """
                        ),
                        {
                            "attempts": new_attempts,
                            "alert_id": alert_id,
                            "worker_id": worker_id,
                        },
                    )
                elif final_status == "failed_permanent":
                    db.execute(
                        text(
                            """
                            UPDATE operational_alerts
                            SET delivery_status = 'failed_permanent',
                                delivery_attempts = :attempts,
                                next_retry_at = NULL,
                                claimed_by = NULL,
                                claimed_until = NULL,
                                last_error = :last_error
                            WHERE alert_id = :alert_id
                              AND claimed_by = :worker_id
                            """
                        ),
                        {
                            "attempts": new_attempts,
                            "last_error": error_text[:300] if error_text else "Alert sink delivery failed",
                            "alert_id": alert_id,
                            "worker_id": worker_id,
                        },
                    )
                else:
                    db.execute(
                        text(
                            """
                            UPDATE operational_alerts
                            SET delivery_status = 'pending',
                                delivery_attempts = :attempts,
                                next_retry_at = now() + (:delay_s * interval '1 second'),
                                claimed_by = NULL,
                                claimed_until = NULL,
                                last_error = :last_error
                            WHERE alert_id = :alert_id
                              AND claimed_by = :worker_id
                            """
                        ),
                        {
                            "attempts": new_attempts,
                            "delay_s": float(delay_s),
                            "last_error": error_text[:300] if error_text else "Alert sink delivery failed",
                            "alert_id": alert_id,
                            "worker_id": worker_id,
                        },
                    )
                db.commit()
            except Exception as exc:
                if db is not None:
                    try:
                        db.rollback()
                    except Exception:
                        pass
                logger.warning(
                    "Alert delivery status update isolated (%s)",
                    type(exc).__name__,
                )
            finally:
                if db is not None:
                    db.close()

        metric_status = (
            "delivered"
            if succeeded
            else ("delivery_exhausted" if final_status == "failed_permanent" else "delivery_failed")
        )
        metrics_registry.record_alert(alert_type=alert_type, status=metric_status)
        metrics_registry.flush()
        return final_status

    def _deliver_claimed_row(self, row: dict[str, Any]) -> str:
        alert = OperationalAlert(
            alert_type=str(row["alert_type"]),  # type: ignore[arg-type]
            severity=str(row["severity"]),  # type: ignore[arg-type]
            dedup_key=str(row["dedup_key"]),
            component=str(row["component"]),
            summary=sanitize_log_text(row["summary"], redact_emails=True, max_length=500),
            refund_id=row.get("refund_id"),
            case_id=row.get("case_id"),
            created_at=row["created_at"],
            delivery_status="delivering",
            delivery_attempts=int(row.get("delivery_attempts") or 0),
            max_delivery_attempts=int(row.get("max_delivery_attempts") or self._max_delivery_attempts),
            occurrence_count=int(row.get("occurrence_count") or 1),
        )
        succeeded, err_text = self._publish_to_sinks(alert)
        return self._finalize_delivery_outcome(
            row=row,
            succeeded=succeeded,
            error_text=err_text,
        )

    def recover_pending_alerts(self, *, limit: int = 25) -> AlertRecoveryResult:
        """Recover pending or lease-expired alerts safely across workers via SKIP LOCKED."""
        try:
            claimed = self._claim_pending_batch(limit=limit)
            delivered = 0
            failed = 0
            exhausted = 0
            for row in claimed:
                outcome = self._deliver_claimed_row(row)
                if outcome == "delivered":
                    delivered += 1
                elif outcome == "failed_permanent":
                    exhausted += 1
                else:
                    failed += 1
            return AlertRecoveryResult(
                claimed_count=len(claimed),
                delivered_count=delivered,
                failed_count=failed,
                exhausted_count=exhausted,
            )
        except Exception as exc:
            logger.warning("Pending alert recovery isolated (%s)", type(exc).__name__)
            return AlertRecoveryResult()

    def emit_alert(
        self,
        *,
        alert_type: AlertEventType,
        severity: AlertSeverity,
        dedup_key: str,
        component: str,
        summary: str,
        refund_id: int | None = None,
        case_id: int | None = None,
    ) -> bool:
        """Persist/deduplicate alert in outbox and attempt leased sink delivery.

        Returns True when this call created a new deduplicated alert key, False when deduplicated
        or isolated on error. Repeated events with an undelivered pending key may drive recovery.
        """
        clean_key = f"{alert_type}:{dedup_key.strip()}"[:180]
        clean_summary = sanitize_log_text(summary, redact_emails=True, max_length=500)
        alert = OperationalAlert(
            alert_type=alert_type,
            severity=severity,
            dedup_key=clean_key,
            component=component.strip() or "vira_api",
            summary=clean_summary,
            refund_id=refund_id,
            case_id=case_id,
            max_delivery_attempts=self._max_delivery_attempts,
        )

        try:
            shared = self._upsert_outbox_record(alert)
            if shared is not None:
                alert_id, is_new, should_deliver = shared
                if is_new:
                    self._record_local_seen(clean_key, alert)
                    metrics_registry.record_alert(alert_type=alert_type, status="emitted")
                else:
                    self._record_local_seen(clean_key, None)
                    metrics_registry.record_alert(alert_type=alert_type, status="deduplicated")

                if should_deliver:
                    claimed = self._claim_alert_lease_by_id(alert_id)
                    if claimed is not None:
                        self._deliver_claimed_row(claimed)
                metrics_registry.flush()
                return is_new

            # Shared store unset or degraded -> local dedup & best-effort sink delivery
            if not self._record_local_seen(clean_key, None):
                metrics_registry.record_alert(alert_type=alert_type, status="deduplicated")
                return False

            succeeded, err_text = self._publish_to_sinks(alert)
            local_final = OperationalAlert(
                alert_type=alert.alert_type,
                severity=alert.severity,
                dedup_key=alert.dedup_key,
                component=alert.component,
                summary=alert.summary,
                refund_id=alert.refund_id,
                case_id=alert.case_id,
                created_at=alert.created_at,
                delivery_status="delivered" if succeeded else "pending",
                delivery_attempts=1,
                max_delivery_attempts=alert.max_delivery_attempts,
                occurrence_count=1,
                delivered_at=datetime.now(timezone.utc) if succeeded else None,
                last_error=err_text,
            )
            with self._lock:
                self._recent_alerts.append(local_final)
            metrics_registry.record_alert(alert_type=alert_type, status="emitted")
            return True
        except Exception as exc:
            logger.warning("Alert dispatch failure isolated (%s)", type(exc).__name__)
            return False

    def record_gateway_outcome(
        self,
        *,
        outcome: str,
        refund_id: int | None,
        threshold: int = 3,
    ) -> bool:
        """Track consecutive gateway failures/errors across workers and emit REPEATED_GATEWAY_FAILURES."""
        min_threshold = max(2, int(threshold))
        with self._lock:
            sf = self._session_factory

        shared_streak: int | None = None
        if sf is not None:
            db: Session | None = None
            try:
                db = sf()
                bind = db.get_bind()
                if getattr(getattr(bind, "dialect", None), "name", "") == "postgresql":
                    if outcome in {"succeeded"}:
                        db.execute(
                            text(
                                """
                                INSERT INTO ops_metric_aggregates (
                                    metric_kind, metric_name, labels_key, labels_json, counter_value, hist_count, hist_sum, buckets_json, updated_at
                                ) VALUES (
                                    'state', 'gateway_failure_streak', '[]', '[]', 0, 0, 0.0, '[]', now()
                                )
                                ON CONFLICT (metric_kind, metric_name, labels_key)
                                DO UPDATE SET counter_value = 0, updated_at = now()
                                """
                            )
                        )
                        db.commit()
                        with self._lock:
                            self._consecutive_gateway_failures = 0
                        return False
                    if outcome in {"failed", "error", "unknown"}:
                        row = db.execute(
                            text(
                                """
                                INSERT INTO ops_metric_aggregates (
                                    metric_kind, metric_name, labels_key, labels_json, counter_value, hist_count, hist_sum, buckets_json, updated_at
                                ) VALUES (
                                    'state', 'gateway_failure_streak', '[]', '[]', 1, 0, 0.0, '[]', now()
                                )
                                ON CONFLICT (metric_kind, metric_name, labels_key)
                                DO UPDATE SET
                                    counter_value = ops_metric_aggregates.counter_value + 1,
                                    updated_at = now()
                                RETURNING counter_value
                                """
                            )
                        ).first()
                        db.commit()
                        if row is not None:
                            shared_streak = int(row[0] or 0)
            except Exception as exc:
                if db is not None:
                    try:
                        db.rollback()
                    except Exception:
                        pass
                logger.debug("Shared gateway streak fallback to local (%s)", type(exc).__name__)
            finally:
                if db is not None:
                    db.close()

        triggered = False
        streak = 0
        with self._lock:
            if outcome in {"succeeded"}:
                self._consecutive_gateway_failures = 0
                return False
            if outcome in {"failed", "error", "unknown"}:
                self._consecutive_gateway_failures += 1
                streak = shared_streak if shared_streak is not None else self._consecutive_gateway_failures
                if streak >= min_threshold:
                    triggered = True

        if triggered:
            return self.emit_alert(
                alert_type="REPEATED_GATEWAY_FAILURES",
                severity="critical",
                dedup_key=f"streak-{streak}",
                component="payment_gateway",
                summary=f"Consecutive payment gateway failures/errors reached {streak}.",
                refund_id=refund_id,
            )
        return False

    def list_recent_alerts(self, *, limit: int = 50) -> list[OperationalAlert]:
        safe_limit = max(1, min(500, int(limit)))
        with self._lock:
            sf = self._session_factory

        if sf is not None:
            db: Session | None = None
            try:
                db = sf()
                bind = db.get_bind()
                if getattr(getattr(bind, "dialect", None), "name", "") == "postgresql":
                    rows = (
                        db.execute(
                            text(
                                """
                                SELECT alert_type, severity, dedup_key, component, summary,
                                       refund_id, case_id, created_at,
                                       delivery_status, delivery_attempts, max_delivery_attempts,
                                       occurrence_count, delivered_at, last_error
                                FROM operational_alerts
                                ORDER BY created_at DESC, alert_id DESC
                                LIMIT :lim
                                """
                            ),
                            {"lim": safe_limit},
                        )
                        .mappings()
                        .all()
                    )
                    return [
                        OperationalAlert(
                            alert_type=str(r["alert_type"]),  # type: ignore[arg-type]
                            severity=str(r["severity"]),  # type: ignore[arg-type]
                            dedup_key=str(r["dedup_key"]),
                            component=str(r["component"]),
                            summary=sanitize_log_text(r["summary"], redact_emails=True, max_length=500),
                            refund_id=r["refund_id"],
                            case_id=r["case_id"],
                            created_at=r["created_at"],
                            delivery_status=str(r.get("delivery_status") or "pending"),  # type: ignore[arg-type]
                            delivery_attempts=int(r.get("delivery_attempts") or 0),
                            max_delivery_attempts=int(r.get("max_delivery_attempts") or 5),
                            occurrence_count=int(r.get("occurrence_count") or 1),
                            delivered_at=r.get("delivered_at"),
                            last_error=(
                                sanitize_log_text(r["last_error"], redact_emails=True, max_length=300)
                                if r.get("last_error")
                                else None
                            ),
                        )
                        for r in rows
                    ]
            except Exception as exc:
                logger.debug("Shared alert listing fallback to local (%s)", type(exc).__name__)
            finally:
                if db is not None:
                    db.close()

        with self._lock:
            items = list(self._recent_alerts)
        return list(reversed(items))[:safe_limit]


alert_manager = OperationalAlertManager()
