"""Thread-safe, low-cardinality metrics registry with optional PostgreSQL cross-worker aggregation."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import threading
import time
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.utils.logger import get_logger

logger = get_logger(__name__)

FORBIDDEN_METRIC_LABELS: frozenset[str] = frozenset(
    {
        "refund_id",
        "customer_id",
        "order_id",
        "transaction_id",
        "thread_id",
        "approval_id",
        "case_id",
        "reviewer_id",
        "email",
        "token",
        "authorization",
    }
)

DEFAULT_DURATION_BUCKETS_MS: tuple[float, ...] = (
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
)

_MAX_PENDING_KEYS = 2000
_PENDING_FLUSH_THRESHOLD = 25
_STALE_GAUGE_TTL_SECONDS = 900


def _normalize_labels(
    labels: Mapping[str, Any] | None,
    *,
    strict: bool = False,
) -> tuple[tuple[str, str], ...]:
    if not labels:
        return ()
    items: list[tuple[str, str]] = []
    for k in sorted(labels.keys()):
        clean_key = str(k).strip().lower()
        if not clean_key:
            continue
        if clean_key in FORBIDDEN_METRIC_LABELS:
            if strict:
                raise ValueError(f"High-cardinality or PII metric label '{clean_key}' is forbidden")
            continue
        clean_val = str(labels[k] if labels[k] is not None else "unknown").strip()[:64] or "unknown"
        items.append((clean_key, clean_val))
    return tuple(items)


def _format_prom_labels(
    labels: tuple[tuple[str, str], ...],
    extra: Mapping[str, str] | None = None,
) -> str:
    merged = list(labels)
    if extra:
        for k, v in extra.items():
            merged.append((str(k), str(v)))
    if not merged:
        return ""
    parts = []
    for k, v in merged:
        escaped = v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
        parts.append(f'{k}="{escaped}"')
    return "{" + ",".join(parts) + "}"


def _serialize_labels_key(labels: tuple[tuple[str, str], ...]) -> str:
    return json.dumps(labels, separators=(",", ":"))[:500]


def _deserialize_labels_key(raw: str) -> tuple[tuple[str, str], ...]:
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            return ()
        out: list[tuple[str, str]] = []
        for item in parsed:
            if isinstance(item, list) and len(item) == 2:
                k = str(item[0]).strip().lower()
                if k in FORBIDDEN_METRIC_LABELS:
                    continue
                out.append((k, str(item[1])))
        return tuple(out)
    except Exception:
        return ()


@dataclass
class _HistogramAccumulator:
    buckets: tuple[float, ...]
    counts: list[int]
    total_sum: float = 0.0
    total_count: int = 0


class MetricsRegistry:
    """Thread-safe low-cardinality metrics store with optional PostgreSQL cross-worker sync."""

    def __init__(self, *, strict_labels: bool = False) -> None:
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._strict_labels = strict_labels
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._histograms: dict[
            tuple[str, tuple[tuple[str, str], ...]], _HistogramAccumulator
        ] = {}
        self._pending_counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._pending_gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._pending_histograms: dict[
            tuple[str, tuple[tuple[str, str], ...]], _HistogramAccumulator
        ] = {}
        self._pending_event_count: int = 0
        self._session_factory: Callable[[], Session] | None = None
        self._last_gauge_prune_monotonic: float = 0.0
        self._descriptions: dict[str, str] = {
            "vira_http_requests_total": "Total API HTTP requests by method, path template, and status class.",
            "vira_http_errors_total": "Total API HTTP 4xx/5xx error responses.",
            "vira_http_request_duration_ms": "API HTTP request duration in milliseconds.",
            "vira_workflow_submissions_total": "Total refund workflow ingestion outcomes.",
            "vira_workflow_completions_total": "Total completed or paused workflow outcomes.",
            "vira_workflow_stage_duration_ms": "Workflow stage duration in milliseconds.",
            "vira_agent_executions_total": "Total individual AI agent executions by agent and status.",
            "vira_agent_duration_ms": "Individual AI agent execution duration in milliseconds.",
            "vira_eligibility_outcomes_total": "Total refund eligibility routing evaluations.",
            "vira_human_review_queue_size": "Observed pending/need_evidence approvals waiting in queue.",
            "vira_payment_attempts_total": "Total payment execution attempts by outcome.",
            "vira_reconciliation_cases_total": "Total reconciliation case outcomes and transitions.",
            "vira_reconciliation_escalations_total": "Total manual reconciliation finance escalations.",
            "vira_notifications_total": "Total customer notifications attempted by event and status.",
            "vira_rate_limit_rejections_total": "Total HTTP 429 rate-limit rejections by backend.",
            "vira_alerts_total": "Total operational alerts emitted or deduplicated.",
            "vira_db_pool_connections": "Database and checkpointer connection pool counts.",
            "vira_external_provider_calls_total": "Total external provider calls by provider, operation, and outcome.",
            "vira_external_provider_duration_ms": "External provider call latency in milliseconds.",
        }
        self._gauge_providers: list[Callable[["MetricsRegistry"], None]] = []

    def configure_shared_store(self, session_factory: Callable[[], Session] | None) -> None:
        """Attach (or detach) a SQLAlchemy session factory for multi-worker metric aggregation."""
        with self._lock:
            self._session_factory = session_factory

    def reset(self, *, clear_shared_store: bool = False) -> None:
        """Clear accumulated local metrics (and optionally shared PostgreSQL rows in tests)."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._pending_counters.clear()
            self._pending_gauges.clear()
            self._pending_histograms.clear()
            self._pending_event_count = 0
            sf = self._session_factory

        if clear_shared_store and sf is not None:
            db: Session | None = None
            try:
                db = sf()
                db.execute(
                    text("DELETE FROM ops_metric_aggregates WHERE metric_kind IN ('counter','gauge','histogram')")
                )
                db.commit()
            except Exception as exc:
                if db is not None:
                    try:
                        db.rollback()
                    except Exception:
                        pass
                logger.debug("Metrics shared store reset skipped: %s", type(exc).__name__)
            finally:
                if db is not None:
                    db.close()

    def register_gauge_provider(self, provider: Callable[["MetricsRegistry"], None]) -> None:
        with self._lock:
            if provider not in self._gauge_providers:
                self._gauge_providers.append(provider)

    def has_pending_deltas(self) -> bool:
        """Return True when local buffered deltas await a flush to shared storage."""
        with self._lock:
            return bool(
                self._pending_counters or self._pending_gauges or self._pending_histograms
            )

    def pending_counts(self) -> dict[str, int]:
        """Return buffered pending series counts (diagnostics/testing only)."""
        with self._lock:
            return {
                "counters": len(self._pending_counters),
                "gauges": len(self._pending_gauges),
                "histograms": len(self._pending_histograms),
                "events": self._pending_event_count,
            }

    def inc_counter(
        self,
        name: str,
        labels: Mapping[str, Any] | None = None,
        amount: float = 1.0,
    ) -> None:
        if amount < 0:
            return
        should_flush = False
        try:
            norm = _normalize_labels(labels, strict=self._strict_labels)
            with self._lock:
                key = (name, norm)
                self._counters[key] = self._counters.get(key, 0.0) + float(amount)
                if self._session_factory is not None:
                    if key in self._pending_counters or len(self._pending_counters) < _MAX_PENDING_KEYS:
                        self._pending_counters[key] = self._pending_counters.get(key, 0.0) + float(
                            amount
                        )
                        self._pending_event_count += 1
                        should_flush = self._pending_event_count >= _PENDING_FLUSH_THRESHOLD
        except ValueError:
            raise
        except Exception as exc:
            logger.debug("Metrics inc_counter skipped for %s: %s", name, type(exc).__name__)
        if should_flush:
            self.flush()

    def set_gauge(
        self,
        name: str,
        value: float,
        labels: Mapping[str, Any] | None = None,
    ) -> None:
        try:
            norm = _normalize_labels(labels, strict=self._strict_labels)
            with self._lock:
                key = (name, norm)
                self._gauges[key] = float(value)
                if self._session_factory is not None:
                    if key in self._pending_gauges or len(self._pending_gauges) < _MAX_PENDING_KEYS:
                        self._pending_gauges[key] = float(value)
        except ValueError:
            raise
        except Exception as exc:
            logger.debug("Metrics set_gauge skipped for %s: %s", name, type(exc).__name__)

    def observe_histogram(
        self,
        name: str,
        value: float,
        labels: Mapping[str, Any] | None = None,
        buckets: tuple[float, ...] = DEFAULT_DURATION_BUCKETS_MS,
    ) -> None:
        if value < 0:
            value = 0.0
        should_flush = False
        try:
            norm = _normalize_labels(labels, strict=self._strict_labels)
            with self._lock:
                key = (name, norm)
                acc = self._histograms.get(key)
                if acc is None:
                    acc = _HistogramAccumulator(buckets=buckets, counts=[0] * len(buckets))
                    self._histograms[key] = acc
                acc.total_count += 1
                acc.total_sum += float(value)
                for idx, bound in enumerate(acc.buckets):
                    if value <= bound:
                        acc.counts[idx] += 1

                if self._session_factory is not None:
                    p_acc = self._pending_histograms.get(key)
                    if p_acc is None and len(self._pending_histograms) < _MAX_PENDING_KEYS:
                        p_acc = _HistogramAccumulator(buckets=buckets, counts=[0] * len(buckets))
                        self._pending_histograms[key] = p_acc
                    if p_acc is not None and p_acc.buckets == buckets:
                        p_acc.total_count += 1
                        p_acc.total_sum += float(value)
                        for idx, bound in enumerate(p_acc.buckets):
                            if value <= bound:
                                p_acc.counts[idx] += 1
                        self._pending_event_count += 1
                        should_flush = self._pending_event_count >= _PENDING_FLUSH_THRESHOLD
        except ValueError:
            raise
        except Exception as exc:
            logger.debug("Metrics observe_histogram skipped for %s: %s", name, type(exc).__name__)
        if should_flush:
            self.flush()

    def flush(self, *, timeout_seconds: float | None = None) -> bool:
        """Serialize & atomically flush pending metric deltas to PostgreSQL cleanly.

        Only clears drained deltas from retry state after DB commit succeeds; failed flushes
        re-queue pending deltas safely for subsequent retries without double counting.
        """
        acquired = (
            self._flush_lock.acquire(timeout=max(0.05, float(timeout_seconds)))
            if timeout_seconds is not None
            else self._flush_lock.acquire()
        )
        if not acquired:
            return False

        try:
            with self._lock:
                sf = self._session_factory
                if sf is None:
                    return True
                if not (
                    self._pending_counters or self._pending_gauges or self._pending_histograms
                ):
                    return True
                counters = self._pending_counters
                gauges = self._pending_gauges
                histograms = self._pending_histograms
                drained_events = self._pending_event_count
                self._pending_counters = {}
                self._pending_gauges = {}
                self._pending_histograms = {}
                self._pending_event_count = 0

            db: Session | None = None
            committed = False
            try:
                db = sf()
                bind = db.get_bind()
                if getattr(getattr(bind, "dialect", None), "name", "") != "postgresql":
                    return True

                # Sort deterministically by (metric_kind, metric_name, labels_key) to prevent lock inversions.
                for (name, labels), delta in sorted(
                    counters.items(), key=lambda x: (x[0][0], _serialize_labels_key(x[0][1]))
                ):
                    lkey = _serialize_labels_key(labels)
                    db.execute(
                        text(
                            """
                            INSERT INTO ops_metric_aggregates (
                                metric_kind, metric_name, labels_key, labels_json, counter_value, hist_count, hist_sum, buckets_json, updated_at
                            ) VALUES (
                                'counter', :name, :lkey, :ljson, :val, 0, 0.0, '[]', now()
                            )
                            ON CONFLICT (metric_kind, metric_name, labels_key)
                            DO UPDATE SET
                                counter_value = ops_metric_aggregates.counter_value + EXCLUDED.counter_value,
                                updated_at = now()
                            """
                        ),
                        {"name": name[:120], "lkey": lkey, "ljson": lkey, "val": float(delta)},
                    )

                for (name, labels), val in sorted(
                    gauges.items(), key=lambda x: (x[0][0], _serialize_labels_key(x[0][1]))
                ):
                    lkey = _serialize_labels_key(labels)
                    db.execute(
                        text(
                            """
                            INSERT INTO ops_metric_aggregates (
                                metric_kind, metric_name, labels_key, labels_json, counter_value, hist_count, hist_sum, buckets_json, updated_at
                            ) VALUES (
                                'gauge', :name, :lkey, :ljson, :val, 0, 0.0, '[]', now()
                            )
                            ON CONFLICT (metric_kind, metric_name, labels_key)
                            DO UPDATE SET
                                counter_value = EXCLUDED.counter_value,
                                updated_at = now()
                            """
                        ),
                        {"name": name[:120], "lkey": lkey, "ljson": lkey, "val": float(val)},
                    )

                for (name, labels), acc in sorted(
                    histograms.items(), key=lambda x: (x[0][0], _serialize_labels_key(x[0][1]))
                ):
                    lkey = _serialize_labels_key(labels)
                    bjson = json.dumps(acc.counts, separators=(",", ":"))
                    db.execute(
                        text(
                            """
                            INSERT INTO ops_metric_aggregates (
                                metric_kind, metric_name, labels_key, labels_json, counter_value, hist_count, hist_sum, buckets_json, updated_at
                            ) VALUES (
                                'histogram', :name, :lkey, :ljson, 0.0, :hcount, :hsum, :bjson, now()
                            )
                            ON CONFLICT (metric_kind, metric_name, labels_key)
                            DO UPDATE SET
                                hist_count = ops_metric_aggregates.hist_count + EXCLUDED.hist_count,
                                hist_sum = ops_metric_aggregates.hist_sum + EXCLUDED.hist_sum,
                                buckets_json = COALESCE(
                                    (
                                        SELECT jsonb_agg(
                                            COALESCE((ops_metric_aggregates.buckets_json::jsonb ->> idx)::bigint, 0)
                                            + COALESCE((EXCLUDED.buckets_json::jsonb ->> idx)::bigint, 0)
                                        )::text
                                        FROM generate_series(0, jsonb_array_length(EXCLUDED.buckets_json::jsonb) - 1) AS idx
                                    ),
                                    EXCLUDED.buckets_json
                                ),
                                updated_at = now()
                            """
                        ),
                        {
                            "name": name[:120],
                            "lkey": lkey,
                            "ljson": lkey,
                            "hcount": int(acc.total_count),
                            "hsum": float(acc.total_sum),
                            "bjson": bjson,
                        },
                    )

                now_mono = time.monotonic()
                if (now_mono - self._last_gauge_prune_monotonic) >= 60.0:
                    self._last_gauge_prune_monotonic = now_mono
                    cutoff = datetime.now(timezone.utc) - timedelta(seconds=_STALE_GAUGE_TTL_SECONDS)
                    db.execute(
                        text(
                            "DELETE FROM ops_metric_aggregates WHERE metric_kind = 'gauge' AND updated_at < :cutoff"
                        ),
                        {"cutoff": cutoff},
                    )

                db.commit()
                committed = True
                return True
            except Exception as exc:
                if db is not None and not committed:
                    try:
                        db.rollback()
                    except Exception:
                        pass
                logger.debug("Metrics shared flush isolated (%s)", type(exc).__name__)
                if not committed:
                    with self._lock:
                        self._pending_event_count += drained_events
                        for key, val in counters.items():
                            if key in self._pending_counters or len(self._pending_counters) < _MAX_PENDING_KEYS:
                                self._pending_counters[key] = self._pending_counters.get(key, 0.0) + val
                        for key, val in gauges.items():
                            if key not in self._pending_gauges and len(self._pending_gauges) < _MAX_PENDING_KEYS:
                                self._pending_gauges[key] = val
                        for key, acc in histograms.items():
                            existing = self._pending_histograms.get(key)
                            if existing is None and len(self._pending_histograms) < _MAX_PENDING_KEYS:
                                self._pending_histograms[key] = acc
                            elif existing is not None and existing.buckets == acc.buckets:
                                existing.total_count += acc.total_count
                                existing.total_sum += acc.total_sum
                                for idx in range(len(existing.counts)):
                                    existing.counts[idx] += acc.counts[idx]
                return False
            finally:
                if db is not None:
                    try:
                        db.close()
                    except Exception:
                        pass
        finally:
            self._flush_lock.release()

    # Domain helpers (strictly low-cardinality, never blocking caller on errors)

    def record_http_request(
        self,
        *,
        method: str,
        path_template: str,
        status_code: int,
        duration_ms: float,
    ) -> None:
        status_class = f"{status_code // 100}xx"
        self.inc_counter(
            "vira_http_requests_total",
            {"method": method.upper(), "path": path_template, "status_class": status_class},
        )
        self.observe_histogram(
            "vira_http_request_duration_ms",
            duration_ms,
            {"method": method.upper(), "path": path_template},
        )
        if status_code >= 400:
            self.inc_counter(
                "vira_http_errors_total",
                {"method": method.upper(), "path": path_template, "status_code": str(status_code)},
            )

    def record_workflow_submission(self, outcome: str) -> None:
        self.inc_counter("vira_workflow_submissions_total", {"outcome": outcome})

    def record_workflow_completion(self, *, workflow_status: str, routing_decision: str | None) -> None:
        self.inc_counter(
            "vira_workflow_completions_total",
            {
                "workflow_status": workflow_status,
                "routing_decision": routing_decision or "none",
            },
        )

    def record_workflow_stage(self, *, stage: str, outcome: str, duration_ms: float) -> None:
        self.observe_histogram(
            "vira_workflow_stage_duration_ms",
            duration_ms,
            {"stage": stage, "outcome": outcome},
        )

    def record_agent_execution(self, *, agent_name: str, status: str, duration_ms: float) -> None:
        self.inc_counter(
            "vira_agent_executions_total",
            {"agent_name": agent_name, "status": status},
        )
        self.observe_histogram(
            "vira_agent_duration_ms",
            duration_ms,
            {"agent_name": agent_name},
        )

    def record_eligibility_outcome(self, eligibility_status: str) -> None:
        self.inc_counter(
            "vira_eligibility_outcomes_total",
            {"eligibility_status": eligibility_status},
        )

    def record_payment_attempt(self, outcome: str) -> None:
        self.inc_counter("vira_payment_attempts_total", {"outcome": outcome})

    def record_reconciliation_event(
        self,
        *,
        action: str,
        status: str,
        escalated: bool = False,
    ) -> None:
        self.inc_counter(
            "vira_reconciliation_cases_total",
            {"action": action, "status": status},
        )
        if escalated:
            self.inc_counter("vira_reconciliation_escalations_total", {"status": status})

    def record_notification_delivery(self, *, event_type: str, delivery_status: str) -> None:
        self.inc_counter(
            "vira_notifications_total",
            {"event_type": event_type, "delivery_status": delivery_status},
        )

    def record_rate_limit_rejection(self, backend: str) -> None:
        self.inc_counter("vira_rate_limit_rejections_total", {"backend": backend})

    def record_alert(self, *, alert_type: str, status: str) -> None:
        self.inc_counter("vira_alerts_total", {"alert_type": alert_type, "status": status})

    def record_external_provider_call(
        self,
        *,
        provider: str,
        operation: str,
        outcome: str,
        duration_ms: float | None = None,
    ) -> None:
        clean_provider = str(provider).strip().lower()[:32] or "unknown"
        clean_op = str(operation).strip().lower()[:32] or "unknown"
        clean_outcome = str(outcome).strip().lower()[:32] or "unknown"
        self.inc_counter(
            "vira_external_provider_calls_total",
            {
                "provider": clean_provider,
                "operation": clean_op,
                "outcome": clean_outcome,
            },
        )
        if duration_ms is not None:
            self.observe_histogram(
                "vira_external_provider_duration_ms",
                float(duration_ms),
                {"provider": clean_provider, "operation": clean_op},
            )

    def _refresh_gauge_providers(self) -> None:
        with self._lock:
            providers = list(self._gauge_providers)
        for provider in providers:
            try:
                provider(self)
            except Exception as exc:
                logger.debug("Gauge provider refresh skipped: %s", type(exc).__name__)

    def _collect_effective_series(
        self,
    ) -> tuple[
        dict[tuple[str, tuple[tuple[str, str], ...]], float],
        dict[tuple[str, tuple[tuple[str, str], ...]], float],
        dict[tuple[str, tuple[tuple[str, str], ...]], _HistogramAccumulator],
    ]:
        with self._lock:
            sf = self._session_factory

        if sf is not None:
            self.flush()
            db: Session | None = None
            try:
                db = sf()
                bind = db.get_bind()
                if getattr(getattr(bind, "dialect", None), "name", "") == "postgresql":
                    cutoff = datetime.now(timezone.utc) - timedelta(seconds=_STALE_GAUGE_TTL_SECONDS)
                    rows = (
                        db.execute(
                            text(
                                """
                                SELECT metric_kind, metric_name, labels_json, counter_value, hist_count, hist_sum, buckets_json
                                FROM ops_metric_aggregates
                                WHERE metric_kind IN ('counter', 'histogram')
                                   OR (metric_kind = 'gauge' AND updated_at >= :cutoff)
                                """
                            ),
                            {"cutoff": cutoff},
                        )
                        .mappings()
                        .all()
                    )
                    counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
                    gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
                    histograms: dict[tuple[str, tuple[tuple[str, str], ...]], _HistogramAccumulator] = {}
                    for r in rows:
                        kind = str(r["metric_kind"])
                        name = str(r["metric_name"])
                        labels = _deserialize_labels_key(str(r["labels_json"]))
                        if kind == "counter":
                            counters[(name, labels)] = float(r["counter_value"] or 0.0)
                        elif kind == "gauge":
                            gauges[(name, labels)] = float(r["counter_value"] or 0.0)
                        elif kind == "histogram":
                            try:
                                parsed_counts = json.loads(str(r["buckets_json"] or "[]"))
                                counts = [int(c) for c in parsed_counts]
                            except Exception:
                                counts = [0] * len(DEFAULT_DURATION_BUCKETS_MS)
                            if len(counts) != len(DEFAULT_DURATION_BUCKETS_MS):
                                counts = (counts + [0] * len(DEFAULT_DURATION_BUCKETS_MS))[
                                    : len(DEFAULT_DURATION_BUCKETS_MS)
                                ]
                            histograms[(name, labels)] = _HistogramAccumulator(
                                buckets=DEFAULT_DURATION_BUCKETS_MS,
                                counts=counts,
                                total_sum=float(r["hist_sum"] or 0.0),
                                total_count=int(r["hist_count"] or 0),
                            )
                    return counters, gauges, histograms
            except Exception as exc:
                logger.debug("Metrics shared read fallback to local (%s)", type(exc).__name__)
            finally:
                if db is not None:
                    db.close()

        with self._lock:
            counters_copy = dict(self._counters)
            gauges_copy = dict(self._gauges)
            hist_copy = {
                k: _HistogramAccumulator(
                    buckets=v.buckets,
                    counts=list(v.counts),
                    total_sum=v.total_sum,
                    total_count=v.total_count,
                )
                for k, v in self._histograms.items()
            }
            return counters_copy, gauges_copy, hist_copy

    def snapshot(self) -> dict[str, Any]:
        """Return a structured JSON snapshot of shared counters, gauges, and histograms."""
        self._refresh_gauge_providers()
        counters_map, gauges_map, histograms_map = self._collect_effective_series()
        counters = [
            {"name": name, "labels": dict(labels), "value": value}
            for (name, labels), value in sorted(counters_map.items())
        ]
        gauges = [
            {"name": name, "labels": dict(labels), "value": value}
            for (name, labels), value in sorted(gauges_map.items())
        ]
        histograms = [
            {
                "name": name,
                "labels": dict(labels),
                "count": acc.total_count,
                "sum": round(acc.total_sum, 3),
            }
            for (name, labels), acc in sorted(histograms_map.items())
        ]
        return {
            "counters": counters,
            "gauges": gauges,
            "histograms": histograms,
        }

    def render_prometheus(self) -> str:
        """Render all shared metrics in Prometheus text exposition format (0.0.4)."""
        self._refresh_gauge_providers()
        counters_map, gauges_map, histograms_map = self._collect_effective_series()
        lines: list[str] = []
        emitted_headers: set[str] = set()

        def _header(metric_name: str, mtype: str) -> None:
            if metric_name in emitted_headers:
                return
            emitted_headers.add(metric_name)
            desc = self._descriptions.get(metric_name, f"Metric {metric_name}.")
            lines.append(f"# HELP {metric_name} {desc}")
            lines.append(f"# TYPE {metric_name} {mtype}")

        for (name, labels), value in sorted(counters_map.items()):
            _header(name, "counter")
            lines.append(f"{name}{_format_prom_labels(labels)} {value:g}")

        for (name, labels), value in sorted(gauges_map.items()):
            _header(name, "gauge")
            lines.append(f"{name}{_format_prom_labels(labels)} {value:g}")

        for (name, labels), acc in sorted(histograms_map.items()):
            _header(name, "histogram")
            for bound, b_count in zip(acc.buckets, acc.counts, strict=True):
                lines.append(
                    f"{name}_bucket{_format_prom_labels(labels, {'le': f'{bound:g}'})} {b_count}"
                )
            lines.append(
                f"{name}_bucket{_format_prom_labels(labels, {'le': '+Inf'})} {acc.total_count}"
            )
            lines.append(f"{name}_sum{_format_prom_labels(labels)} {acc.total_sum:.3f}")
            lines.append(f"{name}_count{_format_prom_labels(labels)} {acc.total_count}")

        return "\n".join(lines) + ("\n" if lines else "")


metrics_registry = MetricsRegistry()
