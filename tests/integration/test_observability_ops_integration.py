from decimal import Decimal
import hashlib
import struct
import time
import uuid

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import text

from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator
from src.api.rate_limiter import PostgresRateLimiter, cleanup_expired_rate_limits
from src.database.connection import SessionLocal, engine
from src.database.crud.approval import get_approvals_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.models import (
    AuditLog,
    Customer,
    HumanApproval,
    Notification,
    Order,
    PaymentAttempt,
    PaymentTransaction,
    ReconciliationCase,
    RefundRequest,
    WorkflowThread,
)
from src.rag import (
    DEFAULT_POLICIES_DIR,
    MockEmbeddingProvider,
    chunk_policy_documents,
    index_policy_chunks,
    load_policy_documents,
)
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.services.alerting import alert_manager
from src.services.notification_service import MockEmailNotificationProvider
from src.services.payment_gateway import MockPaymentGateway
from src.utils.metrics import metrics_registry


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _cleanup_domain_rows(db, customer_ids: list[int], order_ids: list[int]) -> None:
    if order_ids:
        refund_ids = [
            r.refund_id
            for r in db.query(RefundRequest).filter(RefundRequest.order_id.in_(order_ids)).all()
        ]
        if refund_ids:
            db.query(WorkflowThread).filter(
                WorkflowThread.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(AuditLog).filter(AuditLog.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
            db.query(Notification).filter(Notification.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
            db.query(ReconciliationCase).filter(
                ReconciliationCase.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(PaymentAttempt).filter(
                PaymentAttempt.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(HumanApproval).filter(
                HumanApproval.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(RefundRequest).filter(
                RefundRequest.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
        db.query(PaymentTransaction).filter(
            PaymentTransaction.order_id.in_(order_ids)
        ).delete(synchronize_session=False)
        db.query(Order).filter(Order.order_id.in_(order_ids)).delete(
            synchronize_session=False
        )
    if customer_ids:
        db.query(Customer).filter(Customer.customer_id.in_(customer_ids)).delete(
            synchronize_session=False
        )
    db.commit()


def _setup_indexed_chroma(tmp_path):
    provider = MockEmbeddingProvider(dimension=128)
    persist_dir = str(tmp_path / f"chroma_obs_{uuid.uuid4().hex[:8]}")
    collection_name = f"obs_policies_{uuid.uuid4().hex[:8]}"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks,
        embedding_provider=provider,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    return persist_dir, collection_name, provider


def test_postgres_readiness_end_to_end_metrics_alerts_and_zero_pii_ops_summary(db, tmp_path):
    metrics_registry.reset()
    alert_manager.reset()
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []
    pii_email = f"secret.pii.{uuid.uuid4().hex[:6]}@example.com"
    pii_name = "SecretCustomer NameHere"

    try:
        cust = create_customer(
            db,
            CustomerCreate(name=pii_name, email=pii_email),
        )
        created_customers.append(cust.customer_id)
        order = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("95.00"))
        )
        created_orders.append(order.order_id)
        pay = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("95.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        auth = DevTokenAuthenticator(
            {
                "tok-cust": AuthenticatedCaller(
                    caller_id="cust-obs",
                    role="customer",
                    customer_id=cust.customer_id,
                    is_dev_auth=True,
                ),
                "tok-rev": AuthenticatedCaller(
                    caller_id="rev-obs",
                    role="human_reviewer",
                    reviewer_id="alice_reviewer",
                    is_dev_auth=True,
                ),
                "tok-fin": AuthenticatedCaller(
                    caller_id="fin-obs",
                    role="finance_reviewer",
                    reviewer_id="fin_alice",
                    is_dev_auth=True,
                ),
                "tok-ops": AuthenticatedCaller(
                    caller_id="ops-obs-admin",
                    role="admin",
                    is_dev_auth=True,
                ),
            }
        )

        # Simulate gateway exception after human approval to verify unknown-outcome & escalation alerting
        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            authenticator=auth,
            reviewer_authorizer=lambda r: r == "alice_reviewer",
            finance_authorizer=lambda r: r == "fin_alice",
            ops_authorizer=lambda cid: cid == "ops-obs-admin",
            metrics_token="int-metrics-tok",
            rate_limiter=PostgresRateLimiter(session_factory=SessionLocal, limit_per_minute=200),
            rate_limit_enabled=True,
            default_gateway=MockPaymentGateway("exception"),
            default_email_provider=MockEmailNotificationProvider("success"),
        )

        with TestClient(app) as client:
            r_ready = client.get("/health/ready", headers={"X-Request-ID": "obs-ready-1"})
            assert r_ready.status_code == 200
            assert r_ready.headers["X-Request-ID"] == "obs-ready-1"
            ready_json = r_ready.json()
            assert ready_json["status"] == "ready"
            assert ready_json["db_ok"] is True
            assert ready_json["checkpointer_ok"] is True
            assert ready_json["checkpointer_type"] == "PostgresSaver"
            assert ready_json["thread_store_ok"] is True
            assert ready_json["chroma_ok"] is True
            assert ready_json["rate_limiter_ok"] is True
            assert "sqlalchemy" in ready_json["pool_stats"]
            assert "postgres_checkpointer" in ready_json["pool_stats"]

            # Submit refund (triggers all 5 parallel agents + eligibility + HITL pause)
            r_sub = client.post(
                "/api/v1/refunds",
                headers={
                    "Authorization": "Bearer tok-cust",
                    "X-Request-ID": "obs-submit-1",
                },
                json={
                    "order_id": order.order_id,
                    "transaction_id": pay.transaction_id,
                    "refund_amount": "95.00",
                    "refund_reason": "Damaged ceramic lamp arrived cracked inside crushed box",
                    "customer_message": "Thank you for inspecting this damaged lamp.",
                    "idempotency_key": f"obs-idem-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["cracked ceramic lamp"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert r_sub.status_code == 202
            assert r_sub.headers["X-Request-ID"] == "obs-submit-1"
            refund_id = r_sub.json()["refund_id"]

            # Approve via authorized human reviewer -> gateway exception -> unknown/escalation alert
            approvals = get_approvals_by_refund_id(db, refund_id)
            assert len(approvals) == 1
            approval_id = approvals[0].approval_id

            assert (
                client.post(
                    f"/api/v1/reviews/{approval_id}/claim",
                    headers={"Authorization": "Bearer tok-rev"},
                ).status_code
                == 200
            )
            r_dec = client.post(
                f"/api/v1/reviews/{approval_id}/decision",
                headers={"Authorization": "Bearer tok-rev"},
                json={"decision": "approved", "comments": "Verified damaged lamp"},
            )
            assert r_dec.status_code == 200
            assert r_dec.json()["workflow_status"] == "manual_reconciliation_required"

            recon_case = (
                db.query(ReconciliationCase)
                .filter(ReconciliationCase.refund_id == refund_id)
                .first()
            )
            assert recon_case is not None
            assert (
                client.post(
                    f"/api/v1/reconciliation/cases/{recon_case.case_id}/escalate",
                    headers={"Authorization": "Bearer tok-fin"},
                    json={"escalation_reason": "Gateway timeout requires settlement trace"},
                ).status_code
                == 200
            )

            # Verify Prometheus /metrics output: populated and zero PII/cardinality leaks
            r_prom = client.get("/metrics", headers={"X-Metrics-Token": "int-metrics-tok"})
            assert r_prom.status_code == 200
            prom_text = r_prom.text
            assert "vira_agent_executions_total" in prom_text
            assert "vira_workflow_submissions_total" in prom_text
            assert "vira_eligibility_outcomes_total" in prom_text
            assert "vira_payment_attempts_total" in prom_text
            assert "vira_reconciliation_escalations_total" in prom_text
            assert "vira_db_pool_connections" in prom_text
            assert pii_email not in prom_text
            assert pii_name not in prom_text
            assert f'refund_id="{refund_id}"' not in prom_text

            # Verify /api/v1/ops/summary returns real aggregate DB counts + alerts + zero PII
            r_ops = client.get(
                "/api/v1/ops/summary",
                headers={"Authorization": "Bearer tok-ops"},
            )
            assert r_ops.status_code == 200
            ops_body = r_ops.json()
            assert ops_body["total_refunds"] >= 1
            assert len(ops_body["agent_metrics"]) == 5
            ops_raw = str(ops_body)
            assert pii_email not in ops_raw
            assert pii_name not in ops_raw
            alert_types = {a["alert_type"] for a in ops_body["recent_alerts"]}
            assert "PAYMENT_OUTCOME_UNKNOWN" in alert_types
            assert "MANUAL_RECONCILIATION_ESCALATED" in alert_types
    finally:
        _cleanup_domain_rows(db, created_customers, created_orders)


def test_postgres_rate_limit_bounded_cleanup_and_advisory_lock_contention(db):
    prefix = f"rl-cleanup-{uuid.uuid4().hex[:8]}"
    now_epoch = int(time.time())
    current_win = (now_epoch // 60) * 60
    old_win_1 = current_win - 7200
    old_win_2 = current_win - 7140
    old_win_3 = current_win - 7080

    lock_key = struct.unpack(
        ">q", hashlib.sha256(b"vira-rate-limit-cleanup").digest()[:8]
    )[0]

    try:
        for idx, win in enumerate([old_win_1, old_win_2, old_win_3, current_win]):
            db.execute(
                text(
                    """
                    INSERT INTO api_rate_limits (rate_key, window_start, request_count)
                    VALUES (:k, :w, :c)
                    ON CONFLICT (rate_key, window_start) DO NOTHING
                    """
                ),
                {"k": f"{prefix}-{idx}", "w": win, "c": 1},
            )
        db.commit()

        # 1. Contention check: hold advisory lock on dedicated connection -> cleanup skips cleanly
        lock_conn = engine.connect().execution_options(isolation_level="AUTOCOMMIT")
        try:
            acquired = bool(
                lock_conn.execute(
                    text("SELECT pg_try_advisory_lock(:lk)"), {"lk": lock_key}
                ).scalar()
            )
            assert acquired is True
            skipped = cleanup_expired_rate_limits(
                session_factory=SessionLocal,
                retention_seconds=3600,
                batch_size=2,
            )
            assert skipped.skipped_locked is True
            assert skipped.deleted_count == 0
        finally:
            lock_conn.execute(text("SELECT pg_advisory_unlock(:lk)"), {"lk": lock_key})
            lock_conn.close()

        # 2. Bounded batch_size=2 deletes at most 2 expired rows, preserving 3rd expired & active row
        batch1 = cleanup_expired_rate_limits(
            session_factory=SessionLocal,
            retention_seconds=3600,
            batch_size=2,
        )
        assert batch1.skipped_locked is False
        assert batch1.deleted_count == 2

        remaining_prefix = (
            db.execute(
                text("SELECT rate_key, window_start FROM api_rate_limits WHERE rate_key LIKE :p"),
                {"p": f"{prefix}-%"},
            )
            .mappings()
            .all()
        )
        # Ensure active current_win row is definitely preserved
        assert any(r["rate_key"] == f"{prefix}-3" for r in remaining_prefix)

        # 3. Drain remaining expired row -> active window still preserved
        cleanup_expired_rate_limits(
            session_factory=SessionLocal,
            retention_seconds=3600,
            batch_size=500,
        )
        after_rows = (
            db.execute(
                text("SELECT rate_key FROM api_rate_limits WHERE rate_key LIKE :p"),
                {"p": f"{prefix}-%"},
            )
            .scalars()
            .all()
        )
        assert after_rows == [f"{prefix}-3"]
    finally:
        db.execute(
            text("DELETE FROM api_rate_limits WHERE rate_key LIKE :p"),
            {"p": f"{prefix}-%"},
        )
        db.commit()


def test_cross_worker_shared_metrics_and_alert_deduplication_and_restart_persistence():
    from concurrent.futures import ThreadPoolExecutor

    from src.services.alerting import OperationalAlertManager
    from src.utils.metrics import MetricsRegistry

    # Isolate shared tables at start & finish of test
    worker1_metrics = MetricsRegistry()
    worker2_metrics = MetricsRegistry()
    worker1_alerts = OperationalAlertManager()
    worker2_alerts = OperationalAlertManager()
    worker1_metrics.configure_shared_store(SessionLocal)
    worker2_metrics.configure_shared_store(SessionLocal)
    worker1_alerts.configure_shared_store(SessionLocal)
    worker2_alerts.configure_shared_store(SessionLocal)

    worker1_metrics.reset(clear_shared_store=True)
    worker1_alerts.reset(clear_shared_store=True)

    try:
        # 1. Worker 1 records HTTP, agent, and payment metrics & flushes cleanly
        worker1_metrics.record_http_request(
            method="POST", path_template="/api/v1/refunds", status_code=202, duration_ms=120.0
        )
        worker1_metrics.record_agent_execution(
            agent_name="policy_rag", status="succeeded", duration_ms=35.0
        )
        assert worker1_metrics.flush() is True

        # Worker 2 records its own request & flushes cleanly -> NO double counting!
        worker2_metrics.record_http_request(
            method="POST", path_template="/api/v1/refunds", status_code=202, duration_ms=80.0
        )
        assert worker2_metrics.flush() is True

        # Worker 2 Prometheus scrape sees BOTH workers' exact sum & histogram counts!
        prom = worker2_metrics.render_prometheus()
        assert (
            'vira_http_requests_total{method="POST",path="/api/v1/refunds",status_class="2xx"} 2'
            in prom
        )
        assert 'vira_http_request_duration_ms_count{method="POST",path="/api/v1/refunds"} 2' in prom
        assert 'vira_http_request_duration_ms_sum{method="POST",path="/api/v1/refunds"} 200.000' in prom
        assert 'vira_agent_executions_total{agent_name="policy_rag",status="succeeded"} 1' in prom

        # Concurrent multi-thread counter increments across worker registries
        def _bump(idx: int) -> None:
            reg = worker1_metrics if idx % 2 == 0 else worker2_metrics
            reg.inc_counter("vira_concurrent_test_total", {"worker_group": "shared"})
            reg.flush()

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_bump, range(24)))

        snap = worker2_metrics.snapshot()
        conc = [
            c
            for c in snap["counters"]
            if c["name"] == "vira_concurrent_test_total"
        ]
        assert len(conc) == 1
        assert conc[0]["value"] == 24.0

        # 2. Cross-worker alert deduplication under concurrent calls
        def _emit_concurrent(idx: int) -> bool:
            mgr = worker1_alerts if idx % 2 == 0 else worker2_alerts
            return mgr.emit_alert(
                alert_type="PAYMENT_OUTCOME_UNKNOWN",
                severity="critical",
                dedup_key="concurrent-cw-refund-500",
                component="payment_gateway",
                summary="Concurrent unknown outcome for alice@example.com",
                refund_id=500,
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            alert_outcomes = list(pool.map(_emit_concurrent, range(10)))

        assert alert_outcomes.count(True) == 1
        assert alert_outcomes.count(False) == 9

        # Cross-worker consecutive gateway failures threshold (spread across worker1 & worker2)
        assert worker1_alerts.record_gateway_outcome(outcome="failed", refund_id=1, threshold=3) is False
        assert worker2_alerts.record_gateway_outcome(outcome="error", refund_id=2, threshold=3) is False
        assert worker1_alerts.record_gateway_outcome(outcome="unknown", refund_id=3, threshold=3) is True

        # 3. Simulate worker restart -> fresh instances still see alerts & deduplicate!
        restarted_metrics = MetricsRegistry()
        restarted_alerts = OperationalAlertManager()
        restarted_metrics.configure_shared_store(SessionLocal)
        restarted_alerts.configure_shared_store(SessionLocal)

        assert restarted_alerts.emit_alert(
            alert_type="PAYMENT_OUTCOME_UNKNOWN",
            severity="critical",
            dedup_key="concurrent-cw-refund-500",
            component="payment_gateway",
            summary="Should stay deduplicated after restart",
            refund_id=500,
        ) is False
        persisted_alerts = restarted_alerts.list_recent_alerts(limit=10)
        assert any(a.dedup_key == "PAYMENT_OUTCOME_UNKNOWN:concurrent-cw-refund-500" for a in persisted_alerts)
        assert all("alice@example.com" not in a.summary for a in persisted_alerts)
        assert "vira_concurrent_test_total" in restarted_metrics.render_prometheus()
    finally:
        worker1_metrics.reset(clear_shared_store=True)
        worker1_alerts.reset(clear_shared_store=True)


def test_postgres_concurrent_rate_limit_cleanup_and_lock_release(db):
    from concurrent.futures import ThreadPoolExecutor

    prefix = f"rl-conc-{uuid.uuid4().hex[:8]}"
    now_epoch = int(time.time())
    old_win = (now_epoch // 60) * 60 - 7200
    try:
        for i in range(6):
            db.execute(
                text(
                    "INSERT INTO api_rate_limits (rate_key, window_start, request_count) VALUES (:k, :w, 1)"
                ),
                {"k": f"{prefix}-{i}", "w": old_win},
            )
        db.commit()

        def _run_cleanup(_idx: int):
            return cleanup_expired_rate_limits(
                session_factory=SessionLocal,
                retention_seconds=3600,
                batch_size=3,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            res_list = list(pool.map(_run_cleanup, range(2)))

        # Lock is released cleanly after concurrent execution -> second drain removes any remainder
        cleanup_expired_rate_limits(
            session_factory=SessionLocal,
            retention_seconds=3600,
            batch_size=100,
        )
        # Verify advisory lock is definitely released & next call acquires lock without skipping!
        final_check = cleanup_expired_rate_limits(
            session_factory=SessionLocal,
            retention_seconds=3600,
            batch_size=100,
        )
        assert final_check.skipped_locked is False
        assert sum(r.deleted_count for r in res_list) <= 6
    finally:
        db.execute(
            text("DELETE FROM api_rate_limits WHERE rate_key LIKE :p"),
            {"p": f"{prefix}-%"},
        )
        db.commit()


def test_metrics_durability_db_outage_recovery_concurrent_flushes_and_shutdown_flush(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from src.utils.metrics import MetricsRegistry

    db_available = {"ok": False}

    def _flaky_session_factory():
        if not db_available["ok"]:
            raise RuntimeError("Simulated PostgreSQL transient outage")
        return SessionLocal()

    reg = MetricsRegistry()
    reg.configure_shared_store(SessionLocal)
    reg.reset(clear_shared_store=True)
    reg.configure_shared_store(_flaky_session_factory)

    try:
        # 1. While DB is down: increment counter & histogram; flush fails cleanly and keeps deltas
        reg.inc_counter("vira_outage_test_total", {"phase": "outage"}, amount=3.0)
        reg.observe_histogram("vira_agent_duration_ms", 20.0, {"agent_name": "outage_test"})
        reg.observe_histogram("vira_agent_duration_ms", 40.0, {"agent_name": "outage_test"})
        assert reg.flush() is False
        assert reg.has_pending_deltas() is True
        assert reg.pending_counts()["counters"] == 1
        assert reg.pending_counts()["histograms"] == 1

        # Add more increments while pending
        reg.inc_counter("vira_outage_test_total", {"phase": "outage"}, amount=2.0)

        # 2. DB recovers -> flush succeeds, zero deltas lost, no double counting on repeated flush!
        db_available["ok"] = True
        assert reg.flush() is True
        assert reg.has_pending_deltas() is False
        assert reg.flush() is True  # second flush is a no-op

        snap = reg.snapshot()
        outage_cnt = [c for c in snap["counters"] if c["name"] == "vira_outage_test_total"]
        assert len(outage_cnt) == 1
        assert outage_cnt[0]["value"] == 5.0
        outage_hist = [
            h
            for h in snap["histograms"]
            if h["name"] == "vira_agent_duration_ms"
            and h["labels"].get("agent_name") == "outage_test"
        ]
        assert len(outage_hist) == 1
        assert outage_hist[0]["count"] == 2
        assert outage_hist[0]["sum"] == 60.0

        # 3. Concurrent flush attempts alongside increments remain exact
        def _inc_and_flush(idx: int) -> None:
            reg.inc_counter("vira_conc_flush_total", {"group": "stress"})
            reg.flush()

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_inc_and_flush, range(30)))
        assert reg.flush() is True
        conc_rows = [c for c in reg.snapshot()["counters"] if c["name"] == "vira_conc_flush_total"]
        assert len(conc_rows) == 1
        assert conc_rows[0]["value"] == 30.0

        # 4. Shutdown flush via TestClient(app) lifespan persists pending deltas before closing
        persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
        auth = DevTokenAuthenticator(
            {"tok-ops": AuthenticatedCaller(caller_id="ops-shut", role="admin", is_dev_auth=True)}
        )
        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            auto_index_policies=False,
            authenticator=auth,
            ops_authorizer=lambda cid: cid == "ops-shut",
            db_health_check_fn=lambda _db=None: True,
            chroma_health_check_fn=lambda: (True, 10),
        )
        with TestClient(app):
            metrics_registry.inc_counter("vira_shutdown_flush_total", {"worker": "test"})
            assert metrics_registry.has_pending_deltas() is True

        # Detached after shutdown, verify PostgreSQL persisted it
        verify_reg = MetricsRegistry()
        verify_reg.configure_shared_store(SessionLocal)
        shut_rows = [
            c for c in verify_reg.snapshot()["counters"] if c["name"] == "vira_shutdown_flush_total"
        ]
        assert len(shut_rows) == 1
        assert shut_rows[0]["value"] == 1.0
    finally:
        reg.configure_shared_store(SessionLocal)
        reg.reset(clear_shared_store=True)


def test_postgres_alert_outbox_recovery_concurrent_lease_exhaustion_and_all_8_categories():
    from concurrent.futures import ThreadPoolExecutor
    import threading

    from src.services.alerting import OperationalAlert, OperationalAlertManager

    class _FailingSink:
        def publish(self, alert: OperationalAlert) -> bool:
            raise RuntimeError("Webhook error bearer=secret-tok alice@example.com")

    class _TrackingSink:
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.delivered_keys: list[str] = []

        def publish(self, alert: OperationalAlert) -> bool:
            with self.lock:
                self.delivered_keys.append(alert.dedup_key)
            return True

    mgr1 = OperationalAlertManager(
        sinks=[_FailingSink()],
        worker_id="worker-1",
        max_delivery_attempts=3,
        retry_backoff_seconds=0.0,
    )
    track_sink_2 = _TrackingSink()
    mgr2 = OperationalAlertManager(
        sinks=[track_sink_2],
        worker_id="worker-2",
        max_delivery_attempts=3,
        retry_backoff_seconds=0.0,
    )
    mgr1.configure_shared_store(SessionLocal)
    mgr2.configure_shared_store(SessionLocal)
    mgr1.reset(clear_shared_store=True)

    try:
        # 1. Worker 1 fails sink delivery -> alert stays recoverable in DB with sanitized last_error
        assert (
            mgr1.emit_alert(
                alert_type="PAYMENT_OUTCOME_UNKNOWN",
                severity="critical",
                dedup_key="outbox-rec-1",
                component="payment_gateway",
                summary="Unknown gateway result for customer@example.com",
                refund_id=901,
            )
            is True
        )
        # Repeated event with same dedup_key updates occurrence_count (still returns False for dedup)
        # Note: if mgr1 still fails sink, delivery_attempts increments safely and stays pending (<3)
        assert (
            mgr1.emit_alert(
                alert_type="PAYMENT_OUTCOME_UNKNOWN",
                severity="critical",
                dedup_key="outbox-rec-1",
                component="payment_gateway",
                summary="Duplicate signal",
                refund_id=901,
            )
            is False
        )
        alerts_before = mgr1.list_recent_alerts(limit=10)
        assert len(alerts_before) == 1
        assert alerts_before[0].delivery_status == "pending"
        assert alerts_before[0].delivery_attempts == 2
        assert alerts_before[0].occurrence_count == 2
        assert alerts_before[0].last_error is not None
        assert "secret-tok" not in alerts_before[0].last_error
        assert "alice@example.com" not in alerts_before[0].last_error

        # Worker 2 recovers & delivers it cleanly!
        rec = mgr2.recover_pending_alerts(limit=10)
        assert rec.claimed_count == 1
        assert rec.delivered_count == 1
        assert track_sink_2.delivered_keys == ["PAYMENT_OUTCOME_UNKNOWN:outbox-rec-1"]

        alerts_after = mgr2.list_recent_alerts(limit=10)
        assert alerts_after[0].delivery_status == "delivered"
        assert alerts_after[0].delivery_attempts == 3
        assert alerts_after[0].delivered_at is not None
        assert alerts_after[0].last_error is None

        # 2. Bounded exhaustion stops retries after max_delivery_attempts (3)
        assert (
            mgr1.emit_alert(
                alert_type="DATABASE_UNAVAILABLE",
                severity="critical",
                dedup_key="outbox-exhaust-1",
                component="api.database",
                summary="Persistent sink failure",
            )
            is True
        )
        mgr1.recover_pending_alerts(limit=10)
        mgr1.recover_pending_alerts(limit=10)
        exhausted_row = [
            a for a in mgr1.list_recent_alerts(limit=10) if a.dedup_key == "DATABASE_UNAVAILABLE:outbox-exhaust-1"
        ][0]
        assert exhausted_row.delivery_status == "failed_permanent"
        assert exhausted_row.delivery_attempts == 3
        # Subsequent recovery does NOT loop infinitely
        rec_none = mgr2.recover_pending_alerts(limit=10)
        assert rec_none.claimed_count == 0

        # 3. Expired lease recovery + concurrent SKIP LOCKED delivery across workers (no duplicate active claim)
        track_sink_2.delivered_keys.clear()
        track_sink_3 = _TrackingSink()
        mgr3 = OperationalAlertManager(
            sinks=[track_sink_3],
            worker_id="worker-3",
            max_delivery_attempts=3,
            retry_backoff_seconds=0.0,
        )
        mgr3.configure_shared_store(SessionLocal)

        with SessionLocal() as s:
            s.execute(
                text(
                    """
                    INSERT INTO operational_alerts (
                        alert_type, severity, dedup_key, component, summary,
                        occurrence_count, delivery_status, delivery_attempts,
                        max_delivery_attempts, claimed_by, claimed_until, next_retry_at
                    ) VALUES
                    ('WORKFLOW_CHECKPOINT_UNAVAILABLE', 'critical', 'WORKFLOW_CHECKPOINT_UNAVAILABLE:lease-exp',
                     'api.checkpointer', 'Expired lease test', 1, 'delivering', 1, 3,
                     'crashed-worker', now() - interval '60 seconds', now()),
                    ('NOTIFICATION_DELIVERY_FAILED', 'warning', 'NOTIFICATION_DELIVERY_FAILED:conc-1',
                     'notification', 'Conc 1', 1, 'pending', 0, 3, NULL, NULL, now()),
                    ('RECONCILIATION_CASE_OVERDUE', 'warning', 'RECONCILIATION_CASE_OVERDUE:conc-2',
                     'reconciliation', 'Conc 2', 1, 'pending', 0, 3, NULL, NULL, now())
                    """
                )
            )
            s.commit()

        def _rec(idx: int):
            return (mgr2 if idx % 2 == 0 else mgr3).recover_pending_alerts(limit=10)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(_rec, range(2)))

        combined_delivered = track_sink_2.delivered_keys + track_sink_3.delivered_keys
        assert sorted(combined_delivered) == [
            "NOTIFICATION_DELIVERY_FAILED:conc-1",
            "RECONCILIATION_CASE_OVERDUE:conc-2",
            "WORKFLOW_CHECKPOINT_UNAVAILABLE:lease-exp",
        ]

        # 4. Verify all 8 existing alert categories emit cleanly & mark delivered
        all_categories = [
            "PAYMENT_OUTCOME_UNKNOWN",
            "PAYMENT_ATTEMPTS_EXHAUSTED",
            "MANUAL_RECONCILIATION_ESCALATED",
            "RECONCILIATION_CASE_OVERDUE",
            "REPEATED_GATEWAY_FAILURES",
            "WORKFLOW_CHECKPOINT_UNAVAILABLE",
            "DATABASE_UNAVAILABLE",
            "NOTIFICATION_DELIVERY_FAILED",
        ]
        for idx, cat in enumerate(all_categories):
            assert (
                mgr2.emit_alert(
                    alert_type=cat,  # type: ignore[arg-type]
                    severity="critical",
                    dedup_key=f"all8-{idx}",
                    component="test_audit",
                    summary=f"Verify category {cat}",
                )
                is True
            )
        persisted = {a.dedup_key: a for a in mgr2.list_recent_alerts(limit=30)}
        for idx, cat in enumerate(all_categories):
            expected_key = f"{cat}:all8-{idx}"
            assert expected_key in persisted
            assert persisted[expected_key].delivery_status == "delivered"
    finally:
        mgr1.reset(clear_shared_store=True)
