from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator, get_db
from src.api.thread_store import PostgresWorkflowThreadStore, WorkflowThreadStore
from src.graph.checkpointer import (
    ALLOWED_WORKFLOW_MSGPACK_MODULES,
    create_memory_checkpointer,
    create_workflow_serializer,
    extract_checkpoint_ref,
)


def test_workflow_serializer_allowlist_excludes_sessions_secrets_and_callables():
    module_names = {mod for mod, _ in ALLOWED_WORKFLOW_MSGPACK_MODULES}
    assert "sqlalchemy.orm.session" not in module_names
    assert "src.api.dependencies" not in module_names
    assert "src.services.payment_gateway" in module_names
    assert "src.graph.workflow_state" in module_names

    serde = create_workflow_serializer()
    cp = create_memory_checkpointer()
    assert cp.serde is not None
    assert serde is not None

    snap = SimpleNamespace(config={"configurable": {"checkpoint_id": "cp-abc-123"}})
    assert extract_checkpoint_ref(snap) == "cp-abc-123"
    assert extract_checkpoint_ref(None) is None


def test_postgres_thread_store_rejects_invalid_inputs_and_propagates_db_disconnect():
    mock_session = MagicMock()
    store = PostgresWorkflowThreadStore(session_factory=lambda: mock_session)

    assert store.generate_thread_id().startswith("refund-wf-")
    assert store.get_thread_id_for_refund(0) is None
    assert store.get_thread_id_for_idempotency_key("   ") is None

    mock_session.query.side_effect = OperationalError("SELECT 1", {}, Exception("connection lost"))
    import pytest

    with pytest.raises(OperationalError):
        store.get_thread_id_for_refund(1)
    assert mock_session.close.called


def test_api_handles_db_disconnect_and_corrupt_checkpoint_without_fabricating_success():
    auth = DevTokenAuthenticator(
        {
            "t-cust": AuthenticatedCaller(caller_id="c1", role="customer", customer_id=10, is_dev_auth=True),
            "t-rev": AuthenticatedCaller(caller_id="r1", role="human_reviewer", reviewer_id="alice", is_dev_auth=True),
        }
    )

    class _CorruptCheckpointWorkflow:
        checkpointer = create_memory_checkpointer()

        def get_state(self, _cfg):
            raise ValueError("Corrupt msgpack checkpoint payload")

    store = WorkflowThreadStore()
    store.register_refund_thread(50, "tid-corrupt-50")

    fake_db = MagicMock()
    app = create_app(
        workflow=_CorruptCheckpointWorkflow(),
        thread_store=store,
        auto_index_policies=False,
        authenticator=auth,
        reviewer_authorizer=lambda r: r == "alice",
        checkpointer_backend="memory",
        db_health_check_fn=lambda _db=None: False,
        chroma_health_check_fn=lambda: (True, 10),
    )

    # DB failure on /health returns 503 degraded (never fakes healthy)
    with TestClient(app) as client:
        r_h = client.get("/health")
        assert r_h.status_code == 503
        assert r_h.json()["db_ok"] is False

    # Corrupt checkpoint on review decision returns controlled 409 CHECKPOINT_UNAVAILABLE
    from src.api.routes import reviews as reviews_mod

    original_get_approval = reviews_mod.get_approval_by_id
    reviews_mod.get_approval_by_id = lambda _db, aid: SimpleNamespace(
        approval_id=7, refund_id=50, reviewer_id="alice", decision="pending", comments=None
    )
    app.dependency_overrides[get_db] = lambda: fake_db
    try:
        with TestClient(app) as client:
            r_dec = client.post(
                "/api/v1/reviews/7/decision",
                headers={"Authorization": "Bearer t-rev"},
                json={"decision": "approved"},
            )
            assert r_dec.status_code == 409
            assert r_dec.json()["error_code"] == "CHECKPOINT_UNAVAILABLE"
    finally:
        reviews_mod.get_approval_by_id = original_get_approval

    # DB OperationalError surfaces as sanitized 503 DATABASE_UNAVAILABLE (never fabricates success)
    failing_db = MagicMock()
    failing_db.query.side_effect = OperationalError("SELECT", {}, Exception("db_secret_pw=hidden"))
    app.dependency_overrides[get_db] = lambda: failing_db

    with TestClient(app, raise_server_exceptions=False) as client:
        r_err = client.get("/api/v1/refunds/50/status", headers={"Authorization": "Bearer t-cust"})
        assert r_err.status_code == 503
        body = r_err.json()
        assert body["error_code"] == "DATABASE_UNAVAILABLE"
        assert "db_secret_pw" not in r_err.text


def test_runtime_registry_bind_context_isolates_concurrent_async_and_thread_executions():
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import FrozenInstanceError
    import time

    import pytest

    from src.graph.workflow_state import TrustedRuntimeContext, WorkflowRuntimeRegistry

    ctx = TrustedRuntimeContext(trusted_reviewer_id="alice_reviewer")
    with pytest.raises(FrozenInstanceError):
        ctx.trusted_reviewer_id = "tampered"  # type: ignore[misc]

    registry = WorkflowRuntimeRegistry()
    shared_tid = "tid-concurrent-shared"

    # ThreadPool concurrent isolation on the exact same thread_id
    def _worker(reviewer: str, sleep_s: float) -> tuple[str | None, str | None]:
        with registry.bind_context(shared_tid, TrustedRuntimeContext(trusted_reviewer_id=reviewer)):
            before = registry.get_context(shared_tid)
            time.sleep(sleep_s)
            after = registry.get_context(shared_tid)
            return (
                before.trusted_reviewer_id if before else None,
                after.trusted_reviewer_id if after else None,
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_slow = pool.submit(_worker, "alice_reviewer", 0.08)
        f_fast = pool.submit(_worker, "bob_reviewer", 0.01)
        assert f_fast.result() == ("bob_reviewer", "bob_reviewer")
        assert f_slow.result() == ("alice_reviewer", "alice_reviewer")
    assert registry.get_context(shared_tid) is None

    # Async task concurrent isolation on the exact same thread_id
    async def _async_worker(reviewer: str, delay_s: float) -> tuple[str | None, str | None]:
        with registry.bind_context(shared_tid, TrustedRuntimeContext(trusted_reviewer_id=reviewer)):
            before = registry.get_context(shared_tid)
            await asyncio.sleep(delay_s)
            after = registry.get_context(shared_tid)
            return (
                before.trusted_reviewer_id if before else None,
                after.trusted_reviewer_id if after else None,
            )

    async def _run_async():
        return await asyncio.gather(
            _async_worker("alice_reviewer", 0.05),
            _async_worker("carol_reviewer", 0.01),
        )

    res_a, res_c = asyncio.run(_run_async())
    assert res_a == ("alice_reviewer", "alice_reviewer")
    assert res_c == ("carol_reviewer", "carol_reviewer")
    assert registry.get_context(shared_tid) is None


def test_fail_closed_missing_gateway_and_separated_finance_vs_reviewer_auth(monkeypatch):
    from datetime import datetime, timezone

    from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator, get_db
    from src.api.thread_store import WorkflowThreadStore
    from src.graph.checkpointer import create_memory_checkpointer

    class _InterruptSnapshot:
        def __init__(self, next_nodes: tuple[str, ...]):
            self.values = {"workflow_status": "awaiting_human_approval"}
            self.next = next_nodes
            self.config = {"configurable": {"checkpoint_id": "cp-1"}}

    class _FakeWF:
        checkpointer = create_memory_checkpointer()

        def get_state(self, _cfg):
            return _InterruptSnapshot(("human_review_node",))

    auth = DevTokenAuthenticator(
        {
            "t-rev": AuthenticatedCaller(caller_id="r1", role="human_reviewer", reviewer_id="alice_reviewer"),
            "t-fin": AuthenticatedCaller(caller_id="f1", role="finance_reviewer", reviewer_id="fin_alice"),
        }
    )
    store = WorkflowThreadStore()
    store.register_refund_thread(88, "tid-unit-88")

    app = create_app(
        workflow=_FakeWF(),
        thread_store=store,
        auto_index_policies=False,
        authenticator=auth,
        reviewer_authorizer=lambda r: r == "alice_reviewer",
        finance_authorizer=lambda r: r == "fin_alice",
        default_gateway=None,
        checkpointer_backend="memory",
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 10),
    )

    from src.api.routes import reviews as reviews_mod
    from src.api.routes import reconciliation as recon_mod

    monkeypatch.setattr(
        reviews_mod,
        "get_approval_by_id",
        lambda _db, aid: SimpleNamespace(
            approval_id=77, refund_id=88, reviewer_id="alice_reviewer", decision="pending", comments=None
        ),
    )
    monkeypatch.setattr(
        recon_mod,
        "get_reconciliation_case_by_id",
        lambda _db, cid: SimpleNamespace(
            case_id=99,
            refund_id=88,
            order_id=10,
            customer_id=1,
            reason="UNKNOWN_PAYMENT_OUTCOME",
            reconciliation_status="investigating",
            refund_status="manual_reconciliation",
            assigned_reviewer_id="fin_alice",
            gateway_reference="GW-REF-88",
            investigation_notes=None,
            verified_outcome="payment_succeeded",
            resolution_decision=None,
            resolved_by=None,
            attempt_history=[SimpleNamespace(attempt_number=1, attempt_status="unknown")],
            retry_permitted=False,
            created_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
            updated_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
            message="ok",
        ),
    )
    app.dependency_overrides[get_db] = lambda: MagicMock()

    with TestClient(app) as client:
        # Simulate real worker requiring configured gateway when approving payout
        app.state.require_configured_gateway = True
        r_no_gw = client.post(
            "/api/v1/reviews/77/decision",
            headers={"Authorization": "Bearer t-rev"},
            json={"decision": "approved"},
        )
        assert r_no_gw.status_code == 503
        assert r_no_gw.json()["error_code"] == "RUNTIME_DEPENDENCY_MISSING"

        # Finance authorization CANNOT stand in for missing human reviewer_authorizer on payment_succeeded
        app.state.reviewer_authorizer = None
        r_no_rev_auth = client.post(
            "/api/v1/reconciliation/cases/99/resolve",
            headers={"Authorization": "Bearer t-fin"},
            json={"decision": "payment_succeeded", "gateway_reference": "GW-REF-88"},
        )
        assert r_no_rev_auth.status_code == 403
        assert r_no_rev_auth.json()["error_code"] == "REVIEWER_NOT_AUTHORIZED"
