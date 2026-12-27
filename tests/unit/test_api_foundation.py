from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import hmac
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from src.api.app import create_app
from src.api.dependencies import (
    AuthenticatedCaller,
    DevTokenAuthenticator,
    get_db,
)
from src.api.thread_store import WorkflowThreadStore


class _FakeSnapshot:
    def __init__(self, values: dict | None = None, next_nodes: tuple[str, ...] = ()):
        self.values = values or {}
        self.next = next_nodes


class _FakeWorkflow:
    def __init__(self, states: dict[str, _FakeSnapshot] | None = None):
        self.checkpointer = MemorySaver()
        self.states = states or {}

    def get_state(self, config: dict) -> _FakeSnapshot | None:
        tid = config.get("configurable", {}).get("thread_id")
        return self.states.get(tid)


def _make_unit_app(
    *,
    authenticator: DevTokenAuthenticator | None = None,
    webhook_secret: str | None = "test-webhook-secret",
    workflow: _FakeWorkflow | None = None,
    thread_store: WorkflowThreadStore | None = None,
    db_health_ok: bool = True,
    chroma_health: tuple[bool, int] = (True, 28),
    fake_db: MagicMock | None = None,
):
    resolved_wf = workflow or _FakeWorkflow()
    resolved_auth = authenticator
    app = create_app(
        workflow=resolved_wf,
        auto_index_policies=False,
        authenticator=resolved_auth,
        webhook_secret=webhook_secret,
        thread_store=thread_store or WorkflowThreadStore(),
        db_health_check_fn=lambda _db=None: db_health_ok,
        chroma_health_check_fn=lambda: chroma_health,
    )
    resolved_fake_db = fake_db if fake_db is not None else MagicMock()
    app.dependency_overrides[get_db] = lambda: resolved_fake_db
    return app


def _sign_body(raw_body: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def test_auth_missing_invalid_unconfigured_and_role_enforcement():
    # Missing authenticator fails closed with 401
    unconfigured_app = _make_unit_app(authenticator=None)
    with TestClient(unconfigured_app) as client:
        resp = client.post(
            "/api/v1/refunds",
            json={
                "order_id": 1,
                "transaction_id": 1,
                "refund_amount": "25.00",
                "refund_reason": "Damaged lamp",
            },
        )
        assert resp.status_code == 401
        assert resp.json()["error_code"] == "HTTP_401"
        assert "not configured" in resp.json()["message"].lower()

    auth = DevTokenAuthenticator(
        {
            "cust-1": AuthenticatedCaller(caller_id="user-1", role="customer", customer_id=101, is_dev_auth=True),
            "rev-1": AuthenticatedCaller(caller_id="rev-1", role="human_reviewer", reviewer_id="alice", is_dev_auth=True),
            "fin-1": AuthenticatedCaller(caller_id="fin-1", role="finance_reviewer", reviewer_id="fin_bob", is_dev_auth=True),
            "adm-1": AuthenticatedCaller(caller_id="adm-1", role="admin", is_dev_auth=True),
        }
    )
    app = _make_unit_app(authenticator=auth)
    with TestClient(app) as client:
        # Missing Bearer header -> 401
        r_no_hdr = client.get("/api/v1/refunds/1/status")
        assert r_no_hdr.status_code == 401

        # Invalid scheme / token -> 401
        r_bad = client.get(
            "/api/v1/refunds/1/status",
            headers={"Authorization": "Bearer unknown-token"},
        )
        assert r_bad.status_code == 401

        # Non-customer roles rejected with 403 across customer endpoints
        for token in ("rev-1", "fin-1", "adm-1"):
            hdr = {"Authorization": f"Bearer {token}"}
            r_post = client.post(
                "/api/v1/refunds",
                headers=hdr,
                json={
                    "order_id": 1,
                    "transaction_id": 1,
                    "refund_amount": "25.00",
                    "refund_reason": "Damaged lamp",
                },
            )
            assert r_post.status_code == 403
            assert client.get("/api/v1/refunds/1/status", headers=hdr).status_code == 403
            assert client.get("/api/v1/refunds/1", headers=hdr).status_code == 403
            assert (
                client.post(
                    "/api/v1/refunds/1/evidence",
                    headers=hdr,
                    json={"submitted_evidence": {"has_photos": True, "photo_descriptions": ["crack"]}},
                ).status_code
                == 403
            )


def test_refund_submission_rejects_untrusted_extra_fields():
    auth = DevTokenAuthenticator(
        {"cust-1": AuthenticatedCaller(caller_id="c1", role="customer", customer_id=101, is_dev_auth=True)}
    )
    app = _make_unit_app(authenticator=auth)
    hdr = {"Authorization": "Bearer cust-1"}

    with TestClient(app) as client:
        for forbidden_field, value in [
            ("customer_id", 999),
            ("reviewer_id", "alice_reviewer"),
            ("approved_by", "alice_reviewer"),
            ("is_approved", True),
            ("can_auto_approve", True),
            ("can_execute_refund", True),
        ]:
            payload = {
                "order_id": 1,
                "transaction_id": 1,
                "refund_amount": "15.00",
                "refund_reason": "Wrong color delivered",
                forbidden_field: value,
            }
            resp = client.post("/api/v1/refunds", headers=hdr, json=payload)
            assert resp.status_code == 422
            assert resp.json()["error_code"] == "VALIDATION_ERROR"


def test_refund_submission_uses_authenticated_customer_and_maps_outcomes(monkeypatch):
    auth = DevTokenAuthenticator(
        {"cust-1": AuthenticatedCaller(caller_id="c1", role="customer", customer_id=42, is_dev_auth=True)}
    )
    store = WorkflowThreadStore()
    fake_wf = _FakeWorkflow()
    app = _make_unit_app(authenticator=auth, workflow=fake_wf, thread_store=store)

    # First verify pre-workflow ownership protection short-circuits without running workflow
    run_invoked = []
    app.state.run_workflow_fn = lambda *a, **kw: run_invoked.append(True)
    with TestClient(app) as client:
        monkeypatch.setattr(
            "src.api.routes.refunds.verify_order",
            lambda _db, order_id, customer_id=None: SimpleNamespace(
                is_verified=False,
                failure_code="CUSTOMER_MISMATCH",
                message="Order does not belong to customer",
            ),
        )
        r_pre_403 = client.post(
            "/api/v1/refunds",
            headers={"Authorization": "Bearer cust-1"},
            json={
                "order_id": 500,
                "transaction_id": 600,
                "refund_amount": "35.00",
                "refund_reason": "Cracked ceramic vase",
            },
        )
        assert r_pre_403.status_code == 403
        assert run_invoked == []

    monkeypatch.setattr(
        "src.api.routes.refunds.verify_order",
        lambda _db, order_id, customer_id=None: SimpleNamespace(
            is_verified=True, failure_code=None, message="OK"
        ),
    )

    captured_requests = []

    def fake_run(
        req,
        *,
        thread_id,
        compiled_workflow,
        session_factory=None,
        default_email_provider=None,
    ):
        captured_requests.append((req, thread_id))
        fake_wf.states[thread_id] = _FakeSnapshot(
            values={
                "workflow_status": "awaiting_human_approval",
                "requires_human_review": True,
                "requires_manual_reconciliation": False,
                "missing_information": [],
                "evidence_result": {"image_contents_verified": False},
                "status_message": "Queued for authorized human approval.",
            },
            next_nodes=("human_review",),
        )
        return SimpleNamespace(
            refund_id=77,
            order_id=req.order_id,
            refund_status="pending_approval",
            workflow_status="awaiting_human_approval",
            routing_decision="human_review",
            interrupted=True,
            missing_information=[],
            status_message="Queued for authorized human approval.",
        )

    app.state.run_workflow_fn = fake_run

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/refunds",
            headers={"Authorization": "Bearer cust-1"},
            json={
                "order_id": 500,
                "transaction_id": 600,
                "refund_amount": "35.00",
                "refund_reason": "Cracked ceramic vase",
                "idempotency_key": "idem-unit-1",
                "submitted_evidence": {
                    "has_photos": True,
                    "photo_descriptions": ["crack close-up", "side view"],
                },
            },
        )
        assert resp.status_code == 202
        body = resp.json()
        assert body["refund_id"] == 77
        assert body["interrupted"] is True
        assert body["can_auto_approve"] is False
        assert body["can_execute_refund"] is False
        assert body["image_contents_verified"] is False
        assert captured_requests[0][0].customer_id == 42
        original_tid = body["thread_id"]
        assert store.get_thread_id_for_refund(77) == original_tid
        assert store.get_thread_id_for_idempotency_key("idem-unit-1") == original_tid

        # Replay preserves canonical thread_id instead of replacing it
        def fake_replay(
            req,
            *,
            thread_id,
            compiled_workflow,
            session_factory=None,
            default_email_provider=None,
        ):
            return SimpleNamespace(
                refund_id=77,
                order_id=req.order_id,
                refund_status="pending_approval",
                workflow_status="idempotent_replay",
                routing_decision="idempotent_replay",
                interrupted=True,
                missing_information=[],
                status_message="Idempotent replay returned existing refund.",
            )

        app.state.run_workflow_fn = fake_replay
        r_replay = client.post(
            "/api/v1/refunds",
            headers={"Authorization": "Bearer cust-1"},
            json={
                "order_id": 500,
                "transaction_id": 600,
                "refund_amount": "35.00",
                "refund_reason": "Cracked ceramic vase",
                "idempotency_key": "idem-unit-1",
            },
        )
        assert r_replay.status_code == 200
        assert r_replay.json()["thread_id"] == original_tid

        # Verification & conflict status codes
        for wf_status, codes, expected_http in [
            ("verification_failed", ["ORDER_NOT_FOUND"], 404),
            ("verification_failed", ["CUSTOMER_OWNERSHIP_MISMATCH"], 403),
            ("verification_failed", ["PAYMENT_AMOUNT_EXCEEDED"], 400),
            ("idempotency_conflict", [], 409),
            ("duplicate_blocked", [], 409),
        ]:
            def _make_err_fn(st=wf_status, fcs=codes):
                def _fn(
                    req,
                    *,
                    thread_id,
                    compiled_workflow,
                    session_factory=None,
                    default_email_provider=None,
                ):
                    fake_wf.states[thread_id] = _FakeSnapshot(
                        values={"verification_result": {"failure_codes": fcs}}
                    )
                    return SimpleNamespace(
                        refund_id=None,
                        order_id=req.order_id,
                        refund_status=None,
                        workflow_status=st,
                        routing_decision=None,
                        interrupted=False,
                        status_message=f"Simulated {st}",
                    )
                return _fn

            app.state.run_workflow_fn = _make_err_fn()
            r_err = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer cust-1"},
                json={
                    "order_id": 500,
                    "transaction_id": 600,
                    "refund_amount": "35.00",
                    "refund_reason": "Cracked ceramic vase",
                },
            )
            assert r_err.status_code == expected_http


def test_status_detail_missing_checkpoint_privacy_and_ownership(monkeypatch):
    auth = DevTokenAuthenticator(
        {
            "cust-1": AuthenticatedCaller(caller_id="c1", role="customer", customer_id=101, is_dev_auth=True),
            "cust-2": AuthenticatedCaller(caller_id="c2", role="customer", customer_id=202, is_dev_auth=True),
        }
    )
    fake_wf = _FakeWorkflow()
    store = WorkflowThreadStore()
    app = _make_unit_app(authenticator=auth, workflow=fake_wf, thread_store=store, fake_db=MagicMock())

    fake_refund = SimpleNamespace(
        refund_id=88,
        order_id=12,
        refund_amount=Decimal("49.50"),
        refund_reason="Damaged box",
        refund_status="awaiting_evidence",
        idempotency_key="idem-88",
    )
    fake_order = SimpleNamespace(order_id=12, customer_id=101)
    now = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)

    monkeypatch.setattr("src.api.routes.refunds.get_refund_by_id", lambda _db, rid: fake_refund if rid == 88 else None)
    monkeypatch.setattr("src.api.routes.refunds.get_order_by_id", lambda _db, oid: fake_order if oid == 12 else None)
    monkeypatch.setattr(
        "src.api.routes.refunds.get_payment_attempts_by_refund_id",
        lambda _db, rid: [
            SimpleNamespace(attempt_number=1, attempt_status="failed", failure_reason="SECRET_INTERNAL_GW_ERR")
        ],
    )
    monkeypatch.setattr(
        "src.api.routes.refunds.get_notifications_by_refund_id",
        lambda _db, rid: [
            SimpleNamespace(
                event_type="REFUND_REQUEST_RECEIVED",
                delivery_status="sent",
                created_at=now,
                delivered_at=now,
            )
        ],
    )
    monkeypatch.setattr(
        "src.api.routes.refunds.get_audit_logs_by_refund_id",
        lambda _db, rid: [
            SimpleNamespace(created_at=now, description="INTERNAL_FRAUD_SCORE=0.92 reviewer note")
        ],
    )

    with TestClient(app) as client:
        # Missing refund -> 404
        assert client.get("/api/v1/refunds/999/status", headers={"Authorization": "Bearer cust-1"}).status_code == 404

        # Wrong customer -> 403
        assert client.get("/api/v1/refunds/88/status", headers={"Authorization": "Bearer cust-2"}).status_code == 403
        assert client.get("/api/v1/refunds/88", headers={"Authorization": "Bearer cust-2"}).status_code == 403

        # Missing thread mapping / checkpoint -> graceful DB fallback without fabricating checkpoint
        r_status_no_cp = client.get("/api/v1/refunds/88/status", headers={"Authorization": "Bearer cust-1"})
        assert r_status_no_cp.status_code == 200
        s_data = r_status_no_cp.json()
        assert s_data["checkpoint_available"] is False
        assert s_data["workflow_status"] is None
        assert s_data["interrupted"] is None
        assert s_data["attempts_used"] == 1
        assert s_data["requires_human_review"] is True

        # Detail excludes internal fraud notes and gateway failure diagnostics
        r_detail = client.get("/api/v1/refunds/88", headers={"Authorization": "Bearer cust-1"})
        assert r_detail.status_code == 200
        d_text = r_detail.text
        assert "SECRET_INTERNAL_GW_ERR" not in d_text
        assert "INTERNAL_FRAUD_SCORE" not in d_text
        d_data = r_detail.json()
        assert d_data["image_contents_verified"] is False
        assert d_data["payment_attempts"] == [{"attempt_number": 1, "attempt_status": "failed"}]
        assert len(d_data["notifications"]) == 1

        # With live checkpoint present -> returns live workflow_status & interrupted
        store.register_refund_thread(88, "tid-88")
        fake_wf.states["tid-88"] = _FakeSnapshot(
            values={
                "workflow_status": "awaiting_customer_evidence",
                "requires_human_review": True,
                "requires_manual_reconciliation": False,
                "missing_information": ["Product photos"],
                "status_message": "Please upload product photos.",
            },
            next_nodes=("evidence_collection",),
        )
        r_status_live = client.get("/api/v1/refunds/88/status", headers={"Authorization": "Bearer cust-1"})
        assert r_status_live.status_code == 200
        assert r_status_live.json()["checkpoint_available"] is True
        assert r_status_live.json()["interrupted"] is True
        assert r_status_live.json()["missing_information"] == ["Product photos"]


def test_evidence_endpoint_validates_state_checkpoint_and_resumes(monkeypatch):
    auth = DevTokenAuthenticator(
        {"cust-1": AuthenticatedCaller(caller_id="c1", role="customer", customer_id=101, is_dev_auth=True)}
    )
    fake_wf = _FakeWorkflow()
    store = WorkflowThreadStore()
    app = _make_unit_app(authenticator=auth, workflow=fake_wf, thread_store=store, fake_db=MagicMock())

    refund_state = SimpleNamespace(
        refund_id=55,
        order_id=10,
        refund_status="pending_approval",
    )
    monkeypatch.setattr("src.api.routes.refunds.get_refund_by_id", lambda _db, rid: refund_state if rid == 55 else None)
    monkeypatch.setattr("src.api.routes.refunds.get_order_by_id", lambda _db, oid: SimpleNamespace(order_id=10, customer_id=101))

    resumed_calls = []

    def fake_resume(wf, *, thread_id, submitted_evidence, customer_message=None, refund_reason=None, email_provider=None, session_factory=None):
        resumed_calls.append(thread_id)
        return SimpleNamespace(
            refund_id=55,
            order_id=10,
            refund_status="pending_approval",
            workflow_status="awaiting_human_approval",
            routing_decision="human_review",
            interrupted=True,
            missing_information=[],
            status_message="Evidence recorded and routed for human review.",
        )

    app.state.resume_evidence_fn = fake_resume
    hdr = {"Authorization": "Bearer cust-1"}
    ev_payload = {"submitted_evidence": {"has_photos": True, "photo_descriptions": ["crack"]}}

    with TestClient(app) as client:
        # Wrong DB status -> 409
        assert client.post("/api/v1/refunds/55/evidence", headers=hdr, json=ev_payload).status_code == 409

        # Correct status, missing thread_store mapping -> 409
        refund_state.refund_status = "awaiting_evidence"
        assert client.post("/api/v1/refunds/55/evidence", headers=hdr, json=ev_payload).status_code == 409

        # Thread mapped, but checkpoint not interrupted -> 409
        store.register_refund_thread(55, "tid-55")
        fake_wf.states["tid-55"] = _FakeSnapshot(values={"workflow_status": "awaiting_customer_evidence"}, next_nodes=())
        assert client.post("/api/v1/refunds/55/evidence", headers=hdr, json=ev_payload).status_code == 409

        # Interrupted checkpoint present -> resumes cleanly on existing thread_id
        fake_wf.states["tid-55"] = _FakeSnapshot(
            values={"workflow_status": "awaiting_customer_evidence", "evidence_result": {"image_contents_verified": False}},
            next_nodes=("evidence_collection",),
        )
        r_ok = client.post("/api/v1/refunds/55/evidence", headers=hdr, json=ev_payload)
        assert r_ok.status_code == 202
        assert r_ok.json()["thread_id"] == "tid-55"
        assert r_ok.json()["image_contents_verified"] is False
        assert resumed_calls == ["tid-55"]


def test_webhook_hmac_verification_fail_closed_and_success(monkeypatch):
    secret = "super-secret-webhook-key"
    fake_wf = _FakeWorkflow()
    store = WorkflowThreadStore()

    monkeypatch.setattr(
        "src.api.routes.refunds.verify_order",
        lambda _db, order_id, customer_id=None: SimpleNamespace(
            is_verified=True, failure_code=None, message="OK"
        ),
    )

    # Missing secret -> 503 fail closed
    app_no_secret = _make_unit_app(webhook_secret=None, workflow=fake_wf, thread_store=store)
    payload_bytes = json.dumps(
        {
            "customer_id": 10,
            "order_id": 20,
            "transaction_id": 30,
            "refund_amount": "25.00",
            "refund_reason": "Damaged item received",
            "idempotency_key": "wh-key-1",
        }
    ).encode("utf-8")

    with TestClient(app_no_secret) as client:
        r_503 = client.post(
            "/api/v1/webhooks/refunds",
            content=payload_bytes,
            headers={"Content-Type": "application/json", "X-Webhook-Signature": _sign_body(payload_bytes, secret)},
        )
        assert r_503.status_code == 503

    app = _make_unit_app(webhook_secret=secret, workflow=fake_wf, thread_store=store)
    calls = []

    def fake_run(
        req,
        *,
        thread_id,
        compiled_workflow,
        session_factory=None,
        default_email_provider=None,
    ):
        calls.append(req.idempotency_key)
        return SimpleNamespace(
            refund_id=91,
            order_id=req.order_id,
            refund_status="pending_approval",
            workflow_status="awaiting_human_approval",
            routing_decision="human_review",
            interrupted=True,
            missing_information=[],
            status_message="Webhook accepted for human review.",
        )

    app.state.run_workflow_fn = fake_run

    with TestClient(app) as client:
        # Missing signature -> 401
        assert client.post("/api/v1/webhooks/refunds", content=payload_bytes).status_code == 401
        # Tampered signature -> 401
        assert (
            client.post(
                "/api/v1/webhooks/refunds",
                content=payload_bytes,
                headers={"X-Webhook-Signature": "sha256=" + "0" * 64},
            ).status_code
            == 401
        )
        assert calls == []

        # Valid HMAC -> 202
        r_ok = client.post(
            "/api/v1/webhooks/refunds",
            content=payload_bytes,
            headers={
                "Content-Type": "application/json",
                "X-Webhook-Signature": _sign_body(payload_bytes, secret),
            },
        )
        assert r_ok.status_code == 202
        assert r_ok.json()["refund_id"] == 91
        assert calls == ["wh-key-1"]


def test_health_endpoint_statuses_and_sanitized_errors():
    with TestClient(_make_unit_app(db_health_ok=True, chroma_health=(True, 16))) as client:
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data == {
            "status": "healthy",
            "db_ok": True,
            "chroma_ok": True,
            "chroma_chunks": 16,
            "checkpointer_type": type(MemorySaver()).__name__,
        }

    with TestClient(_make_unit_app(db_health_ok=False, chroma_health=(True, 16))) as client:
        r = client.get("/health")
        assert r.status_code == 503
        assert r.json()["status"] == "degraded"

    with TestClient(_make_unit_app(db_health_ok=True, chroma_health=(False, 0))) as client:
        r = client.get("/health")
        assert r.status_code == 503
        assert r.json()["status"] == "degraded"

    with TestClient(_make_unit_app(db_health_ok=False, chroma_health=(False, 0))) as client:
        r = client.get("/health")
        assert r.status_code == 503
        assert r.json()["status"] == "unhealthy"


def test_customer_orders_endpoint_auth_and_rejects_customer_id_param():
    auth = DevTokenAuthenticator(
        {
            "cust-1": AuthenticatedCaller(caller_id="cust-1", role="customer", customer_id=101, is_dev_auth=True),
            "cust-no-id": AuthenticatedCaller(caller_id="cust-no-id", role="customer", customer_id=None, is_dev_auth=True),
            "rev-1": AuthenticatedCaller(caller_id="rev-1", role="human_reviewer", reviewer_id="alice", is_dev_auth=True),
            "fin-1": AuthenticatedCaller(caller_id="fin-1", role="finance_reviewer", reviewer_id="fin_bob", is_dev_auth=True),
            "adm-1": AuthenticatedCaller(caller_id="adm-1", role="admin", is_dev_auth=True),
        }
    )
    app = _make_unit_app(authenticator=auth)

    with TestClient(app) as client:
        assert client.get("/api/v1/orders").status_code == 401
        for bad_tok in ("cust-no-id", "rev-1", "fin-1", "adm-1"):
            assert (
                client.get("/api/v1/orders", headers={"Authorization": f"Bearer {bad_tok}"}).status_code
                == 403
            )

        r_tampered = client.get(
            "/api/v1/orders?customer_id=202",
            headers={"Authorization": "Bearer cust-1"},
        )
        assert r_tampered.status_code == 422
        assert r_tampered.json()["error_code"] == "VALIDATION_ERROR"
