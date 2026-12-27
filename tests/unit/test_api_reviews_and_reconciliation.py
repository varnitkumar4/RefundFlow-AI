from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator, get_db
from src.api.thread_store import WorkflowThreadStore
from src.services.manual_reconciliation import ReconciliationCaseResult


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


def _make_app(
    *,
    authenticator: DevTokenAuthenticator | None = None,
    reviewer_authorizer=None,
    finance_authorizer=None,
    workflow: _FakeWorkflow | None = None,
    thread_store: WorkflowThreadStore | None = None,
    fake_db: MagicMock | None = None,
):
    app = create_app(
        workflow=workflow or _FakeWorkflow(),
        auto_index_policies=False,
        authenticator=authenticator,
        reviewer_authorizer=reviewer_authorizer,
        finance_authorizer=finance_authorizer,
        thread_store=thread_store or WorkflowThreadStore(),
        db_health_check_fn=lambda _db=None: True,
        chroma_health_check_fn=lambda: (True, 10),
    )
    resolved_db = fake_db if fake_db is not None else MagicMock()
    app.dependency_overrides[get_db] = lambda: resolved_db
    return app


def _make_auth() -> DevTokenAuthenticator:
    return DevTokenAuthenticator(
        {
            "cust-tok": AuthenticatedCaller(caller_id="cust-1", role="customer", customer_id=10, is_dev_auth=True),
            "alice-rev": AuthenticatedCaller(caller_id="rev-a", role="human_reviewer", reviewer_id="alice_reviewer", is_dev_auth=True),
            "bob-rev": AuthenticatedCaller(caller_id="rev-b", role="human_reviewer", reviewer_id="bob_reviewer", is_dev_auth=True),
            "rogue-rev": AuthenticatedCaller(caller_id="rev-r", role="human_reviewer", reviewer_id="rogue_reviewer", is_dev_auth=True),
            "ai-rev": AuthenticatedCaller(caller_id="rev-ai", role="human_reviewer", reviewer_id="ai_agent_1", is_dev_auth=True),
            "queue-rev": AuthenticatedCaller(caller_id="rev-q", role="human_reviewer", reviewer_id="human_review_queue", is_dev_auth=True),
            "fin-alice": AuthenticatedCaller(caller_id="fin-a", role="finance_reviewer", reviewer_id="fin_alice", is_dev_auth=True),
            "fin-rogue": AuthenticatedCaller(caller_id="fin-r", role="finance_reviewer", reviewer_id="fin_rogue", is_dev_auth=True),
            "fin-ai": AuthenticatedCaller(caller_id="fin-ai", role="finance_reviewer", reviewer_id="bot_finance", is_dev_auth=True),
        }
    )


def test_review_endpoints_reject_customers_ai_actors_missing_auth_and_unauthorized_reviewers():
    auth = _make_auth()
    # Missing reviewer_authorizer fails closed -> 403
    app_no_authz = _make_app(authenticator=auth, reviewer_authorizer=None)
    with TestClient(app_no_authz) as client:
        assert client.get("/api/v1/reviews", headers={"Authorization": "Bearer alice-rev"}).status_code == 403

    app = _make_app(
        authenticator=auth,
        reviewer_authorizer=lambda r: r in {"alice_reviewer", "bob_reviewer"},
    )
    with TestClient(app) as client:
        # Unauthenticated -> 401
        assert client.get("/api/v1/reviews").status_code == 401
        # Customer / finance / AI / queue-impersonation / unauthorized reviewer -> 403
        for tok in ("cust-tok", "fin-alice", "ai-rev", "queue-rev", "rogue-rev"):
            hdr = {"Authorization": f"Bearer {tok}"}
            assert client.get("/api/v1/reviews", headers=hdr).status_code == 403


def test_review_queue_pagination_filtering_assignment_isolation_and_privacy(monkeypatch):
    auth = _make_auth()
    store = WorkflowThreadStore()
    store.register_refund_thread(101, "tid-101")
    wf = _FakeWorkflow(
        states={
            "tid-101": _FakeSnapshot(
                values={
                    "workflow_status": "awaiting_human_approval",
                    "approval_summary": {
                        "routing_decision": "prepare_approval_summary",
                        "policy_compliant": True,
                        "fraud_risk_level": "low",
                        "duplicate_detected": False,
                        "duplicate_type": "none",
                        "evidence_status": "sufficient",
                        "sentiment": "neutral",
                        "urgency": "normal",
                        "escalation_recommended": False,
                        "incomplete_analysis": False,
                        "review_reasons": ["Standard 7-day damage policy applies."],
                        "risk_signals": [],
                    },
                    "policy_result": {"cited_policy_ids": ["POL-DMG-003"]},
                },
                next_nodes=("human_review_node",),
            )
        }
    )

    ap_queue = SimpleNamespace(
        approval_id=11,
        refund_id=101,
        reviewer_id="human_review_queue",
        decision="pending",
        comments=None,
    )
    rf_101 = SimpleNamespace(
        refund_id=101,
        order_id=501,
        refund_amount=Decimal("85.00"),
        refund_reason="Cracked lamp shade",
        refund_status="pending_approval",
    )
    ap_bob = SimpleNamespace(
        approval_id=12,
        refund_id=102,
        reviewer_id="bob_reviewer",
        decision="pending",
        comments=None,
    )

    fake_db = MagicMock()
    query_mock = MagicMock()
    query_mock.join.return_value = query_mock
    query_mock.filter.return_value = query_mock
    query_mock.count.return_value = 1
    query_mock.order_by.return_value = query_mock
    query_mock.offset.return_value = query_mock
    query_mock.limit.return_value = query_mock
    query_mock.all.return_value = [(ap_queue, rf_101)]
    fake_db.query.return_value = query_mock

    app = _make_app(
        authenticator=auth,
        reviewer_authorizer=lambda r: r in {"alice_reviewer", "bob_reviewer"},
        workflow=wf,
        thread_store=store,
        fake_db=fake_db,
    )

    monkeypatch.setattr("src.api.routes.reviews.get_payment_attempts_by_refund_id", lambda _db, _rid: [])
    monkeypatch.setattr(
        "src.api.routes.reviews.list_evidence_attachment_metadata",
        lambda _db, *, refund_id: [],
    )
    monkeypatch.setattr(
        "src.api.routes.reviews.get_approval_by_id",
        lambda _db, aid: ap_queue if aid == 11 else (ap_bob if aid == 12 else None),
    )
    monkeypatch.setattr("src.api.routes.reviews.get_refund_by_id", lambda _db, rid: rf_101 if rid == 101 else None)

    alice_hdr = {"Authorization": "Bearer alice-rev"}
    with TestClient(app) as client:
        # Invalid filter/pagination -> 422
        assert client.get("/api/v1/reviews?status=bogus", headers=alice_hdr).status_code == 422
        assert client.get("/api/v1/reviews?limit=500", headers=alice_hdr).status_code == 422

        # List accessible items for Alice
        r_list = client.get("/api/v1/reviews?limit=10&offset=0&status=pending", headers=alice_hdr)
        assert r_list.status_code == 200
        data = r_list.json()
        assert data["total"] == 1
        assert data["has_more"] is False
        assert data["items"][0]["approval_id"] == 11
        assert data["items"][0]["is_claimed"] is False
        assert data["items"][0]["review_context"]["policy_references"] == ["POL-DMG-003"]
        assert data["items"][0]["can_auto_approve"] is False
        assert data["items"][0]["can_execute_refund"] is False

        # Missing review -> 404
        assert client.get("/api/v1/reviews/999", headers=alice_hdr).status_code == 404

        # Another reviewer's assigned item -> 403
        assert client.get("/api/v1/reviews/12", headers=alice_hdr).status_code == 403

        # Detailed review accessible item
        r_det = client.get("/api/v1/reviews/11", headers=alice_hdr)
        assert r_det.status_code == 200
        assert r_det.json()["checkpoint_available"] is True
        assert r_det.json()["interrupted"] is True


def test_claim_and_decision_guards_and_resume_flow(monkeypatch):
    auth = _make_auth()
    store = WorkflowThreadStore()
    wf = _FakeWorkflow()
    fake_db = MagicMock()
    app = _make_app(
        authenticator=auth,
        reviewer_authorizer=lambda r: r == "alice_reviewer",
        workflow=wf,
        thread_store=store,
        fake_db=fake_db,
    )

    approval = SimpleNamespace(
        approval_id=21,
        refund_id=201,
        reviewer_id="human_review_queue",
        decision="pending",
        comments=None,
    )
    refund = SimpleNamespace(refund_id=201, refund_status="pending_approval")

    monkeypatch.setattr("src.api.routes.reviews.get_approval_by_id", lambda _db, aid: approval if aid == 21 else None)
    monkeypatch.setattr("src.api.routes.reviews.get_refund_by_id", lambda _db, _rid: refund)
    monkeypatch.setattr("src.api.routes.reviews.get_payment_attempts_by_refund_id", lambda _db, _rid: [])

    audits = []
    monkeypatch.setattr(
        "src.api.routes.reviews.record_audit_event",
        lambda _db, event_type, description, refund_id=None: audits.append((event_type, refund_id)),
    )

    def fake_claim(_db, refund_id, reviewer_id, authorizer=None):
        if not authorizer or not authorizer(reviewer_id):
            raise PermissionError("Unauthorized")
        approval.reviewer_id = reviewer_id
        return approval

    monkeypatch.setattr("src.api.routes.reviews.claim_queued_approval", fake_claim)

    resume_calls = []

    def fake_resume(compiled_wf, thread_id, decision, trusted_reviewer_id=None, authorizer=None, comments=None, **_kw):
        resume_calls.append((thread_id, decision, trusted_reviewer_id))
        approval.decision = decision
        refund.refund_status = "executed" if decision == "approved" else "rejected"
        return SimpleNamespace(
            human_approval_id=21,
            refund_id=201,
            refund_status=refund.refund_status,
            workflow_status="payment_succeeded" if decision == "approved" else "rejected",
            interrupted=False,
            approval_verified=decision == "approved",
            payment_attempts_count=1 if decision == "approved" else 0,
            gateway_reference="MOCK-REF-201-ATT-1" if decision == "approved" else None,
            requires_manual_reconciliation=False,
            status_message="Resumed decision successfully.",
        )

    app.state.resume_human_review_fn = fake_resume

    alice_hdr = {"Authorization": "Bearer alice-rev"}
    rogue_hdr = {"Authorization": "Bearer rogue-rev"}

    with TestClient(app) as client:
        # Reject spoofed reviewer_id in claim and decision payloads
        assert client.post("/api/v1/reviews/21/claim", headers=alice_hdr, json={"reviewer_id": "bob_reviewer"}).status_code == 422
        assert (
            client.post(
                "/api/v1/reviews/21/decision",
                headers=alice_hdr,
                json={"decision": "approved", "reviewer_id": "bob_reviewer"},
            ).status_code
            == 422
        )

        # Unauthorized reviewer claim -> 403
        assert client.post("/api/v1/reviews/21/claim", headers=rogue_hdr).status_code == 403

        # Decision before claiming queued approval -> rejected 409 (no resume call!)
        r_unclaimed = client.post(
            "/api/v1/reviews/21/decision",
            headers=alice_hdr,
            json={"decision": "approved"},
        )
        assert r_unclaimed.status_code == 409
        assert r_unclaimed.json()["error_code"] == "APPROVAL_NOT_CLAIMED"
        assert resume_calls == []

        # Authorized claim succeeds
        r_claim = client.post("/api/v1/reviews/21/claim", headers=alice_hdr)
        assert r_claim.status_code == 200
        assert r_claim.json()["claimed"] is True
        assert r_claim.json()["reviewer_id"] == "alice_reviewer"

        # Unauthorized reviewer decision -> 403 + audit event
        assert (
            client.post("/api/v1/reviews/21/decision", headers=rogue_hdr, json={"decision": "approved"}).status_code
            == 403
        )
        assert any(evt == "APPROVAL_AUTHORIZATION_FAILED" for evt, _ in audits)

        # Missing checkpoint -> controlled 409 without recording decision or calling resume
        r_no_cp = client.post("/api/v1/reviews/21/decision", headers=alice_hdr, json={"decision": "approved"})
        assert r_no_cp.status_code == 409
        assert r_no_cp.json()["error_code"] == "CHECKPOINT_UNAVAILABLE"
        assert approval.decision == "pending"
        assert resume_calls == []

        # Register live interrupted HITL checkpoint -> resume succeeds using original thread_id
        store.register_refund_thread(201, "tid-201")
        wf.states["tid-201"] = _FakeSnapshot(
            values={"workflow_status": "awaiting_human_approval"},
            next_nodes=("human_review_node",),
        )
        r_ok = client.post(
            "/api/v1/reviews/21/decision",
            headers=alice_hdr,
            json={"decision": "approved", "comments": "Verified evidence."},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["thread_id"] == "tid-201"
        assert body["payment_attempts_count"] == 1
        assert body["can_auto_approve"] is False
        assert body["can_execute_refund"] is False
        assert resume_calls == [("tid-201", "approved", "alice_reviewer")]

        # Conflicting decision after finalization -> 409
        r_conflict = client.post(
            "/api/v1/reviews/21/decision",
            headers=alice_hdr,
            json={"decision": "rejected"},
        )
        assert r_conflict.status_code == 409
        assert r_conflict.json()["error_code"] == "FINALIZED_DECISION_CONFLICT"

        # Repeated identical finalized decision -> 200 idempotent replay (no second resume call)
        r_replay = client.post(
            "/api/v1/reviews/21/decision",
            headers=alice_hdr,
            json={"decision": "approved"},
        )
        assert r_replay.status_code == 200
        assert r_replay.json()["idempotent_replay"] is True
        assert len(resume_calls) == 1


def test_reconciliation_auth_listing_actions_and_guards(monkeypatch):
    auth = _make_auth()
    store = WorkflowThreadStore()
    store.register_refund_thread(301, "tid-301")
    wf = _FakeWorkflow(
        states={
            "tid-301": _FakeSnapshot(
                values={"workflow_status": "manual_reconciliation_required"},
                next_nodes=("manual_reconciliation_node",),
            )
        }
    )

    now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    case_res = ReconciliationCaseResult(
        case_id=41,
        refund_id=301,
        order_id=701,
        customer_id=10,
        reason="UNKNOWN_PAYMENT_OUTCOME",
        reconciliation_status="open",
        refund_status="manual_reconciliation",
        attempts_used=1,
        created_at=now,
        updated_at=now,
        message="Case 41 open",
    )
    orm_case = SimpleNamespace(
        case_id=41,
        refund_id=301,
        order_id=701,
        customer_id=10,
        reconciliation_reason="UNKNOWN_PAYMENT_OUTCOME",
        reconciliation_status="open",
        assigned_reviewer_id=None,
        gateway_reference=None,
        investigation_notes=None,
        verified_outcome=None,
        resolution_decision=None,
        resolved_by=None,
        created_at=now,
        updated_at=now,
    )
    orm_refund = SimpleNamespace(refund_id=301, refund_status="manual_reconciliation")

    fake_db = MagicMock()
    query_mock = MagicMock()
    query_mock.join.return_value = query_mock
    query_mock.filter.return_value = query_mock
    query_mock.count.return_value = 1
    query_mock.order_by.return_value = query_mock
    query_mock.offset.return_value = query_mock
    query_mock.limit.return_value = query_mock
    query_mock.all.return_value = [(orm_case, orm_refund)]
    fake_db.query.return_value = query_mock

    app = _make_app(
        authenticator=auth,
        finance_authorizer=lambda r: r == "fin_alice",
        workflow=wf,
        thread_store=store,
        fake_db=fake_db,
    )

    monkeypatch.setattr("src.api.routes.reconciliation.get_reconciliation_case_by_id", lambda _db, cid: case_res if cid == 41 else None)
    monkeypatch.setattr("src.api.routes.reconciliation.get_payment_attempts_by_refund_id", lambda _db, _rid: [])
    monkeypatch.setattr("src.api.routes.reconciliation.get_audit_logs_by_refund_id", lambda _db, _rid, limit=200: [])

    fin_audits = []
    monkeypatch.setattr(
        "src.api.routes.reconciliation.record_audit_event",
        lambda _db, event_type, description, refund_id=None: fin_audits.append((event_type, refund_id)),
    )

    reconcile_calls = []

    def fake_reconcile(compiled_wf, thread_id, action, trusted_reviewer_id=None, authorizer=None, **kw):
        reconcile_calls.append((thread_id, action, trusted_reviewer_id, kw.get("decision")))
        if action == "resolve" and kw.get("decision") == "reject_reconciliation":
            raise ValueError("Cannot reject reconciliation for refund 301 while gateway outcome is unverified or unknown")
        if action == "assign":
            case_res.assigned_reviewer_id = trusted_reviewer_id
            case_res.reconciliation_status = "assigned"
        elif action == "add_note":
            case_res.investigation_notes = f"[{trusted_reviewer_id}] {kw.get('note')}"
            case_res.reconciliation_status = "investigating"
        elif action == "escalate":
            case_res.reconciliation_status = "escalated"
            case_res.refund_status = "escalated_to_finance"
        return SimpleNamespace(reconciliation_case=case_res, status_message=f"Executed {action}")

    app.state.resume_reconciliation_fn = fake_reconcile

    fin_hdr = {"Authorization": "Bearer fin-alice"}
    with TestClient(app) as client:
        # Role separation & AI / unauthorized actor checks
        for bad_tok in ("cust-tok", "alice-rev", "fin-ai", "fin-rogue"):
            assert client.get("/api/v1/reconciliation/cases", headers={"Authorization": f"Bearer {bad_tok}"}).status_code == 403
        assert client.post("/api/v1/reconciliation/cases/41/assign", headers={"Authorization": "Bearer fin-rogue"}).status_code == 403
        assert any(evt == "UNAUTHORIZED_RECONCILIATION_ATTEMPT" for evt, _ in fin_audits)

        # Invalid filters & missing case -> 422 / 404
        assert client.get("/api/v1/reconciliation/cases?status=nope", headers=fin_hdr).status_code == 422
        assert client.get("/api/v1/reconciliation/cases/999", headers=fin_hdr).status_code == 404

        # List & detail succeed
        r_list = client.get("/api/v1/reconciliation/cases?status=open", headers=fin_hdr)
        assert r_list.status_code == 200
        assert r_list.json()["total"] == 1
        assert client.get("/api/v1/reconciliation/cases/41", headers=fin_hdr).status_code == 200

        # Spoofed reviewer_id rejected
        assert (
            client.post("/api/v1/reconciliation/cases/41/assign", headers=fin_hdr, json={"reviewer_id": "someone"}).status_code
            == 422
        )

        # Assign, note, idempotent escalate, and unknown-outcome reject rejection (409)
        assert client.post("/api/v1/reconciliation/cases/41/assign", headers=fin_hdr).json()["assigned_reviewer_id"] == "fin_alice"
        assert client.post("/api/v1/reconciliation/cases/41/notes", headers=fin_hdr, json={"note": "Checked gateway log"}).json()["reconciliation_status"] == "investigating"
        assert client.post("/api/v1/reconciliation/cases/41/escalate", headers=fin_hdr, json={"escalation_reason": "Gateway timeout pending bank confirm"}).json()["reconciliation_status"] == "escalated"

        r_bad_reject = client.post(
            "/api/v1/reconciliation/cases/41/resolve",
            headers=fin_hdr,
            json={"decision": "reject_reconciliation"},
        )
        assert r_bad_reject.status_code == 409
        assert r_bad_reject.json()["error_code"] == "INVALID_STATUS_TRANSITION"

        # Closed case rejects further modifications with 409
        case_res.reconciliation_status = "resolved"
        assert (
            client.post("/api/v1/reconciliation/cases/41/notes", headers=fin_hdr, json={"note": "Late note"}).status_code
            == 409
        )

        # Missing checkpoint rejects gracefully with 409 for non-escalated open cases
        case_res.reconciliation_status = "open"
        case_res.refund_status = "manual_reconciliation"
        store.remove_thread_mapping(301)
        r_no_cp = client.post("/api/v1/reconciliation/cases/41/assign", headers=fin_hdr)
        assert r_no_cp.status_code == 409
        assert r_no_cp.json()["error_code"] == "CHECKPOINT_UNAVAILABLE"

        # Ended workflow after unknown_escalate routes through dedicated service-level re-entry
        store.register_refund_thread(301, "tid-301")
        wf.states["tid-301"] = _FakeSnapshot(
            values={"workflow_status": "escalated_to_finance", "reconciliation_decision": "unknown_escalate"},
            next_nodes=(),
        )
        case_res.reconciliation_status = "escalated"
        case_res.refund_status = "escalated_to_finance"
        reentry_calls = []

        def fake_reenter(_db, **kw):
            reentry_calls.append(kw["action"])
            case_res.investigation_notes = f"[{kw['reviewer_id']}] {kw.get('note')}"
            return case_res

        app.state.reenter_reconciliation_fn = fake_reenter
        r_reentry = client.post(
            "/api/v1/reconciliation/cases/41/notes",
            headers=fin_hdr,
            json={"note": "Follow-up acquirer settlement trace"},
        )
        assert r_reentry.status_code == 200
        assert r_reentry.json()["execution_mode"] == "service_reentry"
        assert reentry_calls == ["add_note"]
        assert len(reconcile_calls) == 3  # Only the 3 earlier paused-checkpoint actions


def test_reenter_escalated_reconciliation_case_guards_and_idempotency(monkeypatch):
    import pytest
    from src.services.manual_reconciliation import reenter_escalated_reconciliation_case

    now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    fake_case = SimpleNamespace(
        case_id=55,
        refund_id=401,
        order_id=801,
        customer_id=20,
        reconciliation_reason="UNKNOWN_PAYMENT_OUTCOME",
        reconciliation_status="escalated",
        assigned_reviewer_id="fin_alice",
        gateway_reference="MOCK-REF-401",
        investigation_notes="[fin_alice] Initial note",
        verified_outcome="unknown",
        resolution_decision="unknown_escalate",
        resolved_by=None,
        created_at=now,
        updated_at=now,
    )
    fake_refund = SimpleNamespace(refund_id=401, refund_status="escalated_to_finance")

    fake_db = MagicMock()
    q_case = MagicMock()
    q_case.filter.return_value.first.return_value = fake_case
    q_refund = MagicMock()
    q_refund.filter.return_value.first.return_value = fake_refund
    fake_db.query.side_effect = lambda model: q_case if model.__name__ == "ReconciliationCase" else q_refund

    monkeypatch.setattr("src.services.manual_reconciliation.get_payment_attempts_by_refund_id", lambda _db, _rid: [])
    recorded_events = []
    monkeypatch.setattr(
        "src.services.manual_reconciliation.record_audit_event",
        lambda _db, event_type, description, refund_id=None: recorded_events.append(event_type),
    )

    # Unauthorized & AI actors fail closed
    with pytest.raises(PermissionError):
        reenter_escalated_reconciliation_case(
            fake_db, case_id=55, reviewer_id="fin_rogue", action="add_note", note="x", authorizer=lambda r: r == "fin_alice"
        )
    with pytest.raises(PermissionError):
        reenter_escalated_reconciliation_case(
            fake_db, case_id=55, reviewer_id="ai_agent", action="add_note", note="x", authorizer=lambda _r: True
        )

    # Idempotent assign, note, verify_outcome, and escalate produce 0 duplicate audit logs
    res_assign = reenter_escalated_reconciliation_case(
        fake_db, case_id=55, reviewer_id="fin_alice", action="assign", authorizer=lambda r: r == "fin_alice"
    )
    assert "idempotent" in res_assign.message.lower()
    res_note = reenter_escalated_reconciliation_case(
        fake_db, case_id=55, reviewer_id="fin_alice", action="add_note", note="Initial note", authorizer=lambda r: r == "fin_alice"
    )
    assert "idempotent" in res_note.message.lower()
    res_ver = reenter_escalated_reconciliation_case(
        fake_db, case_id=55, reviewer_id="fin_alice", action="verify_outcome", verified_outcome="unknown", authorizer=lambda r: r == "fin_alice"
    )
    assert "idempotent" in res_ver.message.lower()
    res_esc = reenter_escalated_reconciliation_case(
        fake_db, case_id=55, reviewer_id="fin_alice", action="escalate", escalation_reason="Same reason", authorizer=lambda r: r == "fin_alice"
    )
    assert "idempotent" in res_esc.message.lower()
    assert not any(evt == "RECONCILIATION_SERVICE_REENTRY" for evt in recorded_events)

    # Closed case cannot be re-entered
    fake_case.reconciliation_status = "resolved"
    with pytest.raises(ValueError, match="already closed"):
        reenter_escalated_reconciliation_case(
            fake_db, case_id=55, reviewer_id="fin_alice", action="add_note", note="After close", authorizer=lambda r: r == "fin_alice"
        )

    # Non-escalated open case rejected by service re-entry
    fake_case.reconciliation_status = "open"
    fake_case.resolution_decision = None
    fake_refund.refund_status = "manual_reconciliation"
    with pytest.raises(ValueError, match="not an escalated post-workflow case"):
        reenter_escalated_reconciliation_case(
            fake_db, case_id=55, reviewer_id="fin_alice", action="add_note", note="Not escalated", authorizer=lambda r: r == "fin_alice"
        )
