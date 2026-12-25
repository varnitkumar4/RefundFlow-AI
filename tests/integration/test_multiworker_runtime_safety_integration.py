from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
import uuid

from fastapi.testclient import TestClient
import pytest

from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator
from src.database.connection import SessionLocal
from src.database.crud.approval import get_approvals_by_refund_id
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import get_refund_by_id, get_refunds_by_order_id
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
from src.services.notification_service import MockEmailNotificationProvider
from src.services.payment_gateway import MockPaymentGateway


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _cleanup(db, customer_ids: list[int], order_ids: list[int]) -> None:
    if order_ids:
        refund_ids = [
            r.refund_id
            for r in db.query(RefundRequest).filter(RefundRequest.order_id.in_(order_ids)).all()
        ]
        if refund_ids:
            db.query(WorkflowThread).filter(WorkflowThread.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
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
        db.query(WorkflowThread).filter(WorkflowThread.customer_id.in_(customer_ids)).delete(
            synchronize_session=False
        )
        db.query(Customer).filter(Customer.customer_id.in_(customer_ids)).delete(
            synchronize_session=False
        )
    db.commit()


def _setup_indexed_chroma(tmp_path):
    provider = MockEmbeddingProvider(dimension=128)
    persist_dir = str(tmp_path / f"chroma_mw_{uuid.uuid4().hex[:8]}")
    collection_name = f"mw_policies_{uuid.uuid4().hex[:8]}"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks,
        embedding_provider=provider,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    return persist_dir, collection_name, provider


def _build_env_reconstructed_worker(
    *,
    persist_dir: str,
    col: str,
    provider: MockEmbeddingProvider,
):
    """Build an independent worker app reconstructing ALL runtime deps purely from env."""
    return create_app(
        session_factory=SessionLocal,
        persist_directory=persist_dir,
        collection_name=col,
        embedding_provider=provider,
        min_similarity=0.2,
        auto_index_policies=False,
        checkpointer_backend="postgres",
    )


def _set_worker_env(
    monkeypatch,
    *,
    cust_a_id: int,
    cust_b_id: int,
    gateway_mode: str = "success",
    email_mode: str = "success",
    reviewers: str = "alice_reviewer",
    finance_reviewers: str = "fin_alice",
) -> None:
    tokens = {
        "tok-cust-a": {
            "caller_id": "cust-a",
            "role": "customer",
            "customer_id": cust_a_id,
        },
        "tok-cust-b": {
            "caller_id": "cust-b",
            "role": "customer",
            "customer_id": cust_b_id,
        },
        "tok-alice": {
            "caller_id": "rev-alice",
            "role": "human_reviewer",
            "reviewer_id": "alice_reviewer",
        },
        "tok-rogue": {
            "caller_id": "rev-rogue",
            "role": "human_reviewer",
            "reviewer_id": "rogue_reviewer",
        },
        "tok-fin": {
            "caller_id": "fin-alice",
            "role": "finance_reviewer",
            "reviewer_id": "fin_alice",
        },
        "tok-fin-rogue": {
            "caller_id": "fin-rogue",
            "role": "finance_reviewer",
            "reviewer_id": "fin_rogue",
        },
    }
    monkeypatch.setenv("VIRA_DEV_TOKENS_JSON", json.dumps(tokens))
    monkeypatch.setenv("VIRA_AUTHORIZED_REVIEWERS", reviewers)
    monkeypatch.setenv("VIRA_AUTHORIZED_FINANCE_REVIEWERS", finance_reviewers)
    monkeypatch.setenv("VIRA_MOCK_GATEWAY_MODE", gateway_mode)
    monkeypatch.setenv("VIRA_MOCK_EMAIL_MODE", email_mode)


def test_multiworker_cross_worker_workflow_concurrent_resumes_and_isolation(
    db, tmp_path, monkeypatch
):
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    try:
        cust_a = create_customer(
            db,
            CustomerCreate(name="MW Cust A", email=f"mw.a.{uuid.uuid4().hex[:6]}@example.com"),
        )
        cust_b = create_customer(
            db,
            CustomerCreate(name="MW Cust B", email=f"mw.b.{uuid.uuid4().hex[:6]}@example.com"),
        )
        created_customers.extend([cust_a.customer_id, cust_b.customer_id])

        ord_a = create_order(
            db, OrderCreate(customer_id=cust_a.customer_id, total_amount=Decimal("85.00"))
        )
        ord_b = create_order(
            db, OrderCreate(customer_id=cust_b.customer_id, total_amount=Decimal("55.00"))
        )
        created_orders.extend([ord_a.order_id, ord_b.order_id])

        pay_a = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord_a.order_id,
                payment_amount=Decimal("85.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        pay_b = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ord_b.order_id,
                payment_amount=Decimal("55.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        _set_worker_env(
            monkeypatch,
            cust_a_id=cust_a.customer_id,
            cust_b_id=cust_b.customer_id,
            gateway_mode="success",
        )

        # Two completely independent worker apps with separate registries/checkpointers/providers
        worker_a = _build_env_reconstructed_worker(persist_dir=persist_dir, col=col, provider=provider)
        worker_b = _build_env_reconstructed_worker(persist_dir=persist_dir, col=col, provider=provider)
        worker_c = _build_env_reconstructed_worker(persist_dir=persist_dir, col=col, provider=provider)

        shared_idem = f"mw-submit-{uuid.uuid4().hex[:8]}"

        with TestClient(worker_a) as ca, TestClient(worker_b) as cb, TestClient(worker_c) as cc:
            # 14. Customer B cannot submit against Customer A's order on Worker B
            assert (
                cb.post(
                    "/api/v1/refunds",
                    headers={"Authorization": "Bearer tok-cust-b"},
                    json={
                        "order_id": ord_a.order_id,
                        "transaction_id": pay_a.transaction_id,
                        "refund_amount": "85.00",
                        "refund_reason": "Trying to access Customer A order",
                    },
                ).status_code
                == 403
            )

            # 1 & 8. Concurrent duplicate submissions across Worker A and Worker B
            def _sub_on(client, idem_key: str, order_id: int, tx_id: int, tok: str, amt: str, ev: dict | None = None):
                body = {
                    "order_id": order_id,
                    "transaction_id": tx_id,
                    "refund_amount": amt,
                    "refund_reason": "Damaged monitor screen cracked in transit box",
                    "customer_message": "Monitor arrived broken; requesting damaged item refund under return policy.",
                    "idempotency_key": idem_key,
                }
                if ev is not None:
                    body["submitted_evidence"] = ev
                return client.post(
                    "/api/v1/refunds",
                    headers={"Authorization": f"Bearer {tok}"},
                    json=body,
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                fa = pool.submit(
                    _sub_on, ca, shared_idem, ord_a.order_id, pay_a.transaction_id, "tok-cust-a", "85.00"
                )
                fb = pool.submit(
                    _sub_on, cb, shared_idem, ord_a.order_id, pay_a.transaction_id, "tok-cust-a", "85.00"
                )
                # Customer B concurrent submission on Worker C must never leak into Customer A
                fc_b = pool.submit(
                    _sub_on,
                    cc,
                    f"mw-custb-{uuid.uuid4().hex[:6]}",
                    ord_b.order_id,
                    pay_b.transaction_id,
                    "tok-cust-b",
                    "55.00",
                    {
                        "has_photos": True,
                        "photo_descriptions": ["broken item"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                )
                ra, rb, rc_b = fa.result(), fb.result(), fc_b.result()

            assert ra.status_code in {200, 202}
            assert rb.status_code in {200, 202}
            assert rc_b.status_code == 202
            assert ra.json()["refund_id"] == rb.json()["refund_id"]
            assert ra.json()["thread_id"] == rb.json()["thread_id"]
            assert ra.json()["refund_id"] != rc_b.json()["refund_id"]
            assert len(get_refunds_by_order_id(db, ord_a.order_id)) == 1

            refund_id = ra.json()["refund_id"]
            thread_id = ra.json()["thread_id"]
            assert ra.json()["refund_status"] == "awaiting_evidence"

            # 2 & 3. Resume evidence on Worker B (not Worker A!), verify same refund_id & thread_id
            r_ev = cb.post(
                f"/api/v1/refunds/{refund_id}/evidence",
                headers={"Authorization": "Bearer tok-cust-a"},
                json={
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["cracked screen"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                    "customer_message": "Uploaded photo evidence.",
                },
            )
            assert r_ev.status_code == 202
            assert r_ev.json()["refund_id"] == refund_id
            assert r_ev.json()["thread_id"] == thread_id
            assert r_ev.json()["refund_status"] == "pending_approval"

            # Customer A cannot access Customer B's refund status on Worker A
            assert (
                ca.get(
                    f"/api/v1/refunds/{rc_b.json()['refund_id']}/status",
                    headers={"Authorization": "Bearer tok-cust-a"},
                ).status_code
                == 403
            )

            # 4 & 5. Finance reviewer & rogue reviewer blocked on Worker C; alice claims on Worker B
            approval_id = get_approvals_by_refund_id(db, refund_id)[0].approval_id
            assert (
                cc.post(
                    f"/api/v1/reviews/{approval_id}/claim",
                    headers={"Authorization": "Bearer tok-fin"},
                ).status_code
                == 403
            )
            assert (
                cc.post(
                    f"/api/v1/reviews/{approval_id}/claim",
                    headers={"Authorization": "Bearer tok-rogue"},
                ).status_code
                == 403
            )
            assert (
                cb.post(
                    f"/api/v1/reviews/{approval_id}/claim",
                    headers={"Authorization": "Bearer tok-alice"},
                ).status_code
                == 200
            )

            # 7 & 9. Concurrent approved resume across Worker A and Worker C -> max 1 execution
            def _approve_on(client):
                return client.post(
                    f"/api/v1/reviews/{approval_id}/decision",
                    headers={"Authorization": "Bearer tok-alice"},
                    json={"decision": "approved", "comments": "Multi-worker approval"},
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                fd_a = pool.submit(_approve_on, ca)
                fd_c = pool.submit(_approve_on, cc)
                da, dc = fd_a.result(), fd_c.result()

            assert da.status_code == 200
            assert dc.status_code == 200
            assert da.json()["thread_id"] == thread_id
            assert dc.json()["thread_id"] == thread_id
            assert da.json()["idempotent_replay"] != dc.json()["idempotent_replay"]
            assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 1
            assert get_refund_by_id(db, refund_id).refund_status == "executed"

        # 12. Fresh restarted Worker E sees completed refund and blocks conflicting decision
        worker_e = _build_env_reconstructed_worker(persist_dir=persist_dir, col=col, provider=provider)
        with TestClient(worker_e) as ce:
            r_status = ce.get(
                f"/api/v1/refunds/{refund_id}/status",
                headers={"Authorization": "Bearer tok-cust-a"},
            )
            assert r_status.status_code == 200
            assert r_status.json()["refund_status"] == "executed"
            assert (
                ce.post(
                    f"/api/v1/reviews/{approval_id}/decision",
                    headers={"Authorization": "Bearer tok-alice"},
                    json={"decision": "rejected"},
                ).status_code
                == 409
            )
    finally:
        _cleanup(db, created_customers, created_orders)


def test_multiworker_reconciliation_service_reentry_and_missing_config_fail_closed(
    db, tmp_path, monkeypatch
):
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db,
            CustomerCreate(name="MW Rec Cust", email=f"mw.rec.{uuid.uuid4().hex[:6]}@example.com"),
        )
        created_customers.append(cust.customer_id)
        order = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("120.00"))
        )
        created_orders.append(order.order_id)
        pay = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("120.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        _set_worker_env(
            monkeypatch,
            cust_a_id=cust.customer_id,
            cust_b_id=cust.customer_id,
            gateway_mode="exception",
        )

        # Worker A submits & approves with simulated gateway exception -> pauses in manual reconciliation
        worker_a = _build_env_reconstructed_worker(persist_dir=persist_dir, col=col, provider=provider)
        with TestClient(worker_a) as ca:
            r_sub = ca.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-cust-a"},
                json={
                    "order_id": order.order_id,
                    "transaction_id": pay.transaction_id,
                    "refund_amount": "120.00",
                    "refund_reason": "Damaged espresso machine cracked frame",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["cracked frame"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert r_sub.status_code == 202
            refund_id = r_sub.json()["refund_id"]
            thread_id = r_sub.json()["thread_id"]

            approval_id = get_approvals_by_refund_id(db, refund_id)[0].approval_id
            assert (
                ca.post(
                    f"/api/v1/reviews/{approval_id}/claim",
                    headers={"Authorization": "Bearer tok-alice"},
                ).status_code
                == 200
            )
            r_dec = ca.post(
                f"/api/v1/reviews/{approval_id}/decision",
                headers={"Authorization": "Bearer tok-alice"},
                json={"decision": "approved"},
            )
            assert r_dec.status_code == 200
            assert r_dec.json()["requires_manual_reconciliation"] is True
            assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 1

        # 10 & 11. Worker B assigns/notes/escalates (unknown_escalate), then Worker C performs service re-entry
        worker_b = _build_env_reconstructed_worker(persist_dir=persist_dir, col=col, provider=provider)
        worker_c = _build_env_reconstructed_worker(persist_dir=persist_dir, col=col, provider=provider)

        with TestClient(worker_b) as cb, TestClient(worker_c) as cc:
            cases = cb.get(
                "/api/v1/reconciliation/cases", headers={"Authorization": "Bearer tok-fin"}
            ).json()["items"]
            case_id = next(c["case_id"] for c in cases if c["refund_id"] == refund_id)

            r_assign = cb.post(
                f"/api/v1/reconciliation/cases/{case_id}/assign",
                headers={"Authorization": "Bearer tok-fin"},
            )
            assert r_assign.status_code == 200
            assert r_assign.json()["execution_mode"] == "workflow_resume"
            assert r_assign.json()["thread_id"] == thread_id

            r_esc = cb.post(
                f"/api/v1/reconciliation/cases/{case_id}/resolve",
                headers={"Authorization": "Bearer tok-fin"},
                json={"decision": "unknown_escalate", "notes": "Awaiting gateway settlement file"},
            )
            assert r_esc.status_code == 200
            assert r_esc.json()["reconciliation_status"] == "escalated"

            # 13 & 6. Worker with missing reviewer_authorizer CANNOT settle payment_succeeded (finance auth != human approval auth!)
            monkeypatch.delenv("VIRA_AUTHORIZED_REVIEWERS", raising=False)
            worker_no_rev_auth = _build_env_reconstructed_worker(
                persist_dir=persist_dir, col=col, provider=provider
            )
            with TestClient(worker_no_rev_auth) as c_no_rev:
                r_sep = c_no_rev.post(
                    f"/api/v1/reconciliation/cases/{case_id}/resolve",
                    headers={"Authorization": "Bearer tok-fin"},
                    json={"decision": "payment_succeeded", "gateway_reference": "CONF-SETTLE-1"},
                )
                assert r_sep.status_code == 403
                assert r_sep.json()["error_code"] == "REVIEWER_NOT_AUTHORIZED"

            # Restore reviewer authorizer for Worker C service-level re-entry completion
            monkeypatch.setenv("VIRA_AUTHORIZED_REVIEWERS", "alice_reviewer")

            r_note = cc.post(
                f"/api/v1/reconciliation/cases/{case_id}/notes",
                headers={"Authorization": "Bearer tok-fin"},
                json={"note": "Settlement confirmation CONF-SETTLE-1 received"},
            )
            assert r_note.status_code == 200
            assert r_note.json()["execution_mode"] == "service_reentry"

            r_ver = cc.post(
                f"/api/v1/reconciliation/cases/{case_id}/verify-outcome",
                headers={"Authorization": "Bearer tok-fin"},
                json={
                    "verified_outcome": "payment_succeeded",
                    "gateway_reference": "CONF-SETTLE-1",
                },
            )
            assert r_ver.status_code == 200
            assert r_ver.json()["execution_mode"] == "service_reentry"

            r_res = cc.post(
                f"/api/v1/reconciliation/cases/{case_id}/resolve",
                headers={"Authorization": "Bearer tok-fin"},
                json={"decision": "payment_succeeded", "gateway_reference": "CONF-SETTLE-1"},
            )
            assert r_res.status_code == 200
            assert r_res.json()["execution_mode"] == "service_reentry"
            assert r_res.json()["reconciliation_status"] == "resolved"
            assert r_res.json()["refund_status"] == "completed"
            assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 1
            assert len(get_audit_logs_by_refund_id(db, refund_id, limit=200)) >= 4

        # 13. Missing mandatory dependencies across workers fail closed
        monkeypatch.delenv("VIRA_DEV_TOKENS_JSON", raising=False)
        monkeypatch.delenv("VIRA_AUTHORIZED_REVIEWERS", raising=False)
        monkeypatch.delenv("VIRA_AUTHORIZED_FINANCE_REVIEWERS", raising=False)
        monkeypatch.delenv("VIRA_MOCK_GATEWAY_MODE", raising=False)
        worker_empty = _build_env_reconstructed_worker(
            persist_dir=persist_dir, col=col, provider=provider
        )
        with TestClient(worker_empty) as c_emp:
            assert c_emp.get("/api/v1/auth/me", headers={"Authorization": "Bearer tok-cust-a"}).status_code == 401
    finally:
        _cleanup(db, created_customers, created_orders)
