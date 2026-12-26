"""Comprehensive End-to-End Business Workflow Acceptance Tests (Phase 10, Milestone 6).

Exercises all 15 acceptance scenarios across real PostgreSQL 16, durable LangGraph
`PostgresSaver` checkpointing, ChromaDB Policy RAG, five parallel AI agents,
mandatory HITL approval, three-attempt payment gateway controls, manual reconciliation,
notifications, audit logging, customer memory analytics, FastAPI RBAC, and the
Streamlit API client / UI validation layer using synthetic test data only.
"""

from decimal import Decimal
import uuid

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import text

from src.agents import (
    AGENT_STATE_KEYS,
    AgentContext,
    BaseAgentResult,
    BaseRefundAgent,
)
from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator
from src.database.connection import SessionLocal
from src.database.crud.approval import get_approvals_by_refund_id
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import create_refund, get_refund_by_id, get_refunds_by_order_id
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
from src.graph import (
    EVENT_WORKFLOW_EXECUTION_CLOSED,
    build_refund_workflow,
    resume_human_review,
    run_parallel_agent_analysis,
)
from src.memory import EVENT_CUSTOMER_MEMORY_UPDATED, load_customer_memory_analytics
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
from src.schemas.refund import RefundRequestCreate
from src.services.audit_service import (
    EVENT_APPROVAL_AUTHORIZATION_FAILED,
    EVENT_APPROVAL_VERIFIED,
    EVENT_ELIGIBILITY_EVALUATED,
)
from src.services.manual_reconciliation import (
    EVENT_FINANCE_ESCALATION_INITIATED,
    get_reconciliation_case_history,
)
from src.services.notification_service import (
    MockEmailNotificationProvider,
    get_notifications_by_refund_id,
    send_refund_notification,
)
from src.services.payment_gateway import (
    MockPaymentGateway,
    PaymentGatewayResponse,
    execute_refund_payment,
)
from src.services.retry_management import process_refund_with_retry
from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.auth import (
    get_allowed_pages_for_role,
    has_page_access,
    init_auth_state,
    login_with_token,
    logout,
)
from src.ui.pages.customer_portal import (
    build_evidence_payload,
    validate_evidence_files,
    validate_refund_submission_inputs,
)
from src.ui.pages.reconciliation_dashboard import (
    validate_reconciliation_escalation,
    validate_reconciliation_note,
    validate_reconciliation_resolution,
    validate_reconciliation_verification,
)
from src.ui.pages.reviewer_dashboard import (
    can_claim_review,
    can_decide_review,
    validate_review_decision_inputs,
)


class _FastAPITestClientTransport(httpx.BaseTransport):
    """Route `ViraAPIClient` HTTP calls directly through FastAPI `TestClient`."""

    def __init__(self, client: TestClient) -> None:
        self._client = client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = request.read() if request.content else None
        resp = self._client.request(
            method=request.method,
            url=str(request.url.raw_path.decode("ascii")),
            headers=dict(request.headers),
            content=body,
        )
        return httpx.Response(
            status_code=resp.status_code,
            headers=dict(resp.headers),
            content=resp.content,
            request=request,
        )


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _cleanup_entities(
    db,
    customer_ids: list[int],
    order_ids: list[int],
    extra_thread_ids: list[str] | None = None,
) -> None:
    if extra_thread_ids:
        for tid in extra_thread_ids:
            for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                try:
                    db.execute(
                        text(f"DELETE FROM {tbl} WHERE thread_id = :tid"),
                        {"tid": tid},
                    )
                except Exception:
                    pass
    if order_ids:
        refund_ids = [
            r.refund_id
            for r in db.query(RefundRequest).filter(RefundRequest.order_id.in_(order_ids)).all()
        ]
        if refund_ids:
            tids = [
                wt.thread_id
                for wt in db.query(WorkflowThread)
                .filter(WorkflowThread.refund_id.in_(refund_ids))
                .all()
            ]
            for tid in tids:
                for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                    try:
                        db.execute(
                            text(f"DELETE FROM {tbl} WHERE thread_id = :tid"),
                            {"tid": tid},
                        )
                    except Exception:
                        pass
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


def _setup_chroma(tmp_path):
    provider = MockEmbeddingProvider(dimension=128)
    persist_dir = str(tmp_path / f"chroma_accept_{uuid.uuid4().hex[:8]}")
    collection_name = f"accept_policies_{uuid.uuid4().hex[:8]}"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks,
        embedding_provider=provider,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    return persist_dir, collection_name, provider


def _seed_order(
    db,
    customer_id: int,
    amount: Decimal,
    created_customers: list[int] | None = None,
    created_orders: list[int] | None = None,
    currency: str | None = None,
):
    order = create_order(
        db,
        OrderCreate(customer_id=customer_id, total_amount=amount),
    )
    if created_orders is not None:
        created_orders.append(order.order_id)
    payment = create_payment(
        db,
        PaymentTransactionCreate(
            order_id=order.order_id,
            payment_amount=amount,
            payment_method="card",
            payment_status="completed",
            currency=currency,
        ),
    )
    db.commit()
    return order, payment


def _build_auth(
    *,
    cust_a_id: int,
    cust_b_id: int | None = None,
    rev_id: str = "acc_rev_alice",
    unauth_rev_id: str = "acc_rev_rogue",
    fin_id: str = "acc_fin_bob",
    ops_id: str = "acc_ops_admin",
) -> DevTokenAuthenticator:
    mapping: dict[str, AuthenticatedCaller] = {
        "tok-cust-a": AuthenticatedCaller(caller_id=f"cust-{cust_a_id}", role="customer", customer_id=cust_a_id),
        "tok-rev-ok": AuthenticatedCaller(caller_id=rev_id, role="human_reviewer", reviewer_id=rev_id),
        "tok-rev-bad": AuthenticatedCaller(caller_id=unauth_rev_id, role="human_reviewer", reviewer_id=unauth_rev_id),
        "tok-fin-ok": AuthenticatedCaller(caller_id=fin_id, role="finance_reviewer", reviewer_id=fin_id),
        "tok-ops-ok": AuthenticatedCaller(caller_id=ops_id, role="admin"),
        "tok-ops-conflict": AuthenticatedCaller(
            caller_id=ops_id, role="admin", customer_id=cust_a_id
        ),
    }
    if cust_b_id is not None:
        mapping["tok-cust-b"] = AuthenticatedCaller(
            caller_id=f"cust-{cust_b_id}", role="customer", customer_id=cust_b_id
        )
    return DevTokenAuthenticator(mapping)


def test_acceptance_scenarios_1_2_3_eligible_damaged_and_evidence_lifecycle(db, tmp_path):
    """Scenarios 1, 2, and 3: Standard eligible, damaged+evidence, and missing-evidence resume."""
    persist_dir, col, provider = _setup_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []
    created_threads: list[str] = []

    try:
        cust = create_customer(
            db,
            CustomerCreate(
                name="Acceptance Customer 1",
                email=f"acc1.{uuid.uuid4().hex[:6]}@example.com",
            ),
        )
        created_customers.append(cust.customer_id)
        order_1, pay_1 = _seed_order(db, cust.customer_id, Decimal("85.00"), created_orders=created_orders)
        order_2, pay_2 = _seed_order(db, cust.customer_id, Decimal("64.00"), created_orders=created_orders)
        order_3, pay_3 = _seed_order(db, cust.customer_id, Decimal("95.00"), created_orders=created_orders)

        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            checkpointer_backend="postgres",
            rate_limit_backend="postgres",
            authenticator=_build_auth(cust_a_id=cust.customer_id),
            reviewer_authorizer=lambda rid: rid == "acc_rev_alice",
            finance_authorizer=lambda fid: fid == "acc_fin_bob",
            ops_authorizer=lambda oid: oid == "acc_ops_admin",
            default_gateway=MockPaymentGateway(outcome="success"),
            default_email_provider=MockEmailNotificationProvider(outcome="success"),
        )

        with TestClient(app) as client:
            cust_hdr = {"Authorization": "Bearer tok-cust-a"}
            rev_hdr = {"Authorization": "Bearer tok-rev-ok"}

            # Scenario 1: Standard eligible refund
            s1_res = client.post(
                "/api/v1/refunds",
                headers=cust_hdr,
                json={
                    "order_id": order_1.order_id,
                    "transaction_id": pay_1.transaction_id,
                    "refund_amount": "85.00",
                    "refund_reason": "Unused unopened item return requested within 30 calendar days under general refund policy",
                    "idempotency_key": f"acc-s1-{uuid.uuid4().hex[:8]}",
                    "customer_message": "Never opened, returning promptly.",
                    "submitted_evidence": {
                        "has_packaging_evidence": True,
                        "days_since_delivery": 10,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert s1_res.status_code == 202
            s1_body = s1_res.json()
            assert s1_body["workflow_status"] == "awaiting_human_approval"
            assert s1_body["refund_status"] == "pending_approval"
            assert s1_body["can_auto_approve"] is False
            assert s1_body["can_execute_refund"] is False
            r1_id = s1_body["refund_id"]
            t1_id = s1_body["thread_id"]
            created_threads.append(t1_id)

            # Verify 5 parallel agents executed before HITL pause and zero payments yet
            snap1 = app.state.workflow.get_state({"configurable": {"thread_id": t1_id}})
            assert snap1.values.get("customer_history") is not None
            for agent_key in AGENT_STATE_KEYS.values():
                agent_out = snap1.values.get(agent_key)
                assert agent_out is not None
                assert agent_out.can_auto_approve is False
                assert agent_out.can_execute_refund is False
            assert get_payment_attempts_by_refund_id(db, r1_id) == []

            approvals_1 = get_approvals_by_refund_id(db, r1_id)
            assert len(approvals_1) == 1
            a1_id = approvals_1[0].approval_id

            # Claim & Approve
            assert client.post(f"/api/v1/reviews/{a1_id}/claim", headers=rev_hdr).status_code == 200
            dec1 = client.post(
                f"/api/v1/reviews/{a1_id}/decision",
                headers=rev_hdr,
                json={"decision": "approved", "comments": "Verified unopened 30-day return"},
            )
            assert dec1.status_code == 200
            dec1_body = dec1.json()
            assert dec1_body["workflow_status"] == "payment_succeeded"
            assert dec1_body["approval_verified"] is True
            assert dec1_body["payment_attempts_count"] == 1
            assert dec1_body["gateway_reference"] is not None
            assert dec1_body["can_auto_approve"] is False
            assert dec1_body["can_execute_refund"] is False

            # Repeated approval submission is an idempotent replay — never executes twice
            replay1 = client.post(
                f"/api/v1/reviews/{a1_id}/decision",
                headers=rev_hdr,
                json={"decision": "approved", "comments": "Verified unopened 30-day return"},
            )
            assert replay1.status_code == 200
            assert replay1.json()["idempotent_replay"] is True
            assert replay1.json()["payment_attempts_count"] == 1

            db.expire_all()
            assert get_refund_by_id(db, r1_id).refund_status == "executed"
            attempts1 = get_payment_attempts_by_refund_id(db, r1_id)
            assert len(attempts1) == 1 and attempts1[0].attempt_status == "succeeded"
            notifs1 = get_notifications_by_refund_id(db, r1_id)
            assert any(n.event_type == "REFUND_COMPLETED" and n.delivery_status == "delivered" for n in notifs1)
            assert len({n.event_type for n in notifs1}) == len(notifs1)  # no duplicate notifications
            audits1 = get_audit_logs_by_refund_id(db, r1_id)
            audit_types1 = [a.event_type for a in audits1]
            assert EVENT_ELIGIBILITY_EVALUATED in audit_types1
            assert EVENT_APPROVAL_VERIFIED in audit_types1
            assert EVENT_WORKFLOW_EXECUTION_CLOSED in audit_types1
            assert EVENT_CUSTOMER_MEMORY_UPDATED in audit_types1

            # Scenario 2: Damaged product with sufficient evidence (7-day window + image_contents_verified=False)
            s2_res = client.post(
                "/api/v1/refunds",
                headers=cust_hdr,
                json={
                    "order_id": order_2.order_id,
                    "transaction_id": pay_2.transaction_id,
                    "refund_amount": "64.00",
                    "refund_reason": "Damaged ceramic lamp arrived broken inside box",
                    "idempotency_key": f"acc-s2-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["damaged ceramic lamp broken inside box"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 3,
                        "days_since_issue_reported": 2,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert s2_res.status_code == 202
            s2_body = s2_res.json()
            assert s2_body["workflow_status"] in {"awaiting_human_approval", "manual_review_required"}
            assert s2_body["refund_status"] == "pending_approval"
            assert s2_body["image_contents_verified"] is False
            r2_id = s2_body["refund_id"]
            created_threads.append(s2_body["thread_id"])

            snap2 = app.state.workflow.get_state({"configurable": {"thread_id": s2_body["thread_id"]}})
            assert snap2.values["policy_result"].preserves_window_distinction is True
            assert snap2.values["evidence_result"].evidence_status == "sufficient"
            assert snap2.values["evidence_result"].image_contents_verified is False

            a2_id = get_approvals_by_refund_id(db, r2_id)[0].approval_id
            assert client.post(f"/api/v1/reviews/{a2_id}/claim", headers=rev_hdr).status_code == 200
            assert client.post(
                f"/api/v1/reviews/{a2_id}/decision",
                headers=rev_hdr,
                json={"decision": "approved", "comments": "Damaged item evidence sufficient"},
            ).json()["workflow_status"] == "payment_succeeded"

            # Scenario 3: Missing evidence -> awaiting_evidence -> resume on same thread -> approval -> complete
            s3_res = client.post(
                "/api/v1/refunds",
                headers=cust_hdr,
                json={
                    "order_id": order_3.order_id,
                    "transaction_id": pay_3.transaction_id,
                    "refund_amount": "95.00",
                    "refund_reason": "Damaged glass decanter broken on arrival",
                    "idempotency_key": f"acc-s3-{uuid.uuid4().hex[:8]}",
                },
            )
            assert s3_res.status_code == 202
            s3_body = s3_res.json()
            assert s3_body["workflow_status"] == "awaiting_customer_evidence"
            assert s3_body["refund_status"] == "awaiting_evidence"
            r3_id = s3_body["refund_id"]
            t3_id = s3_body["thread_id"]
            created_threads.append(t3_id)

            s3_ev = client.post(
                f"/api/v1/refunds/{r3_id}/evidence",
                headers=cust_hdr,
                json={
                    "customer_message": "Attached photos of broken glass decanter and box.",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["damaged glass decanter broken inside box"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert s3_ev.status_code == 202
            s3_ev_body = s3_ev.json()
            assert s3_ev_body["refund_id"] == r3_id
            assert s3_ev_body["thread_id"] == t3_id
            assert s3_ev_body["workflow_status"] in {"awaiting_human_approval", "manual_review_required"}
            assert s3_ev_body["refund_status"] == "pending_approval"
            assert len(get_refunds_by_order_id(db, order_3.order_id)) == 1

            a3_id = get_approvals_by_refund_id(db, r3_id)[0].approval_id
            assert client.post(f"/api/v1/reviews/{a3_id}/claim", headers=rev_hdr).status_code == 200
            dec3 = client.post(
                f"/api/v1/reviews/{a3_id}/decision",
                headers=rev_hdr,
                json={"decision": "approved", "comments": "Post-evidence damaged claim approved"},
            )
            assert dec3.status_code == 200 and dec3.json()["workflow_status"] == "payment_succeeded"
            db.expire_all()
            assert get_refund_by_id(db, r3_id).refund_status == "executed"
    finally:
        _cleanup_entities(db, created_customers, created_orders, created_threads)


def test_acceptance_scenarios_4_5_inconclusive_policy_fraud_sentiment_and_isolation(db, tmp_path):
    """Scenarios 4 & 5: Agent failure isolation, inconclusive policy, fraud & angry sentiment."""
    persist_dir, col, provider = _setup_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []
    created_threads: list[str] = []

    class _CrashingFraudAgent(BaseRefundAgent):
        agent_name = "fraud_detection"

        def _execute(self, context: AgentContext) -> BaseAgentResult:
            raise RuntimeError("Simulated isolated agent runtime exception")

    try:
        cust = create_customer(
            db,
            CustomerCreate(
                name="Acceptance Customer 2",
                email=f"acc2.{uuid.uuid4().hex[:6]}@example.com",
            ),
        )
        created_customers.append(cust.customer_id)
        order_4, pay_4 = _seed_order(db, cust.customer_id, Decimal("75.00"), created_orders=created_orders)
        order_5, pay_5 = _seed_order(db, cust.customer_id, Decimal("450.00"), created_orders=created_orders)

        # Agent-level test: individual failure is isolated across parallel execution
        parallel_ctx = AgentContext(
            customer_id=cust.customer_id,
            order_id=order_4.order_id,
            transaction_id=pay_4.transaction_id,
            refund_amount=Decimal("75.00"),
            payment_amount=Decimal("75.00"),
            refund_reason="General return inquiry",
        )
        isolated_res = run_parallel_agent_analysis(
            parallel_ctx,
            fraud_agent=_CrashingFraudAgent(),
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            session_factory=SessionLocal,
        )
        assert set(isolated_res.agent_results.keys()) == set(AGENT_STATE_KEYS.keys())
        assert isolated_res.agent_results["fraud_detection"].status == "failed"
        assert isolated_res.aggregated_analysis.incomplete_analysis is True
        assert isolated_res.requires_human_review is True
        assert isolated_res.can_auto_approve is False
        assert isolated_res.can_execute_refund is False

        # Scenario 4: Inconclusive policy (high similarity threshold forces insufficient_evidence) -> manual review
        app_inc = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.99,
            checkpointer_backend="postgres",
            rate_limit_backend="postgres",
            authenticator=_build_auth(cust_a_id=cust.customer_id),
            reviewer_authorizer=lambda rid: rid == "acc_rev_alice",
            finance_authorizer=lambda fid: fid == "acc_fin_bob",
            ops_authorizer=lambda oid: oid == "acc_ops_admin",
            default_gateway=MockPaymentGateway(outcome="success"),
            default_email_provider=MockEmailNotificationProvider(outcome="success"),
        )
        with TestClient(app_inc) as client_inc:
            res4 = client_inc.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-cust-a"},
                json={
                    "order_id": order_4.order_id,
                    "transaction_id": pay_4.transaction_id,
                    "refund_amount": "75.00",
                    "refund_reason": "Specialized aerospace thermal shield return request",
                    "idempotency_key": f"acc-s4-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_packaging_evidence": True,
                        "days_since_delivery": 5,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert res4.status_code == 202
            body4 = res4.json()
            assert body4["workflow_status"] == "manual_review_required"
            assert body4["requires_human_review"] is True
            created_threads.append(body4["thread_id"])

            a4_id = get_approvals_by_refund_id(db, body4["refund_id"])[0].approval_id
            assert client_inc.post(f"/api/v1/reviews/{a4_id}/claim", headers={"Authorization": "Bearer tok-rev-ok"}).status_code == 200
            dec4 = client_inc.post(
                f"/api/v1/reviews/{a4_id}/decision",
                headers={"Authorization": "Bearer tok-rev-ok"},
                json={"decision": "approved", "comments": "Manual policy exception granted"},
            )
            assert dec4.status_code == 200 and dec4.json()["workflow_status"] == "payment_succeeded"

        # Scenario 5: High fraud indicators + angry chargeback sentiment + prior rejected claims
        # Prior rejected history triggers customer memory + fraud frequency without overriding policy/HITL
        prior_orders: list[int] = []
        for idx in range(3):
            po, pp = _seed_order(db, cust.customer_id, Decimal("40.00"), created_orders=created_orders)
            prior_orders.append(po.order_id)
            pr = create_refund(
                db,
                RefundRequestCreate(
                    order_id=po.order_id,
                    transaction_id=pp.transaction_id,
                    refund_amount=Decimal("40.00"),
                    refund_reason=f"Prior rejected claim {idx}",
                    idempotency_key=f"prior-rej-{idx}-{uuid.uuid4().hex[:6]}",
                ),
            )
            pr.refund_status = "rejected"
            db.commit()

        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            checkpointer_backend="postgres",
            rate_limit_backend="postgres",
            authenticator=_build_auth(cust_a_id=cust.customer_id),
            reviewer_authorizer=lambda rid: rid == "acc_rev_alice",
            finance_authorizer=lambda fid: fid == "acc_fin_bob",
            ops_authorizer=lambda oid: oid == "acc_ops_admin",
            default_gateway=MockPaymentGateway(outcome="success"),
            default_email_provider=MockEmailNotificationProvider(outcome="success"),
        )
        with TestClient(app) as client:
            res5 = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-cust-a"},
                json={
                    "order_id": order_5.order_id,
                    "transaction_id": pay_5.transaction_id,
                    "refund_amount": "450.00",
                    "refund_reason": "Damaged luxury watch clasp arrived cracked",
                    "idempotency_key": f"acc-s5-{uuid.uuid4().hex[:8]}",
                    "customer_message": "I am furious! Nobody responded and I will file a credit card chargeback today unless refunded!",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["stock image from different order serial mismatch"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": False,
                    },
                },
            )
            assert res5.status_code == 202
            body5 = res5.json()
            assert body5["workflow_status"] == "manual_review_required"
            assert body5["requires_human_review"] is True
            r5_id = body5["refund_id"]
            t5_id = body5["thread_id"]
            created_threads.append(t5_id)

            # Fraud & sentiment do not auto-reject or execute payment
            db.expire_all()
            assert get_refund_by_id(db, r5_id).refund_status == "pending_approval"
            assert get_payment_attempts_by_refund_id(db, r5_id) == []

            # Customer detail response must NOT leak fraud risk score, risk signals, or internal reviewer notes
            cust_detail = client.get(f"/api/v1/refunds/{r5_id}", headers={"Authorization": "Bearer tok-cust-a"})
            assert cust_detail.status_code == 200
            detail_txt = cust_detail.text.lower()
            assert "risk_score" not in detail_txt
            assert "fraud_risk" not in detail_txt
            assert "senior_fraud_review" not in detail_txt

            # Reviewer sees full risk context & rejects explicitly
            a5_id = get_approvals_by_refund_id(db, r5_id)[0].approval_id
            rev_detail = client.get(
                f"/api/v1/reviews/{a5_id}",
                headers={"Authorization": "Bearer tok-rev-ok"},
            )
            assert rev_detail.status_code == 200
            rev_ctx = rev_detail.json()["review_context"]
            assert rev_ctx["fraud_risk_level"] == "high"
            assert rev_ctx["sentiment"] == "angry"
            assert rev_ctx["urgency"] == "critical"
            assert rev_ctx["escalation_recommended"] is True

            assert client.post(f"/api/v1/reviews/{a5_id}/claim", headers={"Authorization": "Bearer tok-rev-ok"}).status_code == 200
            rej5 = client.post(
                f"/api/v1/reviews/{a5_id}/decision",
                headers={"Authorization": "Bearer tok-rev-ok"},
                json={"decision": "rejected", "comments": "Rejected due to mismatched serial photo"},
            )
            assert rej5.status_code == 200
            assert rej5.json()["workflow_status"] == "rejected"
            db.expire_all()
            assert get_refund_by_id(db, r5_id).refund_status == "rejected"
            assert get_payment_attempts_by_refund_id(db, r5_id) == []

            # Advisory customer memory check: never overrides policy or allows auto-approval
            mem = load_customer_memory_analytics(db, cust.customer_id)
            assert mem.customer_id == cust.customer_id
            assert mem.rejected_refund_count >= 1
    finally:
        _cleanup_entities(db, created_customers, created_orders, created_threads)


def test_acceptance_scenarios_6_7_duplicate_and_ineligible_policy_rejection(db, tmp_path):
    """Scenarios 6 & 7: Duplicate refund blocking, idempotency replay/conflict, ineligible policy exclusion."""
    persist_dir, col, provider = _setup_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []
    created_threads: list[str] = []

    try:
        cust = create_customer(
            db,
            CustomerCreate(
                name="Acceptance Customer 3",
                email=f"acc3.{uuid.uuid4().hex[:6]}@example.com",
            ),
        )
        created_customers.append(cust.customer_id)
        order_6, pay_6 = _seed_order(db, cust.customer_id, Decimal("50.00"), created_orders=created_orders)
        order_7, pay_7 = _seed_order(db, cust.customer_id, Decimal("30.00"), created_orders=created_orders)

        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            checkpointer_backend="postgres",
            rate_limit_backend="postgres",
            authenticator=_build_auth(cust_a_id=cust.customer_id),
            reviewer_authorizer=lambda rid: rid == "acc_rev_alice",
            finance_authorizer=lambda fid: fid == "acc_fin_bob",
            ops_authorizer=lambda oid: oid == "acc_ops_admin",
            default_gateway=MockPaymentGateway(outcome="success"),
            default_email_provider=MockEmailNotificationProvider(outcome="success"),
        )
        with TestClient(app) as client:
            hdr = {"Authorization": "Bearer tok-cust-a"}
            idem_6 = f"acc-s6-{uuid.uuid4().hex[:8]}"
            payload_6 = {
                "order_id": order_6.order_id,
                "transaction_id": pay_6.transaction_id,
                "refund_amount": "50.00",
                "refund_reason": "Unused unopened item return requested within 30 calendar days under general refund policy",
                "idempotency_key": idem_6,
                "submitted_evidence": {
                    "has_packaging_evidence": True,
                    "days_since_delivery": 8,
                    "evidence_matches_order": True,
                },
            }
            first_6 = client.post("/api/v1/refunds", headers=hdr, json=payload_6)
            assert first_6.status_code == 202
            created_threads.append(first_6.json()["thread_id"])

            # Idempotent replay (exact key + payload) -> 200, same refund_id
            replay_6 = client.post("/api/v1/refunds", headers=hdr, json=payload_6)
            assert replay_6.status_code == 200
            assert replay_6.json()["refund_id"] == first_6.json()["refund_id"]

            # Idempotency conflict (same key, modified amount) -> 409
            conflict_payload = dict(payload_6)
            conflict_payload["refund_amount"] = "25.00"
            conflict_6 = client.post("/api/v1/refunds", headers=hdr, json=conflict_payload)
            assert conflict_6.status_code == 409

            # Scenario 6: Duplicate refund request (new key, same active transaction) -> 409 DUPLICATE_BLOCKED
            dup_payload = dict(payload_6)
            dup_payload["idempotency_key"] = f"acc-s6-dup-{uuid.uuid4().hex[:8]}"
            dup_6 = client.post("/api/v1/refunds", headers=hdr, json=dup_payload)
            assert dup_6.status_code == 409
            assert len(get_refunds_by_order_id(db, order_6.order_id)) == 1

            # Scenario 7: Ineligible policy refund (gift card / final sale exclusion)
            res7 = client.post(
                "/api/v1/refunds",
                headers=hdr,
                json={
                    "order_id": order_7.order_id,
                    "transaction_id": pay_7.transaction_id,
                    "refund_amount": "30.00",
                    "refund_reason": "Gift card balance unwanted return",
                    "idempotency_key": f"acc-s7-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "item_category": "gift cards",
                        "is_final_sale": True,
                        "days_since_delivery": 5,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert res7.status_code == 200
            body7 = res7.json()
            assert body7["workflow_status"] == "rejected"
            assert body7["refund_status"] == "rejected"
            r7_id = body7["refund_id"]
            created_threads.append(body7["thread_id"])

            db.expire_all()
            assert get_payment_attempts_by_refund_id(db, r7_id) == []
            notifs7 = get_notifications_by_refund_id(db, r7_id)
            assert any(n.event_type == "REFUND_REJECTED" and n.delivery_status == "delivered" for n in notifs7)
    finally:
        _cleanup_entities(db, created_customers, created_orders, created_threads)


def test_acceptance_scenarios_8_9_10_11_payment_retries_reconciliation_and_escalation(db, tmp_path):
    """Scenarios 8, 9, 10, 11: Failure+retry success, 3x exhausted reconciliation, unknown outcome, escalation."""
    persist_dir, col, provider = _setup_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []
    created_threads: list[str] = []

    try:
        cust = create_customer(
            db,
            CustomerCreate(
                name="Acceptance Customer 4",
                email=f"acc4.{uuid.uuid4().hex[:6]}@example.com",
            ),
        )
        created_customers.append(cust.customer_id)
        order_8, pay_8 = _seed_order(db, cust.customer_id, Decimal("70.00"), created_orders=created_orders)
        order_9, pay_9 = _seed_order(db, cust.customer_id, Decimal("80.00"), created_orders=created_orders)
        order_10, pay_10 = _seed_order(db, cust.customer_id, Decimal("90.00"), created_orders=created_orders)
        order_11, pay_11 = _seed_order(db, cust.customer_id, Decimal("115.00"), created_orders=created_orders)

        def _make_resolver():
            def _resolve(req):
                if req.order_id == order_8.order_id:
                    if req.attempt_number == 1:
                        return PaymentGatewayResponse(
                            success=False,
                            provider_status="failed",
                            failure_reason="Transient processor decline",
                        )
                    return PaymentGatewayResponse(
                        success=True,
                        provider_status="succeeded",
                        gateway_reference=f"GW-S8-{req.refund_id}-{req.attempt_number}",
                    )
                if req.order_id == order_9.order_id:
                    return PaymentGatewayResponse(
                        success=False,
                        provider_status="failed",
                        failure_reason=f"Definite decline #{req.attempt_number}",
                    )
                return PaymentGatewayResponse(
                    success=False,
                    provider_status="unknown",
                    failure_reason="Gateway socket closed during settlement",
                )

            return MockPaymentGateway(outcome_resolver=_resolve)

        gateway = _make_resolver()
        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            checkpointer_backend="postgres",
            rate_limit_backend="postgres",
            authenticator=_build_auth(cust_a_id=cust.customer_id),
            reviewer_authorizer=lambda rid: rid == "acc_rev_alice",
            finance_authorizer=lambda fid: fid == "acc_fin_bob",
            ops_authorizer=lambda oid: oid == "acc_ops_admin",
            default_gateway=gateway,
            default_email_provider=MockEmailNotificationProvider(outcome="success"),
        )

        with TestClient(app) as client:
            cust_hdr = {"Authorization": "Bearer tok-cust-a"}
            rev_hdr = {"Authorization": "Bearer tok-rev-ok"}
            fin_hdr = {"Authorization": "Bearer tok-fin-ok"}

            def _submit_and_approve(order_obj, pay_obj, amount_str: str) -> tuple[int, dict]:
                sub = client.post(
                    "/api/v1/refunds",
                    headers=cust_hdr,
                    json={
                        "order_id": order_obj.order_id,
                        "transaction_id": pay_obj.transaction_id,
                        "refund_amount": amount_str,
                        "refund_reason": "Unused unopened item return requested within 30 calendar days under general refund policy",
                        "idempotency_key": f"acc-pay-{order_obj.order_id}-{uuid.uuid4().hex[:8]}",
                        "submitted_evidence": {
                            "has_packaging_evidence": True,
                            "days_since_delivery": 9,
                            "evidence_matches_order": True,
                        },
                    },
                )
                assert sub.status_code == 202
                r_id = sub.json()["refund_id"]
                created_threads.append(sub.json()["thread_id"])
                a_id = get_approvals_by_refund_id(db, r_id)[0].approval_id
                assert client.post(f"/api/v1/reviews/{a_id}/claim", headers=rev_hdr).status_code == 200
                dec = client.post(
                    f"/api/v1/reviews/{a_id}/decision",
                    headers=rev_hdr,
                    json={"decision": "approved", "comments": "Approved for payout check"},
                )
                assert dec.status_code == 200
                return r_id, dec.json()

            # Scenario 8: Definite failure Attempt 1 -> Retry Attempt 2 succeeds
            r8_id, dec8 = _submit_and_approve(order_8, pay_8, "70.00")
            assert dec8["workflow_status"] == "payment_succeeded"
            assert dec8["payment_attempts_count"] == 2
            attempts8 = get_payment_attempts_by_refund_id(db, r8_id)
            assert [a.attempt_status for a in attempts8] == ["failed", "succeeded"]

            # Scenario 9: Three failures -> capped at 3 -> manual reconciliation -> reject_reconciliation
            r9_id, dec9 = _submit_and_approve(order_9, pay_9, "80.00")
            assert dec9["workflow_status"] == "manual_reconciliation_required"
            assert dec9["payment_attempts_count"] == 3
            assert dec9["requires_manual_reconciliation"] is True
            attempts9 = get_payment_attempts_by_refund_id(db, r9_id)
            assert [a.attempt_status for a in attempts9] == ["failed", "failed", "failed"]

            # Fourth payment attempt is strictly blocked
            db.expire_all()
            retry_9 = process_refund_with_retry(
                db,
                refund_id=r9_id,
                gateway=MockPaymentGateway(outcome="success"),
                authorizer=lambda rid: rid == "acc_rev_alice",
            )
            assert retry_9.retry_status in {"exhausted", "manual_reconciliation_required", "blocked"}
            assert retry_9.next_attempt_number is None
            assert len(get_payment_attempts_by_refund_id(db, r9_id)) == 3

            cases9 = client.get("/api/v1/reconciliation/cases?reason=PAYMENT_ATTEMPTS_EXHAUSTED", headers=fin_hdr).json()["items"]
            c9_id = next(c["case_id"] for c in cases9 if c["refund_id"] == r9_id)
            assert client.post(f"/api/v1/reconciliation/cases/{c9_id}/assign", headers=fin_hdr).status_code == 200
            assert client.post(
                f"/api/v1/reconciliation/cases/{c9_id}/verify-outcome",
                headers=fin_hdr,
                json={"verified_outcome": "payment_failed", "note": "All 3 gateway declines confirmed"},
            ).status_code == 200
            res9 = client.post(
                f"/api/v1/reconciliation/cases/{c9_id}/resolve",
                headers=fin_hdr,
                json={"decision": "reject_reconciliation", "notes": "Closed after confirmed processor exhaustion"},
            )
            assert res9.status_code == 200
            assert res9.json()["reconciliation_status"] == "rejected"

            # Scenario 10: Unknown payment outcome -> NO retry -> cannot reject unresolved -> requires gateway_reference -> resolve completed
            r10_id, dec10 = _submit_and_approve(order_10, pay_10, "90.00")
            assert dec10["workflow_status"] == "manual_reconciliation_required"
            assert dec10["payment_attempts_count"] == 1
            attempts10 = get_payment_attempts_by_refund_id(db, r10_id)
            assert len(attempts10) == 1 and attempts10[0].attempt_status == "unknown"

            cases10 = client.get("/api/v1/reconciliation/cases?reason=UNKNOWN_PAYMENT_OUTCOME", headers=fin_hdr).json()["items"]
            c10_id = next(c["case_id"] for c in cases10 if c["refund_id"] == r10_id)

            # Cannot mark unknown outcome rejected or resolve succeeded without gateway_reference
            assert client.post(f"/api/v1/reconciliation/cases/{c10_id}/assign", headers=fin_hdr).status_code == 200
            assert (
                client.post(
                    f"/api/v1/reconciliation/cases/{c10_id}/resolve",
                    headers=fin_hdr,
                    json={"decision": "reject_reconciliation", "notes": "Attempt invalid rejection"},
                ).status_code
                == 409
            )
            assert (
                client.post(
                    f"/api/v1/reconciliation/cases/{c10_id}/resolve",
                    headers=fin_hdr,
                    json={"decision": "payment_succeeded", "notes": "Missing gateway reference"},
                ).status_code
                == 409
            )
            assert (
                client.post(
                    f"/api/v1/reconciliation/cases/{c10_id}/verify-outcome",
                    headers=fin_hdr,
                    json={
                        "verified_outcome": "payment_succeeded",
                        "gateway_reference": f"STL-CONF-{r10_id}",
                        "note": "Settlement verified on bank portal",
                    },
                ).status_code
                == 200
            )
            res10 = client.post(
                f"/api/v1/reconciliation/cases/{c10_id}/resolve",
                headers=fin_hdr,
                json={
                    "decision": "payment_succeeded",
                    "gateway_reference": f"STL-CONF-{r10_id}",
                    "notes": "Verified settlement complete",
                },
            )
            assert res10.status_code == 200
            assert res10.json()["reconciliation_status"] == "resolved"
            db.expire_all()
            assert get_refund_by_id(db, r10_id).refund_status == "completed"

            # Direct payment execution on a reconciled/completed refund must stay blocked
            db.expire_all()
            blocked_reexec = execute_refund_payment(
                db,
                refund_id=r10_id,
                gateway=MockPaymentGateway(outcome="success"),
                authorizer=lambda rid: rid == "acc_rev_alice",
            )
            assert blocked_reexec.execution_status in {"blocked", "already_executed"}
            assert len(get_payment_attempts_by_refund_id(db, r10_id)) == 1

            # Scenario 11: Finance escalation + service re-entry continuation + closure protection
            r11_id, dec11 = _submit_and_approve(order_11, pay_11, "115.00")
            assert dec11["workflow_status"] == "manual_reconciliation_required"
            cases11 = client.get("/api/v1/reconciliation/cases", headers=fin_hdr).json()["items"]
            c11_id = next(c["case_id"] for c in cases11 if c["refund_id"] == r11_id)

            assert client.post(f"/api/v1/reconciliation/cases/{c11_id}/assign", headers=fin_hdr).status_code == 200
            assert (
                client.post(
                    f"/api/v1/reconciliation/cases/{c11_id}/notes",
                    headers=fin_hdr,
                    json={"note": "Waiting on processor settlement batch report"},
                ).status_code
                == 200
            )
            esc11 = client.post(
                f"/api/v1/reconciliation/cases/{c11_id}/escalate",
                headers=fin_hdr,
                json={"escalation_reason": "Gateway timeout requires Tier-2 finance settlement check"},
            )
            assert esc11.status_code == 200
            assert esc11.json()["reconciliation_status"] == "escalated"

            # While workflow checkpoint remains interrupted, post-escalate note uses workflow_resume
            resumed_note = client.post(
                f"/api/v1/reconciliation/cases/{c11_id}/notes",
                headers=fin_hdr,
                json={"note": "Awaiting gateway settlement confirmation"},
            )
            assert resumed_note.status_code == 200
            assert resumed_note.json()["execution_mode"] == "workflow_resume"

            # Ending graph on unknown_escalate leaves DB case escalated for service re-entry
            unk_esc11 = client.post(
                f"/api/v1/reconciliation/cases/{c11_id}/resolve",
                headers=fin_hdr,
                json={"decision": "unknown_escalate", "notes": "Waiting on external bank batch"},
            )
            assert unk_esc11.status_code == 200
            assert unk_esc11.json()["reconciliation_status"] == "escalated"
            assert unk_esc11.json()["interrupted"] is False

            # Service re-entry continues post-escalation safely without duplicate RefundRequest
            reentry_note = client.post(
                f"/api/v1/reconciliation/cases/{c11_id}/notes",
                headers=fin_hdr,
                json={"note": "Tier-2 finance obtained gateway settlement confirmation"},
            )
            assert reentry_note.status_code == 200
            assert reentry_note.json()["execution_mode"] == "service_reentry"

            assert (
                client.post(
                    f"/api/v1/reconciliation/cases/{c11_id}/verify-outcome",
                    headers=fin_hdr,
                    json={
                        "verified_outcome": "payment_succeeded",
                        "gateway_reference": f"TIER2-STL-{r11_id}",
                        "note": "Confirmed settled",
                    },
                ).status_code
                == 200
            )
            fin_res11 = client.post(
                f"/api/v1/reconciliation/cases/{c11_id}/resolve",
                headers=fin_hdr,
                json={
                    "decision": "payment_succeeded",
                    "gateway_reference": f"TIER2-STL-{r11_id}",
                    "notes": "Escalated case resolved cleanly",
                },
            )
            assert fin_res11.status_code == 200
            assert fin_res11.json()["reconciliation_status"] == "resolved"
            # Further mutations on resolved case fail 409
            assert (
                client.post(
                    f"/api/v1/reconciliation/cases/{c11_id}/notes",
                    headers=fin_hdr,
                    json={"note": "Should be rejected"},
                ).status_code
                == 409
            )
            hist11 = get_reconciliation_case_history(db, refund_id=r11_id)
            assert any(e.event_type == EVENT_FINANCE_ESCALATION_INITIATED for e in hist11.audit_events)
    finally:
        _cleanup_entities(db, created_customers, created_orders, created_threads)


def test_acceptance_scenarios_12_13_restart_recovery_approval_and_evidence(db, tmp_path):
    """Scenarios 12 & 13: Application restarts during human approval and during evidence collection."""
    persist_dir, col, provider = _setup_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []
    created_threads: list[str] = []

    def _new_app(cust_id: int):
        return create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            checkpointer_backend="postgres",
            rate_limit_backend="postgres",
            authenticator=_build_auth(cust_a_id=cust_id),
            reviewer_authorizer=lambda rid: rid == "acc_rev_alice",
            finance_authorizer=lambda fid: fid == "acc_fin_bob",
            ops_authorizer=lambda oid: oid == "acc_ops_admin",
            default_gateway=MockPaymentGateway(outcome="success"),
            default_email_provider=MockEmailNotificationProvider(outcome="success"),
        )

    try:
        cust = create_customer(
            db,
            CustomerCreate(
                name="Acceptance Customer 5",
                email=f"acc5.{uuid.uuid4().hex[:6]}@example.com",
            ),
        )
        created_customers.append(cust.customer_id)
        order_12, pay_12 = _seed_order(db, cust.customer_id, Decimal("130.00"), created_orders=created_orders)
        order_13, pay_13 = _seed_order(db, cust.customer_id, Decimal("145.00"), created_orders=created_orders)

        # Boot #1: Pause Scenario 12 at HITL and Scenario 13 at evidence collection
        with TestClient(_new_app(cust.customer_id)) as client_1:
            hdr_c = {"Authorization": "Bearer tok-cust-a"}
            sub_12 = client_1.post(
                "/api/v1/refunds",
                headers=hdr_c,
                json={
                    "order_id": order_12.order_id,
                    "transaction_id": pay_12.transaction_id,
                    "refund_amount": "130.00",
                    "refund_reason": "Unused unopened item return requested within 30 calendar days under general refund policy",
                    "idempotency_key": f"acc-s12-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_packaging_evidence": True,
                        "days_since_delivery": 6,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert sub_12.status_code == 202
            assert sub_12.json()["workflow_status"] in {"awaiting_human_approval", "manual_review_required"}
            assert sub_12.json()["refund_status"] == "pending_approval"
            r12_id = sub_12.json()["refund_id"]
            t12_id = sub_12.json()["thread_id"]
            created_threads.append(t12_id)

            sub_13 = client_1.post(
                "/api/v1/refunds",
                headers=hdr_c,
                json={
                    "order_id": order_13.order_id,
                    "transaction_id": pay_13.transaction_id,
                    "refund_amount": "145.00",
                    "refund_reason": "Damaged espresso pitcher cracked on delivery",
                    "idempotency_key": f"acc-s13-{uuid.uuid4().hex[:8]}",
                },
            )
            assert sub_13.status_code == 202 and sub_13.json()["workflow_status"] == "awaiting_customer_evidence"
            r13_id = sub_13.json()["refund_id"]
            t13_id = sub_13.json()["thread_id"]
            created_threads.append(t13_id)

        # Boot #2 (fresh app + fresh PostgresSaver pool): Resume both workflows cleanly!
        with TestClient(_new_app(cust.customer_id)) as client_2:
            hdr_c = {"Authorization": "Bearer tok-cust-a"}
            hdr_r = {"Authorization": "Bearer tok-rev-ok"}

            # Scenario 12 resume after restart
            a12_id = get_approvals_by_refund_id(db, r12_id)[0].approval_id
            assert client_2.post(f"/api/v1/reviews/{a12_id}/claim", headers=hdr_r).status_code == 200
            dec12 = client_2.post(
                f"/api/v1/reviews/{a12_id}/decision",
                headers=hdr_r,
                json={"decision": "approved", "comments": "Approved cleanly after restart"},
            )
            assert dec12.status_code == 200
            assert dec12.json()["thread_id"] == t12_id
            assert dec12.json()["workflow_status"] == "payment_succeeded"
            assert dec12.json()["payment_attempts_count"] == 1

            # Scenario 13 resume evidence -> review -> approval after restart
            ev13 = client_2.post(
                f"/api/v1/refunds/{r13_id}/evidence",
                headers=hdr_c,
                json={
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["damaged espresso pitcher cracked inside box"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 3,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    }
                },
            )
            assert ev13.status_code == 202
            assert ev13.json()["thread_id"] == t13_id
            assert ev13.json()["workflow_status"] in {"awaiting_human_approval", "manual_review_required"}
            assert ev13.json()["refund_status"] == "pending_approval"
            assert len(get_refunds_by_order_id(db, order_13.order_id)) == 1

            a13_id = get_approvals_by_refund_id(db, r13_id)[0].approval_id
            assert client_2.post(f"/api/v1/reviews/{a13_id}/claim", headers=hdr_r).status_code == 200
            dec13 = client_2.post(
                f"/api/v1/reviews/{a13_id}/decision",
                headers=hdr_r,
                json={"decision": "approved", "comments": "Post-restart evidence approved"},
            )
            assert dec13.status_code == 200 and dec13.json()["workflow_status"] == "payment_succeeded"

        # Boot #3: Replay or second execution on already succeeded refund cannot re-pay
        with TestClient(_new_app(cust.customer_id)) as client_3:
            replay12 = client_3.post(
                f"/api/v1/reviews/{a12_id}/decision",
                headers={"Authorization": "Bearer tok-rev-ok"},
                json={"decision": "approved", "comments": "Approved cleanly after restart"},
            )
            assert replay12.status_code == 200
            assert replay12.json()["idempotent_replay"] is True
            assert len(get_payment_attempts_by_refund_id(db, r12_id)) == 1
    finally:
        _cleanup_entities(db, created_customers, created_orders, created_threads)


def test_acceptance_scenarios_14_15_rbac_unauthorized_ui_client_and_notifications(db, tmp_path):
    """Scenarios 14 & 15: Unauthorized reviewer/customer blocks, notification isolation, UI client & RBAC."""
    persist_dir, col, provider = _setup_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []
    created_threads: list[str] = []

    try:
        cust_a = create_customer(
            db,
            CustomerCreate(name="Accept Cust A", email=f"acca.{uuid.uuid4().hex[:6]}@example.com"),
        )
        cust_b = create_customer(
            db,
            CustomerCreate(name="Accept Cust B", email=f"accb.{uuid.uuid4().hex[:6]}@example.com"),
        )
        created_customers.extend([cust_a.customer_id, cust_b.customer_id])
        order_a, pay_a = _seed_order(db, cust_a.customer_id, Decimal("55.00"), created_orders=created_orders)
        order_ui, pay_ui = _seed_order(db, cust_a.customer_id, Decimal("65.00"), created_orders=created_orders)

        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            checkpointer_backend="postgres",
            rate_limit_backend="postgres",
            authenticator=_build_auth(cust_a_id=cust_a.customer_id, cust_b_id=cust_b.customer_id),
            reviewer_authorizer=lambda rid: rid == "acc_rev_alice",
            finance_authorizer=lambda fid: fid == "acc_fin_bob",
            ops_authorizer=lambda oid: oid == "acc_ops_admin",
            metrics_token="accept-metrics-tok",
            default_gateway=MockPaymentGateway(outcome="success"),
            default_email_provider=MockEmailNotificationProvider(outcome="success"),
        )

        with TestClient(app) as client:
            hdr_a = {"Authorization": "Bearer tok-cust-a"}
            hdr_b = {"Authorization": "Bearer tok-cust-b"}
            hdr_rev_ok = {"Authorization": "Bearer tok-rev-ok"}
            hdr_rev_bad = {"Authorization": "Bearer tok-rev-bad"}
            hdr_fin = {"Authorization": "Bearer tok-fin-ok"}
            hdr_ops = {"Authorization": "Bearer tok-ops-ok"}

            sub_a = client.post(
                "/api/v1/refunds",
                headers=hdr_a,
                json={
                    "order_id": order_a.order_id,
                    "transaction_id": pay_a.transaction_id,
                    "refund_amount": "55.00",
                    "refund_reason": "Unused unopened item return requested within 30 calendar days under general refund policy",
                    "idempotency_key": f"acc-s14-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_packaging_evidence": True,
                        "days_since_delivery": 4,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert sub_a.status_code == 202
            ra_id = sub_a.json()["refund_id"]
            ta_id = sub_a.json()["thread_id"]
            created_threads.append(ta_id)
            aa_id = get_approvals_by_refund_id(db, ra_id)[0].approval_id

            # Scenario 14: Unauthorized reviewer & HITL invariants
            assert client.get("/api/v1/reviews", headers=hdr_rev_bad).status_code == 403
            assert client.post(f"/api/v1/reviews/{aa_id}/claim", headers=hdr_rev_bad).status_code == 403
            assert (
                client.post(
                    f"/api/v1/reviews/{aa_id}/decision",
                    headers=hdr_rev_bad,
                    json={"decision": "approved", "comments": "Rogue approval"},
                ).status_code
                == 403
            )
            # Audit log records failed approval authorization
            assert any(
                a.event_type == EVENT_APPROVAL_AUTHORIZATION_FAILED
                for a in get_audit_logs_by_refund_id(db, ra_id)
            )
            # Finance / customer / admin cannot claim or approve human review
            assert client.post(f"/api/v1/reviews/{aa_id}/claim", headers=hdr_fin).status_code == 403
            assert client.post(f"/api/v1/reviews/{aa_id}/decision", headers=hdr_fin, json={"decision": "approved"}).status_code == 403
            assert client.post(f"/api/v1/reviews/{aa_id}/decision", headers=hdr_a, json={"decision": "approved"}).status_code == 403
            assert client.post(f"/api/v1/reviews/{aa_id}/decision", headers=hdr_ops, json={"decision": "approved"}).status_code == 403

            # Must claim before deciding (409 APPROVAL_NOT_CLAIMED)
            unclaimed_dec = client.post(
                f"/api/v1/reviews/{aa_id}/decision",
                headers=hdr_rev_ok,
                json={"decision": "approved"},
            )
            assert unclaimed_dec.status_code == 409
            assert get_payment_attempts_by_refund_id(db, ra_id) == []

            # AI agent cannot resume HITL directly
            with pytest.raises(PermissionError):
                resume_human_review(
                    app.state.workflow,
                    thread_id=ta_id,
                    decision="approved",
                    trusted_reviewer_id="ai_agent",
                    authorizer=lambda rid: True,
                )

            # Scenario 15: Customer B cross-customer access & conflicting role / unauthenticated access
            assert client.get(f"/api/v1/refunds/{ra_id}/status", headers=hdr_b).status_code == 403
            assert client.get(f"/api/v1/refunds/{ra_id}", headers=hdr_b).status_code == 403
            assert (
                client.post(
                    f"/api/v1/refunds/{ra_id}/evidence",
                    headers=hdr_b,
                    json={"submitted_evidence": {"has_packaging_evidence": True}},
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/refunds",
                    headers=hdr_b,
                    json={
                        "order_id": order_a.order_id,
                        "transaction_id": pay_a.transaction_id,
                        "refund_amount": "55.00",
                        "refund_reason": "Cross customer order attempt",
                    },
                ).status_code
                == 403
            )
            assert client.get("/api/v1/refunds/1/status").status_code == 401
            assert client.get("/api/v1/refunds/1/status", headers={"Authorization": "Bearer invalid-tok"}).status_code == 401
            assert client.get("/api/v1/ops/summary", headers={"Authorization": "Bearer tok-ops-conflict"}).status_code == 403
            assert client.get("/api/v1/ops/summary", headers=hdr_a).status_code == 403
            assert client.get("/api/v1/ops/summary", headers=hdr_rev_ok).status_code == 403
            assert client.get("/api/v1/ops/summary", headers=hdr_fin).status_code == 403

            ops_ok = client.get("/api/v1/ops/summary", headers=hdr_ops)
            assert ops_ok.status_code == 200
            ops_json = ops_ok.json()
            assert "refund_status_counts" in ops_json
            assert "email" not in ops_ok.text.lower()

            # Notification idempotency & failure isolation without leaking secrets or internal notes
            r_notif_fail = send_refund_notification(
                db,
                refund_id=ra_id,
                event_type="REFUND_PENDING_APPROVAL",
                provider=MockEmailNotificationProvider(outcome="failure"),
            )
            assert r_notif_fail.delivery_status == "failed"
            r_notif_exc = send_refund_notification(
                db,
                refund_id=ra_id,
                event_type="PAYMENT_RETRY_AVAILABLE",
                provider=MockEmailNotificationProvider(outcome="exception"),
            )
            assert r_notif_exc.delivery_status == "unknown"
            assert not send_refund_notification(
                db,
                refund_id=ra_id,
                event_type="REFUND_REQUEST_RECEIVED",
                provider=MockEmailNotificationProvider(outcome="success"),
            ).is_duplicate
            dup_notif = send_refund_notification(
                db,
                refund_id=ra_id,
                event_type="REFUND_REQUEST_RECEIVED",
                provider=MockEmailNotificationProvider(outcome="success"),
            )
            assert dup_notif.is_duplicate is True

            # Streamlit UI client + auth + page validation E2E against real FastAPI endpoints
            ui_client = ViraAPIClient(
                base_url="http://testserver",
                transport=_FastAPITestClientTransport(client),
            )
            sess_cust: dict = {}
            init_auth_state(sess_cust)
            ident_c = login_with_token(api_client=ui_client, token="tok-cust-a", session_state=sess_cust)
            assert ident_c["role"] == "customer"
            assert get_allowed_pages_for_role(ident_c["role"]) == ("customer_portal",)
            assert has_page_access(ident_c["role"], "reviewer_dashboard") is False

            # Customer submits refund through UI helpers + ViraAPIClient
            form_payload = validate_refund_submission_inputs(
                order_id=order_ui.order_id,
                transaction_id=pay_ui.transaction_id,
                refund_amount_raw="65.00",
                refund_reason="Unused unopened item return requested within 30 calendar days under general refund policy",
                customer_message="Submitted via Streamlit UI client acceptance test",
                idempotency_key=f"acc-ui-{uuid.uuid4().hex[:8]}",
            )
            form_payload["submitted_evidence"] = {
                "has_packaging_evidence": True,
                "days_since_delivery": 5,
                "evidence_matches_order": True,
            }
            ui_cust = ui_client.with_token("tok-cust-a")
            ui_sub = ui_cust.submit_refund(form_payload)
            assert ui_sub["workflow_status"] == "awaiting_human_approval"
            rui_id = ui_sub["refund_id"]
            created_threads.append(ui_sub["thread_id"])

            # Reviewer logs into UI auth, lists, claims, decides through ViraAPIClient
            sess_rev: dict = {}
            init_auth_state(sess_rev)
            ident_r = login_with_token(api_client=ui_client, token="tok-rev-ok", session_state=sess_rev)
            assert get_allowed_pages_for_role(ident_r["role"]) == ("reviewer_dashboard",)
            ui_rev = ui_client.with_token("tok-rev-ok")
            q_items = ui_rev.list_reviews(queue_scope="accessible")["items"]
            target_item = next(it for it in q_items if it["refund_id"] == rui_id)
            assert can_claim_review(target_item) is True
            assert can_decide_review(target_item) is False

            ui_rev.claim_review(target_item["approval_id"])
            claimed_detail = ui_rev.get_review_detail(target_item["approval_id"])
            assert can_decide_review(claimed_detail) is True
            dec_payload = validate_review_decision_inputs(
                decision="approved", comments="UI acceptance approved", confirmed=True
            )
            dec_ui = ui_rev.submit_review_decision(target_item["approval_id"], **dec_payload)
            assert dec_ui["workflow_status"] == "payment_succeeded"

            # Verify status via Customer UI client + test UI validation helpers
            st_ui = ui_cust.get_refund_status(rui_id)
            assert st_ui["refund_status"] == "executed"
            files_ok, files_err = validate_evidence_files(
                [{"name": "photo.png", "size": 256}] if False else [type("F", (), {"name": "photo.png", "size": 256})()],
                max_file_bytes=5 * 1024 * 1024,
                allowed_extensions=(".png", ".jpg", ".jpeg", ".pdf"),
            )
            assert len(files_ok) == 1 and files_err == []
            assert build_evidence_payload(
                validated_files=files_ok,
                has_packaging_evidence=True,
                days_since_delivery=3,
                days_since_issue_reported=1,
                delivery_notes="Outer box intact",
                customer_message="Evidence ready",
            )["submitted_evidence"]["has_photos"] is True
            assert validate_reconciliation_note("Checked settlement report") == "Checked settlement report"
            assert validate_reconciliation_escalation("Escalate Tier-2") == "Escalate Tier-2"
            assert validate_reconciliation_verification(
                verified_outcome="payment_succeeded", gateway_reference="REF-1", note="ok"
            )["gateway_reference"] == "REF-1"
            assert validate_reconciliation_resolution(
                decision="payment_succeeded", gateway_reference="REF-1", notes="ok", confirmed=True
            )["decision"] == "payment_succeeded"

            logout(sess_cust)
            logout(sess_rev)
    finally:
        _cleanup_entities(db, created_customers, created_orders, created_threads)


def test_acceptance_scenarios_15_to_20_finance_auth_and_outages(db, tmp_path):
    """Scenarios 15, 17, 18, 19, 20: Finance auth isolation, provider outage, notification failure, DB/Chroma outage."""
    persist_dir, col, provider = _setup_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []
    created_threads: list[str] = []

    try:
        cust = create_customer(
            db,
            CustomerCreate(name="Outage Test Customer", email=f"outage.{uuid.uuid4().hex[:6]}@example.com"),
        )
        created_customers.append(cust.customer_id)
        order_gw, pay_gw = _seed_order(
            db,
            cust.customer_id,
            Decimal("85.00"),
            created_orders=created_orders,
            currency="INR",
        )

        auth = DevTokenAuthenticator(
            {
                "tok-cust": AuthenticatedCaller(caller_id=f"cust-{cust.customer_id}", role="customer", customer_id=cust.customer_id),
                "tok-rev": AuthenticatedCaller(caller_id="acc_rev_alice", role="human_reviewer", reviewer_id="acc_rev_alice"),
                "tok-fin-bad": AuthenticatedCaller(caller_id="rogue_fin", role="finance_reviewer", reviewer_id="rogue_fin"),
                "tok-ops": AuthenticatedCaller(caller_id="acc_ops_admin", role="admin"),
                "tok-fin-ok": AuthenticatedCaller(caller_id="acc_fin_bob", role="finance_reviewer", reviewer_id="acc_fin_bob"),
            }
        )

        # Configure HTTP payment gateway returning 503 outage & failing notification provider
        from src.services.payment_gateway import HTTPPaymentGateway, PaymentGatewayConfig

        outage_gw = HTTPPaymentGateway(
            PaymentGatewayConfig(
                base_url="https://payments.example.com/v1",
                api_key="gw_stage_test_key_123",
            ),
            transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="upstream down")),
        )
        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            checkpointer_backend="postgres",
            rate_limit_backend="postgres",
            authenticator=auth,
            reviewer_authorizer=lambda rid: rid == "acc_rev_alice",
            finance_authorizer=lambda fid: fid == "acc_fin_bob",
            ops_authorizer=lambda oid: oid == "acc_ops_admin",
            default_gateway=outage_gw,
            default_email_provider=MockEmailNotificationProvider(outcome="exception"),
        )

        with TestClient(app) as client:
            sub = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-cust"},
                json={
                    "order_id": order_gw.order_id,
                    "transaction_id": pay_gw.transaction_id,
                    "refund_amount": "85.00",
                    "refund_reason": "Unused unopened item return requested within 30 calendar days under general refund policy",
                    "idempotency_key": f"acc-s17-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_packaging_evidence": True,
                        "days_since_delivery": 5,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert sub.status_code == 202
            rid = sub.json()["refund_id"]
            created_threads.append(sub.json()["thread_id"])
            aid = get_approvals_by_refund_id(db, rid)[0].approval_id

            assert client.post(f"/api/v1/reviews/{aid}/claim", headers={"Authorization": "Bearer tok-rev"}).status_code == 200
            dec = client.post(
                f"/api/v1/reviews/{aid}/decision",
                headers={"Authorization": "Bearer tok-rev"},
                json={"decision": "approved", "comments": "Approve before provider outage"},
            )
            assert dec.status_code == 200
            dec_body = dec.json()
            # Scenario 17 & 18: Gateway 503 outage routes cleanly to manual reconciliation with max 1 attempt (never auto-retried),
            # and email exception does not corrupt financial/workflow state
            assert dec_body["requires_manual_reconciliation"] is True
            attempts = get_payment_attempts_by_refund_id(db, rid)
            assert len(attempts) == 1
            assert attempts[0].attempt_status == "unknown"
            notifs = get_notifications_by_refund_id(db, rid)
            assert any(n.delivery_status == "unknown" for n in notifs)

            # Scenario 15: Unauthorized finance access blocked (customer, human_reviewer, ops, unallowlisted finance)
            fin_cases = client.get("/api/v1/reconciliation/cases", headers={"Authorization": "Bearer tok-fin-ok"})
            assert fin_cases.status_code == 200
            case_id = next(c["case_id"] for c in fin_cases.json()["items"] if c["refund_id"] == rid)

            for bad_hdr in (
                {"Authorization": "Bearer tok-cust"},
                {"Authorization": "Bearer tok-rev"},
                {"Authorization": "Bearer tok-ops"},
                {"Authorization": "Bearer tok-fin-bad"},
            ):
                assert client.get("/api/v1/reconciliation/cases", headers=bad_hdr).status_code == 403
                assert (
                    client.post(
                        f"/api/v1/reconciliation/cases/{case_id}/assign",
                        headers=bad_hdr,
                    ).status_code
                    == 403
                )

        # Scenario 19 & 20: DB outage & ChromaDB outage readiness probes return 503 safely
        app_db_outage = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            checkpointer_backend="postgres",
            authenticator=auth,
            db_health_check_fn=lambda _db=None: False,
            chroma_health_check_fn=lambda: (True, 31),
        )
        with TestClient(app_db_outage) as c_db:
            r_db = c_db.get("/health/ready")
            assert r_db.status_code == 503
            assert r_db.json()["db_ok"] is False

        app_chroma_outage = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            checkpointer_backend="postgres",
            authenticator=auth,
            chroma_health_check_fn=lambda: (False, 0),
        )
        with TestClient(app_chroma_outage) as c_ch:
            r_ch = c_ch.get("/health/ready")
            assert r_ch.status_code == 503
            assert r_ch.json()["chroma_ok"] is False
    finally:
        _cleanup_entities(db, created_customers, created_orders, created_threads)
