from decimal import Decimal
import uuid

from fastapi.testclient import TestClient
import pytest

from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator
from src.database.connection import SessionLocal
from src.database.crud.approval import create_approval, get_approvals_by_refund_id
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
from src.database.crud.refund import create_refund, get_refund_by_id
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
)
from src.rag import (
    DEFAULT_POLICIES_DIR,
    MockEmbeddingProvider,
    chunk_policy_documents,
    index_policy_chunks,
    load_policy_documents,
)
from src.schemas.approval import HumanApprovalCreate
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.schemas.refund import RefundRequestCreate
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
    persist_dir = str(tmp_path / f"chroma_m2_api_{uuid.uuid4().hex[:8]}")
    collection_name = f"m2_api_policies_{uuid.uuid4().hex[:8]}"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks,
        embedding_provider=provider,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    return persist_dir, collection_name, provider


def test_api_review_queue_claim_decision_and_payment_e2e_integration(db, tmp_path):
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db,
            CustomerCreate(name="API M2 Cust", email=f"m2.cust.{uuid.uuid4().hex[:6]}@example.com"),
        )
        created_customers.append(cust.customer_id)

        order_1 = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("100.00"))
        )
        order_bob = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("50.00"))
        )
        created_orders.extend([order_1.order_id, order_bob.order_id])

        pay_1 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_1.order_id,
                payment_amount=Decimal("100.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        pay_bob = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_bob.order_id,
                payment_amount=Decimal("50.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        # Pre-seed an approval explicitly assigned to bob_reviewer to verify reviewer isolation
        bob_refund = create_refund(
            db,
            RefundRequestCreate(
                order_id=order_bob.order_id,
                transaction_id=pay_bob.transaction_id,
                refund_amount=Decimal("50.00"),
                refund_reason="Assigned to Bob",
            ),
        )
        bob_approval = create_approval(
            db,
            HumanApprovalCreate(
                refund_id=bob_refund.refund_id,
                reviewer_id="bob_reviewer",
                decision="pending",
            ),
        )

        auth = DevTokenAuthenticator(
            {
                "tok-cust": AuthenticatedCaller(
                    caller_id="cust-1", role="customer", customer_id=cust.customer_id, is_dev_auth=True
                ),
                "tok-alice": AuthenticatedCaller(
                    caller_id="rev-alice", role="human_reviewer", reviewer_id="alice_reviewer", is_dev_auth=True
                ),
                "tok-bob": AuthenticatedCaller(
                    caller_id="rev-bob", role="human_reviewer", reviewer_id="bob_reviewer", is_dev_auth=True
                ),
                "tok-rogue": AuthenticatedCaller(
                    caller_id="rev-rogue", role="human_reviewer", reviewer_id="rogue_reviewer", is_dev_auth=True
                ),
                "tok-ai": AuthenticatedCaller(
                    caller_id="rev-ai", role="human_reviewer", reviewer_id="ai_reviewer", is_dev_auth=True
                ),
            }
        )
        gw = MockPaymentGateway("success")
        email_provider = MockEmailNotificationProvider("success")

        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            authenticator=auth,
            reviewer_authorizer=lambda r: r in {"alice_reviewer", "bob_reviewer"},
            default_gateway=gw,
            default_email_provider=email_provider,
        )

        with TestClient(app) as client:
            # 1. Customer submits refund -> queued for HITL approval
            r_sub = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-cust"},
                json={
                    "order_id": order_1.order_id,
                    "transaction_id": pay_1.transaction_id,
                    "refund_amount": "100.00",
                    "refund_reason": "Damaged ceramic lamp arrived cracked inside crushed box",
                    "customer_message": "Thank you for checking this damaged lamp.",
                    "idempotency_key": f"m2-hitl-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["cracked ceramic lamp inside crushed box"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert r_sub.status_code == 202
            refund_id = r_sub.json()["refund_id"]
            original_tid = r_sub.json()["thread_id"]
            approvals = get_approvals_by_refund_id(db, refund_id)
            assert len(approvals) == 1
            approval_id = approvals[0].approval_id
            assert approvals[0].reviewer_id == "human_review_queue"
            assert get_payment_attempts_by_refund_id(db, refund_id) == []

            # 2. Customers, AI actors, and unauthorized reviewers blocked with 403
            assert client.get("/api/v1/reviews", headers={"Authorization": "Bearer tok-cust"}).status_code == 403
            assert client.get("/api/v1/reviews", headers={"Authorization": "Bearer tok-ai"}).status_code == 403
            assert client.get("/api/v1/reviews", headers={"Authorization": "Bearer tok-rogue"}).status_code == 403
            assert (
                client.post(
                    f"/api/v1/reviews/{approval_id}/claim",
                    headers={"Authorization": "Bearer tok-rogue"},
                ).status_code
                == 403
            )

            # 3. Alice lists reviews -> sees her accessible queue item, never Bob's restricted approval
            r_list = client.get(
                "/api/v1/reviews?queue_scope=unassigned_queue&status=pending",
                headers={"Authorization": "Bearer tok-alice"},
            )
            assert r_list.status_code == 200
            returned_ids = {item["approval_id"] for item in r_list.json()["items"]}
            assert approval_id in returned_ids
            assert bob_approval.approval_id not in returned_ids
            assert (
                client.get(
                    f"/api/v1/reviews/{bob_approval.approval_id}",
                    headers={"Authorization": "Bearer tok-alice"},
                ).status_code
                == 403
            )

            r_detail = client.get(
                f"/api/v1/reviews/{approval_id}",
                headers={"Authorization": "Bearer tok-alice"},
            )
            assert r_detail.status_code == 200
            assert r_detail.json()["can_auto_approve"] is False
            assert r_detail.json()["can_execute_refund"] is False
            assert r_detail.json()["review_context"] is not None

            # 4. Submitting decision before claim fails with 409 without touching payment
            r_no_claim = client.post(
                f"/api/v1/reviews/{approval_id}/decision",
                headers={"Authorization": "Bearer tok-alice"},
                json={"decision": "approved"},
            )
            assert r_no_claim.status_code == 409
            assert r_no_claim.json()["error_code"] == "APPROVAL_NOT_CLAIMED"
            assert get_payment_attempts_by_refund_id(db, refund_id) == []

            # 5. Claim queued approval by Alice -> Bob cannot decide it
            r_claim = client.post(
                f"/api/v1/reviews/{approval_id}/claim",
                headers={"Authorization": "Bearer tok-alice"},
            )
            assert r_claim.status_code == 200
            assert r_claim.json()["reviewer_id"] == "alice_reviewer"

            assert (
                client.post(
                    f"/api/v1/reviews/{approval_id}/decision",
                    headers={"Authorization": "Bearer tok-bob"},
                    json={"decision": "approved"},
                ).status_code
                == 403
            )

            # 6. Missing checkpoint fails safely with 409 without recording decision or payment
            app.state.thread_store.remove_thread_mapping(refund_id)
            r_missing_cp = client.post(
                f"/api/v1/reviews/{approval_id}/decision",
                headers={"Authorization": "Bearer tok-alice"},
                json={"decision": "approved"},
            )
            assert r_missing_cp.status_code == 409
            assert r_missing_cp.json()["error_code"] == "CHECKPOINT_UNAVAILABLE"
            assert get_payment_attempts_by_refund_id(db, refund_id) == []

            # Restore original thread mapping and submit authorized decision -> resumes & executes payment
            app.state.thread_store.register_refund_thread(refund_id, original_tid)
            r_dec = client.post(
                f"/api/v1/reviews/{approval_id}/decision",
                headers={"Authorization": "Bearer tok-alice"},
                json={"decision": "approved", "comments": "Verified broken lamp photo"},
            )
            assert r_dec.status_code == 200
            dec_body = r_dec.json()
            assert dec_body["thread_id"] == original_tid
            assert dec_body["approval_verified"] is True
            assert dec_body["payment_attempts_count"] == 1
            assert dec_body["refund_status"] == "executed"
            assert dec_body["can_auto_approve"] is False
            assert dec_body["can_execute_refund"] is False
            assert len(gw.invocations) == 1
            assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 1

            # 7. Conflicting finalized decision rejected 409; identical replay succeeds idempotently
            r_conf = client.post(
                f"/api/v1/reviews/{approval_id}/decision",
                headers={"Authorization": "Bearer tok-alice"},
                json={"decision": "rejected"},
            )
            assert r_conf.status_code == 409

            r_rep = client.post(
                f"/api/v1/reviews/{approval_id}/decision",
                headers={"Authorization": "Bearer tok-alice"},
                json={"decision": "approved"},
            )
            assert r_rep.status_code == 200
            assert r_rep.json()["idempotent_replay"] is True
            assert len(gw.invocations) == 1
            assert len(get_payment_attempts_by_refund_id(db, refund_id)) == 1

            db.expire_all()
            audits = get_audit_logs_by_refund_id(db, refund_id)
            events = {a.event_type for a in audits}
            assert "APPROVAL_REVIEWER_CLAIMED" in events
            assert "APPROVAL_VERIFIED" in events
            assert "PAYMENT_EXECUTION_SUCCEEDED" in events
    finally:
        _cleanup(db, created_customers, created_orders)


def test_api_reconciliation_e2e_exhausted_attempts_and_unknown_outcome_integration(db, tmp_path):
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db,
            CustomerCreate(name="API M2 Rec Cust", email=f"m2.rec.{uuid.uuid4().hex[:6]}@example.com"),
        )
        created_customers.append(cust.customer_id)

        order_ex = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("120.00"))
        )
        order_unk = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("95.00"))
        )
        created_orders.extend([order_ex.order_id, order_unk.order_id])

        pay_ex = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_ex.order_id,
                payment_amount=Decimal("120.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        pay_unk = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_unk.order_id,
                payment_amount=Decimal("95.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        auth = DevTokenAuthenticator(
            {
                "tok-cust": AuthenticatedCaller(
                    caller_id="cust-1", role="customer", customer_id=cust.customer_id, is_dev_auth=True
                ),
                "tok-alice": AuthenticatedCaller(
                    caller_id="rev-alice", role="human_reviewer", reviewer_id="alice_reviewer", is_dev_auth=True
                ),
                "tok-fin": AuthenticatedCaller(
                    caller_id="fin-alice", role="finance_reviewer", reviewer_id="fin_alice", is_dev_auth=True
                ),
                "tok-fin-rogue": AuthenticatedCaller(
                    caller_id="fin-rogue", role="finance_reviewer", reviewer_id="fin_rogue", is_dev_auth=True
                ),
            }
        )

        # Case A: Exhaust 3 definite gateway failures -> enters manual reconciliation pause
        gw_fail = MockPaymentGateway("failure")
        email_provider = MockEmailNotificationProvider("success")
        app_fail = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            authenticator=auth,
            reviewer_authorizer=lambda r: r == "alice_reviewer",
            finance_authorizer=lambda r: r == "fin_alice",
            default_gateway=gw_fail,
            default_email_provider=email_provider,
        )

        with TestClient(app_fail) as client:
            r_sub = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-cust"},
                json={
                    "order_id": order_ex.order_id,
                    "transaction_id": pay_ex.transaction_id,
                    "refund_amount": "120.00",
                    "refund_reason": "Damaged ceramic lamp arrived cracked inside crushed box",
                    "customer_message": "Thank you for checking this damaged lamp.",
                    "idempotency_key": f"m2-ex-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["cracked ceramic lamp inside crushed box"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert r_sub.status_code == 202
            refund_ex_id = r_sub.json()["refund_id"]
            approval_ex_id = get_approvals_by_refund_id(db, refund_ex_id)[0].approval_id

            assert (
                client.post(
                    f"/api/v1/reviews/{approval_ex_id}/claim",
                    headers={"Authorization": "Bearer tok-alice"},
                ).status_code
                == 200
            )
            r_dec_ex = client.post(
                f"/api/v1/reviews/{approval_ex_id}/decision",
                headers={"Authorization": "Bearer tok-alice"},
                json={"decision": "approved"},
            )
            assert r_dec_ex.status_code == 200
            assert r_dec_ex.json()["requires_manual_reconciliation"] is True
            assert r_dec_ex.json()["payment_attempts_count"] == 3
            assert len(gw_fail.invocations) == 3

            # Unauthorized / non-finance callers blocked 403
            assert client.get("/api/v1/reconciliation/cases", headers={"Authorization": "Bearer tok-cust"}).status_code == 403
            assert client.get("/api/v1/reconciliation/cases", headers={"Authorization": "Bearer tok-alice"}).status_code == 403
            assert client.get("/api/v1/reconciliation/cases", headers={"Authorization": "Bearer tok-fin-rogue"}).status_code == 403

            fin_hdr = {"Authorization": "Bearer tok-fin"}
            r_cases = client.get(
                "/api/v1/reconciliation/cases?reason=PAYMENT_ATTEMPTS_EXHAUSTED",
                headers=fin_hdr,
            )
            assert r_cases.status_code == 200
            case_ex_id = next(
                c["case_id"] for c in r_cases.json()["items"] if c["refund_id"] == refund_ex_id
            )

            r_detail = client.get(f"/api/v1/reconciliation/cases/{case_ex_id}", headers=fin_hdr)
            assert r_detail.status_code == 200
            assert r_detail.json()["case"]["attempts_used"] == 3
            assert len(r_detail.json()["audit_events"]) > 0

            # Assign, note, idempotent escalate (twice) -> never executes or creates extra attempts
            r_assign = client.post(
                f"/api/v1/reconciliation/cases/{case_ex_id}/assign",
                headers=fin_hdr,
            )
            assert r_assign.status_code == 200
            assert r_assign.json()["assigned_reviewer_id"] == "fin_alice"

            r_note = client.post(
                f"/api/v1/reconciliation/cases/{case_ex_id}/notes",
                headers=fin_hdr,
                json={"note": "Confirmed 3 card declines with gateway"},
            )
            assert r_note.status_code == 200
            assert r_note.json()["reconciliation_status"] == "investigating"

            r_esc_1 = client.post(
                f"/api/v1/reconciliation/cases/{case_ex_id}/escalate",
                headers=fin_hdr,
                json={"escalation_reason": "Requires bank wire settlement"},
            )
            r_esc_2 = client.post(
                f"/api/v1/reconciliation/cases/{case_ex_id}/escalate",
                headers=fin_hdr,
                json={"escalation_reason": "Requires bank wire settlement"},
            )
            assert r_esc_1.status_code == 200
            assert r_esc_2.status_code == 200
            assert r_esc_2.json()["reconciliation_status"] == "escalated"

            db.expire_all()
            audits_ex = get_audit_logs_by_refund_id(db, refund_ex_id, limit=200)
            esc_audits = [a for a in audits_ex if a.event_type == "FINANCE_ESCALATION_INITIATED"]
            assert len(esc_audits) == 1
            assert any(a.event_type == "RECONCILIATION_CASE_ASSIGNED" for a in audits_ex)
            assert any(a.event_type == "RECONCILIATION_NOTE_ADDED" for a in audits_ex)
            assert len(gw_fail.invocations) == 3
            assert len(get_payment_attempts_by_refund_id(db, refund_ex_id)) == 3

        # Case B: Unknown gateway outcome -> cannot be falsely rejected, remains in reconciliation
        gw_unk = MockPaymentGateway("exception")
        app_unk = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            authenticator=auth,
            reviewer_authorizer=lambda r: r == "alice_reviewer",
            finance_authorizer=lambda r: r == "fin_alice",
            default_gateway=gw_unk,
            default_email_provider=MockEmailNotificationProvider("success"),
        )

        with TestClient(app_unk) as client:
            r_sub_u = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-cust"},
                json={
                    "order_id": order_unk.order_id,
                    "transaction_id": pay_unk.transaction_id,
                    "refund_amount": "95.00",
                    "refund_reason": "Damaged ceramic lamp arrived cracked inside crushed box",
                    "customer_message": "Thank you for checking this damaged lamp.",
                    "idempotency_key": f"m2-unk-{uuid.uuid4().hex[:8]}",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["cracked ceramic lamp inside crushed box"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            refund_unk_id = r_sub_u.json()["refund_id"]
            app_unk_id = get_approvals_by_refund_id(db, refund_unk_id)[0].approval_id

            assert client.post(f"/api/v1/reviews/{app_unk_id}/claim", headers={"Authorization": "Bearer tok-alice"}).status_code == 200
            r_dec_u = client.post(
                f"/api/v1/reviews/{app_unk_id}/decision",
                headers={"Authorization": "Bearer tok-alice"},
                json={"decision": "approved"},
            )
            assert r_dec_u.status_code == 200
            assert r_dec_u.json()["requires_manual_reconciliation"] is True
            assert len(gw_unk.invocations) == 1

            fin_hdr = {"Authorization": "Bearer tok-fin"}
            r_cases_u = client.get("/api/v1/reconciliation/cases", headers=fin_hdr)
            case_unk_id = next(
                c["case_id"] for c in r_cases_u.json()["items"] if c["refund_id"] == refund_unk_id
            )

            # Rejecting an unverified unknown outcome is blocked with 409
            r_bad_reject = client.post(
                f"/api/v1/reconciliation/cases/{case_unk_id}/resolve",
                headers=fin_hdr,
                json={"decision": "reject_reconciliation"},
            )
            assert r_bad_reject.status_code == 409

            # Resolving unknown_escalate leaves case open-escalated in manual reconciliation while workflow ends
            r_unk_esc = client.post(
                f"/api/v1/reconciliation/cases/{case_unk_id}/resolve",
                headers=fin_hdr,
                json={"decision": "unknown_escalate", "notes": "Awaiting acquirer settlement report"},
            )
            assert r_unk_esc.status_code == 200
            assert r_unk_esc.json()["reconciliation_status"] == "escalated"
            assert r_unk_esc.json()["refund_status"] == "escalated_to_finance"
            assert r_unk_esc.json()["execution_mode"] == "workflow_resume"
            assert len(gw_unk.invocations) == 1
            assert len(get_payment_attempts_by_refund_id(db, refund_unk_id)) == 1
            assert get_refund_by_id(db, refund_unk_id).refund_status == "escalated_to_finance"

            # Confirm workflow thread reached END yet escalated DB case stays accessible
            r_after_end = client.get(f"/api/v1/reconciliation/cases/{case_unk_id}", headers=fin_hdr)
            assert r_after_end.status_code == 200
            assert r_after_end.json()["case"]["checkpoint_available"] is True
            assert r_after_end.json()["case"]["interrupted"] is False
            assert r_after_end.json()["case"]["reconciliation_status"] == "escalated"

            # Unauthorized finance caller cannot modify escalated case during re-entry
            r_rogue_reentry = client.post(
                f"/api/v1/reconciliation/cases/{case_unk_id}/notes",
                headers={"Authorization": "Bearer tok-fin-rogue"},
                json={"note": "Unauthorized probe"},
            )
            assert r_rogue_reentry.status_code == 403

            # Service-level re-entry: assign (idempotent), add note (idempotent), verify outcome, then resolve
            r_re_assign_1 = client.post(
                f"/api/v1/reconciliation/cases/{case_unk_id}/assign", headers=fin_hdr
            )
            r_re_assign_2 = client.post(
                f"/api/v1/reconciliation/cases/{case_unk_id}/assign", headers=fin_hdr
            )
            assert r_re_assign_1.status_code == 200
            assert r_re_assign_1.json()["execution_mode"] == "service_reentry"
            assert r_re_assign_2.status_code == 200

            r_re_note_1 = client.post(
                f"/api/v1/reconciliation/cases/{case_unk_id}/notes",
                headers=fin_hdr,
                json={"note": "Acquirer confirmed refund cleared overnight"},
            )
            r_re_note_2 = client.post(
                f"/api/v1/reconciliation/cases/{case_unk_id}/notes",
                headers=fin_hdr,
                json={"note": "Acquirer confirmed refund cleared overnight"},
            )
            assert r_re_note_1.status_code == 200
            assert r_re_note_1.json()["execution_mode"] == "service_reentry"
            assert r_re_note_2.status_code == 200

            r_re_verify = client.post(
                f"/api/v1/reconciliation/cases/{case_unk_id}/verify-outcome",
                headers=fin_hdr,
                json={
                    "verified_outcome": "payment_succeeded",
                    "gateway_reference": "BANK-SETTLED-REF-95",
                },
            )
            assert r_re_verify.status_code == 200
            assert r_re_verify.json()["execution_mode"] == "service_reentry"
            assert r_re_verify.json()["verified_outcome"] == "payment_succeeded"
            assert len(gw_unk.invocations) == 1
            assert len(get_payment_attempts_by_refund_id(db, refund_unk_id)) == 1

            r_re_resolve = client.post(
                f"/api/v1/reconciliation/cases/{case_unk_id}/resolve",
                headers=fin_hdr,
                json={
                    "decision": "payment_succeeded",
                    "gateway_reference": "BANK-SETTLED-REF-95",
                    "notes": "Settled post-escalation via bank confirmation",
                },
            )
            assert r_re_resolve.status_code == 200
            assert r_re_resolve.json()["execution_mode"] == "service_reentry"
            assert r_re_resolve.json()["reconciliation_status"] == "resolved"
            assert r_re_resolve.json()["refund_status"] == "completed"
            assert r_re_resolve.json()["gateway_reference"] == "BANK-SETTLED-REF-95"
            assert len(gw_unk.invocations) == 1
            assert len(get_payment_attempts_by_refund_id(db, refund_unk_id)) == 1

            # Resolved case cannot be reopened or modified
            assert (
                client.post(
                    f"/api/v1/reconciliation/cases/{case_unk_id}/notes",
                    headers=fin_hdr,
                    json={"note": "Attempt reopen"},
                ).status_code
                == 409
            )
            assert (
                client.post(
                    f"/api/v1/reconciliation/cases/{case_unk_id}/resolve",
                    headers=fin_hdr,
                    json={"decision": "payment_failed"},
                ).status_code
                == 409
            )

            db.expire_all()
            audits_unk = get_audit_logs_by_refund_id(db, refund_unk_id, limit=200)
            assert len([a for a in audits_unk if a.event_type == "RECONCILIATION_CASE_ASSIGNED"]) == 1
            assert len([a for a in audits_unk if a.event_type == "RECONCILIATION_NOTE_ADDED"]) == 1
            assert any(a.event_type == "RECONCILIATION_SERVICE_REENTRY" for a in audits_unk)
            assert any(a.event_type == "UNAUTHORIZED_RECONCILIATION_ATTEMPT" for a in audits_unk)
            assert any(a.event_type == "RECONCILIATION_CASE_RESOLVED" for a in audits_unk)
    finally:
        _cleanup(db, created_customers, created_orders)
