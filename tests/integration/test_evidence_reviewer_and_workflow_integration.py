from decimal import Decimal
import hashlib
import uuid

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import event

from src.agents import EvidenceAgentResult
from src.agents.llm import MockLLMClient
from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator
from src.database.connection import SessionLocal, engine
from src.database.crud.approval import get_approvals_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.refund import get_refund_by_id, get_refunds_by_order_id
from src.database.models import (
    AuditLog,
    Customer,
    EvidenceAttachment,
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
from src.ui.pages.reviewer_dashboard import can_decide_review


def _valid_png(tag: bytes = b"IMG") -> bytes:
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01" + tag


def _valid_pdf(tag: bytes = b"PDF") -> bytes:
    return b"%PDF-1.6\n1 0 obj\n<<" + tag + b">>\nendobj\n\n%%EOF\n"


def _cleanup(db, customer_ids: list[int], order_ids: list[int]) -> None:
    if order_ids:
        refund_ids = [
            r.refund_id
            for r in db.query(RefundRequest).filter(RefundRequest.order_id.in_(order_ids)).all()
        ]
        if refund_ids:
            db.query(EvidenceAttachment).filter(
                EvidenceAttachment.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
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
        db.query(Customer).filter(Customer.customer_id.in_(customer_ids)).delete(
            synchronize_session=False
        )
    db.commit()


def _setup_indexed_chroma(tmp_path):
    provider = MockEmbeddingProvider(dimension=128)
    persist_dir = str(tmp_path / f"chroma_rev_ev_{uuid.uuid4().hex[:8]}")
    collection_name = f"rev_ev_policies_{uuid.uuid4().hex[:8]}"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks,
        embedding_provider=provider,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    return persist_dir, collection_name, provider


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def test_reviewer_evidence_security_idor_headers_and_hitl_need_evidence_cycle(db, tmp_path):
    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    customer_ids: list[int] = []
    order_ids: list[int] = []

    try:
        uid = uuid.uuid4().hex[:8]
        cust_a = create_customer(
            db, CustomerCreate(name="Cust A", email=f"rev.ev.a.{uid}@example.com")
        )
        cust_b = create_customer(
            db, CustomerCreate(name="Cust B", email=f"rev.ev.b.{uid}@example.com")
        )
        customer_ids.extend([cust_a.customer_id, cust_b.customer_id])

        order_a = create_order(
            db, OrderCreate(customer_id=cust_a.customer_id, total_amount=Decimal("180.00"))
        )
        order_b = create_order(
            db, OrderCreate(customer_id=cust_b.customer_id, total_amount=Decimal("150.00"))
        )
        order_ids.extend([order_a.order_id, order_b.order_id])

        pay_a = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_a.order_id,
                payment_amount=Decimal("180.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        pay_b = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_b.order_id,
                payment_amount=Decimal("150.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        auth = DevTokenAuthenticator(
            {
                "tok-cust-a": AuthenticatedCaller(
                    caller_id="auth0|cust-a",
                    role="customer",
                    customer_id=cust_a.customer_id,
                    is_dev_auth=True,
                ),
                "tok-cust-b": AuthenticatedCaller(
                    caller_id="auth0|cust-b",
                    role="customer",
                    customer_id=cust_b.customer_id,
                    is_dev_auth=True,
                ),
                "tok-rev-1": AuthenticatedCaller(
                    caller_id="auth0|rev-1",
                    role="human_reviewer",
                    reviewer_id="alice_reviewer",
                    is_dev_auth=True,
                ),
                "tok-rev-2": AuthenticatedCaller(
                    caller_id="auth0|rev-2",
                    role="human_reviewer",
                    reviewer_id="bob_reviewer",
                    is_dev_auth=True,
                ),
                "tok-unlisted-rev": AuthenticatedCaller(
                    caller_id="auth0|rev-unlisted",
                    role="human_reviewer",
                    reviewer_id="mallory_reviewer",
                    is_dev_auth=True,
                ),
                "tok-admin-only": AuthenticatedCaller(
                    caller_id="auth0|admin-only",
                    role="admin",
                    is_dev_auth=True,
                ),
                "tok-finance": AuthenticatedCaller(
                    caller_id="auth0|fin-1",
                    role="finance_reviewer",
                    reviewer_id="fin_alice",
                    is_dev_auth=True,
                ),
            }
        )
        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            llm_client=MockLLMClient(),
            authenticator=auth,
            reviewer_authorizer=lambda rid: rid in {"alice_reviewer", "bob_reviewer"},
            default_gateway=MockPaymentGateway("success"),
            default_email_provider=MockEmailNotificationProvider(),
        )

        with TestClient(app) as client:
            sub_a = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-cust-a"},
                json={
                    "order_id": order_a.order_id,
                    "transaction_id": pay_a.transaction_id,
                    "refund_amount": "80.00",
                    "refund_reason": "Damaged speaker grill arrived broken inside sealed box",
                    "customer_message": "Speaker arrived damaged inside crushed box; please review attached proof.",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["cracked speaker grille inside box"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                    "idempotency_key": f"ev-rev-a-{uid}",
                },
            )
            assert sub_a.status_code == 202, sub_a.text
            refund_a_id = sub_a.json()["refund_id"]

            sub_b = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-cust-b"},
                json={
                    "order_id": order_b.order_id,
                    "transaction_id": pay_b.transaction_id,
                    "refund_amount": "50.00",
                    "refund_reason": "Defective hinge on headphones",
                    "idempotency_key": f"ev-rev-b-{uid}",
                },
            )
            assert sub_b.status_code == 202, sub_b.text
            refund_b_id = sub_b.json()["refund_id"]

            png_bytes = _valid_png(b"DAMAGED-SPEAKER")
            pdf_bytes = _valid_pdf(b"RECEIPT-A")
            other_pdf = _valid_pdf(b"OTHER-REFUND-B")

            up_a1 = client.post(
                f"/api/v1/refunds/{refund_a_id}/evidence/files",
                headers={"Authorization": "Bearer tok-cust-a"},
                files={"file": ("damage_photo.png", png_bytes, "image/png")},
            )
            assert up_a1.status_code == 201
            att_a1 = up_a1.json()["attachment_id"]

            up_a2 = client.post(
                f"/api/v1/refunds/{refund_a_id}/evidence/files",
                headers={"Authorization": "Bearer tok-cust-a"},
                files={"file": ("receipt.pdf", pdf_bytes, "application/pdf")},
            )
            assert up_a2.status_code == 201
            att_a2 = up_a2.json()["attachment_id"]

            up_b1 = client.post(
                f"/api/v1/refunds/{refund_b_id}/evidence/files",
                headers={"Authorization": "Bearer tok-cust-b"},
                files={"file": ("other.pdf", other_pdf, "application/pdf")},
            )
            assert up_b1.status_code == 201
            att_b1 = up_b1.json()["attachment_id"]

            approvals_a = get_approvals_by_refund_id(db, refund_a_id)
            assert len(approvals_a) == 1
            approval_a_id = approvals_a[0].approval_id

            # 1. Unauthorized callers cannot read reviewer metadata or download binary files
            ev_meta_url = f"/api/v1/reviews/{approval_a_id}/evidence"
            ev_dl_url = f"/api/v1/reviews/{approval_a_id}/evidence/{att_a1}/content"
            assert client.get(ev_meta_url).status_code == 401
            assert client.get(ev_dl_url).status_code == 401

            for non_rev_tok in ("tok-cust-a", "tok-admin-only", "tok-finance", "tok-unlisted-rev"):
                assert (
                    client.get(ev_meta_url, headers={"Authorization": f"Bearer {non_rev_tok}"}).status_code
                    == 403
                )
                assert (
                    client.get(ev_dl_url, headers={"Authorization": f"Bearer {non_rev_tok}"}).status_code
                    == 403
                )

            # 2. Before claiming: authorized reviewer can view detail & metadata (no BYTEA loaded),
            #    but binary content download is blocked with 409 APPROVAL_NOT_CLAIMED.
            captured_sql: list[str] = []

            def _capture_sql(_conn, _cursor, statement, _parameters, _context, _executemany):
                captured_sql.append(statement)

            event.listen(engine, "before_cursor_execute", _capture_sql)
            try:
                det_unclaimed = client.get(
                    f"/api/v1/reviews/{approval_a_id}",
                    headers={"Authorization": "Bearer tok-rev-1"},
                )
                list_unclaimed = client.get(
                    ev_meta_url,
                    headers={"Authorization": "Bearer tok-rev-1"},
                )
            finally:
                event.remove(engine, "before_cursor_execute", _capture_sql)

            assert det_unclaimed.status_code == 200
            det_json = det_unclaimed.json()
            assert det_json["paused_at_human_review"] is True
            assert len(det_json["evidence_attachments"]) == 2
            assert list_unclaimed.status_code == 200
            assert list_unclaimed.json()["total"] == 2
            assert all("file_content" not in q.lower() for q in captured_sql)

            unclaimed_dl = client.get(
                ev_dl_url,
                headers={"Authorization": "Bearer tok-rev-1"},
            )
            assert unclaimed_dl.status_code == 409
            assert unclaimed_dl.json()["error_code"] == "APPROVAL_NOT_CLAIMED"

            # 3. Reviewer 1 claims approval -> Reviewer 2 is blocked from BOTH metadata and binary download
            claim_res = client.post(
                f"/api/v1/reviews/{approval_a_id}/claim",
                headers={"Authorization": "Bearer tok-rev-1"},
            )
            assert claim_res.status_code == 200

            assert (
                client.get(ev_meta_url, headers={"Authorization": "Bearer tok-rev-2"}).status_code
                == 403
            )
            dl_other_rev = client.get(
                ev_dl_url, headers={"Authorization": "Bearer tok-rev-2"}
            )
            assert dl_other_rev.status_code == 403
            assert dl_other_rev.json()["error_code"] == "REVIEWER_ASSIGNMENT_MISMATCH"

            # 4. Cross-refund IDOR blocked cleanly (404)
            idor_dl = client.get(
                f"/api/v1/reviews/{approval_a_id}/evidence/{att_b1}/content",
                headers={"Authorization": "Bearer tok-rev-1"},
            )
            assert idor_dl.status_code == 404
            assert idor_dl.json()["error_code"] == "EVIDENCE_ATTACHMENT_NOT_FOUND"

            # 5. Assigned reviewer downloads PNG (inline ok) and PDF (inline coerced to attachment)
            inline_png = client.get(
                f"{ev_dl_url}?disposition=inline",
                headers={"Authorization": "Bearer tok-rev-1"},
            )
            assert inline_png.status_code == 200
            assert inline_png.content == png_bytes
            assert inline_png.headers["content-type"].startswith("image/png")
            assert inline_png.headers["content-disposition"] == 'inline; filename="damage_photo.png"'
            assert inline_png.headers["x-content-type-options"] == "nosniff"
            assert inline_png.headers["cache-control"] == "private, no-store"
            assert inline_png.headers["content-security-policy"] == "default-src 'none'; sandbox"

            inline_pdf_req = client.get(
                f"/api/v1/reviews/{approval_a_id}/evidence/{att_a2}/content?disposition=inline",
                headers={"Authorization": "Bearer tok-rev-1"},
            )
            assert inline_pdf_req.status_code == 200
            assert inline_pdf_req.content == pdf_bytes
            assert inline_pdf_req.headers["content-type"].startswith("application/pdf")
            assert inline_pdf_req.headers["content-disposition"] == 'attachment; filename="receipt.pdf"'
            assert inline_pdf_req.headers["x-content-type-options"] == "nosniff"

            # 6. Reviewer requests more evidence (need_evidence) -> paused at evidence_collection_node
            need_ev_res = client.post(
                f"/api/v1/reviews/{approval_a_id}/decision",
                headers={"Authorization": "Bearer tok-rev-1"},
                json={"decision": "need_evidence", "comments": "Need serial number photo"},
            )
            assert need_ev_res.status_code == 200
            assert need_ev_res.json()["workflow_status"] == "awaiting_customer_evidence"

            # While awaiting customer evidence, detail reports paused_at_human_review=False
            # and reviewer UI guard can_decide_review() is False; direct decision API fails closed with 409.
            det_waiting = client.get(
                f"/api/v1/reviews/{approval_a_id}",
                headers={"Authorization": "Bearer tok-rev-1"},
            ).json()
            assert det_waiting["refund_status"] == "awaiting_evidence"
            assert det_waiting["workflow_status"] == "awaiting_customer_evidence"
            assert det_waiting["paused_at_human_review"] is False
            assert can_decide_review(det_waiting) is False

            premature_dec = client.post(
                f"/api/v1/reviews/{approval_a_id}/decision",
                headers={"Authorization": "Bearer tok-rev-1"},
                json={"decision": "approved", "comments": "Try premature approval"},
            )
            assert premature_dec.status_code == 409
            assert premature_dec.json()["error_code"] == "INVALID_WORKFLOW_STATE"

            # 7. Customer resumes workflow via evidence submission -> returns to human_review_node
            cust_res = client.post(
                f"/api/v1/refunds/{refund_a_id}/evidence",
                headers={"Authorization": "Bearer tok-cust-a"},
                json={
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["Closeup of speaker grill damage and serial"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                    "customer_message": "Uploaded requested photos and receipt.",
                },
            )
            assert cust_res.status_code == 202, cust_res.text
            assert cust_res.json()["image_contents_verified"] is False

            det_returned = client.get(
                f"/api/v1/reviews/{approval_a_id}",
                headers={"Authorization": "Bearer tok-rev-1"},
            ).json()
            assert det_returned["refund_status"] == "pending_approval"
            assert det_returned["paused_at_human_review"] is True
            assert can_decide_review(det_returned) is True
            assert len(det_returned["evidence_attachments"]) == 2

            # 8. Reviewer approves -> authorized mock payment executes once cleanly
            final_dec = client.post(
                f"/api/v1/reviews/{approval_a_id}/decision",
                headers={"Authorization": "Bearer tok-rev-1"},
                json={"decision": "approved", "comments": "Evidence verified manually"},
            )
            assert final_dec.status_code == 200, final_dec.text
            assert final_dec.json()["approval_verified"] is True
            assert final_dec.json()["payment_attempts_count"] == 1

            # 9. Finalized refund rejects further customer uploads
            after_final_upload = client.post(
                f"/api/v1/refunds/{refund_a_id}/evidence/files",
                headers={"Authorization": "Bearer tok-cust-a"},
                files={"file": ("late.png", _valid_png(b"LATE"), "image/png")},
            )
            assert after_final_upload.status_code == 409
            assert after_final_upload.json()["error_code"] == "INVALID_WORKFLOW_STATE"
    finally:
        _cleanup(db, customer_ids, order_ids)


def test_workflow_missing_evidence_with_incomplete_agents_transitions_to_pending_approval_not_stuck_in_awaiting_evidence(
    db, tmp_path
):
    """Regression test for Phase 5: when resuming from awaiting_evidence with missing_evidence
    AND degraded/incomplete policy/evidence agents, workflow routes to human_review_node and MUST
    transition DB refund_status back to pending_approval so human approval can succeed cleanly."""
    from src.graph.refund_workflow import (
        build_refund_workflow,
        resume_evidence_collection,
        resume_human_review,
        run_refund_workflow,
    )
    from src.graph.workflow_state import RefundWorkflowRequest

    customer_ids: list[int] = []
    order_ids: list[int] = []
    try:
        uid = uuid.uuid4().hex[:8]
        cust = create_customer(
            db, CustomerCreate(name="WF Reg Cust", email=f"wf.reg.{uid}@example.com")
        )
        customer_ids.append(cust.customer_id)
        order = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("100.00"))
        )
        order_ids.append(order.order_id)
        pay = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("100.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        call_count = {"ev": 0}

        def _dynamic_evidence(ctx):
            call_count["ev"] += 1
            return EvidenceAgentResult(
                agent_name="evidence_verification",
                status="manual_review_required",
                evidence_status="missing_evidence",
                recommended_action="request_customer_evidence",
                image_contents_verified=False,
                reasoning="Evidence incomplete.",
                confidence=0.8,
            )

        # Point vector store to an empty non-existent chroma dir/collection so policy_rag returns insufficient_evidence on resume!
        # Wait: first run hits request_customer_evidence only if policy_rag IS complete, OR hit human_review then need_evidence!
        provider = MockEmbeddingProvider(dimension=128)
        persist_dir = str(tmp_path / f"chroma_wf_{uid}")
        col = f"wf_col_{uid}"
        docs = load_policy_documents(DEFAULT_POLICIES_DIR)
        index_policy_chunks(
            chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100),
            embedding_provider=provider,
            persist_directory=persist_dir,
            collection_name=col,
        )

        # Start workflow -> pauses at human_review_node -> reviewer selects need_evidence -> pauses at awaiting_evidence
        wf = build_refund_workflow(
            session_factory=SessionLocal,
            evidence_agent=_dynamic_evidence,
            vector_store=None,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            llm_client=MockLLMClient(),
            default_authorizer=lambda rid: rid == "alice_reviewer",
            default_gateway=MockPaymentGateway("success"),
            default_email_provider=MockEmailNotificationProvider(),
        )
        res1 = run_refund_workflow(
            RefundWorkflowRequest(
                order_id=order.order_id,
                transaction_id=pay.transaction_id,
                refund_amount=Decimal("40.00"),
                refund_reason="Damaged box item missing",
                customer_id=cust.customer_id,
                idempotency_key=f"wf-reg-{uid}",
            ),
            thread_id=f"wf-reg-{uid}",
            compiled_workflow=wf,
        )
        assert res1.refund_id is not None

        # On first pass _dynamic_evidence requested evidence -> awaiting_evidence.
        # Now simulate policy_rag insufficiency (no chunks) OR high fraud on resume while evidence is still missing_evidence!
        from src.agents import FraudAgentResult

        wf2 = build_refund_workflow(
            session_factory=SessionLocal,
            evidence_agent=_dynamic_evidence,
            fraud_agent=lambda _ctx: FraudAgentResult(
                agent_name="fraud_detection",
                status="completed",
                fraud_risk_level="high",
                recommended_action="manual_review_required",
                risk_signals=["high_velocity_anomaly"],
                reasoning="High risk requires manual human review.",
                confidence=0.95,
            ),
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            llm_client=MockLLMClient(),
            default_authorizer=lambda rid: rid == "alice_reviewer",
            default_gateway=MockPaymentGateway("success"),
            default_email_provider=MockEmailNotificationProvider(),
            checkpointer=wf.checkpointer,
        )
        res2 = resume_evidence_collection(
            wf2,
            thread_id=f"wf-reg-{uid}",
            submitted_evidence={"has_photos": False},
        )
        # Workflow routed to human_review_node because fraud_risk_level == "high", even though evidence is missing_evidence
        assert res2.interrupted is True
        assert res2.workflow_status == "manual_review_required"
        db.expire_all()
        refreshed = get_refund_by_id(db, res1.refund_id)
        assert refreshed is not None
        assert refreshed.refund_status == "pending_approval"

        # Reviewer approval must now succeed cleanly without status transition error
        res3 = resume_human_review(
            wf2,
            thread_id=f"wf-reg-{uid}",
            decision="approved",
            trusted_reviewer_id="alice_reviewer",
            authorizer=lambda rid: rid == "alice_reviewer",
            gateway=MockPaymentGateway("success"),
            comments="Approved after manual out-of-band check",
        )
        assert res3.approval_verified is True
        assert res3.workflow_status == "payment_succeeded"
    finally:
        _cleanup(db, customer_ids, order_ids)
