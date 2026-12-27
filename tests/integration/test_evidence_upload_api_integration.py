from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
import uuid

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import event

from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator
from src.database.connection import SessionLocal, engine
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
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
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate


def _valid_png(tag: bytes = b"A") -> bytes:
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01" + tag


def _valid_jpeg(tag: bytes = b"A") -> bytes:
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00" + tag + b"\xff\xd9"


def _valid_webp(tag: bytes = b"A") -> bytes:
    return b"RIFF\x24\x00\x00\x00WEBPVP8 \x18\x00\x00\x00" + tag


def _valid_pdf(tag: bytes = b"A") -> bytes:
    return b"%PDF-1.5\n1 0 obj\n<<" + tag + b">>\nendobj\n\n%%EOF\n"


class _DummyWorkflow:
    def invoke(self, *args, **kwargs):
        raise AssertionError("Workflow must not be invoked by evidence file upload/list")

    def get_state(self, *args, **kwargs):
        return None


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


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _create_customer_refund_fixture(db, *, refund_status: str = "awaiting_evidence"):
    uid = uuid.uuid4().hex[:8]
    owner = create_customer(
        db, CustomerCreate(name="Owner Cust", email=f"ev_owner_{uid}@example.com")
    )
    other = create_customer(
        db, CustomerCreate(name="Other Cust", email=f"ev_other_{uid}@example.com")
    )
    order = create_order(
        db, OrderCreate(customer_id=owner.customer_id, total_amount=Decimal("200.00"))
    )
    payment = create_payment(
        db,
        PaymentTransactionCreate(
            order_id=order.order_id,
            payment_amount=Decimal("200.00"),
            payment_status="completed",
            payment_method="mock_card",
            currency="INR",
        ),
    )
    refund = RefundRequest(
        order_id=order.order_id,
        transaction_id=payment.transaction_id,
        refund_amount=Decimal("100.00"),
        refund_reason="Item damaged in shipping",
        refund_status=refund_status,
    )
    db.add(refund)
    db.commit()
    db.refresh(refund)
    return owner, other, order, refund


def _build_test_app(
    owner_id: int, other_id: int, *, max_file_bytes: int | None = None
):
    auth = DevTokenAuthenticator(
        {
            "owner-tok": AuthenticatedCaller(
                caller_id=f"auth0|cust-{owner_id}",
                role="customer",
                customer_id=owner_id,
                is_dev_auth=True,
            ),
            "other-tok": AuthenticatedCaller(
                caller_id=f"auth0|cust-{other_id}",
                role="customer",
                customer_id=other_id,
                is_dev_auth=True,
            ),
            "reviewer-tok": AuthenticatedCaller(
                caller_id="auth0|rev-1",
                role="human_reviewer",
                reviewer_id="rev_1",
                is_dev_auth=True,
            ),
            "admin-tok": AuthenticatedCaller(
                caller_id="auth0|admin-1",
                role="admin",
                is_dev_auth=True,
            ),
            "mixed-tok": AuthenticatedCaller(
                caller_id=f"auth0|mixed-{owner_id}",
                role="customer",
                roles=("customer", "admin"),
                customer_id=owner_id,
                is_dev_auth=True,
            ),
        }
    )
    return create_app(
        session_factory=SessionLocal,
        workflow=_DummyWorkflow(),
        auto_index_policies=False,
        authenticator=auth,
        checkpointer_backend="memory",
        max_evidence_file_bytes=max_file_bytes,
    )


def test_evidence_upload_and_list_auth_ownership_and_formats(db, tmp_path):
    customer_ids: list[int] = []
    order_ids: list[int] = []
    try:
        owner, other, order, refund = _create_customer_refund_fixture(db)
        customer_ids.extend([owner.customer_id, other.customer_id])
        order_ids.append(order.order_id)

        app = _build_test_app(owner.customer_id, other.customer_id)
        url = f"/api/v1/refunds/{refund.refund_id}/evidence/files"

        with TestClient(app) as client:
            # 1. Unauthenticated / non-customer / wrong-customer rejected
            assert client.post(url, files={"file": ("a.png", _valid_png(), "image/png")}).status_code == 401
            assert client.get(url).status_code == 401

            for bad_tok in ("reviewer-tok", "admin-tok", "mixed-tok"):
                res_role = client.post(
                    url,
                    headers={"Authorization": f"Bearer {bad_tok}"},
                    files={"file": ("a.png", _valid_png(), "image/png")},
                )
                assert res_role.status_code == 403

            res_other_post = client.post(
                url,
                headers={"Authorization": "Bearer other-tok"},
                files={"file": ("a.png", _valid_png(), "image/png")},
            )
            assert res_other_post.status_code == 403
            assert res_other_post.json()["error_code"] == "CUSTOMER_OWNERSHIP_MISMATCH"

            res_other_get = client.get(url, headers={"Authorization": "Bearer other-tok"})
            assert res_other_get.status_code == 403

            res_missing = client.get(
                "/api/v1/refunds/99999999/evidence/files",
                headers={"Authorization": "Bearer owner-tok"},
            )
            assert res_missing.status_code == 404

            # 2. Valid PNG, JPEG, WEBP, PDF succeed even if browser Content-Type header is wrong/generic
            samples = [
                (r"..\..\weird (photo).PNG", _valid_png(b"1"), "application/octet-stream", "weird_photo.png", "image/png"),
                ("box.jpg", _valid_jpeg(b"2"), "text/plain", "box.jpg", "image/jpeg"),
                ("pkg.webp", _valid_webp(b"3"), "application/octet-stream", "pkg.webp", "image/webp"),
                ("invoice.pdf", _valid_pdf(b"4"), "image/png", "invoice.pdf", "application/pdf"),
            ]
            for raw_name, raw_bytes, fake_mime, expected_name, expected_mime in samples:
                up = client.post(
                    url,
                    headers={"Authorization": "Bearer owner-tok"},
                    files={"file": (raw_name, raw_bytes, fake_mime)},
                )
                assert up.status_code == 201, up.text
                body = up.json()
                assert body["refund_id"] == refund.refund_id
                assert body["customer_id"] == owner.customer_id
                assert body["filename"] == expected_name
                assert body["content_type"] == expected_mime
                assert body["size_bytes"] == len(raw_bytes)
                assert body["sha256_hash"] == hashlib.sha256(raw_bytes).hexdigest()
                assert "file_content" not in body

            # 3. GET metadata list never queries BYTEA column
            captured_sql: list[str] = []

            def _capture_sql(_conn, _cursor, statement, _parameters, _context, _executemany):
                captured_sql.append(statement)

            event.listen(engine, "before_cursor_execute", _capture_sql)
            try:
                listed = client.get(url, headers={"Authorization": "Bearer owner-tok"})
            finally:
                event.remove(engine, "before_cursor_execute", _capture_sql)

            assert listed.status_code == 200
            list_body = listed.json()
            assert list_body["total"] == 4
            assert list_body["max_files_per_refund"] == 5
            assert len(list_body["attachments"]) == 4
            assert any("evidence_attachments" in q for q in captured_sql)
            assert all("file_content" not in q.lower() for q in captured_sql)

            # 4. Duplicate SHA-256 rejected with 409
            dup_res = client.post(
                url,
                headers={"Authorization": "Bearer owner-tok"},
                files={"file": ("renamed_copy.png", _valid_png(b"1"), "image/png")},
            )
            assert dup_res.status_code == 409
            assert dup_res.json()["error_code"] == "DUPLICATE_EVIDENCE_FILE"

            # 5. Fifth distinct valid file succeeds; sixth exceeds limit (409)
            fifth = client.post(
                url,
                headers={"Authorization": "Bearer owner-tok"},
                files={"file": ("fifth.png", _valid_png(b"5"), "image/png")},
            )
            assert fifth.status_code == 201

            sixth = client.post(
                url,
                headers={"Authorization": "Bearer owner-tok"},
                files={"file": ("sixth.png", _valid_png(b"6"), "image/png")},
            )
            assert sixth.status_code == 409
            assert sixth.json()["error_code"] == "EVIDENCE_ATTACHMENT_LIMIT_EXCEEDED"

            # 6. Verify audit logs and preservation of safety invariants
            db.expire_all()
            ev_audits = (
                db.query(AuditLog)
                .filter(
                    AuditLog.refund_id == refund.refund_id,
                    AuditLog.event_type == "EVIDENCE_ATTACHMENT_UPLOADED",
                )
                .all()
            )
            assert len(ev_audits) == 5
            refreshed_refund = db.get(RefundRequest, refund.refund_id)
            assert refreshed_refund is not None
            assert refreshed_refund.refund_status == "awaiting_evidence"
            assert db.query(HumanApproval).filter(HumanApproval.refund_id == refund.refund_id).count() == 0
            assert db.query(PaymentAttempt).filter(PaymentAttempt.refund_id == refund.refund_id).count() == 0

            detail = client.get(
                f"/api/v1/refunds/{refund.refund_id}",
                headers={"Authorization": "Bearer owner-tok"},
            )
            assert detail.status_code == 200
            assert detail.json()["image_contents_verified"] is False
    finally:
        _cleanup(db, customer_ids, order_ids)


def test_evidence_upload_rejects_invalid_spoofed_oversized_and_finalized_without_partial_rows(db):
    customer_ids: list[int] = []
    order_ids: list[int] = []
    try:
        owner, other, order, refund = _create_customer_refund_fixture(db, refund_status="pending_approval")
        customer_ids.extend([owner.customer_id, other.customer_id])
        order_ids.append(order.order_id)

        app = _build_test_app(owner.customer_id, other.customer_id, max_file_bytes=256)
        url = f"/api/v1/refunds/{refund.refund_id}/evidence/files"

        bad_cases = [
            ("empty.png", b"", 400, "EMPTY_FILE"),
            ("bad_sig.png", b"NOT_A_PNG_AT_ALL", 400, "INVALID_FILE_SIGNATURE"),
            ("spoof.png", _valid_pdf(b"FAKE"), 400, "CONTENT_EXTENSION_MISMATCH"),
            ("script.svg", b"<svg></svg>", 400, "UNSUPPORTED_EXTENSION"),
            ("too_big.png", _valid_png(b"X" * 300), 413, "FILE_TOO_LARGE"),
        ]
        with TestClient(app) as client:
            for fname, content, expected_status, expected_code in bad_cases:
                res = client.post(
                    url,
                    headers={"Authorization": "Bearer owner-tok"},
                    files={"file": (fname, content, "image/png")},
                )
                assert res.status_code == expected_status, res.text
                assert res.json()["error_code"] == expected_code

            assert (
                db.query(EvidenceAttachment).filter(EvidenceAttachment.refund_id == refund.refund_id).count()
                == 0
            )
            assert (
                db.query(AuditLog)
                .filter(
                    AuditLog.refund_id == refund.refund_id,
                    AuditLog.event_type == "EVIDENCE_ATTACHMENT_UPLOADED",
                )
                .count()
                == 0
            )

            # Finalized refund statuses reject upload with 409
            for final_status in ("approved", "rejected", "completed", "executed", "refunded"):
                refund.refund_status = final_status
                db.commit()
                res_fin = client.post(
                    url,
                    headers={"Authorization": "Bearer owner-tok"},
                    files={"file": ("ok.png", _valid_png(b"Z"), "image/png")},
                )
                assert res_fin.status_code == 409
                assert res_fin.json()["error_code"] == "INVALID_WORKFLOW_STATE"
    finally:
        _cleanup(db, customer_ids, order_ids)


def test_evidence_upload_concurrent_five_file_limit_enforced_atomically(db):
    customer_ids: list[int] = []
    order_ids: list[int] = []
    try:
        owner, other, order, refund = _create_customer_refund_fixture(db)
        customer_ids.extend([owner.customer_id, other.customer_id])
        order_ids.append(order.order_id)

        app = _build_test_app(owner.customer_id, other.customer_id)
        url = f"/api/v1/refunds/{refund.refund_id}/evidence/files"

        with TestClient(app) as client:
            def _upload_one(idx: int) -> tuple[int, str | None]:
                res = client.post(
                    url,
                    headers={"Authorization": "Bearer owner-tok"},
                    files={"file": (f"concurrent_{idx}.png", _valid_png(f"CONC-{idx}".encode("ascii")), "image/png")},
                )
                err = None if res.status_code == 201 else res.json().get("error_code")
                return res.status_code, err

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(_upload_one, range(8)))

        created_count = sum(1 for status_code, _ in results if status_code == 201)
        rejected = [(sc, err) for sc, err in results if sc != 201]

        assert created_count == 5
        assert len(rejected) == 3
        assert all(
            sc == 409 and err == "EVIDENCE_ATTACHMENT_LIMIT_EXCEEDED"
            for sc, err in rejected
        )

        db.expire_all()
        assert (
            db.query(EvidenceAttachment).filter(EvidenceAttachment.refund_id == refund.refund_id).count()
            == 5
        )
        assert (
            db.query(AuditLog)
            .filter(
                AuditLog.refund_id == refund.refund_id,
                AuditLog.event_type == "EVIDENCE_ATTACHMENT_UPLOADED",
            )
            .count()
            == 5
        )
    finally:
        _cleanup(db, customer_ids, order_ids)
