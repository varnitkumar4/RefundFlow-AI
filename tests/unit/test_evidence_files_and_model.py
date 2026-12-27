from decimal import Decimal
import hashlib

import pytest
from sqlalchemy import create_engine, event, inspect as sa_inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from src.config.settings import Settings
from src.database.crud.evidence import (
    DuplicateEvidenceAttachmentError,
    EvidenceAttachmentLimitExceededError,
    InvalidEvidenceStateError,
    create_evidence_attachment,
    list_evidence_attachment_metadata,
)
from src.database.models import (
    AuditLog,
    Base,
    Customer,
    EvidenceAttachment,
    Order,
    PaymentTransaction,
    RefundRequest,
)
from src.database.schema_guard import REQUIRED_APPLICATION_TABLES, get_expected_alembic_heads
from src.services.evidence_files import (
    DEFAULT_MAX_EVIDENCE_FILE_BYTES,
    EvidenceValidationError,
    detect_evidence_content_type,
    sanitize_evidence_filename,
    validate_evidence_file,
)


def _valid_png_bytes(extra: bytes = b"") -> bytes:
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01" + extra


def _valid_jpeg_bytes(extra: bytes = b"") -> bytes:
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00" + extra + b"\xff\xd9"


def _valid_webp_bytes(chunk: bytes = b"VP8 ") -> bytes:
    return b"RIFF\x24\x00\x00\x00WEBP" + chunk + b"\x18\x00\x00\x00\x00\x00\x00\x00"


def _valid_pdf_bytes(version: bytes = b"1.4", body: bytes = b"") -> bytes:
    return b"%PDF-" + version + b"\n1 0 obj\n<<>>\nendobj\n" + body + b"\n%%EOF\n"


def _make_sqlite_db():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    sf = sessionmaker(bind=engine)
    return engine, sf


def _seed_refund_graph(db) -> tuple[Customer, RefundRequest]:
    cust = Customer(name="Evidence Owner", email="evidence.owner@example.com")
    db.add(cust)
    db.flush()

    order = Order(customer_id=cust.customer_id, total_amount=Decimal("100.000"))
    db.add(order)
    db.flush()

    txn = PaymentTransaction(
        order_id=order.order_id,
        payment_amount=Decimal("100.000"),
        payment_status="completed",
        payment_method="mock_card",
        currency="INR",
    )
    db.add(txn)
    db.flush()

    refund = RefundRequest(
        order_id=order.order_id,
        transaction_id=txn.transaction_id,
        refund_amount=Decimal("50.000"),
        refund_reason="Damaged packaging on arrival",
        refund_status="awaiting_evidence",
    )
    db.add(refund)
    db.commit()
    return cust, refund


def test_sanitize_evidence_filename_strips_paths_and_normalizes():
    safe_name, ext = sanitize_evidence_filename(r"..\..\secret folder\Receipt Photo (1).JPEG")
    assert safe_name == "Receipt_Photo_1.jpeg"
    assert ext == ".jpeg"

    posix_name, ext2 = sanitize_evidence_filename("/tmp/../uploads/---$$$.png")
    assert posix_name == "evidence.png"
    assert ext2 == ".png"

    long_stem = "a" * 300
    trunc_name, ext3 = sanitize_evidence_filename(f"{long_stem}.pdf")
    assert ext3 == ".pdf"
    assert len(trunc_name) <= 255
    assert trunc_name.endswith(".pdf")


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "photo\x00.png",
        "noextension",
        ".png",
        "payload.svg",
        "page.html",
        "archive.zip",
        "script.exe",
        "../",
    ],
)
def test_sanitize_evidence_filename_rejects_invalid_and_unsupported(bad_name: str):
    with pytest.raises(EvidenceValidationError):
        sanitize_evidence_filename(bad_name)


@pytest.mark.parametrize(
    ("filename", "payload", "expected_mime"),
    [
        ("photo.png", _valid_png_bytes(), "image/png"),
        ("photo.jpg", _valid_jpeg_bytes(), "image/jpeg"),
        ("photo.jpeg", _valid_jpeg_bytes(), "image/jpeg"),
        ("photo.webp", _valid_webp_bytes(b"VP8L"), "image/webp"),
        ("invoice.pdf", _valid_pdf_bytes(b"1.7"), "application/pdf"),
        ("invoice2.pdf", _valid_pdf_bytes(b"2.0"), "application/pdf"),
    ],
)
def test_validate_evidence_file_accepts_valid_signatures_and_computes_sha256(
    filename: str, payload: bytes, expected_mime: str
):
    result = validate_evidence_file(filename=filename, content=payload)
    assert result.content_type == expected_mime
    assert result.size_bytes == len(payload)
    assert result.sha256_hash == hashlib.sha256(payload).hexdigest()
    assert result.file_bytes == payload


@pytest.mark.parametrize(
    ("filename", "payload", "expected_code"),
    [
        ("empty.png", b"", "EMPTY_FILE"),
        ("tiny.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\x00FAKE", "INVALID_FILE_SIGNATURE"),
        ("truncated.jpg", b"\xff\xd8\xff\xe0\x00\x10JFIF", "INVALID_FILE_SIGNATURE"),
        ("bad_webp.webp", b"RIFF\x00\x00\x00\x00WEBPNOPE1234", "INVALID_FILE_SIGNATURE"),
        ("bad_pdf.pdf", b"%PDF-1.4\n1 0 obj\n", "INVALID_FILE_SIGNATURE"),
        ("html_as_pdf.pdf", b"<html><script>alert(1)</script></html>%%EOF", "INVALID_FILE_SIGNATURE"),
        ("svg_as_png.png", b"<svg onload=alert(1)></svg>", "INVALID_FILE_SIGNATURE"),
        ("pdf_as_png.png", _valid_pdf_bytes(), "CONTENT_EXTENSION_MISMATCH"),
        ("png_as_jpg.jpg", _valid_png_bytes(), "CONTENT_EXTENSION_MISMATCH"),
    ],
)
def test_validate_evidence_file_rejects_spoofed_and_corrupted_payloads(
    filename: str, payload: bytes, expected_code: str
):
    with pytest.raises(EvidenceValidationError) as exc_info:
        validate_evidence_file(filename=filename, content=payload)
    assert exc_info.value.error_code == expected_code


def test_detect_evidence_content_type_rejects_empty_and_unknown_signatures():
    with pytest.raises(EvidenceValidationError) as exc_empty:
        detect_evidence_content_type(b"")
    assert exc_empty.value.error_code == "EMPTY_FILE"

    with pytest.raises(EvidenceValidationError) as exc_bad:
        detect_evidence_content_type(b"MZ\x90\x00not-an-image")
    assert exc_bad.value.error_code == "INVALID_FILE_SIGNATURE"


def test_validate_evidence_file_enforces_5mb_boundary():
    assert DEFAULT_MAX_EVIDENCE_FILE_BYTES == 5_242_880

    prefix = _valid_png_bytes()
    exact_limit = prefix + (b"\x00" * (DEFAULT_MAX_EVIDENCE_FILE_BYTES - len(prefix)))
    validated = validate_evidence_file(filename="exact_5mb.png", content=exact_limit)
    assert validated.size_bytes == DEFAULT_MAX_EVIDENCE_FILE_BYTES

    over_limit = exact_limit + b"\x00"
    with pytest.raises(EvidenceValidationError) as exc_info:
        validate_evidence_file(filename="too_big.png", content=over_limit)
    assert exc_info.value.error_code == "FILE_TOO_LARGE"


def test_settings_and_schema_guard_include_evidence_configuration():
    assert "evidence_attachments" in REQUIRED_APPLICATION_TABLES
    assert get_expected_alembic_heads() == ("a7b8c9d0e1f2",)

    cfg = Settings(
        POSTGRES_DB="test_db",
        POSTGRES_USER="test_user",
        POSTGRES_PASSWORD="StrongPassword123!",
        GROQ_API_KEY="mock-key",
    )
    assert cfg.MAX_EVIDENCE_FILE_BYTES == 5_242_880
    assert cfg.MAX_EVIDENCE_FILES_PER_REFUND == 5

    with pytest.raises(ValueError, match="MAX_EVIDENCE_FILE_BYTES"):
        Settings(
            POSTGRES_DB="test_db",
            POSTGRES_USER="test_user",
            POSTGRES_PASSWORD="StrongPassword123!",
            GROQ_API_KEY="mock-key",
            MAX_EVIDENCE_FILE_BYTES=5_242_881,
        )

    with pytest.raises(ValueError, match="MAX_EVIDENCE_FILES_PER_REFUND"):
        Settings(
            POSTGRES_DB="test_db",
            POSTGRES_USER="test_user",
            POSTGRES_PASSWORD="StrongPassword123!",
            GROQ_API_KEY="mock-key",
            MAX_EVIDENCE_FILES_PER_REFUND=0,
        )

    with pytest.raises(ValueError, match="MAX_EVIDENCE_FILES_PER_REFUND"):
        Settings(
            POSTGRES_DB="test_db",
            POSTGRES_USER="test_user",
            POSTGRES_PASSWORD="StrongPassword123!",
            GROQ_API_KEY="mock-key",
            MAX_EVIDENCE_FILES_PER_REFUND=6,
        )


def test_evidence_attachment_model_constraints_deferred_and_fk_behavior():
    engine, sf = _make_sqlite_db()
    db = sf()
    try:
        cust, refund = _seed_refund_graph(db)
        customer_id = cust.customer_id
        refund_id = refund.refund_id
        validated = validate_evidence_file(filename="damage.png", content=_valid_png_bytes(b"IMGDATA"))

        att = EvidenceAttachment(
            refund_id=refund_id,
            customer_id=customer_id,
            filename=validated.sanitized_filename,
            content_type=validated.content_type,
            size_bytes=validated.size_bytes,
            sha256_hash=validated.sha256_hash,
            file_content=validated.file_bytes,
        )
        db.add(att)
        db.commit()
        att_id = att.attachment_id
        db.expunge_all()

        # Verify file_content is deferred by default when querying metadata
        loaded = db.query(EvidenceAttachment).filter(EvidenceAttachment.attachment_id == att_id).one()
        assert "file_content" in sa_inspect(loaded).unloaded
        assert loaded.filename == "damage.png"
        assert loaded.content_type == "image/png"
        assert loaded.uploaded_at is not None
        assert loaded.file_content == validated.file_bytes
        assert "file_content" not in sa_inspect(loaded).unloaded

        # Duplicate SHA-256 on same refund is rejected by UniqueConstraint
        dup = EvidenceAttachment(
            refund_id=refund_id,
            customer_id=customer_id,
            filename="copy.png",
            content_type="image/png",
            size_bytes=validated.size_bytes,
            sha256_hash=validated.sha256_hash,
            file_content=validated.file_bytes,
        )
        db.add(dup)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Size > 5 MB rejected by DB CheckConstraint
        bad_size = EvidenceAttachment(
            refund_id=refund_id,
            customer_id=customer_id,
            filename="oversize.png",
            content_type="image/png",
            size_bytes=5_242_881,
            sha256_hash="b" * 64,
            file_content=_valid_png_bytes(),
        )
        db.add(bad_size)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Disallowed MIME rejected by DB CheckConstraint
        bad_mime = EvidenceAttachment(
            refund_id=refund_id,
            customer_id=customer_id,
            filename="bad.svg",
            content_type="image/svg+xml",
            size_bytes=10,
            sha256_hash="c" * 64,
            file_content=b"<svg></svg>",
        )
        db.add(bad_mime)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Nonexistent foreign keys rejected by DB FK constraints
        bad_fk = EvidenceAttachment(
            refund_id=999999,
            customer_id=customer_id,
            filename="orphan.png",
            content_type="image/png",
            size_bytes=validated.size_bytes,
            sha256_hash="d" * 64,
            file_content=validated.file_bytes,
        )
        db.add(bad_fk)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Deleting Customer while attachment exists is blocked by RESTRICT
        cust_row = db.get(Customer, customer_id)
        assert cust_row is not None
        db.delete(cust_row)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Deleting refund cascades to evidence_attachments
        refund_row = db.get(RefundRequest, refund_id)
        assert refund_row is not None
        db.delete(refund_row)
        db.commit()
        assert db.query(EvidenceAttachment).count() == 0
    finally:
        db.close()
        engine.dispose()


def test_evidence_crud_metadata_projection_never_selects_bytea_and_rolls_back_atomically(
    monkeypatch,
):
    engine, sf = _make_sqlite_db()
    executed_sql: list[str] = []

    @event.listens_for(engine, "before_cursor_execute")
    def _capture_sql(_conn, _cursor, statement, _parameters, _context, _executemany):
        executed_sql.append(statement)

    db = sf()
    try:
        cust, refund = _seed_refund_graph(db)
        cust_id = cust.customer_id
        refund_id = refund.refund_id

        # 5 distinct uploads succeed and record atomic audit events
        for idx in range(5):
            vf = validate_evidence_file(
                filename=f"photo_{idx}.png",
                content=_valid_png_bytes(f"ITEM-{idx}".encode("ascii")),
            )
            meta = create_evidence_attachment(
                db,
                refund_id=refund_id,
                customer_id=cust_id,
                validated_file=vf,
            )
            assert meta.refund_id == refund_id
            assert meta.customer_id == cust_id
            assert meta.filename == f"photo_{idx}.png"

        # 6th distinct upload is rejected cleanly without audit or attachment insertion
        sixth = validate_evidence_file(filename="photo_5.png", content=_valid_png_bytes(b"ITEM-5"))
        with pytest.raises(EvidenceAttachmentLimitExceededError):
            create_evidence_attachment(
                db,
                refund_id=refund_id,
                customer_id=cust_id,
                validated_file=sixth,
            )

        # Duplicate SHA-256 rejected
        dup = validate_evidence_file(filename="copy.png", content=_valid_png_bytes(b"ITEM-0"))
        with pytest.raises(DuplicateEvidenceAttachmentError):
            create_evidence_attachment(
                db,
                refund_id=refund_id,
                customer_id=cust_id,
                validated_file=dup,
            )

        # Metadata listing must NEVER project file_content
        executed_sql.clear()
        items = list_evidence_attachment_metadata(db, refund_id=refund_id)
        assert len(items) == 5
        assert len(executed_sql) == 1
        assert "file_content" not in executed_sql[0].lower()

        assert (
            db.query(AuditLog)
            .filter(
                AuditLog.refund_id == refund_id,
                AuditLog.event_type == "EVIDENCE_ATTACHMENT_UPLOADED",
            )
            .count()
            == 5
        )

        # Simulated commit failure must roll back BOTH attachment and audit row
        refund_row = db.get(RefundRequest, refund_id)
        assert refund_row is not None
        refund_row.refund_status = "rejected"
        db.commit()
        with pytest.raises(InvalidEvidenceStateError):
            create_evidence_attachment(
                db,
                refund_id=refund_id,
                customer_id=cust_id,
                validated_file=sixth,
            )
        refund_row = db.get(RefundRequest, refund_id)
        assert refund_row is not None
        refund_row.refund_status = "awaiting_evidence"
        db.commit()

        extra_refund = RefundRequest(
            order_id=refund_row.order_id,
            transaction_id=refund_row.transaction_id,
            refund_amount=Decimal("10.000"),
            refund_reason="Rollback atomicity check",
            refund_status="awaiting_evidence",
        )
        # Use a distinct transaction row so uq_active_refund_per_transaction is respected
        txn2 = PaymentTransaction(
            order_id=refund_row.order_id,
            payment_amount=Decimal("20.000"),
            payment_status="completed",
            payment_method="mock_card",
            currency="INR",
        )
        db.add(txn2)
        db.flush()
        extra_refund.transaction_id = txn2.transaction_id
        db.add(extra_refund)
        db.commit()
        extra_refund_id = extra_refund.refund_id

        from sqlalchemy.exc import OperationalError as SAOperationalError

        def _fail_commit():
            raise SAOperationalError("COMMIT", {}, Exception("simulated commit outage"))

        monkeypatch.setattr(db, "commit", _fail_commit)
        with pytest.raises(SAOperationalError):
            create_evidence_attachment(
                db,
                refund_id=extra_refund_id,
                customer_id=cust_id,
                validated_file=sixth,
            )
        monkeypatch.undo()

        assert db.query(EvidenceAttachment).filter(EvidenceAttachment.refund_id == extra_refund_id).count() == 0
        assert db.query(AuditLog).filter(AuditLog.refund_id == extra_refund_id).count() == 0
    finally:
        db.close()
        engine.dispose()
