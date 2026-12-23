from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import SQLAlchemyError

from src.services import notification_service as notif_mod
from src.services.notification_service import (
    ALLOWED_NOTIFICATION_EVENTS,
    MockEmailNotificationProvider,
    NotificationProviderError,
    NotificationRequest,
    get_notification_by_id,
    get_notifications_by_refund_id,
    send_refund_notification,
)


def test_unit_mock_email_provider_outcomes():
    req = NotificationRequest(
        refund_id=1,
        event_type="REFUND_REQUEST_RECEIVED",
        idempotency_key="refund:1:event:REFUND_REQUEST_RECEIVED",
        recipient="customer@example.com",
        subject="Refund Request Received (#1)",
        message="We received your request.",
    )

    ok = MockEmailNotificationProvider(outcome="success").send_email(req)
    assert ok.success is True
    assert ok.provider_status == "delivered"
    assert ok.provider_reference == "MOCK-EMAIL-1-REFUND_REQUEST_RECEIVED"

    fail = MockEmailNotificationProvider(outcome="failure", failure_reason="Mailbox full").send_email(req)
    assert fail.success is False
    assert fail.provider_status == "failed"
    assert fail.failure_reason == "Mailbox full"

    unk = MockEmailNotificationProvider(outcome="unknown").send_email(req)
    assert unk.success is False
    assert unk.provider_status == "unknown"

    with pytest.raises(NotificationProviderError, match="SMTP timeout"):
        MockEmailNotificationProvider(outcome="exception", exception_message="SMTP timeout").send_email(req)


def test_unit_validation_and_missing_email(monkeypatch):
    db = MagicMock()
    provider = MockEmailNotificationProvider(outcome="success")

    with pytest.raises(ValueError, match="refund_id"):
        send_refund_notification(db, 0, "REFUND_REQUEST_RECEIVED", provider=provider)

    with pytest.raises(ValueError, match="attempt_number"):
        send_refund_notification(db, 1, "REFUND_REQUEST_RECEIVED", provider=provider, attempt_number=0)

    with pytest.raises(ValueError, match="Unsupported notification event"):
        send_refund_notification(db, 1, "INVALID_EVENT", provider=provider)

    monkeypatch.setattr(notif_mod, "get_refund_by_id", lambda *_args: None)
    with pytest.raises(ValueError, match="does not exist"):
        send_refund_notification(db, 1, "REFUND_REQUEST_RECEIVED", provider=provider)

    monkeypatch.setattr(
        notif_mod,
        "get_refund_by_id",
        lambda *_args: SimpleNamespace(
            refund_id=1,
            order_id=10,
            refund_amount=Decimal("100.00"),
            refund_status="pending",
        ),
    )
    monkeypatch.setattr(
        notif_mod,
        "get_order_by_id",
        lambda *_args: SimpleNamespace(order_id=10, customer_id=5),
    )
    monkeypatch.setattr(
        notif_mod,
        "get_customer_by_id",
        lambda *_args: SimpleNamespace(customer_id=5, name="Alice", email="   "),
    )
    audits: list[str] = []
    monkeypatch.setattr(
        notif_mod,
        "record_audit_event",
        lambda _db, event_type, **_kwargs: audits.append(event_type),
    )

    with pytest.raises(ValueError, match="valid notification email"):
        send_refund_notification(db, 1, "REFUND_REQUEST_RECEIVED", provider=provider)

    assert audits == ["CUSTOMER_NOTIFICATION_FAILED"]
    assert provider.sent_requests == []


def test_unit_templates_do_not_promise_settlement_or_leak_internal_details():
    for event in ALLOWED_NOTIFICATION_EVENTS:
        subject, body = notif_mod._render_email_content(
            customer_name="Alice",
            refund_id=42,
            order_id=99,
            refund_amount=Decimal("199.50"),
            event_type=event,
        )
        assert subject
        assert "business days" not in body.lower()
        assert "reviewer" not in body.lower()
        assert "fraud" not in body.lower()
        assert "admin_01" not in body.lower()


def test_unit_history_validation_and_sqlalchemy_rollback(monkeypatch):
    db = MagicMock()
    with pytest.raises(ValueError, match="notification_id"):
        get_notification_by_id(db, 0)
    with pytest.raises(ValueError, match="refund_id"):
        get_notifications_by_refund_id(db, 0)

    monkeypatch.setattr(
        notif_mod,
        "get_refund_by_id",
        lambda *_args: (_ for _ in ()).throw(SQLAlchemyError("db fail")),
    )
    with pytest.raises(SQLAlchemyError):
        send_refund_notification(db, 1, "REFUND_REQUEST_RECEIVED")
    db.rollback.assert_called_once()
