from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import SQLAlchemyError

from src.services import payment_gateway as gw_mod
from src.services.approval_service import ApprovalVerificationResult
from src.services.idempotency_service import ExecutionIdempotencyResult
from src.services.payment_gateway import (
    MockPaymentGateway,
    PaymentGatewayRequest,
    execute_refund_payment,
)
from src.services.refund_status import RefundStatusTransitionResult


def _mock_db_with_refund(refund_obj):
    db = MagicMock()
    query = db.query.return_value
    filtered = query.filter.return_value
    locked = filtered.with_for_update.return_value
    locked.first.return_value = refund_obj
    filtered.first.return_value = refund_obj
    return db


def test_unit_mock_gateway_deterministic_outcomes():
    req = PaymentGatewayRequest(
        refund_id=1,
        order_id=2,
        transaction_id=3,
        amount=Decimal("150.00"),
        attempt_number=1,
    )

    ok_gw = MockPaymentGateway(outcome="success")
    ok_res = ok_gw.execute_refund(req)
    assert ok_res.success is True
    assert ok_res.gateway_reference == "MOCK-REF-1-ATT-1"

    fail_gw = MockPaymentGateway(outcome="failure", failure_reason="Insufficient funds")
    fail_res = fail_gw.execute_refund(req)
    assert fail_res.success is False
    assert fail_res.gateway_reference is None
    assert fail_res.failure_reason == "Insufficient funds"

    err_gw = MockPaymentGateway(outcome="exception", exception_message="Network timeout")
    with pytest.raises(gw_mod.PaymentGatewayError, match="Network timeout"):
        err_gw.execute_refund(req)


def test_unit_input_and_authorization_guards(monkeypatch):
    db = MagicMock()
    gw = MockPaymentGateway(outcome="success")

    with pytest.raises(ValueError, match="refund_id"):
        execute_refund_payment(db, 0, authorizer=lambda _: True, gateway=gw)

    with pytest.raises(PermissionError, match="AI or automated actors"):
        execute_refund_payment(
            db,
            1,
            authorizer=lambda _: True,
            gateway=gw,
            actor_id="vira_ai",
        )

    with pytest.raises(PermissionError, match="authorization callback is required"):
        execute_refund_payment(db, 1, authorizer=None, gateway=gw)

    assert gw.invocations == []


def test_unit_missing_refund_and_invalid_status_no_gateway_call(monkeypatch):
    gw = MockPaymentGateway(outcome="success")
    db_missing = _mock_db_with_refund(None)
    with pytest.raises(ValueError, match="does not exist"):
        execute_refund_payment(db_missing, 999, authorizer=lambda _: True, gateway=gw)

    refund_pending = SimpleNamespace(
        refund_id=10,
        order_id=1,
        transaction_id=2,
        refund_amount=Decimal("100.00"),
        refund_status="awaiting_evidence",
    )
    db_bad_status = _mock_db_with_refund(refund_pending)
    monkeypatch.setattr(
        gw_mod,
        "verify_authorized_approval",
        lambda *_args, **_kwargs: ApprovalVerificationResult(
            is_authorized=True,
            refund_id=10,
            approval_id=5,
            reviewer_id="admin_01",
            decision="approved",
            reason="ok",
        ),
    )
    monkeypatch.setattr(gw_mod, "record_audit_event", lambda *_args, **_kwargs: None)

    with pytest.raises(ValueError, match="does not permit payment execution"):
        execute_refund_payment(db_bad_status, 10, authorizer=lambda _: True, gateway=gw)

    assert gw.invocations == []


def test_unit_gateway_success_failure_and_exception_paths(monkeypatch):
    refund = SimpleNamespace(
        refund_id=12,
        order_id=3,
        transaction_id=4,
        refund_amount=Decimal("250.00"),
        refund_status="approved",
    )
    db = _mock_db_with_refund(refund)
    audits: list[str] = []

    monkeypatch.setattr(
        gw_mod,
        "verify_authorized_approval",
        lambda *_args, **_kwargs: ApprovalVerificationResult(
            is_authorized=True,
            refund_id=12,
            approval_id=8,
            reviewer_id="admin_01",
            decision="approved",
            reason="ok",
        ),
    )
    monkeypatch.setattr(
        gw_mod,
        "check_execution_idempotency",
        lambda *_args, **_kwargs: ExecutionIdempotencyResult(
            can_execute=True,
            refund_id=12,
            refund_status="approved",
            next_attempt_number=1,
            reason="ok",
        ),
    )
    monkeypatch.setattr(
        gw_mod,
        "transition_refund_status",
        lambda *_args, **_kwargs: RefundStatusTransitionResult(
            refund_id=12,
            previous_status="approved",
            new_status="executed",
            changed=True,
        ),
    )
    monkeypatch.setattr(
        gw_mod,
        "create_payment_attempt",
        lambda *_args, **_kwargs: SimpleNamespace(attempt_id=41, attempt_number=1),
    )
    attempt_updates: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        gw_mod,
        "update_payment_attempt_status",
        lambda _db, attempt_id, attempt_status, failure_reason=None: attempt_updates.append(
            (attempt_status, failure_reason)
        ),
    )
    monkeypatch.setattr(
        gw_mod,
        "record_audit_event",
        lambda _db, event_type, **_kwargs: audits.append(event_type),
    )

    ok_gw = MockPaymentGateway(outcome="success")
    ok = execute_refund_payment(db, 12, authorizer=lambda _: True, gateway=ok_gw)
    assert ok.execution_status == "succeeded"
    assert ok.refund_status == "executed"
    assert ok.gateway_reference == "MOCK-REF-12-ATT-1"
    assert len(ok_gw.invocations) == 1
    assert attempt_updates[-1] == ("succeeded", None)
    assert "PAYMENT_EXECUTION_SUCCEEDED" in audits

    fail_gw = MockPaymentGateway(outcome="failure", failure_reason="Bank declined")
    fail = execute_refund_payment(db, 12, authorizer=lambda _: True, gateway=fail_gw)
    assert fail.execution_status == "failed"
    assert fail.refund_status == "failed"
    assert fail.gateway_reference is None
    assert fail.failure_reason == "Bank declined"
    assert len(fail_gw.invocations) == 1
    assert attempt_updates[-1] == ("failed", "Bank declined")
    assert "PAYMENT_EXECUTION_FAILED" in audits

    err_gw = MockPaymentGateway(outcome="exception", exception_message="Socket reset")
    err = execute_refund_payment(db, 12, authorizer=lambda _: True, gateway=err_gw)
    assert err.execution_status == "error"
    assert err.refund_status == "failed"
    assert err.gateway_reference is None
    assert "Socket reset" in (err.failure_reason or "")
    assert len(err_gw.invocations) == 1
    assert "PAYMENT_EXECUTION_ERROR" in audits


def test_unit_sqlalchemy_error_rolls_back_and_reraises(monkeypatch):
    refund = SimpleNamespace(
        refund_id=12,
        order_id=3,
        transaction_id=4,
        refund_amount=Decimal("250.00"),
        refund_status="approved",
    )
    db = _mock_db_with_refund(refund)
    gw = MockPaymentGateway(outcome="success")

    monkeypatch.setattr(
        gw_mod,
        "verify_authorized_approval",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(SQLAlchemyError("db fail")),
    )

    with pytest.raises(SQLAlchemyError):
        execute_refund_payment(db, 12, authorizer=lambda _: True, gateway=gw)

    db.rollback.assert_called()
    assert gw.invocations == []
