from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import SQLAlchemyError

from src.services import order_verification as order_ver_mod
from src.services import payment_verification as pay_ver_mod
from src.services.order_verification import verify_order
from src.services.payment_verification import (
    verify_order_and_payment,
    verify_payment,
)


def test_verify_order_invalid_inputs():
    db = MagicMock()
    with pytest.raises(ValueError, match="order_id"):
        verify_order(db, 0)
    with pytest.raises(ValueError, match="customer_id"):
        verify_order(db, 1, customer_id=0)


def test_verify_order_success_and_failures(monkeypatch):
    db = MagicMock()

    monkeypatch.setattr(order_ver_mod, "get_order_by_id", lambda _db, _oid: None)
    missing = verify_order(db, 10, customer_id=1)
    assert missing.is_verified is False
    assert missing.failure_code == "ORDER_NOT_FOUND"
    assert missing.checks["order_exists"] is False

    fake_order = SimpleNamespace(order_id=10, customer_id=1, total_amount=Decimal("250.00"))
    monkeypatch.setattr(order_ver_mod, "get_order_by_id", lambda _db, _oid: fake_order)
    monkeypatch.setattr(order_ver_mod, "get_customer_by_id", lambda _db, _cid: None)
    no_cust = verify_order(db, 10, customer_id=1)
    assert no_cust.is_verified is False
    assert no_cust.failure_code == "CUSTOMER_NOT_FOUND"

    fake_customer = SimpleNamespace(customer_id=1, name="Alice", email="alice@example.com")
    monkeypatch.setattr(order_ver_mod, "get_customer_by_id", lambda _db, _cid: fake_customer)

    mismatch = verify_order(db, 10, customer_id=2)
    assert mismatch.is_verified is False
    assert mismatch.failure_code == "CUSTOMER_MISMATCH"
    assert mismatch.checks["customer_ownership"] is False

    ok = verify_order(db, 10, customer_id=1)
    assert ok.is_verified is True
    assert ok.failure_code is None
    assert ok.total_amount == Decimal("250.00")
    assert all(ok.checks.values())


def test_verify_order_db_error_propagates(monkeypatch):
    db = MagicMock()

    def _boom(_db, _oid):
        raise SQLAlchemyError("connection lost")

    monkeypatch.setattr(order_ver_mod, "get_order_by_id", _boom)
    with pytest.raises(SQLAlchemyError):
        verify_order(db, 1)


def test_verify_payment_invalid_inputs():
    db = MagicMock()
    with pytest.raises(ValueError, match="transaction_id"):
        verify_payment(db, 0, 1)
    with pytest.raises(ValueError, match="order_id"):
        verify_payment(db, 1, 0)
    with pytest.raises(ValueError, match="refund_amount"):
        verify_payment(db, 1, 1, refund_amount=Decimal("0.00"))


def test_verify_payment_rules(monkeypatch):
    db = MagicMock()

    monkeypatch.setattr(pay_ver_mod, "get_order_by_id", lambda _db, _oid: None)
    no_order = verify_payment(db, 5, 10)
    assert no_order.is_verified is False
    assert no_order.failure_code == "ORDER_NOT_FOUND"

    fake_order = SimpleNamespace(order_id=10, customer_id=1, total_amount=Decimal("500.00"))
    monkeypatch.setattr(pay_ver_mod, "get_order_by_id", lambda _db, _oid: fake_order)
    monkeypatch.setattr(pay_ver_mod, "get_payment_by_id", lambda _db, _tid: None)
    no_pay = verify_payment(db, 5, 10)
    assert no_pay.is_verified is False
    assert no_pay.failure_code == "PAYMENT_NOT_FOUND"

    wrong_order_payment = SimpleNamespace(
        transaction_id=5,
        order_id=99,
        payment_amount=Decimal("500.00"),
        payment_status="completed",
        payment_method="UPI",
    )
    monkeypatch.setattr(pay_ver_mod, "get_payment_by_id", lambda _db, _tid: wrong_order_payment)
    order_mismatch = verify_payment(db, 5, 10)
    assert order_mismatch.is_verified is False
    assert order_mismatch.failure_code == "PAYMENT_ORDER_MISMATCH"

    for bad_status in ("pending", "failed", "refunded"):
        bad_status_payment = SimpleNamespace(
            transaction_id=5,
            order_id=10,
            payment_amount=Decimal("500.00"),
            payment_status=bad_status,
            payment_method="UPI",
        )
        monkeypatch.setattr(pay_ver_mod, "get_payment_by_id", lambda _db, _tid, p=bad_status_payment: p)
        res = verify_payment(db, 5, 10)
        assert res.is_verified is False
        assert res.failure_code == "INVALID_PAYMENT_STATUS"

    zero_payment = SimpleNamespace(
        transaction_id=5,
        order_id=10,
        payment_amount=Decimal("0.00"),
        payment_status="completed",
        payment_method="UPI",
    )
    monkeypatch.setattr(pay_ver_mod, "get_payment_by_id", lambda _db, _tid: zero_payment)
    assert verify_payment(db, 5, 10).failure_code == "INVALID_PAYMENT_AMOUNT"

    over_payment = SimpleNamespace(
        transaction_id=5,
        order_id=10,
        payment_amount=Decimal("600.00"),
        payment_status="completed",
        payment_method="UPI",
    )
    monkeypatch.setattr(pay_ver_mod, "get_payment_by_id", lambda _db, _tid: over_payment)
    assert verify_payment(db, 5, 10).failure_code == "PAYMENT_AMOUNT_EXCEEDS_ORDER"

    partial_payment = SimpleNamespace(
        transaction_id=5,
        order_id=10,
        payment_amount=Decimal("300.00"),
        payment_status="completed",
        payment_method="UPI",
    )
    monkeypatch.setattr(pay_ver_mod, "get_payment_by_id", lambda _db, _tid: partial_payment)
    partial_ok = verify_payment(db, 5, 10, refund_amount=Decimal("200.00"))
    assert partial_ok.is_verified is True
    assert partial_ok.matches_order_total is False

    exact_required = verify_payment(db, 5, 10, require_exact_order_amount=True)
    assert exact_required.is_verified is False
    assert exact_required.failure_code == "PAYMENT_ORDER_AMOUNT_MISMATCH"

    over_refund = verify_payment(db, 5, 10, refund_amount=Decimal("350.00"))
    assert over_refund.is_verified is False
    assert over_refund.failure_code == "REFUND_AMOUNT_EXCEEDS_PAYMENT"


def test_verify_order_and_payment_flow(monkeypatch):
    db = MagicMock()
    fake_customer = SimpleNamespace(customer_id=1, name="Alice", email="alice@example.com")
    fake_order = SimpleNamespace(order_id=10, customer_id=1, total_amount=Decimal("500.00"))
    fake_payment = SimpleNamespace(
        transaction_id=5,
        order_id=10,
        payment_amount=Decimal("500.00"),
        payment_status="completed",
        payment_method="card",
    )

    monkeypatch.setattr(order_ver_mod, "get_order_by_id", lambda _db, _oid: fake_order)
    monkeypatch.setattr(order_ver_mod, "get_customer_by_id", lambda _db, _cid: fake_customer)
    monkeypatch.setattr(pay_ver_mod, "get_order_by_id", lambda _db, _oid: fake_order)
    monkeypatch.setattr(pay_ver_mod, "get_payment_by_id", lambda _db, _tid: fake_payment)

    early_fail = verify_order_and_payment(db, order_id=10, transaction_id=5, customer_id=999)
    assert early_fail.is_verified is False
    assert early_fail.failure_code == "CUSTOMER_MISMATCH"
    assert early_fail.payment_verification is None

    success = verify_order_and_payment(
        db,
        order_id=10,
        transaction_id=5,
        customer_id=1,
        refund_amount=Decimal("500.00"),
        require_exact_order_amount=True,
    )
    assert success.is_verified is True
    assert success.failure_code is None
    assert success.order_verification.is_verified is True
    assert success.payment_verification is not None
    assert success.payment_verification.is_verified is True
    assert success.payment_verification.matches_order_total is True
