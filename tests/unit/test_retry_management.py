from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import SQLAlchemyError

from src.services import retry_management as retry_mod
from src.services.approval_service import ApprovalVerificationResult
from src.services.idempotency_service import ExecutionIdempotencyResult
from src.services.payment_gateway import (
    MockPaymentGateway,
    PaymentExecutionResult,
)
from src.services.refund_status import RefundStatusTransitionResult
from src.services.retry_management import process_refund_with_retry


def _mock_db_with_refund(refund_obj):
    db = MagicMock()
    query = db.query.return_value
    filtered = query.filter.return_value
    locked = filtered.with_for_update.return_value
    locked.first.return_value = refund_obj
    filtered.first.return_value = refund_obj
    return db


def test_unit_retry_input_and_authorization_guards():
    db = MagicMock()
    gw = MockPaymentGateway(outcome="success")

    with pytest.raises(ValueError, match="refund_id"):
        process_refund_with_retry(db, 0, authorizer=lambda _: True, gateway=gw)

    with pytest.raises(PermissionError, match="AI or automated actors"):
        process_refund_with_retry(
            db,
            1,
            authorizer=lambda _: True,
            gateway=gw,
            actor_id="vira_ai",
        )

    with pytest.raises(PermissionError, match="authorization callback is required"):
        process_refund_with_retry(db, 1, authorizer=None, gateway=gw)

    assert gw.invocations == []


def test_unit_first_attempt_success_and_definite_failure_progression(monkeypatch):
    refund = SimpleNamespace(
        refund_id=20,
        order_id=1,
        transaction_id=2,
        refund_amount=Decimal("200.00"),
        refund_status="approved",
    )
    db = _mock_db_with_refund(refund)
    audits: list[str] = []

    monkeypatch.setattr(
        retry_mod,
        "verify_authorized_approval",
        lambda *_args, **_kwargs: ApprovalVerificationResult(
            is_authorized=True,
            refund_id=20,
            approval_id=1,
            reviewer_id="admin_01",
            decision="approved",
            reason="ok",
        ),
    )
    monkeypatch.setattr(retry_mod, "get_audit_logs_by_refund_id", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        retry_mod,
        "record_audit_event",
        lambda _db, event_type, **_kwargs: audits.append(event_type),
    )
    monkeypatch.setattr(
        retry_mod,
        "transition_refund_status",
        lambda _db, refund_id, target_status, **_kwargs: RefundStatusTransitionResult(
            refund_id=refund_id,
            previous_status="failed",
            new_status=target_status,
            changed=True,
        ),
    )

    # Attempt 1 succeeds -> no retry.
    monkeypatch.setattr(retry_mod, "get_payment_attempts_by_refund_id", lambda *_args: [])
    monkeypatch.setattr(
        retry_mod,
        "check_execution_idempotency",
        lambda *_args, **_kwargs: ExecutionIdempotencyResult(
            can_execute=True,
            refund_id=20,
            refund_status="approved",
            next_attempt_number=1,
            reason="ok",
        ),
    )
    monkeypatch.setattr(
        retry_mod,
        "execute_refund_payment",
        lambda *_args, **_kwargs: PaymentExecutionResult(
            refund_id=20,
            attempt_id=10,
            attempt_number=1,
            execution_status="succeeded",
            refund_status="executed",
            gateway_reference="MOCK-REF-20-ATT-1",
            message="ok",
        ),
    )
    res_ok = process_refund_with_retry(db, 20, authorizer=lambda _: True)
    assert res_ok.retry_status == "succeeded"
    assert res_ok.attempts_used == 1
    assert res_ok.next_attempt_number is None
    assert res_ok.requires_manual_reconciliation is False

    # Attempt 1 definite failure -> retry_available (next = 2).
    monkeypatch.setattr(
        retry_mod,
        "execute_refund_payment",
        lambda *_args, **_kwargs: PaymentExecutionResult(
            refund_id=20,
            attempt_id=10,
            attempt_number=1,
            execution_status="failed",
            refund_status="failed",
            failure_reason="Declined",
            message="failed",
        ),
    )
    res_fail_1 = process_refund_with_retry(db, 20, authorizer=lambda _: True)
    assert res_fail_1.retry_status == "retry_available"
    assert res_fail_1.attempts_used == 1
    assert res_fail_1.next_attempt_number == 2
    assert res_fail_1.requires_manual_reconciliation is False
    assert "PAYMENT_RETRY_ELIGIBLE" in audits

    # Attempt 3 definite failure -> exhausted + manual reconciliation required.
    refund.refund_status = "failed"
    monkeypatch.setattr(
        retry_mod,
        "get_payment_attempts_by_refund_id",
        lambda *_args: [
            SimpleNamespace(attempt_status="failed"),
            SimpleNamespace(attempt_status="failed"),
        ],
    )
    monkeypatch.setattr(
        retry_mod,
        "check_execution_idempotency",
        lambda *_args, **_kwargs: ExecutionIdempotencyResult(
            can_execute=True,
            refund_id=20,
            refund_status="failed",
            next_attempt_number=3,
            reason="ok",
        ),
    )
    monkeypatch.setattr(
        retry_mod,
        "execute_refund_payment",
        lambda *_args, **_kwargs: PaymentExecutionResult(
            refund_id=20,
            attempt_id=12,
            attempt_number=3,
            execution_status="failed",
            refund_status="failed",
            failure_reason="Declined again",
            message="failed",
        ),
    )
    res_fail_3 = process_refund_with_retry(db, 20, authorizer=lambda _: True)
    assert res_fail_3.retry_status == "exhausted"
    assert res_fail_3.attempts_used == 3
    assert res_fail_3.refund_status == "manual_reconciliation"
    assert res_fail_3.requires_manual_reconciliation is True
    assert "PAYMENT_RETRY_EXHAUSTED" in audits
    assert "MANUAL_RECONCILIATION_REQUIRED" in audits


def test_unit_unknown_outcome_and_gateway_exception_block_retry(monkeypatch):
    refund = SimpleNamespace(
        refund_id=21,
        order_id=1,
        transaction_id=2,
        refund_amount=Decimal("200.00"),
        refund_status="failed",
    )
    db = _mock_db_with_refund(refund)
    audits: list[str] = []

    monkeypatch.setattr(
        retry_mod,
        "verify_authorized_approval",
        lambda *_args, **_kwargs: ApprovalVerificationResult(
            is_authorized=True,
            refund_id=21,
            approval_id=1,
            reviewer_id="admin_01",
            decision="approved",
            reason="ok",
        ),
    )
    monkeypatch.setattr(
        retry_mod,
        "record_audit_event",
        lambda _db, event_type, **_kwargs: audits.append(event_type),
    )
    monkeypatch.setattr(
        retry_mod,
        "transition_refund_status",
        lambda _db, refund_id, target_status, **_kwargs: RefundStatusTransitionResult(
            refund_id=refund_id,
            previous_status="failed",
            new_status=target_status,
            changed=True,
        ),
    )

    # Pre-existing unknown attempt status must NOT invoke execute_refund_payment.
    monkeypatch.setattr(
        retry_mod,
        "get_payment_attempts_by_refund_id",
        lambda *_args: [SimpleNamespace(attempt_status="unknown")],
    )
    monkeypatch.setattr(retry_mod, "get_audit_logs_by_refund_id", lambda *_args, **_kwargs: [])
    called = []
    monkeypatch.setattr(
        retry_mod,
        "execute_refund_payment",
        lambda *_args, **_kwargs: called.append(True),
    )

    res_unknown = process_refund_with_retry(db, 21, authorizer=lambda _: True)
    assert res_unknown.retry_status == "manual_reconciliation_required"
    assert res_unknown.requires_manual_reconciliation is True
    assert res_unknown.refund_status == "manual_reconciliation"
    assert called == []
    assert "UNKNOWN_PAYMENT_OUTCOME_DETECTED" in audits

    # Gateway exception (execution_status="error") on attempt 1 routes to manual reconciliation.
    refund.refund_status = "approved"
    monkeypatch.setattr(retry_mod, "get_payment_attempts_by_refund_id", lambda *_args: [])
    monkeypatch.setattr(
        retry_mod,
        "check_execution_idempotency",
        lambda *_args, **_kwargs: ExecutionIdempotencyResult(
            can_execute=True,
            refund_id=21,
            refund_status="approved",
            next_attempt_number=1,
            reason="ok",
        ),
    )
    monkeypatch.setattr(
        retry_mod,
        "execute_refund_payment",
        lambda *_args, **_kwargs: PaymentExecutionResult(
            refund_id=21,
            attempt_id=50,
            attempt_number=1,
            execution_status="error",
            refund_status="failed",
            failure_reason="PaymentGatewayError: Simulated mock gateway timeout",
            message="error",
        ),
    )
    res_exc = process_refund_with_retry(db, 21, authorizer=lambda _: True)
    assert res_exc.retry_status == "manual_reconciliation_required"
    assert res_exc.requires_manual_reconciliation is True
    assert res_exc.refund_status == "manual_reconciliation"


def test_unit_sqlalchemy_error_rolls_back(monkeypatch):
    refund = SimpleNamespace(
        refund_id=22,
        order_id=1,
        transaction_id=2,
        refund_amount=Decimal("200.00"),
        refund_status="approved",
    )
    db = _mock_db_with_refund(refund)
    monkeypatch.setattr(
        retry_mod,
        "verify_authorized_approval",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(SQLAlchemyError("db fail")),
    )

    with pytest.raises(SQLAlchemyError):
        process_refund_with_retry(db, 22, authorizer=lambda _: True)

    db.rollback.assert_called()
