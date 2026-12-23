from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.services import approval_service as approval_svc_mod
from src.services import refund_eligibility as elig_mod
from src.services.approval_service import (
    authorize_and_record_decision,
    verify_authorized_approval,
)
from src.services.order_verification import OrderVerificationResult
from src.services.payment_verification import (
    OrderPaymentVerificationResult,
    PaymentVerificationResult,
)
from src.services.refund_eligibility import evaluate_refund_eligibility
from src.services.refund_status import transition_refund_status


def _verified_order_and_payment(
    order_id: int = 10,
    transaction_id: int = 20,
    payment_amount: Decimal = Decimal("500.00"),
    payment_status: str = "completed",
) -> OrderPaymentVerificationResult:
    order_res = OrderVerificationResult(
        is_verified=True,
        message="Order verified",
        order_id=order_id,
        customer_id=1,
        total_amount=payment_amount,
        checks={"order_exists": True, "customer_exists": True, "customer_ownership": True},
    )
    pay_res = PaymentVerificationResult(
        is_verified=True,
        message="Payment verified",
        transaction_id=transaction_id,
        order_id=order_id,
        payment_order_id=order_id,
        payment_amount=payment_amount,
        order_total_amount=payment_amount,
        payment_status=payment_status,
        payment_method="UPI",
        matches_order_total=True,
        checks={
            "order_exists": True,
            "payment_exists": True,
            "payment_order_match": True,
            "payment_status_valid": True,
            "payment_amount_valid": True,
            "refund_amount_within_payment": True,
        },
    )
    return OrderPaymentVerificationResult(
        is_verified=True,
        message="Verified",
        order_verification=order_res,
        payment_verification=pay_res,
    )


def test_eligibility_missing_policy_requires_manual_review(monkeypatch):
    db = MagicMock()
    monkeypatch.setattr(
        elig_mod,
        "verify_order_and_payment",
        lambda *_args, **_kwargs: _verified_order_and_payment(),
    )
    monkeypatch.setattr(elig_mod, "get_refunds_by_order_id", lambda *_args: [])
    recorded_events: list[str] = []
    monkeypatch.setattr(
        elig_mod,
        "record_audit_event",
        lambda _db, event_type, **_kwargs: recorded_events.append(event_type),
    )

    result = evaluate_refund_eligibility(
        db,
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("200.00"),
    )

    assert result.is_eligible is False
    assert result.eligibility_status == "manual_review_required"
    assert result.requires_human_review is True
    assert result.policy_evaluated is False
    assert "POLICY_UNAVAILABLE" in result.failure_codes
    assert recorded_events == ["REFUND_ELIGIBILITY_EVALUATED"]


def test_eligibility_eligible_and_policy_violation(monkeypatch):
    db = MagicMock()
    monkeypatch.setattr(
        elig_mod,
        "verify_order_and_payment",
        lambda *_args, **_kwargs: _verified_order_and_payment(),
    )
    monkeypatch.setattr(elig_mod, "get_refunds_by_order_id", lambda *_args: [])
    monkeypatch.setattr(elig_mod, "record_audit_event", lambda *_args, **_kwargs: None)

    eligible = evaluate_refund_eligibility(
        db,
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("200.00"),
        policy_compliant=True,
    )
    assert eligible.is_eligible is True
    assert eligible.eligibility_status == "eligible"
    assert eligible.requires_human_review is True
    assert eligible.policy_evaluated is True
    assert eligible.failure_codes == []

    violated = evaluate_refund_eligibility(
        db,
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("200.00"),
        policy_compliant=False,
        policy_reason="Outside return policy",
    )
    assert violated.is_eligible is False
    assert violated.eligibility_status == "ineligible"
    assert violated.requires_human_review is False
    assert violated.failure_codes == ["POLICY_VIOLATION"]


def test_eligibility_ineligible_verification_and_history_cases(monkeypatch):
    db = MagicMock()
    monkeypatch.setattr(elig_mod, "record_audit_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(elig_mod, "get_refund_by_id", lambda *_args: None)

    failed_ver = OrderPaymentVerificationResult(
        is_verified=False,
        failure_code="INVALID_PAYMENT_STATUS",
        message="Payment transaction is pending",
        order_verification=OrderVerificationResult(
            is_verified=True,
            message="ok",
            order_id=10,
        ),
        payment_verification=PaymentVerificationResult(
            is_verified=False,
            failure_code="INVALID_PAYMENT_STATUS",
            message="Payment transaction is pending",
            transaction_id=20,
            order_id=10,
        ),
    )
    monkeypatch.setattr(
        elig_mod,
        "verify_order_and_payment",
        lambda *_args, **_kwargs: failed_ver,
    )
    invalid_pay = evaluate_refund_eligibility(
        db,
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("100.00"),
    )
    assert invalid_pay.is_eligible is False
    assert invalid_pay.eligibility_status == "ineligible"
    assert invalid_pay.failure_codes == ["INVALID_PAYMENT_STATUS"]

    # Exceeds payment amount
    exceed_ver = OrderPaymentVerificationResult(
        is_verified=False,
        failure_code="REFUND_AMOUNT_EXCEEDS_PAYMENT",
        message="Requested refund exceeds payment",
        order_verification=OrderVerificationResult(is_verified=True, message="ok", order_id=10),
        payment_verification=None,
    )
    monkeypatch.setattr(
        elig_mod,
        "verify_order_and_payment",
        lambda *_args, **_kwargs: exceed_ver,
    )
    exceed = evaluate_refund_eligibility(
        db,
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("900.00"),
    )
    assert exceed.eligibility_status == "ineligible"
    assert exceed.failure_codes == ["REFUND_AMOUNT_EXCEEDS_PAYMENT"]

    # Existing active refund history blocks duplicate
    monkeypatch.setattr(
        elig_mod,
        "verify_order_and_payment",
        lambda *_args, **_kwargs: _verified_order_and_payment(),
    )
    monkeypatch.setattr(
        elig_mod,
        "get_refunds_by_order_id",
        lambda *_args: [
            SimpleNamespace(
                refund_id=99,
                transaction_id=20,
                refund_amount=Decimal("300.00"),
                refund_status="pending",
            )
        ],
    )
    dup_hist = evaluate_refund_eligibility(
        db,
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("200.00"),
        policy_compliant=True,
    )
    assert dup_hist.eligibility_status == "ineligible"
    assert dup_hist.failure_codes == ["DUPLICATE_REFUND_EXISTS"]


def test_eligibility_invalid_arguments():
    db = MagicMock()
    with pytest.raises(ValueError, match="refund_amount"):
        evaluate_refund_eligibility(db, 1, 1, Decimal("0.00"))
    with pytest.raises(ValueError, match="refund_id"):
        evaluate_refund_eligibility(db, 1, 1, Decimal("10.00"), refund_id=0)


def test_transition_invalid_arguments():
    db = MagicMock()
    with pytest.raises(ValueError, match="refund_id"):
        transition_refund_status(db, 0, "under_review")
    with pytest.raises(ValueError, match="Unknown target refund status"):
        transition_refund_status(db, 1, "made_up_status")


def test_authorization_fail_closed_and_ai_rejection(monkeypatch):
    db = MagicMock()
    monkeypatch.setattr(approval_svc_mod, "get_refund_by_id", lambda *_args: None)

    with pytest.raises(PermissionError, match="Backend reviewer authorization callback"):
        verify_authorized_approval(db, refund_id=1, authorizer=None)

    with pytest.raises(PermissionError, match="AI or automated actors"):
        authorize_and_record_decision(
            db,
            refund_id=1,
            reviewer_id="vira_ai",
            decision="approved",
            authorizer=lambda _: True,
        )

    with pytest.raises(PermissionError, match="not authorized"):
        authorize_and_record_decision(
            db,
            refund_id=1,
            reviewer_id="admin_01",
            decision="approved",
            authorizer=None,
        )
