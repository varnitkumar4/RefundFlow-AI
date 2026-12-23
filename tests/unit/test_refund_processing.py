from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import SQLAlchemyError

from src.schemas.refund import RefundRequestCreate
from src.services import refund_processing as proc_mod
from src.services.idempotency_service import (
    DuplicateRefundError,
    IdempotencyConflictError,
    IdempotentRefundResult,
)
from src.services.order_verification import OrderVerificationResult
from src.services.payment_verification import (
    OrderPaymentVerificationResult,
    PaymentVerificationResult,
)
from src.services.refund_eligibility import RefundEligibilityResult
from src.services.refund_processing import process_refund_request
from src.services.refund_status import RefundStatusTransitionResult


def _ok_verification() -> OrderPaymentVerificationResult:
    return OrderPaymentVerificationResult(
        is_verified=True,
        message="Verified",
        order_verification=OrderVerificationResult(
            is_verified=True,
            message="Order ok",
            order_id=10,
            customer_id=1,
            total_amount=Decimal("500.00"),
        ),
        payment_verification=PaymentVerificationResult(
            is_verified=True,
            message="Payment ok",
            transaction_id=20,
            order_id=10,
            payment_order_id=10,
            payment_amount=Decimal("500.00"),
            order_total_amount=Decimal("500.00"),
            payment_status="completed",
            payment_method="UPI",
            matches_order_total=True,
        ),
    )


def _sample_request(key: str | None = "key-1") -> RefundRequestCreate:
    return RefundRequestCreate(
        order_id=10,
        transaction_id=20,
        refund_amount=Decimal("250.00"),
        refund_reason="Damaged item",
        idempotency_key=key,
    )


def test_unit_invalid_order_and_payment_rejected(monkeypatch):
    db = MagicMock()
    audits: list[str] = []
    monkeypatch.setattr(
        proc_mod,
        "record_audit_event",
        lambda _db, event_type, **_kwargs: audits.append(event_type),
    )
    monkeypatch.setattr(
        proc_mod,
        "verify_order_and_payment",
        lambda *_args, **_kwargs: OrderPaymentVerificationResult(
            is_verified=False,
            failure_code="ORDER_NOT_FOUND",
            message="Order 10 does not exist",
            order_verification=OrderVerificationResult(
                is_verified=False,
                failure_code="ORDER_NOT_FOUND",
                message="Order 10 does not exist",
                order_id=10,
            ),
            payment_verification=None,
        ),
    )

    res = process_refund_request(db, _sample_request())
    assert res.refund_id is None
    assert res.processing_status == "rejected"
    assert res.verification_status == "failed"
    assert res.eligibility_status == "ineligible"
    assert res.requires_human_review is False
    assert res.failure_codes == ["ORDER_NOT_FOUND"]
    assert audits == ["REFUND_MARKED_INELIGIBLE"]


def test_unit_duplicate_and_idempotency_handling(monkeypatch):
    db = MagicMock()
    monkeypatch.setattr(
        proc_mod,
        "verify_order_and_payment",
        lambda *_args, **_kwargs: _ok_verification(),
    )

    def _raise_dup(*_args, **_kwargs):
        raise DuplicateRefundError("Active refund already exists")

    monkeypatch.setattr(proc_mod, "create_refund_idempotently", _raise_dup)
    dup = process_refund_request(db, _sample_request())
    assert dup.processing_status == "duplicate_blocked"
    assert dup.is_duplicate is True
    assert dup.failure_codes == ["DUPLICATE_REFUND_EXISTS"]

    def _raise_conflict(*_args, **_kwargs):
        raise IdempotencyConflictError("Payload mismatch")

    monkeypatch.setattr(proc_mod, "create_refund_idempotently", _raise_conflict)
    conflict = process_refund_request(db, _sample_request())
    assert conflict.processing_status == "idempotency_conflict"
    assert conflict.is_duplicate is True
    assert conflict.failure_codes == ["IDEMPOTENCY_CONFLICT"]

    replay_obj = IdempotentRefundResult(
        refund={
            "refund_id": 55,
            "order_id": 10,
            "transaction_id": 20,
            "refund_amount": Decimal("250.00"),
            "refund_reason": "Damaged item",
            "refund_status": "pending_approval",
            "idempotency_key": "key-1",
        },
        created=False,
        is_idempotent_replay=True,
        message="Idempotent replay",
    )
    monkeypatch.setattr(
        proc_mod,
        "create_refund_idempotently",
        lambda *_args, **_kwargs: replay_obj,
    )
    replay = process_refund_request(db, _sample_request())
    assert replay.refund_id == 55
    assert replay.processing_status == "idempotent_replay"
    assert replay.is_idempotent_replay is True
    assert replay.requires_human_review is True


def test_unit_eligible_manual_review_and_ineligible_routing(monkeypatch):
    db = MagicMock()
    audits: list[str] = []
    monkeypatch.setattr(
        proc_mod,
        "record_audit_event",
        lambda _db, event_type, **_kwargs: audits.append(event_type),
    )
    monkeypatch.setattr(
        proc_mod,
        "verify_order_and_payment",
        lambda *_args, **_kwargs: _ok_verification(),
    )
    monkeypatch.setattr(
        proc_mod,
        "create_refund_idempotently",
        lambda *_args, **_kwargs: IdempotentRefundResult(
            refund={
                "refund_id": 101,
                "order_id": 10,
                "transaction_id": 20,
                "refund_amount": Decimal("250.00"),
                "refund_reason": "Damaged item",
                "refund_status": "pending",
                "idempotency_key": "key-1",
            },
            created=True,
            is_idempotent_replay=False,
            message="Created",
        ),
    )
    monkeypatch.setattr(
        proc_mod,
        "submit_for_human_review",
        lambda *_args, **_kwargs: SimpleNamespace(approval_id=77),
    )

    # Eligible -> pending_approval (never auto-approved or executed)
    monkeypatch.setattr(
        proc_mod,
        "evaluate_refund_eligibility",
        lambda *_args, **_kwargs: RefundEligibilityResult(
            is_eligible=True,
            eligibility_status="eligible",
            reason="Eligible",
            failure_codes=[],
            requires_human_review=True,
            policy_evaluated=True,
        ),
    )
    eligible = process_refund_request(db, _sample_request(), policy_compliant=True)
    assert eligible.refund_id == 101
    assert eligible.approval_id == 77
    assert eligible.processing_status == "pending_approval"
    assert eligible.requires_human_review is True

    # Policy unavailable -> manual_review_required
    monkeypatch.setattr(
        proc_mod,
        "evaluate_refund_eligibility",
        lambda *_args, **_kwargs: RefundEligibilityResult(
            is_eligible=False,
            eligibility_status="manual_review_required",
            reason="Policy unavailable",
            failure_codes=["POLICY_UNAVAILABLE"],
            requires_human_review=True,
            policy_evaluated=False,
        ),
    )
    manual = process_refund_request(db, _sample_request(), policy_compliant=None)
    assert manual.processing_status == "manual_review_required"
    assert manual.requires_human_review is True
    assert "REFUND_ROUTED_TO_MANUAL_REVIEW" in audits

    # Ineligible -> rejected via transition_refund_status
    monkeypatch.setattr(
        proc_mod,
        "evaluate_refund_eligibility",
        lambda *_args, **_kwargs: RefundEligibilityResult(
            is_eligible=False,
            eligibility_status="ineligible",
            reason="Outside policy",
            failure_codes=["POLICY_VIOLATION"],
            requires_human_review=False,
            policy_evaluated=True,
        ),
    )
    monkeypatch.setattr(
        proc_mod,
        "transition_refund_status",
        lambda *_args, **_kwargs: RefundStatusTransitionResult(
            refund_id=101,
            previous_status="pending",
            new_status="rejected",
            changed=True,
        ),
    )
    rejected = process_refund_request(db, _sample_request(), policy_compliant=False)
    assert rejected.processing_status == "rejected"
    assert rejected.refund_status == "rejected"
    assert rejected.requires_human_review is False
    assert "REFUND_ROUTED_TO_REJECTION" in audits


def test_unit_missing_authorization_and_ai_impersonation_blocked(monkeypatch):
    db = MagicMock()
    monkeypatch.setattr(proc_mod, "record_audit_event", lambda *_args, **_kwargs: None)

    with pytest.raises(PermissionError, match="AI or automated actors"):
        process_refund_request(
            db,
            _sample_request(),
            assigned_reviewer_id="vira_ai",
            reviewer_authorizer=lambda _: True,
        )

    with pytest.raises(PermissionError, match="authorization failed"):
        process_refund_request(
            db,
            _sample_request(),
            assigned_reviewer_id="admin_01",
            reviewer_authorizer=None,
            require_reviewer_authorization=True,
        )

    with pytest.raises(PermissionError, match="not authorized"):
        process_refund_request(
            db,
            _sample_request(),
            assigned_reviewer_id="intern_01",
            reviewer_authorizer=lambda rid: rid == "admin_01",
        )


def test_unit_database_error_triggers_rollback(monkeypatch):
    db = MagicMock()
    monkeypatch.setattr(
        proc_mod,
        "verify_order_and_payment",
        lambda *_args, **_kwargs: _ok_verification(),
    )

    def _db_boom(*_args, **_kwargs):
        raise SQLAlchemyError("db failure")

    monkeypatch.setattr(proc_mod, "create_refund_idempotently", _db_boom)

    with pytest.raises(SQLAlchemyError):
        process_refund_request(db, _sample_request())

    db.rollback.assert_called_once()
