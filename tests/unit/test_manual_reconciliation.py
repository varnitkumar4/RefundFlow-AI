from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import SQLAlchemyError

from src.services import manual_reconciliation as rec_mod
from src.services.manual_reconciliation import (
    ReconciliationDecision,
    add_investigation_note,
    assign_reconciliation_case,
    create_or_get_reconciliation_case,
    escalate_to_finance,
    get_reconciliation_case_by_id,
    get_reconciliation_case_history,
    record_verified_payment_outcome,
    resolve_reconciliation_case,
)


def _mock_db_with_case(case_obj, refund_obj=None):
    db = MagicMock()
    query = db.query.return_value
    filtered = query.filter.return_value
    locked = filtered.with_for_update.return_value
    if refund_obj is None:
        locked.first.return_value = case_obj
        filtered.first.return_value = case_obj
    else:
        locked.first.side_effect = [case_obj, refund_obj]
        filtered.first.return_value = refund_obj
    return db


def test_unit_reconciliation_input_validation_and_guards():
    db = MagicMock()

    with pytest.raises(ValueError, match="refund_id"):
        create_or_get_reconciliation_case(db, 0, reason="UNKNOWN_PAYMENT_OUTCOME")

    with pytest.raises(ValueError, match="Invalid reconciliation reason"):
        create_or_get_reconciliation_case(db, 1, reason="MADE_UP_REASON")

    with pytest.raises(PermissionError, match="AI or automated actors"):
        create_or_get_reconciliation_case(
            db,
            1,
            reason="UNKNOWN_PAYMENT_OUTCOME",
            actor_id="vira_ai",
        )

    with pytest.raises(ValueError, match="case_id"):
        assign_reconciliation_case(db, 0, reviewer_id="fin_01", authorizer=lambda _: True)

    with pytest.raises(ValueError, match="Invalid reconciliation decision"):
        resolve_reconciliation_case(
            db,
            1,
            reviewer_id="fin_01",
            decision="auto_retry_4",
            authorizer=lambda _: True,
        )

    with pytest.raises(ValueError, match="Invalid verified outcome"):
        record_verified_payment_outcome(
            db,
            1,
            reviewer_id="fin_01",
            verified_outcome="maybe_ok",
            authorizer=lambda _: True,
        )

    with pytest.raises(ValueError, match="Escalation reason"):
        escalate_to_finance(
            db,
            1,
            reviewer_id="fin_01",
            escalation_reason="   ",
            authorizer=lambda _: True,
        )

    assert get_reconciliation_case_by_id(_mock_db_with_case(None), 999) is None


def test_unit_authorization_rejections_and_audit_events(monkeypatch):
    case = SimpleNamespace(
        case_id=10,
        refund_id=20,
        order_id=30,
        customer_id=40,
        reconciliation_reason="UNKNOWN_PAYMENT_OUTCOME",
        reconciliation_status="open",
        assigned_reviewer_id=None,
        gateway_reference=None,
        investigation_notes=None,
        verified_outcome=None,
        resolution_decision=None,
        resolved_by=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db = _mock_db_with_case(case)
    audits: list[str] = []
    monkeypatch.setattr(
        rec_mod,
        "record_audit_event",
        lambda _db, event_type, **_kwargs: audits.append(event_type),
    )

    with pytest.raises(PermissionError, match="not authorized"):
        assign_reconciliation_case(db, 10, reviewer_id="fin_01", authorizer=None)

    with pytest.raises(PermissionError, match="not authorized"):
        add_investigation_note(
            db,
            10,
            reviewer_id="intern_01",
            note="Checking",
            authorizer=lambda r: r == "fin_01",
        )

    with pytest.raises(PermissionError, match="AI or automated actors"):
        resolve_reconciliation_case(
            db,
            10,
            reviewer_id="agent_finance",
            decision=ReconciliationDecision(decision="unknown_escalate"),
            authorizer=lambda _: True,
        )

    assert audits.count("UNAUTHORIZED_RECONCILIATION_ATTEMPT") == 3


def test_unit_note_validation_and_history_missing_refund():
    case = SimpleNamespace(
        case_id=10,
        refund_id=20,
        order_id=30,
        customer_id=40,
        reconciliation_reason="GATEWAY_TIMEOUT",
        reconciliation_status="open",
        assigned_reviewer_id=None,
        gateway_reference=None,
        investigation_notes=None,
        verified_outcome=None,
        resolution_decision=None,
        resolved_by=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db = _mock_db_with_case(case)
    with pytest.raises(ValueError, match="Investigation note must not be empty"):
        add_investigation_note(
            db,
            10,
            reviewer_id="fin_01",
            note="   ",
            authorizer=lambda _: True,
        )

    db_missing = _mock_db_with_case(None)
    with pytest.raises(ValueError, match="does not exist"):
        get_reconciliation_case_history(db_missing, 999)


def test_unit_sqlalchemy_error_rolls_back():
    db = MagicMock()
    db.query.side_effect = SQLAlchemyError("db failure")

    with pytest.raises(SQLAlchemyError):
        create_or_get_reconciliation_case(db, 1, reason="UNKNOWN_PAYMENT_OUTCOME")
    db.rollback.assert_called_once()


def test_unit_payment_succeeded_requires_attempt_and_gateway_reference(monkeypatch):
    case = SimpleNamespace(
        case_id=10,
        refund_id=20,
        order_id=30,
        customer_id=40,
        reconciliation_reason="GATEWAY_TIMEOUT",
        reconciliation_status="open",
        assigned_reviewer_id=None,
        gateway_reference=None,
        investigation_notes=None,
        verified_outcome=None,
        resolution_decision=None,
        resolved_by=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    refund = SimpleNamespace(refund_id=20, refund_status="manual_reconciliation")

    db_no_attempts = _mock_db_with_case(case)
    monkeypatch.setattr(rec_mod, "get_payment_attempts_by_refund_id", lambda *_args: [])
    with pytest.raises(ValueError, match="no payment attempts exist"):
        record_verified_payment_outcome(
            db_no_attempts,
            10,
            reviewer_id="fin_01",
            verified_outcome="payment_succeeded",
            gateway_reference="REF-123",
            authorizer=lambda _: True,
        )

    db_no_ref = _mock_db_with_case(case)
    monkeypatch.setattr(
        rec_mod,
        "get_payment_attempts_by_refund_id",
        lambda *_args: [SimpleNamespace(attempt_id=1, attempt_status="unknown")],
    )
    with pytest.raises(ValueError, match="gateway_reference is required"):
        record_verified_payment_outcome(
            db_no_ref,
            10,
            reviewer_id="fin_01",
            verified_outcome="payment_succeeded",
            gateway_reference=None,
            authorizer=lambda _: True,
        )

    # Multiple unresolved attempts cannot be resolved as one payment_succeeded decision.
    db_multi = _mock_db_with_case(case, refund)
    monkeypatch.setattr(
        rec_mod,
        "get_payment_attempts_by_refund_id",
        lambda *_args: [
            SimpleNamespace(attempt_id=1, attempt_status="unknown"),
            SimpleNamespace(attempt_id=2, attempt_status="processing"),
        ],
    )
    with pytest.raises(ValueError, match="2 unresolved attempts"):
        resolve_reconciliation_case(
            db_multi,
            10,
            reviewer_id="fin_01",
            decision=ReconciliationDecision(
                decision="payment_succeeded",
                gateway_reference="BANK-REF-1",
            ),
            authorizer=lambda _: True,
        )
