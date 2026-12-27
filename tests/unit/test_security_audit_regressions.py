"""Security, privacy, configuration, and gateway idempotency regression tests (Phase 10, Milestone 7)."""

from decimal import Decimal
import hashlib
import hmac
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

from src.api.app import create_app
from src.api.auth import AuthenticatedCaller, DevTokenAuthenticator
from src.api.dependencies import (
    require_customer_caller,
    require_finance_reviewer_caller,
    require_human_reviewer_caller,
    require_ops_caller,
    verify_webhook_hmac_signature,
)
from src.services.alerting import NotificationChannelAlertSink, OperationalAlert
from src.services.approval_service import ApprovalVerificationResult
from src.services.idempotency_service import ExecutionIdempotencyResult
from src.services.notification_service import (
    MockEmailNotificationProvider,
    NotificationRequest,
)
from src.services.payment_gateway import MockPaymentGateway, execute_refund_payment
from src.utils.logger import sanitize_exception_message, sanitize_log_text


def test_production_create_app_rejects_exposed_docs_and_inmemory_rate_limiter(monkeypatch):
    monkeypatch.setenv("OIDC_ISSUER", "https://idp.example.com/")
    monkeypatch.setenv("OIDC_AUDIENCE", "vira-api")
    monkeypatch.setenv("OIDC_JWKS_URL", "https://idp.example.com/.well-known/jwks.json")
    monkeypatch.setenv("OIDC_ROLE_MAP_JSON", '{"cust":"customer"}')
    monkeypatch.setenv("TRUSTED_HOSTS", "api.example.com")

    with pytest.raises(ValueError, match="EXPOSE_API_DOCS"):
        create_app(
            app_env="production",
            auth_mode="oidc",
            expose_api_docs=True,
            auto_index_policies=False,
            checkpointer_backend="memory",
        )

    with pytest.raises(ValueError, match="RATE_LIMIT_BACKEND"):
        create_app(
            app_env="production",
            auth_mode="oidc",
            rate_limit_enabled=True,
            rate_limit_backend="memory",
            auto_index_policies=False,
            checkpointer_backend="memory",
        )


def test_mutually_exclusive_privilege_claims_fail_closed():
    conflicting_customer = AuthenticatedCaller(
        caller_id="c-1",
        role="customer",
        customer_id=1,
        reviewer_id="alice_rev",
        is_dev_auth=True,
    )
    with pytest.raises(HTTPException) as exc1:
        require_customer_caller(conflicting_customer)
    assert exc1.value.status_code == 403

    conflicting_reviewer = AuthenticatedCaller(
        caller_id="r-1",
        role="human_reviewer",
        customer_id=1,
        reviewer_id="alice_rev",
        is_dev_auth=True,
    )
    with pytest.raises(HTTPException) as exc2:
        require_human_reviewer_caller(conflicting_reviewer)
    assert exc2.value.status_code == 403

    conflicting_fin = AuthenticatedCaller(
        caller_id="f-1",
        role="finance_reviewer",
        customer_id=1,
        reviewer_id="bob_fin",
        is_dev_auth=True,
    )
    with pytest.raises(HTTPException) as exc3:
        require_finance_reviewer_caller(conflicting_fin)
    assert exc3.value.status_code == 403

    conflicting_ops = AuthenticatedCaller(
        caller_id="ops_admin",
        role="admin",
        customer_id=1,
        is_dev_auth=True,
    )
    with pytest.raises(HTTPException) as exc4:
        require_ops_caller(conflicting_ops, lambda oid: oid == "ops_admin")
    assert exc4.value.status_code == 403


def test_notification_alert_sink_handles_system_and_refund_alerts_safely():
    provider = MockEmailNotificationProvider(outcome="success")
    sink = NotificationChannelAlertSink(provider=provider, ops_recipient="ops-sec@refundflow.local")

    sys_alert = OperationalAlert(
        alert_type="DATABASE_UNAVAILABLE",
        severity="critical",
        dedup_key="db-down-1",
        component="api.database",
        summary="DB connection lost for secret=my_secret customer@example.com",
        refund_id=None,
    )
    assert sink.publish(sys_alert) is True
    refund_alert = OperationalAlert(
        alert_type="PAYMENT_OUTCOME_UNKNOWN",
        severity="critical",
        dedup_key="unknown-42",
        component="payment_gateway",
        summary="Gateway timeout for refund 42",
        refund_id=42,
    )
    assert sink.publish(refund_alert) is True

    assert len(provider.sent_requests) == 2
    assert provider.sent_requests[0].refund_id is None
    assert "my_secret" not in provider.sent_requests[0].message
    assert "customer@example.com" not in provider.sent_requests[0].message
    assert provider.sent_requests[1].refund_id == 42

    # Strict customer NotificationRequest schema remains unweakened
    with pytest.raises(Exception):
        NotificationRequest(
            refund_id=0,
            event_type="OPS_ALERT_DATABASE_UNAVAILABLE",  # type: ignore[arg-type]
            idempotency_key="bad",
            recipient="ops@example.com",
            subject="x",
            message="y",
        )


def test_payment_gateway_request_includes_deterministic_provider_idempotency_key(monkeypatch):
    from src.services import payment_gateway as gw_mod

    refund = SimpleNamespace(
        refund_id=77,
        order_id=12,
        transaction_id=34,
        refund_amount=Decimal("49.50"),
        refund_status="approved",
    )
    db = MagicMock()
    db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = refund
    db.query.return_value.filter.return_value.first.return_value = refund

    monkeypatch.setattr(
        gw_mod,
        "verify_authorized_approval",
        lambda *_a, **_kw: ApprovalVerificationResult(
            is_authorized=True,
            refund_id=77,
            approval_id=9,
            reviewer_id="alice_rev",
            decision="approved",
            reason="Verified",
        ),
    )
    monkeypatch.setattr(
        gw_mod,
        "check_execution_idempotency",
        lambda *_a, **_kw: ExecutionIdempotencyResult(
            can_execute=True,
            refund_id=77,
            refund_status="approved",
            next_attempt_number=1,
            reason="OK",
        ),
    )
    monkeypatch.setattr(
        gw_mod,
        "transition_refund_status",
        lambda *_a, **kw: SimpleNamespace(new_status=kw.get("target_status", "executed")),
    )
    monkeypatch.setattr(
        gw_mod,
        "create_payment_attempt",
        lambda *_a, **_kw: SimpleNamespace(attempt_id=501),
    )
    monkeypatch.setattr(gw_mod, "update_payment_attempt_status", lambda *_a, **_kw: None)
    monkeypatch.setattr(gw_mod, "record_audit_event", lambda *_a, **_kw: None)

    gateway = MockPaymentGateway(outcome="success")
    res = execute_refund_payment(
        db,
        refund_id=77,
        gateway=gateway,
        authorizer=lambda rid: rid == "alice_rev",
    )
    assert res.execution_status == "succeeded"
    assert len(gateway.invocations) == 1
    assert gateway.invocations[0].idempotency_key == "vira-refund-77-att-1"


def test_webhook_hmac_requires_exact_raw_bytes_and_logger_redacts_secrets():
    secret = "whsec-audit-test"
    compact = b'{"order_id":1,"refund_amount":"10.00"}'
    pretty = b'{"order_id": 1, "refund_amount": "10.00"}'
    ts = 1_700_000_000
    sig = "sha256=" + hmac.new(secret.encode("utf-8"), f"{ts}.".encode("utf-8") + compact, hashlib.sha256).hexdigest()

    verify_webhook_hmac_signature(
        raw_body=compact,
        signature_header=sig,
        webhook_secret=secret,
        timestamp_header=str(ts),
        replay_window_seconds=300,
        require_timestamp=True,
        now_ts=ts,
    )
    with pytest.raises(HTTPException) as exc:
        verify_webhook_hmac_signature(
            raw_body=pretty,
            signature_header=sig,
            webhook_secret=secret,
            timestamp_header=str(ts),
            replay_window_seconds=300,
            require_timestamp=True,
            now_ts=ts,
        )
    assert exc.value.status_code == 401

    raw_msg = (
        "postgres://vira_user:SuperSecretPw@db:5432/refundflow "
        "Authorization=Bearer header.payload.sig api_key=gsk_secret123 user@example.com"
    )
    sanitized = sanitize_log_text(raw_msg, redact_emails=True)
    assert "SuperSecretPw" not in sanitized
    assert "header.payload.sig" not in sanitized
    assert "gsk_secret123" not in sanitized
    assert "user@example.com" not in sanitized

    exc_msg = sanitize_exception_message(RuntimeError("token=secret999 failed for alice@example.com"))
    assert "secret999" not in exc_msg
    assert "alice@example.com" not in exc_msg


def test_multi_role_dependency_enforcement_and_allowlist_isolation():
    multi_caller = AuthenticatedCaller(
        caller_id="ops_varnit",
        role="admin",
        roles=("admin", "human_reviewer"),
        reviewer_id="varnit_reviewer",
        is_dev_auth=True,
    )

    assert require_ops_caller(multi_caller, lambda oid: oid == "ops_varnit") == multi_caller
    assert require_human_reviewer_caller(multi_caller) == multi_caller

    # Unallowlisted admin is still rejected even when multi-role
    with pytest.raises(HTTPException) as exc_unlisted:
        require_ops_caller(multi_caller, lambda oid: oid == "other_ops")
    assert exc_unlisted.value.status_code == 403

    # Finance and Customer endpoints stay denied unless explicitly granted
    with pytest.raises(HTTPException) as exc_fin:
        require_finance_reviewer_caller(multi_caller)
    assert exc_fin.value.status_code == 403

    with pytest.raises(HTTPException) as exc_cust:
        require_customer_caller(multi_caller)
    assert exc_cust.value.status_code == 403

    # Single-role admin with stray reviewer_id fails closed
    admin_only_stray = AuthenticatedCaller(
        caller_id="ops_only",
        role="admin",
        roles=("admin",),
        reviewer_id="varnit_reviewer",
        is_dev_auth=True,
    )
    with pytest.raises(HTTPException) as exc_stray:
        require_ops_caller(admin_only_stray, lambda oid: oid == "ops_only")
    assert exc_stray.value.status_code == 403
