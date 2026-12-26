"""Focused unit tests for centralized ISO 4217 currency allowlist, precision, and HTTP gateway propagation."""

from __future__ import annotations

from decimal import Decimal
import json

import httpx
import pytest
from pydantic import ValidationError

from src.config.settings import Settings, validate_production_deployment_settings
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.schemas.refund import RefundRequestCreate
from src.services.payment_gateway import (
    HTTPPaymentGateway,
    PaymentGatewayConfig,
    PaymentGatewayRequest,
    RazorpayConfig,
)
from src.utils.currency import (
    DEFAULT_CURRENCY,
    decimal_amount_to_minor_units,
    format_decimal_amount_for_currency,
    get_currency_exponent,
    minor_units_to_decimal_amount,
    normalize_and_validate_currency,
    validate_decimal_amount_precision,
)


def test_supported_currency_allowlist_and_invalid_rejections() -> None:
    assert DEFAULT_CURRENCY == "INR"
    assert normalize_and_validate_currency(" inr ") == "INR"
    assert normalize_and_validate_currency(None, allow_none=True) is None

    for code in ("INR", "USD", "JPY", "KRW", "KWD", "BHD", "OMR"):
        assert normalize_and_validate_currency(code) == code

    # Arbitrary 3-letter codes, non-alpha, non-string, and blank values fail closed.
    for bad in ("XYZ", "ZZZ", "US1", "IN", "INRX", "", "   ", 123):
        with pytest.raises(ValueError):
            normalize_and_validate_currency(bad, allow_none=False)

    # Settings & RazorpayConfig share the exact same allowlist
    with pytest.raises(ValueError, match="not a supported ISO 4217 currency code"):
        Settings(
            APP_ENV="development",
            RAZORPAY_CURRENCY="XYZ",
            GROQ_API_KEY="placeholder",
            POSTGRES_DB="db",
            POSTGRES_USER="u",
            POSTGRES_PASSWORD="pw",
        )
    with pytest.raises(ValueError, match="not a supported ISO 4217 currency code"):
        RazorpayConfig(key_id="rzp_test_Valid01", key_secret="rzp_sec_Valid01", currency="ZZZ")
    with pytest.raises(ValidationError):
        PaymentGatewayRequest(
            refund_id=1,
            order_id=1,
            transaction_id=1,
            amount=Decimal("10.00"),
            attempt_number=1,
            currency="XYZ",
        )

    # Production deployment validator also blocks unsupported currency on mutated/model_copy Settings.
    valid_prod = Settings(
        APP_ENV="production",
        DEBUG=False,
        AUTH_MODE="oidc",
        OIDC_ISSUER="https://sso.example.com/realms/vira",
        OIDC_AUDIENCE="vira-api",
        OIDC_JWKS_URL="https://sso.example.com/realms/vira/protocol/openid-connect/certs",
        OIDC_ROLE_MAP_JSON='{"customer":"customer"}',
        WORKFLOW_CHECKPOINTER_BACKEND="postgres",
        RATE_LIMIT_ENABLED=True,
        RATE_LIMIT_BACKEND="postgres",
        RATE_LIMIT_REQUESTS_PER_MINUTE=60,
        REQUIRE_HTTPS_PROXY=True,
        TRUSTED_HOSTS="api.example.com",
        WEBHOOK_REQUIRE_TIMESTAMP=True,
        VIRA_WEBHOOK_SECRET="whsec_prod_generic_123456",
        PAYMENT_GATEWAY_PROVIDER="razorpay",
        RAZORPAY_KEY_ID="rzp_test_prod_staging_key",
        RAZORPAY_KEY_SECRET="rzp_secret_prod_staging_key",
        RAZORPAY_WEBHOOK_SECRET="rzp_whsec_prod_staging_key",
        EMAIL_PROVIDER="http",
        EMAIL_PROVIDER_BASE_URL="https://mail.example.com",
        EMAIL_PROVIDER_API_KEY="mail_api_key_real",
        EMAIL_FROM_ADDRESS="noreply@example.com",
        LLM_PROVIDER="mock",
        GROQ_API_KEY="placeholder",
        POSTGRES_DB="db",
        POSTGRES_USER="u",
        POSTGRES_PASSWORD="strong_db_password_987",
    )
    bad_prod = valid_prod.model_copy(update={"RAZORPAY_CURRENCY": "XYZ"})
    with pytest.raises(ValueError, match="not a supported ISO 4217 currency code"):
        validate_production_deployment_settings(bad_prod)


def test_zero_two_and_three_decimal_conversions_and_precision_rejection() -> None:
    # Exponents
    assert get_currency_exponent("JPY") == 0
    assert get_currency_exponent("KRW") == 0
    assert get_currency_exponent("INR") == 2
    assert get_currency_exponent("USD") == 2
    assert get_currency_exponent("KWD") == 3
    assert get_currency_exponent("BHD") == 3
    assert get_currency_exponent("OMR") == 3

    # Exact minor-unit conversions without floating-point drift
    assert decimal_amount_to_minor_units(Decimal("125"), "JPY") == 125
    assert decimal_amount_to_minor_units(Decimal("125.000"), "KRW") == 125
    assert decimal_amount_to_minor_units(Decimal("125.50"), "INR") == 12550
    assert decimal_amount_to_minor_units(Decimal("19.99"), "USD") == 1999
    assert decimal_amount_to_minor_units(Decimal("12.345"), "KWD") == 12345
    assert decimal_amount_to_minor_units(Decimal("1.005"), "BHD") == 1005
    assert decimal_amount_to_minor_units(Decimal("0.001"), "OMR") == 1

    # Roundtrip minor_units_to_decimal_amount & formatting
    assert minor_units_to_decimal_amount(125, "JPY") == Decimal("125")
    assert minor_units_to_decimal_amount(12550, "INR") == Decimal("125.50")
    assert minor_units_to_decimal_amount(12345, "KWD") == Decimal("12.345")
    assert format_decimal_amount_for_currency(Decimal("125"), "JPY") == "125"
    assert format_decimal_amount_for_currency(Decimal("125.5"), "INR") == "125.50"
    assert format_decimal_amount_for_currency(Decimal("12.34"), "KWD") == "12.340"

    # Reject excess fractional precision rather than silently rounding
    with pytest.raises(ValueError, match="precision smaller than 1 for JPY"):
        decimal_amount_to_minor_units(Decimal("125.5"), "JPY")
    with pytest.raises(ValueError, match="precision smaller than 1 for KRW"):
        validate_decimal_amount_precision(Decimal("100.01"), "KRW")
    with pytest.raises(ValueError, match="precision smaller than 0.01 for INR"):
        decimal_amount_to_minor_units(Decimal("12.345"), "INR")
    with pytest.raises(ValueError, match="precision smaller than 0.01 for USD"):
        decimal_amount_to_minor_units(Decimal("12.345"), "USD")
    with pytest.raises(ValueError, match="precision smaller than 0.001 for KWD"):
        decimal_amount_to_minor_units(Decimal("1.2345"), "KWD")

    # Persistence / API schemas support valid 3-decimal amounts while rejecting 4 decimals
    order = OrderCreate(customer_id=1, total_amount=Decimal("25.345"))
    pay = PaymentTransactionCreate(
        order_id=1,
        payment_amount=Decimal("25.345"),
        payment_status="captured",
        payment_method="card",
        currency="KWD",
    )
    ref = RefundRequestCreate(
        order_id=1,
        transaction_id=1,
        refund_amount=Decimal("12.345"),
        refund_reason="Three decimal KWD refund",
    )
    assert order.total_amount == Decimal("25.345")
    assert pay.currency == "KWD"
    assert ref.refund_amount == Decimal("12.345")

    with pytest.raises(ValidationError):
        PaymentTransactionCreate(
            order_id=1,
            payment_amount=Decimal("12.345"),
            payment_status="captured",
            payment_method="card",
            currency="USD",
        )
    with pytest.raises(ValidationError):
        RefundRequestCreate(
            order_id=1,
            transaction_id=1,
            refund_amount=Decimal("12.3456"),
            refund_reason="Too many decimal places",
        )


def test_http_payment_gateway_currency_propagation_and_precision_consistency() -> None:
    sent_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"status": "succeeded", "gateway_reference": f"HTTP-{len(sent_payloads)}"})

    gw = HTTPPaymentGateway(
        PaymentGatewayConfig(base_url="https://payments.example.com", api_key="valid_http_key_12345"),
        transport=httpx.MockTransport(handler),
    )

    # 1. Default INR when request currency omitted
    res_inr = gw.execute_refund(
        PaymentGatewayRequest(
            refund_id=1,
            order_id=1,
            transaction_id=1,
            amount=Decimal("50.5"),
            attempt_number=1,
            idempotency_key="http-inr-1",
        )
    )
    assert res_inr.success is True
    assert sent_payloads[-1]["currency"] == "INR"
    assert sent_payloads[-1]["amount"] == "50.50"
    assert sent_payloads[-1]["amount_minor_units"] == 5050

    # 2. 3-decimal KWD propagates exact "12.345" and 12345 fils without rounding to 2 decimals
    res_kwd = gw.execute_refund(
        PaymentGatewayRequest(
            refund_id=2,
            order_id=1,
            transaction_id=1,
            amount=Decimal("12.345"),
            attempt_number=1,
            idempotency_key="http-kwd-2",
            currency="kwd",
        )
    )
    assert res_kwd.success is True
    assert sent_payloads[-1]["currency"] == "KWD"
    assert sent_payloads[-1]["amount"] == "12.345"
    assert sent_payloads[-1]["amount_minor_units"] == 12345

    # 3. 0-decimal JPY propagates exact "500" and 500 units
    res_jpy = gw.execute_refund(
        PaymentGatewayRequest(
            refund_id=3,
            order_id=1,
            transaction_id=1,
            amount=Decimal("500"),
            attempt_number=1,
            idempotency_key="http-jpy-3",
            currency="JPY",
        )
    )
    assert res_jpy.success is True
    assert sent_payloads[-1]["currency"] == "JPY"
    assert sent_payloads[-1]["amount"] == "500"
    assert sent_payloads[-1]["amount_minor_units"] == 500

    # 4. Unsupported currency or invalid precision never dispatches HTTP call
    count_before = len(sent_payloads)
    with pytest.raises(ValidationError):
        gw.execute_refund(
            PaymentGatewayRequest(
                refund_id=4,
                order_id=1,
                transaction_id=1,
                amount=Decimal("10.00"),
                attempt_number=1,
                currency="XYZ",
            )
        )
    with pytest.raises(ValidationError):
        gw.execute_refund(
            PaymentGatewayRequest(
                refund_id=5,
                order_id=1,
                transaction_id=1,
                amount=Decimal("10.50"),
                attempt_number=1,
                currency="JPY",
            )
        )
    assert len(sent_payloads) == count_before
