"""Centralized ISO 4217 currency allowlist, validation, and minor-unit conversion utilities.

Design & Safety Rules:
- Only explicitly allowlisted ISO 4217 currency codes with verified minor-unit exponents
  are accepted across Settings, schemas, payment gateways, and webhook verification.
- Arbitrary three-letter alphabetic codes (e.g., ``XYZ``, ``ZZZ``) are rejected fail-closed.
- All monetary conversions use exact ``decimal.Decimal`` arithmetic (never floating point).
- Precision beyond a currency's minor-unit exponent is rejected explicitly rather than
  silently rounded or truncated.

How to extend ``SUPPORTED_CURRENCIES`` safely:
1. Confirm the official ISO 4217 3-letter alphabetic code and its exact minor-unit exponent.
2. Confirm the configured payment provider(s) (e.g., Razorpay / HTTP gateway) support both
   the currency code and settlement for refund payouts.
3. Verify database ``Numeric(precision, scale)`` columns (``orders.total_amount``,
   ``payment_transactions.payment_amount``, ``refund_requests.refund_amount``) and Pydantic
   schema ``decimal_places`` support at least ``minor_unit_exponent`` fractional digits; if a
   currency requires ``> 3`` decimal places, create an additive Alembic migration before adding it.
4. Add a ``CurrencySpec`` entry below and add boundary/conversion unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any


@dataclass(frozen=True)
class CurrencySpec:
    """ISO 4217 currency specification with exact minor-unit exponent."""

    code: str
    minor_unit_exponent: int
    name: str


DEFAULT_CURRENCY: str = "INR"
MAX_SUPPORTED_MINOR_UNIT_EXPONENT: int = 3

# Explicit supported ISO 4217 allowlist grouped cleanly by minor-unit exponent.
# Extend only through the documented process in this module's header.
SUPPORTED_CURRENCIES: dict[str, CurrencySpec] = {
    # Zero-decimal currencies (multiply by 1)
    "JPY": CurrencySpec("JPY", 0, "Japanese Yen"),
    "KRW": CurrencySpec("KRW", 0, "South Korean Won"),
    "VND": CurrencySpec("VND", 0, "Vietnamese Dong"),
    "CLP": CurrencySpec("CLP", 0, "Chilean Peso"),
    "ISK": CurrencySpec("ISK", 0, "Icelandic Krona"),
    "UGX": CurrencySpec("UGX", 0, "Ugandan Shilling"),
    "PYG": CurrencySpec("PYG", 0, "Paraguayan Guarani"),
    "RWF": CurrencySpec("RWF", 0, "Rwandan Franc"),
    # Two-decimal currencies (multiply by 100)
    "INR": CurrencySpec("INR", 2, "Indian Rupee"),
    "USD": CurrencySpec("USD", 2, "US Dollar"),
    "EUR": CurrencySpec("EUR", 2, "Euro"),
    "GBP": CurrencySpec("GBP", 2, "Pound Sterling"),
    "AUD": CurrencySpec("AUD", 2, "Australian Dollar"),
    "CAD": CurrencySpec("CAD", 2, "Canadian Dollar"),
    "SGD": CurrencySpec("SGD", 2, "Singapore Dollar"),
    "AED": CurrencySpec("AED", 2, "UAE Dirham"),
    "SAR": CurrencySpec("SAR", 2, "Saudi Riyal"),
    "CHF": CurrencySpec("CHF", 2, "Swiss Franc"),
    "CNY": CurrencySpec("CNY", 2, "Chinese Yuan"),
    "HKD": CurrencySpec("HKD", 2, "Hong Kong Dollar"),
    "NZD": CurrencySpec("NZD", 2, "New Zealand Dollar"),
    "SEK": CurrencySpec("SEK", 2, "Swedish Krona"),
    "NOK": CurrencySpec("NOK", 2, "Norwegian Krone"),
    "DKK": CurrencySpec("DKK", 2, "Danish Krone"),
    "MYR": CurrencySpec("MYR", 2, "Malaysian Ringgit"),
    "THB": CurrencySpec("THB", 2, "Thai Baht"),
    "IDR": CurrencySpec("IDR", 2, "Indonesian Rupiah"),
    "PHP": CurrencySpec("PHP", 2, "Philippine Peso"),
    "ZAR": CurrencySpec("ZAR", 2, "South African Rand"),
    "BRL": CurrencySpec("BRL", 2, "Brazilian Real"),
    "MXN": CurrencySpec("MXN", 2, "Mexican Peso"),
    "QAR": CurrencySpec("QAR", 2, "Qatari Riyal"),
    # Three-decimal currencies (multiply by 1000)
    "KWD": CurrencySpec("KWD", 3, "Kuwaiti Dinar"),
    "BHD": CurrencySpec("BHD", 3, "Bahraini Dinar"),
    "OMR": CurrencySpec("OMR", 3, "Omani Rial"),
    "JOD": CurrencySpec("JOD", 3, "Jordanian Dinar"),
    "TND": CurrencySpec("TND", 3, "Tunisian Dinar"),
    "LYD": CurrencySpec("LYD", 3, "Libyan Dinar"),
    "IQD": CurrencySpec("IQD", 3, "Iraqi Dinar"),
}

SUPPORTED_CURRENCY_CODES: frozenset[str] = frozenset(SUPPORTED_CURRENCIES.keys())


def normalize_and_validate_currency(
    value: Any,
    *,
    allow_none: bool = False,
    field_name: str = "currency",
) -> str | None:
    """Validate and normalize an ISO 4217 currency code against ``SUPPORTED_CURRENCIES``."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} must be a supported ISO 4217 currency code (e.g., INR)")
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a supported ISO 4217 currency code string")

    clean = value.strip().upper()
    if not clean:
        if allow_none:
            return None
        raise ValueError(f"{field_name} must not be empty")

    if len(clean) != 3 or not clean.isascii() or not clean.isalpha():
        raise ValueError(
            f"{field_name} '{clean}' must be a 3-letter supported ISO 4217 currency code (e.g., INR)"
        )

    if clean not in SUPPORTED_CURRENCIES:
        raise ValueError(
            f"{field_name} '{clean}' is not a supported ISO 4217 currency code"
        )
    return clean


def get_currency_spec(currency: str) -> CurrencySpec:
    """Return validated ``CurrencySpec`` for an allowlisted ISO 4217 currency code."""
    clean = normalize_and_validate_currency(currency, allow_none=False, field_name="currency")
    assert clean is not None
    return SUPPORTED_CURRENCIES[clean]


def get_currency_exponent(currency: str) -> int:
    """Return the exact minor-unit decimal exponent (0, 2, or 3) for a supported currency."""
    return get_currency_spec(currency).minor_unit_exponent


def validate_decimal_amount_precision(
    amount: Decimal,
    currency: str | None = None,
    *,
    field_name: str = "amount",
) -> Decimal:
    """Ensure ``amount`` is finite, positive, and has no fractional precision past currency minor units.

    Never rounds silently; rejects excess fractional digits with ``ValueError``.
    """
    if not isinstance(amount, Decimal):
        try:
            dec = Decimal(str(amount))
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"{field_name} must be a valid Decimal amount") from exc
    else:
        dec = amount

    if not dec.is_finite():
        raise ValueError(f"{field_name} must be a finite Decimal amount")
    if dec <= Decimal("0"):
        raise ValueError(f"{field_name} must be greater than zero")

    exponent = (
        get_currency_exponent(currency)
        if currency is not None
        else MAX_SUPPORTED_MINOR_UNIT_EXPONENT
    )
    scale_factor = Decimal(10) ** exponent
    scaled = dec * scale_factor
    if scaled != scaled.to_integral_value():
        quant_str = "1" if exponent == 0 else f"0.{'0' * (exponent - 1)}1"
        curr_label = currency.strip().upper() if isinstance(currency, str) and currency.strip() else "currency schema"
        raise ValueError(
            f"{field_name} '{dec}' has precision smaller than {quant_str} for {curr_label}"
        )
    return dec


def decimal_amount_to_minor_units(amount: Decimal, currency: str = DEFAULT_CURRENCY) -> int:
    """Convert a positive ``Decimal`` amount to exact integer minor units (e.g., INR paise / KWD fils)."""
    clean_curr = normalize_and_validate_currency(currency, allow_none=False, field_name="currency")
    assert clean_curr is not None
    dec = validate_decimal_amount_precision(amount, clean_curr, field_name="amount")
    exponent = get_currency_exponent(clean_curr)
    integer_units = int(dec * (Decimal(10) ** exponent))
    if integer_units <= 0:
        raise ValueError(f"Amount in smallest minor unit must be positive for {clean_curr}")
    return integer_units


def minor_units_to_decimal_amount(units: int, currency: str = DEFAULT_CURRENCY) -> Decimal:
    """Convert positive integer minor units into an exact quantized ``Decimal`` amount."""
    clean_curr = normalize_and_validate_currency(currency, allow_none=False, field_name="currency")
    assert clean_curr is not None
    if isinstance(units, bool) or not isinstance(units, int) or units <= 0:
        raise ValueError("Minor-unit amount must be a positive integer")
    exponent = get_currency_exponent(clean_curr)
    quant = Decimal(10) ** -exponent
    return (Decimal(units) / (Decimal(10) ** exponent)).quantize(quant)


def format_decimal_amount_for_currency(amount: Decimal, currency: str = DEFAULT_CURRENCY) -> str:
    """Format a validated ``Decimal`` amount string with the exact minor-unit scale of ``currency``."""
    clean_curr = normalize_and_validate_currency(currency, allow_none=False, field_name="currency")
    assert clean_curr is not None
    dec = validate_decimal_amount_precision(amount, clean_curr, field_name="amount")
    exponent = get_currency_exponent(clean_curr)
    quant = Decimal(10) ** -exponent
    return f"{dec.quantize(quant)}"
