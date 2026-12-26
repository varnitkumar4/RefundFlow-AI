
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.utils.currency import (
    normalize_and_validate_currency,
    validate_decimal_amount_precision,
)


class PaymentTransactionCreate(BaseModel):
    order_id: int = Field(gt=0)

    payment_amount: Decimal = Field(
        gt=0,
        max_digits=12,
        decimal_places=3,
    )

    payment_status: str = Field(min_length=2, max_length=30)

    payment_method: str = Field(min_length=2, max_length=50)
    currency: str | None = Field(default=None, max_length=16)
    provider_payment_id: str | None = Field(default=None, max_length=128)
    payment_provider: str | None = Field(default=None, max_length=40)

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: Any) -> str | None:
        return normalize_and_validate_currency(value, allow_none=True, field_name="currency")

    @model_validator(mode="after")
    def _validate_amount_precision(self) -> "PaymentTransactionCreate":
        validate_decimal_amount_precision(
            self.payment_amount,
            self.currency,
            field_name="payment_amount",
        )
        return self


class PaymentTransactionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    transaction_id: int
    order_id: int
    payment_amount: Decimal
    payment_status: str
    payment_method: str
    currency: str | None = None
    provider_payment_id: str | None = None
    payment_provider: str | None = None
