
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class PaymentTransactionCreate(BaseModel):
    order_id: int = Field(gt=0)

    payment_amount: Decimal = Field(
        gt=0,
        max_digits=10,
        decimal_places=2
    )

    payment_status: str = Field(min_length=2, max_length=30)

    payment_method: str = Field(min_length=2, max_length=50)


class PaymentTransactionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    transaction_id: int
    order_id: int
    payment_amount: Decimal
    payment_status: str
    payment_method: str
