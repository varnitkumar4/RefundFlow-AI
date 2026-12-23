
from decimal import Decimal

from pydantic import BaseModel, Field , ConfigDict


class RefundRequestCreate(BaseModel):
    order_id: int = Field(gt=0)
    transaction_id: int = Field(gt=0)
    refund_amount: Decimal = Field(gt=0, max_digits=10, decimal_places=2)
    refund_reason: str = Field(min_length=3, max_length=500)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)




class RefundRequestResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    refund_id: int
    order_id: int
    transaction_id: int
    refund_amount: Decimal
    refund_reason: str
    refund_status: str
    idempotency_key: str | None = None