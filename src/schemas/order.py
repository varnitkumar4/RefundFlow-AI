
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class OrderCreate(BaseModel):
    customer_id: int = Field(gt=0)
    total_amount: Decimal = Field(
        gt=0,
        max_digits=10,
        decimal_places=2
    )


class OrderResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    order_id: int
    customer_id: int
    total_amount: Decimal
