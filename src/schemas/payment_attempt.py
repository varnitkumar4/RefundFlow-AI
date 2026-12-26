
from pydantic import BaseModel, ConfigDict, Field


class PaymentAttemptCreate(BaseModel):
    refund_id: int = Field(gt=0)

    attempt_number: int = Field(ge=1, le=3)

    attempt_status: str = Field(min_length=1, max_length=30)

    failure_reason: str | None = Field(default=None, max_length=500)
    gateway_reference: str | None = Field(default=None, max_length=128)
    provider_name: str | None = Field(default=None, max_length=40)


class PaymentAttemptResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    attempt_id: int
    refund_id: int
    attempt_number: int
    attempt_status: str
    failure_reason: str | None
    gateway_reference: str | None = None
    provider_name: str | None = None
