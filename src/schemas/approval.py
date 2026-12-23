
from pydantic import BaseModel, ConfigDict, Field


class HumanApprovalCreate(BaseModel):
    refund_id: int = Field(gt=0)
    reviewer_id: str = Field(min_length=1, max_length=100)
    decision: str = Field(min_length=1, max_length=30)
    comments: str | None = Field(default=None, max_length=500)


class HumanApprovalResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    approval_id: int
    refund_id: int
    reviewer_id: str
    decision: str
    comments: str | None
