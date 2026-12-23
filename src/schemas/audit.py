
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class AuditLogCreate(BaseModel):
    refund_id: int | None = Field(default=None, gt=0)

    event_type: str = Field(min_length=1, max_length=100)

    description: str = Field(min_length=1, max_length=1000)


class AuditLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    log_id: int
    refund_id: int | None
    event_type: str
    description: str
    created_at: datetime
