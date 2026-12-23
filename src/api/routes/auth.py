from fastapi import APIRouter, Depends

from src.api.dependencies import AuthenticatedCaller, get_current_caller
from src.api.schemas import APIErrorResponse, CallerIdentityResponse

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@router.get(
    "/me",
    response_model=CallerIdentityResponse,
    responses={401: {"model": APIErrorResponse}},
)
def get_authenticated_caller_identity(
    caller: AuthenticatedCaller = Depends(get_current_caller),
) -> CallerIdentityResponse:
    """Return the server-verified caller identity and role without exposing tokens."""
    return CallerIdentityResponse(
        caller_id=caller.caller_id,
        role=caller.role,
        customer_id=caller.customer_id,
        reviewer_id=caller.reviewer_id,
        is_dev_auth=caller.is_dev_auth,
    )
