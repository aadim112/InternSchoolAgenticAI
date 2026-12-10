"""Generic custom AI processing endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.dependencies import enforce_rate_limit, get_custom_service
from app.schemas.common import APIResponse
from app.schemas.custom import CustomRequest, CustomResult
from app.services.custom_service import CustomService

router = APIRouter(prefix="/api", tags=["AI Operations"])


@router.post(
    "/custom",
    response_model=APIResponse[CustomResult],
    dependencies=[Depends(enforce_rate_limit)],
    summary="Execute custom AI prompt",
)
async def process_custom_prompt(
    payload: CustomRequest,
    service: CustomService = Depends(get_custom_service),
) -> APIResponse[CustomResult]:
    """Run a custom AI operation returning validated text or JSON output."""
    output = await service.process(payload)
    return APIResponse(
        success=True,
        operation=output.operation,
        model_used=output.model_used,
        execution_time=output.execution_time,
        result=output.result,
    )
