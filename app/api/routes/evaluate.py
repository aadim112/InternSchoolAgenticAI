"""Evaluation AI endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.dependencies import enforce_rate_limit, get_evaluate_service
from app.schemas.common import APIResponse
from app.schemas.evaluate import EvaluateRequest, EvaluateResult
from app.services.evaluate_service import EvaluateService

router = APIRouter(prefix="/api", tags=["AI Operations"])


@router.post(
    "/evaluate_task",
    response_model=APIResponse[EvaluateResult],
    dependencies=[Depends(enforce_rate_limit)],
    summary="Evaluate GitHub commits against task test cases and goals",
)
async def evaluate_information(
    payload: EvaluateRequest,
    service: EvaluateService = Depends(get_evaluate_service),
) -> APIResponse[EvaluateResult]:
    """Retrieve GitHub commit code changes and evaluate test cases, score, and feedback."""
    output = await service.evaluate(payload)
    return APIResponse(
        success=True,
        operation=output.operation,
        model_used=output.model_used,
        execution_time=output.execution_time,
        result=output.result,
    )
