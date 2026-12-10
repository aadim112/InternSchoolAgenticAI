"""Project roadmap and task creation AI endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.dependencies import enforce_rate_limit, get_task_creating_service
from app.schemas.common import APIResponse
from app.schemas.task_creating import TaskCreatingRequest, TaskCreatingResult
from app.services.task_creating_service import TaskCreatingService

router = APIRouter(prefix="/api", tags=["AI Operations"])


@router.post(
    "/taskCreating",
    response_model=APIResponse[TaskCreatingResult],
    dependencies=[Depends(enforce_rate_limit)],
    summary="Generate structured project development roadmap",
)
async def create_project_tasks(
    payload: TaskCreatingRequest,
    service: TaskCreatingService = Depends(get_task_creating_service),
) -> APIResponse[TaskCreatingResult]:
    """Analyze project requirements and return prioritized, dependency-checked tasks."""
    output = await service.create_tasks(payload)
    return APIResponse(
        success=True,
        operation=output.operation,
        model_used=output.model_used,
        execution_time=output.execution_time,
        result=output.result,
    )
