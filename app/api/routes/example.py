"""Template API route for creating new AI endpoints.

To add a new endpoint:
1. Create schemas in app/schemas/<name>.py
2. Create prompt template in app/prompts/<name>.py
3. Create service in app/services/<name>_service.py
4. Add dependency provider in app/core/dependencies.py
5. Copy this route to app/api/routes/<name>.py and register it in app/api/router.py
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.dependencies import enforce_rate_limit, get_example_service
from app.schemas.common import APIResponse
from app.schemas.example import ExampleRequest, ExampleResult
from app.services.example_service import ExampleService

router = APIRouter(prefix="/api", tags=["Template API"])


@router.post(
    "/example",
    response_model=APIResponse[ExampleResult],
    dependencies=[Depends(enforce_rate_limit)],
    summary="Example structured AI endpoint template",
)
async def run_example(
    payload: ExampleRequest,
    service: ExampleService = Depends(get_example_service),
) -> APIResponse[ExampleResult]:
    """Reference endpoint demonstrating auth, rate limiting, routing, and schema validation."""
    output = await service.run(payload)
    return APIResponse(
        success=True,
        operation=output.operation,
        model_used=output.model_used,
        execution_time=output.execution_time,
        result=output.result,
    )
