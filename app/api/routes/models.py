"""Model discovery endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.dependencies import enforce_rate_limit, get_model_router
from app.schemas.common import ModelsResponse
from app.services.model_router import ModelRouter

router = APIRouter(prefix="/api", tags=["Models"])


@router.get(
    "/models",
    response_model=ModelsResponse,
    dependencies=[Depends(enforce_rate_limit)],
    summary="List available local Ollama models",
)
async def list_models(
    model_router: ModelRouter = Depends(get_model_router),
) -> ModelsResponse:
    """Return all locally available models registered in Ollama."""
    models = await model_router.get_available_models(force_refresh=True)
    return ModelsResponse(success=True, count=len(models), models=models)
