"""Root and health check endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.config import Settings
from app.core.dependencies import get_app_settings, get_model_router, get_ollama_service
from app.schemas.common import ComponentHealth, HealthResponse, RootResponse
from app.services.model_router import ModelRouter
from app.services.ollama_service import InferenceProvider

router = APIRouter(tags=["System"])


@router.get("/", response_model=RootResponse, summary="Service metadata")
async def get_root(settings: Settings = Depends(get_app_settings)) -> RootResponse:
    """Return application name, version, and operational status."""
    return RootResponse(
        name=settings.app_name,
        version=settings.app_version,
        status="running",
    )


@router.get("/health", response_model=HealthResponse, summary="Component health check")
async def get_health(
    settings: Settings = Depends(get_app_settings),
    ollama_service: InferenceProvider = Depends(get_ollama_service),
    model_router: ModelRouter = Depends(get_model_router),
) -> HealthResponse:
    """Check backend, Ollama connectivity, model availability, and configuration status."""
    backend_health = ComponentHealth(
        status="healthy",
        details={
            "name": settings.app_name,
            "version": settings.app_version,
            "environment": settings.environment,
        },
    )

    config_ok, config_issues = settings.is_configuration_valid()
    config_health = ComponentHealth(
        status="healthy" if config_ok else "degraded",
        details={
            "default_model": settings.default_model,
            "max_concurrent_generations": settings.max_concurrent_generations,
            "keep_alive": settings.ollama_keep_alive,
            "configured_operations": list(model_router.list_configured_operations().keys()),
            "github_org": settings.github_org,
            "github_default_repo": settings.github_default_repo,
            "github_token_configured": bool(settings.github_token),
            "github_app_configured": bool(
                settings.github_app_id is not None
                and settings.github_installation_id is not None
                and settings.github_private_key_path
            ),
            "issues": config_issues,
        },
    )

    ollama_ok, ollama_details = await ollama_service.check_health()
    ollama_health = ComponentHealth(
        status="healthy" if ollama_ok else "unhealthy",
        details=ollama_details,
    )

    if not ollama_ok:
        models_health = ComponentHealth(
            status="unhealthy",
            details={"error": "Cannot inspect models while Ollama is unreachable."},
        )
    else:
        try:
            installed = await model_router.get_available_models(force_refresh=True)
            names = [m.name for m in installed]
            default_present = (
                settings.default_model in names
                or (":" not in settings.default_model and f"{settings.default_model}:latest" in names)
            )
            models_status = "healthy" if (names and default_present) else "degraded"
            models_health = ComponentHealth(
                status=models_status,
                details={
                    "count": len(names),
                    "available_models": names,
                    "default_model_available": default_present,
                },
            )
        except Exception as exc:
            models_health = ComponentHealth(
                status="unhealthy",
                details={"error": str(exc)},
            )

    components = {
        "backend": backend_health,
        "ollama": ollama_health,
        "models": models_health,
        "configuration": config_health,
    }

    statuses = {comp.status for comp in components.values()}
    if "unhealthy" in statuses:
        overall_status = "unhealthy"
    elif "degraded" in statuses:
        overall_status = "degraded"
    else:
        overall_status = "healthy"

    return HealthResponse(status=overall_status, components=components)
