"""FastAPI dependency injection providers."""

from __future__ import annotations

from fastapi import Depends, Request, Security

from app.core.config import Settings
from app.core.security import (
    SlidingWindowRateLimiter,
    api_key_header_scheme,
    verify_api_key,
)
from app.services.custom_service import CustomService
from app.services.evaluate_service import EvaluateService
from app.services.github_service import GitHubService
from app.services.model_router import ModelRouter
from app.services.ollama_service import InferenceProvider
from app.services.response_validator import ResponseValidator
from app.services.task_creating_service import TaskCreatingService


def get_app_settings(request: Request) -> Settings:
    """Return Settings attached to application state."""
    return request.app.state.settings


def get_ollama_service(request: Request) -> InferenceProvider:
    """Return shared OllamaService instance."""
    return request.app.state.ollama_service


def get_model_router(request: Request) -> ModelRouter:
    """Return shared ModelRouter instance."""
    return request.app.state.model_router


def get_response_validator(request: Request) -> ResponseValidator:
    """Return shared ResponseValidator instance."""
    return request.app.state.response_validator


def get_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    """Return shared rate limiter instance."""
    return request.app.state.rate_limiter


def get_github_service(request: Request) -> GitHubService:
    """Return shared GitHubService instance."""
    return request.app.state.github_service


async def require_api_key(
    api_key: str | None = Security(api_key_header_scheme),
    settings: Settings = Depends(get_app_settings),
) -> str:
    """Authenticate request via X-API-Key and return anonymized client identifier."""
    return verify_api_key(api_key, settings)


async def enforce_rate_limit(
    request: Request,
    client_id: str = Depends(require_api_key),
    rate_limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
) -> str:
    """Enforce per-client sliding-window rate limits after authentication."""
    client_ip = request.client.host if request.client else "unknown"
    await rate_limiter.check(f"{client_id}:{client_ip}")
    return client_id


def get_evaluate_service(
    model_router: ModelRouter = Depends(get_model_router),
    provider: InferenceProvider = Depends(get_ollama_service),
    validator: ResponseValidator = Depends(get_response_validator),
    github_service: GitHubService = Depends(get_github_service),
) -> EvaluateService:
    """Construct EvaluateService with injected dependencies."""
    return EvaluateService(
        model_router=model_router,
        provider=provider,
        validator=validator,
        github_service=github_service,
    )


def get_task_creating_service(
    model_router: ModelRouter = Depends(get_model_router),
    provider: InferenceProvider = Depends(get_ollama_service),
    validator: ResponseValidator = Depends(get_response_validator),
) -> TaskCreatingService:
    """Construct TaskCreatingService with injected dependencies."""
    return TaskCreatingService(
        model_router=model_router,
        provider=provider,
        validator=validator,
    )


def get_custom_service(
    model_router: ModelRouter = Depends(get_model_router),
    provider: InferenceProvider = Depends(get_ollama_service),
    validator: ResponseValidator = Depends(get_response_validator),
) -> CustomService:
    """Construct CustomService with injected dependencies."""
    return CustomService(
        model_router=model_router,
        provider=provider,
        validator=validator,
    )
