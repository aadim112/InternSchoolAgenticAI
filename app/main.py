"""FastAPI application entrypoint and lifespan wiring."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.security import RequestSizeLimitMiddleware, SlidingWindowRateLimiter
from app.services.github_service import GitHubService
from app.services.model_router import ModelRouter
from app.services.ollama_service import OllamaService
from app.services.response_validator import ResponseValidator
from app.utils.logging import get_logger, setup_logging


def create_application(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    setup_logging(resolved_settings.log_level, json_logs=resolved_settings.json_logs)
    logger = get_logger(__name__)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ollama_service = OllamaService(
            base_url=resolved_settings.ollama_base_url,
            connect_timeout_seconds=resolved_settings.ollama_connect_timeout_seconds,
            request_timeout_seconds=resolved_settings.ollama_timeout_seconds,
            default_keep_alive=resolved_settings.ollama_keep_alive,
            max_concurrent_generations=resolved_settings.max_concurrent_generations,
            queue_timeout_seconds=resolved_settings.generation_queue_timeout_seconds,
        )
        model_router = ModelRouter(settings=resolved_settings, provider=ollama_service)
        response_validator = ResponseValidator(max_retries=resolved_settings.validation_max_retries)
        github_service = GitHubService(settings=resolved_settings)
        rate_limiter = SlidingWindowRateLimiter(
            max_requests=resolved_settings.rate_limit_requests,
            window_seconds=resolved_settings.rate_limit_window_seconds,
        )

        app.state.settings = resolved_settings
        app.state.ollama_service = ollama_service
        app.state.model_router = model_router
        app.state.response_validator = response_validator
        app.state.github_service = github_service
        app.state.rate_limiter = rate_limiter

        logger.info(
            "Local AI Engine initialized",
            extra={
                "extra_data": {
                    "version": resolved_settings.app_version,
                    "ollama_base_url": resolved_settings.ollama_base_url,
                    "default_model": resolved_settings.default_model,
                    "max_concurrent_generations": resolved_settings.max_concurrent_generations,
                }
            },
        )
        try:
            yield
        finally:
            await github_service.aclose()
            await ollama_service.aclose()
            logger.info("Local AI Engine shut down cleanly")

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Modular self-hosted AI API platform backed by host-level Ollama inference, "
            "centralized model routing, and strict structured output validation."
        ),
        lifespan=lifespan,
    )

    # Explicit CORS allowlist only; empty list disables cross-origin requests by default
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["X-API-Key", "Content-Type"],
    )
    app.add_middleware(
        RequestSizeLimitMiddleware,
        max_bytes=resolved_settings.max_request_size_bytes,
    )

    register_exception_handlers(app)
    app.include_router(api_router)
    return app


app = create_application()
