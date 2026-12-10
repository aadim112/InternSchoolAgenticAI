"""Custom domain exceptions and FastAPI exception handlers."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.utils.logging import get_logger

logger = get_logger(__name__)


class AIEngineError(Exception):
    """Base exception for all application errors."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        details: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code
        self.details = details
        self.headers = headers or {}


class AuthenticationError(AIEngineError):
    status_code = status.HTTP_401_UNAUTHORIZED
    error_code = "authentication_failed"


class RateLimitExceededError(AIEngineError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    error_code = "rate_limit_exceeded"


class RequestTooLargeError(AIEngineError):
    status_code = status.HTTP_413_CONTENT_TOO_LARGE
    error_code = "request_too_large"


class ModelConfigurationError(AIEngineError):
    status_code = status.HTTP_400_BAD_REQUEST
    error_code = "invalid_model_configuration"


class ModelNotFoundError(AIEngineError):
    status_code = status.HTTP_404_NOT_FOUND
    error_code = "model_not_available"


class OllamaConnectionError(AIEngineError):
    status_code = status.HTTP_502_BAD_GATEWAY
    error_code = "ollama_connection_error"


class OllamaTimeoutError(AIEngineError):
    status_code = status.HTTP_504_GATEWAY_TIMEOUT
    error_code = "ollama_timeout"


class OllamaServiceError(AIEngineError):
    status_code = status.HTTP_502_BAD_GATEWAY
    error_code = "ollama_service_error"


class ServiceOverloadedError(AIEngineError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "service_overloaded"


class ValidationFailedError(AIEngineError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    error_code = "ai_output_validation_failed"


class GitHubConfigurationError(AIEngineError):
    status_code = status.HTTP_400_BAD_REQUEST
    error_code = "github_configuration_error"


class GitHubResourceNotFoundError(AIEngineError):
    status_code = status.HTTP_404_NOT_FOUND
    error_code = "github_resource_not_found"


class GitHubConnectionError(AIEngineError):
    status_code = status.HTTP_502_BAD_GATEWAY
    error_code = "github_connection_error"


class GitHubTimeoutError(AIEngineError):
    status_code = status.HTTP_504_GATEWAY_TIMEOUT
    error_code = "github_timeout"


class GitHubAPIError(AIEngineError):
    status_code = status.HTTP_502_BAD_GATEWAY
    error_code = "github_api_error"


def _error_payload(code: str, message: str, details: Any = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return {"success": False, "error": error}


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers producing consistent JSON error responses."""

    @app.exception_handler(AIEngineError)
    async def handle_ai_engine_error(request: Request, exc: AIEngineError) -> JSONResponse:
        logger.warning(
            "Application error on %s %s: %s",
            request.method,
            request.url.path,
            exc.message,
            extra={"extra_data": {"error_code": exc.error_code, "status_code": exc.status_code}},
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.error_code, exc.message, exc.details),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": err.get("loc"),
                "msg": err.get("msg"),
                "type": err.get("type"),
            }
            for err in exc.errors()
        ]
        logger.info(
            "Request validation error on %s %s",
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_payload(
                "request_validation_error",
                "Request payload validation failed.",
                sanitized_errors,
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled server error on %s %s",
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload(
                "internal_server_error",
                "An unexpected internal error occurred.",
            ),
        )
