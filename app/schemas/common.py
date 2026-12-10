"""Shared request, response, health, and model schemas."""

from __future__ import annotations

from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class APIResponse(BaseModel, Generic[T]):
    """Standard envelope returned by all AI operation endpoints."""

    success: bool = True
    operation: str
    model_used: str
    execution_time: float = Field(..., ge=0.0, description="Inference execution time in seconds.")
    result: T


class ErrorDetail(BaseModel):
    """Structured error detail payload."""

    code: str
    message: str
    details: Any = None


class ErrorResponse(BaseModel):
    """Standard error envelope returned on failures."""

    success: bool = False
    error: ErrorDetail


class RootResponse(BaseModel):
    """Service metadata returned by GET /."""

    name: str
    version: str
    status: Literal["running"] = "running"


class ComponentHealth(BaseModel):
    """Health report for an individual backend subsystem."""

    status: Literal["healthy", "degraded", "unhealthy"]
    details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Aggregated health check reporting each component independently."""

    status: Literal["healthy", "degraded", "unhealthy"]
    components: dict[str, ComponentHealth]


class ModelInfo(BaseModel):
    """Metadata describing a locally installed Ollama model."""

    name: str
    size_bytes: int = Field(..., ge=0)
    size_human: str
    available: bool = True
    family: str | None = None
    parameter_size: str | None = None
    quantization_level: str | None = None
    modified_at: str | None = None


class ModelsResponse(BaseModel):
    """Response payload for GET /api/models."""

    success: bool = True
    count: int = Field(..., ge=0)
    models: list[ModelInfo]
