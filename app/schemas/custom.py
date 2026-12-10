"""Schemas for the generic POST /api/custom endpoint."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class CustomRequest(BaseModel):
    """Generic AI processing request supporting text or JSON responses."""

    prompt: str = Field(..., min_length=1, max_length=20000, description="User prompt for the model.")
    system_instruction: str | None = Field(
        default=None,
        max_length=4000,
        description="Optional system instruction overriding the default system prompt.",
    )
    model: str | None = Field(
        default=None,
        max_length=128,
        description="Optional Ollama model name override (uses configured default if omitted).",
    )
    response_format: Literal["text", "json"] = Field(
        default="text",
        description="Desired output format: 'text' or 'json'.",
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Optional sampling temperature override.",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=16,
        le=4096,
        description="Optional maximum tokens to generate.",
    )

    @field_validator("prompt")
    @classmethod
    def _validate_prompt(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Prompt must not be blank.")
        return cleaned

    @field_validator("system_instruction", "model")
    @classmethod
    def _clean_optional_str(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class CustomResult(BaseModel):
    """Structured wrapper for generic custom AI responses."""

    response_format: Literal["text", "json"]
    content: str | dict[str, Any] | list[Any]
