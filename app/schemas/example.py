from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ExampleRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=5,
        max_length=15000,
        description="Input text or topic to analyze.",
    )
    focus: str = Field(
        default="general",
        min_length=2,
        max_length=64,
        description="Optional perspective or focus area.",
    )

    @field_validator("text", "focus")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ExampleResult(BaseModel):
    summary: str = Field(..., min_length=1, description="Concise summary of the input.")
    key_points: list[str] = Field(..., min_length=1, description="Main takeaways extracted by the model.")
    confidence_note: str = Field(..., min_length=1, description="Short note on certainty or assumptions.")
