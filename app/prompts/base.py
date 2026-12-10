"""Base prompt specification for modular AI operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


@dataclass(frozen=True)
class PromptSpec(Generic[InputT, OutputT]):
    """Encapsulates system instruction, prompt template builder, and output schema."""

    operation: str
    system_instruction: str
    output_schema: type[OutputT]

    def json_schema(self) -> dict[str, Any]:
        """Return the JSON Schema used for Ollama structured output enforcement."""
        return self.output_schema.model_json_schema()
