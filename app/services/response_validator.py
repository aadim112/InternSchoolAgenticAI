"""Structured AI output parsing, Pydantic validation, and controlled retry."""

from __future__ import annotations

import json
import re
from typing import Any, Awaitable, Callable, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.exceptions import ValidationFailedError
from app.services.ollama_service import LLMGenerationResult
from app.utils.logging import get_logger

logger = get_logger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)

_CODE_FENCE_PATTERN = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


def strip_markdown_fences(raw_text: str) -> str:
    """Remove outer markdown code fences if the model wrapped JSON output."""
    match = _CODE_FENCE_PATTERN.match(raw_text.strip())
    if match:
        return match.group(1).strip()
    return raw_text.strip()


class ResponseValidator:
    """Validates raw LLM outputs against Pydantic schemas with optional controlled retry."""

    def __init__(self, max_retries: int = 1) -> None:
        self.max_retries = max_retries

    @staticmethod
    def parse_json(raw_text: str) -> Any:
        """Parse JSON text strictly, stripping markdown fences only if present."""
        cleaned = strip_markdown_fences(raw_text)
        if not cleaned:
            raise ValueError("Model returned an empty response.")
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON returned by model: {exc.msg} at position {exc.pos}.") from exc

    def validate_model(self, raw_text: str, schema_cls: type[SchemaT]) -> SchemaT:
        """Parse JSON and validate against the given Pydantic v2 schema."""
        parsed = self.parse_json(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object matching the response schema.")
        try:
            return schema_cls.model_validate(parsed)
        except ValidationError as exc:
            errors = [
                f"{'.'.join(str(part) for part in err['loc']) or 'root'}: {err['msg']}"
                for err in exc.errors()
            ]
            raise ValueError("; ".join(errors)) from exc

    async def execute_with_validation(
        self,
        *,
        operation: str,
        schema_cls: type[SchemaT],
        initial_call: Callable[[], Awaitable[LLMGenerationResult]],
        retry_call: Callable[[str, str], Awaitable[LLMGenerationResult]],
    ) -> tuple[SchemaT, LLMGenerationResult]:
        """Run inference and validate output, performing up to max_retries controlled regenerations."""
        total_time = 0.0
        last_error = "Unknown validation error."
        raw_content = ""

        result = await initial_call()
        total_time += result.execution_time
        raw_content = result.content

        for attempt in range(self.max_retries + 1):
            try:
                validated = self.validate_model(raw_content, schema_cls)
                final_result = LLMGenerationResult(
                    content=result.content,
                    model=result.model,
                    execution_time=round(total_time, 3),
                    prompt_eval_count=result.prompt_eval_count,
                    eval_count=result.eval_count,
                    done_reason=result.done_reason,
                    raw_metadata=result.raw_metadata,
                )
                return validated, final_result
            except ValueError as exc:
                last_error = str(exc)
                logger.warning(
                    "AI output validation failed for operation '%s' (attempt %d/%d): %s",
                    operation,
                    attempt + 1,
                    self.max_retries + 1,
                    last_error,
                )
                if attempt >= self.max_retries:
                    break

                result = await retry_call(raw_content, last_error)
                total_time += result.execution_time
                raw_content = result.content

        raise ValidationFailedError(
            f"Model failed to produce a valid structured response for '{operation}' after "
            f"{self.max_retries + 1} attempt(s).",
            details={"validation_error": last_error},
        )

    async def execute_json_with_validation(
        self,
        *,
        operation: str,
        initial_call: Callable[[], Awaitable[LLMGenerationResult]],
        retry_call: Callable[[str, str], Awaitable[LLMGenerationResult]],
    ) -> tuple[dict[str, Any] | list[Any], LLMGenerationResult]:
        """Validate generic JSON object/array output without a fixed Pydantic model."""
        total_time = 0.0
        last_error = "Unknown JSON error."

        result = await initial_call()
        total_time += result.execution_time
        raw_content = result.content

        for attempt in range(self.max_retries + 1):
            try:
                parsed = self.parse_json(raw_content)
                if not isinstance(parsed, (dict, list)):
                    raise ValueError("Expected a valid JSON object or array.")
                final_result = LLMGenerationResult(
                    content=result.content,
                    model=result.model,
                    execution_time=round(total_time, 3),
                    prompt_eval_count=result.prompt_eval_count,
                    eval_count=result.eval_count,
                    done_reason=result.done_reason,
                    raw_metadata=result.raw_metadata,
                )
                return parsed, final_result
            except ValueError as exc:
                last_error = str(exc)
                logger.warning(
                    "Generic JSON validation failed for '%s' (attempt %d/%d): %s",
                    operation,
                    attempt + 1,
                    self.max_retries + 1,
                    last_error,
                )
                if attempt >= self.max_retries:
                    break

                result = await retry_call(raw_content, last_error)
                total_time += result.execution_time
                raw_content = result.content

        raise ValidationFailedError(
            f"Model failed to produce valid JSON for '{operation}' after {self.max_retries + 1} attempt(s).",
            details={"validation_error": last_error},
        )
