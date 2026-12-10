"""Reusable base runner for structured AI operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

from pydantic import BaseModel

from app.prompts.base import PromptSpec
from app.services.model_router import ModelRouter
from app.services.ollama_service import InferenceProvider
from app.services.response_validator import ResponseValidator

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


@dataclass(frozen=True)
class OperationOutput(Generic[OutputT]):
    """Normalized service output returned to API route handlers."""

    operation: str
    model_used: str
    execution_time: float
    result: OutputT


class BaseStructuredAIService(Generic[InputT, OutputT]):
    """Shared orchestration pipeline for prompt-driven structured AI operations."""

    def __init__(
        self,
        *,
        prompt_spec: PromptSpec[InputT, OutputT],
        prompt_builder: Callable[[InputT], str],
        model_router: ModelRouter,
        provider: InferenceProvider,
        validator: ResponseValidator,
        api_operation_name: str | None = None,
    ) -> None:
        self._prompt_spec = prompt_spec
        self._prompt_builder = prompt_builder
        self._model_router = model_router
        self._provider = provider
        self._validator = validator
        self._api_operation_name = api_operation_name or prompt_spec.operation

    async def execute(
        self,
        request: InputT,
        *,
        user_prompt: str | None = None,
    ) -> OperationOutput[OutputT]:
        """Resolve model, invoke LLM with JSON Schema, validate, and return typed output."""
        resolved = await self._model_router.resolve_model(self._prompt_spec.operation)
        effective_prompt = user_prompt if user_prompt is not None else self._prompt_builder(request)
        schema = self._prompt_spec.json_schema()

        async def _initial_call():
            return await self._provider.generate(
                model=resolved.model,
                prompt=effective_prompt,
                system_prompt=self._prompt_spec.system_instruction,
                json_schema=schema,
                temperature=resolved.temperature,
                max_tokens=resolved.max_tokens,
                keep_alive=resolved.keep_alive,
            )

        async def _retry_call(previous_output: str, validation_error: str):
            correction_prompt = (
                f"{effective_prompt}\n\n"
                "Your previous JSON response failed schema validation.\n"
                f"Validation error: {validation_error}\n"
                f"Previous output:\n{previous_output[:1500]}\n\n"
                "Return ONLY corrected valid JSON that strictly satisfies the required schema."
            )
            return await self._provider.generate(
                model=resolved.model,
                prompt=correction_prompt,
                system_prompt=self._prompt_spec.system_instruction,
                json_schema=schema,
                temperature=min(resolved.temperature, 0.2),
                max_tokens=resolved.max_tokens,
                keep_alive=resolved.keep_alive,
            )

        validated, generation = await self._validator.execute_with_validation(
            operation=self._api_operation_name,
            schema_cls=self._prompt_spec.output_schema,
            initial_call=_initial_call,
            retry_call=_retry_call,
        )

        return OperationOutput(
            operation=self._api_operation_name,
            model_used=generation.model,
            execution_time=generation.execution_time,
            result=validated,
        )
