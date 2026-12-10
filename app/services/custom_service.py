"""Generic custom AI processing service."""

from __future__ import annotations

from app.schemas.custom import CustomRequest, CustomResult
from app.services.base_service import OperationOutput
from app.services.model_router import ModelRouter
from app.services.ollama_service import InferenceProvider
from app.services.response_validator import ResponseValidator


class CustomService:
    """Executes flexible text or JSON prompts using centralized routing and validation."""

    def __init__(
        self,
        *,
        model_router: ModelRouter,
        provider: InferenceProvider,
        validator: ResponseValidator,
    ) -> None:
        self._model_router = model_router
        self._provider = provider
        self._validator = validator

    async def process(self, request: CustomRequest) -> OperationOutput[CustomResult]:
        """Run a custom prompt with optional model override and text/JSON formatting."""
        resolved = await self._model_router.resolve_model(
            "custom",
            requested_model=request.model,
            temperature_override=request.temperature,
            max_tokens_override=request.max_tokens,
        )

        if request.response_format == "text":
            generation = await self._provider.generate(
                model=resolved.model,
                prompt=request.prompt,
                system_prompt=request.system_instruction,
                json_schema=None,
                temperature=resolved.temperature,
                max_tokens=resolved.max_tokens,
                keep_alive=resolved.keep_alive,
            )
            return OperationOutput(
                operation="custom",
                model_used=generation.model,
                execution_time=generation.execution_time,
                result=CustomResult(
                    response_format="text",
                    content=generation.content.strip(),
                ),
            )

        json_instruction = (
            f"{request.system_instruction}\nRespond ONLY with valid JSON."
            if request.system_instruction
            else "Respond ONLY with valid JSON."
        )

        async def _initial_call():
            return await self._provider.generate(
                model=resolved.model,
                prompt=request.prompt,
                system_prompt=json_instruction,
                json_schema="json",
                temperature=resolved.temperature,
                max_tokens=resolved.max_tokens,
                keep_alive=resolved.keep_alive,
            )

        async def _retry_call(previous_output: str, validation_error: str):
            correction_prompt = (
                f"{request.prompt}\n\n"
                f"Your previous output was not valid JSON ({validation_error}).\n"
                f"Previous output:\n{previous_output[:1500]}\n\n"
                "Respond ONLY with valid JSON."
            )
            return await self._provider.generate(
                model=resolved.model,
                prompt=correction_prompt,
                system_prompt=json_instruction,
                json_schema="json",
                temperature=min(resolved.temperature, 0.2),
                max_tokens=resolved.max_tokens,
                keep_alive=resolved.keep_alive,
            )

        parsed_json, generation = await self._validator.execute_json_with_validation(
            operation="custom",
            initial_call=_initial_call,
            retry_call=_retry_call,
        )

        return OperationOutput(
            operation="custom",
            model_used=generation.model,
            execution_time=generation.execution_time,
            result=CustomResult(
                response_format="json",
                content=parsed_json,
            ),
        )
