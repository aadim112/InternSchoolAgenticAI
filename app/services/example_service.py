"""Template service wrapping BaseStructuredAIService.

Copy this file (e.g., to app/services/<operation>_service.py) to wire a new
PromptSpec and prompt builder into ModelRouter, OllamaService, and ResponseValidator.
"""

from __future__ import annotations

from app.prompts.example import EXAMPLE_PROMPT_SPEC, build_example_prompt
from app.schemas.example import ExampleRequest, ExampleResult
from app.services.base_service import BaseStructuredAIService, OperationOutput
from app.services.model_router import ModelRouter
from app.services.ollama_service import InferenceProvider
from app.services.response_validator import ResponseValidator


class ExampleService:
    """Reference service showing how to orchestrate a structured AI endpoint."""

    def __init__(
        self,
        *,
        model_router: ModelRouter,
        provider: InferenceProvider,
        validator: ResponseValidator,
    ) -> None:
        self._runner = BaseStructuredAIService[ExampleRequest, ExampleResult](
            prompt_spec=EXAMPLE_PROMPT_SPEC,
            prompt_builder=build_example_prompt,
            model_router=model_router,
            provider=provider,
            validator=validator,
            api_operation_name="example",
        )

    async def run(self, request: ExampleRequest) -> OperationOutput[ExampleResult]:
        """Execute the example operation and return validated structured output."""
        return await self._runner.execute(request)
