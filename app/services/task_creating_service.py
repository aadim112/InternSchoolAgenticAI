"""Project roadmap and task creation AI service."""

from __future__ import annotations

from app.prompts.task_creating import TASK_CREATING_PROMPT_SPEC, build_task_creating_prompt
from app.schemas.task_creating import TaskCreatingRequest, TaskCreatingResult
from app.services.base_service import BaseStructuredAIService, OperationOutput
from app.services.model_router import ModelRouter
from app.services.ollama_service import InferenceProvider
from app.services.response_validator import ResponseValidator


class TaskCreatingService:
    """Generates coherent, dependency-validated development roadmaps using an LLM."""

    def __init__(
        self,
        *,
        model_router: ModelRouter,
        provider: InferenceProvider,
        validator: ResponseValidator,
    ) -> None:
        self._runner = BaseStructuredAIService[TaskCreatingRequest, TaskCreatingResult](
            prompt_spec=TASK_CREATING_PROMPT_SPEC,
            prompt_builder=build_task_creating_prompt,
            model_router=model_router,
            provider=provider,
            validator=validator,
            api_operation_name="taskCreating",
        )

    async def create_tasks(self, request: TaskCreatingRequest) -> OperationOutput[TaskCreatingResult]:
        """Generate and validate a multi-module project task roadmap."""
        return await self._runner.execute(request)
