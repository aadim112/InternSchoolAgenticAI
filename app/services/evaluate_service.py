"""Evaluation AI service combining GitHub commit diff retrieval and LLM evaluation."""

from __future__ import annotations

from app.prompts.evaluate import EVALUATE_PROMPT_SPEC, build_evaluate_prompt
from app.schemas.evaluate import EvaluateRequest, EvaluateResult
from app.services.base_service import BaseStructuredAIService, OperationOutput
from app.services.github_service import GitHubService
from app.services.model_router import ModelRouter
from app.services.ollama_service import InferenceProvider
from app.services.response_validator import ResponseValidator


class EvaluateService:
    """Fetches GitHub commit changes and evaluates them against test cases and goals."""

    def __init__(
        self,
        *,
        model_router: ModelRouter,
        provider: InferenceProvider,
        validator: ResponseValidator,
        github_service: GitHubService,
    ) -> None:
        self._github_service = github_service
        self._runner = BaseStructuredAIService[EvaluateRequest, EvaluateResult](
            prompt_spec=EVALUATE_PROMPT_SPEC,
            prompt_builder=build_evaluate_prompt,
            model_router=model_router,
            provider=provider,
            validator=validator,
            api_operation_name="evaluate",
        )

    async def evaluate(self, request: EvaluateRequest) -> OperationOutput[EvaluateResult]:
        """Retrieve GitHub commit diffs, evaluate against test cases, and return structured feedback."""
        repo_full_name, changesets = await self._github_service.fetch_commits(
            commits=request.commits,
            repo=request.repo,
        )
        code_changes = self._github_service.format_changes_for_prompt(repo_full_name, changesets)
        prompt = build_evaluate_prompt(request, code_changes=code_changes)
        return await self._runner.execute(request, user_prompt=prompt)
