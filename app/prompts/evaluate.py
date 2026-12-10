"""Prompt templates for commit-backed task and test-case evaluation."""

from __future__ import annotations

from app.prompts.base import PromptSpec
from app.schemas.evaluate import EvaluateRequest, EvaluateResult, TestCaseInput

EVALUATE_SYSTEM_INSTRUCTION = (
    "You are a senior software engineer and automated code reviewer. "
    "You will receive a task specification (id, title, task_details, goals), a list of test_cases, "
    "and the actual GitHub code changes retrieved from the submitted commits. "
    "Evaluate whether the code changes satisfy each test case and the task goals. "
    "Strict rules:\n"
    "1. failed_test_cases: list the test cases that are NOT satisfied or broken by the commits (empty array [] if all pass).\n"
    "2. error_summaries: for EACH failed test case, provide a single-line summary of the error, bug, or missing behavior.\n"
    "3. evaluation_score: compute a realistic percentage score from 0 to 100 (for example 75 or 87.5) reflecting how completely the commits fulfill the test cases and goals.\n"
    "4. evaluation_feedback: include an entry for EVERY test case with status 'passed' or 'failed' and a SINGLE-LINE feedback string:\n"
    "   - If status is 'failed': state in one line what specific code changes need to be made.\n"
    "   - If status is 'passed': state in one line what the user has implemented to satisfy it.\n"
    "5. Echo the exact id and title from the request. Respond ONLY with valid JSON matching the required schema."
)


def _format_test_case(index: int, item: str | TestCaseInput) -> str:
    if isinstance(item, str):
        return f"{index}. {item}"
    label_parts: list[str] = []
    if item.id is not None:
        label_parts.append(f"[{item.id}]")
    if item.name:
        label_parts.append(item.name)
    prefix = " ".join(label_parts)
    line = f"{index}. {prefix + ': ' if prefix else ''}{item.description}"
    if item.expected:
        line += f" (Expected: {item.expected})"
    return line


def build_evaluate_prompt(request: EvaluateRequest, code_changes: str = "") -> str:
    """Build the user prompt combining task details, test cases, goals, and GitHub commit diffs."""
    if isinstance(request.goals, list):
        goals_block = "\n".join(f"- {g}" for g in request.goals)
    else:
        goals_block = request.goals

    test_cases_block = "\n".join(
        _format_test_case(idx + 1, tc) for idx, tc in enumerate(request.test_cases)
    )
    commits_block = ", ".join(request.commits)

    return (
        f"Task ID: {request.id}\n"
        f"Task Title: {request.title}\n\n"
        f"Task Details:\n\"\"\"\n{request.task_details}\n\"\"\"\n\n"
        f"Goals:\n{goals_block}\n\n"
        f"Test Cases to Verify:\n{test_cases_block}\n\n"
        f"Submitted Commit Hashes: {commits_block}\n\n"
        f"Retrieved GitHub Code Changes:\n\"\"\"\n{code_changes}\n\"\"\"\n\n"
        "Instructions:\n"
        "- Inspect the retrieved code changes carefully against each test case and goal.\n"
        "- Populate failed_test_cases, one-line error_summaries for each failure, percentage evaluation_score (0-100), "
        "and one-line evaluation_feedback for every test case (what changes to make if failed; what was implemented if passed)."
    )


EVALUATE_PROMPT_SPEC: PromptSpec[EvaluateRequest, EvaluateResult] = PromptSpec(
    operation="evaluate",
    system_instruction=EVALUATE_SYSTEM_INSTRUCTION,
    output_schema=EvaluateResult,
)
