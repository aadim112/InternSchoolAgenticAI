"""Prompt templates for the project roadmap / task creation operation."""

from __future__ import annotations

from app.prompts.base import PromptSpec
from app.schemas.task_creating import TaskCreatingRequest, TaskCreatingResult

TASK_CREATING_SYSTEM_INSTRUCTION = (
    "You are a principal software architect and engineering project planner. "
    "Given a project title, description, and tech stack, design a coherent, ordered engineering roadmap. "
    "Select up to 4 of the most important technologies or technology modules (select 4 when 4 or more are relevant). "
    "For each module, define its purpose and generate multiple concrete, non-duplicate tasks in logical build order. "
    "Use unique task IDs prefixed by module (for example: FE-001, BE-001, DB-001). "
    "Every dependency in a task's dependencies array MUST match an existing task ID defined in the roadmap, "
    "and dependencies must form a directed acyclic graph with no self-references or circular dependencies. "
    "Respond ONLY with valid JSON matching the required schema."
)


def build_task_creating_prompt(request: TaskCreatingRequest) -> str:
    """Build the user prompt for generating a structured project roadmap."""
    tech_list = ", ".join(request.techstack)
    return (
        f"Project Title: {request.title}\n\n"
        f"Project Description:\n\"\"\"\n{request.description}\n\"\"\"\n\n"
        f"Available Tech Stack:\n{tech_list}\n\n"
        "Instructions:\n"
        "1. Set project_title to the exact project title.\n"
        "2. Identify the 4 most critical technologies/modules (or fewer if fewer than 4 technologies apply).\n"
        "3. Define the responsibility (purpose) of each selected technology module.\n"
        "4. Create 2 to 5 concrete implementation tasks per module in logical execution order.\n"
        "5. Assign each task a unique ID (e.g., RN-001, API-001), priority ('high', 'medium', or 'low'), "
        "and accurate dependencies referencing only valid task IDs in this roadmap.\n"
        "6. Avoid duplicate tasks, missing dependency IDs, or circular dependencies."
    )


TASK_CREATING_PROMPT_SPEC: PromptSpec[TaskCreatingRequest, TaskCreatingResult] = PromptSpec(
    operation="task_creating",
    system_instruction=TASK_CREATING_SYSTEM_INSTRUCTION,
    output_schema=TaskCreatingResult,
)
