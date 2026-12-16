from __future__ import annotations

from app.prompts.base import PromptSpec
from app.schemas.example import ExampleRequest, ExampleResult

EXAMPLE_SYSTEM_INSTRUCTION = (
    "You are a helpful, concise technical assistant. "
    "Analyze the provided input text with the requested focus and return a clear summary, "
    "bulleted key points, and a brief confidence note. "
    "Respond ONLY with valid JSON matching the required schema."
)


def build_example_prompt(request: ExampleRequest) -> str:
    """Build the user prompt passed to the LLM for the example operation."""
    return (
        f"Focus: {request.focus}\n\n"
        f"Input Text:\n\"\"\"\n{request.text}\n\"\"\"\n\n"
        "Instructions:\n"
        "1. Write a concise summary.\n"
        "2. Extract 2 to 5 key_points.\n"
        "3. Add a brief confidence_note."
    )


EXAMPLE_PROMPT_SPEC: PromptSpec[ExampleRequest, ExampleResult] = PromptSpec(
    operation="example",
    system_instruction=EXAMPLE_SYSTEM_INSTRUCTION,
    output_schema=ExampleResult,
)
