"""Schemas for the POST /api/evaluate_task endpoint."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

_COMMIT_HEX_RE = re.compile(r"^[0-9a-fA-F]{6,40}$")


def _to_single_line(text: str) -> str:
    """Collapse newlines and excessive whitespace into a clean single line."""
    return " ".join(text.split())


class TestCaseInput(BaseModel):
    """Structured test case entry if provided as an object instead of a plain string."""

    id: str | int | None = None
    name: str | None = None
    description: str = Field(..., min_length=1, max_length=2000)
    expected: str | None = Field(default=None, max_length=2000)


class EvaluateRequest(BaseModel):
    """Input payload for evaluating task implementation commits against test cases and goals."""

    model_config = ConfigDict(populate_by_name=True)

    id: str | int = Field(
        ...,
        validation_alias=AliasChoices("id", "Id", "ID"),
        description="Task or submission identifier.",
    )
    title: str = Field(..., min_length=2, max_length=200, description="Task title.")
    test_cases: list[str | TestCaseInput] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Test cases to evaluate against the retrieved GitHub code changes.",
    )
    task_details: str = Field(
        ...,
        min_length=5,
        max_length=15000,
        description="Detailed task specification and requirements.",
    )
    goals: str | list[str] = Field(
        ...,
        description="Project or task goals (single string or list of goal statements).",
    )
    commits: list[str] = Field(
        ...,
        min_length=1,
        max_length=25,
        description="List of GitHub commit SHA hashes to inspect.",
    )
    repo: str | None = Field(
        default=None,
        validation_alias=AliasChoices("repo", "repository", "repo_url", "github_repo"),
        max_length=256,
        description=(
            "GitHub repository ('org/repo', repo name when GITHUB_ORG is configured, or GitHub URL). "
            "Falls back to GITHUB_DEFAULT_REPO if omitted."
        ),
    )

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str | int) -> str | int:
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise ValueError("id must not be blank.")
            return cleaned
        return value

    @field_validator("title", "task_details")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @field_validator("test_cases")
    @classmethod
    def _validate_test_cases(cls, value: list[str | TestCaseInput]) -> list[str | TestCaseInput]:
        cleaned: list[str | TestCaseInput] = []
        for item in value:
            if isinstance(item, str):
                text = item.strip()
                if not text:
                    raise ValueError("Test case strings must not be empty.")
                cleaned.append(text)
            else:
                item.description = item.description.strip()
                if not item.description:
                    raise ValueError("Test case description must not be blank.")
                cleaned.append(item)
        return cleaned

    @field_validator("goals")
    @classmethod
    def _validate_goals(cls, value: str | list[str]) -> str | list[str]:
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise ValueError("goals must not be blank.")
            return cleaned
        cleaned_list = [g.strip() for g in value if g and g.strip()]
        if not cleaned_list:
            raise ValueError("goals list must contain at least one non-empty goal.")
        return cleaned_list

    @field_validator("commits")
    @classmethod
    def _validate_commits(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw_sha in value:
            sha = raw_sha.strip()
            if not _COMMIT_HEX_RE.match(sha):
                raise ValueError(
                    f"Invalid commit hash '{raw_sha}'. Expected 6 to 40 hexadecimal characters."
                )
            key = sha.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(sha)
        if not cleaned:
            raise ValueError("At least one valid commit hash is required.")
        return cleaned

    @field_validator("repo")
    @classmethod
    def _clean_repo(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ErrorSummary(BaseModel):
    """One-line summary of an error or missing requirement for a failed test case."""

    test_case: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1, description="Single-line summary of the error.")

    @field_validator("test_case", "summary")
    @classmethod
    def _normalize_single_line(cls, value: str) -> str:
        cleaned = _to_single_line(value)
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class TestCaseFeedback(BaseModel):
    """One-line per-test-case evaluation feedback."""

    test_case: str = Field(..., min_length=1)
    status: Literal["passed", "failed"]
    feedback: str = Field(
        ...,
        min_length=1,
        description=(
            "One-line feedback: if failed, what changes to make; "
            "if passed, what the user has implemented."
        ),
    )

    @field_validator("test_case", "feedback")
    @classmethod
    def _normalize_single_line(cls, value: str) -> str:
        cleaned = _to_single_line(value)
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class EvaluateResult(BaseModel):
    """Structured AI evaluation result for commit-based code review."""

    id: str | int
    title: str = Field(..., min_length=1)
    failed_test_cases: list[str] = Field(
        default_factory=list,
        description="Names or descriptions of test cases that failed.",
    )
    error_summaries: list[ErrorSummary] = Field(
        default_factory=list,
        description="One-line error summarization for each failed test case.",
    )
    evaluation_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Percentage evaluation score from 0 to 100.",
    )
    evaluation_feedback: list[TestCaseFeedback] = Field(
        ...,
        min_length=1,
        description="One-line pass/fail feedback for every evaluated test case.",
    )
