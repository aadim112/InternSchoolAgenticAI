"""Schemas for the POST /api/taskCreating endpoint."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class TaskCreatingRequest(BaseModel):
    """Input payload for generating a structured project development roadmap."""

    title: str = Field(..., min_length=2, max_length=120, description="Project title.")
    description: str = Field(
        ...,
        min_length=10,
        max_length=15000,
        description="Detailed project requirements and goals.",
    )
    techstack: list[str] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Technologies available or planned for the project.",
    )

    @field_validator("title", "description")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @field_validator("techstack")
    @classmethod
    def _validate_techstack(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            tech = item.strip()
            if not tech:
                raise ValueError("Tech stack entries must not be empty.")
            key = tech.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(tech)
        if not cleaned:
            raise ValueError("At least one technology is required.")
        return cleaned


class ProjectTask(BaseModel):
    """Single actionable engineering task within a technology module."""

    id: str = Field(..., min_length=2, max_length=32)
    title: str = Field(..., min_length=2, max_length=200)
    description: str = Field(..., min_length=5)
    priority: Literal["high", "medium", "low"]
    dependencies: list[str] = Field(default_factory=list)


class TechnologyModule(BaseModel):
    """Technology-specific module containing ordered implementation tasks."""

    technology: str = Field(..., min_length=1)
    purpose: str = Field(..., min_length=3)
    tasks: list[ProjectTask] = Field(..., min_length=1)


class TaskCreatingResult(BaseModel):
    """Structured multi-module project roadmap validated for consistency."""

    project_title: str = Field(..., min_length=1)
    technology_modules: list[TechnologyModule] = Field(..., min_length=1, max_length=4)

    @model_validator(mode="after")
    def _validate_roadmap_integrity(self) -> TaskCreatingResult:
        all_ids: list[str] = []
        seen_ids: set[str] = set()
        for module in self.technology_modules:
            for task in module.tasks:
                if task.id in seen_ids:
                    raise ValueError(f"Duplicate task id detected: '{task.id}'. All task IDs must be unique.")
                seen_ids.add(task.id)
                all_ids.append(task.id)

        task_deps: dict[str, list[str]] = {}
        for module in self.technology_modules:
            for task in module.tasks:
                if task.id in task.dependencies:
                    raise ValueError(f"Task '{task.id}' cannot depend on itself.")
                for dep in task.dependencies:
                    if dep not in seen_ids:
                        raise ValueError(
                            f"Task '{task.id}' has unknown dependency '{dep}'. "
                            f"Dependencies must reference existing task IDs."
                        )
                task_deps[task.id] = task.dependencies

        # Detect dependency cycles via DFS
        visiting: set[str] = set()
        visited: set[str] = set()

        def has_cycle(node: str) -> bool:
            if node in visited:
                return False
            if node in visiting:
                return True
            visiting.add(node)
            for dep in task_deps.get(node, []):
                if has_cycle(dep):
                    return True
            visiting.remove(node)
            visited.add(node)
            return False

        for task_id in all_ids:
            if has_cycle(task_id):
                raise ValueError(f"Circular dependency detected involving task '{task_id}'.")

        return self
