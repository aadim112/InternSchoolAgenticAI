"""Tests for POST /api/taskCreating, roadmap dependency integrity, and explicit model fallback."""

from __future__ import annotations

import json
from typing import Callable

import httpx
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_application
from app.services.model_router import ModelRouter
from app.services.ollama_service import OllamaService

TEST_API_KEY = "test-task-creating-key"


def _create_client(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    model_config_json: str | None = None,
    validation_max_retries: int = 1,
) -> TestClient:
    settings = Settings(
        api_keys=[TEST_API_KEY],
        default_model="qwen2.5:1.5b",
        model_config_json=model_config_json,
        validation_max_retries=validation_max_retries,
        json_logs=False,
    )
    app = create_application(settings)
    client = TestClient(app)
    client.__enter__()

    mock_http = httpx.AsyncClient(
        base_url=settings.ollama_base_url,
        transport=httpx.MockTransport(handler),
    )
    svc = OllamaService(
        base_url=settings.ollama_base_url,
        default_keep_alive=settings.ollama_keep_alive,
        max_concurrent_generations=settings.max_concurrent_generations,
        queue_timeout_seconds=settings.generation_queue_timeout_seconds,
        http_client=mock_http,
    )
    app.state.ollama_service = svc
    app.state.model_router = ModelRouter(settings=settings, provider=svc)
    return client


def _tags_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "models": [
                {"name": "qwen2.5:1.5b", "size": 986000000, "details": {"parameter_size": "1.5B"}}
            ]
        },
    )


def test_task_creating_success():
    roadmap = {
        "project_title": "Nutrio",
        "technology_modules": [
            {
                "technology": "React Native",
                "purpose": "Mobile application development",
                "tasks": [
                    {
                        "id": "RN-001",
                        "title": "Initialize application",
                        "description": "Set up the React Native project.",
                        "priority": "high",
                        "dependencies": [],
                    },
                    {
                        "id": "RN-002",
                        "title": "Implement camera interface",
                        "description": "Build the food scanning interface.",
                        "priority": "high",
                        "dependencies": ["RN-001"],
                    },
                ],
            },
            {
                "technology": "FastAPI",
                "purpose": "Backend API and orchestration",
                "tasks": [
                    {
                        "id": "API-001",
                        "title": "Create scan endpoint",
                        "description": "Expose REST endpoint for nutrition analysis.",
                        "priority": "high",
                        "dependencies": [],
                    }
                ],
            },
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"model": "qwen2.5:1.5b", "message": {"role": "assistant", "content": json.dumps(roadmap)}},
            )
        return httpx.Response(404)

    client = _create_client(handler)
    try:
        response = client.post(
            "/api/taskCreating",
            headers={"X-API-Key": TEST_API_KEY},
            json={
                "title": "Nutrio",
                "description": "A mobile application that scans food labels and provides nutritional analysis.",
                "techstack": ["React Native", "Python", "FastAPI", "Firebase", "Vector Database"],
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["operation"] == "taskCreating"
        assert body["result"]["project_title"] == "Nutrio"
        assert len(body["result"]["technology_modules"]) == 2
        assert body["result"]["technology_modules"][0]["tasks"][1]["dependencies"] == ["RN-001"]
    finally:
        client.__exit__(None, None, None)


def test_task_creating_rejects_invalid_dependencies_and_retries():
    broken_roadmap = {
        "project_title": "Nutrio",
        "technology_modules": [
            {
                "technology": "React Native",
                "purpose": "Mobile UI",
                "tasks": [
                    {
                        "id": "RN-001",
                        "title": "Initialize app",
                        "description": "Setup project skeleton.",
                        "priority": "high",
                        "dependencies": ["UNKNOWN-999"],
                    }
                ],
            }
        ],
    }
    fixed_roadmap = {
        "project_title": "Nutrio",
        "technology_modules": [
            {
                "technology": "React Native",
                "purpose": "Mobile UI",
                "tasks": [
                    {
                        "id": "RN-001",
                        "title": "Initialize app",
                        "description": "Setup project skeleton.",
                        "priority": "high",
                        "dependencies": [],
                    }
                ],
            }
        ],
    }
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        if request.url.path == "/api/chat":
            calls["count"] += 1
            payload = broken_roadmap if calls["count"] == 1 else fixed_roadmap
            return httpx.Response(
                200,
                json={"model": "qwen2.5:1.5b", "message": {"role": "assistant", "content": json.dumps(payload)}},
            )
        return httpx.Response(404)

    client = _create_client(handler, validation_max_retries=1)
    try:
        response = client.post(
            "/api/taskCreating",
            headers={"X-API-Key": TEST_API_KEY},
            json={
                "title": "Nutrio",
                "description": "Mobile application for scanning nutrition labels.",
                "techstack": ["React Native", "FastAPI"],
            },
        )
        assert response.status_code == 200
        assert calls["count"] == 2
        assert response.json()["result"]["technology_modules"][0]["tasks"][0]["dependencies"] == []
    finally:
        client.__exit__(None, None, None)


def test_task_creating_uses_explicitly_configured_fallback_model():
    cfg = json.dumps(
        {
            "task_creating": {
                "model": "qwen2.5:7b",
                "temperature": 0.3,
                "fallback_model": "qwen2.5:1.5b",
            }
        }
    )
    roadmap = {
        "project_title": "Nutrio",
        "technology_modules": [
            {
                "technology": "FastAPI",
                "purpose": "REST API backend",
                "tasks": [
                    {
                        "id": "API-001",
                        "title": "Setup FastAPI",
                        "description": "Bootstrap FastAPI project structure.",
                        "priority": "high",
                        "dependencies": [],
                    }
                ],
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "qwen2.5:1.5b"
            return httpx.Response(
                200,
                json={"model": "qwen2.5:1.5b", "message": {"role": "assistant", "content": json.dumps(roadmap)}},
            )
        return httpx.Response(404)

    client = _create_client(handler, model_config_json=cfg)
    try:
        response = client.post(
            "/api/taskCreating",
            headers={"X-API-Key": TEST_API_KEY},
            json={
                "title": "Nutrio",
                "description": "Mobile application for scanning nutrition labels.",
                "techstack": ["FastAPI"],
            },
        )
        assert response.status_code == 200
        assert response.json()["model_used"] == "qwen2.5:1.5b"
    finally:
        client.__exit__(None, None, None)


def test_task_creating_invalid_payload_returns_422():
    client = _create_client(lambda r: _tags_response())
    try:
        response = client.post(
            "/api/taskCreating",
            headers={"X-API-Key": TEST_API_KEY},
            json={"title": "A", "description": "short", "techstack": []},
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "request_validation_error"
    finally:
        client.__exit__(None, None, None)


def test_task_creating_rejects_circular_dependencies():
    cyclic_roadmap = {
        "project_title": "Nutrio",
        "technology_modules": [
            {
                "technology": "FastAPI",
                "purpose": "Backend",
                "tasks": [
                    {
                        "id": "API-001",
                        "title": "Task A",
                        "description": "Depends on B.",
                        "priority": "high",
                        "dependencies": ["API-002"],
                    },
                    {
                        "id": "API-002",
                        "title": "Task B",
                        "description": "Depends on A.",
                        "priority": "medium",
                        "dependencies": ["API-001"],
                    },
                ],
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"model": "qwen2.5:1.5b", "message": {"role": "assistant", "content": json.dumps(cyclic_roadmap)}},
            )
        return httpx.Response(404)

    client = _create_client(handler, validation_max_retries=1)
    try:
        response = client.post(
            "/api/taskCreating",
            headers={"X-API-Key": TEST_API_KEY},
            json={
                "title": "Nutrio",
                "description": "Mobile application for scanning nutrition labels.",
                "techstack": ["FastAPI"],
            },
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "ai_output_validation_failed"
    finally:
        client.__exit__(None, None, None)

