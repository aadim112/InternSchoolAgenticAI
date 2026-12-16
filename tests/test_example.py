"""Tests for the POST /api/example template endpoint."""

from __future__ import annotations

import json
from typing import Callable

import httpx
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_application
from app.services.model_router import ModelRouter
from app.services.ollama_service import OllamaService

TEST_API_KEY = "test-example-key"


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


def test_example_endpoint_success():
    valid_payload = {
        "summary": "FastAPI and Ollama provide a modular local AI backend.",
        "key_points": [
            "FastAPI handles validation and routing.",
            "Ollama serves local LLMs over HTTP.",
        ],
        "confidence_note": "High confidence based on supplied text.",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "qwen2.5:1.5b"
            assert isinstance(body["format"], dict)
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5:1.5b",
                    "message": {"role": "assistant", "content": json.dumps(valid_payload)},
                },
            )
        return httpx.Response(404)

    client = _create_client(handler)
    try:
        response = client.post(
            "/api/example",
            headers={"X-API-Key": TEST_API_KEY},
            json={
                "text": "FastAPI routes requests through a model router to Ollama.",
                "focus": "architecture",
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["operation"] == "example"
        assert body["model_used"] == "qwen2.5:1.5b"
        assert len(body["result"]["key_points"]) == 2
    finally:
        client.__exit__(None, None, None)


def test_example_invalid_request_returns_422():
    client = _create_client(lambda r: _tags_response())
    try:
        response = client.post(
            "/api/example",
            headers={"X-API-Key": TEST_API_KEY},
            json={"text": "hi", "focus": ""},
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "request_validation_error"
    finally:
        client.__exit__(None, None, None)


def test_example_performs_single_retry_on_malformed_output():
    attempts = {"count": 0}
    valid_payload = {
        "summary": "Recovered structured response.",
        "key_points": ["Retry succeeded."],
        "confidence_note": "High.",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        if request.url.path == "/api/chat":
            attempts["count"] += 1
            content = '{"summary": "incomplete"}' if attempts["count"] == 1 else json.dumps(valid_payload)
            return httpx.Response(
                200,
                json={"model": "qwen2.5:1.5b", "message": {"role": "assistant", "content": content}},
            )
        return httpx.Response(404)

    client = _create_client(handler, validation_max_retries=1)
    try:
        response = client.post(
            "/api/example",
            headers={"X-API-Key": TEST_API_KEY},
            json={"text": "Validate structured output retries cleanly."},
        )
        assert response.status_code == 200
        assert attempts["count"] == 2
        assert response.json()["result"]["summary"] == "Recovered structured response."
    finally:
        client.__exit__(None, None, None)


def test_example_handles_ollama_timeout_and_missing_model():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        raise httpx.ReadTimeout("Timed out", request=request)

    client = _create_client(timeout_handler)
    try:
        response = client.post(
            "/api/example",
            headers={"X-API-Key": TEST_API_KEY},
            json={"text": "Trigger timeout handling."},
        )
        assert response.status_code == 504
        assert response.json()["error"]["code"] == "ollama_timeout"
    finally:
        client.__exit__(None, None, None)

    cfg = json.dumps({"example": {"model": "missing:7b"}})
    client2 = _create_client(lambda r: _tags_response(), model_config_json=cfg)
    try:
        response = client2.post(
            "/api/example",
            headers={"X-API-Key": TEST_API_KEY},
            json={"text": "Trigger missing model error."},
        )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "model_not_available"
    finally:
        client2.__exit__(None, None, None)
