"""Tests for system health, authentication, model discovery, rate limiting, and custom AI endpoint."""

from __future__ import annotations

import json
from typing import Any, Callable

import httpx
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_application
from app.services.model_router import ModelRouter
from app.services.ollama_service import OllamaService

TEST_API_KEY = "test-secret-api-key-12345"


def _build_test_app(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    api_keys: list[str] | None = None,
    rate_limit_requests: int = 30,
    max_request_size_bytes: int = 262144,
    model_config_json: str | None = None,
    default_model: str = "qwen2.5:1.5b",
):
    settings = Settings(
        api_keys=api_keys if api_keys is not None else [TEST_API_KEY],
        rate_limit_requests=rate_limit_requests,
        rate_limit_window_seconds=60,
        max_request_size_bytes=max_request_size_bytes,
        default_model=default_model,
        model_config_json=model_config_json,
        json_logs=False,
    )
    app = create_application(settings)

    transport = httpx.MockTransport(handler)
    mock_client = httpx.AsyncClient(base_url=settings.ollama_base_url, transport=transport)
    ollama_service = OllamaService(
        base_url=settings.ollama_base_url,
        default_keep_alive=settings.ollama_keep_alive,
        max_concurrent_generations=settings.max_concurrent_generations,
        queue_timeout_seconds=settings.generation_queue_timeout_seconds,
        http_client=mock_client,
    )
    app.state.ollama_service = ollama_service
    app.state.model_router = ModelRouter(settings=settings, provider=ollama_service)
    return app, ollama_service


def _default_ollama_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/api/version":
        return httpx.Response(200, json={"version": "0.5.7"})
    if request.url.path == "/api/tags":
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "qwen2.5:1.5b",
                        "size": 986000000,
                        "modified_at": "2026-01-10T10:00:00Z",
                        "details": {
                            "family": "qwen2",
                            "parameter_size": "1.5B",
                            "quantization_level": "Q4_K_M",
                        },
                    }
                ]
            },
        )
    if request.url.path == "/api/chat":
        body = json.loads(request.content.decode("utf-8"))
        if body.get("format") == "json":
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": '{"topic":"docker","summary":"Bridge network"}'},
                    "eval_count": 20,
                },
            )
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {"role": "assistant", "content": "Docker networking isolates container traffic."},
                "eval_count": 15,
            },
        )
    return httpx.Response(404, json={"error": "not found"})


def test_root_endpoint():
    app, _ = _build_test_app(_default_ollama_handler)
    with TestClient(app) as client:
        # Override after lifespan initializes state
        app.state.ollama_service = OllamaService(
            base_url="http://localhost:11434",
            http_client=httpx.AsyncClient(
                base_url="http://localhost:11434",
                transport=httpx.MockTransport(_default_ollama_handler),
            ),
        )
        app.state.model_router = ModelRouter(app.state.settings, app.state.ollama_service)

        response = client.get("/")
        assert response.status_code == 200
        payload = response.json()
        assert payload["name"] == "Local AI Engine"
        assert payload["status"] == "running"
        assert "version" in payload


def test_health_all_components_healthy():
    app, _ = _build_test_app(_default_ollama_handler)
    with TestClient(app) as client:
        mock_http = httpx.AsyncClient(
            base_url="http://localhost:11434",
            transport=httpx.MockTransport(_default_ollama_handler),
        )
        svc = OllamaService(base_url="http://localhost:11434", http_client=mock_http)
        app.state.ollama_service = svc
        app.state.model_router = ModelRouter(app.state.settings, svc)

        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["components"]["backend"]["status"] == "healthy"
        assert data["components"]["ollama"]["status"] == "healthy"
        assert data["components"]["models"]["status"] == "healthy"
        assert data["components"]["configuration"]["status"] == "healthy"
        assert "qwen2.5:1.5b" in data["components"]["models"]["details"]["available_models"]


def test_health_reports_ollama_connection_failure():
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    app, _ = _build_test_app(failing_handler)
    with TestClient(app) as client:
        mock_http = httpx.AsyncClient(
            base_url="http://localhost:11434",
            transport=httpx.MockTransport(failing_handler),
        )
        svc = OllamaService(base_url="http://localhost:11434", http_client=mock_http)
        app.state.ollama_service = svc
        app.state.model_router = ModelRouter(app.state.settings, svc)

        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "unhealthy"
        assert data["components"]["backend"]["status"] == "healthy"
        assert data["components"]["ollama"]["status"] == "unhealthy"
        assert data["components"]["models"]["status"] == "unhealthy"


def test_authentication_rejects_missing_and_invalid_keys():
    app, _ = _build_test_app(_default_ollama_handler)
    with TestClient(app) as client:
        mock_http = httpx.AsyncClient(
            base_url="http://localhost:11434",
            transport=httpx.MockTransport(_default_ollama_handler),
        )
        svc = OllamaService(base_url="http://localhost:11434", http_client=mock_http)
        app.state.ollama_service = svc
        app.state.model_router = ModelRouter(app.state.settings, svc)

        missing = client.get("/api/models")
        assert missing.status_code == 401
        assert missing.json()["success"] is False
        assert missing.json()["error"]["code"] == "authentication_failed"

        invalid = client.get("/api/models", headers={"X-API-Key": "wrong-key"})
        assert invalid.status_code == 401
        assert invalid.json()["error"]["code"] == "authentication_failed"

        valid = client.get("/api/models", headers={"X-API-Key": TEST_API_KEY})
        assert valid.status_code == 200
        assert valid.json()["count"] == 1
        assert valid.json()["models"][0]["name"] == "qwen2.5:1.5b"


def test_rate_limiting_enforced():
    app, _ = _build_test_app(_default_ollama_handler, rate_limit_requests=2)
    with TestClient(app) as client:
        mock_http = httpx.AsyncClient(
            base_url="http://localhost:11434",
            transport=httpx.MockTransport(_default_ollama_handler),
        )
        svc = OllamaService(base_url="http://localhost:11434", http_client=mock_http)
        app.state.ollama_service = svc
        app.state.model_router = ModelRouter(app.state.settings, svc)

        headers = {"X-API-Key": TEST_API_KEY}
        assert client.get("/api/models", headers=headers).status_code == 200
        assert client.get("/api/models", headers=headers).status_code == 200
        limited = client.get("/api/models", headers=headers)
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "rate_limit_exceeded"
        assert "Retry-After" in limited.headers


def test_request_size_limit_rejected():
    app, _ = _build_test_app(_default_ollama_handler, max_request_size_bytes=1024)
    with TestClient(app) as client:
        oversized = {"prompt": "a" * 2048}
        response = client.post(
            "/api/custom",
            headers={"X-API-Key": TEST_API_KEY},
            json=oversized,
        )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"


def test_custom_endpoint_text_and_json_and_model_validation():
    app, _ = _build_test_app(_default_ollama_handler)
    with TestClient(app) as client:
        mock_http = httpx.AsyncClient(
            base_url="http://localhost:11434",
            transport=httpx.MockTransport(_default_ollama_handler),
        )
        svc = OllamaService(base_url="http://localhost:11434", http_client=mock_http)
        app.state.ollama_service = svc
        app.state.model_router = ModelRouter(app.state.settings, svc)

        headers = {"X-API-Key": TEST_API_KEY}

        text_resp = client.post(
            "/api/custom",
            headers=headers,
            json={
                "prompt": "Explain Docker networking.",
                "system_instruction": "Act as a technical instructor.",
                "model": None,
                "response_format": "text",
            },
        )
        assert text_resp.status_code == 200
        assert text_resp.json()["result"]["response_format"] == "text"
        assert "Docker networking" in text_resp.json()["result"]["content"]

        json_resp = client.post(
            "/api/custom",
            headers=headers,
            json={
                "prompt": "Summarize Docker networking as JSON.",
                "response_format": "json",
            },
        )
        assert json_resp.status_code == 200
        assert json_resp.json()["result"]["response_format"] == "json"
        assert json_resp.json()["result"]["content"]["topic"] == "docker"

        missing_model = client.post(
            "/api/custom",
            headers=headers,
            json={
                "prompt": "Hello",
                "model": "nonexistent:70b",
                "response_format": "text",
            },
        )
        assert missing_model.status_code == 404
        assert missing_model.json()["error"]["code"] == "model_not_available"


def test_concurrency_overload_returns_503():
    import asyncio
    import pytest
    from app.core.exceptions import ServiceOverloadedError

    async def _run():
        mock_http = httpx.AsyncClient(
            base_url="http://localhost:11434",
            transport=httpx.MockTransport(_default_ollama_handler),
        )
        svc = OllamaService(
            base_url="http://localhost:11434",
            max_concurrent_generations=1,
            queue_timeout_seconds=0.05,
            http_client=mock_http,
        )
        await svc._semaphore.acquire()
        try:
            with pytest.raises(ServiceOverloadedError) as exc_info:
                await svc.generate(model="qwen2.5:1.5b", prompt="Test overload")
            assert exc_info.value.status_code == 503
            assert exc_info.value.headers.get("Retry-After") == "5"
        finally:
            svc._semaphore.release()
            await mock_http.aclose()

    asyncio.run(_run())

