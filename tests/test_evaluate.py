"""Tests for POST /api/evaluate_task with GitHub commit diff retrieval and structured validation."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Callable

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_application
from app.services.github_service import GitHubService
from app.services.model_router import ModelRouter
from app.services.ollama_service import OllamaService

TEST_API_KEY = "test-evaluate-key"


def _create_client_with_handlers(
    ollama_handler: Callable[[httpx.Request], httpx.Response],
    github_handler: Callable[[httpx.Request], httpx.Response] | None = None,
    *,
    default_model: str = "qwen2.5:1.5b",
    model_config_json: str | None = None,
    validation_max_retries: int = 1,
    github_org: str | None = "acme-org",
    github_default_repo: str | None = None,
    github_token: str | None = "ghp_test_token",
) -> TestClient:
    settings = Settings(
        api_keys=[TEST_API_KEY],
        default_model=default_model,
        model_config_json=model_config_json,
        validation_max_retries=validation_max_retries,
        github_org=github_org,
        github_default_repo=github_default_repo,
        github_token=github_token,
        json_logs=False,
    )
    app = create_application(settings)
    client = TestClient(app)
    client.__enter__()

    ollama_http = httpx.AsyncClient(
        base_url=settings.ollama_base_url,
        transport=httpx.MockTransport(ollama_handler),
    )
    ollama_svc = OllamaService(
        base_url=settings.ollama_base_url,
        default_keep_alive=settings.ollama_keep_alive,
        max_concurrent_generations=settings.max_concurrent_generations,
        queue_timeout_seconds=settings.generation_queue_timeout_seconds,
        http_client=ollama_http,
    )
    app.state.ollama_service = ollama_svc
    app.state.model_router = ModelRouter(settings=settings, provider=ollama_svc)

    gh_handler = github_handler or _default_github_handler
    gh_http = httpx.AsyncClient(
        base_url=settings.github_api_base_url,
        transport=httpx.MockTransport(gh_handler),
    )
    app.state.github_service = GitHubService(settings=settings, http_client=gh_http)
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


def _default_github_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/search/commits":
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "sha": "a1b2c3d4e5f60000000000000000000000000000",
                        "repository": {"full_name": "acme-org/backend-api"},
                    }
                ],
                "total_count": 1,
                "incomplete_results": False,
            },
        )
    if request.url.path == "/repos/acme-org/backend-api/commits/a1b2c3d":
        return httpx.Response(
            200,
            json={
                "sha": "a1b2c3d4e5f60000000000000000000000000000",
                "commit": {
                    "message": "feat: add JWT login endpoint",
                    "author": {"name": "Alice"},
                },
                "files": [
                    {
                        "filename": "app/auth.py",
                        "status": "added",
                        "additions": 25,
                        "deletions": 0,
                        "patch": "@@ -0,0 +1,5 @@\n+def login(email, password):\n+    return issue_jwt(email)\n",
                    }
                ],
            },
        )
    return httpx.Response(404, json={"message": "Not Found"})


def _sample_request_payload(**overrides) -> dict:
    payload = {
        "Id": "TASK-101",
        "title": "Implement Authentication Flow",
        "repo": "backend-api",
        "test_cases": [
            "User can log in and receive a JWT token",
            "Rate limiting blocks repeated failed login attempts",
        ],
        "task_details": "Implement JWT login and brute-force rate limiting on /auth/login.",
        "goals": [
            "Secure user login with JWT",
            "Protect login endpoint against brute force",
        ],
        "commits": ["a1b2c3d"],
    }
    payload.update(overrides)
    return payload


def test_evaluate_success_with_github_commits():
    captured_prompt = {"text": ""}
    valid_payload = {
        "id": "TASK-101",
        "title": "Implement Authentication Flow",
        "failed_test_cases": ["Rate limiting blocks repeated failed login attempts"],
        "error_summaries": [
            {
                "test_case": "Rate limiting blocks repeated failed login attempts",
                "summary": "Login handler lacks rate-limiting checks for repeated failed attempts.",
            }
        ],
        "evaluation_score": 50.0,
        "evaluation_feedback": [
            {
                "test_case": "User can log in and receive a JWT token",
                "status": "passed",
                "feedback": "Implemented login() in app/auth.py that issues a JWT for the user.",
            },
            {
                "test_case": "Rate limiting blocks repeated failed login attempts",
                "status": "failed",
                "feedback": "Add a per-IP or per-account failed attempt limiter to login() in app/auth.py.",
            },
        ],
    }

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "qwen2.5:1.5b"
            assert isinstance(body["format"], dict)
            captured_prompt["text"] = body["messages"][1]["content"]
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5:1.5b",
                    "message": {"role": "assistant", "content": json.dumps(valid_payload)},
                },
            )
        return httpx.Response(404)

    client = _create_client_with_handlers(ollama_handler)
    try:
        response = client.post(
            "/api/evaluate_task",
            headers={"X-API-Key": TEST_API_KEY},
            json=_sample_request_payload(),
        )
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["operation"] == "evaluate"
        assert body["model_used"] == "qwen2.5:1.5b"
        assert body["result"]["id"] == "TASK-101"
        assert body["result"]["evaluation_score"] == 50.0
        assert body["result"]["failed_test_cases"] == ["Rate limiting blocks repeated failed login attempts"]
        assert len(body["result"]["error_summaries"]) == 1
        assert len(body["result"]["evaluation_feedback"]) == 2
        # Verify GitHub commit diff actually reached the LLM prompt
        assert "feat: add JWT login endpoint" in captured_prompt["text"]
        assert "app/auth.py" in captured_prompt["text"]
        assert "def login(email, password):" in captured_prompt["text"]
        legacy_response = client.post(
            "/api/evaluate",
            headers={"X-API-Key": TEST_API_KEY},
            json=_sample_request_payload(),
        )
        assert legacy_response.status_code == 404
    finally:
        client.__exit__(None, None, None)


def test_evaluate_discovers_repository_from_commit_sha():
    valid_payload = {
        "id": "TASK-101",
        "title": "Implement Authentication Flow",
        "failed_test_cases": [],
        "error_summaries": [],
        "evaluation_score": 100.0,
        "evaluation_feedback": [
            {
                "test_case": "User can log in",
                "status": "passed",
                "feedback": "The commit adds a login handler.",
            }
        ],
    }

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5:1.5b",
                    "message": {"role": "assistant", "content": json.dumps(valid_payload)},
                },
            )
        return httpx.Response(404)

    client = _create_client_with_handlers(ollama_handler)
    try:
        response = client.post(
            "/api/evaluate_task",
            headers={"X-API-Key": TEST_API_KEY},
            json=_sample_request_payload(repo=None, test_cases=["User can log in"]),
        )
        assert response.status_code == 200
        assert response.json()["result"]["evaluation_score"] == 100.0
    finally:
        client.__exit__(None, None, None)


@pytest.mark.asyncio
async def test_github_app_auth_and_commit_lookup_by_sha(tmp_path):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_key_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    private_key_path = tmp_path / "github-app-private-key.pem"
    private_key_path.write_bytes(private_key_pem)
    access_token_requests = 0

    def github_handler(request: httpx.Request) -> httpx.Response:
        nonlocal access_token_requests
        if request.method == "POST" and request.url.path == "/app/installations/456/access_tokens":
            claims = jwt.decode(
                request.headers["Authorization"].removeprefix("Bearer "),
                private_key.public_key(),
                algorithms=["RS256"],
            )
            assert claims["iss"] == "123"
            access_token_requests += 1
            return httpx.Response(
                201,
                json={
                    "token": "ghs-test-installation-token",
                    "expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
                },
            )
        if request.url.path == "/search/commits":
            assert request.headers["Authorization"] == "Bearer ghs-test-installation-token"
            assert request.url.params["q"] == "hash:a1b2c3d org:acme-org"
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "sha": "a1b2c3d4e5f60000000000000000000000000000",
                            "repository": {"full_name": "acme-org/backend-api"},
                        }
                    ],
                    "total_count": 1,
                    "incomplete_results": False,
                },
            )
        if request.url.path == "/repos/acme-org/backend-api/commits/a1b2c3d":
            assert request.headers["Authorization"] == "Bearer ghs-test-installation-token"
            return httpx.Response(
                200,
                json={
                    "sha": "a1b2c3d4e5f60000000000000000000000000000",
                    "commit": {"message": "Add login", "author": {"name": "Test Author"}},
                    "files": [],
                },
            )
        return httpx.Response(404, json={"message": "Not Found"})

    settings = Settings(
        github_org="acme-org",
        github_app_id=123,
        github_installation_id=456,
        github_private_key_path=str(private_key_path),
    )
    client = httpx.AsyncClient(
        base_url=settings.github_api_base_url,
        transport=httpx.MockTransport(github_handler),
    )
    github_service = GitHubService(settings, http_client=client)
    try:
        _, changesets = await github_service.fetch_commits(commits=["a1b2c3d"])
        await github_service.fetch_commits(commits=["a1b2c3d"])
        assert changesets[0].repository == "acme-org/backend-api"
        assert changesets[0].message == "Add login"
        assert access_token_requests == 1
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_commit_lookup_scans_org_repos_when_search_misses_non_default_branch(tmp_path):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_key_path = tmp_path / "github-app-private-key.pem"
    private_key_path.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )

    def github_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                201,
                json={
                    "token": "ghs-test-installation-token",
                    "expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
                },
            )
        if request.url.path == "/search/commits":
            return httpx.Response(200, json={"items": [], "total_count": 0, "incomplete_results": False})
        if request.url.path == "/orgs/acme-org/repos":
            return httpx.Response(
                200,
                json=[
                    {"full_name": "acme-org/other-repo"},
                    {"full_name": "acme-org/backend-api"},
                ],
            )
        if request.url.path == "/repos/acme-org/other-repo/commits/a1b2c3d":
            return httpx.Response(404, json={"message": "Not Found"})
        if request.url.path == "/repos/acme-org/backend-api/commits/a1b2c3d":
            return httpx.Response(
                200,
                json={"sha": "a1b2c3d4e5f60000000000000000000000000000"},
            )
        return httpx.Response(404, json={"message": "Not Found"})

    settings = Settings(
        github_org="acme-org",
        github_app_id=123,
        github_installation_id=456,
        github_private_key_path=str(private_key_path),
    )
    client = httpx.AsyncClient(
        base_url=settings.github_api_base_url,
        transport=httpx.MockTransport(github_handler),
    )
    github_service = GitHubService(settings, http_client=client)
    try:
        _, changesets = await github_service.fetch_commits(commits=["a1b2c3d"])
        assert changesets[0].repository == "acme-org/backend-api"
    finally:
        await client.aclose()


def test_evaluate_resolves_full_github_url_and_normalizes_multiline_feedback():
    valid_payload = {
        "id": 42,
        "title": "Implement Authentication Flow",
        "failed_test_cases": [],
        "error_summaries": [],
        "evaluation_score": 100,
        "evaluation_feedback": [
            {
                "test_case": "User can log in and receive a JWT token",
                "status": "passed",
                "feedback": "Implemented JWT login\nin app/auth.py.",
            }
        ],
    }

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"model": "qwen2.5:1.5b", "message": {"role": "assistant", "content": json.dumps(valid_payload)}},
            )
        return httpx.Response(404)

    client = _create_client_with_handlers(ollama_handler, github_org=None)
    try:
        response = client.post(
            "/api/evaluate_task",
            headers={"X-API-Key": TEST_API_KEY},
            json=_sample_request_payload(
                Id=42,
                repo="https://github.com/acme-org/backend-api",
                goals="Support JWT login",
                test_cases=[{"id": "TC-1", "description": "User can log in and receive a JWT token"}],
            ),
        )
        assert response.status_code == 200
        result = response.json()["result"]
        assert result["evaluation_score"] == 100.0
        assert "\n" not in result["evaluation_feedback"][0]["feedback"]
    finally:
        client.__exit__(None, None, None)


def test_evaluate_invalid_request_rejected():
    client = _create_client_with_handlers(lambda r: _tags_response())
    try:
        response = client.post(
            "/api/evaluate_task",
            headers={"X-API-Key": TEST_API_KEY},
            json={
                "Id": "1",
                "title": "A",
                "test_cases": [],
                "task_details": "hi",
                "goals": "",
                "commits": ["not-a-hex-hash!"],
            },
        )
        assert response.status_code == 422
        assert response.json()["success"] is False
        assert response.json()["error"]["code"] == "request_validation_error"
    finally:
        client.__exit__(None, None, None)


def test_evaluate_returns_404_when_github_commit_not_found():
    client = _create_client_with_handlers(lambda r: _tags_response())
    try:
        response = client.post(
            "/api/evaluate_task",
            headers={"X-API-Key": TEST_API_KEY},
            json=_sample_request_payload(commits=["deadbeef1234"]),
        )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "github_resource_not_found"
    finally:
        client.__exit__(None, None, None)


def test_evaluate_handles_github_connection_and_timeout_failures():
    def timeout_gh(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("GitHub timed out", request=request)

    client = _create_client_with_handlers(lambda r: _tags_response(), timeout_gh)
    try:
        resp = client.post(
            "/api/evaluate_task",
            headers={"X-API-Key": TEST_API_KEY},
            json=_sample_request_payload(),
        )
        assert resp.status_code == 504
        assert resp.json()["error"]["code"] == "github_timeout"
    finally:
        client.__exit__(None, None, None)

    def connect_gh(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("GitHub unreachable", request=request)

    client2 = _create_client_with_handlers(lambda r: _tags_response(), connect_gh)
    try:
        resp = client2.post(
            "/api/evaluate_task",
            headers={"X-API-Key": TEST_API_KEY},
            json=_sample_request_payload(),
        )
        assert resp.status_code == 502
        assert resp.json()["error"]["code"] == "github_connection_error"
    finally:
        client2.__exit__(None, None, None)


def test_evaluate_performs_single_controlled_retry_on_malformed_output():
    attempts = {"count": 0}
    valid_payload = {
        "id": "TASK-101",
        "title": "Implement Authentication Flow",
        "failed_test_cases": [],
        "error_summaries": [],
        "evaluation_score": 100.0,
        "evaluation_feedback": [
            {
                "test_case": "User can log in and receive a JWT token",
                "status": "passed",
                "feedback": "Implemented login() returning JWT in app/auth.py.",
            }
        ],
    }

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        if request.url.path == "/api/chat":
            attempts["count"] += 1
            if attempts["count"] == 1:
                # Score > 100 and missing required fields
                return httpx.Response(
                    200,
                    json={"model": "qwen2.5:1.5b", "message": {"role": "assistant", "content": '{"evaluation_score": 150}'}},
                )
            return httpx.Response(
                200,
                json={"model": "qwen2.5:1.5b", "message": {"role": "assistant", "content": json.dumps(valid_payload)}},
            )
        return httpx.Response(404)

    client = _create_client_with_handlers(ollama_handler, validation_max_retries=1)
    try:
        response = client.post(
            "/api/evaluate_task",
            headers={"X-API-Key": TEST_API_KEY},
            json=_sample_request_payload(test_cases=["User can log in and receive a JWT token"]),
        )
        assert response.status_code == 200
        assert attempts["count"] == 2
        assert response.json()["result"]["evaluation_score"] == 100.0
    finally:
        client.__exit__(None, None, None)


def test_evaluate_fails_when_model_consistently_malformed():
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"model": "qwen2.5:1.5b", "message": {"role": "assistant", "content": "not valid json at all"}},
            )
        return httpx.Response(404)

    client = _create_client_with_handlers(ollama_handler, validation_max_retries=1)
    try:
        response = client.post(
            "/api/evaluate_task",
            headers={"X-API-Key": TEST_API_KEY},
            json=_sample_request_payload(),
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "ai_output_validation_failed"
    finally:
        client.__exit__(None, None, None)


def test_evaluate_handles_ollama_timeout_and_connection_failure():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response()
        raise httpx.ReadTimeout("Inference timed out", request=request)

    client = _create_client_with_handlers(timeout_handler)
    try:
        response = client.post(
            "/api/evaluate_task",
            headers={"X-API-Key": TEST_API_KEY},
            json=_sample_request_payload(),
        )
        assert response.status_code == 504
        assert response.json()["error"]["code"] == "ollama_timeout"
    finally:
        client.__exit__(None, None, None)

    def connect_error_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    client2 = _create_client_with_handlers(connect_error_handler)
    try:
        response = client2.post(
            "/api/evaluate_task",
            headers={"X-API-Key": TEST_API_KEY},
            json=_sample_request_payload(),
        )
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "ollama_connection_error"
    finally:
        client2.__exit__(None, None, None)


def test_evaluate_does_not_silently_fallback_to_weaker_model():
    cfg = json.dumps({"evaluate": {"model": "llama3.1:8b", "temperature": 0.2}})
    client = _create_client_with_handlers(lambda r: _tags_response(), model_config_json=cfg)
    try:
        response = client.post(
            "/api/evaluate_task",
            headers={"X-API-Key": TEST_API_KEY},
            json=_sample_request_payload(),
        )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "model_not_available"
    finally:
        client.__exit__(None, None, None)
