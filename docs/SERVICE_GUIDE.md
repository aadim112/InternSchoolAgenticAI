# Local AI Engine Service Guide

This guide covers the HTTP API, Postman setup, request and response fields, and Ollama model selection.

## Base URL and authentication

Use the server's reachable address. If Postman is running on another computer, `localhost` refers to that computer, not the Ubuntu server.

```text
http://<ubuntu-server-ip>:8000
```

Use HTTPS when the API is exposed through a production reverse proxy. The health and root endpoints are public. Every `/api/*` endpoint requires:

```http
X-API-Key: <your configured API key>
```

Send POST requests as `Content-Type: application/json`. Store `API_KEYS` in the server `.env` file as a JSON array, for example `API_KEYS=["replace-with-a-long-random-key"]`. Do not commit the real key or share it in screenshots or chat.

Swagger and ReDoc are available at `/docs` and `/redoc`.

## Quick smoke test

Set the base URL and key in your shell:

```bash
export BASE_URL="http://<ubuntu-server-ip>:8000"
read -rsp "API key: " API_KEY; echo
```

Check backend and Ollama health, list installed models, then perform real inference:

```bash
curl -sS "$BASE_URL/health"

curl -sS "$BASE_URL/api/models" \
  -H "X-API-Key: $API_KEY"

curl -sS -X POST "$BASE_URL/api/custom" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "prompt": "Reply with exactly: Ollama inference works.",
    "model": "qwen2.5:1.5b",
    "response_format": "text",
    "temperature": 0
  }'
```

`/health` reports connectivity and installed-model status. `/api/models` lists models. A successful `/api/custom` response with the expected `model_used` confirms an inference request completed.

## Endpoints

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| GET | `/` | No | Service name, version, status |
| GET | `/health` | No | Backend, Ollama, model, and configuration health |
| GET | `/api/models` | Yes | List models installed in Ollama |
| POST | `/api/evaluate_task` | Yes | Fetch GitHub commit diffs and evaluate them |
| POST | `/api/taskCreating` | Yes | Generate a project roadmap |
| POST | `/api/custom` | Yes | Run a custom text or JSON prompt |

All successful AI operation responses use this envelope:

```json
{
  "success": true,
  "operation": "custom",
  "model_used": "qwen2.5:1.5b",
  "execution_time": 1.23,
  "result": {}
}
```

`result` differs by operation; its shape is described below. Errors use this envelope:

```json
{
  "success": false,
  "error": {
    "code": "request_validation_error",
    "message": "Request payload validation failed.",
    "details": []
  }
}
```

## `GET /`

No request body or API key is required.

Example response:

```json
{
  "name": "Local AI Engine",
  "version": "1.0.0",
  "status": "running"
}
```

## `GET /health`

No request body or API key is required. The `status` and each component's `status` are `healthy`, `degraded`, or `unhealthy`. Components include `backend`, `ollama`, `models`, and `configuration`. A successful HTTP response alone does not mean every component is healthy; inspect the JSON statuses and details.

## `GET /api/models`

Requires the `X-API-Key` header. No body.

Example response:

```json
{
  "success": true,
  "count": 1,
  "models": [
    {
      "name": "qwen2.5:1.5b",
      "size_bytes": 986000000,
      "size_human": "940.3 MB",
      "available": true,
      "family": "qwen2",
      "parameter_size": "1.5B",
      "quantization_level": "Q4_K_M",
      "modified_at": "2026-01-10T10:00:00Z"
    }
  ]
}
```

`family`, `parameter_size`, `quantization_level`, and `modified_at` may be `null` depending on Ollama's model metadata.

## `POST /api/evaluate_task`

Requires authentication and GitHub access. The service fetches the specified commit diffs from GitHub and asks the selected model to assess them against the task details, goals, and test cases. It does **not** check out the repository or execute tests.

For private organization repositories, configure one GitHub App installation with **Contents: read-only** permission and access to every repository that may contain submitted commits. Set `GITHUB_APP_ID`, `GITHUB_INSTALLATION_ID`, and `GITHUB_ORG`. With Docker Compose, set `GITHUB_PRIVATE_KEY_HOST_PATH`; the App-specific override sets `GITHUB_PRIVATE_KEY_PATH` inside the container. If `repo` is omitted, the API searches that organization for each commit SHA; commits in one request may belong to different organization repositories. GitHub's commit search indexes default branches, so when a commit is not found there the API checks repositories accessible to the App, including feature branches. If `repo` is provided, it fetches directly from that repository. `GITHUB_DEFAULT_REPO` is used only when no `GITHUB_ORG` is configured. The legacy `GITHUB_TOKEN` remains supported if App credentials are not configured.

With Docker Compose, keep the PEM file outside the repository and mount it read-only. Configure `.env` like this:

```env
GITHUB_APP_ID=your-app-id
GITHUB_INSTALLATION_ID=your-organization-installation-id
GITHUB_ORG=your-organization
GITHUB_PRIVATE_KEY_HOST_PATH=../secrets/github-app-private-key.pem
```

`GITHUB_PRIVATE_KEY_HOST_PATH` is the PEM file path on the Ubuntu host, relative to `docker-compose.yml` or absolute. Start the App-enabled Compose configuration with:

```bash
docker compose -f docker-compose.yml -f docker-compose.github-app.yml up -d --build
```

The override mounts the key read-only at `/run/secrets/github-app-private-key.pem` inside the container and sets `GITHUB_PRIVATE_KEY_PATH` for the application. The container runs as UID `10001`; ensure that UID can read the key file, while keeping it private. The App must be installed on the organization and granted repository access. `GITHUB_TEMPLATE_REPO` is not used for commit lookup; the organization and commit SHA determine the repository.

For example, if the key is at `../secrets/github-app-private-key.pem`, set the host path accordingly and configure the file so the container's numeric UID can read it:

```bash
sudo chown root:10001 ../secrets/github-app-private-key.pem
sudo chmod 0440 ../secrets/github-app-private-key.pem
```

In the container environment, set `GITHUB_PRIVATE_KEY_PATH=/run/secrets/github-app-private-key.pem`. Do not copy the PEM file into the application source tree or container image.

Example request:

```json
{
  "id": "TASK-101",
  "title": "Implement authentication",
  "test_cases": [
    "A valid user can log in and receive a JWT",
    {
      "id": "TC-2",
      "name": "Login throttling",
      "description": "Repeated invalid logins are rate limited",
      "expected": "Further attempts are rejected temporarily"
    }
  ],
  "task_details": "Implement JWT login and brute-force protection on the login endpoint.",
  "goals": [
    "Secure user login with JWT",
    "Protect login against brute-force attempts"
  ],
  "commits": ["<real 6-to-40-character Git commit SHA>"]
}
```

| Field | Type | Required | Constraints / notes |
| --- | --- | --- | --- |
| `id` | string or integer | Yes | Nonblank if string. `Id` and `ID` are also accepted. |
| `title` | string | Yes | 2–200 characters; nonblank. |
| `test_cases` | array of strings or objects | Yes | 1–50 entries. Strings must be nonblank. An object requires `description` (1–2000 chars); `id` (string/integer), `name` (string), and `expected` (string, up to 2000 chars) are optional. |
| `task_details` | string | Yes | 5–15000 characters; nonblank. |
| `goals` | string or array of strings | Yes | Must contain nonblank text. |
| `commits` | array of strings | Yes | 1–25 real hexadecimal Git SHAs, each 6–40 characters. Duplicate SHAs are removed. |
| `repo` | string or null | No | Optional `owner/repo`, GitHub URL, or repo name. Omit it to find each SHA in `GITHUB_ORG`. `repository`, `repo_url`, and `github_repo` are accepted aliases. |

The `result` contains:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string or integer | Request identifier |
| `title` | string | Task title |
| `failed_test_cases` | array of strings | Test cases assessed as failed |
| `error_summaries` | array of `{test_case, summary}` objects | Short explanations for failures |
| `evaluation_score` | number | Score from 0 to 100 |
| `evaluation_feedback` | array of `{test_case, status, feedback}` objects | Per-case feedback; status is `passed` or `failed` |

The response's `operation` remains `"evaluate"`; the URL path is `/api/evaluate_task`.

## `POST /api/taskCreating`

Requires authentication. Generates a structured implementation roadmap.

Example request:

```json
{
  "title": "Nutrition app",
  "description": "Build an app that scans food labels and shows nutritional analysis.",
  "techstack": ["React Native", "Python", "FastAPI"]
}
```

| Field | Type | Required | Constraints |
| --- | --- | --- | --- |
| `title` | string | Yes | 2–120 characters; nonblank. |
| `description` | string | Yes | 10–15000 characters; nonblank. |
| `techstack` | array of strings | Yes | 1–20 nonblank technology names; duplicates are removed case-insensitively. |

The `result` shape:

```json
{
  "project_title": "Nutrition app",
  "technology_modules": [
    {
      "technology": "FastAPI",
      "purpose": "Backend API",
      "tasks": [
        {
          "id": "API-001",
          "title": "Create project",
          "description": "Set up the application structure.",
          "priority": "high",
          "dependencies": []
        }
      ]
    }
  ]
}
```

Each task has a string `id`, `title`, and `description`; `priority` is `high`, `medium`, or `low`; and `dependencies` is an array of task ID strings. IDs must be unique, dependencies must refer to existing tasks, and dependency cycles are rejected. The result has 1–4 technology modules.

## `POST /api/custom`

Requires authentication. This is the simplest endpoint for testing actual model inference.

Example text request:

```json
{
  "prompt": "Reply with exactly: Ollama inference works.",
  "system_instruction": "Follow the user's instruction.",
  "model": "qwen2.5:1.5b",
  "response_format": "text",
  "temperature": 0,
  "max_tokens": 64
}
```

| Field | Type | Required | Constraints / notes |
| --- | --- | --- | --- |
| `prompt` | string | Yes | 1–20000 characters; nonblank. |
| `system_instruction` | string or null | No | Up to 4000 characters. |
| `model` | string or null | No | Up to 128 characters; must be installed and custom model overrides must be enabled. Defaults to the configured custom model. |
| `response_format` | string | No | `text` or `json`; defaults to `text`. |
| `temperature` | number or null | No | 0–2; overrides the custom operation temperature. |
| `max_tokens` | integer or null | No | 16–4096; overrides the configured token limit. |

`result` contains `response_format` and `content`. In text mode, `content` is a string. In JSON mode, it is a parsed JSON string, object, or array.

## Postman setup

1. Create a collection and set a collection variable `base_url` to the server URL, such as `http://192.168.1.10:8000` or your HTTPS domain.
2. Set a secret collection variable `api_key` to the configured API key. Keep it out of exported/shared collections.
3. For each `/api/*` request, add headers `X-API-Key: {{api_key}}` and, for POST requests, `Content-Type: application/json`.
4. Choose **Body → raw → JSON** for POST requests and paste one of the payload examples above.
5. Start with `GET {{base_url}}/health`, then `GET {{base_url}}/api/models`, then `POST {{base_url}}/api/custom`.
6. Use the real repository and commit SHA when testing `POST {{base_url}}/api/evaluate_task`.

The `GET /` and `GET /health` requests do not need the API key. The API key protects application endpoints; use HTTPS for requests crossing untrusted networks.

## Model selection and configuration

Ollama must already have the model installed on the Ubuntu host. Verify tags using `ollama list` or `GET /api/models`. Model names must match the installed tag (for example, `qwen2.5:1.5b`).

Set the default in the server `.env`:

```env
DEFAULT_MODEL=qwen2.5:1.5b
```

By default, all three AI operations use `DEFAULT_MODEL`. Their model-router operation keys are `evaluate`, `task_creating`, and `custom`. Per-operation configuration can set model, temperature, token cap, keep-alive, caller override permission, and an optional fallback:

```env
MODEL_CONFIG_JSON={"evaluate":{"model":"qwen2.5:1.5b","temperature":0.2},"task_creating":{"model":"qwen2.5:1.5b","temperature":0.3},"custom":{"model":"qwen2.5:1.5b","temperature":0.5,"allow_override":true}}
```

`/api/custom` accepts an optional `model` in its request because custom overrides are enabled by default. `/api/evaluate_task` and `/api/taskCreating` do not accept a model override in their request bodies; configure their models through `MODEL_CONFIG_JSON` or `DEFAULT_MODEL`. A requested/configured model must be installed. The service only uses a fallback when a `fallback_model` is explicitly configured. The actual selected model is returned in `model_used`.

After changing `.env`, recreate/restart the container so it loads the new configuration. Pull a model on the Ubuntu host first, for example `ollama pull qwen2.5:1.5b`.

## Common errors

| HTTP status | Typical cause |
| --- | --- |
| 400 | Invalid model config or missing/invalid GitHub repository configuration |
| 401 | Missing or incorrect `X-API-Key` |
| 404 | Model unavailable or GitHub repo/commit not found |
| 413 | Request exceeds the configured body-size limit |
| 422 | Invalid request fields or model-generated output failed validation |
| 429 | API-key rate limit exceeded; honor `Retry-After` |
| 502 / 504 | Ollama or GitHub connection/service error or timeout |
| 503 | API key not configured or generation service is busy |

Inspect `sudo docker logs --tail 100 local-ai-engine` for server-side details. Avoid sharing API keys or GitHub tokens in logs or support messages.

## Where to change routes

- Change the evaluation path suffix in `app/api/routes/evaluate.py`; its router prefix is `/api`, so `"/evaluate_task"` becomes `/api/evaluate_task`.
- `app/api/router.py` includes the route module in the application. New route modules must be included there.
- Keep schemas in `app/schemas/`, processing behavior in `app/services/`, and model selection in `app/services/model_router.py` / `.env`.
- Update the relevant tests under `tests/`, this guide, and the API examples in `README.md` whenever a public route changes.

The old `/api/evaluate` path is no longer registered.
