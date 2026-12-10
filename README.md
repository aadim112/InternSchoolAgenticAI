# Local AI Engine – Modular Self-Hosted AI API Platform

A production-ready, modular FastAPI backend that exposes authenticated, rate-limited REST APIs backed by locally hosted LLMs via **Ollama** running directly on an Ubuntu host.

Designed for CPU-only, memory-constrained servers (~8 GB RAM, 13 logical CPUs), the platform enforces strict JSON Schema structured outputs, Pydantic v2 validation, centralized model routing, bounded concurrency, and Docker Compose deployment without containerizing Ollama.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Folder Structure](#folder-structure)
3. [API Documentation & Curl Examples](#api-documentation--curl-examples)
4. [Model Configuration](#model-configuration)
5. [Host Ollama Connectivity](#host-ollama-connectivity)
6. [Local Development](#local-development)
7. [Docker Image Building](#docker-image-building)
8. [Docker Hub Push and Pull](#docker-hub-push-and-pull)
9. [Ubuntu Server Deployment](#ubuntu-server-deployment)
10. [Updating Backend Versions](#updating-backend-versions)
11. [Extending with New AI Endpoints](#extending-with-new-ai-endpoints)
12. [Security Considerations](#security-considerations)
13. [Troubleshooting](#troubleshooting)

---

## Architecture

```text
External Applications (Internet over HTTPS)
        |
        v
Reverse Proxy (Nginx / Caddy with TLS)
        |
        v
API Gateway – FastAPI (127.0.0.1:8000 -> container 0.0.0.0:8000)
        |
        v
Authentication (X-API-Key), Rate Limiting & Request Size Limits
        |
        v
API Endpoint Router (/api/models, /api/evaluate_task, /api/taskCreating, /api/custom)
        |
        +-----------------------+-----------------------+
        |                       |                       |
        v                       v                       v
Evaluation Service     Task Planning Service     Custom Service
        |                       |                       |
        +-----------------------+-----------------------+
                                |
                                v
                          Model Router
              (per-operation config, availability check,
               explicit fallback only, keep-alive)
                                |
                                v
                          Ollama Service
           (async HTTPX, concurrency semaphore, timeouts)
                                |
                                v
                  Host Ollama Daemon (Ubuntu :11434)
                                |
                                v
                     Structured Output Validator
            (JSON parsing, Pydantic v2 schema, 1 controlled retry)
                                |
                                v
                        JSON API Response
```

### Design Principles

- **Zero direct Ollama calls from API routes**: Route handlers delegate strictly to dedicated operation services.
- **Centralized model routing**: Model selection, temperatures, keep-alive durations, and explicit fallbacks live in `ModelRouter` and environment configuration—never hardcoded inside endpoints or services.
- **Externalized prompts**: System instructions and prompt builders live under `app/prompts/`.
- **Strict output validation**: Every structured response is validated against Pydantic v2 schemas (including task dependency DAG checks) with up to one controlled regeneration attempt on malformed output.
- **Provider abstraction**: `InferenceProvider` protocol in `app/services/ollama_service.py` allows adding future inference engines without rewriting business services or API routes.

---

## Folder Structure

```text
local-ai-engine/
│
├── app/
│   ├── main.py                      # FastAPI app factory, lifespan, middleware
│   ├── api/
│   │   ├── router.py                # Central API route registration
│   │   └── routes/
│   │       ├── health.py            # GET / and GET /health
│   │       ├── models.py            # GET /api/models
│   │       ├── evaluate.py          # POST /api/evaluate_task
│   │       ├── task_creating.py     # POST /api/taskCreating
│   │       └── custom.py            # POST /api/custom
│   │
│   ├── services/
│   │   ├── base_service.py          # Reusable structured AI operation runner
│   │   ├── evaluate_service.py      # Evaluation business logic
│   │   ├── github_service.py        # Async GitHub commit diff retrieval
│   │   ├── task_creating_service.py # Roadmap planning business logic
│   │   ├── custom_service.py        # Generic text/JSON prompt service
│   │   ├── ollama_service.py        # Async HTTPX Ollama client & semaphore
│   │   ├── model_router.py          # Centralized model selection & availability
│   │   └── response_validator.py    # JSON parsing, Pydantic validation & retry
│   │
│   ├── schemas/
│   │   ├── common.py                # Envelopes, health, model & error schemas
│   │   ├── evaluate.py              # EvaluateRequest / EvaluateResult
│   │   ├── task_creating.py         # TaskCreatingRequest / TaskCreatingResult
│   │   └── custom.py                # CustomRequest / CustomResult
│   │
│   ├── prompts/
│   │   ├── base.py                  # PromptSpec contract
│   │   ├── evaluate.py              # Evaluation system prompt & builder
│   │   └── task_creating.py         # Roadmap system prompt & builder
│   │
│   ├── core/
│   │   ├── config.py                # Pydantic Settings (env-driven)
│   │   ├── security.py              # API key auth, rate limiter, size middleware
│   │   ├── exceptions.py            # Domain exceptions & JSON handlers
│   │   └── dependencies.py          # FastAPI Depends() providers
│   │
│   └── utils/
│       └── logging.py               # Structured JSON logging with redaction
│
├── tests/
│   ├── test_health.py
│   ├── test_evaluate.py
│   └── test_task_creating.py
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .dockerignore
├── .gitignore
└── README.md
```

---

## API Documentation & Curl Examples

Swagger / OpenAPI interactive docs are available at `/docs` and ReDoc at `/redoc`.
For complete request/response field references, Postman setup, model selection, and route maintenance guidance, see the [Service Guide](docs/SERVICE_GUIDE.md).

All `/api/*` endpoints require the `X-API-Key` header.

Set environment helpers for the examples below:

```bash
export BASE_URL="http://localhost:8000"
export API_KEY="replace-with-strong-random-api-key"
```

### 1. `GET /` — Service Metadata

Returns service name, version, and operational status.

```bash
curl -sS "$BASE_URL/"
```

Example response:

```json
{
  "name": "Local AI Engine",
  "version": "1.0.0",
  "status": "running"
}
```

### 2. `GET /health` — Component Health Check

Checks backend availability, host Ollama connectivity, installed models, and configuration readiness independently.

```bash
curl -sS "$BASE_URL/health"
```

Example response:

```json
{
  "status": "healthy",
  "components": {
    "backend": {
      "status": "healthy",
      "details": {
        "name": "Local AI Engine",
        "version": "1.0.0",
        "environment": "production"
      }
    },
    "ollama": {
      "status": "healthy",
      "details": {
        "url": "http://host.docker.internal:11434",
        "version": "0.5.7"
      }
    },
    "models": {
      "status": "healthy",
      "details": {
        "count": 1,
        "available_models": ["qwen2.5:1.5b"],
        "default_model_available": true
      }
    },
    "configuration": {
      "status": "healthy",
      "details": {
        "default_model": "qwen2.5:1.5b",
        "max_concurrent_generations": 1,
        "keep_alive": "5m",
        "configured_operations": ["default", "evaluate", "task_creating", "custom"],
        "issues": []
      }
    }
  }
}
```

### 3. `GET /api/models` — List Local Ollama Models

```bash
curl -sS "$BASE_URL/api/models" \
  -H "X-API-Key: $API_KEY"
```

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

### 4. `POST /api/evaluate_task` — GitHub Commit & Test-Case Evaluation

Retrieves code changes for the submitted commit hashes from GitHub, evaluates them against `test_cases`, `task_details`, and `goals`, and returns failed test cases, one-line error summaries, a percentage evaluation score, and one-line per-test-case feedback.

For private repositories, configure a GitHub App installed on the organization with **Contents: read-only** access. Set `GITHUB_APP_ID`, `GITHUB_INSTALLATION_ID`, and `GITHUB_ORG`. With Docker Compose, set `GITHUB_PRIVATE_KEY_HOST_PATH`; the App-specific Compose override mounts it read-only and sets `GITHUB_PRIVATE_KEY_PATH` inside the container. The API searches that organization for each commit SHA, so `repo` can be omitted. An optional `repo` still pins a commit to a specific repository. A legacy `GITHUB_TOKEN` remains supported if no App credentials are configured.

```bash
curl -sS -X POST "$BASE_URL/api/evaluate_task" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "Id": "TASK-101",
    "title": "Implement Authentication Flow",
    "test_cases": [
      "User can log in and receive a JWT token",
      "Rate limiting blocks repeated failed login attempts"
    ],
    "task_details": "Implement JWT login and brute-force rate limiting on /auth/login.",
    "goals": [
      "Secure user login with JWT",
      "Protect login endpoint against brute force"
    ],
    "commits": [
      "0123456789abcdef0123456789abcdef01234567"
    ]
  }'
```

Example response:

```json
{
  "success": true,
  "operation": "evaluate",
  "model_used": "qwen2.5:1.5b",
  "execution_time": 4.8,
  "result": {
    "id": "TASK-101",
    "title": "Implement Authentication Flow",
    "failed_test_cases": [
      "Rate limiting blocks repeated failed login attempts"
    ],
    "error_summaries": [
      {
        "test_case": "Rate limiting blocks repeated failed login attempts",
        "summary": "Login handler lacks rate-limiting checks for repeated failed attempts."
      }
    ],
    "evaluation_score": 50.0,
    "evaluation_feedback": [
      {
        "test_case": "User can log in and receive a JWT token",
        "status": "passed",
        "feedback": "Implemented login() in app/auth.py that validates credentials and returns a JWT."
      },
      {
        "test_case": "Rate limiting blocks repeated failed login attempts",
        "status": "failed",
        "feedback": "Add a per-IP or per-account failed attempt limiter in app/auth.py before issuing tokens."
      }
    ]
  }
}
```

### 5. `POST /api/taskCreating` — Project Roadmap Generation

```bash
curl -sS -X POST "$BASE_URL/api/taskCreating" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "title": "Nutrio",
    "description": "A mobile application that scans food labels and provides nutritional analysis.",
    "techstack": [
      "React Native",
      "Python",
      "FastAPI",
      "Firebase",
      "Vector Database"
    ]
  }'
```

Example response:

```json
{
  "success": true,
  "operation": "taskCreating",
  "model_used": "qwen2.5:1.5b",
  "execution_time": 6.2,
  "result": {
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
            "dependencies": []
          },
          {
            "id": "RN-002",
            "title": "Implement camera interface",
            "description": "Build the food scanning interface.",
            "priority": "high",
            "dependencies": ["RN-001"]
          }
        ]
      }
    ]
  }
}
```

### 6. `POST /api/custom` — Generic AI Prompt Processing

Text mode:

```bash
curl -sS -X POST "$BASE_URL/api/custom" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "prompt": "Explain Docker networking.",
    "system_instruction": "Act as a technical instructor.",
    "model": null,
    "response_format": "text"
  }'
```

JSON mode with explicit model:

```bash
curl -sS -X POST "$BASE_URL/api/custom" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "prompt": "Return 3 Linux RAM monitoring commands as a JSON object with a commands array.",
    "system_instruction": "You are a Linux systems engineer.",
    "model": "qwen2.5:1.5b",
    "response_format": "json"
  }'
```

---

## Model Configuration

**Never assume example model names match your server.** Verify the exact installed model tag on Ubuntu first:

```bash
ollama list
```

Then configure `DEFAULT_MODEL` and optional `MODEL_CONFIG_JSON` (or `MODEL_CONFIG_PATH`) in `.env`:

```env
DEFAULT_MODEL=qwen2.5:1.5b
MODEL_CONFIG_JSON={"evaluate":{"model":"qwen2.5:1.5b","temperature":0.2},"task_creating":{"model":"qwen2.5:1.5b","temperature":0.3},"custom":{"model":"qwen2.5:1.5b","temperature":0.5,"allow_override":true}}
```

### Supported Per-Operation Keys

| Field | Description |
| :--- | :--- |
| `model` | Exact Ollama model name (e.g., `qwen2.5:1.5b`) |
| `temperature` | Sampling temperature (`0.0` – `2.0`) |
| `max_tokens` | Optional `num_predict` token cap |
| `keep_alive` | How long Ollama keeps the model in RAM (e.g., `5m`, `0`) |
| `allow_override` | Whether callers can pass a `model` field (`true` for `custom`) |
| `fallback_model` | Optional explicit fallback model if the primary model is unavailable |

If a configured model is unavailable and `fallback_model` is not explicitly set, the API returns HTTP `404` (`model_not_available`) instead of silently degrading to a weaker model.

---

## Host Ollama Connectivity

Ollama remains installed **directly on Ubuntu** (not inside Docker). Inside `docker-compose.yml`, the container maps `host.docker.internal` to the Ubuntu host gateway (`host-gateway`).

By default on Ubuntu, Ollama listens only on `127.0.0.1:11434`. Because Docker bridge containers reach the host via the Docker bridge IP (e.g. `172.17.0.1`), Ollama must listen on the Docker bridge or `0.0.0.0:11434` **while firewalling port `11434` from the public internet**.

1. Configure Ollama systemd service to bind locally + Docker bridge (or `0.0.0.0:11434`):

   ```bash
   sudo systemctl edit ollama.service
   ```

   Add:

   ```ini
   [Service]
   Environment="OLLAMA_HOST=0.0.0.0:11434"
   ```

   Reload and restart Ollama:

   ```bash
   sudo systemctl daemon-reload
   sudo systemctl restart ollama
   ```

2. Lock down port `11434` with UFW so only localhost and Docker subnets can reach it (never the public internet):

   ```bash
   sudo ufw deny 11434/tcp
   sudo ufw allow from 172.16.0.0/12 to any port 11434 proto tcp
   ```

3. Verify connectivity from inside the running container:

   ```bash
   docker exec local-ai-engine python -c "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:11434/api/tags').read().decode())"
   ```

---

## Local Development

1. Create and activate a Python 3.12 virtual environment:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create `.env` from `.env.example` and set `OLLAMA_BASE_URL=http://127.0.0.1:11434` and a strong `API_KEYS` value:

   ```bash
   cp .env.example .env
   ```

3. Start the development server:

   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```

4. Run automated unit tests (uses mocked Ollama responses via `httpx.MockTransport`):

   ```bash
   pytest -v
   ```

---

## Docker Image Building

Build the production image locally:

```bash
docker build -t local-ai-engine:1.0.0 .
```

Verify the container runs as non-root (`appuser`, UID `10001`):

```bash
docker run --rm local-ai-engine:1.0.0 id
```

---

## Docker Hub Push and Pull

1. Log in to Docker Hub:

   ```bash
   docker login
   ```

2. Tag and push your image:

   ```bash
   docker tag local-ai-engine:1.0.0 <your-dockerhub-username>/local-ai-engine:1.0.0
   docker tag local-ai-engine:1.0.0 <your-dockerhub-username>/local-ai-engine:latest
   docker push <your-dockerhub-username>/local-ai-engine:1.0.0
   docker push <your-dockerhub-username>/local-ai-engine:latest
   ```

3. On the Ubuntu server, pull the image:

   ```bash
   docker pull <your-dockerhub-username>/local-ai-engine:1.0.0
   ```

   Update `image:` in `docker-compose.yml` to use the pulled tag if deploying without building on the server.

---

## Ubuntu Server Deployment

1. Prepare the deployment directory on Ubuntu:

   ```bash
   mkdir -p ~/local-ai-engine && cd ~/local-ai-engine
   cp .env.example .env
   ```

2. Generate a secure API key and edit `.env`:

   ```bash
   python3 -c "import secrets; print(secrets.token_urlsafe(32))"
   nano .env
   ```

   Recommended settings for 8 GB RAM / CPU-only server:
   - `MAX_CONCURRENT_GENERATIONS=1`
   - `OLLAMA_KEEP_ALIVE=5m`
   - `OLLAMA_TIMEOUT_SECONDS=120.0`
   - `APP_BIND_HOST=127.0.0.1`

3. Start the container:

   ```bash
   docker compose up -d --build
   docker compose ps
   docker compose logs -f local-ai-engine
   ```

   For organization commit lookup, configure the GitHub App values described in [the Service Guide](docs/SERVICE_GUIDE.md), keep its PEM key outside the source tree, and make it readable by container UID `10001`. Start with `docker compose -f docker-compose.yml -f docker-compose.github-app.yml up -d --build` to mount the key read-only. Otherwise, use `docker compose up -d --build` without GitHub App authentication.

4. Expose over HTTPS via a reverse proxy (e.g., Caddy or Nginx):

   **Caddy (`/etc/caddy/Caddyfile`):**

   ```caddy
   ai.yourdomain.com {
       reverse_proxy 127.0.0.1:8000
   }
   ```

   **Nginx (`/etc/nginx/sites-available/local-ai-engine`):**

   ```nginx
   server {
       listen 443 ssl http2;
       server_name ai.yourdomain.com;

       # SSL certificates managed by Certbot / Let's Encrypt
       ssl_certificate /etc/letsencrypt/live/ai.yourdomain.com/fullchain.pem;
       ssl_certificate_key /etc/letsencrypt/live/ai.yourdomain.com/privkey.pem;

       location / {
           proxy_pass http://127.0.0.1:8000;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
           proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
           proxy_set_header X-Forwarded-Proto $scheme;
           proxy_read_timeout 180s;
       }
   }
   ```

---

## Updating Backend Versions

If building from Git on the server:

```bash
cd ~/local-ai-engine
git pull origin main
docker compose up -d --build
docker image prune -f
```

If deploying pre-built images from Docker Hub:

```bash
cd ~/local-ai-engine
docker compose pull
docker compose up -d
docker image prune -f
```

---

## Extending with New AI Endpoints

Adding a new AI capability (e.g., `POST /api/summarize`) requires **zero changes** to `OllamaService`, `ModelRouter`, or `ResponseValidator`:

1. **Create schemas** in `app/schemas/summarize.py` (`SummarizeRequest`, `SummarizeResult`).
2. **Create prompt template** in `app/prompts/summarize.py` (`SUMMARIZE_PROMPT_SPEC`, `build_summarize_prompt`).
3. **Create operation service** in `app/services/summarize_service.py` wrapping `BaseStructuredAIService`.
4. **Register dependency** in `app/core/dependencies.py` (`get_summarize_service`).
5. **Create & register route** in `app/api/routes/summarize.py` and include it in `app/api/router.py`.
6. **Configure model selection** by adding `"summarize": {"model": "...", "temperature": 0.3}` to `MODEL_CONFIG_JSON` in `.env` (optional—uses `DEFAULT_MODEL` if omitted).

---

## Security Considerations

- **Always terminate TLS/HTTPS** in front of the backend before exposing to the internet. An API key alone does not protect traffic in transit.
- **Never expose Ollama port `11434`** to public interfaces.
- **Keep `.env` out of Git and Docker images**: `.gitignore` and `.dockerignore` exclude `.env` files automatically.
- **Rotate API keys** smoothly by supplying a JSON array in `API_KEYS=["new_key","old_key"]` during transition windows.
- **CORS**: `CORS_ORIGINS` is empty by default. Only add trusted frontend origins when browser clients call the API directly.
- **Rate limiting & request caps**: Protects the CPU-bound 8 GB RAM host against abuse (`429 Too Many Requests`, `413 Content Too Large`, `503 Service Overloaded`).

---

## Troubleshooting

| Symptom | Likely Cause | Resolution |
| :--- | :--- | :--- |
| `502 ollama_connection_error` inside Docker | Ollama bound only to `127.0.0.1` or UFW blocks Docker bridge | Set `OLLAMA_HOST=0.0.0.0:11434`, restart Ollama, allow `172.16.0.0/12` in UFW |
| `404 model_not_available` | Configured model tag does not match `ollama list` | Run `ollama list` on Ubuntu and update `DEFAULT_MODEL` / `MODEL_CONFIG_JSON` |
| `503 service_overloaded` | Concurrent requests exceeded `MAX_CONCURRENT_GENERATIONS` | Expected RAM protection on CPU host; retry after `Retry-After` seconds |
| `504 ollama_timeout` | Large prompt or slow CPU inference | Increase `OLLAMA_TIMEOUT_SECONDS` (e.g., `180.0`) or keep `DEFAULT_MODEL` compact (`1.5b`) |
| `422 ai_output_validation_failed` | Small model failed schema after retry | Lower `temperature` (e.g., `0.1–0.2`) or assign a stronger model for that operation |
#   I n t e r n S c h o o l A g e n t i c A I  
 