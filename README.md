# Local AI Engine – Modular Self-Hosted AI API Starter

A clean, modular FastAPI backend template for exposing authenticated, rate-limited AI REST APIs backed by a host-level **Ollama** server.

It includes the core platform infrastructure (authentication, rate limiting, request size limits, centralized model routing, async streaming Ollama client, structured JSON Schema validation with retry, and Docker deployment) plus **one complete template API (`POST /api/example`)** to copy and adapt when building new AI endpoints.

---

## Folder Structure

```text
.
├── app/
│   ├── main.py                      # FastAPI app factory, lifespan, middleware
│   ├── api/
│   │   ├── router.py                # Central API route registration
│   │   └── routes/
│   │       ├── health.py            # GET / and GET /health
│   │       ├── models.py            # GET /api/models
│   │       └── example.py           # POST /api/example (Template API route)
│   ├── core/
│   │   ├── config.py                # Pydantic Settings (env-driven)
│   │   ├── dependencies.py          # FastAPI Depends() providers
│   │   ├── exceptions.py            # Domain exceptions & JSON error handlers
│   │   └── security.py              # API key auth, rate limiter, size middleware
│   ├── prompts/
│   │   ├── base.py                  # PromptSpec contract
│   │   └── example.py               # Template prompt & builder
│   ├── schemas/
│   │   ├── common.py                # Standard APIResponse, ErrorResponse, Health, Models
│   │   └── example.py               # Template Request & Result schemas
│   ├── services/
│   │   ├── base_service.py          # Reusable structured AI operation runner
│   │   ├── model_router.py          # Centralized model selection & availability
│   │   ├── ollama_service.py        # Async streaming HTTPX Ollama client
│   │   ├── response_validator.py    # JSON parsing, Pydantic validation & retry
│   │   └── example_service.py       # Template service wrapping BaseStructuredAIService
│   └── utils/
│       └── logging.py               # Structured JSON logging with key redaction
├── tests/
│   ├── test_health.py               # Health, auth, rate limit, size limit, concurrency tests
│   └── test_example.py              # Template API tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .dockerignore
├── .gitignore
└── README.md
```

---

## Included Endpoints

| Method | Path | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | No | Service name, version, status |
| `GET` | `/health` | No | Backend, Ollama, models, and configuration health |
| `GET` | `/api/models` | `X-API-Key` | List locally installed Ollama models |
| `POST` | `/api/example` | `X-API-Key` | Reference structured AI endpoint template |

Swagger UI is available at `/docs`.

---

## How to Create a New AI API (Using the `example` Template)

To add a new endpoint (for example, `POST /api/summarize`) without modifying `OllamaService`, `ModelRouter`, or `ResponseValidator`:

1. **Create schemas** in `app/schemas/summarize.py` (copy `app/schemas/example.py`) defining `SummarizeRequest` and `SummarizeResult`.
2. **Create prompt spec** in `app/prompts/summarize.py` (copy `app/prompts/example.py`) defining `SUMMARIZE_PROMPT_SPEC` and `build_summarize_prompt`.
3. **Create service** in `app/services/summarize_service.py` (copy `app/services/example_service.py`) wrapping `BaseStructuredAIService`.
4. **Add dependency provider** `get_summarize_service` in `app/core/dependencies.py`.
5. **Create & register route** in `app/api/routes/summarize.py` (copy `app/api/routes/example.py`) and include it in `app/api/router.py`.
6. **Optional model override**: add `"summarize": {"model": "...", "temperature": 0.2}` to `MODEL_CONFIG_JSON` in `.env` (uses `DEFAULT_MODEL` if omitted).

---

## Quick Start

### Local Development

```bash
cp .env.example .env
# Edit .env: set API_KEYS, DEFAULT_MODEL, and OLLAMA_BASE_URL=http://127.0.0.1:11434

python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Docker Compose (Ubuntu Host with Native Ollama)

```bash
cp .env.example .env
# Edit .env: set API_KEYS and DEFAULT_MODEL (keep OLLAMA_BASE_URL=http://host.docker.internal:11434)

docker compose up -d --build
curl -sS http://127.0.0.1:8000/health
```

### Example Request (`POST /api/example`)

```bash
curl -sS -X POST http://127.0.0.1:8000/api/example \
  -H "Content-Type: application/json" \
  -H "X-API-Key: replace-with-a-long-random-key" \
  -d '{
    "text": "FastAPI validates requests and routes them to a local Ollama model.",
    "focus": "architecture"
  }'
```

---

## Running Tests

```bash
pytest -v
```
