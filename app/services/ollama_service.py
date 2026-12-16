"""Asynchronous Ollama inference client with concurrency control and error normalization."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from app.core.exceptions import (
    ModelNotFoundError,
    OllamaConnectionError,
    OllamaServiceError,
    OllamaTimeoutError,
    ServiceOverloadedError,
)
from app.schemas.common import ModelInfo
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class LLMGenerationResult:
    """Normalized inference response returned by any LLM provider."""

    content: str
    model: str
    execution_time: float
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    done_reason: str | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class InferenceProvider(Protocol):
    """Abstract interface enabling future inference backends beyond Ollama."""

    async def check_health(self) -> tuple[bool, dict[str, Any]]: ...

    async def list_models(self) -> list[ModelInfo]: ...

    async def generate(
        self,
        *,
        model: str,
        prompt: str,
        system_prompt: str | None = None,
        json_schema: dict[str, Any] | Literal["json"] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        keep_alive: str | None = None,
    ) -> LLMGenerationResult: ...

    async def aclose(self) -> None: ...


# Literal import placed after Protocol typing reference cleanly
from typing import Literal  # noqa: E402


def _format_size(size_bytes: int) -> str:
    """Format byte size into human-readable string."""
    if size_bytes <= 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(size_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size_bytes} B"


class OllamaService:
    """Dedicated service for communicating with a host-level Ollama server over HTTP."""

    def __init__(
        self,
        *,
        base_url: str,
        connect_timeout_seconds: float = 5.0,
        request_timeout_seconds: float = 120.0,
        default_keep_alive: str = "5m",
        max_concurrent_generations: int = 1,
        queue_timeout_seconds: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_keep_alive = default_keep_alive
        self.queue_timeout_seconds = queue_timeout_seconds
        self.max_concurrent_generations = max_concurrent_generations
        self._semaphore = asyncio.Semaphore(max_concurrent_generations)
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(
                timeout=request_timeout_seconds,
                connect=connect_timeout_seconds,
            ),
        )

    async def aclose(self) -> None:
        """Close underlying HTTP client if owned by this service."""
        if self._owns_client:
            await self._client.aclose()

    async def check_health(self) -> tuple[bool, dict[str, Any]]:
        """Check connectivity to the Ollama daemon."""
        try:
            response = await self._client.get("/api/version", timeout=5.0)
            response.raise_for_status()
            data = response.json()
            return True, {"url": self.base_url, "version": data.get("version", "unknown")}
        except httpx.TimeoutException as exc:
            return False, {"url": self.base_url, "error": f"Connection timed out: {exc}"}
        except httpx.HTTPError as exc:
            return False, {"url": self.base_url, "error": f"HTTP/network error: {exc}"}
        except Exception as exc:
            return False, {"url": self.base_url, "error": str(exc)}

    async def list_models(self) -> list[ModelInfo]:
        """Fetch locally installed models from Ollama (/api/tags)."""
        try:
            response = await self._client.get("/api/tags")
            response.raise_for_status()
            payload = response.json()
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(f"Timed out querying Ollama models at {self.base_url}.") from exc
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Unable to connect to Ollama at {self.base_url}. Verify Ollama is running on the host."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaServiceError(
                f"Ollama returned HTTP {exc.response.status_code} when listing models."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(f"Failed communicating with Ollama: {exc}") from exc
        except ValueError as exc:
            raise OllamaServiceError("Ollama returned invalid JSON from /api/tags.") from exc

        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            raise OllamaServiceError("Unexpected response structure from Ollama /api/tags.")

        models: list[ModelInfo] = []
        for item in raw_models:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            size_bytes = int(item.get("size") or 0)
            details = item.get("details") or {}
            models.append(
                ModelInfo(
                    name=str(item["name"]),
                    size_bytes=size_bytes,
                    size_human=_format_size(size_bytes),
                    available=True,
                    family=details.get("family"),
                    parameter_size=details.get("parameter_size"),
                    quantization_level=details.get("quantization_level"),
                    modified_at=item.get("modified_at"),
                )
            )
        return models

    async def generate(
        self,
        *,
        model: str,
        prompt: str,
        system_prompt: str | None = None,
        json_schema: dict[str, Any] | Literal["json"] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        keep_alive: str | None = None,
    ) -> LLMGenerationResult:
        """Execute a single chat completion against Ollama with bounded concurrency."""
        try:
            await asyncio.wait_for(
                self._semaphore.acquire(),
                timeout=self.queue_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise ServiceOverloadedError(
                "AI engine is currently busy processing other requests. Please retry shortly.",
                headers={"Retry-After": "5"},
            ) from exc

        try:
            return await self._execute_chat(
                model=model,
                prompt=prompt,
                system_prompt=system_prompt,
                json_schema=json_schema,
                temperature=temperature,
                max_tokens=max_tokens,
                keep_alive=keep_alive,
            )
        finally:
            self._semaphore.release()

    async def _execute_chat(
        self,
        *,
        model: str,
        prompt: str,
        system_prompt: str | None,
        json_schema: dict[str, Any] | Literal["json"] | None,
        temperature: float | None,
        max_tokens: int | None,
        keep_alive: str | None,
    ) -> LLMGenerationResult:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": keep_alive if keep_alive is not None else self.default_keep_alive,
        }

        if json_schema is not None:
            payload["format"] = json_schema

        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if options:
            payload["options"] = options

        start_time = time.perf_counter()
        content_parts: list[str] = []
        last_chunk: dict[str, Any] = {}

        try:
            async with self._client.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code >= 400:
                    await response.aread()
                    response.raise_for_status()

                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    chunk = json.loads(stripped)
                    if not isinstance(chunk, dict):
                        raise OllamaServiceError("Ollama /api/chat stream returned unexpected chunk type.")
                    if "error" in chunk:
                        raise OllamaServiceError(f"Ollama generation error: {chunk['error']}")
                    msg = chunk.get("message")
                    if isinstance(msg, dict) and msg.get("content") is not None:
                        content_parts.append(str(msg["content"]))
                    last_chunk = chunk
        except OllamaServiceError:
            raise
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama generation timed out for model '{model}'."
            ) from exc
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Unable to reach Ollama at {self.base_url}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            detail = self._extract_error_message(exc.response)
            if status_code == 404 or "not found" in detail.lower():
                raise ModelNotFoundError(
                    f"Model '{model}' is not installed in Ollama: {detail}"
                ) from exc
            raise OllamaServiceError(
                f"Ollama returned HTTP {status_code}: {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(f"HTTP error communicating with Ollama: {exc}") from exc
        except ValueError as exc:
            raise OllamaServiceError("Ollama returned non-JSON response payload.") from exc

        elapsed = round(time.perf_counter() - start_time, 3)

        if not content_parts and not isinstance(last_chunk.get("message"), dict):
            raise OllamaServiceError("Ollama /api/chat response did not contain message content.")

        content = "".join(content_parts)
        logger.info(
            "Ollama generation completed",
            extra={
                "extra_data": {
                    "model": last_chunk.get("model", model),
                    "execution_time": elapsed,
                    "eval_count": last_chunk.get("eval_count"),
                }
            },
        )
        return LLMGenerationResult(
            content=content,
            model=str(last_chunk.get("model") or model),
            execution_time=elapsed,
            prompt_eval_count=last_chunk.get("prompt_eval_count"),
            eval_count=last_chunk.get("eval_count"),
            done_reason=last_chunk.get("done_reason"),
            raw_metadata={
                "total_duration": last_chunk.get("total_duration"),
                "load_duration": last_chunk.get("load_duration"),
            },
        )

    @staticmethod
    def _extract_error_message(response: httpx.Response) -> str:
        try:
            body = response.json()
            if isinstance(body, dict) and "error" in body:
                return str(body["error"])
        except Exception:
            pass
        return response.text[:300] or "Unknown Ollama error"
