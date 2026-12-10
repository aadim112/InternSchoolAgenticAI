"""Authentication, rate limiting, and request-size enforcement."""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import time
from collections import defaultdict, deque
from typing import Callable

from fastapi import Request, status
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from app.core.config import Settings
from app.core.exceptions import AuthenticationError, RateLimitExceededError

api_key_header_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(provided_key: str | None, settings: Settings) -> str:
    """Validate API key using constant-time comparison and return a safe identifier."""
    if not settings.api_keys:
        raise AuthenticationError(
            "Server API key authentication is not configured.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="auth_not_configured",
        )

    if not provided_key:
        raise AuthenticationError("Missing X-API-Key header.")

    for valid_key in settings.api_keys:
        if secrets.compare_digest(provided_key, valid_key):
            # Hash key for rate-limiting / logging so raw secrets are never stored in memory maps
            return hashlib.sha256(valid_key.encode("utf-8")).hexdigest()[:16]

    raise AuthenticationError("Invalid API key.")


class SlidingWindowRateLimiter:
    """Async in-memory sliding-window rate limiter keyed by client identity."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def check(self, client_id: str) -> None:
        """Record a request or raise RateLimitExceededError if quota is exceeded."""
        now = time.monotonic()
        cutoff = now - self.window_seconds

        async with self._lock:
            bucket = self._buckets[client_id]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(bucket[0] + self.window_seconds - now) + 1)
                raise RateLimitExceededError(
                    f"Rate limit exceeded. Maximum {self.max_requests} requests per {self.window_seconds}s.",
                    headers={"Retry-After": str(retry_after)},
                )

            bucket.append(now)

            # Periodic cleanup of idle buckets to bound memory usage
            if len(self._buckets) > 1024:
                stale_keys = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
                for key in stale_keys:
                    del self._buckets[key]


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject HTTP requests whose declared or streamed body exceeds max_bytes."""

    def __init__(self, app: Callable, max_bytes: int) -> None:
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_bytes:
                    return self._too_large_response()
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "success": False,
                        "error": {"code": "invalid_content_length", "message": "Invalid Content-Length header."},
                    },
                )

        if request.method in {"POST", "PUT", "PATCH"}:
            body = await request.body()
            if len(body) > self.max_bytes:
                return self._too_large_response()

        return await call_next(request)

    def _too_large_response(self) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            content={
                "success": False,
                "error": {
                    "code": "request_too_large",
                    "message": f"Request body exceeds maximum allowed size of {self.max_bytes} bytes.",
                },
            },
        )
