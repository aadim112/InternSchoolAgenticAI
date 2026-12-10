"""Centralized model configuration, selection, and availability routing."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings
from app.core.exceptions import ModelConfigurationError, ModelNotFoundError
from app.schemas.common import ModelInfo
from app.services.ollama_service import InferenceProvider
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class OperationModelConfig:
    """Per-operation model configuration independent of API implementation."""

    model: str
    temperature: float = 0.3
    max_tokens: int | None = None
    keep_alive: str | None = None
    allow_override: bool = False
    fallback_model: str | None = None


@dataclass(frozen=True)
class ResolvedModel:
    """Validated model and inference parameters ready for execution."""

    operation: str
    model: str
    temperature: float
    max_tokens: int | None
    keep_alive: str
    used_fallback: bool = False


class ModelRouter:
    """Resolves which model and parameters an AI operation should use."""

    def __init__(self, settings: Settings, provider: InferenceProvider) -> None:
        self._settings = settings
        self._provider = provider
        self._configs = self._build_operation_configs(settings)
        self._cached_models: list[ModelInfo] | None = None
        self._cache_timestamp: float = 0.0
        self._cache_lock = asyncio.Lock()

    def _build_operation_configs(self, settings: Settings) -> dict[str, OperationModelConfig]:
        defaults: dict[str, OperationModelConfig] = {
            "default": OperationModelConfig(
                model=settings.default_model,
                temperature=0.3,
                keep_alive=settings.ollama_keep_alive,
                allow_override=False,
            ),
            "evaluate": OperationModelConfig(
                model=settings.default_model,
                temperature=0.2,
                keep_alive=settings.ollama_keep_alive,
                allow_override=False,
            ),
            "task_creating": OperationModelConfig(
                model=settings.default_model,
                temperature=0.3,
                keep_alive=settings.ollama_keep_alive,
                allow_override=False,
            ),
            "custom": OperationModelConfig(
                model=settings.default_model,
                temperature=0.5,
                keep_alive=settings.ollama_keep_alive,
                allow_override=True,
            ),
        }

        overrides = settings.load_model_overrides()
        for op_name, raw_cfg in overrides.items():
            if not isinstance(raw_cfg, dict):
                raise ModelConfigurationError(
                    f"Model configuration for '{op_name}' must be a JSON object."
                )
            base = defaults.get(op_name, defaults["default"])
            model_name = str(raw_cfg.get("model") or base.model).strip()
            if not model_name:
                raise ModelConfigurationError(f"Model name for operation '{op_name}' cannot be empty.")

            fallback = raw_cfg.get("fallback_model", base.fallback_model)
            if fallback is not None:
                fallback = str(fallback).strip() or None

            defaults[op_name] = OperationModelConfig(
                model=model_name,
                temperature=float(raw_cfg.get("temperature", base.temperature)),
                max_tokens=(
                    int(raw_cfg["max_tokens"])
                    if raw_cfg.get("max_tokens") is not None
                    else base.max_tokens
                ),
                keep_alive=str(raw_cfg.get("keep_alive") or base.keep_alive or settings.ollama_keep_alive),
                allow_override=bool(raw_cfg.get("allow_override", base.allow_override)),
                fallback_model=fallback,
            )

        return defaults

    def get_operation_config(self, operation: str) -> OperationModelConfig:
        """Return configured settings for a given operation, falling back to 'default' config."""
        return self._configs.get(operation, self._configs["default"])

    def list_configured_operations(self) -> dict[str, dict[str, Any]]:
        """Expose non-secret summary of configured model mappings for diagnostics."""
        return {
            op: {
                "model": cfg.model,
                "temperature": cfg.temperature,
                "max_tokens": cfg.max_tokens,
                "keep_alive": cfg.keep_alive,
                "allow_override": cfg.allow_override,
                "fallback_model": cfg.fallback_model,
            }
            for op, cfg in self._configs.items()
        }

    async def get_available_models(self, *, force_refresh: bool = False) -> list[ModelInfo]:
        """Return installed models with short TTL caching to reduce Ollama polling."""
        ttl = self._settings.model_cache_ttl_seconds
        now = time.monotonic()

        if (
            not force_refresh
            and self._cached_models is not None
            and ttl > 0
            and (now - self._cache_timestamp) < ttl
        ):
            return self._cached_models

        async with self._cache_lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._cached_models is not None
                and ttl > 0
                and (now - self._cache_timestamp) < ttl
            ):
                return self._cached_models

            models = await self._provider.list_models()
            self._cached_models = models
            self._cache_timestamp = time.monotonic()
            return models

    @staticmethod
    def _match_installed_model(requested: str, installed_names: list[str]) -> str | None:
        """Match exact model name or '<name>:latest' if no tag was provided."""
        if requested in installed_names:
            return requested
        if ":" not in requested:
            latest_candidate = f"{requested}:latest"
            if latest_candidate in installed_names:
                return latest_candidate
        return None

    async def resolve_model(
        self,
        operation: str,
        *,
        requested_model: str | None = None,
        temperature_override: float | None = None,
        max_tokens_override: int | None = None,
    ) -> ResolvedModel:
        """Select and verify an available model for the requested operation."""
        cfg = self.get_operation_config(operation)

        if requested_model is not None and not cfg.allow_override:
            raise ModelConfigurationError(
                f"Model override is not permitted for operation '{operation}'."
            )

        target_model = requested_model or cfg.model
        installed = await self.get_available_models()
        installed_names = [m.name for m in installed]

        matched = self._match_installed_model(target_model, installed_names)
        if matched is None:
            # Refresh cache once in case the model was pulled recently
            installed = await self.get_available_models(force_refresh=True)
            installed_names = [m.name for m in installed]
            matched = self._match_installed_model(target_model, installed_names)

        used_fallback = False
        if matched is None:
            # Only fall back when an explicit fallback_model is configured and available
            if requested_model is None and cfg.fallback_model:
                fallback_matched = self._match_installed_model(cfg.fallback_model, installed_names)
                if fallback_matched is not None:
                    logger.warning(
                        "Configured primary model '%s' unavailable for '%s'; using configured fallback '%s'.",
                        target_model,
                        operation,
                        fallback_matched,
                    )
                    matched = fallback_matched
                    used_fallback = True

        if matched is None:
            available_display = ", ".join(installed_names) if installed_names else "none"
            raise ModelNotFoundError(
                f"Requested model '{target_model}' for operation '{operation}' is not available in Ollama. "
                f"Available models: [{available_display}]. Pull the model on the host or update configuration."
            )

        return ResolvedModel(
            operation=operation,
            model=matched,
            temperature=temperature_override if temperature_override is not None else cfg.temperature,
            max_tokens=max_tokens_override if max_tokens_override is not None else cfg.max_tokens,
            keep_alive=cfg.keep_alive or self._settings.ollama_keep_alive,
            used_fallback=used_fallback,
        )
