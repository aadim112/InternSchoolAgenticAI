"""Environment-driven application configuration."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="Local AI Engine")
    app_version: str = Field(default="1.0.0")
    environment: str = Field(default="production")
    log_level: str = Field(default="INFO")
    json_logs: bool = Field(default=True)

    # Security
    api_keys: list[str] = Field(default_factory=list)
    cors_origins: list[str] = Field(default_factory=list)
    rate_limit_requests: int = Field(default=30, ge=1, le=10000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=86400)
    max_request_size_bytes: int = Field(default=262144, ge=1024, le=10485760)

    # Ollama Connectivity
    ollama_base_url: str = Field(default="http://host.docker.internal:11434")
    ollama_connect_timeout_seconds: float = Field(default=5.0, gt=0.1, le=60.0)
    ollama_timeout_seconds: float = Field(default=120.0, gt=1.0, le=600.0)
    ollama_keep_alive: str = Field(default="5m")

    # Performance & Concurrency (optimized for 8GB RAM / CPU-only server)
    max_concurrent_generations: int = Field(default=1, ge=1, le=16)
    generation_queue_timeout_seconds: float = Field(default=15.0, gt=0.1, le=300.0)
    model_cache_ttl_seconds: float = Field(default=30.0, ge=0.0, le=3600.0)

    # Model Routing Defaults
    default_model: str = Field(default="qwen2.5:1.5b")
    model_config_path: str | None = Field(default=None)
    model_config_json: str | None = Field(default=None)

    # Validation
    validation_max_retries: int = Field(default=1, ge=0, le=3)

    # GitHub Integration (for /api/evaluate_task commit diff retrieval)
    github_api_base_url: str = Field(default="https://api.github.com")
    github_token: str | None = Field(default=None)
    github_org: str | None = Field(default=None)
    github_default_repo: str | None = Field(default=None)
    github_app_id: int | None = Field(default=None, gt=0)
    github_installation_id: int | None = Field(default=None, gt=0)
    github_private_key_path: str | None = Field(default=None)
    github_timeout_seconds: float = Field(default=15.0, gt=0.5, le=120.0)
    github_max_diff_chars: int = Field(default=12000, ge=1000, le=100000)

    @field_validator("api_keys", "cors_origins", mode="before")
    @classmethod
    def _parse_str_list(cls, value: Any) -> list[str]:
        if value is None or value == "":
            return []
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [item.strip() for item in stripped.split(",") if item.strip()]
        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value if str(item).strip()]
        return []

    @field_validator("github_app_id", "github_installation_id", mode="before")
    @classmethod
    def _parse_optional_github_id(cls, value: Any) -> int | None:
        if value is None or value == "":
            return None
        return value

    @field_validator("github_private_key_path", mode="before")
    @classmethod
    def _parse_optional_github_key_path(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None

    def load_model_overrides(self) -> dict[str, dict[str, Any]]:
        """Load per-operation model configurations from JSON env var or file."""
        merged: dict[str, dict[str, Any]] = {}

        if self.model_config_path:
            config_file = Path(self.model_config_path)
            if not config_file.is_file():
                raise ValueError(f"Configured MODEL_CONFIG_PATH does not exist: {self.model_config_path}")
            loaded = json.loads(config_file.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("MODEL_CONFIG_PATH must contain a JSON object mapping operation names to configs.")
            merged.update(loaded)

        if self.model_config_json:
            loaded = json.loads(self.model_config_json)
            if not isinstance(loaded, dict):
                raise ValueError("MODEL_CONFIG_JSON must contain a JSON object mapping operation names to configs.")
            merged.update(loaded)

        return merged

    def is_configuration_valid(self) -> tuple[bool, list[str]]:
        """Verify critical configuration readiness without exposing secrets."""
        issues: list[str] = []
        if not self.api_keys:
            issues.append("API_KEYS is not configured; authenticated endpoints will reject requests.")
        if not self.ollama_base_url:
            issues.append("OLLAMA_BASE_URL is empty.")
        if not self.default_model:
            issues.append("DEFAULT_MODEL is empty.")
        github_app_settings = (
            self.github_app_id,
            self.github_installation_id,
            self.github_private_key_path,
        )
        if any(value is not None for value in github_app_settings) and not all(
            value is not None for value in github_app_settings
        ):
            issues.append(
                "GitHub App authentication requires GITHUB_APP_ID, "
                "GITHUB_INSTALLATION_ID, and GITHUB_PRIVATE_KEY_PATH."
            )
        elif self.github_private_key_path and not Path(self.github_private_key_path).is_file():
            issues.append(
                f"GITHUB_PRIVATE_KEY_PATH does not exist: {self.github_private_key_path}"
            )
        try:
            self.load_model_overrides()
        except Exception as exc:
            issues.append(f"Invalid model configuration: {exc}")
        return (len(issues) == 0, issues)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
