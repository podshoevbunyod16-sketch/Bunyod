"""Application configuration managed by Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    env: Literal["development", "staging", "production", "test"] = Field(
        default="development",
        alias="MODELFORGE_ENV",
    )
    host: str = Field(default="127.0.0.1", alias="MODELFORGE_HOST")
    port: int = Field(default=8000, ge=1, le=65535, alias="MODELFORGE_PORT")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        alias="MODELFORGE_LOG_LEVEL",
    )
    log_json: bool = Field(default=False, alias="MODELFORGE_LOG_JSON")
    workspace_dir: Path = Field(default=Path("./workspace"), alias="MODELFORGE_WORKSPACE_DIR")
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"],
        alias="MODELFORGE_CORS_ORIGINS",
    )
    database_url: str = Field(
        default="sqlite:///./modelforge.db",
        alias="MODELFORGE_DATABASE_URL",
    )

    hf_token: SecretStr | None = Field(default=None, alias="HF_TOKEN")
    openai_api_key: SecretStr | None = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: SecretStr | None = Field(default=None, alias="ANTHROPIC_API_KEY")

    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        alias="MODELFORGE_OLLAMA_BASE_URL",
    )
    sandbox_backend: Literal["auto", "docker", "firejail", "nsjail"] = Field(
        default="auto",
        alias="MODELFORGE_SANDBOX_BACKEND",
    )
    sandbox_timeout_seconds: int = Field(
        default=30,
        ge=1,
        le=600,
        alias="MODELFORGE_SANDBOX_TIMEOUT_SECONDS",
    )
    sandbox_memory_limit: str = Field(
        default="512m",
        alias="MODELFORGE_SANDBOX_MEMORY_LIMIT",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear cached settings (intended for test isolation)."""
    get_settings.cache_clear()
