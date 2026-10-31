"""Configuration: environment settings plus the validated YAML config (config.yaml)."""

from __future__ import annotations

import os
import re
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")
_ENV_REF = re.compile(r"\$\{([A-Z0-9_]+)\}")


class ProviderMode(StrEnum):
    MOCK = "mock"
    LIVE = "live"


class Settings(BaseSettings):
    """Process-level settings read from the environment (and .env)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gateway_config_path: Path = DEFAULT_CONFIG_PATH
    provider_mode: ProviderMode = ProviderMode.MOCK
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "postgresql+asyncpg://gateway:gateway@localhost:5432/gateway"
    ollama_base_url: str = "http://localhost:11434"
    # Readiness reports Ollama as "skipped" in mock mode unless this is set.
    check_ollama_in_mock: bool = False


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TierConfig(_Strict):
    litellm_model: str = Field(min_length=1)
    ollama_model: str | None = None
    price_per_1k_input_usd: float = Field(ge=0)
    price_per_1k_output_usd: float = Field(ge=0)
    timeout_s: float = Field(gt=0)
    max_output_tokens: int = Field(gt=0)


class TiersConfig(_Strict):
    small: TierConfig
    large: TierConfig


class EmbeddingConfig(_Strict):
    model: str = Field(min_length=1)


class MockTierConfig(_Strict):
    base_latency_ms: float = Field(ge=0)
    per_output_token_ms: float = Field(ge=0)
    output_tokens: int = Field(gt=0)


class MockConfig(_Strict):
    small: MockTierConfig
    large: MockTierConfig
    fail_trigger: str = Field(min_length=1)


class HealthConfig(_Strict):
    timeout_s: float = Field(gt=0, le=10)


class AppConfig(_Strict):
    pricing_as_of: date
    tiers: TiersConfig
    embedding: EmbeddingConfig
    mock: MockConfig
    health: HealthConfig


class ConfigError(ValueError):
    """Raised when config.yaml is missing, unparsable, or fails validation."""


def _expand_env(value: Any) -> Any:
    """Replace ${VAR} references in string values; unset vars are left as-is."""
    if isinstance(value, str):
        return _ENV_REF.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"config file {path} must contain a mapping at the top level")
    try:
        return AppConfig.model_validate(_expand_env(raw))
    except ValidationError as exc:
        raise ConfigError(f"invalid config in {path}:\n{exc}") from exc
