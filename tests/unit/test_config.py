from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from gateway.config import AppConfig, ConfigError, load_config


def _write(tmp_path: Path, data: Any) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.fixture
def raw(config_path: Path) -> dict[str, Any]:
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_shipped_config_is_valid(app_config: AppConfig) -> None:
    assert isinstance(app_config.pricing_as_of, date)
    assert app_config.tiers.small.ollama_model == "qwen2.5:3b"
    assert app_config.embedding.model == "nomic-embed-text"


def test_env_reference_is_expanded(
    tmp_path: Path, raw: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AZURE_DEPLOYMENT_NAME", "my-deploy")
    cfg = load_config(_write(tmp_path, raw))
    assert cfg.tiers.large.litellm_model == "azure/my-deploy"


def test_unset_env_reference_is_left_verbatim(
    tmp_path: Path, raw: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AZURE_DEPLOYMENT_NAME", raising=False)
    cfg = load_config(_write(tmp_path, raw))
    assert cfg.tiers.large.litellm_model == "azure/${AZURE_DEPLOYMENT_NAME}"


def test_unknown_key_rejected(tmp_path: Path, raw: dict[str, Any]) -> None:
    raw["tiers"]["small"]["temprature"] = 0.2
    with pytest.raises(ConfigError, match="temprature"):
        load_config(_write(tmp_path, raw))


def test_negative_price_rejected(tmp_path: Path, raw: dict[str, Any]) -> None:
    raw["tiers"]["large"]["price_per_1k_input_usd"] = -0.01
    with pytest.raises(ConfigError, match="price_per_1k_input_usd"):
        load_config(_write(tmp_path, raw))


def test_missing_pricing_as_of_rejected(tmp_path: Path, raw: dict[str, Any]) -> None:
    del raw["pricing_as_of"]
    with pytest.raises(ConfigError, match="pricing_as_of"):
        load_config(_write(tmp_path, raw))


@pytest.mark.parametrize("timeout", [0, -5])
def test_non_positive_timeout_rejected(tmp_path: Path, raw: dict[str, Any], timeout: int) -> None:
    raw["tiers"]["small"]["timeout_s"] = timeout
    with pytest.raises(ConfigError, match="timeout_s"):
        load_config(_write(tmp_path, raw))


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "nope.yaml")


def test_invalid_yaml_raises_config_error(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("tiers: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(path)


def test_non_mapping_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="mapping"):
        load_config(_write(tmp_path, ["a", "b"]))
