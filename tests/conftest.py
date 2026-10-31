from __future__ import annotations

from pathlib import Path

import pytest

from gateway.config import DEFAULT_CONFIG_PATH, AppConfig, load_config


@pytest.fixture
def config_path() -> Path:
    return DEFAULT_CONFIG_PATH


@pytest.fixture
def app_config(config_path: Path) -> AppConfig:
    return load_config(config_path)


class FakeSleep:
    """Records requested sleeps instead of waiting, so latency is asserted without real delay."""

    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


@pytest.fixture
def fake_sleep() -> FakeSleep:
    return FakeSleep()
