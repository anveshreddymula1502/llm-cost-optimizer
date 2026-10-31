from __future__ import annotations

import pytest

from gateway.config import AppConfig
from gateway.providers import (
    ChatMessage,
    MockProvider,
    ProviderError,
    ProviderRequest,
    estimate_mock_input_tokens,
)
from tests.conftest import FakeSleep


def _req(content: str = "What is 2+2?", **kw: object) -> ProviderRequest:
    return ProviderRequest.model_validate(
        {"tier": "small", "model": "qwen2.5:3b", "messages": [{"role": "user", "content": content}]}
        | kw
    )


@pytest.fixture
def provider(app_config: AppConfig, fake_sleep: FakeSleep) -> MockProvider:
    return MockProvider(app_config.mock, sleep=fake_sleep)


async def test_identical_requests_give_identical_results(provider: MockProvider) -> None:
    a = await provider.complete(_req())
    b = await provider.complete(_req())
    assert a == b


async def test_different_prompts_give_different_text(provider: MockProvider) -> None:
    a = await provider.complete(_req("hello"))
    b = await provider.complete(_req("goodbye"))
    assert a.text != b.text


async def test_token_counts_follow_documented_rule(
    provider: MockProvider, app_config: AppConfig
) -> None:
    res = await provider.complete(_req("x" * 10))  # ceil(10 / 4) = 3
    assert res.input_tokens == 3
    assert res.output_tokens == app_config.mock.small.output_tokens
    assert len(res.text.split()) == res.output_tokens
    assert res.finish_reason == "stop"


def test_input_token_estimate_minimum_one_per_message() -> None:
    msgs = [ChatMessage(role="system", content=""), ChatMessage(role="user", content=None)]
    assert estimate_mock_input_tokens(msgs) == 2


async def test_latency_formula_and_simulated_sleep(
    provider: MockProvider, app_config: AppConfig, fake_sleep: FakeSleep
) -> None:
    for tier in ("small", "large"):
        res = await provider.complete(_req(tier=tier))
        cfg = getattr(app_config.mock, tier)
        expected = cfg.base_latency_ms + cfg.per_output_token_ms * cfg.output_tokens
        assert res.latency_ms == pytest.approx(expected)
        assert fake_sleep.calls[-1] == pytest.approx(expected / 1000)


async def test_large_tier_is_slower_than_small(provider: MockProvider) -> None:
    small = await provider.complete(_req(tier="small"))
    large = await provider.complete(_req(tier="large"))
    assert large.latency_ms > small.latency_ms


async def test_max_tokens_caps_output_and_marks_length(provider: MockProvider) -> None:
    res = await provider.complete(_req(max_tokens=5))
    assert res.output_tokens == 5
    assert res.finish_reason == "length"


async def test_failure_injection_raises(provider: MockProvider, fake_sleep: FakeSleep) -> None:
    with pytest.raises(ProviderError):
        await provider.complete(_req("please MOCK_FAIL now"))
    assert fake_sleep.calls == []
