"""Provider abstraction and the deterministic mock provider.

The LiteLLM-backed provider for real models is added in Phase 1. The mock provider exists so unit,
integration, and CI tests run offline with reproducible latency and token counts.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections.abc import Awaitable, Callable
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from gateway.config import MockConfig

Tier = Literal["small", "large"]
SleepFn = Callable[[float], Awaitable[None]]

_WORDS = [
    "alpha",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
    "kilo",
    "lima",
    "mike",
    "november",
    "oscar",
    "papa",
    "quebec",
    "romeo",
    "sierra",
    "tango",
    "uniform",
    "victor",
    "whiskey",
    "xray",
    "yankee",
    "zulu",
]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | None = None


class ProviderRequest(BaseModel):
    tier: Tier
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, gt=0)


class ProviderResult(BaseModel):
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    finish_reason: Literal["stop", "length"]


class ProviderError(RuntimeError):
    """A provider call failed (timeout, transport, or upstream error)."""


class Provider(Protocol):
    async def complete(self, req: ProviderRequest) -> ProviderResult: ...


def estimate_mock_input_tokens(messages: list[ChatMessage]) -> int:
    """Fixed, documented rule for the mock: ceil(total characters / 4), minimum 1 per message."""
    return sum(max(1, math.ceil(len(m.content or "") / 4)) for m in messages)


class MockProvider:
    """Deterministic fake LLM.

    - text: derived from sha256(model, messages), so identical requests give identical outputs
    - input_tokens: estimate_mock_input_tokens(messages)
    - output_tokens: min(max_tokens, configured output_tokens for the tier)
    - latency_ms: base_latency_ms + per_output_token_ms * output_tokens (simulated via `sleep`)
    - any message containing `fail_trigger` raises ProviderError
    """

    def __init__(self, config: MockConfig, sleep: SleepFn = asyncio.sleep) -> None:
        self._config = config
        self._sleep = sleep

    async def complete(self, req: ProviderRequest) -> ProviderResult:
        if any(self._config.fail_trigger in (m.content or "") for m in req.messages):
            raise ProviderError(f"mock failure injected for tier={req.tier}")

        tier_cfg = self._config.small if req.tier == "small" else self._config.large
        output_tokens = tier_cfg.output_tokens
        finish_reason: Literal["stop", "length"] = "stop"
        if req.max_tokens is not None and req.max_tokens < output_tokens:
            output_tokens = req.max_tokens
            finish_reason = "length"

        latency_ms = tier_cfg.base_latency_ms + tier_cfg.per_output_token_ms * output_tokens
        await self._sleep(latency_ms / 1000)

        return ProviderResult(
            text=self._text(req, output_tokens),
            model=f"mock/{req.model}",
            input_tokens=estimate_mock_input_tokens(req.messages),
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
        )

    @staticmethod
    def _text(req: ProviderRequest, n_words: int) -> str:
        payload = json.dumps(
            {"model": req.model, "messages": [m.model_dump() for m in req.messages]},
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode()).digest()
        return " ".join(_WORDS[digest[i % len(digest)] % len(_WORDS)] for i in range(n_words))
