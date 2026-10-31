from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from gateway.health import Check, check_readiness, ollama_check, redis_check


def ok(detail: str | None = None) -> Check:
    async def check() -> str | None:
        return detail

    return check


def failing(exc: Exception) -> Check:
    async def check() -> str | None:
        raise exc

    return check


def hanging() -> Check:
    async def check() -> str | None:
        await asyncio.sleep(10)
        return None

    return check


async def test_all_ok_reports_ok() -> None:
    report = await check_readiness({"redis": ok(), "postgres": ok("x")}, timeout_s=1)
    assert report.status == "ok"
    assert report.components["postgres"].detail == "x"
    assert report.components["redis"].latency_ms is not None


async def test_one_down_reports_degraded_with_detail() -> None:
    report = await check_readiness(
        {"redis": ok(), "postgres": failing(ConnectionError("refused"))}, timeout_s=1
    )
    assert report.status == "degraded"
    assert report.components["postgres"].status == "down"
    assert report.components["postgres"].detail == "ConnectionError: refused"


async def test_timeout_reports_down() -> None:
    report = await check_readiness({"ollama": hanging()}, timeout_s=0.01)
    assert report.components["ollama"].status == "down"
    assert "timeout" in (report.components["ollama"].detail or "")


async def test_skipped_does_not_degrade() -> None:
    report = await check_readiness({"redis": ok(), "ollama": None}, timeout_s=1)
    assert report.status == "ok"
    assert report.components["ollama"].status == "skipped"


class FakeRedis:
    def __init__(self, ft_error: Exception | None = None) -> None:
        self.ft_error = ft_error
        self.commands: list[str] = []

    async def ping(self) -> bool:
        self.commands.append("PING")
        return True

    async def execute_command(self, *args: Any) -> list[str]:
        self.commands.append(args[0])
        if self.ft_error:
            raise self.ft_error
        return []


async def test_redis_check_verifies_query_engine() -> None:
    fake = FakeRedis()
    assert await redis_check(fake)() == "query engine available"  # type: ignore[arg-type]
    assert fake.commands == ["PING", "FT._LIST"]


async def test_redis_check_fails_without_query_engine() -> None:
    fake = FakeRedis(ft_error=RuntimeError("unknown command 'FT._LIST'"))
    with pytest.raises(RuntimeError):
        await redis_check(fake)()  # type: ignore[arg-type]


def _ollama_client(payload: dict[str, Any], status: int = 200) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(status, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://ollama")


@pytest.mark.parametrize(
    ("pulled", "expected"),
    [
        (["qwen2.5:3b", "nomic-embed-text:latest"], "all models pulled"),
        (["qwen2.5:3b"], "missing models: nomic-embed-text"),
        ([], "missing models: qwen2.5:3b, nomic-embed-text"),
    ],
)
async def test_ollama_check_reports_missing_models(pulled: list[str], expected: str) -> None:
    payload = {"models": [{"name": n} for n in pulled]}
    async with _ollama_client(payload) as client:
        detail = await ollama_check(client, ["qwen2.5:3b", "nomic-embed-text"])()
    assert detail == expected


async def test_ollama_check_raises_on_http_error() -> None:
    async with _ollama_client({}, status=500) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await ollama_check(client, ["qwen2.5:3b"])()
