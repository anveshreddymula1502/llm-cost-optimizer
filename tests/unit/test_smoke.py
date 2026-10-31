"""Smoke test: the app starts and serves /healthz and /readyz with no dependencies running."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI

from gateway.config import ProviderMode, Settings
from gateway.main import create_app

# Port 1 on loopback refuses connections immediately; no external network is touched.
UNREACHABLE = Settings(
    redis_url="redis://127.0.0.1:1/0",
    database_url="postgresql+asyncpg://u:p@127.0.0.1:1/db",
    ollama_base_url="http://127.0.0.1:1",
)


async def _client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        yield c


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async for c in _client(create_app(UNREACHABLE)):
        yield c


async def test_healthz(client: httpx.AsyncClient) -> None:
    resp = await client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_readyz_degraded_but_200_when_deps_down(client: httpx.AsyncClient) -> None:
    resp = await client.get("/readyz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert set(body["components"]) == {"redis", "postgres", "ollama"}
    assert body["components"]["redis"]["status"] == "down"
    assert body["components"]["postgres"]["status"] == "down"
    assert body["components"]["ollama"]["status"] == "skipped"  # mock mode


async def test_readyz_checks_ollama_in_live_mode() -> None:
    settings = UNREACHABLE.model_copy(update={"provider_mode": ProviderMode.LIVE})
    async for c in _client(create_app(settings)):
        body = (await c.get("/readyz")).json()
        assert body["components"]["ollama"]["status"] == "down"
