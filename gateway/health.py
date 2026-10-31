"""Readiness checks for Redis, Postgres, and Ollama.

A dependency being down makes the gateway "degraded", not unavailable: it can fall back to the
large model, skip the cache, or buffer telemetry (CLAUDE.md rule 6). So /readyz always answers 200
and reports per-component status.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Literal

import httpx
from pydantic import BaseModel
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

ComponentState = Literal["ok", "down", "skipped"]


class ComponentStatus(BaseModel):
    status: ComponentState
    latency_ms: float | None = None
    detail: str | None = None


class ReadinessReport(BaseModel):
    status: Literal["ok", "degraded"]
    components: dict[str, ComponentStatus]


# A check returns an optional detail string on success and raises on failure.
Check = Callable[[], Awaitable[str | None]]


async def _run_check(check: Check | None, timeout_s: float) -> ComponentStatus:
    if check is None:
        return ComponentStatus(status="skipped")
    start = time.perf_counter()
    try:
        detail = await asyncio.wait_for(check(), timeout=timeout_s)
    except TimeoutError:
        return ComponentStatus(status="down", detail=f"timeout after {timeout_s}s")
    except Exception as exc:
        return ComponentStatus(status="down", detail=f"{type(exc).__name__}: {exc}"[:300])
    return ComponentStatus(
        status="ok", latency_ms=round((time.perf_counter() - start) * 1000, 2), detail=detail
    )


async def check_readiness(checks: Mapping[str, Check | None], timeout_s: float) -> ReadinessReport:
    names = list(checks)
    results = await asyncio.gather(*(_run_check(checks[n], timeout_s) for n in names))
    components = dict(zip(names, results, strict=True))
    degraded = any(c.status == "down" for c in components.values())
    return ReadinessReport(status="degraded" if degraded else "ok", components=components)


def redis_check(client: Redis) -> Check:
    async def check() -> str | None:
        await client.ping()
        # Vector search (Phase 3) needs the Query Engine; verify the FT.* commands exist.
        await client.execute_command("FT._LIST")  # type: ignore[no-untyped-call]
        return "query engine available"

    return check


def postgres_check(engine: AsyncEngine) -> Check:
    async def check() -> str | None:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return None

    return check


def ollama_check(client: httpx.AsyncClient, required_models: list[str]) -> Check:
    async def check() -> str | None:
        resp = await client.get("/api/tags")
        resp.raise_for_status()
        pulled = {m["name"] for m in resp.json().get("models", [])}
        # Ollama reports untagged pulls as "<name>:latest".
        missing = [m for m in required_models if m not in pulled and f"{m}:latest" not in pulled]
        return f"missing models: {', '.join(missing)}" if missing else "all models pulled"

    return check
