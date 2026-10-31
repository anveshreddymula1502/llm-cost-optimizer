"""FastAPI app factory, lifespan, and health routes."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from fastapi import FastAPI, Request
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from gateway.config import AppConfig, ProviderMode, Settings, load_config
from gateway.health import (
    Check,
    ReadinessReport,
    check_readiness,
    ollama_check,
    postgres_check,
    redis_check,
)


@dataclass
class AppState:
    settings: Settings
    config: AppConfig
    redis: Redis
    db_engine: AsyncEngine
    ollama: httpx.AsyncClient


def _ollama_models(config: AppConfig) -> list[str]:
    models = [config.embedding.model]
    if config.tiers.small.ollama_model:
        models.insert(0, config.tiers.small.ollama_model)
    return models


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    # Load and validate config eagerly so a bad config fails at startup, not on first request.
    config = load_config(settings.gateway_config_path)
    timeout = config.health.timeout_s

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Clients connect lazily, so startup succeeds even if a dependency is down.
        state = AppState(
            settings=settings,
            config=config,
            redis=Redis.from_url(
                settings.redis_url, socket_connect_timeout=timeout, socket_timeout=timeout
            ),
            db_engine=create_async_engine(
                settings.database_url, pool_pre_ping=True, connect_args={"timeout": timeout}
            ),
            ollama=httpx.AsyncClient(base_url=settings.ollama_base_url, timeout=timeout),
        )
        app.state.gateway = state
        try:
            yield
        finally:
            await state.ollama.aclose()
            await state.redis.aclose()
            await state.db_engine.dispose()

    app = FastAPI(title="LLM Cost & Latency Optimizer", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Liveness: the process is up. No dependency checks."""
        return {"status": "ok"}

    @app.get("/readyz", response_model=ReadinessReport)
    async def readyz(request: Request) -> ReadinessReport:
        """Readiness: per-component status. Always 200; degraded means fallbacks are in effect."""
        state: AppState = request.app.state.gateway
        check_ollama = (
            state.settings.provider_mode is ProviderMode.LIVE or state.settings.check_ollama_in_mock
        )
        checks: dict[str, Check | None] = {
            "redis": redis_check(state.redis),
            "postgres": postgres_check(state.db_engine),
            "ollama": ollama_check(state.ollama, _ollama_models(state.config))
            if check_ollama
            else None,
        }
        return await check_readiness(checks, timeout_s=state.config.health.timeout_s)

    return app
