# Recipes are kept POSIX-simple so they run under Git Bash on Windows and on Linux CI.
COMPOSE := docker compose -f docker-compose.yml $(if $(GPU),-f docker-compose.gpu.yml,)
SMALL_MODEL := qwen2.5:3b
EMBED_MODEL := nomic-embed-text

.PHONY: help up down logs ps models smoke test test-int e2e lint fmt eval loadtest demo

help:
	@echo "Targets: up down logs ps models smoke test test-int e2e lint fmt eval loadtest demo"
	@echo "Use GPU=1 with up/models to enable the NVIDIA override for Ollama."

up:
	$(COMPOSE) up -d --build --wait

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f --tail=100

ps:
	$(COMPOSE) ps

models:
	$(COMPOSE) exec ollama ollama pull $(SMALL_MODEL)
	$(COMPOSE) exec ollama ollama pull $(EMBED_MODEL)

smoke:
	curl -fsS http://localhost:8000/healthz
	@echo
	curl -fsS http://localhost:8000/readyz
	@echo

test:
	uv run pytest tests/unit --cov --cov-report=term

test-int:
	uv run pytest tests/integration

e2e:
	uv run pytest tests/e2e

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

fmt:
	uv run ruff format .
	uv run ruff check --fix .

eval:
	@echo "make eval: not implemented until Phase 1 (eval harness)" && exit 1

loadtest:
	@echo "make loadtest: not implemented until Phase 5" && exit 1

demo:
	@echo "make demo: not implemented until Phase 5" && exit 1
