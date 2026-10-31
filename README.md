# llm-cost-optimizer

An OpenAI-compatible gateway that routes LLM requests between a small local model and a large
hosted model, with semantic caching and token budgets, plus an offline evaluation of cost savings
versus quality loss.

**Status:** Phase 0 (scaffolding). There is no chat endpoint and no results yet; all results are
**TBD**. See [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) and
[docs/decisions.md](docs/decisions.md).

## Quickstart (dev)

Requires Docker, [uv](https://docs.astral.sh/uv/), and GNU make.

```sh
cp .env.example .env     # mock mode by default: no API keys or GPU needed
uv sync                  # Python deps
make up                  # redis, postgres, ollama, gateway, prometheus, grafana  (GPU=1 for NVIDIA)
make models              # pull qwen2.5:3b and nomic-embed-text into Ollama
make smoke               # GET /healthz and /readyz
make lint test
```

Ports: gateway `:8000`, Prometheus `:9090`, Grafana `:3000`, Redis `:6379`, Postgres `:5432`,
Ollama `:11434`.
