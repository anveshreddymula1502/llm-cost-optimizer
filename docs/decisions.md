# Architecture Decision Records

Each ADR records context, options, the decision, and consequences. Newest at the bottom.

---

## ADR-0001: Stack, models, and versions for Phase 0

**Date:** 2026-10-31 · **Status:** Accepted

### Context
Phase 0 sets up the scaffolding: compose stack, FastAPI stub with health and readiness, a validated
config, a mock provider, and CI. Several choices change what later results mean (which small model,
how readiness behaves) or are security-relevant (dependency pinning), so they are recorded here.
External APIs were checked against current documentation on 2026-10-31, not taken from memory.

Development hardware: Windows 11 laptop, NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM,
driver 581.83), Docker Desktop 29.9.2 with Compose v5.6.1 (WSL2 backend).

### Decisions

**1. Small chat model: `qwen2.5:3b` (Ollama, 1.9 GB).**
- *Options:* `llama3.1:8b` (4.9 GB), `qwen2.5:7b` (4.7 GB), `qwen3:4b` (2.5 GB), `llama3.2:3b`.
- *Why:* A 7–8B Q4 model plus the embedder nearly fills 6 GB of VRAM and spills to CPU, which
  makes latency numbers noisy. `qwen2.5:3b` fits fully on the GPU, supports tools and JSON, and has
  no "thinking" mode. A thinking mode adds hidden reasoning tokens that would distort token and
  latency accounting unless reliably disabled; `qwen3:4b` has this risk.
- *Consequence:* The small model's quality gap to the large model will likely be wider than with a
  7B model, so escalation rates will be higher. That is reported as measured. The model lives in
  `config.yaml` and can be swapped and re-evaluated.

**2. Embedding model: `nomic-embed-text` (v1.5, 274 MB, 2K-token context).**
- The vector dimension is taken from a live `/api/embed` response in Phase 3, not hard-coded here.
- The 2K context limit means long prompts are truncated before embedding (Ollama's `truncate`
  defaults to true). Phase 3 must account for this in cache eligibility.

**3. Redis: `redis:8.8.4` instead of `redis/redis-stack`.**
- `redis/redis-stack` was last updated 2025-11-03 (7.4.0-v8). Redis's Docker docs now direct
  users to `redis:<version>` (Redis Open Source 8), which ships the Query Engine (vector search)
  built in. CLAUDE.md's stack line was updated accordingly.
- Readiness verifies the Query Engine is present (`FT._LIST`), not just `PING`.
- Verified syntax for Phase 3:
  - Index: `FT.CREATE <idx> ON HASH PREFIX 1 <prefix> SCHEMA tenant TAG scope TAG embedding VECTOR HNSW 6 TYPE FLOAT32 DIM <d> DISTANCE_METRIC COSINE`
  - Query: `FT.SEARCH <idx> "(@tenant:{t} @scope:{s})=>[KNN 1 @embedding $vec AS dist]" PARAMS 2 vec <float32 bytes> SORTBY dist DIALECT 2` (DIALECT ≥ 2 is required for vector queries)
  - COSINE returns a **distance** (1 − cosine similarity, range 0–2). A similarity threshold of
    0.92 therefore means `dist <= 0.08`.

**4. Ollama: `ollama/ollama:0.40.13`, inside compose.**
- Base compose runs it on CPU, so it works anywhere. `docker-compose.gpu.yml` adds the NVIDIA
  device reservation (`make up GPU=1`).
- Verified API: embeddings via `POST /api/embed` with `{model, input: str | list[str]}`, returning
  `{embeddings: [[...]], prompt_eval_count, ...}`. Readiness uses `GET /api/tags` and reports
  which configured models are not yet pulled.

**5. LiteLLM: deferred to Phase 1, then pinned exactly.**
- Phase 0 does not call models, so LiteLLM is not installed yet. Latest version at review time:
  1.106.6.
- PyPI releases **1.82.7 and 1.82.8 were compromised** (credential-stealing payload, 2026-03-24).
  Phase 1 pins an exact version, `uv.lock` carries hashes, and upgrades are reviewed.
- Verified usage for Phase 1:
  - Ollama: prefer the `ollama_chat/<model>` prefix (calls `/api/chat`) with `api_base`.
  - Azure: `azure/<deployment>` with `api_base`, `api_version`, `api_key`, or the env vars
    `AZURE_API_BASE`, `AZURE_API_VERSION`, `AZURE_API_KEY`. Set `base_model` so cost lookup
    uses the real model, because Azure may return a generic model name.
  - Cost: `response._hidden_params["response_cost"]` and `litellm.completion_cost()`. Custom
    prices via `litellm.register_model`. Project cost is computed from `config.yaml` prices
    (rule 2); LiteLLM's figure is a cross-check only.
  - LiteLLM's `mock_response` returns `usage: null`, so it cannot back offline tests that need
    token counts. Hence our own `MockProvider` (decision 7).

**6. Readiness semantics: `/readyz` always returns HTTP 200.**
- *Options:* 503 when any dependency is down (Kubernetes-style), or 200 with
  `status: ok | degraded`.
- *Why:* CLAUDE.md rule 6 requires serving through Redis, Postgres, or small-model outages via
  fallbacks. Pulling the gateway out of rotation for a recoverable condition would contradict that.
- *Consequence:* Monitoring must alert on `status == "degraded"` (or per-component `down`), not on
  the HTTP code. Each check runs concurrently with its own timeout (`health.timeout_s`). In mock
  mode, Ollama is reported `skipped` unless `CHECK_OLLAMA_IN_MOCK=true`; compose sets it true
  locally, and CI sets it false because CI does not run Ollama.

**7. Mock provider is deterministic by construction.**
- Text comes from sha256(model, messages). Input tokens = Σ max(1, ceil(chars/4)). Output tokens
  = min(max_tokens, tier's configured count). Latency = base + per_token × output_tokens, simulated
  through an injectable sleep so tests run instantly.
- Small and large tiers have different latency profiles, set in `config.yaml`.
- A prompt containing `MOCK_FAIL` raises `ProviderError`, for degradation tests.
- *Consequence:* Mock-mode numbers exercise the pipeline only. They are **never** reported as
  results.

**8. Toolchain versions (resolved 2026-10-31, locked in `uv.lock`).**
- Python 3.12 (managed by uv 0.13.6), FastAPI 0.162.0, Starlette 1.10.0, uvicorn 0.54.0,
  Pydantic 2.14.2, pydantic-settings 2.16.2, redis-py 8.1.0, SQLAlchemy 2.1.6, asyncpg 0.32.0,
  httpx 0.28.1, PyYAML 6.0.3.
- Dev: pytest 9.2.0, pytest-asyncio 1.4.1, pytest-cov 7.1.0, ruff 0.17.3, mypy 2.4.1,
  pre-commit 4.7.0.
- Dependencies not named in the implementation plan, each approved with a reason:
  - `pydantic-settings`: env and .env settings.
  - `pyyaml`: config.yaml.
  - `asyncpg`: async Postgres driver for SQLAlchemy.
  - `httpx`: Ollama readiness check and ASGI test client.
  - `pytest-asyncio`, `pytest-cov`: async tests and coverage.
  - `types-PyYAML`: mypy.
- Images: `redis:8.8.4`, `postgres:18.6-alpine3.24`, `ollama/ollama:0.40.13`,
  `prom/prometheus:v3.15.1`, `grafana/grafana:13.2.5`, gateway built on `python:3.12.16-slim`.
- CI actions pinned to commit SHAs: `actions/checkout` v7.0.1, `astral-sh/setup-uv` v10.3.0
  (v10.3.3 skipped because it was 3 days old at review time).

### Open items (Phase 1)
- Which Azure OpenAI model sits behind the deployment. This determines `base_model` and the
  per-1K prices, which stay at `0.0 # TBD` in `config.yaml` until then.

### Verification (2026-10-31)
- **GPU passthrough works** with `make up GPU=1`.
  - `nvidia-smi` inside the Ollama container shows the RTX 3050 6GB Laptop GPU, driver 581.83.
  - Ollama logs `library=CUDA compute=8.6` and `offloaded 37/37 layers to GPU`.
  - `ollama ps` reports `qwen2.5:3b` at 2.2 GB, `100% GPU`, context 4096.
  - Without `GPU=1`, Ollama runs on CPU.
