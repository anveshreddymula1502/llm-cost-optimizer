# LLM Cost & Latency Optimizer

## What this project is
An OpenAI-compatible gateway (`POST /v1/chat/completions`) that cuts LLM cost and latency while
keeping quality within a measured tolerance of always using a large model. Per request it:
checks budgets, looks up an exact and a semantic cache, routes to a small local model (Ollama or
vLLM) or a large hosted model (Azure OpenAI) via LiteLLM using a pluggable strategy
(heuristic, classifier, cascade), runs quality gates and escalates when needed, and logs cost,
tokens, latency, route, and cache result. An offline harness replays a labeled workload against
every strategy and produces a results table and cost-vs-quality Pareto chart.
Full plan: docs/IMPLEMENTATION_PLAN.md (source of truth).

Headline claim to prove: "Reduced LLM cost by X% and p50 latency by Y% at Z% quality retention
versus always using the large model, on a held-out benchmark."

## Stack
Python 3.11+, uv, FastAPI, Pydantic v2, LiteLLM, Redis 8 (built-in Query Engine vector index; see ADR-0001),
Postgres + SQLAlchemy 2 async + Alembic, Ollama (chat + embeddings; vLLM optional), scikit-learn,
LangGraph (demo agent only), Prometheus + Grafana, Locust or k6, pytest, ruff, mypy,
Docker Compose.

## Commands
- `make up` / `make down`: start/stop the compose stack
- `make test`: unit tests; `make test-int`: integration tests; `make e2e`: end-to-end
- `make lint`: ruff + mypy; `make fmt`: ruff format
- `make eval`: replay the workload against all strategies and generate the report
- `make loadtest`: run load scenarios
- `make demo`: bring up the full demo (mock mode works without keys or GPU)

## Non-negotiable rules
1. Never fabricate results. Every number in docs or README must come from a committed file in
   `eval/results/`. If something has not been run, write `TBD`.
2. Config-driven. Model names, prices, thresholds, budgets, and TTLs live in
   `gateway/config.yaml` (validated by Pydantic). No hard-coded prices or thresholds.
   The price table carries a `pricing_as_of` date.
3. Honest accounting. Router overhead, embedding calls, compression calls, and wasted cascade
   attempts count toward cost and latency. Judge calls are evaluation cost and are reported
   separately.
4. Strict evaluation hygiene. Tune on the `tune` split only. The `test` split is touched only for
   final numbers. Prefer programmatic checkers; LLM-as-judge only for open-ended items, with a
   fixed rubric and randomized answer order.
5. Safe caching. Cache keys are scoped by tenant, system-prompt hash, tool-schema hash,
   response-format, and sampling params. Never cache high-temperature requests, side-effecting
   tool calls, or time-sensitive prompts. Every entry has a TTL.
6. Degrade gracefully. If the small model, Redis, or Postgres is down: fall back to the large
   model, skip the cache, or buffer telemetry. Never return 500 for a recoverable condition.
   All provider calls have timeouts and bounded retries.
7. No test may require a live API key, a GPU, or network access. Use the mock provider
   (deterministic latency and token counts) for unit, integration, and CI tests.
8. No secrets in the repo (`.env.example` only). Prompts and responses are redacted from logs
   and telemetry by default; storing them is opt-in for evaluation.
9. Do not invent capabilities. If a feature is not implemented or not tested, say so.

## Working agreements
- Work one phase at a time, following docs/IMPLEMENTATION_PLAN.md. Do not start later phases.
- Before coding a phase: enter plan mode, list files to create or change, risks, and the test
  plan. Wait for my approval.
- Write tests first or alongside code. A phase is done only when its acceptance criteria pass and
  you have shown me the actual test or eval output.
- Small, focused commits with conventional messages (feat:, fix:, test:, docs:, chore:).
- Type-hint everything. mypy strict on `gateway/{router,cache,budget,quality}` and `eval/checkers.py`.
- Coverage target: >=80% on `gateway/`; >=90% on `cache/keys.py`, `cache/eligibility.py`,
  `budget/`, and cost calculation.
- Record non-obvious decisions as ADRs in docs/decisions.md (context, options, decision,
  consequences).
- Verify external APIs and facts against current documentation before using them (LiteLLM
  Azure/Ollama usage and cost fields, Redis Stack vector search syntax, Ollama embeddings API,
  RouteLLM usage, provider prompt-caching behavior and pricing). Do not rely on memory. Note
  versions in an ADR.
- If requirements are ambiguous or a decision changes the meaning of the results, ask me.
- Do not add dependencies without stating why.

## Code conventions
- Layout: gateway/{router,quality,cache,budget,telemetry}, gateway/{providers,config,schemas,
  auth,compression,tokenization}.py, eval/, agent/, loadtest/, observability/, tests/{unit,
  integration,e2e}.
- Pydantic v2 for config, request/response models, and DTOs. Async on the request path.
- Routers implement `async def route(req, ctx) -> RouteDecision` and return a reason string.
- Every request emits exactly one telemetry row with request_id, route, cache status, cost,
  wasted cost, and latency.
