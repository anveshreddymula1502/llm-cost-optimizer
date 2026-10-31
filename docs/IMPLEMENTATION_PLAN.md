# Implementation Plan: LLM Cost & Latency Optimizer

**Project goal:** An OpenAI-compatible gateway that routes requests between a small open-source model and a large hosted model, with semantic caching and token budgets, and a rigorous evaluation showing cost savings versus quality loss.

**Headline claim to prove:** "Reduced LLM cost by X% and p50 latency by Y% at Z% quality retention vs. always using the large model."

**Estimated effort:** about 5 weeks part-time (roughly 10 to 12 hours/week). Phases are sequential; each ends with measurable acceptance criteria.

---

## 0. Success metrics

| Metric | Definition | Target (adjust after Phase 1 baseline) |
|---|---|---|
| Cost reduction | `1 - cost(strategy) / cost(large-only)` on the held-out set | >= 50% |
| Quality retention | `quality(strategy) / quality(large-only)` | >= 95% |
| p50 latency change | vs. large-only, end to end | Lower or equal |
| Cache hit rate | hits / eligible requests | Report per workload |
| Cache false-hit rate | hits returning a wrong answer / hits | <= 2% |
| Escalation rate | cascade requests that went to the large model | Report |
| Router overhead | added ms and cost per request | < 30 ms heuristic, < 80 ms classifier |
| Cost per completed task | agent workload, all LLM calls included | Lower than large-only |

Targets are hypotheses. Report whatever you actually measure.

---

## 1. Architecture

```
Client / Agent (OpenAI SDK)
        |
        v
+-----------------------------------------------+
| Gateway (FastAPI, /v1/chat/completions)       |
|  1. Auth (tenant API key) + request ID        |
|  2. Budget check        --> Redis counters    |
|  3. Exact cache         --> Redis             |
|  4. Semantic cache      --> Redis vector idx  |
|  5. Router (strategy)   heuristic|classifier| |
|                         cascade               |
|  6. LiteLLM call  --> small: Ollama/vLLM      |
|                   --> large: Azure OpenAI     |
|  7. Quality gate (cascade) -> escalate        |
|  8. Cache write + budget debit                |
|  9. Telemetry --> Postgres + Prometheus       |
+-----------------------------------------------+
        |                         |
        v                         v
   Grafana dashboard      Offline eval harness
```

### Request lifecycle (precise order)

1. Authenticate tenant, create `request_id`.
2. Estimate input tokens; check budget. If exhausted: apply policy (`downgrade`, `truncate`, or `reject 429`).
3. Compute cache eligibility (temperature, tools with side effects, time-sensitive flag).
4. Exact cache lookup. On hit, return immediately.
5. Semantic cache lookup (embed prompt, vector search, threshold, scope filter). On hit, return.
6. Router picks a tier and records the reason and confidence.
7. Call model. For cascade: call small, run quality gate, escalate if failed (record wasted tokens and cost).
8. Write to cache if eligible; debit budget with actual tokens.
9. Emit telemetry row and metrics. Return OpenAI-format response with extra headers: `X-Route`, `X-Cache`, `X-Cost-USD`, `X-Request-Id`.

---

## 2. Repository layout

```
llm-cost-optimizer/
├── README.md
├── IMPLEMENTATION_PLAN.md
├── Makefile
├── docker-compose.yml
├── .env.example
├── pyproject.toml
├── gateway/
│   ├── main.py                  # FastAPI app factory, lifespan, routes
│   ├── config.py                # Pydantic settings + YAML loader
│   ├── config.yaml              # tiers, prices, thresholds, budgets
│   ├── schemas.py               # OpenAI-compatible request/response models
│   ├── auth.py                  # tenant API keys
│   ├── providers.py             # LiteLLM wrappers, retries, timeouts, cost calc
│   ├── router/
│   │   ├── base.py              # Router protocol, RouteDecision
│   │   ├── heuristic.py
│   │   ├── classifier.py        # sklearn model + feature extraction
│   │   └── cascade.py           # small-first, quality gate, escalation
│   ├── quality/
│   │   └── gates.py             # JSON validity, schema check, refusal, empty, length, self-confidence
│   ├── cache/
│   │   ├── keys.py              # scoped key generation
│   │   ├── exact.py
│   │   ├── semantic.py          # Redis vector search
│   │   └── eligibility.py       # what may be cached
│   ├── budget/
│   │   ├── tracker.py           # Redis counters, atomic via Lua
│   │   └── policy.py            # downgrade / truncate / reject
│   ├── compression.py           # summarize old turns with the small model
│   ├── telemetry/
│   │   ├── models.py            # SQLAlchemy
│   │   ├── writer.py            # async buffered writer
│   │   └── metrics.py           # Prometheus
│   └── tokenization.py          # token estimation
├── alembic/
├── agent/
│   ├── graph.py                 # LangGraph demo agent with per-step routing
│   ├── tools.py
│   └── tasks.yaml               # task suite with success checks
├── eval/
│   ├── datasets/
│   │   ├── build_dataset.py     # assemble + split workload
│   │   ├── workload.jsonl       # prompts, category, difficulty, checker spec
│   │   └── paraphrase_pairs.jsonl  # for cache threshold tuning
│   ├── checkers.py              # programmatic scoring
│   ├── judge.py                 # LLM-as-judge with rubric
│   ├── runner.py                # replay against strategies, concurrency-controlled
│   ├── train_router.py          # train classifier on tuning set
│   ├── pareto.py                # sweep thresholds, plot
│   ├── report.py                # results table + charts
│   └── results/                 # raw outputs (committed)
├── loadtest/
│   └── locustfile.py
├── observability/
│   ├── prometheus.yml
│   └── grafana/                 # provisioned datasource + dashboard JSON
├── notebooks/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
├── docs/
│   ├── architecture.md
│   ├── decisions.md
│   └── evaluation.md
└── .github/workflows/ci.yml
```

---

## 3. Key design artifacts

### 3.1 `config.yaml` (sketch)

```yaml
pricing_as_of: "2026-10-29"        # update; prices change
tiers:
  small:
    litellm_model: "ollama/llama3.1:8b"
    api_base: "http://ollama:11434"
    price_per_1k_input_usd: 0.0     # local; optionally model amortized GPU cost
    price_per_1k_output_usd: 0.0
    timeout_s: 30
    max_output_tokens: 512
  large:
    litellm_model: "azure/<your-deployment-name>"
    price_per_1k_input_usd: 0.0     # fill from your Azure price sheet
    price_per_1k_output_usd: 0.0
    timeout_s: 60
    max_output_tokens: 1024

routing:
  default_strategy: cascade
  heuristic:
    long_prompt_tokens: 1500
    hard_keywords: ["step by step", "prove", "refactor", "debug", "derive"]
    force_large_if_tools: false
  classifier:
    model_path: "eval/results/router_clf.joblib"
    threshold_large: 0.5
  cascade:
    max_escalations: 1
    gates: [nonempty, no_refusal, valid_json_if_requested, schema_if_provided, min_length]

cache:
  exact_ttl_s: 86400
  semantic:
    enabled: true
    embedding_model: "ollama/nomic-embed-text"
    similarity_threshold: 0.92      # tune on paraphrase_pairs.jsonl
    ttl_s: 43200
    max_temperature: 0.3

budgets:
  default:
    daily_usd: 5.0
    daily_tokens: 2000000
    on_exceed: downgrade            # downgrade | truncate | reject
    warn_at_fraction: 0.8
```

> Use $0 for local models in the headline table, but also report a second view with amortized hardware or cloud-GPU cost so the savings claim is not overstated.

### 3.2 Postgres telemetry schema

`requests`:
`id (uuid)`, `ts`, `tenant_id`, `user_id`, `agent_id`, `strategy`, `route_tier`, `route_reason`, `route_confidence`, `cache_status (miss|exact|semantic|skipped)`, `escalated (bool)`, `model_used`, `input_tokens`, `output_tokens`, `wasted_input_tokens`, `wasted_output_tokens`, `cost_usd`, `wasted_cost_usd`, `router_overhead_ms`, `latency_ms`, `ttft_ms`, `status`, `error`, `budget_action`, `prompt_hash`

Optional `payloads` table (opt-in only): `request_id`, `prompt`, `response`.

### 3.3 Redis keys

- `budget:{tenant}:{user}:{yyyymmdd}:usd` and `:tokens` (atomic increment through Lua script)
- `cache:exact:{tenant}:{scope_hash}:{prompt_hash}`
- `cache:sem` RediSearch index with fields: `embedding` (vector), `tenant`, `scope_hash`, `response`, `created_at`
- `rl:{tenant}:{window}` for rate limiting

### 3.4 Cache scope hash

`scope_hash = sha256(system_prompt + tool_schema + response_format + temperature_bucket + max_tokens_bucket + model_policy_version)`

Two requests may share a cache entry only if tenant and scope hash match.

### 3.5 Router interface

```python
@dataclass
class RouteDecision:
    tier: Literal["small", "large"]
    reason: str
    confidence: float | None
    overhead_ms: float
    overhead_cost_usd: float

class Router(Protocol):
    async def route(self, req: ChatRequest, ctx: RequestContext) -> RouteDecision: ...
```

### 3.6 Cascade quality gates (cheap, deterministic first)

1. Non-empty and not truncated by length limit
2. Not a refusal or "I can't" pattern when the task is answerable
3. Valid JSON when `response_format` or the prompt requests JSON
4. Matches the provided JSON schema or function-call schema
5. Tool call names exist in the provided tools
6. Optional: self-reported confidence or a tiny verifier prompt (counts toward cost)

---

## 4. Phases

Each phase has **tasks**, **deliverables**, and **acceptance criteria**. Do not start a phase until the previous one's acceptance criteria are met.

### Phase 0: Scaffolding (about 0.5 week)

**Tasks**
- [ ] Init repo, `pyproject.toml`, ruff, mypy, pre-commit, Makefile, `.env.example`
- [ ] `docker-compose.yml` with redis-stack, postgres, ollama, gateway (stub), prometheus, grafana
- [ ] Pull models into Ollama: one chat model (e.g. `llama3.1:8b` or `qwen2.5:7b`) and one embedding model (e.g. `nomic-embed-text`)
- [ ] FastAPI app with `/healthz`, `/readyz`, config loader with Pydantic validation
- [ ] Mock provider (deterministic fake LLM with configurable latency and token counts) so tests run offline
- [ ] CI: lint, type-check, unit tests, image build

**Acceptance:** `docker compose up` starts all services; `/readyz` reports Redis, Postgres, and Ollama status; CI is green on an empty test suite plus a smoke test.

---

### Phase 1: Baseline gateway and measurement (Week 1)

**Tasks**
- [ ] Implement `POST /v1/chat/completions` (non-streaming, then streaming SSE) in OpenAI format
- [ ] `providers.py`: LiteLLM call wrapper with timeout, bounded retry, and normalized usage and cost calculation from `config.yaml`
- [ ] Telemetry writer (async, buffered) and Alembic migration for `requests`
- [ ] Prometheus metrics: request count, latency histogram, tokens, cost
- [ ] Forced routing via header `X-Force-Tier: small|large` (used by baselines)
- [ ] **Build the evaluation workload** (target 400 to 500 prompts) in `eval/datasets/`:
  - Easy (about 30%): FAQ, classification, short extraction, rewriting
  - Medium (about 30%): summarization, JSON extraction, SQL generation
  - Hard (about 25%): multi-step math (GSM8K-style), code generation with unit tests, multi-hop reasoning
  - Agent-style (about 15%): tool selection with function schemas, with the expected tool name and args
  - Each item: `id`, `category`, `difficulty`, `messages`, `checker` (type and spec), `split` (`tune` 40% or `test` 60%)
  - Use public datasets where licenses allow (for example GSM8K, MBPP or HumanEval-style, Spider-style SQL subsets, CNN/DM-style summaries); record provenance and license per item
- [ ] `checkers.py`: exact match, numeric match, JSON schema validation, code execution against unit tests in a sandbox (subprocess with timeout and resource limits), tool-call match
- [ ] `runner.py`: replay a workload with controlled concurrency, save raw outputs per run (JSONL)
- [ ] Run **large-only** and **small-only** on the full workload, 3 runs each at temperature 0 (note nondeterminism)

**Deliverables:** gateway baseline, workload, checkers, first results table.

**Acceptance:** you have a table of cost, p50/p95 latency, and quality for both extremes, with raw outputs committed; the small model's per-category quality gap is visible (this tells you whether routing has any room to help).

---

### Phase 2: Routing strategies (Week 2)

**Tasks**
- [ ] `router/base.py` and strategy selection via config and `X-Routing-Strategy`
- [ ] **Heuristic router**: features such as token count, code or math cues, presence of tools and schema, number of turns, requested output format; transparent rules with a reason string
- [ ] **Classifier router**:
  - Label generation: for each tuning-set item, label `small_ok = checker(small_output) passes`
  - Features: embedding of the prompt (reuse the cache embedding model), length, tool flag, category cues
  - Model: logistic regression or gradient boosting; calibrate probabilities; save with `joblib`
  - Inference budget: measure overhead and include it in results
- [ ] **Cascade router**: small first, run gates from 3.6, escalate on failure; record wasted tokens and cost
- [ ] **Hybrid option (stretch)**: classifier picks the starting tier; cascade provides a safety net
- [ ] **External baseline**: run RouteLLM (LMSYS) on the same test set for comparison, and note setup differences
- [ ] `pareto.py`: sweep the classifier threshold and cascade gate strictness on the **tune** split; plot cost vs. quality; choose operating points; then evaluate once on the **test** split

**Acceptance:**
- Each strategy has a point on the Pareto plot computed on the held-out test split
- Router overhead is measured and included in the numbers
- A short written analysis (in `docs/evaluation.md`) explains which strategy wins on which category and why

---

### Phase 3: Semantic cache and token budgets (Week 3)

**Tasks: caching**
- [ ] `cache/eligibility.py`: reject caching for high temperature, side-effecting tool calls, streaming-only tool states, and prompts flagged time-sensitive (keywords such as "today", "latest", "now", "current price")
- [ ] `cache/keys.py`: scope hash per 3.4
- [ ] `cache/exact.py`: hash lookup with TTL
- [ ] `cache/semantic.py`: Redis vector index (HNSW, cosine), tenant and scope filters in the query, threshold from config
- [ ] Build `paraphrase_pairs.jsonl`: at least 150 true paraphrase pairs and 150 hard negatives (similar wording, different answer, for example differing numbers, entities, or negation)
- [ ] Tune the similarity threshold on the pairs; report precision and recall of "same answer"
- [ ] Measure on a workload with injected repeats and paraphrases: **hit rate, false-hit rate, latency saved, cost saved**
- [ ] Streaming cache hits (replay stored response as SSE chunks)

**Tasks: budgets**
- [ ] `budget/tracker.py`: atomic Lua-based check-and-debit; pre-flight estimate, post-flight reconciliation with actual usage
- [ ] `budget/policy.py`:
  - `downgrade`: route to the small model once budget crosses the threshold
  - `truncate`: cap max output tokens and compress history
  - `reject`: HTTP 429 with `remaining_budget` and `reset_at`
- [ ] `compression.py`: summarize older turns with the small model when the context exceeds a limit (count its cost)
- [ ] Per-tenant rate limiting (token bucket in Redis)
- [ ] Response headers: `X-Budget-Remaining-USD`, `X-Budget-Action`

**Acceptance:**
- Reported hit rate, false-hit rate (target <= 2%), and savings on the repeat workload
- Demo script shows a user exhausting the budget and each policy behaving as configured
- Concurrency test proves budget debits are race-free (for example 200 parallel requests do not overshoot by more than the in-flight estimate)

---

### Phase 4: Agent-aware optimizations (Week 4)

**Tasks**
- [ ] `agent/graph.py`: LangGraph agent with nodes: `plan` (large), `select_tool` (small), `execute_tool`, `format_args` (small), `synthesize` (large); node-level model tier configurable
- [ ] `agent/tasks.yaml`: 30 to 50 multi-step tasks with deterministic success checks (for example IT helpdesk or data-lookup tools backed by a local SQLite DB and mock APIs)
- [ ] Compare three configurations: large-only, small-only, per-step routed; measure **task success rate, total LLM calls, tokens, cost per completed task, end-to-end latency**
- [ ] **Provider prompt caching:** order messages so system prompt and tool definitions come first and stay byte-identical; measure savings where the provider supports it (verify current provider behavior and pricing in docs before claiming numbers)
- [ ] Parallel tool calls where independent (`asyncio.gather`); stream tokens end to end
- [ ] Add `X-Agent-Id` and `X-Step` headers so telemetry can aggregate per task

**Acceptance:** per-step routing completes the task suite at lower cost per completed task than large-only, with success rate within the target tolerance; results table includes the failure modes where the small model caused extra steps.

---

### Phase 5: Load testing, dashboard, hardening, publish (Week 5)

**Tasks**
- [ ] Locust or k6 scenarios: steady load, burst, mixed workloads, cache-heavy; concurrency levels of 1, 5, 10, 25, 50
- [ ] Record p50/p95/p99 latency, throughput (req/s, tokens/s), error rate, CPU/GPU and memory; document hardware precisely
- [ ] If a GPU is available: compare Ollama vs. vLLM throughput and latency at each concurrency level, and note batching effects
- [ ] Grafana dashboard: cost over time, cost by route, route distribution, cache hit and false-hit proxy, escalation rate, latency percentiles, budget utilization per tenant
- [ ] Failure injection: kill Redis, stop Ollama, slow the large model; verify graceful degradation per requirement
- [ ] Security pass: API key auth, redacted logs, dependency audit (`pip-audit`), no secrets in git history
- [ ] Docs: `architecture.md` (diagram), `decisions.md` (ADRs), `evaluation.md` (methodology, limitations, threats to validity)
- [ ] Final report: results table, Pareto chart, per-category recommendations
- [ ] 2-minute demo recording: same workload through large-only vs. optimizer, live cost counter diverging

**Acceptance:** README opens with real results; a fresh clone reproduces them (or runs in mock mode); CI is green; coverage >= 80% on `gateway/`.

---

## 5. Evaluation methodology

- **Splits:** tune (40%) for thresholds, classifier training, and gate selection; test (60%) touched only for final numbers.
- **Quality scoring:** programmatic checkers wherever possible. LLM-as-judge only for open-ended items.
- **Judge protocol:** large model as judge, fixed rubric (correctness, completeness, faithfulness; 1 to 5), randomized A/B order, temperature 0. Hand-label 50 items and report judge-human agreement.
- **Repeat runs:** at least 3 runs per strategy; report mean and a bootstrap confidence interval for quality retention and cost.
- **Cost accounting:** include router overhead, embedding calls, wasted cascade attempts, compression calls, and judge calls excluded (judge is evaluation cost, not serving cost).
- **Latency accounting:** end to end at the client, p50/p95/p99; separate cold vs. warm cache; document hardware and concurrency.
- **Reporting:** one table per workload slice (overall, by category, by difficulty), one Pareto chart, one cost-per-task table for the agent suite.

### Final results table template

| Strategy | Cost / 1K req | Cost vs. large | p50 (ms) | p95 (ms) | Quality retention (95% CI) | Escalation | Cache hit | False-hit |
|---|---|---|---|---|---|---|---|---|
| Large only | | 0% | | | 100% | n/a | n/a | n/a |
| Small only | | | | | | n/a | n/a | n/a |
| Heuristic | | | | | | n/a | n/a | n/a |
| Classifier | | | | | | n/a | n/a | n/a |
| Cascade | | | | | | | n/a | n/a |
| RouteLLM (baseline) | | | | | | n/a | n/a | n/a |
| Cascade + cache + budgets | | | | | | | | |

---

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Semantic cache returns wrong answers | Scope keys, hard-negative tuning set, high threshold, TTL, report false-hit rate |
| Small local model is slow on CPU | State hardware; use a smaller or quantized model; report latency honestly; consider a hosted open-model endpoint as the "small" tier if no GPU |
| Router overhead cancels savings | Measure and include it; prefer heuristic or tiny classifier; cache router decisions per prompt hash |
| Cascade wastes spend on failed attempts | Count it; tune gate strictness; consider classifier-first hybrid |
| Judge bias or noise | Rubric, randomized order, human spot-check, programmatic checks first |
| Benchmark leakage or overfitting | Strict tune/test split, never tune on test, publish splits |
| Provider prices or behavior change | Config-driven prices with `pricing_as_of`, re-run script, verify provider caching docs before claiming savings |
| Nondeterminism | Temperature 0, multiple runs, report variance |
| Scope creep | Stretch items are explicitly marked; finish Phases 1 to 3 before anything optional |

---

## 7. Stretch goals (only after Phase 5)

- Hybrid router (classifier start tier plus cascade safety net)
- Online learning: log escalations and retrain the classifier periodically
- Speculative parallel call: fire both tiers, return the first acceptable answer, cancel the other (measure the cost trade-off)
- Multi-tenant admin API for budgets and routing policy
- vLLM with an LoRA-fine-tuned small model for one narrow task, compared against the base small model
- Plug the gateway behind the RAG-eval project as its LLM layer

---

## 8. Weekly checklist

| Week | Focus | Exit criterion |
|---|---|---|
| 0.5 | Scaffolding | `docker compose up` healthy, CI green |
| 1 | Baseline and workload | Large-only vs. small-only table committed |
| 2 | Routers | Pareto chart with all strategies on the test split |
| 3 | Cache and budgets | Hit and false-hit rates, budget demo, race test |
| 4 | Agent optimizations | Lower cost per completed task than large-only |
| 5 | Load, dashboard, publish | README with real results, demo video |

---

## 9. Publishing checklist

- [ ] README opens with results table, Pareto chart, 5-line quickstart
- [ ] Architecture diagram in `docs/`
- [ ] Raw results and scripts to regenerate every number
- [ ] Mock mode so anyone can run it without keys or GPU
- [ ] Demo video (2 minutes) and LinkedIn or blog post: "How I cut LLM costs by X% without hurting quality"
- [ ] CV line (fill with real numbers): *Built an LLM routing gateway (LiteLLM, Redis semantic cache, token budgets, cascade routing, LangGraph per-step routing) that reduced cost by X% and p50 latency by Y% at Z% quality retention across a 400-prompt benchmark.*
