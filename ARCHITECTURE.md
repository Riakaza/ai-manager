# AI Manager V15 — Architecture Reference

## 1. System Overview

AI Manager V15 is a **Multi-Provider Intelligence** orchestration layer. Its job is to route any
coding or reasoning task to the best available AI model at the moment of execution, then learn
from every result so future routing decisions improve automatically.

**Problem it solves:** When you have access to 10+ models across 5+ providers, manually deciding
which model to call for a given task is slow, expensive, and brittle. V15 automates this with:

- Real-time health and rate-limit awareness (never call a model that will fail or throttle)
- Per-category performance leaderboards (use the model that has historically excelled at this task type)
- Multi-armed bandit exploration (periodically try alternatives to discover better models)
- Multi-dimensional code evaluation (score responses across architecture, security, maintainability, readability, performance)
- Zero-code provider extension (add a new provider by editing `models.yaml` only)

---

## 2. Component Map — V15 New Components

| Component | File | One-line Description |
|---|---|---|
| `ModelProfileRegistry` | `core/model_profile.py` | Stores competency, speed, cost, and specialty data per model; auto-creates defaults |
| `PerformanceMemoryV2` | `core/memory_v2.py` | Extends base memory with per-category aggregates, judge scores, and cost tracking |
| `CategoryRankingEngine` | `core/category_ranking.py` | Maintains real-time leaderboards per task category with TTL cache and trend detection |
| `SmartRouterV2` | `core/smart_router.py` | Intelligent router combining health, rate limits, exploration, and profile matching |
| `ExplorationEngine` | `core/exploration.py` | Multi-armed bandit (UCB1 / epsilon-greedy / Thompson) for model exploration vs exploitation |
| `ProviderFactory` | `core/provider_factory.py` | Creates provider instances from config; supports custom and OpenAI-compatible providers |
| `RateLimiter` | `core/rate_limiter.py` | Thread-safe sliding-window rate limiter with RPM/TPM/RPD limits and exponential backoff |
| `HealthMonitor` | `core/health_monitor.py` | Tracks provider health scores; triggers cooldown and probe-mode on repeated failures |
| `BenchmarkEngineV2` | `core/benchmark_v2.py` | Runs category-specific benchmark tasks, records history, and compares runs |
| `JudgeV2` | `core/judge_v2.py` | Heuristic code evaluator scoring 5 dimensions: architecture, security, maintainability, readability, performance |
| `EnhancedReportBuilder` | `core/enhanced_report.py` | Builds structured execution reports with ranking impact, exploration flags, and health data |
| `ObservabilityDashboardV2` | `core/observability_v2.py` | Advanced metrics: heatmaps, latency percentiles, distribution, cost/score timelines |

---

## 3. Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        models.yaml (config)                      │
└─────────────┬───────────────────────────────────────────────────┘
              │ Config loads
              ▼
┌─────────────────────────┐       ┌──────────────────────────────┐
│     ProviderFactory      │──────▶│  Provider Instances          │
│  (creates from config)   │       │  gemini / groq / openai /    │
└─────────────────────────┘       │  mistral / anthropic / etc.  │
                                   └──────────────────────────────┘

                  TASK SUBMISSION
                       │
                       ▼
          ┌────────────────────────┐
          │  TaskRequest (prompt)  │
          └────────────┬───────────┘
                       │
                       ▼
          ┌────────────────────────┐
          │  Supervisor            │  ← classifies category, tier,
          │  (classify task)       │    difficulty, complexity
          └────────────┬───────────┘
                       │
                       ▼
          ┌────────────────────────────────────────────────────────┐
          │                    SmartRouterV2                        │
          │                                                         │
          │  1. User override? ──────────────────────────┐         │
          │  2. Filter by HealthMonitor (skip unhealthy)  │         │
          │  3. Filter by RateLimiter (skip throttled)    │         │
          │  4. ExplorationEngine.select()  ──────────────┤         │
          │  5. Score candidates:                         │         │
          │     • history (PerformanceMemoryV2)           │         │
          │     • profile match (ModelProfileRegistry)    │         │
          │     • health score (HealthMonitor)            │         │
          │     • CategoryRanking position                │         │
          │     • speed / cost / quota / reliability      │         │
          │  6. Pick winner → SmartRoutingDecision ───────┘         │
          └────────────────────────┬───────────────────────────────┘
                                   │
                       ┌───────────┴──────────────┐
                       │  Provider generates       │
                       │  (API call)               │
                       └───────────┬──────────────┘
                                   │
                                   ▼
                       ┌────────────────────────┐
                       │  JudgeV2.evaluate()    │  ← 5-dimension heuristic
                       │  → JudgeV2Verdict      │    code analysis
                       └───────────┬────────────┘
                                   │
                                   ▼
                       ┌────────────────────────┐
                       │  PerformanceMemoryV2   │  ← records ExtendedPerformanceRecord
                       │  .record_extended()    │    (score, judge_score, tokens, cost)
                       └───────────┬────────────┘
                                   │
                                   ▼
                       ┌────────────────────────┐
                       │  CategoryRankingEngine │  ← leaderboard TTL cache invalidated,
                       │  (auto-updates cache)  │    next get_leaderboard() recomputes
                       └───────────┬────────────┘
                                   │
                                   ▼
                       ┌────────────────────────┐
                       │  EnhancedReportBuilder │  ← assembles full execution report
                       │  → EnhancedExecution   │    (model choice, score, rank, health)
                       │    Report              │
                       └───────────┬────────────┘
                                   │
                                   ▼
                       ┌────────────────────────┐
                       │  HealthMonitor         │  ← record_success / record_error
                       │  .record_success/error │    updates health score for next call
                       └────────────────────────┘

   ┌──────────────────────────────────────────────────────────────┐
   │  ObservabilityDashboardV2  (reads all data, no writes)       │
   │  heatmap / percentiles / distribution / timelines            │
   └──────────────────────────────────────────────────────────────┘

   ┌──────────────────────────────────────────────────────────────┐
   │  BenchmarkEngineV2  (periodic, out-of-band)                  │
   │  REFERENCE_TASKS per category → run → record history →       │
   │  compare_with_previous() → update CategoryRankingEngine      │
   └──────────────────────────────────────────────────────────────┘
```

---

## 4. Data Flow — Step by Step

When a task is submitted via `orchestrator.run(prompt)`:

1. **Supervisor classifies** — detects category (`code_generation`, `debugging`, etc.), tier (`HIGH/MEDIUM/LOW`), complexity, and difficulty from the prompt.

2. **SmartRouterV2 selects model** — filters available models by health and rate limits, optionally defers to `ExplorationEngine` for a bandit-selected alternative, then scores all remaining candidates using 8 weighted factors and picks the highest scorer. Returns a `SmartRoutingDecision` with the winner, alternatives, health status, and whether this is an exploration run.

3. **Provider generates** — the winning model's provider (obtained from `ProviderFactory`) receives the prompt and returns a `ModelResponse`.

4. **JudgeV2 evaluates** — the response code is analyzed heuristically across 5 dimensions. Produces a `JudgeV2Verdict` with per-dimension scores (0-100), strengths, weaknesses, risks, and improvement suggestions.

5. **PerformanceMemoryV2 records** — an `ExtendedPerformanceRecord` is written to disk (JSONL) and the in-memory category cache is updated. This record carries: model_id, category, score, judge_score, duration_ms, tokens, estimated_cost, success flag.

6. **CategoryRankingEngine updates** — the TTL cache for the affected category is invalidated. The next call to `get_leaderboard(category)` will recompute rankings using the composite formula: `avg_score * 0.4 + success_rate * 100 * 0.3 + speed_score * 0.1 + confidence * 100 * 0.2`.

7. **EnhancedReportBuilder assembles** — the builder combines task info, model selection metadata, execution results, judge verdict, ranking position, rank impact delta, and provider health into an `EnhancedExecutionReport` and renders it.

8. **HealthMonitor updated** — `record_success(latency_ms)` or `record_error(is_timeout)` adjusts the health score (+5 per success, -15/-20 per error/timeout). If health drops below 30, an exponential cooldown is triggered.

---

## 5. Adding a New Provider

No Python code required. Two steps only:

**Step 1 — Add to `config/models.yaml`:**
```yaml
providers:
  myprovider:
    enabled: true
    base_url: "https://api.myprovider.com/v1"  # OpenAI-compatible endpoint
    models:
      - id: "my-model-7b"
        tier: "LOW"
        description: "Fast small model"
      - id: "my-model-70b"
        tier: "HIGH"
        description: "Large reasoning model"
```

**Step 2 — Set API key as environment variable:**
```bash
export MYPROVIDER_API_KEY="sk-..."
```

The `ProviderFactory` auto-detects the `base_url` field, creates an `OpenAICompatProvider` instance, and registers all models in the `ModelRegistry`. `HealthMonitor`, `RateLimiter`, and `ModelProfileRegistry` auto-configure defaults for the new models.

For providers with non-OpenAI-compatible APIs (like Gemini), register a custom class:
```python
factory.register_type("myprovider", MyCustomProvider)
```

---

## 6. Configuration Reference (`config/models.yaml`)

| Section | Purpose | Key Fields |
|---|---|---|
| `providers.<name>.enabled` | Toggle provider on/off | `true` / `false` |
| `providers.<name>.base_url` | OpenAI-compatible API base URL | `https://...` |
| `providers.<name>.models[].id` | Model identifier (must be unique globally) | string |
| `providers.<name>.models[].tier` | Cost/quality tier: `HIGH`, `MEDIUM`, `LOW` | enum |
| `providers.<name>.models[].description` | Human-readable description | string |
| `profiles.<model_id>` | Optional explicit model profile override | see below |
| `profiles.<model_id>.roles` | Per-role competency scores (0-100) | dict |
| `profiles.<model_id>.specialties` | List of specialty strings | list |
| `profiles.<model_id>.speed_score` | Speed score 1-100 | int |
| `profiles.<model_id>.estimated_cost_per_1k_tokens` | Cost in USD | float |

**Valid roles for profiles:** `code_generation`, `debugging`, `architecture`, `reasoning`, `writing`, `frontend`, `backend`, `sql`, `tests`, `security`, `devops`, `documentation`

---

## 7. Design Principles

- **Open/Closed** — Add providers without modifying existing code. `ProviderFactory` and `SmartRouterV2` discover new providers at startup.
- **Single Responsibility** — Each V15 component owns exactly one concern (health, rate limits, exploration, ranking, etc.).
- **Dependency Injection** — `SmartRouterV2` accepts `HealthMonitor`, `RateLimiter`, and `ExplorationEngine` as optional constructor parameters; all have sensible neutral defaults when absent.
- **Graceful Degradation** — If all models fail health or rate-limit filters, `SmartRouterV2` falls back to quota-only filtering, then to any available model rather than raising.
- **Immutable Records** — `PerformanceMemoryV2` appends JSONL records; nothing is ever modified or deleted. Rankings are derived views.
- **Thread Safety** — `HealthMonitor`, `RateLimiter`, and `ExplorationEngine` all use `threading.Lock` to be safe for concurrent orchestrator instances.

---

## 8. Component Details

### ModelProfileRegistry (`core/model_profile.py`)
- **Responsibility:** Stores and serves model metadata (competency per role, speed, cost, specialties).
- **Key classes:** `ModelProfile` (dataclass), `ModelProfileRegistry`
- **Dependencies:** `Config`, `PerformanceMemory` (optional, for history enrichment)
- **Public API:** `get_profile(model_id)`, `get_profiles_by_role(role, min_competence)`, `get_profiles_by_specialty(specialty)`, `enrich_from_history(model_id)`, `to_json(model_id)`

### PerformanceMemoryV2 (`core/memory_v2.py`)
- **Responsibility:** Persists execution results with V2 fields (judge score, tokens, cost) and maintains per-category aggregates.
- **Key classes:** `ExtendedPerformanceRecord`, `ModelCategoryStats`, `PerformanceMemoryV2`
- **Dependencies:** `PerformanceMemory` (base class)
- **Public API:** `record_extended(entry)`, `get_category_stats(model_id, category)`, `get_category_ranking(category)`, `get_top_model_for_category(category)`, `get_global_stats(model_id)`, `get_confidence(model_id, category)`

### CategoryRankingEngine (`core/category_ranking.py`)
- **Responsibility:** Real-time per-category leaderboards with 60s TTL cache and trend detection.
- **Key classes:** `RankedModel`, `CategoryLeaderboard`, `CategoryRankingEngine`
- **Dependencies:** `PerformanceMemoryV2`
- **Public API:** `get_leaderboard(category)`, `get_best_model(category)`, `get_model_rank(model_id, category)`, `get_all_rankings()`, `get_ranking_delta(model_id, category, new_score)`, `get_summary()`
- **Ranking formula:** `avg_score * 0.4 + success_rate * 100 * 0.3 + speed_score * 0.1 + confidence * 100 * 0.2`

### SmartRouterV2 (`core/smart_router.py`)
- **Responsibility:** Intelligent model selection integrating all V15 signals.
- **Key classes:** `SmartRoutingDecision`, `SmartRouterV2`
- **Dependencies:** `Config`, `ModelRegistry`, `PerformanceMemory`, `HealthMonitor`, `RateLimiter`, `ExplorationEngine`
- **Public API:** `route_smart(request)` → `SmartRoutingDecision`, `get_available_models()`, `get_excluded_models()`
- **Weights:** history 25%, expertise 20%, reliability 12%, health 10%, profile_match 10%, speed 8%, cost 8%, quota 7%

### ExplorationEngine (`core/exploration.py`)
- **Responsibility:** Multi-armed bandit that balances using the known best model vs. trying alternatives.
- **Key classes:** `ArmStats`, `ExplorationDecision`, `ExplorationEngine`
- **Dependencies:** None (standalone)
- **Strategies:** `UCB1` (default), `EPSILON_GREEDY`, `THOMPSON_SAMPLING`
- **Public API:** `register_arm(model_id, provider)`, `select(category, exclude)`, `update(model_id, reward, success)`, `get_exploration_rate()`, `get_ranking()`

### ProviderFactory (`core/provider_factory.py`)
- **Responsibility:** Instantiates provider objects from config; validates API keys and model IDs at startup.
- **Key classes:** `ProviderFactory`
- **Dependencies:** `Config`, `BaseProvider`
- **Public API:** `register_type(name, class)`, `create(provider_name)`, `create_all()`, `get_provider(name)`, `validate_config()`, `reload()`

### RateLimiter (`core/rate_limiter.py`)
- **Responsibility:** Enforces RPM, TPM, and RPD limits with sliding windows; applies exponential backoff after rate-limit errors.
- **Key classes:** `RateLimitConfig`, `RateLimitStatus`, `RateLimiter`
- **Dependencies:** None (standalone)
- **Public API:** `configure(provider, model_id, config)`, `check(provider, model_id)` → `RateLimitStatus`, `record_request(provider, model_id, tokens)`, `record_error(provider, model_id, is_rate_limit)`, `get_metrics()`

### HealthMonitor (`core/health_monitor.py`)
- **Responsibility:** Tracks health score per provider/model; triggers cooldown on repeated failures; manages probe mode for recovery.
- **Key classes:** `HealthConfig`, `ProviderHealth`, `HealthMonitor`
- **Dependencies:** None (standalone)
- **Health levels:** `HEALTHY` (70-100), `DEGRADED` (30-70), `UNHEALTHY` (0-30)
- **Public API:** `configure(provider, model_id, config)`, `record_success(provider, model_id, latency_ms)`, `record_error(provider, model_id, error, is_timeout)`, `get_health(provider, model_id)`, `is_model_available(provider, model_id)`, `get_summary()`

### BenchmarkEngineV2 (`core/benchmark_v2.py`)
- **Responsibility:** Runs standardized reference tasks per category, records history, and compares runs.
- **Key classes:** `BenchmarkHistoryEntry`, `BenchmarkComparison`, `BenchmarkEngineV2`
- **Dependencies:** `BenchmarkEngine` (base), `Scorer`, `Judge`, `BlockingDetector`
- **Reference tasks:** 11 categories with fixed canonical prompts (code_generation, debugging, architecture, security, backend, frontend, sql, documentation, devops, reasoning, testing)
- **Public API:** `run_category(category, models, generate_fn)`, `run_all_categories(models, generate_fn)`, `compare_with_previous(category, result)`, `get_history(category, limit)`, `get_model_benchmark_scores(model_id)`

### JudgeV2 (`core/judge_v2.py`)
- **Responsibility:** Heuristic static analysis of generated code across 5 quality dimensions.
- **Key classes:** `DimensionScore`, `JudgeV2Verdict`, `JudgeV2`
- **Dependencies:** None (pure Python, no AI calls)
- **Dimensions:** architecture (25%), security (25%), maintainability (20%), readability (15%), performance (15%)
- **Public API:** `evaluate(code, task, context)` → `JudgeV2Verdict`, `evaluate_dimension(code, dimension, task)`
- **Verdicts:** `accept` (>=70), `improve` (40-70), `reject` (<40)

### EnhancedReportBuilder (`core/enhanced_report.py`)
- **Responsibility:** Builds structured execution reports; formats as compact ASCII box or JSON dict.
- **Key classes:** `EnhancedExecutionReport`, `EnhancedReportBuilder`
- **Dependencies:** `JudgeV2Verdict`
- **Public API (builder pattern):** `set_task()`, `set_model_selection()`, `set_execution()`, `set_judge_verdict()`, `set_provider_health()`, `set_ranking_info()`, `build()`, `format_compact(report)`, `format_json(report)`

### ObservabilityDashboardV2 (`core/observability_v2.py`)
- **Responsibility:** Read-only aggregation of all system metrics for monitoring and export.
- **Key classes:** `AdvancedMetrics`, `ObservabilityDashboardV2`
- **Dependencies:** `ObservabilityDashboard` (base), `PerformanceMemory`, `MetricsCollector`, `ModelRegistry`
- **Public API:** `get_advanced_metrics()`, `get_heatmap()`, `get_latency_percentiles()`, `get_model_distribution()`, `get_top_models(n)`, `get_top_models_for_category(category, n)`, `get_cost_timeline()`, `get_score_timeline()`, `export_advanced_json(path)`

---

## 9. Testing

**Philosophy:** Each V15 component has a dedicated test file. Tests cover unit behavior, edge cases, and integration between components. The naming convention is `test_<component>_v15.py`.

**Run all tests:**
```bash
cd C:\Users\jaoua\ai-manager
python -m pytest tests/ -v
```

**Run only V15 tests:**
```bash
python -m pytest tests/ -k "v15" -v
```

**Run a single component:**
```bash
python -m pytest tests/test_smart_router_v15.py -v
```

**Coverage target:** 91%+ (275 tests across 16 components as of last run)

**V15 test files:**
- `test_model_profile_v15.py` — profile creation, enrichment, registry queries
- `test_memory_v2_v15.py` — extended records, category cache, confidence scores
- `test_category_ranking_v15.py` — leaderboard computation, TTL, trend detection
- `test_smart_router_v15.py` — routing decisions, filter logic, scoring weights
- `test_exploration_v15.py` — UCB1, epsilon-greedy, Thompson sampling, update
- `test_provider_factory_v15.py` — creation, validation, type detection
- `test_rate_limiter_v15.py` — sliding windows, backoff, RPM/TPM/RPD limits
- `test_health_monitor_v15.py` — health decay, cooldown, probe mode
- `test_benchmark_v2_v15.py` — category runs, history, comparison
- `test_judge_v2_v15.py` — all 5 dimensions, bug detection, verdict thresholds
- `test_enhanced_report_v15.py` — builder API, compact format, JSON export
- `test_observability_v2_v15.py` — heatmap, percentiles, distribution, export

---

## 10. File Structure

```
ai-manager/
├── main.py                     # Entry point
├── orchestrator.py             # Top-level orchestration loop
├── mcp_server.py               # MCP server (Claude Code integration)
├── requirements.txt
├── ARCHITECTURE.md             # This file
├── CLAUDE.md                   # Claude Code instructions
│
├── config/
│   ├── models.yaml             # Provider and model configuration
│   └── scoring.yaml            # Scoring profiles
│
├── core/                       # All orchestration logic
│   ├── types.py                # Shared dataclasses and enums
│   ├── config.py               # Config loader (reads models.yaml)
│   ├── registry.py             # ModelRegistry (model lookup, quota tracking)
│   ├── memory.py               # Base PerformanceMemory (JSONL persistence)
│   ├── memory_v2.py            # [V15] Extended memory with category aggregates
│   ├── model_profile.py        # [V15] ModelProfileRegistry
│   ├── category_ranking.py     # [V15] CategoryRankingEngine
│   ├── router.py               # Base TaskRouter
│   ├── smart_router.py         # [V15] SmartRouterV2
│   ├── exploration.py          # [V15] Multi-armed bandit ExplorationEngine
│   ├── provider_factory.py     # [V15] ProviderFactory
│   ├── rate_limiter.py         # [V15] RateLimiter
│   ├── health_monitor.py       # [V15] HealthMonitor
│   ├── judge.py                # Base Judge
│   ├── judge_v2.py             # [V15] JudgeV2 (5-dimension evaluator)
│   ├── benchmark.py            # Base BenchmarkEngine
│   ├── benchmark_v2.py         # [V15] BenchmarkEngineV2
│   ├── enhanced_report.py      # [V15] EnhancedReportBuilder
│   ├── observability.py        # Base ObservabilityDashboard
│   ├── observability_v2.py     # [V15] ObservabilityDashboardV2
│   ├── supervisor.py           # Task classification
│   ├── scorer.py               # Response scoring
│   ├── metrics.py              # MetricsCollector
│   ├── report.py               # Base report
│   ├── blocking.py             # BlockingDetector
│   ├── planner.py              # Task planner
│   ├── plan_executor.py        # Plan execution
│   ├── self_improve.py         # Self-improvement loop
│   ├── critique_loop.py        # Critique and revision
│   ├── collaboration.py        # Multi-model collaboration
│   ├── cost_optimizer.py       # Cost optimization
│   ├── decision.py             # Decision engine
│   ├── prompt_builder.py       # Prompt construction
│   └── validator.py            # Response validation
│
├── providers/
│   ├── base.py                 # BaseProvider (abstract)
│   ├── gemini_provider.py      # Gemini (custom SDK)
│   └── openai_compat.py        # OpenAI-compatible (any base_url)
│
├── tests/                      # Pytest test suite (275 tests)
│   ├── test_*_v15.py           # V15 component tests (12 files)
│   └── test_*.py               # Legacy component tests
│
└── data/                       # Runtime data (auto-created)
    ├── performance.jsonl       # Execution history
    └── benchmark_history.jsonl # Benchmark run history
```
