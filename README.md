# AI Manager

**Multi-provider AI orchestrator that automatically routes tasks to the best available model.**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Tests](https://img.shields.io/badge/tests-275%20passing-green)
![Coverage](https://img.shields.io/badge/coverage-91%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-purple)

## What is this?

When you have access to 10+ AI models across multiple providers, manually deciding which one to call is slow, expensive, and brittle. AI Manager solves this by automatically routing each task to the optimal model based on real-time health, performance history, and cost — then learning from every result.

## Features

- **Smart Routing** — Routes to the best model using health scores, rate limits, and historical performance
- **Multi-Armed Bandit Exploration** — UCB1, epsilon-greedy, and Thompson sampling to discover better models
- **4 Orchestration Modes** — Sequential, Debate, Specialization, Fallback
- **Auto-Critique Loop** — Scores responses and iterates until quality threshold is met
- **Multi-Dimensional Scoring** — Architecture, security, maintainability, readability, performance
- **MCP Server** — Works as a Model Context Protocol server for Claude Code
- **Zero-Config Extension** — Add new providers by editing `models.yaml` only
- **Cost Optimization** — Tracks spend and routes to cheaper models when quality allows

## Architecture

```
Request → Supervisor → SmartRouter → Provider
              ↓              ↓            ↓
         Planner     HealthMonitor    Generate
              ↓         RateLimiter       ↓
         CritiqueLoop  Exploration    Response
              ↓              ↓            ↓
          JudgeV2    CategoryRanking  Score & Learn
              ↓              ↓            ↓
         Report ← PerformanceMemory ← Metrics
```

## Orchestration Modes

| Mode | Description | Best for |
|------|-------------|----------|
| `sequential` | Single model, critique loop until quality passes | Most tasks |
| `debate` | Multiple models answer, best response wins | Complex reasoning |
| `specialization` | Route sub-tasks to specialist models | Multi-step projects |
| `fallback` | Try models in order until one succeeds | Reliability |

## Quick Start

```bash
# Clone
git clone https://github.com/Riakaza/ai-manager.git
cd ai-manager

# Install
pip install -r requirements.txt

# Configure
cp .env.example .env
# Add your API keys to .env

# Run as MCP server
python mcp_server.py
```

## Configuration

### Environment Variables

```env
GEMINI_API_KEY=your-key
OPENROUTER_API_KEY=your-key
# Add any provider keys you want to use
```

### Models (config/models.yaml)

Add or remove providers and models without touching code. Each model entry includes:
- Provider endpoint
- Rate limits (RPM/TPM)
- Cost per token
- Specialties and competencies

## Core Components

| Component | Description |
|-----------|-------------|
| `SmartRouterV2` | Intelligent routing combining health, limits, exploration |
| `ExplorationEngine` | Multi-armed bandit for model discovery |
| `HealthMonitor` | Tracks provider health, triggers cooldown |
| `RateLimiter` | Thread-safe sliding-window rate limiting |
| `CategoryRanking` | Real-time leaderboards per task category |
| `JudgeV2` | 5-dimension code quality scorer |
| `PerformanceMemoryV2` | Per-category aggregates with trend detection |
| `CritiqueLoop` | Auto-iteration until quality threshold |
| `CostOptimizer` | Smart cost/quality tradeoff routing |
| `BenchmarkEngineV2` | Category-specific benchmarks with history |

## Tests

```bash
pytest tests/ -v
```

275 tests, 91% coverage.

## License

MIT

## Author

Built by [@Riakaza](https://github.com/Riakaza)
