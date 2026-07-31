"""Benchmark V2 — category-specific benchmarks with ranking integration.

Extends BenchmarkEngine to:
- Define standard reference tasks per category
- Run category-specific benchmarks
- Auto-update rankings after benchmark
- Store benchmark history
- Compare across runs
"""

import logging
import time
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Callable

from core.benchmark import BenchmarkEngine, BenchmarkResult, BenchmarkEntry
from core.types import ModelInfo, ModelResponse
from core.scorer import Scorer
from core.judge import Judge
from core.blocking import BlockingDetector

logger = logging.getLogger("orchestrator.benchmark_v2")


# Standard reference tasks for each category
REFERENCE_TASKS: dict = {
    "code_generation": "Create a Python function that implements a binary search on a sorted list. Include type hints, docstring, and handle edge cases (empty list, element not found).",
    "debugging": "Find and fix the bug in this code:\n```python\ndef merge_sorted(a, b):\n    result = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            result.append(a[i])\n            i += 1\n        else:\n            result.append(b[j])\n            j += 1\n    return result\n```",
    "architecture": "Design a plugin system architecture for a Python application. Show the base class, registration mechanism, and loading logic. Use ABC and follow SOLID principles.",
    "security": "Implement a secure password hashing utility in Python using bcrypt or argon2. Include: hash function, verify function, and strength validation. Handle all edge cases.",
    "backend": "Create a FastAPI endpoint that handles user registration with: email validation, password hashing, duplicate checking, and proper error responses. Include Pydantic models.",
    "frontend": "Create a React component (TypeScript) for a search input with debounce (300ms), loading state, and results dropdown. Use hooks and proper types.",
    "sql": "Write SQL queries for an e-commerce database: 1) Top 10 customers by total spend in last 30 days, 2) Products that have never been ordered, 3) Monthly revenue trend for the past year.",
    "documentation": "Write comprehensive API documentation for a user authentication endpoint (POST /auth/login) including: description, parameters, request/response examples, error codes, and rate limiting info.",
    "devops": "Write a Dockerfile for a Python FastAPI application with: multi-stage build, non-root user, health check, proper caching of pip install, and production-ready configuration.",
    "reasoning": "Analyze the time and space complexity of this algorithm and suggest an optimization:\n```python\ndef find_pairs(arr, target):\n    pairs = []\n    for i in range(len(arr)):\n        for j in range(i+1, len(arr)):\n            if arr[i] + arr[j] == target:\n                pairs.append((arr[i], arr[j]))\n    return pairs\n```",
    "testing": "Write a comprehensive pytest test suite for a UserService class that has: create_user, get_user, update_user, delete_user methods. Include fixtures, parametrize, mocking, and edge cases.",
}


@dataclass
class BenchmarkHistoryEntry:
    """One benchmark run recorded in history."""
    timestamp: float
    category: str
    models_tested: list = field(default_factory=list)
    winner: str = ""
    scores: dict = field(default_factory=dict)    # model_id -> score
    durations: dict = field(default_factory=dict)  # model_id -> duration_ms


@dataclass
class BenchmarkComparison:
    """Comparison between two benchmark runs."""
    category: str
    previous_winner: str
    current_winner: str
    winner_changed: bool
    score_deltas: dict = field(default_factory=dict)   # model_id -> delta
    new_models: list = field(default_factory=list)
    removed_models: list = field(default_factory=list)


class BenchmarkEngineV2(BenchmarkEngine):
    """Extended benchmark engine with category support and history.

    Usage:
        engine = BenchmarkEngineV2(scorer, judge, blocker, data_dir="data")

        # Run benchmark for a category
        result = engine.run_category("code_generation", models, generate_fn)

        # Run all categories
        results = engine.run_all_categories(models, generate_fn)

        # Compare with previous run
        comparison = engine.compare_with_previous("code_generation", result)
    """

    def __init__(
        self,
        scorer: Scorer,
        judge: Optional[Judge] = None,
        blocking_detector: Optional[BlockingDetector] = None,
        max_workers: int = 4,
        data_dir: Optional[str] = None,
    ):
        super().__init__(scorer, judge, blocking_detector, max_workers)
        self._data_dir = Path(data_dir) if data_dir else Path(__file__).parent.parent / "data"
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._history_file = self._data_dir / "benchmark_history.jsonl"
        self._history: list = []
        self._load_history()

    def run_category(
        self,
        category: str,
        models: list,
        generate_fn: Callable,
        mode: str = "sequential",
    ) -> BenchmarkResult:
        """Run benchmark for a specific category using the reference task.

        Uses REFERENCE_TASKS[category] as the task.
        Records result in history.
        """
        task = REFERENCE_TASKS.get(category, f"General task for category: {category}")

        logger.info("[BENCHMARK_V2] Running category benchmark: %s", category)

        result = self.run(
            task=task,
            models=models,
            generate_fn=generate_fn,
            mode=mode,
            scoring_profile="default",
        )

        self._record_history(category, result)
        return result

    def run_all_categories(
        self,
        models: list,
        generate_fn: Callable,
        categories: Optional[list] = None,
        mode: str = "sequential",
    ) -> dict:
        """Run benchmarks for all (or specified) categories."""
        target_categories = categories or list(REFERENCE_TASKS.keys())
        results = {}

        for category in target_categories:
            try:
                result = self.run_category(category, models, generate_fn, mode=mode)
                results[category] = result
            except Exception as e:
                logger.warning("[BENCHMARK_V2] Failed category %s: %s", category, e)

        return results

    def get_reference_task(self, category: str) -> Optional[str]:
        """Get the reference task for a category."""
        return REFERENCE_TASKS.get(category)

    def compare_with_previous(self, category: str, current: BenchmarkResult) -> Optional[BenchmarkComparison]:
        """Compare current result with the most recent previous run for this category."""
        # Get all history entries for this category
        category_history = [h for h in self._history if h.category == category]

        if not category_history:
            return None

        # Most recent previous entry (last in history, since current is not yet recorded
        # at call time, or we look for the second-to-last after recording)
        previous = category_history[-1]

        current_scores = {e.model_id: e.score for e in current.entries}
        prev_scores = previous.scores

        # Calculate deltas for models that appear in both runs
        score_deltas = {}
        for model_id, curr_score in current_scores.items():
            if model_id in prev_scores:
                score_deltas[model_id] = round(curr_score - prev_scores[model_id], 1)

        new_models = [m for m in current_scores if m not in prev_scores]
        removed_models = [m for m in prev_scores if m not in current_scores]

        winner_changed = previous.winner != current.winner

        return BenchmarkComparison(
            category=category,
            previous_winner=previous.winner,
            current_winner=current.winner,
            winner_changed=winner_changed,
            score_deltas=score_deltas,
            new_models=new_models,
            removed_models=removed_models,
        )

    def get_history(self, category: Optional[str] = None, limit: int = 20) -> list:
        """Get benchmark history, optionally filtered by category."""
        history = self._history
        if category:
            history = [h for h in history if h.category == category]
        return history[-limit:]

    def get_winner_history(self, category: str) -> list:
        """Get list of winners for a category over time."""
        entries = [h for h in self._history if h.category == category]
        return [h.winner for h in entries]

    def get_model_benchmark_scores(self, model_id: str) -> dict:
        """Get a model's most recent benchmark score for each category."""
        # Iterate history in order; keep the latest score per category for this model
        latest: dict = {}
        for entry in self._history:
            if model_id in entry.scores:
                latest[entry.category] = entry.scores[model_id]
        return latest

    def _record_history(self, category: str, result: BenchmarkResult) -> None:
        """Save benchmark result to history."""
        entry = BenchmarkHistoryEntry(
            timestamp=time.time(),
            category=category,
            models_tested=[e.model_id for e in result.entries],
            winner=result.winner,
            scores={e.model_id: e.score for e in result.entries},
            durations={e.model_id: e.duration_ms for e in result.entries},
        )
        self._history.append(entry)
        self._save_history_entry(entry)

    def _load_history(self) -> None:
        """Load benchmark history from disk."""
        self._history = []
        if not self._history_file.exists():
            return

        try:
            with open(self._history_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        entry = BenchmarkHistoryEntry(
                            timestamp=data.get("timestamp", 0.0),
                            category=data.get("category", ""),
                            models_tested=data.get("models_tested", []),
                            winner=data.get("winner", ""),
                            scores=data.get("scores", {}),
                            durations=data.get("durations", {}),
                        )
                        self._history.append(entry)
                    except (json.JSONDecodeError, TypeError, KeyError):
                        continue
        except OSError:
            pass

    def _save_history_entry(self, entry: BenchmarkHistoryEntry) -> None:
        """Append one entry to history file."""
        try:
            self._data_dir.mkdir(parents=True, exist_ok=True)
            with open(self._history_file, "a", encoding="utf-8") as f:
                data = {
                    "timestamp": entry.timestamp,
                    "category": entry.category,
                    "models_tested": entry.models_tested,
                    "winner": entry.winner,
                    "scores": entry.scores,
                    "durations": entry.durations,
                }
                f.write(json.dumps(data) + "\n")
        except OSError as e:
            logger.warning("[BENCHMARK_V2] Failed to save history: %s", e)
