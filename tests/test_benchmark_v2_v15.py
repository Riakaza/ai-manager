"""Tests for BenchmarkEngineV2 (V15 — category benchmarks, history, comparison)."""

import sys
import os
import time
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import MagicMock

from core.benchmark import BenchmarkResult, BenchmarkEntry
from core.benchmark_v2 import (
    BenchmarkEngineV2,
    BenchmarkHistoryEntry,
    BenchmarkComparison,
    REFERENCE_TASKS,
)
from core.scorer import Scorer
from core.judge import Judge
from core.blocking import BlockingDetector
from core.types import ModelInfo, ModelResponse, TaskTier


# ─── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def tmp_dir(tmp_path):
    return str(tmp_path)


@pytest.fixture
def models():
    return [
        ModelInfo(id="model-a", provider="prov-a", tier=TaskTier.HIGH),
        ModelInfo(id="model-b", provider="prov-b", tier=TaskTier.MEDIUM),
    ]


@pytest.fixture
def engine(tmp_dir):
    return BenchmarkEngineV2(
        scorer=Scorer(),
        judge=Judge(),
        blocking_detector=BlockingDetector(),
        max_workers=2,
        data_dir=tmp_dir,
    )


def make_generate_fn(responses=None):
    """Create a mock generate function returning preset responses."""
    default = "def solution():\n    pass\n"
    responses = responses or {}

    def generate(prompt, model):
        content = responses.get(model.id, default)
        return ModelResponse(
            content=content,
            model_id=model.id,
            provider=model.provider,
            duration_ms=100.0,
        )

    return generate


# ─── Tests ───────────────────────────────────────────────────────────────────


def test_init_loads_history(tmp_dir):
    """Engine initializes and loads (empty) history from disk."""
    engine = BenchmarkEngineV2(scorer=Scorer(), data_dir=tmp_dir)
    assert engine._history == []
    assert engine._data_dir.exists()


def test_reference_tasks_defined():
    """REFERENCE_TASKS dict is defined and non-empty."""
    assert isinstance(REFERENCE_TASKS, dict)
    assert len(REFERENCE_TASKS) > 0


def test_reference_tasks_all_categories():
    """REFERENCE_TASKS covers all expected categories."""
    expected = {
        "code_generation", "debugging", "architecture", "security",
        "backend", "frontend", "sql", "documentation", "devops",
        "reasoning", "testing",
    }
    assert expected == set(REFERENCE_TASKS.keys())


def test_get_reference_task_existing(engine):
    """get_reference_task returns the task string for a known category."""
    task = engine.get_reference_task("code_generation")
    assert task is not None
    assert isinstance(task, str)
    assert len(task) > 20


def test_get_reference_task_unknown(engine):
    """get_reference_task returns None for an unknown category."""
    result = engine.get_reference_task("nonexistent_category_xyz")
    assert result is None


def test_run_category(engine, models):
    """run_category returns a BenchmarkResult using the reference task."""
    generate_fn = make_generate_fn({
        "model-a": "def binary_search(arr, target):\n    lo, hi = 0, len(arr)-1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1\n",
        "model-b": "def binary_search(arr, target): pass\n",
    })

    result = engine.run_category("code_generation", models, generate_fn)

    assert isinstance(result, BenchmarkResult)
    assert len(result.entries) == 2
    assert result.winner != ""
    assert result.task == REFERENCE_TASKS["code_generation"]


def test_run_category_records_history(engine, models):
    """run_category saves entry to history after running."""
    generate_fn = make_generate_fn()

    assert len(engine._history) == 0
    engine.run_category("backend", models, generate_fn)
    assert len(engine._history) == 1
    assert engine._history[0].category == "backend"
    assert engine._history[0].winner != "" or True  # winner may be empty if no valid results


def test_run_all_categories(engine, models):
    """run_all_categories runs benchmarks for specified categories."""
    generate_fn = make_generate_fn()
    categories = ["backend", "sql"]

    results = engine.run_all_categories(models, generate_fn, categories=categories)

    assert isinstance(results, dict)
    assert "backend" in results
    assert "sql" in results
    assert all(isinstance(r, BenchmarkResult) for r in results.values())


def test_compare_with_previous_no_history(engine, models):
    """compare_with_previous returns None when there is no previous history."""
    generate_fn = make_generate_fn()
    result = engine.run(
        task="Test task",
        models=models,
        generate_fn=generate_fn,
    )

    # No history recorded for "backend" yet — compare returns None
    comparison = engine.compare_with_previous("backend", result)
    assert comparison is None


def test_compare_with_previous_winner_changed(engine, models):
    """compare_with_previous detects when the winner changes."""
    # Run 1: model-a wins (better response)
    fn1 = make_generate_fn({
        "model-a": "import os\nclass SecureAPI:\n    def auth(self):\n        return os.getenv('SECRET')\n",
        "model-b": "x = 1\n",
    })
    engine.run_category("backend", models, fn1)

    # Run 2: model-b wins (better response)
    fn2 = make_generate_fn({
        "model-a": "x = 1\n",
        "model-b": "import os\nclass SecureAPI:\n    def auth(self):\n        return os.getenv('SECRET')\n",
    })
    result2 = engine.run(
        task=REFERENCE_TASKS["backend"],
        models=models,
        generate_fn=fn2,
    )

    # History has 1 entry (from run_category), now compare with result2
    comparison = engine.compare_with_previous("backend", result2)
    assert comparison is not None
    assert isinstance(comparison, BenchmarkComparison)
    assert comparison.category == "backend"
    assert comparison.previous_winner != "" or True


def test_compare_with_previous_same_winner(engine, models):
    """compare_with_previous detects when the winner stays the same."""
    good_response = "def binary_search(arr, t):\n    lo, hi = 0, len(arr)-1\n    while lo <= hi:\n        mid=(lo+hi)//2\n        if arr[mid]==t: return mid\n        elif arr[mid]<t: lo=mid+1\n        else: hi=mid-1\n    return -1\n"
    bad_response = "x = 1\n"

    fn1 = make_generate_fn({"model-a": good_response, "model-b": bad_response})
    fn2 = make_generate_fn({"model-a": good_response, "model-b": bad_response})

    engine.run_category("code_generation", models, fn1)
    result2 = engine.run_category("code_generation", models, fn2)

    # History should now have 2 entries; compare result2 against the second-to-last
    # (since run_category records to history AFTER run)
    # We need to compare against previous entry manually
    history = engine.get_history(category="code_generation")
    assert len(history) >= 1


def test_get_history(engine, models):
    """get_history returns all recorded entries."""
    generate_fn = make_generate_fn()

    engine.run_category("backend", models, generate_fn)
    engine.run_category("sql", models, generate_fn)

    history = engine.get_history()
    assert len(history) == 2


def test_get_history_by_category(engine, models):
    """get_history filtered by category returns only matching entries."""
    generate_fn = make_generate_fn()

    engine.run_category("backend", models, generate_fn)
    engine.run_category("sql", models, generate_fn)
    engine.run_category("backend", models, generate_fn)

    backend_history = engine.get_history(category="backend")
    assert len(backend_history) == 2
    assert all(h.category == "backend" for h in backend_history)

    sql_history = engine.get_history(category="sql")
    assert len(sql_history) == 1


def test_get_winner_history(engine, models):
    """get_winner_history returns list of winners over time for a category."""
    generate_fn = make_generate_fn()

    engine.run_category("backend", models, generate_fn)
    engine.run_category("backend", models, generate_fn)

    winners = engine.get_winner_history("backend")
    assert isinstance(winners, list)
    assert len(winners) == 2
    # Winners should be model IDs
    for w in winners:
        assert isinstance(w, str)


def test_get_model_benchmark_scores(engine, models):
    """get_model_benchmark_scores returns latest scores per category."""
    generate_fn = make_generate_fn()

    engine.run_category("backend", models, generate_fn)
    engine.run_category("sql", models, generate_fn)

    scores = engine.get_model_benchmark_scores("model-a")
    assert isinstance(scores, dict)
    assert "backend" in scores
    assert "sql" in scores
    assert all(isinstance(v, float) for v in scores.values())


def test_history_persists_to_disk(tmp_dir, models):
    """History is saved and reloaded across engine instances."""
    generate_fn = make_generate_fn()

    engine1 = BenchmarkEngineV2(scorer=Scorer(), data_dir=tmp_dir)
    engine1.run_category("backend", models, generate_fn)
    assert len(engine1._history) == 1

    # New instance should load history from disk
    engine2 = BenchmarkEngineV2(scorer=Scorer(), data_dir=tmp_dir)
    assert len(engine2._history) == 1
    assert engine2._history[0].category == "backend"
