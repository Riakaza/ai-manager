"""Tests for PerformanceMemoryV2 and ExtendedPerformanceRecord (V15)."""

import time
import tempfile
import os
import pytest

from core.memory import PerformanceRecord
from core.memory_v2 import (
    ExtendedPerformanceRecord,
    ModelCategoryStats,
    PerformanceMemoryV2,
)


# ─── Helpers ────────────────────────────────────────────────────────────────


def make_record(
    model_id: str = "model-a",
    provider: str = "gemini",
    category: str = "code_generation",
    score: float = 80.0,
    success: bool = True,
    duration_ms: float = 1000.0,
    iterations: int = 1,
    judge_score: float = 0.0,
    tokens_in: int = 0,
    tokens_out: int = 0,
    estimated_cost: float = 0.0,
) -> ExtendedPerformanceRecord:
    return ExtendedPerformanceRecord(
        timestamp=time.time(),
        model_id=model_id,
        provider=provider,
        task_category=category,
        task_difficulty="medium",
        score=score,
        duration_ms=duration_ms,
        iterations=iterations,
        success=success,
        mode_used="sequential",
        judge_score=judge_score,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        estimated_cost=estimated_cost,
    )


def make_memory(tmp_dir: str) -> PerformanceMemoryV2:
    return PerformanceMemoryV2(data_dir=tmp_dir)


# ─── ExtendedPerformanceRecord tests ────────────────────────────────────────


def test_extended_record_defaults():
    rec = ExtendedPerformanceRecord(
        timestamp=time.time(),
        model_id="m",
        provider="p",
        task_category="code",
        task_difficulty="easy",
        score=70.0,
        duration_ms=500.0,
        iterations=1,
        success=True,
        mode_used="sequential",
    )
    assert rec.judge_score == 0.0
    assert rec.tokens_in == 0
    assert rec.tokens_out == 0
    assert rec.estimated_cost == 0.0
    assert rec.user_feedback is None
    assert rec.blocking_count == 0
    assert rec.task_id != ""  # uuid generated


def test_extended_record_custom_fields():
    rec = ExtendedPerformanceRecord(
        timestamp=time.time(),
        model_id="m",
        provider="p",
        task_category="code",
        task_difficulty="easy",
        score=70.0,
        duration_ms=500.0,
        iterations=1,
        success=True,
        mode_used="sequential",
        judge_score=85.0,
        tokens_in=100,
        tokens_out=200,
        estimated_cost=0.05,
        user_feedback="good",
        blocking_count=2,
    )
    assert rec.judge_score == 85.0
    assert rec.tokens_in == 100
    assert rec.tokens_out == 200
    assert rec.estimated_cost == 0.05
    assert rec.user_feedback == "good"
    assert rec.blocking_count == 2


def test_extended_record_is_subclass():
    rec = make_record()
    assert isinstance(rec, PerformanceRecord)
    assert isinstance(rec, ExtendedPerformanceRecord)


# ─── record_extended / storage tests ────────────────────────────────────────


def test_record_extended_stores_data():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        rec = make_record(model_id="model-a", category="code_generation", score=90.0)
        mem.record_extended(rec)

        assert len(mem._records) == 1
        assert mem._records[0].model_id == "model-a"


def test_record_extended_persists_to_disk():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        rec = make_record(model_id="model-a")
        mem.record_extended(rec)

        # Re-open — should reload from disk
        mem2 = PerformanceMemoryV2(data_dir=tmp)
        assert len(mem2._records) == 1


# ─── get_category_stats tests ────────────────────────────────────────────────


def test_get_category_stats_empty():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        result = mem.get_category_stats("model-x", "code_generation")
        assert result is None


def test_get_category_stats_with_data():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        mem.record_extended(make_record(model_id="model-a", category="code_generation"))
        stats = mem.get_category_stats("model-a", "code_generation")
        assert stats is not None
        assert stats.model_id == "model-a"
        assert stats.category == "code_generation"
        assert stats.total_tasks == 1


def test_get_category_stats_computes_averages():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        mem.record_extended(make_record(model_id="m", category="code", score=60.0, duration_ms=1000.0))
        mem.record_extended(make_record(model_id="m", category="code", score=80.0, duration_ms=2000.0))
        stats = mem.get_category_stats("m", "code")
        assert stats is not None
        assert stats.total_tasks == 2
        assert abs(stats.average_score - 70.0) < 0.01
        assert abs(stats.average_time_ms - 1500.0) < 0.01


# ─── success/failure rate tests ─────────────────────────────────────────────


def test_success_rate_computation():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        mem.record_extended(make_record(model_id="m", category="c", success=True))
        mem.record_extended(make_record(model_id="m", category="c", success=True))
        mem.record_extended(make_record(model_id="m", category="c", success=False))
        stats = mem.get_category_stats("m", "c")
        assert abs(stats.success_rate - 2 / 3) < 0.01


def test_failure_rate_computation():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        mem.record_extended(make_record(model_id="m", category="c", success=True))
        mem.record_extended(make_record(model_id="m", category="c", success=False))
        mem.record_extended(make_record(model_id="m", category="c", success=False))
        stats = mem.get_category_stats("m", "c")
        assert abs(stats.failure_rate - 2 / 3) < 0.01


# ─── confidence_score tests ──────────────────────────────────────────────────


def test_confidence_score():
    stats = ModelCategoryStats(model_id="m", category="c")
    # zero tasks → 0
    assert stats.confidence_score == 0.0

    # 10 tasks, all success, avg_score=80 → max confidence
    stats.total_tasks = 10
    stats.success_count = 10
    stats.total_score = 800.0
    assert abs(stats.confidence_score - 1.0) < 0.01

    # 5 tasks (half of 10), all success, avg_score=80 → 0.5
    stats2 = ModelCategoryStats(model_id="m", category="c")
    stats2.total_tasks = 5
    stats2.success_count = 5
    stats2.total_score = 400.0
    assert abs(stats2.confidence_score - 0.5) < 0.01


# ─── get_model_categories tests ─────────────────────────────────────────────


def test_get_model_categories():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        mem.record_extended(make_record(model_id="m", category="code"))
        mem.record_extended(make_record(model_id="m", category="sql"))
        mem.record_extended(make_record(model_id="m", category="code"))  # duplicate
        cats = mem.get_model_categories("m")
        assert set(cats) == {"code", "sql"}


# ─── get_category_ranking tests ─────────────────────────────────────────────


def test_get_category_ranking():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        for _ in range(3):
            mem.record_extended(make_record(model_id="model-a", category="code", score=90.0, success=True))
        for _ in range(3):
            mem.record_extended(make_record(model_id="model-b", category="code", score=60.0, success=True))

        ranking = mem.get_category_ranking("code", min_tasks=3)
        assert len(ranking) == 2
        # model-a should be first (higher score)
        assert ranking[0].model_id == "model-a"


def test_get_category_ranking_min_tasks():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        # model-a: 3 tasks (meets min)
        for _ in range(3):
            mem.record_extended(make_record(model_id="model-a", category="code", score=80.0))
        # model-b: 2 tasks (below min)
        for _ in range(2):
            mem.record_extended(make_record(model_id="model-b", category="code", score=80.0))

        ranking = mem.get_category_ranking("code", min_tasks=3)
        model_ids = [s.model_id for s in ranking]
        assert "model-a" in model_ids
        assert "model-b" not in model_ids


# ─── get_top_model_for_category tests ───────────────────────────────────────


def test_get_top_model_for_category():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        for _ in range(3):
            mem.record_extended(make_record(model_id="best-model", category="code", score=95.0, success=True))
        for _ in range(3):
            mem.record_extended(make_record(model_id="other-model", category="code", score=65.0, success=True))

        top = mem.get_top_model_for_category("code", min_tasks=3)
        assert top == "best-model"


# ─── get_global_stats tests ─────────────────────────────────────────────────


def test_get_global_stats():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        mem.record_extended(make_record(model_id="m", category="code", score=80.0))
        mem.record_extended(make_record(model_id="m", category="sql", score=60.0))
        global_stats = mem.get_global_stats("m")
        assert global_stats is not None
        assert global_stats.total_tasks == 2
        assert global_stats.category == "__global__"
        assert abs(global_stats.average_score - 70.0) < 0.01


def test_get_global_stats_missing_model():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        assert mem.get_global_stats("nonexistent") is None


# ─── get_all_categories tests ────────────────────────────────────────────────


def test_get_all_categories():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        mem.record_extended(make_record(category="code"))
        mem.record_extended(make_record(category="sql"))
        mem.record_extended(make_record(category="code"))  # dup
        cats = mem.get_all_categories()
        assert set(cats) == {"code", "sql"}


# ─── _rebuild_cache tests ────────────────────────────────────────────────────


def test_rebuild_cache_on_init():
    with tempfile.TemporaryDirectory() as tmp:
        # Write records via first instance
        mem1 = make_memory(tmp)
        mem1.record_extended(make_record(model_id="m", category="code", score=75.0))
        mem1.record_extended(make_record(model_id="m", category="code", score=85.0))

        # New instance should rebuild cache from disk
        mem2 = PerformanceMemoryV2(data_dir=tmp)
        stats = mem2.get_category_stats("m", "code")
        assert stats is not None
        assert stats.total_tasks == 2
        assert abs(stats.average_score - 80.0) < 0.01


# ─── backward compat tests ──────────────────────────────────────────────────


def test_backward_compat_with_v1_record():
    """Base PerformanceRecord (V1) should still work via parent record()."""
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        v1_rec = PerformanceRecord(
            timestamp=time.time(),
            model_id="v1-model",
            provider="openai",
            task_category="backend",
            task_difficulty="hard",
            score=70.0,
            duration_ms=2000.0,
            iterations=2,
            success=True,
            mode_used="sequential",
        )
        mem.record(v1_rec)
        # Cache should be updated via _rebuild_cache or _update_cache
        mem._rebuild_cache()
        stats = mem.get_category_stats("v1-model", "backend")
        assert stats is not None
        assert stats.total_tasks == 1


# ─── multiple models ranking tests ──────────────────────────────────────────


def test_multiple_models_ranking():
    with tempfile.TemporaryDirectory() as tmp:
        mem = make_memory(tmp)
        models = ["model-a", "model-b", "model-c"]
        scores = [90.0, 70.0, 50.0]
        for model, score in zip(models, scores):
            for _ in range(3):
                mem.record_extended(make_record(model_id=model, category="code", score=score, success=True))

        ranking = mem.get_category_ranking("code", min_tasks=3)
        assert len(ranking) == 3
        assert ranking[0].model_id == "model-a"
        assert ranking[1].model_id == "model-b"
        assert ranking[2].model_id == "model-c"
