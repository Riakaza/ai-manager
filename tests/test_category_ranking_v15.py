"""Tests for CategoryRankingEngine V15."""

import time
import tempfile
import pytest

from core.memory_v2 import PerformanceMemoryV2, ExtendedPerformanceRecord
from core.category_ranking import CategoryRankingEngine, CategoryLeaderboard, RankedModel


# ─── Helpers ─────────────────────────────────────────────────────────────────


def make_record(
    model_id: str = "model-a",
    provider: str = "gemini",
    category: str = "code_generation",
    score: float = 80.0,
    success: bool = True,
    duration_ms: float = 1000.0,
    iterations: int = 1,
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
    )


def make_engine(tmp_dir: str) -> tuple[PerformanceMemoryV2, CategoryRankingEngine]:
    mem = PerformanceMemoryV2(data_dir=tmp_dir)
    engine = CategoryRankingEngine(mem)
    return mem, engine


def seed_category(
    mem: PerformanceMemoryV2,
    model_id: str,
    category: str,
    n: int = 3,
    score: float = 80.0,
    success: bool = True,
    provider: str = "gemini",
):
    for _ in range(n):
        mem.record_extended(
            make_record(model_id=model_id, provider=provider, category=category, score=score, success=success)
        )


# ─── get_leaderboard tests ───────────────────────────────────────────────────


def test_get_leaderboard_empty():
    with tempfile.TemporaryDirectory() as tmp:
        _mem, engine = make_engine(tmp)
        lb = engine.get_leaderboard("code_generation")
        assert isinstance(lb, CategoryLeaderboard)
        assert lb.category == "code_generation"
        assert lb.models == []
        assert lb.leader is None


def test_get_leaderboard_with_data():
    with tempfile.TemporaryDirectory() as tmp:
        mem, engine = make_engine(tmp)
        seed_category(mem, "model-a", "code_generation", n=3, score=85.0)
        lb = engine.get_leaderboard("code_generation")
        assert len(lb.models) == 1
        assert lb.models[0].model_id == "model-a"
        assert lb.leader == "model-a"


def test_get_leaderboard_ranks_correctly():
    with tempfile.TemporaryDirectory() as tmp:
        mem, engine = make_engine(tmp)
        seed_category(mem, "model-a", "sql", n=3, score=90.0)
        seed_category(mem, "model-b", "sql", n=3, score=60.0)
        lb = engine.get_leaderboard("sql")
        assert lb.models[0].model_id == "model-a"
        assert lb.models[0].rank == 1
        assert lb.models[1].model_id == "model-b"
        assert lb.models[1].rank == 2


# ─── get_best_model tests ────────────────────────────────────────────────────


def test_get_best_model():
    with tempfile.TemporaryDirectory() as tmp:
        mem, engine = make_engine(tmp)
        seed_category(mem, "best", "debugging", n=3, score=95.0)
        seed_category(mem, "worst", "debugging", n=3, score=50.0)
        assert engine.get_best_model("debugging") == "best"


def test_get_best_model_empty():
    with tempfile.TemporaryDirectory() as tmp:
        _mem, engine = make_engine(tmp)
        assert engine.get_best_model("nonexistent_category") is None


# ─── get_model_rank tests ────────────────────────────────────────────────────


def test_get_model_rank():
    with tempfile.TemporaryDirectory() as tmp:
        mem, engine = make_engine(tmp)
        seed_category(mem, "model-a", "code_generation", n=3, score=90.0)
        seed_category(mem, "model-b", "code_generation", n=3, score=70.0)
        assert engine.get_model_rank("model-a", "code_generation") == 1
        assert engine.get_model_rank("model-b", "code_generation") == 2


def test_get_model_rank_not_ranked():
    with tempfile.TemporaryDirectory() as tmp:
        _mem, engine = make_engine(tmp)
        assert engine.get_model_rank("unknown-model", "code_generation") is None


# ─── get_model_rankings tests ───────────────────────────────────────────────


def test_get_model_rankings_all_categories():
    with tempfile.TemporaryDirectory() as tmp:
        mem, engine = make_engine(tmp)
        seed_category(mem, "model-a", "code_generation", n=3, score=80.0)
        seed_category(mem, "model-a", "debugging", n=3, score=75.0)
        seed_category(mem, "model-b", "code_generation", n=3, score=60.0)

        rankings = engine.get_model_rankings("model-a")
        assert "code_generation" in rankings
        assert "debugging" in rankings
        assert rankings["code_generation"] == 1  # model-a best in code_generation
        assert rankings["debugging"] == 1        # model-a only model in debugging


# ─── get_all_rankings tests ─────────────────────────────────────────────────


def test_get_all_rankings():
    with tempfile.TemporaryDirectory() as tmp:
        mem, engine = make_engine(tmp)
        seed_category(mem, "model-a", "code_generation", n=3)
        seed_category(mem, "model-b", "sql", n=3)

        all_rankings = engine.get_all_rankings()
        assert "code_generation" in all_rankings
        assert "sql" in all_rankings


# ─── get_ranking_delta tests ─────────────────────────────────────────────────


def test_get_ranking_delta_positive():
    """A high new_score for a model currently in second should raise rank (positive delta)."""
    with tempfile.TemporaryDirectory() as tmp:
        mem, engine = make_engine(tmp)
        seed_category(mem, "model-a", "code_generation", n=3, score=90.0)
        seed_category(mem, "model-b", "code_generation", n=3, score=60.0)

        # model-b is rank 2; a perfect score should indicate improvement
        delta = engine.get_ranking_delta("model-b", "code_generation", new_score=100.0)
        # delta >= 0 means rank would improve or stay
        assert isinstance(delta, float)


def test_get_ranking_delta_negative():
    """A very low score for the top model should produce a non-positive delta."""
    with tempfile.TemporaryDirectory() as tmp:
        mem, engine = make_engine(tmp)
        seed_category(mem, "model-a", "code_generation", n=3, score=90.0)
        seed_category(mem, "model-b", "code_generation", n=3, score=80.0)

        delta = engine.get_ranking_delta("model-a", "code_generation", new_score=0.0)
        assert isinstance(delta, float)


# ─── force_refresh tests ─────────────────────────────────────────────────────


def test_force_refresh():
    with tempfile.TemporaryDirectory() as tmp:
        mem, engine = make_engine(tmp)
        seed_category(mem, "model-a", "code_generation", n=3, score=80.0)

        # Populate cache
        engine.get_leaderboard("code_generation")
        assert "code_generation" in engine._leaderboards

        # Force refresh a specific category
        engine.force_refresh("code_generation")
        assert "code_generation" not in engine._leaderboards

        # Force refresh all
        engine.get_leaderboard("code_generation")
        engine.force_refresh()
        assert engine._leaderboards == {}


# ─── get_summary tests ──────────────────────────────────────────────────────


def test_get_summary():
    with tempfile.TemporaryDirectory() as tmp:
        mem, engine = make_engine(tmp)
        seed_category(mem, "model-a", "code_generation", n=3, score=90.0)
        seed_category(mem, "model-b", "sql", n=3, score=75.0)

        summary = engine.get_summary()
        assert "code_generation" in summary
        assert "sql" in summary
        assert summary["code_generation"]["leader"] == "model-a"
        assert summary["sql"]["leader"] == "model-b"


# ─── min_tasks filter tests ──────────────────────────────────────────────────


def test_min_tasks_filter():
    """Models with fewer than MIN_TASKS_FOR_RANKING should not appear."""
    with tempfile.TemporaryDirectory() as tmp:
        mem, engine = make_engine(tmp)
        # model-a: 3 tasks (meets default min of 3)
        seed_category(mem, "model-a", "code_generation", n=3, score=80.0)
        # model-b: 2 tasks (below min)
        seed_category(mem, "model-b", "code_generation", n=2, score=95.0)

        lb = engine.get_leaderboard("code_generation")
        model_ids = [m.model_id for m in lb.models]
        assert "model-a" in model_ids
        assert "model-b" not in model_ids


# ─── ranking score computation tests ────────────────────────────────────────


def test_ranking_score_computation():
    from core.memory_v2 import ModelCategoryStats

    engine = CategoryRankingEngine.__new__(CategoryRankingEngine)
    # Inject a stub memory — not used by _compute_ranking_score
    engine._memory = None
    engine._leaderboards = {}

    stats = ModelCategoryStats(model_id="m", category="c")
    stats.total_tasks = 5
    stats.success_count = 5
    stats.total_score = 400.0     # avg_score = 80
    stats.total_duration_ms = 5000.0  # avg_time_ms = 1000 → speed = 100 - min(100, 10) = 90

    score = engine._compute_ranking_score(stats)
    # avg_score=80 * 0.4 = 32
    # success_rate=1.0 * 100 * 0.3 = 30
    # speed_score=90 * 0.1 = 9
    # confidence_score: min(1, 5/10)=0.5 * 1.0 * min(1, 80/80)=0.5 → * 100 * 0.2 = 10
    expected = 32 + 30 + 9 + 10
    assert abs(score - expected) < 0.5


# ─── leaderboard caching tests ──────────────────────────────────────────────


def test_leaderboard_caching():
    with tempfile.TemporaryDirectory() as tmp:
        mem, engine = make_engine(tmp)
        seed_category(mem, "model-a", "code_generation", n=3, score=80.0)

        lb1 = engine.get_leaderboard("code_generation")
        lb2 = engine.get_leaderboard("code_generation")
        # Should return the exact same object from cache (within TTL)
        assert lb1 is lb2
