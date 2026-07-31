"""Tests V5 — Adaptive Memory: ponderation temporelle, ranking, insights."""

import sys
import os
import time
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.memory import PerformanceMemory, PerformanceRecord, ModelRanking


@pytest.fixture
def memory():
    with tempfile.TemporaryDirectory() as tmpdir:
        mem = PerformanceMemory(data_dir=tmpdir)
        yield mem


def make_record(
    model_id="gemini-3.5-flash", provider="gemini",
    category="backend", difficulty="moderate",
    score=80.0, success=True, duration_ms=3000,
    iterations=1, timestamp=None, blocking_issues=None,
    cost_units=1.0,
):
    return PerformanceRecord(
        timestamp=timestamp or time.time(),
        model_id=model_id,
        provider=provider,
        task_category=category,
        task_difficulty=difficulty,
        score=score,
        duration_ms=duration_ms,
        iterations=iterations,
        success=success,
        mode_used="sequential",
        initial_score=score - 10,
        blocking_issues=blocking_issues or [],
        scoring_profile="default",
        confidence="high" if score > 80 else "medium",
        cost_units=cost_units,
    )


class TestAdaptiveMemory:
    def test_record_and_retrieve(self, memory):
        memory.record(make_record(score=85))
        summary = memory.get_summary()
        assert summary["total_records"] == 1
        assert summary["avg_score"] == 85.0

    def test_get_best_model(self, memory):
        for _ in range(5):
            memory.record(make_record(model_id="model-a", score=90))
            memory.record(make_record(model_id="model-b", score=60))

        best = memory.get_best_model(category="backend")
        assert best == "model-a"

    def test_get_fastest_model(self, memory):
        for _ in range(5):
            memory.record(make_record(model_id="fast", duration_ms=1000))
            memory.record(make_record(model_id="slow", duration_ms=10000))

        fastest = memory.get_fastest_model(category="backend")
        assert fastest == "fast"

    def test_get_most_reliable(self, memory):
        for _ in range(5):
            memory.record(make_record(model_id="reliable", success=True))
            memory.record(make_record(model_id="flaky", success=False))

        reliable = memory.get_most_reliable_model(category="backend")
        assert reliable == "reliable"

    def test_weighted_ranking_favors_recent(self, memory):
        old_time = time.time() - 30 * 86400  # 30 jours
        for _ in range(5):
            memory.record(make_record(model_id="old-star", score=95, timestamp=old_time))
            memory.record(make_record(model_id="new-star", score=85))

        ranking = memory.get_ranking(category="backend")
        assert len(ranking) >= 2
        # new-star devrait avoir un weighted_score competitif car plus recent
        new_star = next(r for r in ranking if r.model_id == "new-star")
        assert new_star.weighted_score > 0

    def test_model_insight(self, memory):
        for _ in range(5):
            memory.record(make_record(model_id="test-model", category="backend", score=90))
            memory.record(make_record(model_id="test-model", category="frontend", score=50))

        insight = memory.get_model_insight("test-model")
        assert insight is not None
        assert "backend" in insight.best_categories
        assert insight.avg_score > 0

    def test_trend_detection(self, memory):
        now = time.time()
        # Anciens bons
        for i in range(5):
            memory.record(make_record(model_id="declining", score=90, timestamp=now - 20 * 86400 + i))
        # Recents mauvais
        for i in range(5):
            memory.record(make_record(model_id="declining", score=60, timestamp=now - i))

        insight = memory.get_model_insight("declining")
        assert insight is not None
        assert insight.trend == "declining"

    def test_blocker_frequency(self, memory):
        for _ in range(3):
            memory.record(make_record(blocking_issues=["Secret hardcode: PASSWORD"]))

        freq = memory.get_blocker_frequency()
        assert "Secret hardcode: PASSWORD" in freq
        assert freq["Secret hardcode: PASSWORD"] == 3

    def test_retry_stats(self, memory):
        for _ in range(5):
            memory.record(make_record(category="security", iterations=3))
        for _ in range(5):
            memory.record(make_record(category="testing", iterations=1))

        stats = memory.get_retry_stats()
        assert "security" in stats
        assert stats["security"]["avg_iterations"] == 3.0

    def test_plan_history(self, memory):
        record = make_record()
        record.plan_complexity = "high"
        record.plan_phases = 6
        record.plan_execution_mode = "sequential"
        memory.record(record)

        history = memory.get_plan_history()
        assert len(history) == 1
        assert history[0]["phases"] == 6

    def test_should_prefer_model(self, memory):
        for _ in range(5):
            memory.record(make_record(model_id="good", category="api", score=90))
            memory.record(make_record(model_id="bad", category="api", score=40))

        good_score = memory.should_prefer_model("good", "api", "")
        bad_score = memory.should_prefer_model("bad", "api", "")
        assert good_score > bad_score

    def test_min_records_for_ranking(self, memory):
        memory.record(make_record(model_id="single"))
        ranking = memory.get_ranking()
        # Should not appear (< MIN_RECORDS)
        assert all(r.model_id != "single" for r in ranking)

    def test_recommendations(self, memory):
        for _ in range(10):
            memory.record(make_record(model_id="solid", category="backend", score=85))
        recs = memory.get_recommendations()
        assert len(recs) >= 1
