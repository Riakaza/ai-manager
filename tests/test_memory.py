"""Tests pour la memoire de performance."""

import sys
import os
import tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.memory import PerformanceMemory, PerformanceRecord
import time


@pytest.fixture
def memory(tmp_path):
    return PerformanceMemory(data_dir=str(tmp_path))


def make_record(model_id="gemini-3.5-flash", category="backend",
                difficulty="moderate", score=85, success=True) -> PerformanceRecord:
    return PerformanceRecord(
        timestamp=time.time(),
        model_id=model_id,
        provider="gemini",
        task_category=category,
        task_difficulty=difficulty,
        score=score,
        duration_ms=1500,
        iterations=2,
        success=success,
        mode_used="sequential",
    )


class TestPerformanceMemory:
    def test_record_and_retrieve(self, memory):
        memory.record(make_record())
        stats = memory.get_model_stats("gemini-3.5-flash")
        assert stats is not None
        assert stats.total_tasks == 1
        assert stats.avg_score == 85

    def test_ranking_by_score(self, memory):
        for _ in range(3):
            memory.record(make_record("model-a", score=90))
            memory.record(make_record("model-b", score=70))

        ranking = memory.get_ranking()
        assert ranking[0].model_id == "model-a"
        assert ranking[1].model_id == "model-b"

    def test_ranking_by_category(self, memory):
        for _ in range(3):
            memory.record(make_record("model-a", category="frontend", score=95))
            memory.record(make_record("model-b", category="frontend", score=60))
            memory.record(make_record("model-b", category="backend", score=95))

        frontend_rank = memory.get_ranking(category="frontend")
        assert frontend_rank[0].model_id == "model-a"

        backend_rank = memory.get_ranking(category="backend")
        assert backend_rank[0].model_id == "model-b"

    def test_get_best_model(self, memory):
        for _ in range(3):
            memory.record(make_record("model-a", category="api", score=92))
            memory.record(make_record("model-b", category="api", score=78))

        best = memory.get_best_model(category="api")
        assert best == "model-a"

    def test_no_data_returns_none(self, memory):
        assert memory.get_best_model("unknown") is None

    def test_success_rate_calculation(self, memory):
        memory.record(make_record(success=True))
        memory.record(make_record(success=True))
        memory.record(make_record(success=False))

        stats = memory.get_model_stats("gemini-3.5-flash")
        assert abs(stats.success_rate - 2/3) < 0.01

    def test_should_prefer_model(self, memory):
        for _ in range(5):
            memory.record(make_record("good-model", category="backend", score=90))
        for _ in range(5):
            memory.record(make_record("bad-model", category="backend", score=40))

        good_pref = memory.should_prefer_model("good-model", "backend", "")
        bad_pref = memory.should_prefer_model("bad-model", "backend", "")
        assert good_pref > bad_pref

    def test_neutral_for_unknown(self, memory):
        pref = memory.should_prefer_model("unknown-model", "frontend", "")
        assert pref == 0.5

    def test_persistence(self, tmp_path):
        mem1 = PerformanceMemory(data_dir=str(tmp_path))
        mem1.record(make_record("persistent-model", score=88))

        mem2 = PerformanceMemory(data_dir=str(tmp_path))
        stats = mem2.get_model_stats("persistent-model")
        assert stats is not None
        assert stats.avg_score == 88

    def test_summary(self, memory):
        memory.record(make_record())
        summary = memory.get_summary()
        assert summary["total_records"] == 1
        assert "gemini-3.5-flash" in summary["models"]

    def test_common_errors(self, memory):
        memory.record(make_record(category="api", success=False))
        memory.record(make_record(category="api", success=False))
        memory.record(make_record(category="backend", success=False))

        errors = memory.get_common_errors()
        assert "api/moderate" in errors
        assert errors["api/moderate"] == 2
