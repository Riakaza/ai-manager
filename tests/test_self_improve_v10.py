"""Tests V10 — Self Improvement: apprentissage des erreurs."""

import sys
import os
import time
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.self_improve import SelfImprover, ImprovementReport, RoutingBias
from core.memory import PerformanceMemory, PerformanceRecord


@pytest.fixture
def setup():
    with tempfile.TemporaryDirectory() as tmpdir:
        memory = PerformanceMemory(data_dir=tmpdir)
        improver = SelfImprover(memory)
        yield improver, memory


def seed(memory, model_id, category, score, success=True, iterations=1, n=5, blockers=None):
    for _ in range(n):
        memory.record(PerformanceRecord(
            timestamp=time.time(),
            model_id=model_id,
            provider="test",
            task_category=category,
            task_difficulty="moderate",
            score=score,
            duration_ms=3000,
            iterations=iterations,
            success=success,
            mode_used="sequential",
            blocking_issues=blockers or [],
        ))


class TestSelfImproverAnalysis:
    def test_insufficient_data(self, setup):
        improver, memory = setup
        report = improver.analyze()
        assert report.confidence == 0.0
        assert len(report.recommendations) == 1

    def test_basic_analysis(self, setup):
        improver, memory = setup
        seed(memory, "model-a", "backend", 90)
        seed(memory, "model-b", "backend", 40, success=False)

        report = improver.analyze()
        assert isinstance(report, ImprovementReport)
        assert report.confidence > 0

    def test_detects_weaknesses(self, setup):
        improver, memory = setup
        seed(memory, "weak-model", "security", 40, success=False, n=5)

        report = improver.analyze()
        weak_models = [w.model_id for w in report.weaknesses]
        assert "weak-model" in weak_models

    def test_detects_high_retry_model(self, setup):
        improver, memory = setup
        seed(memory, "retry-model", "frontend", 70, iterations=4, n=5)

        report = improver.analyze()
        weakness_issues = [w.issue for w in report.weaknesses]
        assert any("corrections" in issue for issue in weakness_issues)

    def test_detects_blocker_patterns(self, setup):
        improver, memory = setup
        seed(memory, "leaky", "backend", 50, success=False, n=5,
             blockers=["Secret hardcode: PASSWORD"])

        report = improver.analyze()
        assert len(report.blocker_patterns) > 0
        assert report.blocker_patterns[0]["blocker"] == "Secret hardcode: PASSWORD"


class TestRoutingBiases:
    def test_no_biases_without_data(self, setup):
        improver, memory = setup
        biases = improver.get_routing_biases()
        assert biases == []

    def test_negative_bias_for_bad_model(self, setup):
        improver, memory = setup
        seed(memory, "bad", "security", 40, success=False, n=5)

        biases = improver.get_routing_biases()
        bad_biases = [b for b in biases if b.model_id == "bad"]
        assert len(bad_biases) > 0
        assert bad_biases[0].bias < 0

    def test_positive_bias_for_good_model(self, setup):
        improver, memory = setup
        seed(memory, "good", "backend", 90, success=True, n=5)

        biases = improver.get_routing_biases()
        good_biases = [b for b in biases if b.model_id == "good"]
        assert len(good_biases) > 0
        assert good_biases[0].bias > 0

    def test_bias_has_reason(self, setup):
        improver, memory = setup
        seed(memory, "good", "api", 85, success=True, n=5)

        biases = improver.get_routing_biases()
        for bias in biases:
            assert bias.reason != ""


class TestCorrectionInsights:
    def test_no_corrections(self, setup):
        improver, memory = setup
        seed(memory, "perfect", "backend", 90, iterations=1, n=5)

        insights = improver.get_correction_insights()
        assert insights.get("total_corrected", 0) == 0 or "message" in insights

    def test_corrections_tracked(self, setup):
        improver, memory = setup
        seed(memory, "needs-help", "security", 70, iterations=3, n=5)

        insights = improver.get_correction_insights()
        assert insights["total_corrected"] == 5
        assert "security" in insights["by_category"]
        assert insights["by_category"]["security"]["avg_iterations"] == 3.0


class TestRetryHotspots:
    def test_identifies_hotspots(self, setup):
        improver, memory = setup
        seed(memory, "model-a", "security", 70, iterations=4, n=10)
        seed(memory, "model-b", "testing", 85, iterations=1, n=10)

        report = improver.analyze()
        assert len(report.retry_hotspots) > 0
        assert report.retry_hotspots[0]["category"] == "security"


class TestModelAffinities:
    def test_computes_affinities(self, setup):
        improver, memory = setup
        seed(memory, "multi", "backend", 90, n=5)
        seed(memory, "multi", "frontend", 50, n=5)

        report = improver.analyze()
        assert "multi" in report.model_affinities
        assert "backend" in report.model_affinities["multi"]
        assert report.model_affinities["multi"]["backend"]["affinity"] == "strong"
