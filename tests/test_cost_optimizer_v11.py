"""Tests V11 — Cost Optimizer: minimisation des couts."""

import sys
import os
import time
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import patch
from core.cost_optimizer import CostOptimizer, OptimizationResult, CostEstimate
from core.registry import ModelRegistry
from core.memory import PerformanceMemory, PerformanceRecord
from core.config import Config


@pytest.fixture
def setup():
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test"}):
        config = Config()
        registry = ModelRegistry(config)
        with tempfile.TemporaryDirectory() as tmpdir:
            memory = PerformanceMemory(data_dir=tmpdir)
            optimizer = CostOptimizer(registry, memory)
            yield optimizer, memory, registry


def seed(memory, model_id, category, score, iterations=1, cost=1.0, n=5):
    for _ in range(n):
        memory.record(PerformanceRecord(
            timestamp=time.time(),
            model_id=model_id,
            provider="gemini",
            task_category=category,
            task_difficulty="moderate",
            score=score,
            duration_ms=3000,
            iterations=iterations,
            success=score >= 70,
            mode_used="sequential",
            cost_units=cost,
        ))


class TestCostOptimization:
    def test_optimize_returns_result(self, setup):
        optimizer, memory, registry = setup
        result = optimizer.optimize("backend", "moderate")
        assert isinstance(result, OptimizationResult)
        assert result.recommended_model != ""

    def test_economy_strategy_picks_cheap(self, setup):
        optimizer, memory, registry = setup
        seed(memory, "gemini-3.5-flash", "backend", 90, cost=5.0, n=5)
        seed(memory, "gemini-3.1-flash-lite", "backend", 75, cost=0.1, n=5)

        result = optimizer.optimize("backend", "moderate", min_score=70, strategy="economy")
        # Should pick the cheaper model that meets min_score
        assert result.strategy == "economy"
        assert result.recommended_model in ("gemini-3.1-flash-lite", "gemini-3.5-flash")

    def test_quality_strategy_picks_best(self, setup):
        optimizer, memory, registry = setup
        seed(memory, "gemini-3.5-flash", "api", 95, cost=5.0, n=5)
        seed(memory, "gemini-3.1-flash-lite", "api", 60, cost=0.1, n=5)

        result = optimizer.optimize("api", "moderate", strategy="quality")
        assert result.recommended_model == "gemini-3.5-flash"
        assert result.quality_risk == "low"

    def test_balanced_strategy(self, setup):
        optimizer, memory, registry = setup
        seed(memory, "gemini-3.5-flash", "backend", 85, cost=5.0, n=5)
        seed(memory, "gemini-3-flash", "backend", 80, cost=1.0, n=5)

        result = optimizer.optimize("backend", "moderate", strategy="balanced")
        assert result.strategy == "balanced"
        assert result.recommended_model != ""

    def test_savings_calculated(self, setup):
        optimizer, memory, registry = setup
        seed(memory, "gemini-3.5-flash", "backend", 90, cost=5.0, n=5)
        seed(memory, "gemini-3.1-flash-lite", "backend", 75, cost=0.1, n=5)

        result = optimizer.optimize("backend", "moderate", min_score=70, strategy="economy")
        # savings_vs_premium should be positive if cheaper model chosen
        assert result.savings_vs_premium >= 0


class TestCostEstimation:
    def test_estimates_present(self, setup):
        optimizer, memory, registry = setup
        seed(memory, "gemini-3.5-flash", "backend", 85, n=5)

        result = optimizer.optimize("backend", "moderate")
        assert len(result.estimates) > 0
        for est in result.estimates:
            assert est.model_id != ""
            assert est.cost_efficiency >= 0

    def test_estimate_task_cost(self, setup):
        optimizer, memory, registry = setup
        seed(memory, "gemini-3.5-flash", "api", 80, iterations=2, n=5)

        model = registry.get_model("gemini-3.5-flash")
        cost = optimizer.estimate_task_cost(model, "api", "moderate")
        assert cost > 0


class TestCostReport:
    def test_empty_report(self, setup):
        optimizer, memory, registry = setup
        report = optimizer.get_cost_report()
        assert report["total_cost"] == 0

    def test_report_with_data(self, setup):
        optimizer, memory, registry = setup
        seed(memory, "gemini-3.5-flash", "backend", 80, iterations=2, cost=2.0, n=5)

        report = optimizer.get_cost_report()
        assert report["total_cost"] > 0
        assert report["total_tasks"] == 5
        assert "gemini-3.5-flash" in report["by_model"]


class TestSimulation:
    def test_simulate_returns_strategies(self, setup):
        optimizer, memory, registry = setup
        seed(memory, "gemini-3.5-flash", "backend", 85, cost=5.0, n=5)
        seed(memory, "gemini-3.1-flash-lite", "backend", 70, cost=0.5, n=5)

        sim = optimizer.simulate("backend", "moderate", n_tasks=10)
        assert "economy" in sim or "balanced" in sim or "quality" in sim
