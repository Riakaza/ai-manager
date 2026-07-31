"""Tests V12 — Observability: dashboard et export."""

import sys
import os
import time
import tempfile
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import patch
from core.observability import ObservabilityDashboard, DashboardData, SystemHealth
from core.memory import PerformanceMemory, PerformanceRecord
from core.metrics import MetricsCollector
from core.registry import ModelRegistry
from core.self_improve import SelfImprover
from core.config import Config


@pytest.fixture
def setup():
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test"}):
        config = Config()
        with tempfile.TemporaryDirectory() as tmpdir:
            memory = PerformanceMemory(data_dir=tmpdir)
            metrics = MetricsCollector(log_dir=tmpdir)
            registry = ModelRegistry(config)
            improver = SelfImprover(memory)
            dashboard = ObservabilityDashboard(memory, metrics, registry, improver)
            yield dashboard, memory, tmpdir


def seed(memory, n=10):
    for i in range(n):
        memory.record(PerformanceRecord(
            timestamp=time.time() - i * 3600,
            model_id="gemini-3.5-flash",
            provider="gemini",
            task_category="backend",
            task_difficulty="moderate",
            score=70 + i * 2,
            duration_ms=3000 + i * 100,
            iterations=1 + (i % 3),
            success=i % 4 != 0,
            mode_used="sequential",
            cost_units=1.5,
            plan_complexity="high" if i > 5 else "",
            plan_phases=6 if i > 5 else 0,
        ))


class TestDashboardSnapshot:
    def test_empty_snapshot(self, setup):
        dashboard, memory, tmpdir = setup
        data = dashboard.snapshot()
        assert isinstance(data, DashboardData)
        assert data.health.status == "no_data"

    def test_snapshot_with_data(self, setup):
        dashboard, memory, tmpdir = setup
        seed(memory)

        data = dashboard.snapshot()
        assert data.health.status in ("healthy", "degraded", "slow")
        assert data.health.total_tasks == 10
        assert data.generated_at > 0

    def test_health_metrics(self, setup):
        dashboard, memory, tmpdir = setup
        seed(memory)

        data = dashboard.snapshot()
        assert 0 <= data.health.success_rate <= 1
        assert data.health.avg_score > 0
        assert data.health.avg_latency_ms > 0
        assert data.health.active_models > 0


class TestDashboardSections:
    def test_performance_section(self, setup):
        dashboard, memory, tmpdir = setup
        seed(memory)

        data = dashboard.snapshot()
        assert "total" in data.performance
        assert "last_hour" in data.performance
        assert data.performance["total"]["count"] == 10

    def test_models_section(self, setup):
        dashboard, memory, tmpdir = setup
        seed(memory)

        data = dashboard.snapshot()
        assert "gemini-3.5-flash" in data.models
        model_data = data.models["gemini-3.5-flash"]
        assert "provider" in model_data
        assert "tier" in model_data
        assert "stats" in model_data

    def test_costs_section(self, setup):
        dashboard, memory, tmpdir = setup
        seed(memory)

        data = dashboard.snapshot()
        assert "total_cost_units" in data.costs
        assert data.costs["total_cost_units"] > 0

    def test_quality_section(self, setup):
        dashboard, memory, tmpdir = setup
        seed(memory)

        data = dashboard.snapshot()
        assert "score_distribution" in data.quality
        assert "correction_rate" in data.quality

    def test_plans_section(self, setup):
        dashboard, memory, tmpdir = setup
        seed(memory)

        data = dashboard.snapshot()
        assert "total" in data.plans
        assert data.plans["total"] > 0


class TestDashboardExport:
    def test_export_json(self, setup):
        dashboard, memory, tmpdir = setup
        seed(memory)

        export_path = os.path.join(tmpdir, "export", "dashboard.json")
        result = dashboard.export_json(export_path)

        assert os.path.exists(result)
        with open(result, "r") as f:
            data = json.load(f)
        assert "health" in data
        assert "performance" in data
        assert "models" in data

    def test_get_metrics_summary(self, setup):
        dashboard, memory, tmpdir = setup
        seed(memory)

        summary = dashboard.get_metrics_summary()
        assert "status" in summary
        assert "total_tasks" in summary
        assert "success_rate" in summary


class TestSystemHealth:
    def test_degraded_on_low_success(self, setup):
        dashboard, memory, tmpdir = setup
        # Seed with mostly failures
        for _ in range(10):
            memory.record(PerformanceRecord(
                timestamp=time.time(),
                model_id="gemini-3.5-flash", provider="gemini",
                task_category="backend", task_difficulty="complex",
                score=30, duration_ms=5000, iterations=4,
                success=False, mode_used="sequential",
            ))

        data = dashboard.snapshot()
        assert data.health.status == "degraded"
        assert len(data.health.issues) > 0
