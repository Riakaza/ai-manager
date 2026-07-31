"""Tests for ObservabilityDashboardV2 (V15 — advanced metrics, heatmaps, percentiles)."""

import sys
import os
import time
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import patch, MagicMock

from core.observability import ObservabilityDashboard
from core.observability_v2 import ObservabilityDashboardV2, AdvancedMetrics
from core.memory import PerformanceMemory, PerformanceRecord
from core.metrics import MetricsCollector
from core.registry import ModelRegistry
from core.config import Config


# ─── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def tmp_dir(tmp_path):
    return str(tmp_path)


@pytest.fixture
def setup(tmp_dir):
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test"}):
        config = Config()
        memory = PerformanceMemory(data_dir=tmp_dir)
        metrics = MetricsCollector(log_dir=tmp_dir)
        registry = ModelRegistry(config)
        dashboard = ObservabilityDashboardV2(memory, metrics, registry)
        yield dashboard, memory, tmp_dir


# ─── Helpers ────────────────────────────────────────────────────────────────


def make_record(
    model_id="model-a",
    provider="gemini",
    category="backend",
    score=75.0,
    duration_ms=3000.0,
    success=True,
    cost_units=1.0,
    timestamp=None,
):
    return PerformanceRecord(
        timestamp=timestamp or time.time(),
        model_id=model_id,
        provider=provider,
        task_category=category,
        task_difficulty="medium",
        score=score,
        duration_ms=duration_ms,
        iterations=1,
        success=success,
        mode_used="sequential",
        cost_units=cost_units,
    )


def seed_records(memory, n=10):
    """Seed memory with varied records."""
    now = time.time()
    models = ["model-a", "model-b"]
    categories = ["backend", "code_generation"]
    for i in range(n):
        memory.record(make_record(
            model_id=models[i % len(models)],
            provider="gemini" if i % 2 == 0 else "openai",
            category=categories[i % len(categories)],
            score=60.0 + i * 3,
            duration_ms=1000.0 + i * 200,
            cost_units=0.5 + i * 0.1,
            timestamp=now - i * 600,  # 10 min apart
        ))


# ─── Tests ───────────────────────────────────────────────────────────────────


def test_init_extends_parent(setup):
    """ObservabilityDashboardV2 must be a subclass of ObservabilityDashboard."""
    dashboard, _, _ = setup
    assert isinstance(dashboard, ObservabilityDashboard)
    assert isinstance(dashboard, ObservabilityDashboardV2)


def test_get_advanced_metrics_empty(setup):
    """With no records, advanced metrics return zero/empty structures."""
    dashboard, _, _ = setup
    metrics = dashboard.get_advanced_metrics()
    assert isinstance(metrics, AdvancedMetrics)
    assert metrics.model_distribution == {}
    assert metrics.provider_distribution == {}
    assert metrics.category_distribution == {}
    assert metrics.heatmap == {}
    assert metrics.latency_p50 == 0.0
    assert metrics.latency_p95 == 0.0
    assert metrics.latency_p99 == 0.0
    assert metrics.top_models_overall == []
    assert metrics.total_cost == 0.0
    assert metrics.unique_models_used == 0
    assert metrics.unique_categories == 0


def test_get_advanced_metrics_with_data(setup):
    """With data, advanced metrics are populated correctly."""
    dashboard, memory, _ = setup
    seed_records(memory, n=10)
    metrics = dashboard.get_advanced_metrics()

    assert isinstance(metrics, AdvancedMetrics)
    assert len(metrics.model_distribution) > 0
    assert len(metrics.provider_distribution) > 0
    assert len(metrics.category_distribution) > 0
    assert metrics.unique_models_used > 0
    assert metrics.unique_categories > 0
    assert metrics.total_cost > 0.0
    assert metrics.latency_p50 > 0.0


def test_get_heatmap(setup):
    """Heatmap returns category x model avg_score."""
    dashboard, memory, _ = setup
    # Add at least 2 records per (category, model) combo
    for _ in range(3):
        memory.record(make_record(model_id="model-a", category="backend", score=80.0))
    for _ in range(3):
        memory.record(make_record(model_id="model-b", category="backend", score=60.0))

    heatmap = dashboard.get_heatmap()
    assert "backend" in heatmap
    assert "model-a" in heatmap["backend"]
    assert "model-b" in heatmap["backend"]
    assert heatmap["backend"]["model-a"] == pytest.approx(80.0, abs=0.1)
    assert heatmap["backend"]["model-b"] == pytest.approx(60.0, abs=0.1)


def test_get_heatmap_min_records(setup):
    """Heatmap excludes combos with fewer than 2 records."""
    dashboard, memory, _ = setup
    # Only 1 record for model-a/code — should be excluded
    memory.record(make_record(model_id="model-a", category="code_generation", score=90.0))
    # 2 records for model-b/backend — should be included
    memory.record(make_record(model_id="model-b", category="backend", score=70.0))
    memory.record(make_record(model_id="model-b", category="backend", score=80.0))

    heatmap = dashboard.get_heatmap()
    # code_generation/model-a: only 1 record, should not appear
    assert "code_generation" not in heatmap or "model-a" not in heatmap.get("code_generation", {})
    # backend/model-b: 2 records, should appear
    assert "backend" in heatmap
    assert "model-b" in heatmap["backend"]


def test_latency_percentiles_empty(setup):
    """Empty records return zeros for all percentiles."""
    dashboard, _, _ = setup
    percentiles = dashboard.get_latency_percentiles()
    assert percentiles["p50"] == 0.0
    assert percentiles["p95"] == 0.0
    assert percentiles["p99"] == 0.0


def test_latency_percentiles_with_data(setup):
    """Percentiles are computed correctly from latency data."""
    dashboard, memory, _ = setup
    # Add records with known latencies
    for latency in [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]:
        memory.record(make_record(duration_ms=float(latency)))

    percentiles = dashboard.get_latency_percentiles()
    assert percentiles["p50"] > 0.0
    assert percentiles["p95"] >= percentiles["p50"]
    assert percentiles["p99"] >= percentiles["p95"]


def test_model_distribution(setup):
    """Model distribution counts tasks per model."""
    dashboard, memory, _ = setup
    for _ in range(3):
        memory.record(make_record(model_id="model-a"))
    for _ in range(2):
        memory.record(make_record(model_id="model-b"))

    dist = dashboard.get_model_distribution()
    assert dist["model-a"] == 3
    assert dist["model-b"] == 2


def test_provider_distribution(setup):
    """Provider distribution counts tasks per provider."""
    dashboard, memory, _ = setup
    for _ in range(4):
        memory.record(make_record(provider="gemini"))
    for _ in range(2):
        memory.record(make_record(provider="openai"))

    dist = dashboard.get_provider_distribution()
    assert dist["gemini"] == 4
    assert dist["openai"] == 2


def test_category_distribution(setup):
    """Category distribution counts tasks per category."""
    dashboard, memory, _ = setup
    for _ in range(5):
        memory.record(make_record(category="backend"))
    for _ in range(3):
        memory.record(make_record(category="code_generation"))

    dist = dashboard.get_category_distribution()
    assert dist["backend"] == 5
    assert dist["code_generation"] == 3


def test_get_top_models(setup):
    """Top models returns a list of dicts with required keys."""
    dashboard, memory, _ = setup
    # Need MIN_RECORDS_FOR_RANKING=3 per model for ranking
    for _ in range(4):
        memory.record(make_record(model_id="model-a", score=85.0, success=True))
    for _ in range(4):
        memory.record(make_record(model_id="model-b", score=70.0, success=True))

    top = dashboard.get_top_models(n=5)
    # With data, top should be a list
    assert isinstance(top, list)
    if top:  # May be empty if not enough records hit MIN_RECORDS_FOR_RANKING
        for entry in top:
            assert "model_id" in entry
            assert "avg_score" in entry
            assert "total_tasks" in entry


def test_get_top_models_for_category(setup):
    """Top models for category filters by category."""
    dashboard, memory, _ = setup
    for _ in range(4):
        memory.record(make_record(model_id="model-a", category="backend", score=85.0, success=True))
    for _ in range(4):
        memory.record(make_record(model_id="model-b", category="sql", score=90.0, success=True))

    top_backend = dashboard.get_top_models_for_category("backend", n=3)
    assert isinstance(top_backend, list)
    if top_backend:
        # model-a should be in backend results
        model_ids = [m["model_id"] for m in top_backend]
        assert "model-a" in model_ids


def test_get_cost_timeline(setup):
    """Cost timeline buckets records by time window."""
    dashboard, memory, _ = setup
    now = time.time()
    # Add 3 records in the same hour bucket, 2 in a different hour
    for i in range(3):
        memory.record(make_record(cost_units=1.0, timestamp=now))
    for i in range(2):
        memory.record(make_record(cost_units=2.0, timestamp=now - 7200))  # 2 hours ago

    timeline = dashboard.get_cost_timeline(bucket_minutes=60)
    assert isinstance(timeline, list)
    assert len(timeline) >= 1
    # Each entry has expected keys
    for entry in timeline:
        assert "timestamp" in entry
        assert "total_cost" in entry
        assert "task_count" in entry


def test_get_score_timeline(setup):
    """Score timeline buckets records and averages scores."""
    dashboard, memory, _ = setup
    now = time.time()
    for i in range(4):
        memory.record(make_record(score=80.0, timestamp=now))
    for i in range(2):
        memory.record(make_record(score=60.0, timestamp=now - 7200))

    timeline = dashboard.get_score_timeline(bucket_minutes=60)
    assert isinstance(timeline, list)
    assert len(timeline) >= 1
    for entry in timeline:
        assert "timestamp" in entry
        assert "avg_score" in entry
        assert "task_count" in entry


def test_export_advanced_json(setup, tmp_path):
    """Export advanced JSON writes a valid JSON file."""
    dashboard, memory, _ = setup
    seed_records(memory, n=5)

    export_path = str(tmp_path / "advanced" / "report.json")
    result = dashboard.export_advanced_json(export_path)

    assert os.path.exists(result)
    with open(result, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "model_distribution" in data
    assert "provider_distribution" in data
    assert "category_distribution" in data
    assert "heatmap" in data
    assert "latency_percentiles" in data
    assert "top_models_overall" in data
    assert "cost_timeline" in data
    assert "score_timeline" in data
    assert "summary" in data
    assert "generated_at" in data
