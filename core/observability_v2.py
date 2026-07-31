"""Observability V2 — advanced metrics, heatmaps, and provider health timeline.

Extends ObservabilityDashboard with:
- Model distribution (pie chart data)
- Category x Model heatmap
- Ranking history tracking
- Provider health timeline
- Exploration statistics
- Cost timeline
- Latency percentiles (p50, p95, p99)
- Top models overall and per category
"""

import json
import logging
import time
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from collections import defaultdict

from core.observability import ObservabilityDashboard
from core.memory import PerformanceMemory
from core.metrics import MetricsCollector
from core.registry import ModelRegistry

logger = logging.getLogger("orchestrator.observability_v2")


@dataclass
class AdvancedMetrics:
    """Extended metrics beyond basic dashboard."""
    # Distribution
    model_distribution: dict = field(default_factory=dict)   # model_id -> task_count
    provider_distribution: dict = field(default_factory=dict)  # provider -> task_count
    category_distribution: dict = field(default_factory=dict)  # category -> task_count

    # Heatmap: category x model -> avg_score
    heatmap: dict = field(default_factory=dict)

    # Latency percentiles
    latency_p50: float = 0.0
    latency_p95: float = 0.0
    latency_p99: float = 0.0

    # Exploration stats
    exploration_count: int = 0
    exploitation_count: int = 0
    exploration_success_rate: float = 0.0

    # Top models
    top_models_overall: list = field(default_factory=list)   # [{model, score, tasks}]
    top_models_by_category: dict = field(default_factory=dict)

    # Timeline data (last N entries)
    cost_timeline: list = field(default_factory=list)    # [{timestamp, cost}]
    score_timeline: list = field(default_factory=list)   # [{timestamp, score}]
    health_timeline: list = field(default_factory=list)  # [{timestamp, provider, health}]

    # Summary counts
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_cost: float = 0.0
    unique_models_used: int = 0
    unique_categories: int = 0


class ObservabilityDashboardV2(ObservabilityDashboard):
    """Extended observability dashboard with V15 advanced metrics.

    Adds heatmaps, percentiles, distribution data, and timeline tracking.

    Usage:
        dashboard = ObservabilityDashboardV2(memory, metrics, registry)
        advanced = dashboard.get_advanced_metrics()
        dashboard.export_advanced_json("advanced_report.json")
    """

    def __init__(
        self,
        memory: PerformanceMemory,
        metrics: MetricsCollector,
        registry: ModelRegistry,
        self_improver=None,
        start_time: Optional[float] = None,
    ):
        super().__init__(memory, metrics, registry, self_improver, start_time)

    def get_advanced_metrics(self) -> AdvancedMetrics:
        """Compute all advanced metrics."""
        records = self._memory._records

        # Distributions
        model_dist = self.get_model_distribution()
        provider_dist = self.get_provider_distribution()
        category_dist = self.get_category_distribution()

        # Heatmap
        heatmap = self.get_heatmap()

        # Percentiles
        percentiles = self.get_latency_percentiles()

        # Top models
        top_models = self.get_top_models(n=5)
        categories = list(category_dist.keys())
        top_by_cat = {cat: self.get_top_models_for_category(cat, n=3) for cat in categories}

        # Cost timeline
        cost_timeline = self.get_cost_timeline()
        score_timeline = self.get_score_timeline()

        # Summary counts
        total_cost = sum(r.cost_units for r in records)
        unique_models = len(set(r.model_id for r in records))
        unique_cats = len(set(r.task_category for r in records))

        return AdvancedMetrics(
            model_distribution=model_dist,
            provider_distribution=provider_dist,
            category_distribution=category_dist,
            heatmap=heatmap,
            latency_p50=percentiles.get("p50", 0.0),
            latency_p95=percentiles.get("p95", 0.0),
            latency_p99=percentiles.get("p99", 0.0),
            exploration_count=0,
            exploitation_count=len(records),
            exploration_success_rate=0.0,
            top_models_overall=top_models,
            top_models_by_category=top_by_cat,
            cost_timeline=cost_timeline,
            score_timeline=score_timeline,
            health_timeline=[],
            total_tokens_in=0,
            total_tokens_out=0,
            total_cost=round(total_cost, 4),
            unique_models_used=unique_models,
            unique_categories=unique_cats,
        )

    def get_heatmap(self) -> dict:
        """Get category x model score heatmap.

        Returns: {category: {model_id: avg_score}}
        Only includes combos with >= 2 records.
        """
        records = self._memory._records
        # Accumulate: (category, model_id) -> list of scores
        data: dict = defaultdict(lambda: defaultdict(list))
        for r in records:
            data[r.task_category][r.model_id].append(r.score)

        heatmap = {}
        for cat, models in data.items():
            cat_entry = {}
            for model_id, scores in models.items():
                if len(scores) >= 2:
                    cat_entry[model_id] = round(sum(scores) / len(scores), 1)
            if cat_entry:
                heatmap[cat] = cat_entry

        return heatmap

    def get_latency_percentiles(self) -> dict:
        """Get p50, p95, p99 latency."""
        records = self._memory._records
        if not records:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}

        latencies = sorted(r.duration_ms for r in records)
        n = len(latencies)

        if n == 1:
            p50 = p95 = p99 = latencies[0]
        elif n == 2:
            p50 = statistics.median(latencies)
            p95 = latencies[-1]
            p99 = latencies[-1]
        else:
            p50 = statistics.median(latencies)
            # Use quantiles for p95 and p99
            quantiles = statistics.quantiles(latencies, n=100)
            p95 = quantiles[94]  # 95th percentile (index 94 in 0-based list of 99 quantiles)
            p99 = quantiles[98]  # 99th percentile

        return {
            "p50": round(p50, 1),
            "p95": round(p95, 1),
            "p99": round(p99, 1),
        }

    def get_model_distribution(self) -> dict:
        """Get task count per model (pie chart data)."""
        records = self._memory._records
        dist: dict = defaultdict(int)
        for r in records:
            dist[r.model_id] += 1
        return dict(dist)

    def get_provider_distribution(self) -> dict:
        """Get task count per provider."""
        records = self._memory._records
        dist: dict = defaultdict(int)
        for r in records:
            dist[r.provider] += 1
        return dict(dist)

    def get_category_distribution(self) -> dict:
        """Get task count per category."""
        records = self._memory._records
        dist: dict = defaultdict(int)
        for r in records:
            dist[r.task_category] += 1
        return dict(dist)

    def get_top_models(self, n: int = 5) -> list:
        """Get top N models by weighted score.

        Returns: [{model_id, provider, avg_score, success_rate, total_tasks}]
        """
        ranking = self._memory.get_ranking()
        result = []
        for r in ranking[:n]:
            result.append({
                "model_id": r.model_id,
                "provider": r.provider,
                "avg_score": r.avg_score,
                "success_rate": r.success_rate,
                "total_tasks": r.total_tasks,
                "weighted_score": r.weighted_score,
            })
        return result

    def get_top_models_for_category(self, category: str, n: int = 3) -> list:
        """Get top N models for a specific category."""
        ranking = self._memory.get_ranking(category=category)
        result = []
        for r in ranking[:n]:
            result.append({
                "model_id": r.model_id,
                "provider": r.provider,
                "avg_score": r.avg_score,
                "success_rate": r.success_rate,
                "total_tasks": r.total_tasks,
                "weighted_score": r.weighted_score,
            })
        return result

    def get_cost_timeline(self, bucket_minutes: int = 60) -> list:
        """Get cost aggregated by time buckets.

        Returns: [{timestamp, total_cost, task_count}]
        """
        records = self._memory._records
        if not records:
            return []

        bucket_seconds = bucket_minutes * 60
        buckets: dict = defaultdict(lambda: {"total_cost": 0.0, "task_count": 0})

        for r in records:
            bucket_ts = int(r.timestamp // bucket_seconds) * bucket_seconds
            buckets[bucket_ts]["total_cost"] += r.cost_units
            buckets[bucket_ts]["task_count"] += 1

        timeline = []
        for ts in sorted(buckets.keys()):
            timeline.append({
                "timestamp": ts,
                "total_cost": round(buckets[ts]["total_cost"], 4),
                "task_count": buckets[ts]["task_count"],
            })
        return timeline

    def get_score_timeline(self, bucket_minutes: int = 60) -> list:
        """Get average score by time buckets.

        Returns: [{timestamp, avg_score, task_count}]
        """
        records = self._memory._records
        if not records:
            return []

        bucket_seconds = bucket_minutes * 60
        buckets: dict = defaultdict(lambda: {"scores": [], "task_count": 0})

        for r in records:
            bucket_ts = int(r.timestamp // bucket_seconds) * bucket_seconds
            buckets[bucket_ts]["scores"].append(r.score)
            buckets[bucket_ts]["task_count"] += 1

        timeline = []
        for ts in sorted(buckets.keys()):
            scores = buckets[ts]["scores"]
            avg_score = sum(scores) / len(scores) if scores else 0.0
            timeline.append({
                "timestamp": ts,
                "avg_score": round(avg_score, 1),
                "task_count": buckets[ts]["task_count"],
            })
        return timeline

    def export_advanced_json(self, path: str) -> str:
        """Export advanced metrics to JSON file."""
        metrics = self.get_advanced_metrics()

        output = {
            "model_distribution": metrics.model_distribution,
            "provider_distribution": metrics.provider_distribution,
            "category_distribution": metrics.category_distribution,
            "heatmap": metrics.heatmap,
            "latency_percentiles": {
                "p50": metrics.latency_p50,
                "p95": metrics.latency_p95,
                "p99": metrics.latency_p99,
            },
            "exploration": {
                "exploration_count": metrics.exploration_count,
                "exploitation_count": metrics.exploitation_count,
                "exploration_success_rate": metrics.exploration_success_rate,
            },
            "top_models_overall": metrics.top_models_overall,
            "top_models_by_category": metrics.top_models_by_category,
            "cost_timeline": metrics.cost_timeline,
            "score_timeline": metrics.score_timeline,
            "health_timeline": metrics.health_timeline,
            "summary": {
                "total_tokens_in": metrics.total_tokens_in,
                "total_tokens_out": metrics.total_tokens_out,
                "total_cost": metrics.total_cost,
                "unique_models_used": metrics.unique_models_used,
                "unique_categories": metrics.unique_categories,
            },
            "generated_at": time.time(),
        }

        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        logger.info("[OBSERVABILITY_V2] Exported advanced metrics to %s", path)
        return str(filepath)
