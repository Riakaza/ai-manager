"""Observability V12 — tableau de bord interne et export de donnees.

Responsabilite unique: agreger toutes les donnees du systeme et les presenter
de maniere structuree et exportable.

Visualise:
- temps, cout, modeles, scores, retries
- benchmark, ranking, memoire
- critiques, decisions, plans

Toutes les donnees sont exportables en JSON.
"""

import json
import time
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from core.memory import PerformanceMemory
from core.metrics import MetricsCollector
from core.registry import ModelRegistry
from core.self_improve import SelfImprover

logger = logging.getLogger("orchestrator.observability")


@dataclass
class SystemHealth:
    """Sante globale du systeme."""
    status: str = "healthy"
    uptime_seconds: float = 0.0
    total_tasks: int = 0
    success_rate: float = 0.0
    avg_score: float = 0.0
    avg_latency_ms: float = 0.0
    active_models: int = 0
    issues: list[str] = field(default_factory=list)


@dataclass
class DashboardData:
    """Donnees completes du tableau de bord."""
    health: SystemHealth = field(default_factory=SystemHealth)
    performance: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    costs: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    plans: dict = field(default_factory=dict)
    insights: dict = field(default_factory=dict)
    generated_at: float = 0.0


class ObservabilityDashboard:
    """Agregateur central de metriques et donnees d'observabilite.

    Usage:
        dashboard = ObservabilityDashboard(memory, metrics, registry)
        data = dashboard.snapshot()
        dashboard.export_json("report.json")
    """

    def __init__(
        self,
        memory: PerformanceMemory,
        metrics: MetricsCollector,
        registry: ModelRegistry,
        self_improver: Optional[SelfImprover] = None,
        start_time: Optional[float] = None,
    ):
        self._memory = memory
        self._metrics = metrics
        self._registry = registry
        self._self_improver = self_improver
        self._start_time = start_time or time.time()

    def snapshot(self) -> DashboardData:
        """Capture un snapshot complet du systeme."""
        return DashboardData(
            health=self._compute_health(),
            performance=self._compute_performance(),
            models=self._compute_models(),
            costs=self._compute_costs(),
            quality=self._compute_quality(),
            plans=self._compute_plans(),
            insights=self._compute_insights(),
            generated_at=time.time(),
        )

    def export_json(self, path: str) -> str:
        """Exporte le dashboard complet en JSON."""
        data = self.snapshot()
        output = self._serialize(data)

        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        logger.info("[OBSERVABILITY] Exported dashboard to %s", path)
        return str(filepath)

    def get_metrics_summary(self) -> dict:
        """Resume rapide pour monitoring."""
        health = self._compute_health()
        return {
            "status": health.status,
            "total_tasks": health.total_tasks,
            "success_rate": health.success_rate,
            "avg_score": health.avg_score,
            "avg_latency_ms": health.avg_latency_ms,
            "active_models": health.active_models,
            "issues": health.issues,
        }

    # ─── Sections du dashboard ──────────────────────────────────────────

    def _compute_health(self) -> SystemHealth:
        """Calcule la sante globale."""
        records = self._memory._records
        uptime = time.time() - self._start_time
        issues = []

        if not records:
            return SystemHealth(
                status="no_data",
                uptime_seconds=uptime,
                active_models=len(self._registry.get_all_models()),
            )

        success_rate = sum(1 for r in records if r.success) / len(records)
        avg_score = sum(r.score for r in records) / len(records)
        avg_latency = sum(r.duration_ms for r in records) / len(records)

        # Determiner le statut
        status = "healthy"
        if success_rate < 0.5:
            status = "degraded"
            issues.append(f"Taux de succes bas: {success_rate:.0%}")
        if avg_latency > 30000:
            status = "slow"
            issues.append(f"Latence elevee: {avg_latency/1000:.1f}s")

        # Verifier les quotas
        models = self._registry.get_all_models()
        exhausted = [m for m in models if self._registry.is_quota_likely_exceeded(m.id)]
        if exhausted:
            issues.append(f"Quota depasse: {', '.join(m.id for m in exhausted)}")

        return SystemHealth(
            status=status,
            uptime_seconds=uptime,
            total_tasks=len(records),
            success_rate=round(success_rate, 3),
            avg_score=round(avg_score, 1),
            avg_latency_ms=round(avg_latency, 0),
            active_models=len(models) - len(exhausted),
            issues=issues,
        )

    def _compute_performance(self) -> dict:
        """Metriques de performance."""
        records = self._memory._records
        if not records:
            return {}

        # Par periode (derniere heure, dernier jour, total)
        now = time.time()
        last_hour = [r for r in records if now - r.timestamp < 3600]
        last_day = [r for r in records if now - r.timestamp < 86400]

        def stats_for(subset):
            if not subset:
                return {"count": 0}
            return {
                "count": len(subset),
                "success_rate": sum(1 for r in subset if r.success) / len(subset),
                "avg_score": sum(r.score for r in subset) / len(subset),
                "avg_duration_ms": sum(r.duration_ms for r in subset) / len(subset),
                "avg_iterations": sum(r.iterations for r in subset) / len(subset),
            }

        return {
            "total": stats_for(records),
            "last_hour": stats_for(last_hour),
            "last_day": stats_for(last_day),
        }

    def _compute_models(self) -> dict:
        """Stats par modele."""
        models = self._registry.get_all_models()
        result = {}

        for model in models:
            stats = self._memory.get_model_stats(model.id)
            usage = self._registry.get_usage(model.id)
            quota_exceeded = self._registry.is_quota_likely_exceeded(model.id)

            result[model.id] = {
                "provider": model.provider,
                "tier": model.tier.value,
                "usage": usage,
                "quota": model.rpd,
                "quota_exceeded": quota_exceeded,
                "stats": {
                    "avg_score": stats.avg_score if stats else 0,
                    "success_rate": stats.success_rate if stats else 0,
                    "avg_duration_ms": stats.avg_duration_ms if stats else 0,
                    "total_tasks": stats.total_tasks if stats else 0,
                } if stats else None,
            }

        return result

    def _compute_costs(self) -> dict:
        """Metriques de cout."""
        records = self._memory._records
        if not records:
            return {"total": 0}

        total_cost = sum(r.cost_units for r in records)
        wasted_iterations = sum(max(0, r.iterations - 1) for r in records)

        return {
            "total_cost_units": round(total_cost, 2),
            "avg_cost_per_task": round(total_cost / len(records), 3) if records else 0,
            "wasted_iterations": wasted_iterations,
            "waste_rate": round(wasted_iterations / sum(r.iterations for r in records), 3) if records else 0,
        }

    def _compute_quality(self) -> dict:
        """Metriques de qualite."""
        records = self._memory._records
        if not records:
            return {}

        # Distribution des scores
        scores = [r.score for r in records]
        score_buckets = {
            "excellent_90+": sum(1 for s in scores if s >= 90),
            "good_75_90": sum(1 for s in scores if 75 <= s < 90),
            "acceptable_60_75": sum(1 for s in scores if 60 <= s < 75),
            "poor_below_60": sum(1 for s in scores if s < 60),
        }

        # Blockers
        all_blockers = []
        for r in records:
            all_blockers.extend(r.blocking_issues)

        return {
            "score_distribution": score_buckets,
            "total_blockers_detected": len(all_blockers),
            "unique_blocker_types": len(set(all_blockers)),
            "correction_rate": sum(1 for r in records if r.iterations > 1) / len(records),
        }

    def _compute_plans(self) -> dict:
        """Metriques sur les plans."""
        planned = [r for r in self._memory._records if r.plan_phases > 0]
        if not planned:
            return {"total": 0}

        return {
            "total": len(planned),
            "success_rate": sum(1 for r in planned if r.success) / len(planned),
            "avg_phases": sum(r.plan_phases for r in planned) / len(planned),
            "by_complexity": {
                complexity: sum(1 for r in planned if r.plan_complexity == complexity)
                for complexity in set(r.plan_complexity for r in planned)
            },
        }

    def _compute_insights(self) -> dict:
        """Insights du Self Improver."""
        if not self._self_improver:
            return {}

        try:
            report = self._self_improver.analyze()
            return {
                "weaknesses_count": len(report.weaknesses),
                "recommendations": report.recommendations[:5],
                "retry_hotspots": report.retry_hotspots[:3],
                "confidence": report.confidence,
            }
        except Exception:
            return {}

    # ─── Serialization ──────────────────────────────────────────────────

    def _serialize(self, data: DashboardData) -> dict:
        """Serialise le dashboard en dict exportable."""
        return {
            "health": asdict(data.health),
            "performance": data.performance,
            "models": data.models,
            "costs": data.costs,
            "quality": data.quality,
            "plans": data.plans,
            "insights": data.insights,
            "generated_at": data.generated_at,
        }
