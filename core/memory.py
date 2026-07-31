"""Adaptive Memory V5 — apprentissage par experience avec ponderation temporelle.

Responsabilite unique: stocker, analyser et restituer les performances historiques
des modeles. Repond a des questions comme:
- Quel modele est le meilleur pour FastAPI?
- Quel modele est le plus rapide?
- Quel modele echoue le moins?

Le ranking est dynamique: les performances recentes pesent plus que les anciennes.
"""

import json
import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
from collections import defaultdict


@dataclass
class PerformanceRecord:
    timestamp: float
    model_id: str
    provider: str
    task_category: str
    task_difficulty: str
    score: float
    duration_ms: float
    iterations: int
    success: bool
    mode_used: str
    initial_score: float = 0.0
    blocking_issues: list = field(default_factory=list)
    problems_fixed: list = field(default_factory=list)
    scoring_profile: str = "default"
    confidence: str = "medium"
    plan_complexity: str = ""
    plan_phases: int = 0
    plan_execution_mode: str = ""
    corrections_count: int = 0
    cost_units: float = 0.0


@dataclass
class ModelRanking:
    model_id: str
    provider: str
    avg_score: float
    success_rate: float
    avg_duration_ms: float
    avg_iterations: float
    total_tasks: int
    weighted_score: float = 0.0
    reliability: float = 0.0
    speed_score: float = 0.0
    cost_efficiency: float = 0.0


@dataclass
class ModelInsight:
    model_id: str
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    best_categories: list[str] = field(default_factory=list)
    worst_categories: list[str] = field(default_factory=list)
    avg_score: float = 0.0
    trend: str = "stable"


class PerformanceMemory:
    """Memoire adaptative: stocke, apprend et recommande.

    Ponderation temporelle: les enregistrements recents comptent plus.
    Decay factor: 0.95^(jours depuis enregistrement).
    """

    DECAY_FACTOR = 0.95
    MIN_RECORDS_FOR_RANKING = 3

    def __init__(self, data_dir: Optional[str] = None):
        self._dir = Path(data_dir) if data_dir else Path(__file__).parent.parent / "data"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._file = self._dir / "performance.jsonl"
        self._records: list[PerformanceRecord] = []
        self._load()

    def _load(self):
        if self._file.exists():
            with open(self._file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            self._records.append(PerformanceRecord(**{
                                k: v for k, v in data.items()
                                if k in PerformanceRecord.__dataclass_fields__
                            }))
                        except (json.JSONDecodeError, TypeError):
                            continue

    def record(self, entry: PerformanceRecord):
        """Enregistre un nouveau resultat."""
        self._records.append(entry)
        with open(self._file, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry)) + "\n")

    # ─── Queries principales ────────────────────────────────────────────

    def get_best_model(self, category: str = "", difficulty: str = "") -> Optional[str]:
        """Retourne le meilleur modele pour un contexte donne (weighted)."""
        ranking = self.get_ranking(category, difficulty)
        if ranking:
            return ranking[0].model_id
        return None

    def get_fastest_model(self, category: str = "") -> Optional[str]:
        """Quel modele est le plus rapide?"""
        filtered = self._filter(category=category)
        if not filtered:
            return None

        by_model = self._group_by_model(filtered)
        fastest = min(
            by_model.items(),
            key=lambda kv: sum(r.duration_ms for r in kv[1]) / len(kv[1]),
        )
        return fastest[0]

    def get_most_reliable_model(self, category: str = "") -> Optional[str]:
        """Quel modele echoue le moins?"""
        filtered = self._filter(category=category)
        if not filtered:
            return None

        by_model = self._group_by_model(filtered)
        most_reliable = max(
            by_model.items(),
            key=lambda kv: sum(1 for r in kv[1] if r.success) / len(kv[1]),
        )
        return most_reliable[0]

    def get_best_for_category(self, category: str) -> Optional[str]:
        """Quel modele produit le meilleur code pour cette categorie?"""
        return self.get_best_model(category=category)

    # ─── Ranking dynamique pondéré ──────────────────────────────────────

    def get_ranking(self, category: str = "", difficulty: str = "") -> list[ModelRanking]:
        """Classement dynamique avec ponderation temporelle."""
        filtered = self._filter(category=category, difficulty=difficulty)
        if not filtered:
            return []

        by_model = self._group_by_model(filtered)
        now = time.time()
        rankings = []

        for model_id, records in by_model.items():
            if len(records) < self.MIN_RECORDS_FOR_RANKING:
                continue

            weighted_score = self._compute_weighted_score(records, now)
            n = len(records)
            avg_score = sum(r.score for r in records) / n
            success_rate = sum(1 for r in records if r.success) / n
            avg_duration = sum(r.duration_ms for r in records) / n
            avg_iterations = sum(r.iterations for r in records) / n

            reliability = self._compute_reliability(records)
            speed_score = self._compute_speed_score(avg_duration, filtered)
            cost_efficiency = self._compute_cost_efficiency(records)

            rankings.append(ModelRanking(
                model_id=model_id,
                provider=records[0].provider,
                avg_score=round(avg_score, 1),
                success_rate=round(success_rate, 3),
                avg_duration_ms=round(avg_duration, 0),
                avg_iterations=round(avg_iterations, 1),
                total_tasks=n,
                weighted_score=round(weighted_score, 1),
                reliability=round(reliability, 3),
                speed_score=round(speed_score, 1),
                cost_efficiency=round(cost_efficiency, 1),
            ))

        rankings.sort(key=lambda r: r.weighted_score, reverse=True)
        return rankings

    # ─── Insights et recommandations ────────────────────────────────────

    def get_model_insight(self, model_id: str) -> Optional[ModelInsight]:
        """Analyse complete d'un modele: forces, faiblesses, tendances."""
        records = [r for r in self._records if r.model_id == model_id]
        if not records:
            return None

        insight = ModelInsight(model_id=model_id)
        insight.avg_score = sum(r.score for r in records) / len(records)

        # Categorie performances
        by_cat = defaultdict(list)
        for r in records:
            by_cat[r.task_category].append(r.score)

        cat_avgs = {cat: sum(scores) / len(scores) for cat, scores in by_cat.items() if len(scores) >= 2}
        if cat_avgs:
            sorted_cats = sorted(cat_avgs.items(), key=lambda x: x[1], reverse=True)
            insight.best_categories = [c for c, _ in sorted_cats[:3] if cat_avgs[c] >= 70]
            insight.worst_categories = [c for c, _ in sorted_cats[-3:] if cat_avgs[c] < 70]

        # Forces et faiblesses
        success_rate = sum(1 for r in records if r.success) / len(records)
        avg_duration = sum(r.duration_ms for r in records) / len(records)
        avg_iterations = sum(r.iterations for r in records) / len(records)

        if success_rate >= 0.9:
            insight.strengths.append("Tres fiable")
        if avg_duration < 3000:
            insight.strengths.append("Rapide")
        if avg_iterations <= 1.5:
            insight.strengths.append("Precise des la premiere tentative")
        if insight.avg_score >= 80:
            insight.strengths.append("Score eleve")

        if success_rate < 0.6:
            insight.weaknesses.append("Taux d'echec eleve")
        if avg_duration > 10000:
            insight.weaknesses.append("Lent")
        if avg_iterations > 3:
            insight.weaknesses.append("Necessite beaucoup de corrections")
        if insight.avg_score < 60:
            insight.weaknesses.append("Scores bas")

        # Tendance
        insight.trend = self._compute_trend(records)

        return insight

    def get_recommendations(self) -> list[str]:
        """Genere des recommandations automatiques basees sur l'historique."""
        recommendations = []
        if len(self._records) < 10:
            return ["Pas assez de donnees pour des recommandations."]

        by_model = self._group_by_model(self._records)

        for model_id, records in by_model.items():
            if len(records) < 5:
                continue
            insight = self.get_model_insight(model_id)
            if not insight:
                continue

            if insight.best_categories:
                recommendations.append(
                    f"{model_id} excelle en: {', '.join(insight.best_categories)}"
                )
            if insight.worst_categories:
                recommendations.append(
                    f"{model_id} faible en: {', '.join(insight.worst_categories)}"
                )
            if insight.trend == "declining":
                recommendations.append(
                    f"{model_id}: performances en baisse recemment"
                )

        return recommendations if recommendations else ["Performances stables."]

    # ─── Plan history ───────────────────────────────────────────────────

    def get_plan_history(self, complexity: str = "", limit: int = 20) -> list[dict]:
        """Retourne l'historique des plans executes."""
        planned = [r for r in self._records if r.plan_phases > 0]
        if complexity:
            planned = [r for r in planned if r.plan_complexity == complexity]
        planned = planned[-limit:]

        return [
            {
                "task_category": r.task_category,
                "complexity": r.plan_complexity,
                "phases": r.plan_phases,
                "execution_mode": r.plan_execution_mode,
                "score": r.score,
                "iterations": r.iterations,
                "success": r.success,
                "duration_ms": r.duration_ms,
            }
            for r in planned
        ]

    # ─── Stats et statistiques globales ─────────────────────────────────

    def get_model_stats(self, model_id: str) -> Optional[ModelRanking]:
        """Stats detaillees pour un modele specifique."""
        records = [r for r in self._records if r.model_id == model_id]
        if not records:
            return None
        n = len(records)
        now = time.time()
        return ModelRanking(
            model_id=model_id,
            provider=records[0].provider,
            avg_score=sum(r.score for r in records) / n,
            success_rate=sum(1 for r in records if r.success) / n,
            avg_duration_ms=sum(r.duration_ms for r in records) / n,
            avg_iterations=sum(r.iterations for r in records) / n,
            total_tasks=n,
            weighted_score=self._compute_weighted_score(records, now),
            reliability=self._compute_reliability(records),
            speed_score=self._compute_speed_score(
                sum(r.duration_ms for r in records) / n, self._records
            ),
            cost_efficiency=self._compute_cost_efficiency(records),
        )

    def get_common_errors(self, model_id: str = "", category: str = "") -> dict[str, int]:
        """Erreurs frequentes."""
        filtered = self._records
        if model_id:
            filtered = [r for r in filtered if r.model_id == model_id]
        if category:
            filtered = [r for r in filtered if r.task_category == category]

        failures = [r for r in filtered if not r.success]
        error_categories = defaultdict(int)
        for r in failures:
            error_categories[f"{r.task_category}/{r.task_difficulty}"] += 1

        return dict(sorted(error_categories.items(), key=lambda x: x[1], reverse=True))

    def get_blocker_frequency(self, model_id: str = "") -> dict[str, int]:
        """Frequence des types de blockers par modele."""
        filtered = self._records
        if model_id:
            filtered = [r for r in filtered if r.model_id == model_id]

        blockers = defaultdict(int)
        for r in filtered:
            for issue in r.blocking_issues:
                blockers[issue] += 1

        return dict(sorted(blockers.items(), key=lambda x: x[1], reverse=True))

    def get_retry_stats(self, model_id: str = "") -> dict:
        """Stats sur les retries: quelles categories en provoquent le plus."""
        filtered = self._records
        if model_id:
            filtered = [r for r in filtered if r.model_id == model_id]

        by_cat = defaultdict(list)
        for r in filtered:
            by_cat[r.task_category].append(r.iterations)

        return {
            cat: {
                "avg_iterations": sum(iters) / len(iters),
                "max_iterations": max(iters),
                "multi_retry_rate": sum(1 for i in iters if i > 1) / len(iters),
            }
            for cat, iters in by_cat.items()
            if len(iters) >= 2
        }

    def should_prefer_model(self, model_id: str, category: str, difficulty: str) -> float:
        """Score de confiance 0-1 pour ce modele sur cette tache (pour le router)."""
        records = [
            r for r in self._records
            if r.model_id == model_id and r.task_category == category
        ]
        if not records:
            return 0.5

        now = time.time()
        weighted_sum = 0.0
        total_weight = 0.0

        for r in records[-30:]:
            weight = self._time_weight(r.timestamp, now)
            weighted_sum += r.score * weight
            total_weight += 100.0 * weight

        return weighted_sum / total_weight if total_weight else 0.5

    def get_summary(self) -> dict:
        """Resume global de la memoire."""
        if not self._records:
            return {"total_records": 0, "models": [], "categories": []}

        models = list(set(r.model_id for r in self._records))
        categories = list(set(r.task_category for r in self._records))
        planned_records = [r for r in self._records if r.plan_phases > 0]

        summary = {
            "total_records": len(self._records),
            "models": models,
            "categories": categories,
            "overall_success_rate": sum(1 for r in self._records if r.success) / len(self._records),
            "avg_score": sum(r.score for r in self._records) / len(self._records),
            "avg_duration_ms": sum(r.duration_ms for r in self._records) / len(self._records),
            "avg_iterations": sum(r.iterations for r in self._records) / len(self._records),
        }

        if planned_records:
            summary["plans"] = {
                "total_plans": len(planned_records),
                "avg_phases": sum(r.plan_phases for r in planned_records) / len(planned_records),
                "plan_success_rate": sum(1 for r in planned_records if r.success) / len(planned_records),
            }

        return summary

    # ─── Methodes internes de calcul ────────────────────────────────────

    def _filter(self, category: str = "", difficulty: str = "") -> list[PerformanceRecord]:
        filtered = self._records
        if category:
            filtered = [r for r in filtered if r.task_category == category]
        if difficulty:
            filtered = [r for r in filtered if r.task_difficulty == difficulty]
        return filtered

    def _group_by_model(self, records: list[PerformanceRecord]) -> dict[str, list[PerformanceRecord]]:
        by_model: dict[str, list[PerformanceRecord]] = defaultdict(list)
        for r in records:
            by_model[r.model_id].append(r)
        return dict(by_model)

    def _time_weight(self, record_timestamp: float, now: float) -> float:
        """Ponderation temporelle: 0.95^(jours depuis l'evenement)."""
        days_ago = (now - record_timestamp) / 86400
        return self.DECAY_FACTOR ** max(0, days_ago)

    def _compute_weighted_score(self, records: list[PerformanceRecord], now: float) -> float:
        """Score moyen pondere par le temps."""
        if not records:
            return 0.0

        weighted_sum = 0.0
        total_weight = 0.0

        for r in records:
            w = self._time_weight(r.timestamp, now)
            weighted_sum += r.score * w
            total_weight += w

        return weighted_sum / total_weight if total_weight else 0.0

    def _compute_reliability(self, records: list[PerformanceRecord]) -> float:
        """Fiabilite: ratio succes pondere par le temps."""
        if not records:
            return 0.0

        now = time.time()
        weighted_success = 0.0
        total_weight = 0.0

        for r in records:
            w = self._time_weight(r.timestamp, now)
            weighted_success += (1.0 if r.success else 0.0) * w
            total_weight += w

        return weighted_success / total_weight if total_weight else 0.0

    def _compute_speed_score(self, avg_duration: float, all_records: list[PerformanceRecord]) -> float:
        """Score de rapidite 0-100 relatif aux autres."""
        if not all_records:
            return 50.0

        all_durations = [r.duration_ms for r in all_records if r.duration_ms > 0]
        if not all_durations:
            return 50.0

        global_avg = sum(all_durations) / len(all_durations)
        if global_avg == 0:
            return 50.0

        ratio = avg_duration / global_avg
        return max(0, min(100, 100 - (ratio - 1) * 50))

    def _compute_cost_efficiency(self, records: list[PerformanceRecord]) -> float:
        """Efficacite cout: score par unite de cout."""
        records_with_cost = [r for r in records if r.cost_units > 0]
        if not records_with_cost:
            return 50.0

        avg_score = sum(r.score for r in records_with_cost) / len(records_with_cost)
        avg_cost = sum(r.cost_units for r in records_with_cost) / len(records_with_cost)

        if avg_cost == 0:
            return 100.0

        return min(100, avg_score / avg_cost * 10)

    def _compute_trend(self, records: list[PerformanceRecord]) -> str:
        """Determine la tendance: improving, declining, stable."""
        if len(records) < 6:
            return "stable"

        recent = records[-5:]
        older = records[-10:-5]

        if not older:
            return "stable"

        recent_avg = sum(r.score for r in recent) / len(recent)
        older_avg = sum(r.score for r in older) / len(older)
        delta = recent_avg - older_avg

        if delta > 5:
            return "improving"
        if delta < -5:
            return "declining"
        return "stable"
