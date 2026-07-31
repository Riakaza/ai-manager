"""Self Improvement V10 — apprentissage des erreurs et recommandations automatiques.

Responsabilite unique: analyser l'historique des executions pour
comprendre les patterns d'echec et generer des recommandations
qui influencent le Router et le Planner.

Questions auxquelles ce composant repond:
- Pourquoi des corrections ont-elles ete necessaires?
- Pourquoi un modele a-t-il echoue?
- Quels blockers reviennent souvent?
- Quelles categories provoquent le plus de retries?

Les recommandations sont utilisees par le Router pour ponderer ses choix.
"""

import logging
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Optional

from core.memory import PerformanceMemory, PerformanceRecord

logger = logging.getLogger("orchestrator.self_improve")


@dataclass
class ModelWeakness:
    """Faiblesse identifiee d'un modele."""
    model_id: str
    category: str
    issue: str
    frequency: int
    severity: str = "medium"
    recommendation: str = ""


@dataclass
class ImprovementReport:
    """Rapport complet d'analyse des performances."""
    weaknesses: list[ModelWeakness] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    model_affinities: dict = field(default_factory=dict)
    retry_hotspots: list[dict] = field(default_factory=list)
    blocker_patterns: list[dict] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class RoutingBias:
    """Biais a appliquer au routage base sur l'apprentissage."""
    model_id: str
    category: str
    bias: float  # -1.0 (eviter) a +1.0 (favoriser)
    reason: str


class SelfImprover:
    """Analyse l'historique et genere des recommandations.

    N'execute rien. Produit des insights que les autres composants utilisent.
    """

    MIN_RECORDS = 5
    WEAKNESS_THRESHOLD = 0.6
    STRENGTH_THRESHOLD = 0.8

    def __init__(self, memory: PerformanceMemory):
        self._memory = memory

    def analyze(self) -> ImprovementReport:
        """Analyse complete de l'historique."""
        records = self._memory._records
        if len(records) < self.MIN_RECORDS:
            return ImprovementReport(
                recommendations=["Pas assez de donnees pour analyser."],
                confidence=0.0,
            )

        weaknesses = self._find_weaknesses(records)
        recommendations = self._generate_recommendations(records, weaknesses)
        affinities = self._compute_affinities(records)
        retry_hotspots = self._find_retry_hotspots(records)
        blocker_patterns = self._find_blocker_patterns(records)

        confidence = min(1.0, len(records) / 50)

        report = ImprovementReport(
            weaknesses=weaknesses,
            recommendations=recommendations,
            model_affinities=affinities,
            retry_hotspots=retry_hotspots,
            blocker_patterns=blocker_patterns,
            confidence=confidence,
        )

        logger.info(
            "\n[SELF-IMPROVE] Analysis complete\n"
            "  Records: %d\n"
            "  Weaknesses: %d\n"
            "  Recommendations: %d\n"
            "  Confidence: %.0f%%",
            len(records), len(weaknesses),
            len(recommendations), confidence * 100,
        )

        return report

    def get_routing_biases(self) -> list[RoutingBias]:
        """Calcule les biais de routage bases sur l'apprentissage."""
        records = self._memory._records
        if len(records) < self.MIN_RECORDS:
            return []

        biases = []
        by_model_cat = self._group_by_model_category(records)

        for (model_id, category), cat_records in by_model_cat.items():
            if len(cat_records) < 3:
                continue

            success_rate = sum(1 for r in cat_records if r.success) / len(cat_records)
            avg_score = sum(r.score for r in cat_records) / len(cat_records)

            if success_rate < self.WEAKNESS_THRESHOLD and avg_score < 60:
                biases.append(RoutingBias(
                    model_id=model_id,
                    category=category,
                    bias=-0.5,
                    reason=f"Taux echec {1-success_rate:.0%}, score moyen {avg_score:.0f}",
                ))
            elif success_rate > self.STRENGTH_THRESHOLD and avg_score > 80:
                biases.append(RoutingBias(
                    model_id=model_id,
                    category=category,
                    bias=0.3,
                    reason=f"Excellent: succes {success_rate:.0%}, score {avg_score:.0f}",
                ))

        return biases

    def get_correction_insights(self) -> dict:
        """Analyse pourquoi des corrections sont necessaires."""
        records = self._memory._records
        corrected = [r for r in records if r.iterations > 1]

        if not corrected:
            return {"message": "Aucune correction enregistree."}

        by_category = defaultdict(list)
        for r in corrected:
            by_category[r.task_category].append(r)

        insights = {
            "total_corrected": len(corrected),
            "correction_rate": len(corrected) / len(records),
            "by_category": {},
        }

        for cat, cat_records in by_category.items():
            avg_iterations = sum(r.iterations for r in cat_records) / len(cat_records)
            common_blockers = defaultdict(int)
            for r in cat_records:
                for b in r.blocking_issues:
                    common_blockers[b] += 1

            insights["by_category"][cat] = {
                "count": len(cat_records),
                "avg_iterations": round(avg_iterations, 1),
                "top_blockers": dict(sorted(common_blockers.items(), key=lambda x: x[1], reverse=True)[:5]),
            }

        return insights

    # ─── Analyses internes ──────────────────────────────────────────────

    def _find_weaknesses(self, records: list[PerformanceRecord]) -> list[ModelWeakness]:
        """Identifie les faiblesses par modele et categorie."""
        weaknesses = []
        by_model_cat = self._group_by_model_category(records)

        for (model_id, category), cat_records in by_model_cat.items():
            if len(cat_records) < 3:
                continue

            success_rate = sum(1 for r in cat_records if r.success) / len(cat_records)
            avg_score = sum(r.score for r in cat_records) / len(cat_records)
            avg_iterations = sum(r.iterations for r in cat_records) / len(cat_records)

            if success_rate < self.WEAKNESS_THRESHOLD:
                weaknesses.append(ModelWeakness(
                    model_id=model_id,
                    category=category,
                    issue=f"Taux d'echec eleve ({1-success_rate:.0%})",
                    frequency=len(cat_records),
                    severity="high",
                    recommendation=f"Eviter {model_id} pour {category}",
                ))

            if avg_iterations > 3:
                weaknesses.append(ModelWeakness(
                    model_id=model_id,
                    category=category,
                    issue=f"Trop de corrections necessaires (moy: {avg_iterations:.1f})",
                    frequency=len(cat_records),
                    severity="medium",
                    recommendation=f"{model_id} necessite beaucoup d'iterations sur {category}",
                ))

            # Blockers recurrents
            blocker_freq = defaultdict(int)
            for r in cat_records:
                for b in r.blocking_issues:
                    blocker_freq[b] += 1

            for blocker, count in blocker_freq.items():
                if count >= 3:
                    weaknesses.append(ModelWeakness(
                        model_id=model_id,
                        category=category,
                        issue=f"Blocker recurrent: {blocker}",
                        frequency=count,
                        severity="high" if "secret" in blocker.lower() else "medium",
                        recommendation=f"{model_id} produit souvent '{blocker}' sur {category}",
                    ))

        return weaknesses

    def _generate_recommendations(
        self, records: list[PerformanceRecord], weaknesses: list[ModelWeakness]
    ) -> list[str]:
        """Genere des recommandations textuelles."""
        recommendations = []

        # Recommandations par faiblesse
        for w in weaknesses[:5]:
            recommendations.append(w.recommendation)

        # Recommandations globales
        by_model = defaultdict(list)
        for r in records:
            by_model[r.model_id].append(r)

        for model_id, model_records in by_model.items():
            if len(model_records) < 5:
                continue

            avg_score = sum(r.score for r in model_records) / len(model_records)
            avg_duration = sum(r.duration_ms for r in model_records) / len(model_records)

            if avg_score < 60:
                recommendations.append(f"{model_id}: performances globales basses (score moy: {avg_score:.0f})")
            if avg_duration > 15000:
                recommendations.append(f"{model_id}: lent (moy: {avg_duration/1000:.1f}s)")

        return recommendations[:10]

    def _compute_affinities(self, records: list[PerformanceRecord]) -> dict:
        """Calcule les affinites modele/categorie."""
        by_model_cat = self._group_by_model_category(records)
        affinities = {}

        for (model_id, category), cat_records in by_model_cat.items():
            if len(cat_records) < 3:
                continue

            avg_score = sum(r.score for r in cat_records) / len(cat_records)
            success_rate = sum(1 for r in cat_records if r.success) / len(cat_records)

            if model_id not in affinities:
                affinities[model_id] = {}

            affinities[model_id][category] = {
                "score": round(avg_score, 1),
                "success_rate": round(success_rate, 2),
                "samples": len(cat_records),
                "affinity": "strong" if avg_score > 80 else ("weak" if avg_score < 60 else "neutral"),
            }

        return affinities

    def _find_retry_hotspots(self, records: list[PerformanceRecord]) -> list[dict]:
        """Identifie les combinaisons qui provoquent le plus de retries."""
        by_cat = defaultdict(list)
        for r in records:
            by_cat[r.task_category].append(r.iterations)

        hotspots = []
        for cat, iterations in by_cat.items():
            if len(iterations) < 3:
                continue
            avg = sum(iterations) / len(iterations)
            multi_rate = sum(1 for i in iterations if i > 1) / len(iterations)
            if multi_rate > 0.5 or avg > 2:
                hotspots.append({
                    "category": cat,
                    "avg_iterations": round(avg, 1),
                    "multi_retry_rate": round(multi_rate, 2),
                    "samples": len(iterations),
                })

        hotspots.sort(key=lambda h: h["avg_iterations"], reverse=True)
        return hotspots[:5]

    def _find_blocker_patterns(self, records: list[PerformanceRecord]) -> list[dict]:
        """Identifie les blockers les plus frequents globalement."""
        all_blockers = defaultdict(int)
        for r in records:
            for b in r.blocking_issues:
                all_blockers[b] += 1

        patterns = [
            {"blocker": b, "frequency": count, "rate": count / len(records)}
            for b, count in sorted(all_blockers.items(), key=lambda x: x[1], reverse=True)
        ]
        return patterns[:10]

    # ─── Utils ──────────────────────────────────────────────────────────

    def _group_by_model_category(
        self, records: list[PerformanceRecord]
    ) -> dict[tuple[str, str], list[PerformanceRecord]]:
        grouped = defaultdict(list)
        for r in records:
            grouped[(r.model_id, r.task_category)].append(r)
        return dict(grouped)
