"""Cost Optimizer V11 — minimisation automatique des couts.

Responsabilite unique: determiner la strategie la plus economique
pour une tache donnee sans reduire la qualite en dessous du seuil acceptable.

Optimise:
- cout API (choisir le modele le moins cher qui satisfait la qualite)
- temps (minimiser les retries inutiles)
- iterations (eviter les corrections en choisissant mieux le modele)

Apprend:
- quand utiliser un modele premium (taches critiques/complexes)
- quand utiliser un modele gratuit (taches simples)
- quand faire cooperer plusieurs modeles (plans multi-phases)
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

from core.memory import PerformanceMemory, PerformanceRecord
from core.registry import ModelRegistry
from core.types import ModelInfo, TaskTier

logger = logging.getLogger("orchestrator.cost_optimizer")


@dataclass
class CostEstimate:
    """Estimation de cout pour un modele sur une tache."""
    model_id: str
    provider: str
    tier: str
    estimated_cost_units: float
    estimated_iterations: float
    estimated_duration_ms: float
    expected_score: float
    cost_efficiency: float  # score/cout
    recommendation: str = ""


@dataclass
class OptimizationResult:
    """Resultat de l'optimisation de cout."""
    recommended_model: str
    strategy: str
    estimates: list[CostEstimate] = field(default_factory=list)
    savings_vs_premium: float = 0.0
    quality_risk: str = "low"
    reasoning: str = ""


# Cout relatif par tier (unite arbitraire, 1 = base)
TIER_COSTS = {
    TaskTier.LOW: 0.1,
    TaskTier.MEDIUM: 1.0,
    TaskTier.HIGH: 5.0,
}


class CostOptimizer:
    """Minimise les couts tout en maintenant la qualite.

    Strategies:
    - economy: modele le moins cher qui peut reussir
    - balanced: meilleur rapport qualite/prix
    - quality: meilleur modele quel que soit le cout
    - adaptive: apprend du passe pour optimiser
    """

    def __init__(
        self,
        registry: ModelRegistry,
        memory: Optional[PerformanceMemory] = None,
    ):
        self._registry = registry
        self._memory = memory

    def optimize(
        self,
        category: str,
        difficulty: str,
        min_score: float = 70.0,
        strategy: str = "adaptive",
    ) -> OptimizationResult:
        """Determine le meilleur modele en termes de cout/qualite."""
        available = self._get_available_models()
        if not available:
            return OptimizationResult(
                recommended_model="",
                strategy=strategy,
                reasoning="Aucun modele disponible.",
            )

        estimates = []
        for model in available:
            estimate = self._estimate_cost(model, category, difficulty)
            estimates.append(estimate)

        estimates.sort(key=lambda e: e.cost_efficiency, reverse=True)

        if strategy == "economy":
            result = self._strategy_economy(estimates, min_score)
        elif strategy == "quality":
            result = self._strategy_quality(estimates)
        elif strategy == "balanced":
            result = self._strategy_balanced(estimates, min_score)
        else:
            result = self._strategy_adaptive(estimates, min_score, category, difficulty)

        result.estimates = estimates

        # Calcul des economies vs premium
        if estimates:
            premium_cost = max(e.estimated_cost_units for e in estimates)
            chosen_cost = next(
                (e.estimated_cost_units for e in estimates if e.model_id == result.recommended_model),
                premium_cost,
            )
            if premium_cost > 0:
                result.savings_vs_premium = round((1 - chosen_cost / premium_cost) * 100, 1)

        logger.info(
            "\n[COST-OPTIMIZER] Decision\n"
            "  Strategy: %s\n"
            "  Category: %s | Difficulty: %s\n"
            "  Recommended: %s\n"
            "  Savings vs premium: %.0f%%\n"
            "  Quality risk: %s",
            strategy, category, difficulty,
            result.recommended_model, result.savings_vs_premium, result.quality_risk,
        )

        return result

    def estimate_task_cost(self, model: ModelInfo, category: str, difficulty: str) -> float:
        """Estime le cout total d'une tache (avec retries potentiels)."""
        estimate = self._estimate_cost(model, category, difficulty)
        return estimate.estimated_cost_units * estimate.estimated_iterations

    def get_cost_report(self) -> dict:
        """Rapport global des couts."""
        if not self._memory:
            return {"message": "Pas de donnees de cout."}

        records = self._memory._records
        if not records:
            return {"total_cost": 0, "records": 0}

        total_cost = sum(r.cost_units for r in records)
        total_iterations = sum(r.iterations for r in records)
        wasted_iterations = sum(max(0, r.iterations - 1) for r in records)

        by_model = {}
        for r in records:
            if r.model_id not in by_model:
                by_model[r.model_id] = {"cost": 0.0, "tasks": 0, "iterations": 0}
            by_model[r.model_id]["cost"] += r.cost_units
            by_model[r.model_id]["tasks"] += 1
            by_model[r.model_id]["iterations"] += r.iterations

        return {
            "total_cost": round(total_cost, 2),
            "total_tasks": len(records),
            "total_iterations": total_iterations,
            "wasted_iterations": wasted_iterations,
            "waste_rate": round(wasted_iterations / total_iterations, 3) if total_iterations else 0,
            "avg_cost_per_task": round(total_cost / len(records), 3) if records else 0,
            "by_model": by_model,
        }

    def simulate(
        self, category: str, difficulty: str, n_tasks: int = 10
    ) -> dict:
        """Simule le cout de N taches avec differentes strategies."""
        strategies = ["economy", "balanced", "quality", "adaptive"]
        results = {}

        for strategy in strategies:
            opt = self.optimize(category, difficulty, strategy=strategy)
            if opt.recommended_model:
                estimate = next(
                    (e for e in opt.estimates if e.model_id == opt.recommended_model), None
                )
                if estimate:
                    results[strategy] = {
                        "model": opt.recommended_model,
                        "cost_per_task": estimate.estimated_cost_units,
                        "total_cost": estimate.estimated_cost_units * n_tasks,
                        "expected_score": estimate.expected_score,
                        "quality_risk": opt.quality_risk,
                    }

        return results

    # ─── Strategies ─────────────────────────────────────────────────────

    def _strategy_economy(self, estimates: list[CostEstimate], min_score: float) -> OptimizationResult:
        """Modele le moins cher qui peut atteindre le score minimum."""
        viable = [e for e in estimates if e.expected_score >= min_score]
        if not viable:
            viable = estimates

        cheapest = min(viable, key=lambda e: e.estimated_cost_units)
        quality_risk = "high" if cheapest.expected_score < min_score else "low"

        return OptimizationResult(
            recommended_model=cheapest.model_id,
            strategy="economy",
            quality_risk=quality_risk,
            reasoning=f"Modele le moins cher viable: {cheapest.model_id} (score attendu: {cheapest.expected_score:.0f})",
        )

    def _strategy_quality(self, estimates: list[CostEstimate]) -> OptimizationResult:
        """Meilleur modele quel que soit le cout."""
        best = max(estimates, key=lambda e: e.expected_score)
        return OptimizationResult(
            recommended_model=best.model_id,
            strategy="quality",
            quality_risk="low",
            reasoning=f"Meilleur score attendu: {best.model_id} ({best.expected_score:.0f})",
        )

    def _strategy_balanced(self, estimates: list[CostEstimate], min_score: float) -> OptimizationResult:
        """Meilleur rapport qualite/prix."""
        viable = [e for e in estimates if e.expected_score >= min_score * 0.9]
        if not viable:
            viable = estimates

        best = max(viable, key=lambda e: e.cost_efficiency)
        return OptimizationResult(
            recommended_model=best.model_id,
            strategy="balanced",
            quality_risk="low" if best.expected_score >= min_score else "medium",
            reasoning=f"Meilleur rapport Q/P: {best.model_id} (efficacite: {best.cost_efficiency:.1f})",
        )

    def _strategy_adaptive(
        self, estimates: list[CostEstimate], min_score: float,
        category: str, difficulty: str,
    ) -> OptimizationResult:
        """Apprend du passe: si une categorie echoue souvent, choisir premium."""
        if not self._memory:
            return self._strategy_balanced(estimates, min_score)

        retry_stats = self._memory.get_retry_stats()
        cat_stats = retry_stats.get(category, {})

        if cat_stats and cat_stats.get("multi_retry_rate", 0) > 0.5:
            return OptimizationResult(
                recommended_model=max(estimates, key=lambda e: e.expected_score).model_id,
                strategy="adaptive",
                quality_risk="low",
                reasoning=f"Categorie {category} provoque beaucoup de retries → premium choisi",
            )

        return self._strategy_balanced(estimates, min_score)

    # ─── Estimation ─────────────────────────────────────────────────────

    def _estimate_cost(self, model: ModelInfo, category: str, difficulty: str) -> CostEstimate:
        """Estime le cout d'un modele pour une tache."""
        base_cost = TIER_COSTS.get(model.tier, 1.0)

        # Ajuster selon l'historique
        expected_score = 65.0
        expected_iterations = 2.0
        expected_duration = 5000.0

        if self._memory:
            stats = self._memory.get_model_stats(model.id)
            if stats:
                expected_score = stats.avg_score
                expected_iterations = stats.avg_iterations
                expected_duration = stats.avg_duration_ms

        estimated_total_cost = base_cost * expected_iterations
        cost_efficiency = expected_score / estimated_total_cost if estimated_total_cost > 0 else 0

        recommendation = ""
        if cost_efficiency > 50:
            recommendation = "Excellent rapport qualite/prix"
        elif cost_efficiency > 20:
            recommendation = "Bon rapport"
        else:
            recommendation = "Cher pour la qualite obtenue"

        return CostEstimate(
            model_id=model.id,
            provider=model.provider,
            tier=model.tier.value,
            estimated_cost_units=round(estimated_total_cost, 3),
            estimated_iterations=round(expected_iterations, 1),
            estimated_duration_ms=round(expected_duration, 0),
            expected_score=round(expected_score, 1),
            cost_efficiency=round(cost_efficiency, 1),
            recommendation=recommendation,
        )

    def _get_available_models(self) -> list[ModelInfo]:
        all_models = self._registry.get_all_models()
        return [m for m in all_models if not self._registry.is_quota_likely_exceeded(m.id)]
