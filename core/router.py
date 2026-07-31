"""Adaptive Router V6 — routage intelligent base sur les performances historiques.

Responsabilite unique: determiner le meilleur modele pour une tache donnee,
en combinant regles statiques et apprentissage par experience.

Le score de routage combine:
- historique (performance passee sur cette categorie)
- expertise (score moyen du modele pour ce type de tache)
- rapidite (temps de reponse moyen)
- cout (efficacite cout/qualite)
- quota (disponibilite restante)
- fiabilite (taux de succes pondere)

Le Router explique toujours pourquoi il choisit un modele.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

from core.config import Config
from core.registry import ModelRegistry
from core.memory import PerformanceMemory
from core.types import ModelInfo, TaskRequest, TaskTier

logger = logging.getLogger("orchestrator.router")


@dataclass
class RoutingScore:
    """Score detaille pour un modele candidat."""
    model_id: str
    provider: str
    total_score: float
    history_score: float = 0.0
    expertise_score: float = 0.0
    speed_score: float = 0.0
    cost_score: float = 0.0
    quota_score: float = 0.0
    reliability_score: float = 0.0
    reasons: list[str] = field(default_factory=list)


@dataclass
class RoutingDecision:
    """Resultat complet du routage avec explications."""
    model: ModelInfo
    scores: list[RoutingScore]
    reason: str
    decision_method: str


class TaskRouter:
    """Route intelligemment les taches vers les modeles.

    Priorite:
    1. Preference utilisateur (forcee)
    2. Score composite base sur l'historique
    3. Regles statiques (keywords)
    4. Selection par tier
    5. Fallback
    """

    # Poids des criteres dans le score composite
    WEIGHTS = {
        "history": 0.30,
        "expertise": 0.25,
        "speed": 0.10,
        "cost": 0.10,
        "quota": 0.10,
        "reliability": 0.15,
    }

    def __init__(self, config: Config, registry: ModelRegistry, memory: Optional[PerformanceMemory] = None):
        self._config = config
        self._registry = registry
        self._memory = memory

    def set_memory(self, memory: PerformanceMemory):
        """Permet d'injecter la memoire apres construction."""
        self._memory = memory

    def route(self, request: TaskRequest) -> ModelInfo:
        """Determine le meilleur modele pour cette tache."""
        decision = self.route_explained(request)
        return decision.model

    def route_explained(self, request: TaskRequest) -> RoutingDecision:
        """Route avec explication complete de la decision."""

        # 1. Preference forcee
        if request.preferred_model:
            model = self._registry.get_model(request.preferred_model)
            if model and not self._registry.is_quota_likely_exceeded(model.id):
                return RoutingDecision(
                    model=model,
                    scores=[],
                    reason=f"Modele force par l'utilisateur: {model.id}",
                    decision_method="user_override",
                )

        if request.preferred_provider:
            models = self._registry.get_models_by_provider(request.preferred_provider)
            model = self._pick_best_from_list(models, request.tier)
            if model:
                return RoutingDecision(
                    model=model,
                    scores=[],
                    reason=f"Provider force: {request.preferred_provider}",
                    decision_method="provider_override",
                )

        # 2. Score composite (si memoire disponible avec assez de donnees)
        category = request.metadata.get("category", "")
        difficulty = request.metadata.get("difficulty", "")

        if self._memory and category:
            scored = self._score_all_models(request, category, difficulty)
            if scored:
                best = scored[0]
                model = self._registry.get_model(best.model_id)
                if model:
                    logger.info(
                        "\n[ROUTER] Decision: %s (%s)\n"
                        "  Method: adaptive_scoring\n"
                        "  Category: %s | Difficulty: %s\n"
                        "  Score: %.1f\n"
                        "  Reasons: %s",
                        best.model_id, best.provider,
                        category, difficulty,
                        best.total_score,
                        "; ".join(best.reasons[:3]),
                    )
                    return RoutingDecision(
                        model=model,
                        scores=scored,
                        reason="; ".join(best.reasons[:3]),
                        decision_method="adaptive_scoring",
                    )

        # 3. Regles par keywords
        tier = request.tier or self._detect_tier(request.prompt)
        matched = self._match_rules(request.prompt)
        if matched:
            return RoutingDecision(
                model=matched,
                scores=[],
                reason=f"Regle de routage par mot-cle",
                decision_method="keyword_rule",
            )

        # 4. Selection par tier
        models = self._registry.get_models_by_tier(tier)
        if models:
            available = [m for m in models if not self._registry.is_quota_likely_exceeded(m.id)]
            if available:
                model = available[0]
                return RoutingDecision(
                    model=model,
                    scores=[],
                    reason=f"Selection par tier {tier.value}",
                    decision_method="tier_match",
                )

        # 5. Fallback
        all_models = self._registry.get_all_models()
        available = [m for m in all_models if not self._registry.is_quota_likely_exceeded(m.id)]
        model = available[0] if available else all_models[0]

        return RoutingDecision(
            model=model,
            scores=[],
            reason="Fallback: aucun modele specifique trouve",
            decision_method="fallback",
        )

    def get_current_ranking(self, category: str = "", difficulty: str = "") -> list[RoutingScore]:
        """API publique: classement actuel des modeles pour un contexte donne."""
        if not self._memory:
            return []

        all_models = self._registry.get_all_models()
        scores = []

        for model in all_models:
            score = self._compute_model_score(model, category, difficulty)
            scores.append(score)

        scores.sort(key=lambda s: s.total_score, reverse=True)
        return scores

    # ─── Scoring composite ──────────────────────────────────────────────

    def _score_all_models(self, request: TaskRequest, category: str, difficulty: str) -> list[RoutingScore]:
        """Calcule le score composite pour tous les modeles disponibles."""
        all_models = self._registry.get_all_models()
        available = [m for m in all_models if not self._registry.is_quota_likely_exceeded(m.id)]

        if not available:
            return []

        scores = []
        for model in available:
            score = self._compute_model_score(model, category, difficulty)
            scores.append(score)

        scores.sort(key=lambda s: s.total_score, reverse=True)
        return scores

    def _compute_model_score(self, model: ModelInfo, category: str, difficulty: str) -> RoutingScore:
        """Calcule le score composite d'un modele."""
        history = self._score_history(model.id, category, difficulty)
        expertise = self._score_expertise(model.id, category)
        speed = self._score_speed(model.id)
        cost = self._score_cost(model)
        quota = self._score_quota(model)
        reliability = self._score_reliability(model.id, category)

        total = (
            history * self.WEIGHTS["history"]
            + expertise * self.WEIGHTS["expertise"]
            + speed * self.WEIGHTS["speed"]
            + cost * self.WEIGHTS["cost"]
            + quota * self.WEIGHTS["quota"]
            + reliability * self.WEIGHTS["reliability"]
        )

        reasons = self._build_reasons(model, history, expertise, speed, cost, quota, reliability)

        return RoutingScore(
            model_id=model.id,
            provider=model.provider,
            total_score=round(total, 1),
            history_score=round(history, 1),
            expertise_score=round(expertise, 1),
            speed_score=round(speed, 1),
            cost_score=round(cost, 1),
            quota_score=round(quota, 1),
            reliability_score=round(reliability, 1),
            reasons=reasons,
        )

    def _score_history(self, model_id: str, category: str, difficulty: str) -> float:
        """Score base sur les performances passees (pondere dans le temps)."""
        if not self._memory:
            return 50.0
        return self._memory.should_prefer_model(model_id, category, difficulty) * 100

    def _score_expertise(self, model_id: str, category: str) -> float:
        """Score d'expertise: performances moyennes sur cette categorie."""
        if not self._memory:
            return 50.0

        stats = self._memory.get_model_stats(model_id)
        if not stats:
            return 50.0

        return min(100, stats.avg_score)

    def _score_speed(self, model_id: str) -> float:
        """Score de rapidite."""
        if not self._memory:
            return 50.0

        stats = self._memory.get_model_stats(model_id)
        if not stats:
            return 50.0

        return stats.speed_score

    def _score_cost(self, model: ModelInfo) -> float:
        """Score de cout (base sur le tier comme proxy)."""
        tier_costs = {
            TaskTier.LOW: 90.0,
            TaskTier.MEDIUM: 60.0,
            TaskTier.HIGH: 30.0,
        }
        return tier_costs.get(model.tier, 50.0)

    def _score_quota(self, model: ModelInfo) -> float:
        """Score de disponibilite quota."""
        usage = self._registry.get_usage(model.id)
        if model.rpd == 0:
            return 100.0
        ratio = usage / model.rpd
        if ratio >= 1.0:
            return 0.0
        if ratio >= 0.8:
            return 20.0
        if ratio >= 0.5:
            return 60.0
        return 100.0

    def _score_reliability(self, model_id: str, category: str) -> float:
        """Score de fiabilite base sur le taux de succes."""
        if not self._memory:
            return 50.0

        stats = self._memory.get_model_stats(model_id)
        if not stats:
            return 50.0

        return stats.reliability * 100

    def _build_reasons(
        self, model: ModelInfo,
        history: float, expertise: float, speed: float,
        cost: float, quota: float, reliability: float,
    ) -> list[str]:
        """Construit les raisons du choix."""
        reasons = []

        if history >= 70:
            reasons.append("bon historique")
        if expertise >= 75:
            reasons.append("expertise elevee")
        if speed >= 70:
            reasons.append("rapide")
        if cost >= 70:
            reasons.append("cout faible")
        if quota >= 80:
            reasons.append("quota disponible")
        if reliability >= 80:
            reasons.append("tres fiable")

        if history < 40:
            reasons.append("historique faible")
        if quota < 30:
            reasons.append("quota limite")
        if reliability < 50:
            reasons.append("fiabilite basse")

        return reasons if reasons else ["score equilibre"]

    # ─── Methodes auxiliaires ───────────────────────────────────────────

    def _detect_tier(self, prompt: str) -> TaskTier:
        prompt_lower = prompt.lower()
        rules = self._config.get_task_rules()

        for rule in rules:
            keywords = rule.get("keywords", [])
            if any(kw in prompt_lower for kw in keywords):
                tier_str = rule.get("tier", "medium")
                return TaskTier(tier_str)

        if len(prompt) > 500:
            return TaskTier.HIGH
        return TaskTier.MEDIUM

    def _match_rules(self, prompt: str) -> Optional[ModelInfo]:
        prompt_lower = prompt.lower()
        rules = self._config.get_task_rules()

        for rule in rules:
            keywords = rule.get("keywords", [])
            if any(kw in prompt_lower for kw in keywords):
                model_id = rule.get("model")
                if model_id:
                    model = self._registry.get_model(model_id)
                    if model and not self._registry.is_quota_likely_exceeded(model.id):
                        return model
        return None

    def _pick_best_from_list(self, models: list[ModelInfo], tier: Optional[TaskTier]) -> Optional[ModelInfo]:
        available = [m for m in models if not self._registry.is_quota_likely_exceeded(m.id)]
        if not available:
            return None
        if tier:
            tier_match = [m for m in available if m.tier == tier]
            if tier_match:
                return tier_match[0]
        return available[0]
