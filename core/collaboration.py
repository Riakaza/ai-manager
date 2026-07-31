"""Collaboration Engine V9 — orchestration multi-modeles par phase.

Responsabilite unique: assigner et coordonner differents modeles
pour les phases d'un plan, en exploitant les forces de chacun.

Chaque phase peut etre confiee a un modele different:
- Architecture → modele le plus architecte
- Backend → modele le meilleur en code
- Security → modele le plus vigilant
- Tests → modele le plus rapide

Le Collaboration Engine ne genere pas de code.
Il coordonne, assigne, et verifie que chaque phase est executee
par le modele le mieux adapte.
"""

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

from core.planner import TaskPlan, Phase, PhaseAssignment
from core.memory import PerformanceMemory
from core.registry import ModelRegistry
from core.types import ModelInfo, TaskTier

logger = logging.getLogger("orchestrator.collaboration")


@dataclass
class AgentAssignment:
    """Attribution finale d'un modele a une phase."""
    phase_name: str
    model_id: str
    provider: str
    role: str
    reason: str
    confidence: float = 0.5


@dataclass
class CollaborationPlan:
    """Plan d'execution avec assignations multi-modeles."""
    assignments: list[AgentAssignment] = field(default_factory=list)
    models_used: list[str] = field(default_factory=list)
    strategy: str = "single_model"
    reasoning: str = ""


# Mapping role → categories ou le modele doit exceller
ROLE_CATEGORIES = {
    "architect": ["architecture"],
    "backend": ["backend", "api", "database"],
    "frontend": ["frontend"],
    "security": ["security"],
    "tester": ["testing"],
    "devops": ["devops"],
    "generator": [],
}


class CollaborationEngine:
    """Assigne les modeles aux phases selon leurs forces.

    Strategies:
    - single_model: un seul modele pour tout (defaut, si peu de modeles)
    - specialization: chaque phase est assignee au meilleur modele pour son role
    - hybrid: modele principal + specialistes pour certaines phases
    """

    def __init__(
        self,
        registry: ModelRegistry,
        memory: Optional[PerformanceMemory] = None,
    ):
        self._registry = registry
        self._memory = memory

    def assign(self, plan: TaskPlan, preferred_model: Optional[str] = None) -> CollaborationPlan:
        """Assigne les modeles aux phases du plan."""
        available_models = self._get_available_models()

        if not plan.phases:
            return CollaborationPlan(strategy="no_plan", reasoning="Pas de phases a assigner.")

        # Determiner la strategie
        strategy = self._choose_strategy(plan, available_models)

        if strategy == "single_model":
            assignments = self._assign_single(plan, preferred_model, available_models)
        elif strategy == "specialization":
            assignments = self._assign_specialized(plan, available_models)
        else:
            assignments = self._assign_hybrid(plan, preferred_model, available_models)

        models_used = list(set(a.model_id for a in assignments))

        logger.info(
            "\n[COLLABORATION] Plan assigned\n"
            "  Strategy: %s\n"
            "  Phases: %d\n"
            "  Models used: %s",
            strategy, len(assignments), models_used,
        )

        return CollaborationPlan(
            assignments=assignments,
            models_used=models_used,
            strategy=strategy,
            reasoning=self._explain_strategy(strategy, len(available_models)),
        )

    def get_model_for_phase(self, collab_plan: CollaborationPlan, phase_name: str) -> Optional[ModelInfo]:
        """Retourne le modele assigne a une phase specifique."""
        for assignment in collab_plan.assignments:
            if assignment.phase_name == phase_name:
                return self._registry.get_model(assignment.model_id)
        return None

    # ─── Strategies d'assignation ───────────────────────────────────────

    def _choose_strategy(self, plan: TaskPlan, available: list[ModelInfo]) -> str:
        """Choisit la strategie selon le contexte."""
        if len(available) <= 1:
            return "single_model"

        if not self._memory:
            return "single_model"

        # Specialization si suffisamment de modeles et tache complexe
        if len(available) >= 3 and len(plan.phases) >= 4:
            return "specialization"

        if len(available) >= 2:
            return "hybrid"

        return "single_model"

    def _assign_single(
        self, plan: TaskPlan, preferred: Optional[str], available: list[ModelInfo]
    ) -> list[AgentAssignment]:
        """Un seul modele pour toutes les phases."""
        model = self._resolve_preferred(preferred, available)

        return [
            AgentAssignment(
                phase_name=phase.name,
                model_id=model.id,
                provider=model.provider,
                role=phase.assignment.role,
                reason="Modele unique pour toutes les phases",
                confidence=0.5,
            )
            for phase in plan.phases
        ]

    def _assign_specialized(self, plan: TaskPlan, available: list[ModelInfo]) -> list[AgentAssignment]:
        """Chaque phase est assignee au meilleur modele pour son role."""
        assignments = []

        for phase in plan.phases:
            best_model, confidence, reason = self._find_best_for_role(
                phase.assignment.role, phase.category, available,
            )
            assignments.append(AgentAssignment(
                phase_name=phase.name,
                model_id=best_model.id,
                provider=best_model.provider,
                role=phase.assignment.role,
                reason=reason,
                confidence=confidence,
            ))

        return assignments

    def _assign_hybrid(
        self, plan: TaskPlan, preferred: Optional[str], available: list[ModelInfo]
    ) -> list[AgentAssignment]:
        """Modele principal + specialistes pour les phases critiques."""
        primary = self._resolve_preferred(preferred, available)
        assignments = []

        for phase in plan.phases:
            if phase.tier == "high" and phase.assignment.quality_level == "high":
                best_model, confidence, reason = self._find_best_for_role(
                    phase.assignment.role, phase.category, available,
                )
                if best_model.id != primary.id and confidence > 0.6:
                    assignments.append(AgentAssignment(
                        phase_name=phase.name,
                        model_id=best_model.id,
                        provider=best_model.provider,
                        role=phase.assignment.role,
                        reason=f"Specialiste: {reason}",
                        confidence=confidence,
                    ))
                    continue

            assignments.append(AgentAssignment(
                phase_name=phase.name,
                model_id=primary.id,
                provider=primary.provider,
                role=phase.assignment.role,
                reason="Modele principal",
                confidence=0.5,
            ))

        return assignments

    # ─── Helpers ────────────────────────────────────────────────────────

    def _find_best_for_role(
        self, role: str, category: str, available: list[ModelInfo]
    ) -> tuple[ModelInfo, float, str]:
        """Trouve le meilleur modele pour un role/categorie donnes."""
        if not self._memory:
            return available[0], 0.5, "Pas d'historique"

        categories = ROLE_CATEGORIES.get(role, [category])
        if not categories:
            categories = [category]

        best_model = available[0]
        best_confidence = 0.0
        best_reason = "Defaut"

        for model in available:
            scores = []
            for cat in categories:
                score = self._memory.should_prefer_model(model.id, cat, "")
                scores.append(score)

            avg_score = sum(scores) / len(scores) if scores else 0.5

            if avg_score > best_confidence:
                best_confidence = avg_score
                best_model = model
                best_reason = f"Score {avg_score:.0%} sur {', '.join(categories)}"

        return best_model, best_confidence, best_reason

    def _get_available_models(self) -> list[ModelInfo]:
        """Retourne les modeles disponibles (quota non depasse)."""
        all_models = self._registry.get_all_models()
        return [m for m in all_models if not self._registry.is_quota_likely_exceeded(m.id)]

    def _resolve_preferred(self, preferred: Optional[str], available: list[ModelInfo]) -> ModelInfo:
        """Resout le modele prefere ou retourne le premier disponible."""
        if preferred:
            model = self._registry.get_model(preferred)
            if model and model in available:
                return model
        return available[0] if available else self._registry.get_all_models()[0]

    def _explain_strategy(self, strategy: str, model_count: int) -> str:
        explanations = {
            "single_model": f"Un seul modele disponible ou insuffisament d'historique ({model_count} modeles).",
            "specialization": f"Assignation specialisee: {model_count} modeles disponibles avec historique.",
            "hybrid": f"Mode hybride: modele principal + specialistes ({model_count} modeles).",
        }
        return explanations.get(strategy, "Strategie par defaut.")
