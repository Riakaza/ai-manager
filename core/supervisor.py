"""Supervisor Agent — le cerveau du systeme.

Analyse la demande, determine la strategie, evalue les resultats,
decide si on accepte ou si on recommence.
"""

import re
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

from core.types import TaskTier, OrchestrationMode


class TaskDifficulty(Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    CRITICAL = "critical"


class TaskCategory(Enum):
    FRONTEND = "frontend"
    BACKEND = "backend"
    API = "api"
    DATABASE = "database"
    SECURITY = "security"
    TESTING = "testing"
    ARCHITECTURE = "architecture"
    DEVOPS = "devops"
    DOCUMENTATION = "documentation"
    REFACTORING = "refactoring"
    GENERAL = "general"


@dataclass
class TaskAnalysis:
    difficulty: TaskDifficulty
    category: TaskCategory
    recommended_mode: OrchestrationMode
    recommended_tier: TaskTier
    success_criteria: list[str]
    estimated_iterations: int
    min_score: float
    reasoning: str
    scoring_profile: str = "default"


@dataclass
class IterationFeedback:
    iteration: int
    score: float
    problems: list[str]
    improvements_needed: list[str]
    should_retry: bool
    specific_instructions: str


class Supervisor:
    """Analyse les taches, choisit la strategie, evalue les resultats."""

    DIFFICULTY_SIGNALS = {
        TaskDifficulty.CRITICAL: [
            "production", "security", "auth", "payment", "encryption",
            "migration", "deploy", "infrastructure", "saas complet",
        ],
        TaskDifficulty.COMPLEX: [
            "architecture", "system design", "microservice", "scalable",
            "real-time", "websocket", "oauth", "multi-tenant", "pipeline",
        ],
        TaskDifficulty.MODERATE: [
            "api", "crud", "component", "endpoint", "middleware",
            "validation", "form", "database", "query", "integration",
        ],
        TaskDifficulty.SIMPLE: [
            "utility", "helper", "format", "rename", "simple",
            "quick", "basic", "trivial", "small", "fix typo",
        ],
    }

    CATEGORY_SIGNALS = {
        TaskCategory.FRONTEND: ["react", "vue", "svelte", "css", "html", "component", "ui", "ux", "tailwind", "frontend"],
        TaskCategory.BACKEND: ["server", "backend", "fastapi", "flask", "django", "express", "node"],
        TaskCategory.API: ["api", "endpoint", "rest", "graphql", "route", "controller"],
        TaskCategory.DATABASE: ["database", "sql", "query", "migration", "schema", "model", "orm"],
        TaskCategory.SECURITY: ["auth", "jwt", "oauth", "security", "encryption", "password", "token", "session"],
        TaskCategory.TESTING: ["test", "pytest", "jest", "unittest", "mock", "fixture", "coverage"],
        TaskCategory.ARCHITECTURE: ["architecture", "design", "pattern", "structure", "refactor majeur", "system"],
        TaskCategory.DEVOPS: ["docker", "ci", "cd", "deploy", "kubernetes", "nginx", "pipeline"],
        TaskCategory.DOCUMENTATION: ["doc", "readme", "comment", "explain", "tutorial"],
        TaskCategory.REFACTORING: ["refactor", "cleanup", "rename", "reorganize", "simplify"],
    }

    MODE_MAP = {
        TaskDifficulty.SIMPLE: OrchestrationMode.SEQUENTIAL,
        TaskDifficulty.MODERATE: OrchestrationMode.SEQUENTIAL,
        TaskDifficulty.COMPLEX: OrchestrationMode.DEBATE,
        TaskDifficulty.CRITICAL: OrchestrationMode.DEBATE,
    }

    TIER_MAP = {
        TaskDifficulty.SIMPLE: TaskTier.LOW,
        TaskDifficulty.MODERATE: TaskTier.MEDIUM,
        TaskDifficulty.COMPLEX: TaskTier.HIGH,
        TaskDifficulty.CRITICAL: TaskTier.HIGH,
    }

    SCORE_THRESHOLDS = {
        TaskDifficulty.SIMPLE: 70,
        TaskDifficulty.MODERATE: 75,
        TaskDifficulty.COMPLEX: 80,
        TaskDifficulty.CRITICAL: 85,
    }

    MAX_ITERATIONS = {
        TaskDifficulty.SIMPLE: 2,
        TaskDifficulty.MODERATE: 3,
        TaskDifficulty.COMPLEX: 4,
        TaskDifficulty.CRITICAL: 4,
    }

    PROFILE_MAP = {
        (TaskCategory.FRONTEND, TaskDifficulty.SIMPLE): "simple_function",
        (TaskCategory.FRONTEND, TaskDifficulty.MODERATE): "frontend",
        (TaskCategory.FRONTEND, TaskDifficulty.COMPLEX): "frontend",
        (TaskCategory.FRONTEND, TaskDifficulty.CRITICAL): "frontend",
        (TaskCategory.BACKEND, TaskDifficulty.SIMPLE): "simple_function",
        (TaskCategory.BACKEND, TaskDifficulty.MODERATE): "backend_production",
        (TaskCategory.BACKEND, TaskDifficulty.COMPLEX): "backend_production",
        (TaskCategory.BACKEND, TaskDifficulty.CRITICAL): "backend_production",
        (TaskCategory.API, TaskDifficulty.SIMPLE): "simple_function",
        (TaskCategory.API, TaskDifficulty.MODERATE): "api_design",
        (TaskCategory.API, TaskDifficulty.COMPLEX): "api_design",
        (TaskCategory.API, TaskDifficulty.CRITICAL): "api_design",
        (TaskCategory.SECURITY, TaskDifficulty.SIMPLE): "security_critical",
        (TaskCategory.SECURITY, TaskDifficulty.MODERATE): "security_critical",
        (TaskCategory.SECURITY, TaskDifficulty.COMPLEX): "security_critical",
        (TaskCategory.SECURITY, TaskDifficulty.CRITICAL): "security_critical",
        (TaskCategory.TESTING, TaskDifficulty.SIMPLE): "testing",
        (TaskCategory.TESTING, TaskDifficulty.MODERATE): "testing",
        (TaskCategory.TESTING, TaskDifficulty.COMPLEX): "testing",
        (TaskCategory.TESTING, TaskDifficulty.CRITICAL): "testing",
        (TaskCategory.ARCHITECTURE, TaskDifficulty.SIMPLE): "default",
        (TaskCategory.ARCHITECTURE, TaskDifficulty.MODERATE): "architecture_saas",
        (TaskCategory.ARCHITECTURE, TaskDifficulty.COMPLEX): "architecture_saas",
        (TaskCategory.ARCHITECTURE, TaskDifficulty.CRITICAL): "architecture_saas",
    }

    def analyze(self, task: str, context: str = "") -> TaskAnalysis:
        """Analyse complete d'une tache avant execution."""
        combined = f"{task} {context}".lower()

        difficulty = self._detect_difficulty(combined)
        category = self._detect_category(combined)
        mode = self._choose_mode(difficulty, category)
        tier = self.TIER_MAP[difficulty]
        min_score = self.SCORE_THRESHOLDS[difficulty]
        max_iter = self.MAX_ITERATIONS[difficulty]
        criteria = self._define_success_criteria(task, category, difficulty)
        profile = self._choose_profile(category, difficulty)

        reasoning = (
            f"Tache {category.value}/{difficulty.value}. "
            f"Mode {mode.value} selectionne. "
            f"Profil scoring: {profile}. "
            f"Score minimum: {min_score}. "
            f"Max {max_iter} iterations."
        )

        return TaskAnalysis(
            difficulty=difficulty,
            category=category,
            recommended_mode=mode,
            recommended_tier=tier,
            success_criteria=criteria,
            estimated_iterations=max_iter,
            min_score=min_score,
            reasoning=reasoning,
            scoring_profile=profile,
        )

    def _choose_profile(self, category: TaskCategory, difficulty: TaskDifficulty) -> str:
        """Choisit le profil de scoring adapte au contexte."""
        return self.PROFILE_MAP.get((category, difficulty), "default")

    def evaluate_iteration(
        self,
        iteration: int,
        score: float,
        max_iterations: int,
        min_score: float,
        problems: list[str],
        previous_scores: list[float],
    ) -> IterationFeedback:
        """Decide si on accepte ou si on recommence."""
        should_retry = False
        instructions = ""
        improvements = []

        if score >= min_score:
            return IterationFeedback(
                iteration=iteration,
                score=score,
                problems=[],
                improvements_needed=[],
                should_retry=False,
                specific_instructions="Score suffisant, reponse acceptee.",
            )

        if iteration >= max_iterations:
            return IterationFeedback(
                iteration=iteration,
                score=score,
                problems=problems,
                improvements_needed=[],
                should_retry=False,
                specific_instructions="Max iterations atteint. Meilleur resultat retenu.",
            )

        # Detecter stagnation
        if len(previous_scores) >= 2:
            recent = previous_scores[-2:]
            if all(abs(s - score) < 5 for s in recent):
                return IterationFeedback(
                    iteration=iteration,
                    score=score,
                    problems=problems,
                    improvements_needed=["Approche differente necessaire"],
                    should_retry=False,
                    specific_instructions="Stagnation detectee, on arrete.",
                )

        should_retry = True
        improvements = self._generate_improvements(problems, score, min_score)
        instructions = self._build_correction_instructions(problems, improvements)

        return IterationFeedback(
            iteration=iteration,
            score=score,
            problems=problems,
            improvements_needed=improvements,
            should_retry=should_retry,
            specific_instructions=instructions,
        )

    def _detect_difficulty(self, text: str) -> TaskDifficulty:
        scores = {d: 0 for d in TaskDifficulty}
        for difficulty, signals in self.DIFFICULTY_SIGNALS.items():
            for signal in signals:
                if signal in text:
                    scores[difficulty] += 1

        # Longueur du texte influence
        if len(text) > 500:
            scores[TaskDifficulty.COMPLEX] += 1
        if len(text) > 1000:
            scores[TaskDifficulty.CRITICAL] += 1

        best = max(scores, key=scores.get)
        if scores[best] == 0:
            return TaskDifficulty.MODERATE
        return best

    def _detect_category(self, text: str) -> TaskCategory:
        scores = {c: 0 for c in TaskCategory}
        for category, signals in self.CATEGORY_SIGNALS.items():
            for signal in signals:
                if signal in text:
                    scores[category] += 1

        best = max(scores, key=scores.get)
        if scores[best] == 0:
            return TaskCategory.GENERAL
        return best

    def _choose_mode(self, difficulty: TaskDifficulty, category: TaskCategory) -> OrchestrationMode:
        base = self.MODE_MAP[difficulty]

        # Architecture et security beneficient toujours du debat
        if category in (TaskCategory.ARCHITECTURE, TaskCategory.SECURITY):
            if difficulty.value in ("moderate", "complex", "critical"):
                return OrchestrationMode.DEBATE

        return base

    def _define_success_criteria(
        self, task: str, category: TaskCategory, difficulty: TaskDifficulty
    ) -> list[str]:
        criteria = ["Code syntaxiquement correct", "Repond a la demande"]

        if category == TaskCategory.SECURITY:
            criteria.extend(["Pas de failles evidentes", "Validation des inputs"])
        elif category == TaskCategory.TESTING:
            criteria.extend(["Cas normaux couverts", "Cas limites couverts"])
        elif category == TaskCategory.API:
            criteria.extend(["Gestion erreurs HTTP", "Structure RESTful"])
        elif category == TaskCategory.ARCHITECTURE:
            criteria.extend(["Separation des responsabilites", "Extensible"])

        if difficulty in (TaskDifficulty.COMPLEX, TaskDifficulty.CRITICAL):
            criteria.append("Gestion d'erreurs complete")
            criteria.append("Code maintenable")

        return criteria

    def _generate_improvements(self, problems: list[str], score: float, target: float) -> list[str]:
        improvements = []
        gap = target - score

        if gap > 30:
            improvements.append("Rewrite complet necessaire")
        elif gap > 15:
            improvements.append("Corrections majeures requises")
        else:
            improvements.append("Ajustements mineurs")

        for p in problems[:3]:
            improvements.append(f"Corriger: {p}")

        return improvements

    def _build_correction_instructions(self, problems: list[str], improvements: list[str]) -> str:
        parts = ["CORRECTIONS REQUISES:"]
        for i, imp in enumerate(improvements, 1):
            parts.append(f"{i}. {imp}")
        if problems:
            parts.append("\nPROBLEMES DETECTES:")
            for p in problems[:5]:
                parts.append(f"- {p}")
        return "\n".join(parts)
