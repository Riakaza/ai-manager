"""Decision Engine — transforme scores et problemes en decisions actionnables."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from core.scorer import ScoreResult
from core.blocking import BlockingAnalysis, Severity


class Decision(Enum):
    ACCEPT = "accept"
    REJECT_CORRECT = "reject_correct"
    REJECT_FINAL = "reject_final"


class Confidence(Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class VersionComparison:
    score_delta: float
    problems_resolved: list[str] = field(default_factory=list)
    problems_introduced: list[str] = field(default_factory=list)
    improved: bool = False


@dataclass
class DecisionResult:
    decision: Decision
    confidence: Confidence
    score: float
    min_score: float
    blocking_issues: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    correction_feedback: str = ""
    comparison: Optional[VersionComparison] = None


class DecisionEngine:
    """Prend la decision finale: accepter, corriger ou rejeter."""

    def __init__(self, config: dict = None):
        cfg = config or {}
        self._confidence_thresholds = cfg.get("confidence", {
            "high": 85,
            "medium": 70,
            "low": 50,
        })

    def decide(
        self,
        score_result: ScoreResult,
        blocking: BlockingAnalysis,
        min_score: float,
        iteration: int,
        max_iterations: int,
        previous_issues: list[str] = None,
    ) -> DecisionResult:
        """Prend la decision basee sur score + blockers."""
        # Determiner la confiance
        confidence = self._assess_confidence(score_result, blocking)

        # Regle 1: Problemes critiques = rejet automatique
        if blocking.critical_count > 0:
            feedback = self._build_blocking_feedback(blocking)
            return DecisionResult(
                decision=Decision.REJECT_CORRECT if iteration < max_iterations else Decision.REJECT_FINAL,
                confidence=Confidence.LOW,
                score=score_result.total,
                min_score=min_score,
                blocking_issues=[i.message for i in blocking.issues if i.severity == Severity.CRITICAL],
                reasons=["Problemes critiques de securite detectes"],
                correction_feedback=feedback,
            )

        # Regle 2: Trop de problemes high = rejet
        if blocking.high_count >= 2:
            feedback = self._build_blocking_feedback(blocking)
            return DecisionResult(
                decision=Decision.REJECT_CORRECT if iteration < max_iterations else Decision.REJECT_FINAL,
                confidence=Confidence.LOW,
                score=score_result.total,
                min_score=min_score,
                blocking_issues=[i.message for i in blocking.issues if i.severity == Severity.HIGH],
                reasons=["Multiples problemes graves detectes"],
                correction_feedback=feedback,
            )

        # Regle 3: Score suffisant ET pas de blockers = acceptation
        if score_result.total >= min_score and not blocking.has_blockers:
            comparison = self._compare_versions(
                score_result, blocking, previous_issues
            ) if previous_issues else None

            return DecisionResult(
                decision=Decision.ACCEPT,
                confidence=confidence,
                score=score_result.total,
                min_score=min_score,
                reasons=["Score suffisant, aucun probleme bloquant"],
                comparison=comparison,
            )

        # Regle 4: Score insuffisant mais pas de blockers
        if iteration >= max_iterations:
            return DecisionResult(
                decision=Decision.REJECT_FINAL,
                confidence=confidence,
                score=score_result.total,
                min_score=min_score,
                reasons=[f"Score {score_result.total:.0f} < {min_score} apres {iteration} iterations"],
            )

        feedback = self._build_score_feedback(score_result, blocking)
        return DecisionResult(
            decision=Decision.REJECT_CORRECT,
            confidence=confidence,
            score=score_result.total,
            min_score=min_score,
            reasons=[f"Score {score_result.total:.0f} < seuil {min_score}"],
            correction_feedback=feedback,
        )

    def _assess_confidence(self, score: ScoreResult, blocking: BlockingAnalysis) -> Confidence:
        """Evalue la confiance dans le resultat."""
        if blocking.critical_count > 0:
            return Confidence.LOW
        if blocking.high_count > 0:
            return Confidence.LOW

        thresholds = self._confidence_thresholds
        if score.total >= thresholds.get("high", 85):
            return Confidence.HIGH
        if score.total >= thresholds.get("medium", 70):
            return Confidence.MEDIUM
        return Confidence.LOW

    def _build_blocking_feedback(self, blocking: BlockingAnalysis) -> str:
        """Construit un feedback precis pour les problemes bloquants."""
        parts = ["CORRECTIONS OBLIGATOIRES:\n"]

        for i, issue in enumerate(blocking.issues, 1):
            severity_tag = f"[{issue.severity.value.upper()}]"
            parts.append(f"{i}. {severity_tag} {issue.message}")
            if issue.fix_instruction:
                parts.append(f"   → {issue.fix_instruction}")
            if issue.line_hint:
                parts.append(f"   ({issue.line_hint})")
            parts.append("")

        parts.append("REGLES:")
        parts.append("- Aucun secret/mot de passe/cle dans le code")
        parts.append("- Utiliser des variables d'environnement")
        parts.append("- Implementer toutes les fonctionnalites demandees")
        parts.append("- Pas de stubs ni de placeholders")

        return "\n".join(parts)

    def _build_score_feedback(self, score: ScoreResult, blocking: BlockingAnalysis) -> str:
        """Construit un feedback pour ameliorer le score."""
        parts = ["AMELIORATIONS REQUISES:\n"]

        # Criteres faibles en premier
        weak_criteria = sorted(
            [c for c in score.criteria if c.score < 70],
            key=lambda c: c.score,
        )

        for i, criterion in enumerate(weak_criteria[:4], 1):
            parts.append(f"{i}. {criterion.name} ({criterion.score:.0f}/100): {criterion.details}")
            fix = self._suggest_fix_for_criterion(criterion.name, criterion.details)
            if fix:
                parts.append(f"   → {fix}")
            parts.append("")

        # Blockers non-critiques
        if blocking.issues:
            parts.append("PROBLEMES A RESOUDRE:")
            for issue in blocking.issues:
                parts.append(f"- {issue.message}")
                if issue.fix_instruction:
                    parts.append(f"  → {issue.fix_instruction}")

        return "\n".join(parts)

    def _suggest_fix_for_criterion(self, criterion: str, details: str) -> str:
        """Suggestions specifiques par critere."""
        suggestions = {
            "correctness": "Verifier la syntaxe, corriger les erreurs, s'assurer que le code est executable",
            "architecture": "Separer en classes/fonctions distinctes, appliquer le principe de responsabilite unique",
            "security": "Valider les inputs, utiliser des variables d'env pour les secrets, gerer les erreurs",
            "completeness": "Implementer toutes les fonctionnalites demandees sans placeholder",
            "clarity": "Renommer les variables pour plus de clarte, decouper les fonctions longues",
        }
        return suggestions.get(criterion, "")

    def _compare_versions(
        self,
        current_score: ScoreResult,
        current_blocking: BlockingAnalysis,
        previous_issues: list[str],
    ) -> VersionComparison:
        """Compare la version actuelle avec la precedente."""
        current_issues = [i.message for i in current_blocking.issues]
        resolved = [i for i in previous_issues if i not in current_issues]
        introduced = [i for i in current_issues if i not in previous_issues]

        return VersionComparison(
            score_delta=0,  # sera rempli par la critique loop
            problems_resolved=resolved,
            problems_introduced=introduced,
            improved=len(resolved) > len(introduced),
        )
