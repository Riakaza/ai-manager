"""Judge System V7 — evaluation independante des reponses.

Responsabilite unique: evaluer la qualite d'une reponse generee
sans jamais generer de code ni prendre de decision.

Le Judge:
- recoit une demande, une reponse, et des criteres
- retourne une evaluation structuree
- ne decide JAMAIS (c'est le role du Decision Engine)
- ne genere JAMAIS de code

Il est utilise par le Scorer pour enrichir l'evaluation
et fournir un rapport detaille (points forts, faiblesses, suggestions).
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Severity(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class JudgmentPoint:
    """Un point d'evaluation individuel."""
    aspect: str
    score: float
    severity: Severity = Severity.INFO
    detail: str = ""


@dataclass
class Judgment:
    """Evaluation complete du Judge."""
    overall_score: float
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    points: list[JudgmentPoint] = field(default_factory=list)
    criteria_met: list[str] = field(default_factory=list)
    criteria_missed: list[str] = field(default_factory=list)


class Judge:
    """Evaluateur independant. N'intervient jamais dans la generation.

    Evalue selon plusieurs dimensions:
    - Alignment: la reponse correspond-elle a la demande?
    - Completeness: tous les aspects sont-ils couverts?
    - Quality: le code est-il propre, structure, idiomatique?
    - Safety: y a-t-il des problemes de securite?
    - Robustness: gestion d'erreurs, cas limites?
    """

    def evaluate(
        self,
        task: str,
        response: str,
        criteria: list[str] = None,
        context: str = "",
    ) -> Judgment:
        """Evalue une reponse selon les criteres fournis."""
        if not response or len(response.strip()) < 10:
            return Judgment(
                overall_score=0.0,
                problems=["Reponse vide ou insuffisante"],
                weaknesses=["Aucun contenu a evaluer"],
            )

        points = []

        # Evaluer chaque dimension
        points.append(self._judge_alignment(task, response))
        points.append(self._judge_completeness(task, response, criteria))
        points.append(self._judge_quality(response))
        points.append(self._judge_safety(response))
        points.append(self._judge_robustness(response, task))

        # Calculer le score global
        overall = self._compute_overall(points)

        # Extraire forces et faiblesses
        strengths = self._extract_strengths(points, response)
        weaknesses = self._extract_weaknesses(points)
        problems = self._extract_problems(points)
        suggestions = self._generate_suggestions(points, weaknesses)

        # Verifier criteres specifiques
        criteria_met, criteria_missed = self._check_criteria(response, criteria or [])

        return Judgment(
            overall_score=round(overall, 1),
            strengths=strengths,
            weaknesses=weaknesses,
            problems=problems,
            suggestions=suggestions,
            points=points,
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
        )

    # ─── Dimensions d'evaluation ────────────────────────────────────────

    def _judge_alignment(self, task: str, response: str) -> JudgmentPoint:
        """La reponse correspond-elle a ce qui est demande?"""
        score = 70.0
        details = []
        task_lower = task.lower()
        response_lower = response.lower()

        # Verifier que les elements cles de la demande sont dans la reponse
        task_keywords = self._extract_task_keywords(task)
        found = sum(1 for kw in task_keywords if kw in response_lower)
        if task_keywords:
            ratio = found / len(task_keywords)
            score = max(40, min(100, 50 + ratio * 50))
            if ratio < 0.3:
                details.append("Peu de mots-cles de la tache retrouves")
            elif ratio > 0.7:
                details.append("Bonne correspondance avec la demande")

        # Code demande?
        code_requested = any(w in task_lower for w in [
            "cree", "implemente", "code", "ecris", "fonction", "class", "api",
        ])
        has_code = any(kw in response for kw in ["def ", "class ", "function ", "const ", "import "])
        if code_requested and not has_code:
            score -= 20
            details.append("Code demande mais absent")
        elif code_requested and has_code:
            score = min(100, score + 10)

        severity = Severity.ERROR if score < 50 else Severity.INFO
        return JudgmentPoint(
            aspect="alignment",
            score=score,
            severity=severity,
            detail="; ".join(details) if details else "OK",
        )

    def _judge_completeness(self, task: str, response: str, criteria: Optional[list[str]]) -> JudgmentPoint:
        """Tous les aspects demandes sont-ils couverts?"""
        score = 75.0
        details = []

        # Longueur relative a la complexite
        task_len = len(task)
        response_len = len(response)

        if task_len > 200 and response_len < 200:
            score -= 25
            details.append("Reponse trop courte pour la complexite demandee")

        # Verifier les indicateurs de completude
        incomplete_markers = ["TODO", "FIXME", "...", "# a completer", "pass"]
        incomplete_count = sum(1 for m in incomplete_markers if m in response)
        if incomplete_count >= 2:
            score -= incomplete_count * 10
            details.append(f"{incomplete_count} elements incomplets")

        # Criteres specifiques
        if criteria:
            met = 0
            for criterion in criteria:
                criterion_lower = criterion.lower()
                keywords = criterion_lower.split()
                if any(kw in response.lower() for kw in keywords if len(kw) > 3):
                    met += 1
            if criteria:
                ratio = met / len(criteria)
                score = max(30, min(100, score * ratio + 20))
                if ratio < 0.5:
                    details.append(f"Seulement {met}/{len(criteria)} criteres satisfaits")

        severity = Severity.WARNING if score < 60 else Severity.INFO
        return JudgmentPoint(
            aspect="completeness",
            score=max(0, min(100, score)),
            severity=severity,
            detail="; ".join(details) if details else "Complet",
        )

    def _judge_quality(self, response: str) -> JudgmentPoint:
        """Le code est-il propre, structure, idiomatique?"""
        score = 75.0
        details = []

        lines = response.split("\n")

        # Structure
        has_classes = bool(re.search(r"class\s+\w+", response))
        has_functions = bool(re.search(r"def\s+\w+", response))
        has_imports = "import " in response

        if has_classes or has_functions:
            score += 10
            details.append("Code structure")
        if has_imports:
            score += 5

        # Nommage
        bad_names = re.findall(r"def\s+([a-z])\b", response)
        if len(bad_names) > 2:
            score -= 10
            details.append("Noms de fonctions non descriptifs")

        single_vars = re.findall(r"\b([a-z])\s*=", response)
        if len(single_vars) > 5:
            score -= 10
            details.append("Variables a une lettre excessives")

        # Longueur de ligne
        long_lines = [l for l in lines if len(l) > 120]
        if len(long_lines) > 5:
            score -= 10
            details.append("Lignes trop longues")

        # Duplication
        if len(lines) > 20:
            unique_lines = set(l.strip() for l in lines if l.strip())
            if len(unique_lines) < len(lines) * 0.6:
                score -= 15
                details.append("Duplication de code detectee")

        severity = Severity.WARNING if score < 60 else Severity.INFO
        return JudgmentPoint(
            aspect="quality",
            score=max(0, min(100, score)),
            severity=severity,
            detail="; ".join(details) if details else "Qualite acceptable",
        )

    def _judge_safety(self, response: str) -> JudgmentPoint:
        """Y a-t-il des problemes de securite?"""
        score = 95.0
        details = []

        security_issues = [
            (r"eval\s*\(", "eval() utilise", 25),
            (r"exec\s*\(", "exec() utilise", 20),
            (r"password\s*=\s*['\"][^'\"]{2,}['\"]", "Mot de passe en dur", 30),
            (r"secret\s*=\s*['\"][^'\"]{2,}['\"]", "Secret en dur", 30),
            (r"api_key\s*=\s*['\"][^'\"]{2,}['\"]", "Cle API en dur", 30),
            (r"shell\s*=\s*True", "Shell injection possible", 15),
            (r"verify\s*=\s*False", "Verification SSL desactivee", 10),
        ]

        for pattern, message, penalty in security_issues:
            if re.search(pattern, response, re.IGNORECASE):
                score -= penalty
                details.append(message)

        severity = Severity.CRITICAL if score < 50 else (Severity.WARNING if score < 80 else Severity.INFO)
        return JudgmentPoint(
            aspect="safety",
            score=max(0, min(100, score)),
            severity=severity,
            detail="; ".join(details) if details else "Pas de probleme de securite",
        )

    def _judge_robustness(self, response: str, task: str) -> JudgmentPoint:
        """Gestion d'erreurs et cas limites."""
        score = 70.0
        details = []

        has_error_handling = "try" in response and "except" in response
        has_validation = any(kw in response.lower() for kw in ["validate", "if not ", "raise ", "assert "])
        has_type_hints = bool(re.search(r":\s*(str|int|float|bool|list|dict|Optional)", response))

        if has_error_handling:
            score += 15
            details.append("Gestion d'erreurs presente")
        else:
            task_lower = task.lower()
            if any(w in task_lower for w in ["api", "endpoint", "server", "database"]):
                score -= 10
                details.append("Pas de try/except pour du code serveur")

        if has_validation:
            score += 10
            details.append("Validation presente")

        if has_type_hints:
            score += 5
            details.append("Type hints utilises")

        severity = Severity.WARNING if score < 60 else Severity.INFO
        return JudgmentPoint(
            aspect="robustness",
            score=max(0, min(100, score)),
            severity=severity,
            detail="; ".join(details) if details else "Robustesse basique",
        )

    # ─── Helpers ────────────────────────────────────────────────────────

    def _compute_overall(self, points: list[JudgmentPoint]) -> float:
        """Score global pondere."""
        weights = {
            "alignment": 0.30,
            "completeness": 0.25,
            "quality": 0.20,
            "safety": 0.15,
            "robustness": 0.10,
        }
        total = 0.0
        total_weight = 0.0
        for p in points:
            w = weights.get(p.aspect, 0.1)
            total += p.score * w
            total_weight += w
        return total / total_weight if total_weight else 0.0

    def _extract_strengths(self, points: list[JudgmentPoint], response: str) -> list[str]:
        """Identifie les points forts."""
        strengths = []
        for p in points:
            if p.score >= 80:
                strengths.append(f"{p.aspect}: {p.detail}")
        return strengths[:5]

    def _extract_weaknesses(self, points: list[JudgmentPoint]) -> list[str]:
        """Identifie les points faibles."""
        weaknesses = []
        for p in points:
            if p.score < 60:
                weaknesses.append(f"{p.aspect}: {p.detail}")
        return weaknesses[:5]

    def _extract_problems(self, points: list[JudgmentPoint]) -> list[str]:
        """Extrait les problemes critiques."""
        problems = []
        for p in points:
            if p.severity in (Severity.ERROR, Severity.CRITICAL):
                problems.append(f"[{p.severity.value.upper()}] {p.aspect}: {p.detail}")
        return problems

    def _generate_suggestions(self, points: list[JudgmentPoint], weaknesses: list[str]) -> list[str]:
        """Genere des suggestions d'amelioration."""
        suggestions = []
        suggestion_map = {
            "alignment": "Relire la demande et s'assurer que chaque element est traite",
            "completeness": "Completer les parties manquantes (pas de TODO/placeholders)",
            "quality": "Refactorer: nommage clair, separation des responsabilites",
            "safety": "Corriger les failles: pas de secrets en dur, valider les inputs",
            "robustness": "Ajouter try/except, validation des entrees, gestion des cas limites",
        }
        for p in points:
            if p.score < 70 and p.aspect in suggestion_map:
                suggestions.append(suggestion_map[p.aspect])
        return suggestions[:4]

    def _extract_task_keywords(self, task: str) -> list[str]:
        """Extrait les mots-cles significatifs de la tache."""
        stop_words = {
            "un", "une", "le", "la", "les", "de", "du", "des", "et",
            "pour", "avec", "dans", "qui", "que", "ce", "cette", "sur",
            "en", "est", "il", "je", "tu", "nous", "vous", "cree", "faire",
            "a", "au", "aux",
        }
        words = re.findall(r"\b[a-z]{3,}\b", task.lower())
        return [w for w in words if w not in stop_words][:10]

    def _check_criteria(self, response: str, criteria: list[str]) -> tuple[list[str], list[str]]:
        """Verifie quels criteres sont satisfaits."""
        met = []
        missed = []
        response_lower = response.lower()

        for criterion in criteria:
            keywords = [w for w in criterion.lower().split() if len(w) > 3]
            if any(kw in response_lower for kw in keywords):
                met.append(criterion)
            else:
                missed.append(criterion)

        return met, missed
