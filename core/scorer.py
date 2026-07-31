"""Systeme de scoring multi-criteres adaptatif. Le score influence les decisions."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

CONFIG_PATH = Path(__file__).parent.parent / "config" / "scoring.yaml"


@dataclass
class CriterionScore:
    name: str
    score: float  # 0-100
    weight: float
    details: str = ""


@dataclass
class ScoreResult:
    total: float  # 0-100 weighted
    criteria: list[CriterionScore] = field(default_factory=list)
    passed: bool = False
    reasons: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    profile_used: str = "default"


class Scorer:
    def __init__(self, config_path: Optional[str] = None):
        path = Path(config_path) if config_path else CONFIG_PATH
        with open(path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f)

        self._profiles = self._config.get("profiles", {})
        self._thresholds = self._config.get("thresholds", {})
        self._active_profile = "default"

    @property
    def accept_threshold(self) -> float:
        return self._thresholds.get("accept", 75)

    @property
    def retry_threshold(self) -> float:
        return self._thresholds.get("retry", 50)

    def set_profile(self, profile_name: str):
        """Change le profil de scoring actif."""
        if profile_name in self._profiles:
            self._active_profile = profile_name

    def get_profile_weights(self, profile: str = "") -> dict[str, float]:
        """Retourne les poids du profil specifie ou actif."""
        name = profile or self._active_profile
        return self._profiles.get(name, self._profiles.get("default", {}))

    def get_available_profiles(self) -> list[str]:
        return list(self._profiles.keys())

    def score(self, content: str, task: str, context: str = "", profile: str = "") -> ScoreResult:
        """Evalue une reponse avec le profil adapte."""
        if not content or len(content.strip()) < 5:
            return ScoreResult(
                total=0.0,
                criteria=[CriterionScore(name="all", score=0, weight=1.0, details="Vide")],
                passed=False,
                reasons=["Reponse vide ou quasi-vide"],
                suggestions=["Generer une reponse substantielle"],
                profile_used="N/A",
            )

        active = profile or self._active_profile
        weights = self.get_profile_weights(active)

        criteria_scores = []
        for name, weight in weights.items():
            if weight == 0:
                continue
            evaluator = getattr(self, f"_eval_{name}", None)
            if evaluator:
                raw_score, details = evaluator(content, task, context)
            else:
                raw_score, details = self._eval_generic(content, task, name)
            criteria_scores.append(CriterionScore(
                name=name, score=raw_score, weight=weight, details=details
            ))

        # Normaliser les poids si leur somme != 1
        total_weight = sum(c.weight for c in criteria_scores)
        if total_weight > 0 and abs(total_weight - 1.0) > 0.01:
            for c in criteria_scores:
                c.weight = c.weight / total_weight

        total = sum(c.score * c.weight for c in criteria_scores)
        passed = total >= self.accept_threshold

        reasons = []
        suggestions = []
        for c in criteria_scores:
            if c.score < 60:
                reasons.append(f"{c.name}: {c.details}")
            if c.score < 80:
                suggestions.append(f"Ameliorer {c.name} ({c.score:.0f}/100)")

        return ScoreResult(
            total=round(total, 1),
            criteria=criteria_scores,
            passed=passed,
            reasons=reasons,
            suggestions=suggestions,
            profile_used=active,
        )

    def _eval_correctness(self, content: str, task: str, context: str) -> tuple[float, str]:
        score = 100.0
        issues = []

        error_patterns = [
            (r"(?i)syntax\s*error", -30, "Erreur de syntaxe"),
            (r"(?i)undefined|not defined", -20, "Variable non definie"),
            (r"(?i)traceback", -40, "Traceback present"),
            (r"TODO|FIXME|HACK", -10, "TODO/FIXME non resolu"),
        ]
        for pattern, penalty, msg in error_patterns:
            if re.search(pattern, content):
                score += penalty
                issues.append(msg)

        if not any(kw in content for kw in ["def ", "class ", "function ", "const ", "import "]):
            if any(w in task.lower() for w in ["code", "fonction", "class", "cree", "implemente"]):
                score -= 20
                issues.append("Pas de structure de code")

        opens = content.count("{") + content.count("(") + content.count("[")
        closes = content.count("}") + content.count(")") + content.count("]")
        if abs(opens - closes) > 2:
            score -= 15
            issues.append("Delimiteurs non equilibres")

        return max(0, min(100, score)), "; ".join(issues) if issues else "OK"

    def _eval_architecture(self, content: str, task: str, context: str) -> tuple[float, str]:
        score = 70.0
        notes = []

        if re.search(r"class\s+\w+", content):
            score += 10
            notes.append("Classes presentes")
        if content.count("def ") >= 2:
            score += 5
            notes.append("Fonctions multiples")
        if "import" in content:
            score += 5
            notes.append("Imports structures")

        lines = content.split("\n")
        if len(lines) > 50 and content.count("def ") < 2:
            score -= 15
            notes.append("Code trop monolithique")

        if "__init__" in content:
            score += 5
        if "self." in content:
            score += 5

        return max(0, min(100, score)), "; ".join(notes) if notes else "Structure basique"

    def _eval_security(self, content: str, task: str, context: str) -> tuple[float, str]:
        score = 90.0
        issues = []

        vulns = [
            (r"eval\s*\(", -30, "Usage de eval()"),
            (r"exec\s*\(", -25, "Usage de exec()"),
            (r"subprocess\.call\s*\(.*shell\s*=\s*True", -20, "Shell injection possible"),
            (r"f['\"].*\{.*\}.*SELECT|INSERT|UPDATE|DELETE", -25, "SQL injection possible"),
            (r"password\s*=\s*['\"][^'\"]+['\"]", -20, "Mot de passe en dur"),
            (r"secret\s*=\s*['\"][^'\"]+['\"]", -20, "Secret en dur"),
            (r"http://(?!localhost|127\.0\.0\.1)", -10, "HTTP non securise"),
        ]
        for pattern, penalty, msg in vulns:
            if re.search(pattern, content, re.IGNORECASE):
                score += penalty
                issues.append(msg)

        if "validate" in content.lower() or "sanitize" in content.lower():
            score = min(100, score + 5)
        if "try" in content and "except" in content:
            score = min(100, score + 5)

        return max(0, min(100, score)), "; ".join(issues) if issues else "Pas de faille detectee"

    def _eval_completeness(self, content: str, task: str, context: str) -> tuple[float, str]:
        score = 70.0
        notes = []

        task_lower = task.lower()
        keywords_expected = []

        if "class" in task_lower:
            keywords_expected.append(("class ", "Classe"))
        if "test" in task_lower:
            keywords_expected.append(("def test_", "Tests"))
            keywords_expected.append(("assert", "Assertions"))
        if "api" in task_lower or "endpoint" in task_lower:
            keywords_expected.append(("route" if "flask" in content.lower() else "def ", "Endpoints"))
        if "auth" in task_lower:
            keywords_expected.append(("token" if "jwt" in task_lower else "password", "Auth logic"))

        for kw, label in keywords_expected:
            if kw in content:
                score += 10
                notes.append(f"{label} present")
            else:
                score -= 10
                notes.append(f"{label} manquant")

        if len(content) < 100 and len(task) > 50:
            score -= 20
            notes.append("Reponse trop courte pour la tache")

        return max(0, min(100, score)), "; ".join(notes) if notes else "Complet"

    def _eval_clarity(self, content: str, task: str, context: str) -> tuple[float, str]:
        score = 80.0
        notes = []

        lines = content.split("\n")
        if lines:
            avg_line_length = sum(len(l) for l in lines) / len(lines)
            if avg_line_length > 120:
                score -= 15
                notes.append("Lignes trop longues")

        single_vars = re.findall(r"\b([a-z])\s*=", content)
        if len(single_vars) > 3:
            score -= 10
            notes.append("Variables non descriptives")

        func_names = re.findall(r"def\s+(\w+)", content)
        short_names = [n for n in func_names if len(n) < 3 and n not in ("id", "db")]
        if short_names:
            score -= 10
            notes.append("Noms de fonctions trop courts")

        return max(0, min(100, score)), "; ".join(notes) if notes else "Lisible"

    def _eval_generic(self, content: str, task: str, criterion: str) -> tuple[float, str]:
        if len(content) > 50:
            return 70.0, "Evaluation generique"
        return 40.0, "Contenu insuffisant"
