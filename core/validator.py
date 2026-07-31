"""Validation automatique des reponses des modeles."""

import re
from core.types import ValidationResult


class ResponseValidator:
    def __init__(self, config: dict = None):
        cfg = config or {}
        self._min_length = cfg.get("min_output_length", 10)
        self._require_code = cfg.get("require_code_markers", False)

    def validate(self, content: str, task_hint: str = "") -> ValidationResult:
        result = ValidationResult(is_valid=True, score=1.0)

        if not content or len(content.strip()) < self._min_length:
            result.is_valid = False
            result.score = 0.0
            result.errors.append("Reponse trop courte ou vide")
            return result

        score = 1.0

        if self._has_error_markers(content):
            result.errors.append("Contient des marqueurs d'erreur")
            score -= 0.4

        if self._is_refusal(content):
            result.is_valid = False
            result.score = 0.0
            result.errors.append("Le modele a refuse de repondre")
            return result

        if self._require_code or self._task_expects_code(task_hint):
            if not self._has_code_structure(content):
                result.warnings.append("Pas de structure de code detectee")
                score -= 0.2

        if self._has_repetition(content):
            result.warnings.append("Repetition detectee dans la reponse")
            score -= 0.2

        if self._is_truncated(content):
            result.warnings.append("Reponse potentiellement tronquee")
            score -= 0.1

        result.score = max(0.0, score)
        if result.errors:
            result.is_valid = result.score > 0.3

        return result

    def _has_error_markers(self, content: str) -> bool:
        markers = ["traceback", "exception:", "error:", "syntaxerror", "nameerror", "typeerror"]
        lower = content.lower()
        return any(m in lower for m in markers)

    def _is_refusal(self, content: str) -> bool:
        refusals = [
            "je ne peux pas",
            "i cannot",
            "i'm unable to",
            "as an ai",
            "en tant qu'ia",
            "je suis desole mais je ne suis pas en mesure",
        ]
        lower = content.lower()
        return any(r in lower for r in refusals)

    def _has_code_structure(self, content: str) -> bool:
        indicators = [
            r"\bdef\s+\w+",
            r"\bclass\s+\w+",
            r"\bimport\s+",
            r"\bfunction\s+",
            r"\bconst\s+",
            r"\blet\s+",
            r"```",
        ]
        return any(re.search(p, content) for p in indicators)

    def _has_repetition(self, content: str) -> bool:
        lines = content.split("\n")
        if len(lines) < 10:
            return False
        seen = {}
        for line in lines:
            stripped = line.strip()
            if len(stripped) > 20:
                seen[stripped] = seen.get(stripped, 0) + 1
                if seen[stripped] > 3:
                    return True
        return False

    def _is_truncated(self, content: str) -> bool:
        stripped = content.rstrip()
        if not stripped:
            return False
        last_char = stripped[-1]
        if last_char in "({[,":
            return True
        open_braces = content.count("{") - content.count("}")
        open_parens = content.count("(") - content.count(")")
        return open_braces > 2 or open_parens > 2

    def _task_expects_code(self, task_hint: str) -> bool:
        code_words = ["code", "fonction", "function", "class", "cree", "genere", "implemente", "ecris"]
        return any(w in task_hint.lower() for w in code_words)
