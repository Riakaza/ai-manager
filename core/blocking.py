"""Detection de problemes bloquants — issues qui empechent toute validation."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from enum import Enum

import yaml

CONFIG_PATH = Path(__file__).parent.parent / "config" / "scoring.yaml"

# Noms de variables qui sont des secrets
SECRET_NAMES = [
    "SECRET_KEY", "JWT_SECRET", "JWT_SECRET_KEY", "API_KEY", "APIKEY",
    "API_SECRET", "AUTH_SECRET", "TOKEN_SECRET", "ACCESS_TOKEN_SECRET",
    "REFRESH_TOKEN_SECRET", "ENCRYPTION_KEY", "PRIVATE_KEY",
    "DATABASE_PASSWORD", "DB_PASSWORD", "REDIS_PASSWORD",
    "AWS_SECRET_ACCESS_KEY", "STRIPE_SECRET", "WEBHOOK_SECRET",
]

# Pattern generique: toute variable contenant ces mots-cles
SECRET_KEYWORDS = [
    "secret", "password", "passwd", "api_key", "apikey",
    "token", "private_key", "auth_key",
]


class Severity(Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"


@dataclass
class BlockingIssue:
    category: str
    message: str
    severity: Severity
    line_hint: str = ""
    fix_instruction: str = ""


@dataclass
class BlockingAnalysis:
    has_blockers: bool
    critical_count: int
    high_count: int
    issues: list[BlockingIssue] = field(default_factory=list)

    @property
    def is_blocked(self) -> bool:
        return self.critical_count > 0 or self.high_count >= 2


class BlockingDetector:
    """Detecte les problemes qui empechent automatiquement la validation."""

    def __init__(self, config_path: Optional[str] = None):
        path = Path(config_path) if config_path else CONFIG_PATH
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        self._rules = config.get("blocking_issues", {})

    def analyze(self, content: str, task: str = "") -> BlockingAnalysis:
        """Analyse le contenu pour les problemes bloquants."""
        issues = []

        # Detection de secrets hardcodes (logique robuste)
        issues.extend(self._detect_hardcoded_secrets(content))

        # Regles basees sur les patterns config (eval, exec, etc)
        for category, rules in self._rules.items():
            if category == "security":
                # On skip les regles de secrets du YAML — gerees par _detect_hardcoded_secrets
                rules = [r for r in rules if "secret" not in r.get("message", "").lower()
                         and "mot de passe" not in r.get("message", "").lower()
                         and "cle api" not in r.get("message", "").lower()]
            for rule in rules:
                found = self._check_rule(content, rule, category)
                issues.extend(found)

        # Regles contextuelles basees sur la tache
        issues.extend(self._check_task_completeness(content, task))

        critical = sum(1 for i in issues if i.severity == Severity.CRITICAL)
        high = sum(1 for i in issues if i.severity == Severity.HIGH)

        return BlockingAnalysis(
            has_blockers=critical > 0 or high >= 2,
            critical_count=critical,
            high_count=high,
            issues=issues,
        )

    def _detect_hardcoded_secrets(self, content: str) -> list[BlockingIssue]:
        """Detection robuste de secrets hardcodes.

        Bloque: SECRET_KEY = "valeur", self.secret = "val", config["KEY"] = "val"
        Accepte: SECRET_KEY = os.getenv("SECRET_KEY"), settings.SECRET_KEY
        """
        issues = []
        lines = content.split("\n")

        for line_num, line in enumerate(lines, 1):
            stripped = line.strip()

            # Skip commentaires
            if stripped.startswith("#") or stripped.startswith("//"):
                continue

            # Cherche les assignations de variables sensibles
            found = self._check_line_for_secret(stripped, line_num)
            issues.extend(found)

        return issues

    def _check_line_for_secret(self, line: str, line_num: int) -> list[BlockingIssue]:
        """Verifie si une ligne contient un secret hardcode."""
        results = []

        # Pattern 1: VAR_NAME = "valeur"
        match = re.match(r'^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$', line)
        if match:
            var_name = match.group(1)
            value_part = match.group(2).strip()
            issue = self._evaluate_assignment(var_name, value_part, line_num)
            if issue:
                results.append(issue)
            return results

        # Pattern 2: self.VAR_NAME = "valeur"
        match = re.match(r'^self\.([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$', line)
        if match:
            var_name = match.group(1)
            value_part = match.group(2).strip()
            issue = self._evaluate_assignment(var_name, value_part, line_num)
            if issue:
                results.append(issue)
            return results

        # Pattern 3: dict["KEY"] = "valeur" ou dict['KEY'] = "valeur"
        match = re.match(r'^.+\[["\']([A-Za-z_][A-Za-z0-9_]*)["\']]\s*=\s*(.+)$', line)
        if match:
            var_name = match.group(1)
            value_part = match.group(2).strip()
            issue = self._evaluate_assignment(var_name, value_part, line_num)
            if issue:
                results.append(issue)
            return results

        # Pattern 4: Recherche inline de string suspecte apres un nom sensible
        # ex: app.config["SECRET_KEY"] = "value"
        match = re.search(
            r'([A-Za-z_][A-Za-z0-9_]*)\s*[=:]\s*(["\'][^"\']{2,}["\'])',
            line,
        )
        if match:
            var_name = match.group(1)
            value_literal = match.group(2)
            if self._is_sensitive_name(var_name) and not self._is_safe_value(line):
                results.append(BlockingIssue(
                    category="security",
                    message=f"Secret hardcode: {var_name}",
                    severity=Severity.CRITICAL,
                    line_hint=f"ligne {line_num}",
                    fix_instruction=f"Remplacer par: {var_name} = os.getenv(\"{var_name}\"). Ajouter la valeur dans .env. Valider au demarrage que la variable existe.",
                ))

        return results

    def _evaluate_assignment(self, var_name: str, value_part: str, line_num: int) -> Optional[BlockingIssue]:
        """Evalue une assignation: sensible + hardcodee = blocker."""
        if not self._is_sensitive_name(var_name):
            return None
        if self._is_safe_value(value_part):
            return None
        if self._is_hardcoded_string(value_part):
            return BlockingIssue(
                category="security",
                message=f"Secret hardcode: {var_name}",
                severity=Severity.CRITICAL,
                line_hint=f"ligne {line_num}",
                fix_instruction=f"Remplacer par: {var_name} = os.getenv(\"{var_name}\"). Ajouter la valeur dans .env. Valider au demarrage que la variable existe.",
            )
        return None

    def _is_sensitive_name(self, name: str) -> bool:
        """Determine si un nom de variable est sensible."""
        upper = name.upper()

        # Match exact
        if upper in SECRET_NAMES:
            return True

        # Match par mot-cle
        lower = name.lower()
        for keyword in SECRET_KEYWORDS:
            if keyword in lower:
                return True

        return False

    def _is_safe_value(self, value: str) -> bool:
        """Determine si une valeur est safe (pas un secret hardcode)."""
        safe_patterns = [
            r"os\.getenv\(",
            r"os\.environ\[",
            r"os\.environ\.get\(",
            r"settings\.",
            r"config\.",
            r"Config\.",
            r"env\(",
            r"environ\[",
            r"Field\(",
            r"SecretStr\(",
            r"None\b",
            r"\"\"$",
            r"''$",
        ]
        for pattern in safe_patterns:
            if re.search(pattern, value):
                return True
        return False

    def _is_hardcoded_string(self, value: str) -> bool:
        """Verifie si la valeur est une string literale non-vide."""
        # String entre quotes simples ou doubles
        match = re.match(r'^["\'](.+)["\']', value)
        if match:
            inner = match.group(1)
            # Vide ou single char = pas un secret
            if len(inner) < 2:
                return False
            return True

        # f-string
        if re.match(r'^f["\']', value):
            return True

        return False

    def _check_rule(self, content: str, rule: dict, category: str) -> list[BlockingIssue]:
        pattern = rule.get("pattern", "")
        message = rule.get("message", "Issue detectee")
        severity = Severity(rule.get("severity", "medium"))
        min_count = rule.get("min_count", 1)

        if not pattern:
            return []

        try:
            matches = re.findall(pattern, content, re.MULTILINE | re.IGNORECASE)
        except re.error:
            return []

        if len(matches) < min_count:
            return []

        line_hint = ""
        match = re.search(pattern, content, re.IGNORECASE)
        if match:
            line_num = content[:match.start()].count("\n") + 1
            line_hint = f"ligne ~{line_num}"

        fix = self._generate_fix_instruction(category, message, pattern)

        return [BlockingIssue(
            category=category,
            message=message,
            severity=severity,
            line_hint=line_hint,
            fix_instruction=fix,
        )]

    def _check_task_completeness(self, content: str, task: str) -> list[BlockingIssue]:
        """Verifie que les elements demandes dans la tache sont presents."""
        issues = []
        task_lower = task.lower()

        checks = [
            (["endpoint", "route", "api"], ["@app.", "@router.", "def get", "def post", "def put", "def delete", "app.get", "app.post"], "Endpoint/route demande absent"),
            (["class"], ["class "], "Classe demandee absente"),
            (["test", "pytest"], ["def test_", "assert"], "Tests demandes absents"),
            (["login", "signup", "register"], ["login", "sign", "register", "authenticate"], "Fonctionnalite auth demandee absente"),
            (["database", "model", "schema"], ["class ", "Column", "Field", "model", "schema", "table"], "Schema/modele demande absent"),
        ]

        for task_keywords, content_markers, message in checks:
            if any(kw in task_lower for kw in task_keywords):
                if not any(marker in content for marker in content_markers):
                    issues.append(BlockingIssue(
                        category="completeness",
                        message=message,
                        severity=Severity.HIGH,
                        fix_instruction=f"Implementer: {', '.join(task_keywords)} comme demande dans la tache",
                    ))

        return issues

    def _generate_fix_instruction(self, category: str, message: str, pattern: str) -> str:
        """Genere une instruction de correction precise."""
        fixes = {
            "Usage de eval()": "Remplacer eval() par une alternative securisee (json.loads, ast.literal_eval, ou un parser dedie).",
            "Usage de exec()": "Remplacer exec() par une approche structuree (dispatch dict, strategy pattern).",
            "Verification SSL desactivee": "Supprimer verify=False. Si environnement de dev, conditionner avec une variable d'environnement.",
            "Verification JWT desactivee": "Activer la verification JWT. Utiliser algorithms=['HS256'] et verify=True explicitement.",
            "Shell injection possible via subprocess": "Utiliser subprocess avec shell=False et passer les arguments en liste.",
            "Trop de blocs pass": "Implementer le corps de chaque fonction/methode. Pas de stubs dans le code final.",
            "Trop de TODOs non resolus": "Resoudre chaque TODO avant de livrer. Si non pertinent, supprimer le commentaire.",
            "Trop de placeholders (...)": "Remplacer chaque ... par une implementation reelle.",
        }
        return fixes.get(message, f"Corriger: {message}")

    def count_critical(self, issue_messages: list[str]) -> int:
        """Count critical-severity issues from a list of blocking issue messages."""
        critical_keywords = ["hardcode", "eval", "exec", "secret", "injection"]
        return sum(
            1 for msg in issue_messages
            if any(kw in msg.lower() for kw in critical_keywords)
        )
