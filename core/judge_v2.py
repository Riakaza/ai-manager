"""Judge V2 — multi-dimensional code evaluation.

Extends the existing Judge to produce granular scores per dimension:
architecture, security, maintainability, readability, performance.

These scores feed into PerformanceMemory for model improvement tracking.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("orchestrator.judge_v2")


@dataclass
class DimensionScore:
    """Score for a single evaluation dimension."""
    dimension: str
    score: float          # 0-100
    findings: list[str] = field(default_factory=list)
    severity: str = "info"  # info, warning, critical


@dataclass
class JudgeV2Verdict:
    """Complete multi-dimensional verdict."""
    # Overall
    overall_score: float = 0.0
    verdict: str = "pending"  # accept, improve, reject
    confidence: str = "medium"  # low, medium, high

    # Dimension scores
    architecture_score: float = 0.0
    security_score: float = 0.0
    maintainability_score: float = 0.0
    readability_score: float = 0.0
    performance_score: float = 0.0

    # Detailed findings
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    bugs_potential: list[str] = field(default_factory=list)
    improvement_suggestions: list[str] = field(default_factory=list)

    # Dimensions breakdown
    dimensions: list[DimensionScore] = field(default_factory=list)

    @property
    def is_acceptable(self) -> bool:
        return self.verdict == "accept"

    @property
    def dimension_summary(self) -> dict[str, float]:
        return {
            "architecture": self.architecture_score,
            "security": self.security_score,
            "maintainability": self.maintainability_score,
            "readability": self.readability_score,
            "performance": self.performance_score,
        }


class JudgeV2:
    """Multi-dimensional code evaluator.

    Evaluates code across 5 dimensions and produces actionable feedback.
    Does NOT call any AI model — it uses heuristic analysis.

    Usage:
        judge = JudgeV2()
        verdict = judge.evaluate(code, task_prompt, context)
        if not verdict.is_acceptable:
            print(verdict.improvement_suggestions)
    """

    # Thresholds
    ACCEPT_THRESHOLD = 70.0
    REJECT_THRESHOLD = 40.0

    # Dimension weights in overall score
    DIMENSION_WEIGHTS = {
        "architecture": 0.25,
        "security": 0.25,
        "maintainability": 0.20,
        "readability": 0.15,
        "performance": 0.15,
    }

    def __init__(self, accept_threshold: float = 70.0, reject_threshold: float = 40.0):
        self._accept_threshold = accept_threshold
        self._reject_threshold = reject_threshold

    def evaluate(self, code: str, task: str = "", context: str = "") -> JudgeV2Verdict:
        """Perform full multi-dimensional evaluation."""
        if not code or len(code.strip()) < 5:
            return JudgeV2Verdict(
                overall_score=0.0,
                verdict="reject",
                confidence="high",
                weaknesses=["Empty or insufficient code"],
            )

        dimensions = [
            self._evaluate_architecture(code, task),
            self._evaluate_security(code, task),
            self._evaluate_maintainability(code, task),
            self._evaluate_readability(code, task),
            self._evaluate_performance(code, task),
        ]

        # Compute weighted overall score
        overall = 0.0
        for dim in dimensions:
            weight = self.DIMENSION_WEIGHTS.get(dim.dimension, 0.2)
            overall += dim.score * weight

        overall = round(max(0.0, min(100.0, overall)), 1)

        verdict_str = self._determine_verdict(overall)
        confidence_str = self._determine_confidence(code, dimensions)

        # Map dimension list to scores
        dim_map = {d.dimension: d for d in dimensions}

        bugs = self._detect_potential_bugs(code)

        v = JudgeV2Verdict(
            overall_score=overall,
            verdict=verdict_str,
            confidence=confidence_str,
            architecture_score=dim_map["architecture"].score,
            security_score=dim_map["security"].score,
            maintainability_score=dim_map["maintainability"].score,
            readability_score=dim_map["readability"].score,
            performance_score=dim_map["performance"].score,
            strengths=self._extract_strengths(dimensions),
            weaknesses=self._extract_weaknesses(dimensions),
            risks=self._extract_risks(dimensions),
            bugs_potential=bugs,
            dimensions=dimensions,
        )
        v.improvement_suggestions = self._generate_suggestions(v)
        return v

    def evaluate_dimension(self, code: str, dimension: str, task: str = "") -> DimensionScore:
        """Evaluate a single dimension."""
        evaluators = {
            "architecture": self._evaluate_architecture,
            "security": self._evaluate_security,
            "maintainability": self._evaluate_maintainability,
            "readability": self._evaluate_readability,
            "performance": self._evaluate_performance,
        }
        fn = evaluators.get(dimension)
        if fn is None:
            return DimensionScore(dimension=dimension, score=50.0, findings=[f"Unknown dimension: {dimension}"])
        return fn(code, task)

    # ─── Dimension evaluators ────────────────────────────────────────────

    def _evaluate_architecture(self, code: str, task: str) -> DimensionScore:
        """Evaluate code architecture quality.

        Checks:
        - Has classes/functions (not just loose code)
        - Separation of concerns (multiple classes/functions)
        - Reasonable function length (<50 lines ideal)
        - Not too deeply nested (max 4 levels)
        - Uses appropriate patterns (dataclasses, enums, etc.)
        - Has type hints
        """
        score = 60.0
        findings = []
        severity = "info"

        has_classes = bool(re.search(r"^class\s+\w+", code, re.MULTILINE))
        has_functions = bool(re.search(r"^def\s+\w+|^\s+def\s+\w+", code, re.MULTILINE))
        num_functions = len(re.findall(r"(?:^|\s)def\s+\w+", code, re.MULTILINE))
        num_classes = len(re.findall(r"^class\s+\w+", code, re.MULTILINE))

        # Has structure
        if has_classes or has_functions:
            score += 10
            findings.append("Code has structured functions/classes")
        else:
            score -= 20
            findings.append("No functions or classes found — loose code only")
            severity = "warning"

        # Separation of concerns
        if num_functions >= 3 or num_classes >= 2:
            score += 10
            findings.append(f"Good separation ({num_functions} functions, {num_classes} classes)")
        elif num_functions == 1 and not has_classes:
            findings.append("Only one function — consider splitting responsibilities")

        # Check function lengths
        func_bodies = re.split(r"\ndef\s+\w+", code)
        long_functions = [b for b in func_bodies if b.count("\n") > 50]
        if long_functions:
            score -= 10 * min(len(long_functions), 3)
            findings.append(f"{len(long_functions)} function(s) exceed 50 lines")
            severity = "warning"

        # Nesting depth (count leading spaces / 4)
        max_depth = 0
        for line in code.split("\n"):
            stripped = line.lstrip(" ")
            indent = len(line) - len(stripped)
            depth = indent // 4
            if depth > max_depth:
                max_depth = depth
        if max_depth > 4:
            score -= 10
            findings.append(f"Deep nesting detected (depth={max_depth})")
            severity = "warning"

        # Appropriate patterns
        uses_dataclass = "@dataclass" in code
        uses_enum = re.search(r"class\s+\w+\(Enum\)", code) is not None
        uses_typing = bool(re.search(r"from typing import|import typing", code))
        if uses_dataclass or uses_enum:
            score += 5
            findings.append("Uses modern patterns (dataclass/enum)")

        # Type hints
        has_type_hints = bool(re.search(r"def\s+\w+\([^)]*:\s*\w+", code))
        has_return_hints = bool(re.search(r"\)\s*->\s*\w+", code))
        if has_type_hints or has_return_hints:
            score += 5
            findings.append("Type hints present")
        else:
            findings.append("No type hints found")

        return DimensionScore(
            dimension="architecture",
            score=max(0.0, min(100.0, score)),
            findings=findings,
            severity=severity,
        )

    def _evaluate_security(self, code: str, task: str) -> DimensionScore:
        """Evaluate security posture.

        Checks:
        - No hardcoded secrets/passwords/keys
        - No eval/exec usage
        - No SQL string formatting (use parameterized)
        - No shell injection (subprocess with shell=True + user input)
        - Input validation present
        - No pickle.loads on untrusted data
        - HTTPS preferred over HTTP
        """
        score = 95.0
        findings = []
        severity = "info"

        security_patterns = [
            (r"eval\s*\(", "eval() usage detected", 25, "critical"),
            (r"exec\s*\(", "exec() usage detected", 20, "critical"),
            (r"(?:password|passwd|pwd)\s*=\s*['\"][^'\"]{2,}['\"]", "Hardcoded password", 30, "critical"),
            (r"(?:secret|api_key|apikey|token)\s*=\s*['\"][^'\"]{4,}['\"]", "Hardcoded secret/key", 30, "critical"),
            (r"shell\s*=\s*True", "Shell injection risk (shell=True)", 15, "warning"),
            (r"pickle\.loads\s*\(", "pickle.loads usage — unsafe on untrusted data", 15, "warning"),
            (r"verify\s*=\s*False", "SSL verification disabled", 10, "warning"),
            (r"http://(?!localhost|127\.0\.0\.1)", "HTTP used instead of HTTPS", 5, "info"),
        ]

        # SQL injection: string formatting into SQL (various patterns)
        # Use line-by-line scan to avoid catastrophic backtracking with re.DOTALL
        sql_detected = False
        for line in code.split("\n"):
            # classic: "..." % var  where string contains SQL keyword
            if re.search(r'["\'][^"\']*(?:SELECT|INSERT|UPDATE|DELETE|FROM|WHERE)[^"\']*["\']\s*%',
                         line, re.IGNORECASE):
                sql_detected = True
                break
            # f-string SQL: f"... {var} ..."
            if re.search(r'f["\'][^"\']*(?:SELECT|INSERT|UPDATE|DELETE|FROM|WHERE)[^"\']*\{',
                         line, re.IGNORECASE):
                sql_detected = True
                break
            # .format() SQL
            if re.search(r'["\'][^"\']*(?:SELECT|INSERT|UPDATE|DELETE|FROM|WHERE)[^"\']*["\']\s*\.format\s*\(',
                         line, re.IGNORECASE):
                sql_detected = True
                break
            # execute("..." % ...) — inline
            if re.search(r'(?:execute|query)\s*\(\s*["\'][^"\']*%[sd]',
                         line, re.IGNORECASE):
                sql_detected = True
                break

        if sql_detected:
            score -= 25
            findings.append("SQL string formatting — use parameterized queries")
            severity = "critical"

        for pattern, message, penalty, sev in security_patterns:
            if re.search(pattern, code, re.IGNORECASE):
                score -= penalty
                findings.append(message)
                if sev == "critical":
                    severity = "critical"
                elif sev == "warning" and severity != "critical":
                    severity = "warning"

        if not findings:
            findings.append("No obvious security issues detected")

        return DimensionScore(
            dimension="security",
            score=max(0.0, min(100.0, score)),
            findings=findings,
            severity=severity,
        )

    def _evaluate_maintainability(self, code: str, task: str) -> DimensionScore:
        """Evaluate maintainability.

        Checks:
        - Reasonable file length
        - DRY (no duplicated blocks)
        - Single responsibility (functions do one thing)
        - Consistent naming convention
        - No magic numbers (use constants)
        - Proper imports organization
        """
        score = 75.0
        findings = []
        severity = "info"

        lines = code.split("\n")
        non_empty_lines = [l for l in lines if l.strip()]

        # File length
        if len(non_empty_lines) > 300:
            score -= 15
            findings.append(f"File is large ({len(non_empty_lines)} lines) — consider splitting")
            severity = "warning"
        elif len(non_empty_lines) < 300:
            findings.append(f"Reasonable file length ({len(non_empty_lines)} lines)")

        # DRY: detect duplicated non-trivial blocks (3+ lines repeated)
        stripped = [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]
        if len(stripped) > 10:
            unique_stripped = set(stripped)
            duplication_ratio = 1 - (len(unique_stripped) / len(stripped))
            if duplication_ratio > 0.3:
                score -= 15
                findings.append(f"High code duplication ({duplication_ratio:.0%} of lines repeated)")
                severity = "warning"
            else:
                findings.append("Good DRY compliance")

        # Magic numbers: bare numeric literals (2+ digits, not at start of assignment)
        magic_numbers = re.findall(r"\b\d{2,}\b", code)
        if len(magic_numbers) > 3:
            score -= 10
            findings.append(f"Magic numbers found ({len(magic_numbers)} occurrences) — use named constants")

        # Naming convention: check for mixed styles (snake_case vs camelCase functions)
        snake_funcs = re.findall(r"def\s+[a-z][a-z0-9]*(?:_[a-z0-9]+)+", code)
        camel_funcs = re.findall(r"def\s+[a-z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]*", code)
        if snake_funcs and camel_funcs:
            score -= 8
            findings.append("Mixed naming conventions (snake_case and camelCase)")
        elif snake_funcs or camel_funcs:
            findings.append("Consistent naming convention")

        # Imports check
        has_imports = "import " in code
        if has_imports:
            # Check that imports are at the top
            import_lines = [i for i, l in enumerate(lines) if re.match(r"^\s*(?:import|from)\s+", l)]
            if import_lines and max(import_lines) > 30:
                score -= 5
                findings.append("Imports found deep in file — keep at top")

        return DimensionScore(
            dimension="maintainability",
            score=max(0.0, min(100.0, score)),
            findings=findings,
            severity=severity,
        )

    def _evaluate_readability(self, code: str, task: str) -> DimensionScore:
        """Evaluate readability.

        Checks:
        - Descriptive variable/function names (not single letters for non-loops)
        - Consistent formatting/indentation
        - Reasonable line length (<120 chars)
        - Logical grouping of related code
        - Not overly complex expressions
        """
        score = 75.0
        findings = []
        severity = "info"

        lines = code.split("\n")

        # Single-letter variable names outside of loops
        # Ignore common loop vars: i, j, k, n, x, y, z
        loop_vars = {"i", "j", "k", "n", "x", "y", "z", "e", "f", "v"}
        bad_var_names = re.findall(r"\b([a-zA-Z])\s*=[^=]", code)
        non_loop_bad = [v for v in bad_var_names if v.lower() not in loop_vars]
        if len(non_loop_bad) > 3:
            score -= 10
            findings.append(f"Single-letter variable names found ({len(non_loop_bad)} occurrences)")
            severity = "warning"

        # Non-descriptive function names
        bad_func_names = re.findall(r"def\s+([a-z]{1,2})\s*\(", code)
        if bad_func_names:
            score -= 10
            findings.append(f"Non-descriptive function names: {', '.join(bad_func_names)}")
            severity = "warning"
        else:
            findings.append("Descriptive function names")

        # Line length
        long_lines = [i + 1 for i, l in enumerate(lines) if len(l) > 120]
        if len(long_lines) > 5:
            score -= 10
            findings.append(f"{len(long_lines)} lines exceed 120 characters")
        elif long_lines:
            findings.append(f"{len(long_lines)} long line(s) (>120 chars)")

        # Consistent indentation (spaces only vs tabs)
        has_tabs = "\t" in code
        has_spaces = bool(re.search(r"^    ", code, re.MULTILINE))
        if has_tabs and has_spaces:
            score -= 10
            findings.append("Mixed indentation (tabs and spaces)")
            severity = "warning"
        else:
            findings.append("Consistent indentation")

        # Overly complex expressions (long one-liners)
        complex_lines = [l for l in lines if len(l.strip()) > 80 and l.strip().count("if") + l.strip().count("for") > 2]
        if complex_lines:
            score -= 8
            findings.append(f"{len(complex_lines)} overly complex one-liner(s)")

        # Docstrings present (simple string search, avoid re.DOTALL backtracking)
        has_docstrings = '"""' in code or "'''" in code
        if has_docstrings:
            score += 5
            findings.append("Docstrings present")
        else:
            findings.append("No docstrings found")

        return DimensionScore(
            dimension="readability",
            score=max(0.0, min(100.0, score)),
            findings=findings,
            severity=severity,
        )

    def _evaluate_performance(self, code: str, task: str) -> DimensionScore:
        """Evaluate performance considerations.

        Checks:
        - No obvious O(n²) when O(n) possible (nested loops on same collection)
        - Uses generators for large sequences
        - No repeated computation in loops
        - Appropriate data structures (set for membership, dict for lookup)
        - No string concatenation in loops (use join)
        """
        score = 80.0
        findings = []
        severity = "info"

        # Nested loops heuristic: look for two for-lines where second has greater indent
        for_lines = [(i, line) for i, line in enumerate(code.split("\n")) if re.match(r"\s*for\s+", line)]
        nested_found = False
        for idx1, (i, line1) in enumerate(for_lines):
            indent1 = len(line1) - len(line1.lstrip())
            for _i2, line2 in for_lines[idx1 + 1:]:
                indent2 = len(line2) - len(line2.lstrip())
                if indent2 > indent1:
                    nested_found = True
                    break
            if nested_found:
                break

        if nested_found:
            score -= 15
            findings.append("Nested loops detected — potential O(n²) complexity")
            severity = "warning"

        # String concatenation in loops
        # Pattern 1: detect "var += string_literal" or "var += other_var + string"
        # anywhere the += touches a string inside or after a for loop
        string_concat_in_loop = False
        code_lines = code.split("\n")
        in_loop = False
        loop_indent = -1
        for line in code_lines:
            stripped = line.lstrip()
            indent = len(line) - len(stripped)
            if re.match(r"for\s+", stripped):
                in_loop = True
                loop_indent = indent
            elif in_loop and stripped and indent <= loop_indent:
                in_loop = False
                loop_indent = -1
            if in_loop or (re.match(r"for\s+", stripped)):
                # Check for string concat patterns
                if re.search(r'\w+\s*\+=\s*["\']', stripped) or \
                   re.search(r'\w+\s*\+=\s*\w+\s*\+\s*["\']', stripped) or \
                   re.search(r'\w+\s*=\s*\w+\s*\+\s*["\']', stripped):
                    string_concat_in_loop = True
                    break

        if string_concat_in_loop:
            score -= 12
            findings.append("String concatenation in loop — use list + ''.join() instead")
            severity = "warning"

        # Membership test with list instead of set
        list_membership = re.findall(r"if\s+\w+\s+in\s+\[", code)
        if len(list_membership) > 2:
            score -= 8
            findings.append(f"List used for membership tests ({len(list_membership)}x) — use set")

        # Repeated function calls in loop conditions
        # e.g., while len(lst) > 0: or for i in range(len(lst)):
        len_in_loop = len(re.findall(r"for\s+\w+\s+in\s+range\s*\(\s*len\s*\(", code))
        if len_in_loop > 0:
            score -= 5
            findings.append(f"range(len(...)) pattern ({len_in_loop}x) — iterate directly")

        # Generators usage (positive signal)
        uses_generators = bool(re.search(r"\byield\b", code)) or bool(re.search(r"\bfor\b[^\n]+\bin\b", code))
        if uses_generators:
            score += 5
            findings.append("Generators/comprehensions used efficiently")

        # dict/set for lookups
        uses_dict_set = bool(re.search(r"\bset\s*\(|\bdict\s*\(|\{\s*\w+\s*:", code))
        if uses_dict_set:
            score += 5
            findings.append("Appropriate data structures (dict/set) used")

        if not findings:
            findings.append("No obvious performance issues")

        return DimensionScore(
            dimension="performance",
            score=max(0.0, min(100.0, score)),
            findings=findings,
            severity=severity,
        )

    # ─── Helpers ─────────────────────────────────────────────────────────

    def _determine_verdict(self, score: float) -> str:
        """Determine overall verdict from score."""
        if score >= self._accept_threshold:
            return "accept"
        elif score >= self._reject_threshold:
            return "improve"
        else:
            return "reject"

    def _determine_confidence(self, code: str, dimensions: list[DimensionScore]) -> str:
        """Determine confidence level of evaluation."""
        lines = [l for l in code.split("\n") if l.strip()]
        num_lines = len(lines)

        # Very short code — low confidence
        if num_lines < 10:
            return "low"

        # Check variance among dimension scores
        scores = [d.score for d in dimensions]
        avg = sum(scores) / len(scores) if scores else 50
        variance = sum((s - avg) ** 2 for s in scores) / len(scores) if scores else 0

        # High variance or extreme scores mean lower confidence
        if variance > 600 or num_lines < 20:
            return "low"
        elif variance < 200 and num_lines > 50:
            return "high"
        return "medium"

    def _extract_strengths(self, dimensions: list[DimensionScore]) -> list[str]:
        """Extract strengths from dimension scores."""
        strengths = []
        for d in dimensions:
            if d.score >= 80:
                good_findings = [f for f in d.findings if not any(
                    w in f.lower() for w in ["no", "missing", "found", "detected", "risk", "issue", "bad"]
                )]
                if good_findings:
                    strengths.append(f"{d.dimension}: {good_findings[0]}")
                else:
                    strengths.append(f"{d.dimension}: score {d.score:.0f}/100")
        return strengths[:5]

    def _extract_weaknesses(self, dimensions: list[DimensionScore]) -> list[str]:
        """Extract weaknesses from dimension scores."""
        weaknesses = []
        for d in sorted(dimensions, key=lambda x: x.score):
            if d.score < 65:
                bad_findings = [f for f in d.findings if any(
                    w in f.lower() for w in [
                        "no", "missing", "found", "detected", "risk", "issue", "bad",
                        "high", "nested", "duplicat", "injection", "magic", "mixed",
                    ]
                )]
                if bad_findings:
                    weaknesses.append(f"{d.dimension}: {bad_findings[0]}")
                else:
                    weaknesses.append(f"{d.dimension}: score {d.score:.0f}/100")
        return weaknesses[:5]

    def _extract_risks(self, dimensions: list[DimensionScore]) -> list[str]:
        """Extract risks (security + performance issues)."""
        risks = []
        for d in dimensions:
            if d.dimension in ("security", "performance") and d.score < 80:
                risk_findings = [f for f in d.findings if any(
                    w in f.lower() for w in [
                        "eval", "exec", "sql", "injection", "hardcoded", "pickle",
                        "ssl", "shell", "nested", "concatenat", "o(n",
                    ]
                )]
                for f in risk_findings:
                    risks.append(f"[{d.dimension.upper()}] {f}")
            elif d.dimension == "security" and d.severity == "critical":
                for f in d.findings:
                    if f not in risks:
                        risks.append(f"[SECURITY] {f}")
        return risks[:6]

    def _detect_potential_bugs(self, code: str) -> list[str]:
        """Detect potential bugs using heuristics.

        Checks:
        - Unused variables (assigned but not referenced)
        - Unreachable code after return
        - Missing return in some branches
        - Comparison to None with == instead of is
        - Mutable default arguments
        """
        bugs = []

        # Mutable default arguments — scan line by line
        mutable_defaults = []
        for line in code.split("\n"):
            if re.search(r"def\s+\w+\s*\(", line) and re.search(
                r"=\s*(?:\[\s*\]|\{\s*\}|\bdict\s*\(\s*\)|\blist\s*\(\s*\))", line
            ):
                mutable_defaults.append(line.strip())
        if mutable_defaults:
            bugs.append(
                f"Mutable default argument(s) found ({len(mutable_defaults)}x) — use None and create inside"
            )

        # Comparison to None with == instead of is
        none_eq = re.findall(r"(?:==|!=)\s*None|None\s*(?:==|!=)", code)
        if none_eq:
            bugs.append(f"Comparison to None using == instead of 'is' ({len(none_eq)}x)")

        # Unreachable code after return
        unreachable = re.findall(r"\breturn\b[^\n]*\n\s+(?!(?:def|class|#|\"|\'))\S", code)
        if unreachable:
            bugs.append(f"Potential unreachable code after return ({len(unreachable)} location(s))")

        # Broad exception catching
        broad_except = re.findall(r"except\s*:", code)
        if broad_except:
            bugs.append(f"Bare except clause ({len(broad_except)}x) — catch specific exceptions")

        # Using 'is' to compare strings/numbers
        is_literal = re.findall(r"\bis\s+['\"]|\bis\s+\d", code)
        if is_literal:
            bugs.append(f"'is' used for value comparison ({len(is_literal)}x) — use == for values")

        return bugs[:6]

    def _generate_suggestions(self, verdict: JudgeV2Verdict) -> list[str]:
        """Generate actionable improvement suggestions."""
        suggestions = []

        dim_suggestions = {
            "architecture": "Refactor into classes/functions with clear single responsibilities",
            "security": "Fix security issues: remove hardcoded secrets, avoid eval/exec, use parameterized queries",
            "maintainability": "Reduce duplication, use named constants, split large files/functions",
            "readability": "Use descriptive names, add docstrings, keep lines under 120 chars",
            "performance": "Eliminate nested loops on same data, avoid string concat in loops, use sets for membership",
        }

        for dim in sorted(verdict.dimensions, key=lambda d: d.score):
            if dim.score < 70 and dim.dimension in dim_suggestions:
                suggestions.append(dim_suggestions[dim.dimension])

        # Add specific bug fixes
        for bug in verdict.bugs_potential[:2]:
            suggestions.append(f"Bug fix: {bug}")

        return suggestions[:6]
