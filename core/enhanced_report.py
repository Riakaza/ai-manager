"""Enhanced Report V15 — rich execution report with ranking impact.

Extends the basic report to show:
- Why this model was chosen
- How it ranks in its category
- What impact this execution has on rankings
- Full decision transparency
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from core.types import TaskResult, ModelResponse
from core.judge_v2 import JudgeV2Verdict

logger = logging.getLogger("orchestrator.enhanced_report")


@dataclass
class EnhancedExecutionReport:
    """Complete execution report with V15 metadata."""
    # Task info
    task_id: str = ""
    timestamp: float = field(default_factory=time.time)

    # Classification
    complexity: str = ""        # simple, moderate, complex, critical
    category: str = ""
    difficulty: str = ""

    # Model selection
    chosen_model: str = ""
    chosen_provider: str = ""
    selection_reason: str = ""
    selection_method: str = ""   # adaptive_scoring, exploration, user_override, keyword_rule, fallback
    alternatives: list[str] = field(default_factory=list)

    # Exploration
    is_exploration: bool = False
    exploration_reason: str = ""

    # Execution
    score: float = 0.0
    judge_verdict: Optional[JudgeV2Verdict] = None
    decision: str = ""          # accept, retry, reject
    confidence: str = ""        # low, medium, high
    execution_time_ms: float = 0.0
    iterations: int = 0
    tokens_used: int = 0
    estimated_cost: float = 0.0

    # Provider health
    provider_health: str = ""   # healthy, degraded, unhealthy
    provider_health_score: float = 0.0

    # Ranking info
    model_rank_in_category: int = 0
    rank_impact: float = 0.0    # positive = improved, negative = dropped
    category_leader: str = ""

    # Errors
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class EnhancedReportBuilder:
    """Builds enhanced execution reports.

    Usage:
        builder = EnhancedReportBuilder()
        builder.set_task("task-123", "code_generation", "moderate", "high")
        builder.set_model_selection("gemini-3.5-flash", "gemini", "Best for code", "adaptive_scoring")
        builder.set_execution(score=85.0, time_ms=3200, iterations=1)
        builder.set_judge_verdict(verdict)
        builder.set_ranking_info(rank=1, impact=0.5, leader="gemini-3.5-flash")
        report = builder.build()
        print(builder.format_compact(report))
    """

    def __init__(self):
        self._report = EnhancedExecutionReport()

    def set_task(
        self, task_id: str, category: str, complexity: str, difficulty: str
    ) -> "EnhancedReportBuilder":
        """Set task classification info."""
        self._report.task_id = task_id
        self._report.category = category
        self._report.complexity = complexity
        self._report.difficulty = difficulty
        return self

    def set_model_selection(
        self,
        model: str,
        provider: str,
        reason: str,
        method: str,
        alternatives: Optional[list[str]] = None,
        is_exploration: bool = False,
        exploration_reason: str = "",
    ) -> "EnhancedReportBuilder":
        """Set model selection info."""
        self._report.chosen_model = model
        self._report.chosen_provider = provider
        self._report.selection_reason = reason
        self._report.selection_method = method
        self._report.alternatives = alternatives or []
        self._report.is_exploration = is_exploration
        self._report.exploration_reason = exploration_reason
        return self

    def set_execution(
        self,
        score: float,
        time_ms: float,
        iterations: int,
        tokens: int = 0,
        cost: float = 0.0,
        decision: str = "accept",
        confidence: str = "medium",
    ) -> "EnhancedReportBuilder":
        """Set execution results."""
        self._report.score = score
        self._report.execution_time_ms = time_ms
        self._report.iterations = iterations
        self._report.tokens_used = tokens
        self._report.estimated_cost = cost
        self._report.decision = decision
        self._report.confidence = confidence
        return self

    def set_judge_verdict(self, verdict: JudgeV2Verdict) -> "EnhancedReportBuilder":
        """Set judge evaluation results."""
        self._report.judge_verdict = verdict
        return self

    def set_provider_health(self, health: str, score: float) -> "EnhancedReportBuilder":
        """Set provider health info."""
        self._report.provider_health = health
        self._report.provider_health_score = score
        return self

    def set_ranking_info(self, rank: int, impact: float, leader: str) -> "EnhancedReportBuilder":
        """Set ranking information."""
        self._report.model_rank_in_category = rank
        self._report.rank_impact = impact
        self._report.category_leader = leader
        return self

    def add_error(self, error: str) -> "EnhancedReportBuilder":
        """Add an error to the report."""
        self._report.errors.append(error)
        return self

    def add_warning(self, warning: str) -> "EnhancedReportBuilder":
        """Add a warning."""
        self._report.warnings.append(warning)
        return self

    def build(self) -> EnhancedExecutionReport:
        """Build and return the report. Resets builder for next use."""
        report = self._report
        self._report = EnhancedExecutionReport()
        return report

    @staticmethod
    def format_compact(report: EnhancedExecutionReport) -> str:
        """Format report as compact multi-line string for display.

        Example output:
        ┌─ V15 Execution Report ─────────────────┐
        │ Task: code_generation | moderate | high  │
        │ Model: gemini-3.5-flash (gemini)         │
        │ Why: Best for code [adaptive_scoring]    │
        │ Alternatives: llama-3.3-70b, qwen-plus   │
        │ Score: 85.0 | Judge: 82.3 | accept       │
        │ Time: 3.2s | Iterations: 1 | Tokens: 1200│
        │ Health: healthy (95.0)                    │
        │ Rank: #1 in code_generation (↑0.5)       │
        │ Leader: gemini-3.5-flash                  │
        │ Exploration: NO                           │
        └──────────────────────────────────────────┘
        """
        width = 46

        def _pad(text: str) -> str:
            text = text[:width - 2]
            return f"│ {text:<{width - 2}} │"

        judge_score_str = ""
        if report.judge_verdict is not None:
            judge_score_str = f" | Judge: {report.judge_verdict.overall_score:.1f}"

        rank_arrow = ""
        if report.rank_impact > 0:
            rank_arrow = f" (↑{report.rank_impact:.1f})"
        elif report.rank_impact < 0:
            rank_arrow = f" (↓{abs(report.rank_impact):.1f})"

        alts = ", ".join(report.alternatives[:3]) if report.alternatives else "none"
        exploration_str = "YES" if report.is_exploration else "NO"
        if report.is_exploration and report.exploration_reason:
            exploration_str = f"YES — {report.exploration_reason}"

        time_s = report.execution_time_ms / 1000.0

        lines = [
            f"┌─ V15 Execution Report {'─' * (width - 22)}┐",
            _pad(f"Task: {report.category} | {report.complexity} | {report.difficulty}"),
            _pad(f"Model: {report.chosen_model} ({report.chosen_provider})"),
            _pad(f"Why: {report.selection_reason} [{report.selection_method}]"),
            _pad(f"Alternatives: {alts}"),
            _pad(
                f"Score: {report.score:.1f}{judge_score_str} | {report.decision}"
            ),
            _pad(
                f"Time: {time_s:.1f}s | Iterations: {report.iterations} | Tokens: {report.tokens_used}"
            ),
            _pad(f"Health: {report.provider_health} ({report.provider_health_score:.1f})"),
            _pad(
                f"Rank: #{report.model_rank_in_category} in {report.category}{rank_arrow}"
            ),
            _pad(f"Leader: {report.category_leader}"),
            _pad(f"Exploration: {exploration_str}"),
        ]

        if report.errors:
            for err in report.errors[:2]:
                lines.append(_pad(f"ERROR: {err}"))
        if report.warnings:
            for warn in report.warnings[:2]:
                lines.append(_pad(f"WARN: {warn}"))

        lines.append(f"└{'─' * (width)}┘")

        return "\n".join(lines)

    @staticmethod
    def format_json(report: EnhancedExecutionReport) -> dict:
        """Format report as JSON-serializable dict."""
        judge_data = None
        if report.judge_verdict is not None:
            v = report.judge_verdict
            judge_data = {
                "overall_score": v.overall_score,
                "verdict": v.verdict,
                "confidence": v.confidence,
                "dimensions": v.dimension_summary,
                "strengths": v.strengths,
                "weaknesses": v.weaknesses,
                "risks": v.risks,
                "bugs_potential": v.bugs_potential,
                "improvement_suggestions": v.improvement_suggestions,
            }

        return {
            "task_id": report.task_id,
            "timestamp": report.timestamp,
            "classification": {
                "complexity": report.complexity,
                "category": report.category,
                "difficulty": report.difficulty,
            },
            "model_selection": {
                "chosen_model": report.chosen_model,
                "chosen_provider": report.chosen_provider,
                "selection_reason": report.selection_reason,
                "selection_method": report.selection_method,
                "alternatives": report.alternatives,
            },
            "exploration": {
                "is_exploration": report.is_exploration,
                "exploration_reason": report.exploration_reason,
            },
            "execution": {
                "score": report.score,
                "decision": report.decision,
                "confidence": report.confidence,
                "execution_time_ms": report.execution_time_ms,
                "iterations": report.iterations,
                "tokens_used": report.tokens_used,
                "estimated_cost": report.estimated_cost,
            },
            "judge": judge_data,
            "provider_health": {
                "status": report.provider_health,
                "score": report.provider_health_score,
            },
            "ranking": {
                "rank_in_category": report.model_rank_in_category,
                "rank_impact": report.rank_impact,
                "category_leader": report.category_leader,
            },
            "errors": report.errors,
            "warnings": report.warnings,
        }
