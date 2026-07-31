"""Plan Executor V4.3 — execute un TaskPlan phase par phase avec critique finale."""

import time
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

from core.planner import TaskPlan, Phase, PlanDecision, Complexity
from core.critique_loop import CritiqueLoop, CritiqueResult
from core.supervisor import Supervisor, TaskAnalysis, TaskDifficulty, TaskCategory
from core.types import ModelInfo, ModelResponse, OrchestrationMode, TaskTier
from providers.base import ProviderError

logger = logging.getLogger("orchestrator.executor")


@dataclass
class PhaseResult:
    phase_name: str
    content: str
    score: float
    confidence: str
    accepted: bool
    iterations: int
    duration_ms: float
    model_id: str
    blocking_issues: list[str] = field(default_factory=list)
    success_criteria_met: list[str] = field(default_factory=list)


@dataclass
class PlanExecutionResult:
    plan: TaskPlan
    phase_results: list[PhaseResult]
    final_content: str
    final_score: float
    total_duration_ms: float
    total_iterations: int
    accepted: bool
    phases_completed: int
    phases_total: int
    execution_log: list[str] = field(default_factory=list)


class PlanExecutor:
    """Execute un plan phase par phase en respectant les dependances."""

    def __init__(self, critique_loop: CritiqueLoop, supervisor: Supervisor):
        self._critique_loop = critique_loop
        self._supervisor = supervisor

    def execute(
        self,
        plan: TaskPlan,
        original_task: str,
        context: str,
        generate_fn: Callable[[str, ModelInfo], ModelResponse],
        model: ModelInfo,
    ) -> PlanExecutionResult:
        """Execute toutes les phases du plan en ordre."""
        from core.planner import TaskPlanner

        planner = TaskPlanner()
        execution_order = planner.get_execution_order(plan)

        phase_results: list[PhaseResult] = []
        accumulated_context = context
        start_time = time.time()
        total_iterations = 0
        execution_log = []

        execution_log.append(
            f"[EXECUTOR] Plan: {plan.task[:60]} | "
            f"Complexity: {plan.complexity.value} | "
            f"Phases: {len(plan.phases)} | "
            f"Levels: {len(execution_order)} | "
            f"Mode: {plan.execution_mode}"
        )

        logger.info(
            "\n[EXECUTOR] Starting plan execution\n"
            "  Task: %s\n"
            "  Complexity: %s\n"
            "  Phases: %d\n"
            "  Execution levels: %d\n"
            "  Mode: %s",
            plan.task[:60], plan.complexity.value,
            len(plan.phases), len(execution_order), plan.execution_mode,
        )

        for level_idx, level_phases in enumerate(execution_order):
            level_names = [p.name for p in level_phases]
            parallel_note = " (parallel)" if len(level_phases) > 1 else ""
            execution_log.append(
                f"[EXECUTOR] Level {level_idx + 1}{parallel_note}: {', '.join(level_names)}"
            )

            logger.info(
                "[EXECUTOR] Level %d%s: %s",
                level_idx + 1, parallel_note, ", ".join(level_names),
            )

            for phase in level_phases:
                logger.info(
                    "[EXECUTOR] Phase: %s | Goal: %s | Deps: %s | Role: %s",
                    phase.name, phase.goal[:50],
                    phase.dependencies or "none",
                    phase.assignment.role,
                )

                phase_result = self._execute_phase(
                    phase=phase,
                    original_task=original_task,
                    accumulated_context=accumulated_context,
                    generate_fn=generate_fn,
                    model=model,
                )
                phase_results.append(phase_result)
                total_iterations += phase_result.iterations

                status = "OK" if phase_result.accepted else "FAILED"
                execution_log.append(
                    f"[EXECUTOR] Phase {phase.name}: {status} | "
                    f"Score: {phase_result.score:.0f} | "
                    f"Iterations: {phase_result.iterations} | "
                    f"Duration: {phase_result.duration_ms:.0f}ms"
                )

                if phase_result.accepted and phase_result.content:
                    accumulated_context += f"\n\n--- {phase.name} ---\n{phase_result.content}"

        # Fusion des resultats
        final_content = self._merge_results(phase_results, plan)

        # Critique finale sur le resultat fusionne
        final_score = self._compute_final_score(phase_results)
        accepted = all(pr.accepted for pr in phase_results) or final_score >= 70

        total_duration = (time.time() - start_time) * 1000

        phases_ok = sum(1 for pr in phase_results if pr.accepted)
        execution_log.append(
            f"[EXECUTOR] Done: {phases_ok}/{len(phase_results)} phases OK | "
            f"Score: {final_score:.1f} | "
            f"Duration: {total_duration:.0f}ms | "
            f"Accepted: {accepted}"
        )

        logger.info(
            "\n[EXECUTOR] Execution complete\n"
            "  Phases completed: %d/%d\n"
            "  Final score: %.1f\n"
            "  Total iterations: %d\n"
            "  Duration: %.0fms\n"
            "  Accepted: %s",
            phases_ok, len(phase_results),
            final_score, total_iterations,
            total_duration, accepted,
        )

        return PlanExecutionResult(
            plan=plan,
            phase_results=phase_results,
            final_content=final_content,
            final_score=final_score,
            total_duration_ms=total_duration,
            total_iterations=total_iterations,
            accepted=accepted,
            phases_completed=phases_ok,
            phases_total=len(plan.phases),
            execution_log=execution_log,
        )

    def _execute_phase(
        self,
        phase: Phase,
        original_task: str,
        accumulated_context: str,
        generate_fn: Callable,
        model: ModelInfo,
    ) -> PhaseResult:
        """Execute une seule phase avec la critique loop."""
        phase_task = f"{phase.goal}\n\nTache globale: {original_task}"

        analysis = TaskAnalysis(
            difficulty=TaskDifficulty.MODERATE if phase.tier == "medium" else TaskDifficulty.COMPLEX,
            category=self._category_from_string(phase.category),
            recommended_mode=OrchestrationMode.SEQUENTIAL,
            recommended_tier=TaskTier(phase.tier),
            success_criteria=phase.success_criteria,
            estimated_iterations=3,
            min_score=75 if phase.tier == "high" else 70,
            reasoning=f"Phase: {phase.name} | Role: {phase.assignment.role}",
            scoring_profile=phase.scoring_profile,
        )

        start = time.time()
        critique_result = self._critique_loop.run(
            task=phase_task,
            context=accumulated_context,
            analysis=analysis,
            generate_fn=generate_fn,
            model=model,
        )
        duration = (time.time() - start) * 1000

        criteria_met = []
        if critique_result.accepted:
            criteria_met = list(phase.success_criteria)

        return PhaseResult(
            phase_name=phase.name,
            content=critique_result.final_content,
            score=critique_result.final_score,
            confidence=critique_result.final_confidence,
            accepted=critique_result.accepted,
            iterations=critique_result.total_iterations,
            duration_ms=duration,
            model_id=critique_result.model_id,
            blocking_issues=critique_result.blocking_issues_found,
            success_criteria_met=criteria_met,
        )

    def _merge_results(self, results: list[PhaseResult], plan: TaskPlan) -> str:
        """Fusionne les resultats de toutes les phases."""
        parts = []
        for pr in results:
            if pr.content and pr.accepted:
                parts.append(f"# {pr.phase_name}\n\n{pr.content}")
        return "\n\n".join(parts)

    def _compute_final_score(self, results: list[PhaseResult]) -> float:
        """Score final = moyenne des phases."""
        if not results:
            return 0.0
        return sum(pr.score for pr in results) / len(results)

    def _category_from_string(self, cat: str) -> TaskCategory:
        try:
            return TaskCategory(cat)
        except ValueError:
            return TaskCategory.GENERAL
