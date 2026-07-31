"""Boucle critique/correction V4.2 — avec Decision Engine et problemes bloquants."""

import time
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

from core.types import ModelInfo, ModelResponse, TaskStatus
from core.scorer import Scorer, ScoreResult
from core.blocking import BlockingDetector, BlockingAnalysis
from core.decision import DecisionEngine, Decision, Confidence, DecisionResult, VersionComparison
from core.supervisor import Supervisor, TaskAnalysis, IterationFeedback
from core.prompt_builder import PromptBuilder
from providers.base import ProviderError

logger = logging.getLogger("orchestrator.critique")


@dataclass
class IterationRecord:
    iteration: int
    content: str
    score: float
    confidence: str
    decision: str
    criteria_details: dict
    blocking_issues: list[str]
    blocking_executed: bool
    problems: list[str]
    correction_feedback: str
    duration_ms: float
    model_id: str
    accepted: bool
    comparison: Optional[dict] = None


@dataclass
class CritiqueResult:
    final_content: str
    final_score: float
    final_confidence: str
    iterations: list[IterationRecord]
    total_iterations: int
    total_duration_ms: float
    accepted: bool
    model_id: str
    provider: str
    improvement_history: list[float]
    blocking_issues_found: list[str] = field(default_factory=list)
    problems_fixed: list[str] = field(default_factory=list)
    scoring_profile: str = "default"


class CritiqueLoop:
    """Execute le cycle: genere -> score -> blockers -> decide -> corrige."""

    def __init__(
        self,
        scorer: Scorer,
        supervisor: Supervisor,
        prompt_builder: PromptBuilder,
        blocking_detector: Optional[BlockingDetector] = None,
        decision_engine: Optional[DecisionEngine] = None,
    ):
        self._scorer = scorer
        self._supervisor = supervisor
        self._prompt_builder = prompt_builder
        self._blocking = blocking_detector or BlockingDetector()
        self._decision = decision_engine or DecisionEngine()

    def run(
        self,
        task: str,
        context: str,
        analysis: TaskAnalysis,
        generate_fn: Callable[[str, ModelInfo], ModelResponse],
        model: ModelInfo,
    ) -> CritiqueResult:
        """Execute le cycle complet critique/correction avec decisions."""
        iterations: list[IterationRecord] = []
        scores_history: list[float] = []
        all_blocking_issues: list[str] = []
        previous_issues: list[str] = []
        start_time = time.time()
        best_content = ""
        best_score = 0.0
        best_confidence = Confidence.LOW

        max_iter = analysis.estimated_iterations
        min_score = analysis.min_score
        profile = analysis.scoring_profile
        current_prompt = self._prompt_builder.build(task, context)

        for i in range(1, max_iter + 1):
            # --- Generation ---
            iter_start = time.time()
            try:
                response = generate_fn(current_prompt, model)
                content = response.content
            except ProviderError as e:
                iterations.append(IterationRecord(
                    iteration=i, content="", score=0,
                    confidence="low", decision="error",
                    criteria_details={}, blocking_issues=[],
                    blocking_executed=False,
                    problems=[str(e)], correction_feedback="",
                    duration_ms=0, model_id=model.id, accepted=False,
                ))
                break

            # --- Scoring avec profil adapte ---
            score_result = self._scorer.score(content, task, context, profile=profile)

            # --- Detection blockers (OBLIGATOIRE — jamais skip) ---
            blocking = self._blocking.analyze(content, task)
            logger.info(
                "[BLOCKING CHECK] iter=%d model=%s executed=true "
                "critical=%d high=%d issues=%s",
                i, model.id, blocking.critical_count, blocking.high_count,
                [issue.message for issue in blocking.issues],
            )

            # --- Decision Engine (blockers ont le dernier mot) ---
            decision_result = self._decision.decide(
                score_result=score_result,
                blocking=blocking,
                min_score=min_score,
                iteration=i,
                max_iterations=max_iter,
                previous_issues=previous_issues,
            )
            logger.info(
                "[DECISION] iter=%d score=%.1f decision=%s confidence=%s blockers=%s",
                i, score_result.total, decision_result.decision.value,
                decision_result.confidence.value, decision_result.blocking_issues,
            )

            iter_duration = (time.time() - iter_start) * 1000

            # --- Comparaison versions ---
            comparison_dict = None
            if decision_result.comparison:
                comparison_dict = {
                    "score_delta": scores_history[-1] - score_result.total if scores_history else 0,
                    "problems_resolved": decision_result.comparison.problems_resolved,
                    "problems_introduced": decision_result.comparison.problems_introduced,
                    "improved": decision_result.comparison.improved,
                }

            criteria_details = {
                c.name: {"score": c.score, "weight": c.weight, "details": c.details}
                for c in score_result.criteria
            }

            blocker_messages = [issue.message for issue in blocking.issues]
            all_blocking_issues.extend(blocker_messages)

            record = IterationRecord(
                iteration=i,
                content=content,
                score=score_result.total,
                confidence=decision_result.confidence.value,
                decision=decision_result.decision.value,
                criteria_details=criteria_details,
                blocking_issues=blocker_messages,
                blocking_executed=True,
                problems=decision_result.reasons + score_result.reasons,
                correction_feedback=decision_result.correction_feedback,
                duration_ms=iter_duration,
                model_id=model.id,
                accepted=decision_result.decision == Decision.ACCEPT,
                comparison=comparison_dict,
            )
            iterations.append(record)
            scores_history.append(score_result.total)

            # Track best
            if score_result.total > best_score:
                best_score = score_result.total
                best_content = content
                best_confidence = decision_result.confidence

            # --- Decision ---
            if decision_result.decision == Decision.ACCEPT:
                break

            if decision_result.decision == Decision.REJECT_FINAL:
                break

            # --- Prepare correction ---
            previous_issues = blocker_messages
            if decision_result.correction_feedback:
                current_prompt = self._prompt_builder.build_improvement(
                    task, content,
                    decision_result.blocking_issues + score_result.reasons + score_result.suggestions,
                )
                current_prompt += f"\n\n{decision_result.correction_feedback}"
            else:
                # Fallback: superviseur feedback
                feedback = self._supervisor.evaluate_iteration(
                    iteration=i,
                    score=score_result.total,
                    max_iterations=max_iter,
                    min_score=min_score,
                    problems=score_result.reasons,
                    previous_scores=scores_history[:-1],
                )
                if not feedback.should_retry:
                    break
                current_prompt = self._prompt_builder.build_improvement(
                    task, content, score_result.reasons + score_result.suggestions
                )

        # Determiner les problemes corriges
        problems_fixed = []
        if len(iterations) >= 2:
            first_issues = set(iterations[0].blocking_issues)
            last_issues = set(iterations[-1].blocking_issues)
            problems_fixed = list(first_issues - last_issues)

        total_duration = (time.time() - start_time) * 1000
        accepted = any(r.accepted for r in iterations)

        # Si aucune iteration acceptee, utiliser la meilleure
        if not accepted and iterations:
            best_iter = max(iterations, key=lambda r: r.score)
            best_content = best_iter.content
            best_score = best_iter.score

        return CritiqueResult(
            final_content=best_content,
            final_score=best_score,
            final_confidence=best_confidence.value,
            iterations=iterations,
            total_iterations=len(iterations),
            total_duration_ms=total_duration,
            accepted=accepted,
            model_id=model.id,
            provider=model.provider,
            improvement_history=scores_history,
            blocking_issues_found=list(set(all_blocking_issues)),
            problems_fixed=problems_fixed,
            scoring_profile=profile,
        )
