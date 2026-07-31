"""Orchestrateur central V15+ — Adaptive Memory, Smart Router, Judge V2, Benchmark V2,
Health Monitor, Rate Limiter, Exploration Engine, Category Ranking, Enhanced Report."""

import time
import logging
from typing import Optional

from core.config import Config
from core.registry import ModelRegistry
from core.validator import ResponseValidator
from core.prompt_builder import PromptBuilder
from core.metrics import MetricsCollector
from core.scorer import Scorer
from core.blocking import BlockingDetector
from core.decision import DecisionEngine
from core.supervisor import Supervisor, TaskAnalysis
from core.critique_loop import CritiqueLoop, CritiqueResult
from core.planner import TaskPlanner, TaskPlan, PlanDecision, Complexity
from core.plan_executor import PlanExecutor, PlanExecutionResult
from core.judge import Judge
from core.benchmark import BenchmarkEngine
from core.collaboration import CollaborationEngine
from core.self_improve import SelfImprover
from core.cost_optimizer import CostOptimizer
from core.report import ReportBuilder, ExecutionReport
from core.types import (
    ModelInfo, ModelResponse, TaskRequest, TaskResult,
    TaskStatus, OrchestrationMode, TaskTier,
)
from providers.base import BaseProvider, ProviderError

# V15 imports
from core.memory_v2 import PerformanceMemoryV2, ExtendedPerformanceRecord
from core.smart_router import SmartRouterV2
from core.provider_factory import ProviderFactory
from core.provider_registry import ProviderRegistry
from core.health_monitor import HealthMonitor
from core.rate_limiter import RateLimiter, RateLimitConfig
from core.exploration import ExplorationEngine, ExplorationConfig, ExplorationStrategy
from core.judge_v2 import JudgeV2
from core.category_ranking import CategoryRankingEngine
from core.enhanced_report import EnhancedReportBuilder
from core.observability_v2 import ObservabilityDashboardV2
from core.benchmark_v2 import BenchmarkEngineV2
from core.model_profile import ModelProfileRegistry

# Keep PerformanceMemory import for type annotation on the property
from core.memory import PerformanceMemory

from modes.sequential import SequentialMode
from modes.debate import DebateMode
from modes.specialization import SpecializationMode
from modes.fallback import FallbackMode

logger = logging.getLogger("orchestrator")


class Orchestrator:
    """
    Point d'entree principal V15.
    Cycle: superviseur -> planner -> [direct | plan+execute] ->
    critique -> blocking -> decision -> memoire -> self-improve.
    """

    def __init__(self, config: Optional[Config] = None):
        self._config = config or Config()
        self._registry = ModelRegistry(self._config)

        # V16: ProviderRegistry — unique source de verite
        self._provider_registry = ProviderRegistry(self._config)

        # V15 memory (drop-in replacement for PerformanceMemory)
        self._memory = PerformanceMemoryV2()

        # V15 components
        self._health_monitor = HealthMonitor()
        self._rate_limiter = RateLimiter()

        # Build ExplorationConfig from config if section exists
        exploration_config_raw = {}
        if hasattr(self._config, "_raw") and self._config._raw:
            exploration_config_raw = self._config._raw.get("exploration", {})
        exploration_cfg = ExplorationConfig(
            strategy=ExplorationStrategy(exploration_config_raw.get("strategy", "ucb1")),
            exploration_ratio=exploration_config_raw.get("exploration_ratio", 0.15),
            min_exploration_ratio=exploration_config_raw.get("min_exploration_ratio", 0.05),
            decay_rate=exploration_config_raw.get("decay_rate", 0.995),
            ucb_confidence=exploration_config_raw.get("ucb_confidence", 2.0),
            min_trials=exploration_config_raw.get("min_trials", 3),
            cold_start_bonus=exploration_config_raw.get("cold_start_bonus", 10.0),
        )
        self._exploration = ExplorationEngine(exploration_cfg)

        # SmartRouterV2 replaces TaskRouter — now with ProviderRegistry
        self._router = SmartRouterV2(
            self._config,
            self._registry,
            self._memory,
            self._health_monitor,
            self._rate_limiter,
            self._exploration,
            provider_registry=self._provider_registry,
        )

        self._validator = ResponseValidator(self._config.get_validation_config())
        self._prompt_builder = PromptBuilder()
        self._metrics = MetricsCollector()
        self._scorer = Scorer()
        self._blocking = BlockingDetector()
        self._decision = DecisionEngine()
        self._supervisor = Supervisor()
        self._planner = TaskPlanner()

        # V1 Judge stays for critique loop dimensions
        self._judge = Judge()

        # V2 Judge for supplementary multi-dimensional evaluation
        self._judge_v2 = JudgeV2()

        self._critique_loop = CritiqueLoop(
            self._scorer, self._supervisor, self._prompt_builder,
            self._blocking, self._decision,
        )
        self._plan_executor = PlanExecutor(self._critique_loop, self._supervisor)

        # V15 components
        self._category_ranking = CategoryRankingEngine(self._memory)
        self._model_profiles = ModelProfileRegistry(self._config, self._memory)

        # BenchmarkEngineV2 (drop-in replacement)
        self._benchmark = BenchmarkEngineV2(self._scorer, self._judge, self._blocking, data_dir="data")

        self._collaboration = CollaborationEngine(self._registry, self._memory)
        self._self_improver = SelfImprover(self._memory)
        self._cost_optimizer = CostOptimizer(self._registry, self._memory)

        # ObservabilityDashboardV2 (drop-in replacement)
        self._observability = ObservabilityDashboardV2(
            self._memory, self._metrics, self._registry, self._self_improver,
        )

        # ProviderFactory for V15 provider creation
        self._provider_factory = ProviderFactory(self._config)

        # EnhancedReportBuilder (stateless, reused across calls)
        self._enhanced_report_builder = EnhancedReportBuilder()

        self._providers: dict[str, BaseProvider] = {}
        self._modes = {}

        self._init_providers()
        self._init_modes()

    def _init_providers(self):
        """Create providers via ProviderFactory — auto-registers native types from config."""
        self._register_native_providers()
        self._providers = self._provider_factory.create_all()

        # Register arms in exploration engine
        for model in self._registry.get_all_models():
            self._exploration.register_arm(model.id, model.provider)

        # Configure rate limiter from model config
        for model in self._registry.get_all_models():
            self._rate_limiter.configure(
                model.provider,
                model.id,
                RateLimitConfig(rpm=model.rpm, rpd=model.rpd),
            )

    def _register_native_providers(self):
        """Auto-register native provider classes based on provider_type in config.

        A provider with provider_type='native' (or no base_url) gets its class
        auto-discovered from providers/<name>_provider.py.
        No hardcoded list — purely config-driven.
        """
        for provider_info in self._provider_registry.get_all_providers():
            if provider_info.provider_type == "native" and provider_info.enabled:
                try:
                    import importlib
                    module = importlib.import_module(f"providers.{provider_info.id}_provider")
                    class_name = f"{provider_info.id.capitalize()}Provider"
                    provider_class = getattr(module, class_name, None)
                    if provider_class:
                        self._provider_factory.register_type(provider_info.id, provider_class)
                        logger.info("Auto-registered native provider: %s", provider_info.id)
                except (ImportError, AttributeError) as e:
                    logger.warning("Could not auto-register native provider '%s': %s", provider_info.id, e)

    def _init_modes(self):
        self._modes = {
            OrchestrationMode.SEQUENTIAL: SequentialMode(self._validator, self._prompt_builder),
            OrchestrationMode.DEBATE: DebateMode(self._validator, self._prompt_builder),
            OrchestrationMode.SPECIALIZATION: SpecializationMode(self._validator, self._prompt_builder),
            OrchestrationMode.FALLBACK: FallbackMode(self._validator, self._prompt_builder),
        }

    def run(self, request: TaskRequest) -> TaskResult:
        """Execute une tache avec le cycle: superviseur -> planner -> execute -> memoire."""
        rb = ReportBuilder()

        # --- Phase 1: Analyse superviseur ---
        analysis = self._supervisor.analyze(request.prompt, request.context)

        effective_mode = request.mode
        if request.mode == OrchestrationMode.SEQUENTIAL:
            effective_mode = analysis.recommended_mode
        effective_tier = request.tier or analysis.recommended_tier

        rb.set_supervisor(
            category=analysis.category.value,
            difficulty=analysis.difficulty.value,
            mode=effective_mode.value,
            profile=analysis.scoring_profile,
            min_score=analysis.min_score,
            reasoning=analysis.reasoning,
        )

        # --- Phase 2: Planification ---
        plan = self._planner.plan(request.prompt, analysis)

        rb.set_planner(
            planning_required=(plan.decision == PlanDecision.PLAN),
            complexity=plan.complexity.value,
            phases=[p.name for p in plan.phases],
            dependency_graph=self._planner.get_dependency_graph(plan),
            strategy=plan.execution_mode,
        )

        # --- Phase 3: Routing (V15: SmartRouterV2.route_smart) ---
        routing_metadata = dict(request.metadata)
        routing_metadata["category"] = analysis.category.value
        routing_metadata["difficulty"] = analysis.difficulty.value

        enhanced_request = TaskRequest(
            prompt=request.prompt,
            context=request.context,
            tier=effective_tier,
            preferred_provider=request.preferred_provider,
            preferred_model=request.preferred_model or self._get_memory_recommendation(analysis),
            mode=effective_mode,
            max_retries=request.max_retries,
            metadata=routing_metadata,
        )
        routing_decision = self._router.route_smart(enhanced_request)
        primary_model = routing_decision.model
        fallback_chain = self._registry.get_fallback_chain(primary_model.id)

        rb.set_router(
            chosen_model=primary_model.id,
            provider=primary_model.provider,
            method=routing_decision.decision_method,
            reason=routing_decision.reason,
            scores=[
                {
                    "model_id": s.model_id,
                    "total_score": s.total_score,
                    "reasons": s.reasons,
                }
                for s in routing_decision.scores[:5]
            ],
        )

        # --- Phase 4: Execution ---
        if plan.decision == PlanDecision.DIRECT:
            critique_result = self._execute_direct(request, analysis, primary_model, fallback_chain)
        else:
            plan_result = self._execute_plan(plan, request, primary_model)
            critique_result = self._plan_result_to_critique(plan_result)

        # --- Phase 4b: Remplir iterations dans le rapport ---
        for it in critique_result.iterations:
            rb.add_iteration(
                iteration=it.iteration,
                score=it.score,
                confidence=it.confidence,
                decision=it.decision,
                issues=it.problems[:3],
                corrections=[it.correction_feedback[:100]] if it.correction_feedback else [],
                blocking=it.blocking_issues,
                duration_ms=it.duration_ms,
            )

        # --- Phase 4c: Judge V1 evaluation (stays in critique loop) ---
        judgment = self._judge.evaluate(
            request.prompt, critique_result.final_content,
            criteria=analysis.success_criteria,
        )
        rb.set_judge(
            overall_score=judgment.overall_score,
            strengths=judgment.strengths,
            weaknesses=judgment.weaknesses,
            suggestions=judgment.suggestions,
            dimensions={p.aspect: p.score for p in judgment.points},
        )

        # --- Phase 4d: Judge V2 supplementary multi-dimensional evaluation ---
        judge_v2_verdict = self._judge_v2.evaluate(
            critique_result.final_content,
            request.prompt,
            request.context,
        )

        # --- Phase 4e: Blocking report (final iteration state only) ---
        last_iter = critique_result.iterations[-1] if critique_result.iterations else None
        final_blockers = last_iter.blocking_issues if last_iter else []
        rb.set_blocking(
            executed=last_iter.blocking_executed if last_iter else True,
            critical=sum(1 for b in final_blockers if "hardcode" in b.lower() or "eval" in b.lower()),
            high=len(final_blockers),
            issues=final_blockers,
            decision="PASS" if not final_blockers else "BLOCKED",
        )

        # --- Phase 5: Decision ---
        rb.set_decision(
            decision="ACCEPT" if critique_result.accepted else "REJECT",
            confidence=critique_result.final_confidence,
            score=critique_result.final_score,
            reason="Score suffisant, aucun blocker" if critique_result.accepted else "Score insuffisant ou blockers",
        )

        # --- Phase 6: Enregistrement memoire (V15: ExtendedPerformanceRecord) ---
        self._record_to_memory(analysis, critique_result, plan, judge_v2_verdict)

        # Update exploration engine after recording
        self._exploration.update(
            critique_result.model_id,
            critique_result.final_score,
            critique_result.accepted,
        )

        rb.set_memory(
            stored=True,
            plan_recorded=(plan.decision == PlanDecision.PLAN),
            learning=f"Score {critique_result.final_score:.0f} pour {analysis.category.value}/{analysis.difficulty.value}",
        )

        rb.set_cost(
            tier=primary_model.tier.value,
            iterations=critique_result.total_iterations,
            duration_ms=critique_result.total_duration_ms,
        )

        # --- Phase 7: Construction du resultat ---
        result = self._build_result(critique_result, analysis, effective_mode)
        result.execution_report = rb.report

        # --- Phase 8: Build enhanced report (V15) ---
        enhanced = self._enhanced_report_builder
        initial_score = critique_result.improvement_history[0] if critique_result.improvement_history else 0
        enhanced.set_task(
            "",
            analysis.category.value,
            plan.complexity.value if plan else "simple",
            analysis.difficulty.value,
        )
        enhanced.set_model_selection(
            model=primary_model.id,
            provider=primary_model.provider,
            reason=routing_decision.reason,
            method=routing_decision.decision_method,
            alternatives=getattr(routing_decision, "alternatives", []),
            is_exploration=getattr(routing_decision, "is_exploration", False),
            exploration_reason=getattr(routing_decision, "exploration_reason", ""),
        )
        enhanced.set_execution(
            score=critique_result.final_score,
            time_ms=critique_result.total_duration_ms,
            iterations=critique_result.total_iterations,
            decision="accept" if critique_result.accepted else "reject",
            confidence=critique_result.final_confidence,
        )
        enhanced.set_judge_verdict(judge_v2_verdict)
        health = self._health_monitor.get_health(primary_model.provider, primary_model.id)
        enhanced.set_provider_health(health.level.value, health.health_score)
        rank = self._category_ranking.get_model_rank(primary_model.id, analysis.category.value)
        delta = self._category_ranking.get_ranking_delta(
            primary_model.id, analysis.category.value, critique_result.final_score
        )
        leader = self._category_ranking.get_best_model(analysis.category.value) or ""
        enhanced.set_ranking_info(rank or 0, delta, leader)
        enhanced_report = enhanced.build()
        result.enhanced_report = enhanced_report

        self._metrics.record(result)
        return result

    def run_simple(self, prompt: str, context: str = "", mode: str = "sequential") -> str:
        """Interface simplifiee: retourne le texte ou leve une exception."""
        request = TaskRequest(
            prompt=prompt,
            context=context,
            mode=OrchestrationMode(mode),
        )
        result = self.run(request)
        if result.status == TaskStatus.SUCCESS and result.response:
            return result.response.content
        raise RuntimeError(f"Echec apres {result.total_attempts} tentatives. Historique: {result.history}")

    def run_supervised(self, prompt: str, context: str = "") -> dict:
        """Execution complete avec rapport detaille du superviseur."""
        request = TaskRequest(prompt=prompt, context=context)
        result = self.run(request)

        report = result.execution_report
        return {
            "status": result.status.value,
            "content": result.response.content if result.response else None,
            "analysis": {
                "difficulty": report.supervisor.difficulty if report else "unknown",
                "category": report.supervisor.category if report else "unknown",
                "mode": report.supervisor.execution_mode if report else "unknown",
                "scoring_profile": report.supervisor.scoring_profile if report else "default",
                "min_score": report.supervisor.min_score if report else 0,
                "reasoning": report.supervisor.reasoning if report else "",
            },
            "execution": {
                "model": result.response.model_id if result.response else None,
                "iterations": result.total_attempts,
                "duration_ms": result.total_duration_ms,
                "score": result.validation.score if result.validation else 0,
                "confidence": result.history[-1].get("confidence", "unknown") if result.history else "unknown",
            },
            "history": result.history,
        }

    def _execute_direct(
        self, request: TaskRequest, analysis: TaskAnalysis,
        primary_model: ModelInfo, fallback_chain: list[ModelInfo],
    ) -> CritiqueResult:
        """Execution directe sans plan (taches simples)."""
        critique_result = self._critique_loop.run(
            task=request.prompt,
            context=request.context,
            analysis=analysis,
            generate_fn=self._generate,
            model=primary_model,
        )

        if not critique_result.accepted:
            for fallback_model in fallback_chain[1:]:
                fallback_result = self._critique_loop.run(
                    task=request.prompt,
                    context=request.context,
                    analysis=analysis,
                    generate_fn=self._generate,
                    model=fallback_model,
                )
                if fallback_result.accepted:
                    return fallback_result

        return critique_result

    def _execute_plan(
        self, plan: TaskPlan, request: TaskRequest, model: ModelInfo,
    ) -> PlanExecutionResult:
        """Execute un plan multi-phases."""
        return self._plan_executor.execute(
            plan=plan,
            original_task=request.prompt,
            context=request.context,
            generate_fn=self._generate,
            model=model,
        )

    def _plan_result_to_critique(self, plan_result: PlanExecutionResult) -> CritiqueResult:
        """Convertit un PlanExecutionResult en CritiqueResult pour compatibilite."""
        from core.critique_loop import IterationRecord

        iterations = []
        for pr in plan_result.phase_results:
            iterations.append(IterationRecord(
                iteration=len(iterations) + 1,
                content=pr.content,
                score=pr.score,
                confidence=pr.confidence,
                decision="accept" if pr.accepted else "reject_correct",
                criteria_details={},
                blocking_issues=pr.blocking_issues,
                blocking_executed=True,
                problems=[],
                correction_feedback="",
                duration_ms=pr.duration_ms,
                model_id=pr.model_id,
                accepted=pr.accepted,
            ))

        return CritiqueResult(
            final_content=plan_result.final_content,
            final_score=plan_result.final_score,
            final_confidence="high" if plan_result.accepted else "low",
            iterations=iterations,
            total_iterations=plan_result.total_iterations,
            total_duration_ms=plan_result.total_duration_ms,
            accepted=plan_result.accepted,
            model_id=iterations[0].model_id if iterations else "",
            provider="",
            improvement_history=[pr.score for pr in plan_result.phase_results],
            blocking_issues_found=[b for pr in plan_result.phase_results for b in pr.blocking_issues],
            problems_fixed=[],
            scoring_profile="plan",
        )

    def _generate(self, prompt: str, model: ModelInfo) -> ModelResponse:
        """Appelle le provider correspondant au modele (V15: health + rate limit instrumentation)."""
        provider = self._providers.get(model.provider)
        if not provider:
            raise ProviderError(model.provider, model.id, "Provider non disponible")

        start = time.time()
        try:
            response = provider.generate(prompt, model.id)
            latency = (time.time() - start) * 1000
            self._registry.record_usage(model.id)
            self._health_monitor.record_success(model.provider, model.id, latency)
            self._rate_limiter.record_request(model.provider, model.id, response.tokens_used)
            return response
        except ProviderError as e:
            latency = (time.time() - start) * 1000
            self._health_monitor.record_error(
                model.provider, model.id, str(e),
                is_timeout=("timeout" in str(e).lower()),
            )
            self._rate_limiter.record_error(
                model.provider, model.id,
                is_rate_limit=e.is_quota,
            )
            raise

    def _get_memory_recommendation(self, analysis: TaskAnalysis) -> Optional[str]:
        """Consulte la memoire pour recommander un modele."""
        return self._memory.get_best_model(
            category=analysis.category.value,
            difficulty=analysis.difficulty.value,
        )

    def _record_to_memory(
        self,
        analysis: TaskAnalysis,
        critique: CritiqueResult,
        plan: Optional[TaskPlan] = None,
        judge_v2_verdict=None,
    ):
        """Enregistre le resultat enrichi dans la memoire V2 (ExtendedPerformanceRecord)."""
        initial_score = critique.improvement_history[0] if critique.improvement_history else 0
        record = ExtendedPerformanceRecord(
            timestamp=time.time(),
            model_id=critique.model_id,
            provider=critique.provider,
            task_category=analysis.category.value,
            task_difficulty=analysis.difficulty.value,
            score=critique.final_score,
            duration_ms=critique.total_duration_ms,
            iterations=critique.total_iterations,
            success=critique.accepted,
            mode_used=analysis.recommended_mode.value,
            initial_score=initial_score,
            blocking_issues=critique.blocking_issues_found,
            problems_fixed=critique.problems_fixed,
            scoring_profile=critique.scoring_profile,
            confidence=critique.final_confidence,
            plan_complexity=plan.complexity.value if plan else "",
            plan_phases=len(plan.phases) if plan else 0,
            plan_execution_mode=plan.execution_mode if plan else "",
            # V2 fields
            judge_score=judge_v2_verdict.overall_score if judge_v2_verdict else 0.0,
            blocking_count=len(critique.blocking_issues_found),
        )
        self._memory.record_extended(record)

    def _build_result(
        self, critique: CritiqueResult, analysis: TaskAnalysis, mode: OrchestrationMode
    ) -> TaskResult:
        """Convertit le CritiqueResult en TaskResult standard."""
        from core.types import ValidationResult

        response = ModelResponse(
            content=critique.final_content,
            model_id=critique.model_id,
            provider=critique.provider,
            duration_ms=critique.total_duration_ms,
            is_fallback=False,
        ) if critique.final_content else None

        validation = ValidationResult(
            is_valid=critique.accepted,
            score=critique.final_score,
            errors=[p for i in critique.iterations for p in i.problems] if not critique.accepted else [],
        )

        history = []
        for it in critique.iterations:
            history.append({
                "iteration": it.iteration,
                "score": it.score,
                "confidence": it.confidence,
                "decision": it.decision,
                "model": it.model_id,
                "accepted": it.accepted,
                "blocking_executed": it.blocking_executed,
                "blocking_issues": it.blocking_issues,
                "problems": it.problems,
                "duration_ms": it.duration_ms,
                "comparison": it.comparison,
            })

        return TaskResult(
            status=TaskStatus.SUCCESS if critique.accepted else TaskStatus.FAILED,
            response=response,
            validation=validation,
            total_attempts=critique.total_iterations,
            total_duration_ms=critique.total_duration_ms,
            history=history,
            mode_used=mode,
        )

    def _get_debate_models(self, primary: ModelInfo) -> list[ModelInfo]:
        """Selectionne 2+ modeles pour un debat."""
        all_models = self._registry.get_all_models()
        models = [primary]
        for m in all_models:
            if m.id != primary.id and len(models) < 3:
                models.append(m)
        if len(models) < 2:
            models.append(primary)
        return models

    # ─── Properties (V1 + V15) ──────────────────────────────────────────────

    @property
    def metrics(self) -> MetricsCollector:
        return self._metrics

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    @property
    def config(self) -> Config:
        return self._config

    @property
    def memory(self) -> PerformanceMemory:
        return self._memory

    @property
    def supervisor(self) -> Supervisor:
        return self._supervisor

    @property
    def planner(self) -> TaskPlanner:
        return self._planner

    @property
    def judge(self) -> Judge:
        return self._judge

    @property
    def benchmark(self) -> BenchmarkEngine:
        return self._benchmark

    @property
    def collaboration(self) -> CollaborationEngine:
        return self._collaboration

    @property
    def self_improver(self) -> SelfImprover:
        return self._self_improver

    @property
    def cost_optimizer(self) -> CostOptimizer:
        return self._cost_optimizer

    @property
    def observability(self) -> ObservabilityDashboardV2:
        return self._observability

    # V16 property
    @property
    def provider_registry(self) -> ProviderRegistry:
        return self._provider_registry

    # V15 new properties
    @property
    def health_monitor(self) -> HealthMonitor:
        return self._health_monitor

    @property
    def rate_limiter(self) -> RateLimiter:
        return self._rate_limiter

    @property
    def exploration(self) -> ExplorationEngine:
        return self._exploration

    @property
    def category_ranking(self) -> CategoryRankingEngine:
        return self._category_ranking

    @property
    def model_profiles(self) -> ModelProfileRegistry:
        return self._model_profiles

    @property
    def judge_v2(self) -> JudgeV2:
        return self._judge_v2

    # ─── Public methods ──────────────────────────────────────────────────────

    def plan_task(self, prompt: str, context: str = "") -> dict:
        """Planifie une tache sans l'executer. Retourne le plan complet."""
        analysis = self._supervisor.analyze(prompt, context)
        plan = self._planner.plan(prompt, analysis)
        execution_order = self._planner.get_execution_order(plan)
        dependency_graph = self._planner.get_dependency_graph(plan)
        validation_errors = self._planner.validate_dependencies(plan)

        return {
            "task": plan.task,
            "complexity": plan.complexity.value,
            "decision": plan.decision.value,
            "execution_mode": plan.execution_mode,
            "reasoning": plan.reasoning,
            "phases": [
                {
                    "name": p.name,
                    "goal": p.goal,
                    "category": p.category,
                    "tier": p.tier,
                    "dependencies": p.dependencies,
                    "success_criteria": p.success_criteria,
                    "scoring_profile": p.scoring_profile,
                    "assignment": {
                        "model": p.assignment.model_id,
                        "role": p.assignment.role,
                        "quality_level": p.assignment.quality_level,
                    },
                }
                for p in plan.phases
            ],
            "execution_order": [
                [p.name for p in level] for level in execution_order
            ],
            "dependency_graph": dependency_graph,
            "validation_errors": validation_errors,
            "estimated_iterations": plan.estimated_total_iterations,
            "supervisor_analysis": {
                "difficulty": analysis.difficulty.value,
                "category": analysis.category.value,
                "scoring_profile": analysis.scoring_profile,
            },
        }

    def add_provider(self, name: str, provider: BaseProvider):
        """Ajoute un provider a chaud."""
        self._providers[name] = provider

    def get_available_providers(self) -> list[str]:
        return list(self._providers.keys())

    def get_stats(self) -> dict:
        stats = self._metrics.get_stats()
        stats["memory"] = self._memory.get_summary()
        return stats

    def get_ranking(self, category: str = "", difficulty: str = "") -> list:
        """Classement dynamique des modeles."""
        return self._memory.get_ranking(category, difficulty)
