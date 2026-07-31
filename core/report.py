"""Execution Report — rend visible le travail de l'orchestrateur.

Responsabilite unique: construire un rapport structure qui explique
POURQUOI chaque decision a ete prise a chaque etape du cycle.

L'utilisateur ne parle jamais directement a un modele.
Les modeles sont des executants. L'AI Manager est l'intelligence.
"""

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SupervisorReport:
    category: str = ""
    difficulty: str = ""
    execution_mode: str = ""
    scoring_profile: str = ""
    min_score: float = 0.0
    reasoning: str = ""


@dataclass
class PlannerReport:
    planning_required: bool = False
    complexity: str = ""
    num_phases: int = 0
    phases: list[str] = field(default_factory=list)
    dependency_graph: dict = field(default_factory=dict)
    execution_strategy: str = ""


@dataclass
class RouterReport:
    candidates: list[dict] = field(default_factory=list)
    chosen_model: str = ""
    chosen_provider: str = ""
    decision_method: str = ""
    reason: str = ""
    scores: list[dict] = field(default_factory=list)


@dataclass
class IterationReport:
    iteration: int = 0
    score: float = 0.0
    confidence: str = ""
    decision: str = ""
    issues: list[str] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)
    blocking_issues: list[str] = field(default_factory=list)
    duration_ms: float = 0.0


@dataclass
class JudgeReport:
    overall_score: float = 0.0
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    dimensions: dict = field(default_factory=dict)


@dataclass
class BlockingReport:
    executed: bool = True
    critical_count: int = 0
    high_count: int = 0
    issues: list[str] = field(default_factory=list)
    decision: str = ""


@dataclass
class DecisionReport:
    decision: str = ""
    confidence: str = ""
    final_score: float = 0.0
    reason: str = ""


@dataclass
class MemoryReport:
    task_stored: bool = False
    plan_recorded: bool = False
    learning: str = ""


@dataclass
class CostReport:
    model_tier: str = ""
    iterations_used: int = 0
    estimated_cost_units: float = 0.0
    duration_ms: float = 0.0


@dataclass
class ExecutionReport:
    """Rapport complet d'une execution de l'AI Manager."""
    supervisor: SupervisorReport = field(default_factory=SupervisorReport)
    planner: PlannerReport = field(default_factory=PlannerReport)
    router: RouterReport = field(default_factory=RouterReport)
    iterations: list[IterationReport] = field(default_factory=list)
    judge: JudgeReport = field(default_factory=JudgeReport)
    blocking: BlockingReport = field(default_factory=BlockingReport)
    decision: DecisionReport = field(default_factory=DecisionReport)
    memory: MemoryReport = field(default_factory=MemoryReport)
    cost: CostReport = field(default_factory=CostReport)
    total_duration_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_compact(self) -> str:
        """Resume compact (mode normal)."""
        lines = [
            "",
            "--- AI Manager Summary ---",
            "",
            f"  Complexity:  {self.planner.complexity or self.supervisor.difficulty}",
            f"  Category:    {self.supervisor.category}",
            f"  Mode:        {self.supervisor.execution_mode}",
        ]

        if self.planner.planning_required:
            lines.append(f"  Planner:     {self.planner.num_phases} phases")

        lines.append(f"  Model:       {self.router.chosen_model}")
        lines.append(f"  Iterations:  {len(self.iterations)}")

        if self.judge.overall_score > 0:
            lines.append(f"  Judge:       {self.judge.overall_score:.0f}/100")

        lines.append(f"  Decision:    {self.decision.decision}")
        lines.append(f"  Confidence:  {self.decision.confidence}")
        lines.append(f"  Score:       {self.decision.final_score:.0f}/100")
        lines.append(f"  Time:        {self.total_duration_ms/1000:.1f}s")

        if self.router.reason:
            lines.append(f"  Why model:   {self.router.reason}")

        lines.append("")
        return "\n".join(lines)

    def to_verbose(self) -> str:
        """Rapport complet detaille (mode verbose)."""
        sections = []

        # SUPERVISOR
        sections.append(self._section("SUPERVISOR", [
            f"Category: {self.supervisor.category}",
            f"Difficulty: {self.supervisor.difficulty}",
            f"Execution mode: {self.supervisor.execution_mode}",
            f"Scoring profile: {self.supervisor.scoring_profile}",
            f"Min score: {self.supervisor.min_score}",
            f"Reasoning: {self.supervisor.reasoning}",
        ]))

        # PLANNER
        planner_lines = [
            f"Planning required: {'YES' if self.planner.planning_required else 'NO'}",
            f"Complexity: {self.planner.complexity}",
        ]
        if self.planner.planning_required:
            planner_lines.append(f"Number of phases: {self.planner.num_phases}")
            planner_lines.append(f"Phases: {', '.join(self.planner.phases)}")
            planner_lines.append(f"Execution strategy: {self.planner.execution_strategy}")
            if self.planner.dependency_graph:
                planner_lines.append("Dependency graph:")
                for phase, deps in self.planner.dependency_graph.items():
                    if deps:
                        planner_lines.append(f"  {phase} <- {', '.join(deps)}")
                    else:
                        planner_lines.append(f"  {phase} (root)")
        sections.append(self._section("PLANNER", planner_lines))

        # ROUTER
        router_lines = [
            f"Decision method: {self.router.decision_method}",
            f"Chosen model: {self.router.chosen_model} ({self.router.chosen_provider})",
            f"Reason: {self.router.reason}",
        ]
        if self.router.scores:
            router_lines.append("Candidate scores:")
            for s in self.router.scores[:5]:
                router_lines.append(f"  {s['model_id']}: {s['total_score']:.1f} ({', '.join(s.get('reasons', [])[:2])})")
        sections.append(self._section("ROUTER", router_lines))

        # EXECUTION / CRITIQUE LOOP
        exec_lines = [
            f"Total iterations: {len(self.iterations)}",
            f"Total duration: {self.total_duration_ms:.0f}ms",
            "",
        ]
        for it in self.iterations:
            exec_lines.append(f"--- Iteration {it.iteration} ---")
            exec_lines.append(f"  Score: {it.score:.1f}")
            exec_lines.append(f"  Confidence: {it.confidence}")
            exec_lines.append(f"  Decision: {it.decision}")
            exec_lines.append(f"  Duration: {it.duration_ms:.0f}ms")
            if it.issues:
                exec_lines.append(f"  Issues: {'; '.join(it.issues[:3])}")
            if it.blocking_issues:
                exec_lines.append(f"  Blockers: {'; '.join(it.blocking_issues[:3])}")
            if it.corrections:
                exec_lines.append(f"  Corrections: {'; '.join(it.corrections[:2])}")
            exec_lines.append("")
        sections.append(self._section("CRITIQUE LOOP", exec_lines))

        # JUDGE
        if self.judge.overall_score > 0:
            judge_lines = [
                f"Overall score: {self.judge.overall_score:.1f}/100",
            ]
            if self.judge.dimensions:
                for dim, score in self.judge.dimensions.items():
                    judge_lines.append(f"  {dim}: {score:.0f}/100")
            if self.judge.strengths:
                judge_lines.append(f"Strengths: {'; '.join(self.judge.strengths[:3])}")
            if self.judge.weaknesses:
                judge_lines.append(f"Weaknesses: {'; '.join(self.judge.weaknesses[:3])}")
            if self.judge.suggestions:
                judge_lines.append(f"Suggestions: {'; '.join(self.judge.suggestions[:3])}")
            sections.append(self._section("JUDGE", judge_lines))

        # BLOCKING DETECTOR
        sections.append(self._section("BLOCKING DETECTOR", [
            f"Executed: {'YES' if self.blocking.executed else 'NO'}",
            f"Critical issues: {self.blocking.critical_count}",
            f"High issues: {self.blocking.high_count}",
            f"Issues: {'; '.join(self.blocking.issues) if self.blocking.issues else 'None'}",
            f"Decision: {self.blocking.decision}",
        ]))

        # DECISION ENGINE
        sections.append(self._section("DECISION ENGINE", [
            f"Decision: {self.decision.decision}",
            f"Confidence: {self.decision.confidence}",
            f"Final score: {self.decision.final_score:.1f}/100",
            f"Reason: {self.decision.reason}",
        ]))

        # MEMORY
        sections.append(self._section("MEMORY", [
            f"Task stored: {'YES' if self.memory.task_stored else 'NO'}",
            f"Plan recorded: {'YES' if self.memory.plan_recorded else 'NO'}",
            f"Learning: {self.memory.learning or 'None'}",
        ]))

        # COST
        sections.append(self._section("COST", [
            f"Model tier: {self.cost.model_tier}",
            f"Iterations: {self.cost.iterations_used}",
            f"Duration: {self.cost.duration_ms:.0f}ms",
        ]))

        return "\n".join(sections)

    def _section(self, title: str, lines: list[str]) -> str:
        header = f"\n[{title}]\n"
        body = "\n".join(f"  {line}" for line in lines)
        return header + body


class ReportBuilder:
    """Construit un ExecutionReport incrementalement pendant l'execution."""

    def __init__(self):
        self._report = ExecutionReport()
        self._start_time = time.time()

    @property
    def report(self) -> ExecutionReport:
        self._report.total_duration_ms = (time.time() - self._start_time) * 1000
        return self._report

    def set_supervisor(self, category: str, difficulty: str, mode: str,
                       profile: str, min_score: float, reasoning: str):
        self._report.supervisor = SupervisorReport(
            category=category,
            difficulty=difficulty,
            execution_mode=mode,
            scoring_profile=profile,
            min_score=min_score,
            reasoning=reasoning,
        )

    def set_planner(self, planning_required: bool, complexity: str = "",
                    phases: list[str] = None, dependency_graph: dict = None,
                    strategy: str = ""):
        self._report.planner = PlannerReport(
            planning_required=planning_required,
            complexity=complexity,
            num_phases=len(phases) if phases else 0,
            phases=phases or [],
            dependency_graph=dependency_graph or {},
            execution_strategy=strategy,
        )

    def set_router(self, chosen_model: str, provider: str, method: str,
                   reason: str, scores: list[dict] = None):
        self._report.router = RouterReport(
            chosen_model=chosen_model,
            chosen_provider=provider,
            decision_method=method,
            reason=reason,
            scores=scores or [],
        )

    def add_iteration(self, iteration: int, score: float, confidence: str,
                      decision: str, issues: list[str] = None,
                      corrections: list[str] = None, blocking: list[str] = None,
                      duration_ms: float = 0.0):
        self._report.iterations.append(IterationReport(
            iteration=iteration,
            score=score,
            confidence=confidence,
            decision=decision,
            issues=issues or [],
            corrections=corrections or [],
            blocking_issues=blocking or [],
            duration_ms=duration_ms,
        ))

    def set_judge(self, overall_score: float, strengths: list[str] = None,
                  weaknesses: list[str] = None, suggestions: list[str] = None,
                  dimensions: dict = None):
        self._report.judge = JudgeReport(
            overall_score=overall_score,
            strengths=strengths or [],
            weaknesses=weaknesses or [],
            suggestions=suggestions or [],
            dimensions=dimensions or {},
        )

    def set_blocking(self, executed: bool, critical: int, high: int,
                     issues: list[str] = None, decision: str = ""):
        self._report.blocking = BlockingReport(
            executed=executed,
            critical_count=critical,
            high_count=high,
            issues=issues or [],
            decision=decision,
        )

    def set_decision(self, decision: str, confidence: str, score: float, reason: str):
        self._report.decision = DecisionReport(
            decision=decision,
            confidence=confidence,
            final_score=score,
            reason=reason,
        )

    def set_memory(self, stored: bool, plan_recorded: bool = False, learning: str = ""):
        self._report.memory = MemoryReport(
            task_stored=stored,
            plan_recorded=plan_recorded,
            learning=learning,
        )

    def set_cost(self, tier: str, iterations: int, duration_ms: float):
        self._report.cost = CostReport(
            model_tier=tier,
            iterations_used=iterations,
            duration_ms=duration_ms,
        )
