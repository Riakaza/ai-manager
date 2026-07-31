"""Task Planner V4.3 — decompose les missions complexes en plans executables."""

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from core.supervisor import TaskAnalysis, TaskDifficulty, TaskCategory

logger = logging.getLogger("orchestrator.planner")


class Complexity(Enum):
    SIMPLE = "simple"
    MEDIUM = "medium"
    HIGH = "high"


class PlanDecision(Enum):
    DIRECT = "direct"
    PLAN = "plan"


@dataclass
class PhaseAssignment:
    """Attribution d'un modele/role a une phase (preparation multi-modeles)."""
    model_id: Optional[str] = None
    role: str = "generator"
    quality_level: str = "standard"


@dataclass
class Phase:
    name: str
    goal: str
    dependencies: list[str] = field(default_factory=list)
    category: str = "general"
    tier: str = "medium"
    success_criteria: list[str] = field(default_factory=list)
    scoring_profile: str = "default"
    assignment: PhaseAssignment = field(default_factory=PhaseAssignment)


@dataclass
class TaskPlan:
    task: str
    complexity: Complexity
    decision: PlanDecision
    phases: list[Phase] = field(default_factory=list)
    execution_mode: str = "sequential"
    estimated_total_iterations: int = 1
    reasoning: str = ""


class TaskPlanner:
    """Analyse une tache et decide si elle necessite un plan ou une generation directe.

    Couche AVANT la generation: determine complexite, categorie, decoupage,
    dependances, ordre d'execution et criteres de reussite.
    """

    COMPLEXITY_SIGNALS_HIGH = [
        "saas", "application complete", "full stack", "complet",
        "concurrent", "clone", "plateforme", "marketplace",
        "e-commerce", "dashboard complet", "systeme complet",
        "microservice", "multi-tenant", "paiement", "payment",
        "stripe", "subscription",
    ]

    COMPLEXITY_SIGNALS_MEDIUM = [
        "api", "crud", "composant", "module", "service",
        "middleware", "pipeline", "workflow", "integration",
        "migration", "refactor majeur", "script complet",
    ]

    PHASE_TEMPLATES = {
        "saas": [
            Phase("Architecture", "Definir la structure technique et les choix technologiques",
                  category="architecture", tier="high", scoring_profile="architecture_saas",
                  success_criteria=["Structure claire", "Choix justifies", "Extensible"],
                  assignment=PhaseAssignment(role="architect", quality_level="high")),
            Phase("Database", "Definir les modeles de donnees et le schema",
                  dependencies=["Architecture"], category="database", tier="medium",
                  scoring_profile="backend_production",
                  success_criteria=["Schema coherent", "Relations correctes", "Migrations prevues"],
                  assignment=PhaseAssignment(role="backend", quality_level="standard")),
            Phase("Backend API", "Implementer les endpoints et la logique metier",
                  dependencies=["Database"], category="api", tier="high",
                  scoring_profile="api_design",
                  success_criteria=["Endpoints RESTful", "Validation inputs", "Gestion erreurs"],
                  assignment=PhaseAssignment(role="backend", quality_level="high")),
            Phase("Authentication", "Implementer le systeme d'authentification",
                  dependencies=["Backend API"], category="security", tier="high",
                  scoring_profile="security_critical",
                  success_criteria=["Auth securisee", "Pas de secrets hardcodes", "Session management"],
                  assignment=PhaseAssignment(role="security", quality_level="high")),
            Phase("Frontend", "Creer l'interface utilisateur",
                  dependencies=["Backend API"], category="frontend", tier="medium",
                  scoring_profile="frontend",
                  success_criteria=["Composants fonctionnels", "Responsive", "UX coherente"],
                  assignment=PhaseAssignment(role="frontend", quality_level="standard")),
            Phase("Payment", "Integrer le systeme de paiement",
                  dependencies=["Backend API", "Authentication"],
                  category="backend", tier="high", scoring_profile="security_critical",
                  success_criteria=["Paiement securise", "Webhooks geres", "Gestion erreurs"],
                  assignment=PhaseAssignment(role="backend", quality_level="high")),
            Phase("Tests", "Ecrire les tests unitaires et d'integration",
                  dependencies=["Backend API", "Authentication", "Payment"],
                  category="testing", tier="medium", scoring_profile="testing",
                  success_criteria=["Cas normaux couverts", "Cas limites", "Assertions claires"],
                  assignment=PhaseAssignment(role="tester", quality_level="standard")),
            Phase("Deployment", "Configurer le deploiement et la CI/CD",
                  dependencies=["Tests"], category="devops", tier="medium",
                  scoring_profile="default",
                  success_criteria=["Config deployable", "Variables env documentees", "Pipeline CI"],
                  assignment=PhaseAssignment(role="devops", quality_level="standard")),
        ],
        "api": [
            Phase("Schema", "Definir les modeles et la structure des donnees",
                  category="database", tier="medium", scoring_profile="backend_production",
                  success_criteria=["Modeles coherents", "Types corrects"],
                  assignment=PhaseAssignment(role="backend", quality_level="standard")),
            Phase("Endpoints", "Implementer les routes et controllers",
                  dependencies=["Schema"], category="api", tier="high",
                  scoring_profile="api_design",
                  success_criteria=["CRUD complet", "Validation", "Codes HTTP corrects"],
                  assignment=PhaseAssignment(role="backend", quality_level="high")),
            Phase("Security", "Ajouter authentification et autorisation",
                  dependencies=["Endpoints"], category="security", tier="high",
                  scoring_profile="security_critical",
                  success_criteria=["Auth implementee", "Pas de failles", "Inputs valides"],
                  assignment=PhaseAssignment(role="security", quality_level="high")),
            Phase("Tests", "Tests unitaires et d'integration",
                  dependencies=["Endpoints"], category="testing", tier="medium",
                  scoring_profile="testing",
                  success_criteria=["Endpoints testes", "Cas d'erreur couverts"],
                  assignment=PhaseAssignment(role="tester", quality_level="standard")),
        ],
        "frontend": [
            Phase("Structure", "Definir la structure des composants et le routing",
                  category="architecture", tier="medium", scoring_profile="frontend",
                  success_criteria=["Arbre de composants clair", "Routing defini"],
                  assignment=PhaseAssignment(role="frontend", quality_level="standard")),
            Phase("Components", "Implementer les composants UI",
                  dependencies=["Structure"], category="frontend", tier="medium",
                  scoring_profile="frontend",
                  success_criteria=["Composants fonctionnels", "Props typees", "Responsive"],
                  assignment=PhaseAssignment(role="frontend", quality_level="standard")),
            Phase("State & Logic", "Gerer l'etat et la logique metier frontend",
                  dependencies=["Components"], category="frontend", tier="medium",
                  scoring_profile="frontend",
                  success_criteria=["State coherent", "Erreurs gerees", "Loading states"],
                  assignment=PhaseAssignment(role="frontend", quality_level="standard")),
        ],
        "refactor": [
            Phase("Analysis", "Analyser le code existant et identifier les problemes",
                  category="architecture", tier="medium", scoring_profile="default",
                  success_criteria=["Problemes identifies", "Plan clair"],
                  assignment=PhaseAssignment(role="architect", quality_level="standard")),
            Phase("Implementation", "Appliquer le refactoring",
                  dependencies=["Analysis"], category="refactoring", tier="medium",
                  scoring_profile="default",
                  success_criteria=["Code ameliore", "Meme comportement", "Plus maintenable"],
                  assignment=PhaseAssignment(role="generator", quality_level="standard")),
            Phase("Verification", "Verifier que rien n'est casse",
                  dependencies=["Implementation"], category="testing", tier="medium",
                  scoring_profile="testing",
                  success_criteria=["Tests passent", "Pas de regression"],
                  assignment=PhaseAssignment(role="tester", quality_level="standard")),
        ],
    }

    def plan(self, task: str, analysis: TaskAnalysis) -> TaskPlan:
        """Analyse la tache et decide du plan d'execution."""
        complexity = self._assess_complexity(task, analysis)
        decision = self._decide(complexity)

        if decision == PlanDecision.DIRECT:
            logger.info(
                "\n[PLANNER]\n"
                "  Task: %s\n"
                "  Complexity: %s\n"
                "  Decision: DIRECT_GENERATION\n"
                "  Phases: 0\n"
                "  Execution mode: direct",
                task[:80], complexity.value.upper(),
            )
            return TaskPlan(
                task=task,
                complexity=complexity,
                decision=decision,
                phases=[],
                execution_mode="direct",
                estimated_total_iterations=analysis.estimated_iterations,
                reasoning=f"Tache {complexity.value}, generation directe sans plan.",
            )

        phases = self._create_phases(task, analysis, complexity)
        exec_mode = self._choose_execution_mode(phases, analysis)
        total_iter = sum(2 for _ in phases)

        logger.info(
            "\n[PLANNER]\n"
            "  Task: %s\n"
            "  Complexity: %s\n"
            "  Decision: CREATE_PLAN\n"
            "  Phases: %d\n"
            "  Execution mode: %s\n"
            "  Dependencies: %s",
            task[:80], complexity.value.upper(),
            len(phases), exec_mode.upper(),
            self._summarize_dependencies(phases),
        )

        return TaskPlan(
            task=task,
            complexity=complexity,
            decision=decision,
            phases=phases,
            execution_mode=exec_mode,
            estimated_total_iterations=total_iter,
            reasoning=f"Tache {complexity.value}, plan avec {len(phases)} phases en mode {exec_mode}.",
        )

    def _assess_complexity(self, task: str, analysis: TaskAnalysis) -> Complexity:
        """Determine la complexite reelle de la tache."""
        task_lower = task.lower()

        if any(s in task_lower for s in self.COMPLEXITY_SIGNALS_HIGH):
            return Complexity.HIGH

        if analysis.difficulty in (TaskDifficulty.COMPLEX, TaskDifficulty.CRITICAL):
            if len(task) > 200 or self._count_requirements(task) >= 4:
                return Complexity.HIGH

        if any(s in task_lower for s in self.COMPLEXITY_SIGNALS_MEDIUM):
            return Complexity.MEDIUM

        if analysis.difficulty == TaskDifficulty.MODERATE:
            if self._count_requirements(task) >= 3:
                return Complexity.MEDIUM

        return Complexity.SIMPLE

    def _decide(self, complexity: Complexity) -> PlanDecision:
        """Decide si on genere directement ou si on planifie."""
        if complexity == Complexity.SIMPLE:
            return PlanDecision.DIRECT
        return PlanDecision.PLAN

    def _create_phases(self, task: str, analysis: TaskAnalysis, complexity: Complexity) -> list[Phase]:
        """Cree les phases du plan."""
        task_lower = task.lower()

        template_key = self._match_template(task_lower, analysis)
        if template_key:
            base_phases = self.PHASE_TEMPLATES[template_key]
            return self._adapt_phases(base_phases, task, complexity)

        return self._build_dynamic_phases(task, analysis, complexity)

    def _match_template(self, task_lower: str, analysis: TaskAnalysis) -> Optional[str]:
        """Trouve le template de plan le plus adapte."""
        if any(w in task_lower for w in ["saas", "application", "plateforme", "complet", "concurrent", "clone"]):
            return "saas"
        if any(w in task_lower for w in ["api", "endpoint", "rest", "crud"]):
            return "api"
        if any(w in task_lower for w in ["frontend", "interface", "ui", "composant", "react", "vue"]):
            return "frontend"
        if any(w in task_lower for w in ["refactor", "reorganis", "restructur"]):
            return "refactor"
        return None

    def _adapt_phases(self, base_phases: list[Phase], task: str, complexity: Complexity) -> list[Phase]:
        """Adapte un template de phases au contexte specifique."""
        task_lower = task.lower()
        phases = []

        for phase in base_phases:
            if complexity == Complexity.MEDIUM:
                skip_unless_mentioned = ["Frontend", "Tests", "Payment", "Deployment"]
                if phase.name in skip_unless_mentioned:
                    name_lower = phase.name.lower()
                    if name_lower not in task_lower and "test" not in task_lower and "paiement" not in task_lower:
                        continue

            phases.append(Phase(
                name=phase.name,
                goal=phase.goal,
                dependencies=[d for d in phase.dependencies if any(p.name == d for p in base_phases if p in phases or p == phase or d in [pp.name for pp in phases])],
                category=phase.category,
                tier=phase.tier,
                success_criteria=list(phase.success_criteria),
                scoring_profile=phase.scoring_profile,
                assignment=PhaseAssignment(
                    model_id=phase.assignment.model_id,
                    role=phase.assignment.role,
                    quality_level=phase.assignment.quality_level,
                ),
            ))

        # Fix dependencies: only keep deps that exist in final phase list
        phase_names = {p.name for p in phases}
        for phase in phases:
            phase.dependencies = [d for d in phase.dependencies if d in phase_names]

        return phases

    def _build_dynamic_phases(self, task: str, analysis: TaskAnalysis, complexity: Complexity) -> list[Phase]:
        """Construit des phases dynamiquement quand aucun template ne correspond."""
        phases = []

        phases.append(Phase(
            name="Structure",
            goal=f"Definir la structure pour: {task[:80]}",
            category=analysis.category.value,
            tier="medium",
            scoring_profile=analysis.scoring_profile,
            success_criteria=["Structure claire", "Approche definie"],
            assignment=PhaseAssignment(role="architect", quality_level="standard"),
        ))

        phases.append(Phase(
            name="Implementation",
            goal="Implementer la logique principale",
            dependencies=["Structure"],
            category=analysis.category.value,
            tier="high",
            scoring_profile=analysis.scoring_profile,
            success_criteria=["Code fonctionnel", "Logique correcte"],
            assignment=PhaseAssignment(role="generator", quality_level="high"),
        ))

        if complexity == Complexity.HIGH:
            phases.append(Phase(
                name="Security & Validation",
                goal="Ajouter la securite et la validation",
                dependencies=["Implementation"],
                category="security",
                tier="high",
                scoring_profile="security_critical",
                success_criteria=["Inputs valides", "Pas de failles", "Erreurs gerees"],
                assignment=PhaseAssignment(role="security", quality_level="high"),
            ))

        if complexity == Complexity.HIGH or "test" in task.lower():
            phases.append(Phase(
                name="Tests",
                goal="Ajouter les tests",
                dependencies=["Implementation"],
                category="testing",
                tier="medium",
                scoring_profile="testing",
                success_criteria=["Cas couverts", "Assertions presentes"],
                assignment=PhaseAssignment(role="tester", quality_level="standard"),
            ))

        return phases

    def _choose_execution_mode(self, phases: list[Phase], analysis: TaskAnalysis) -> str:
        """Choisit le mode d'execution selon les dependances."""
        independent_count = sum(1 for p in phases if not p.dependencies)
        if independent_count >= 2 and len(phases) >= 3:
            return "specialization"
        return "sequential"

    def _count_requirements(self, task: str) -> int:
        """Compte le nombre d'exigences distinctes dans la tache."""
        indicators = [
            r"\bavec\b", r"\bet\b", r"\bplus\b", r"\baujourd",
            r"\n[-*]", r"\d+\.", r"\baussi\b", r"\bincluant\b",
        ]
        count = 0
        for pattern in indicators:
            count += len(re.findall(pattern, task, re.IGNORECASE))
        return min(count, 10)

    def _summarize_dependencies(self, phases: list[Phase]) -> str:
        """Resume les dependances pour le log."""
        deps = []
        for p in phases:
            if p.dependencies:
                deps.append(f"{p.name} <- {', '.join(p.dependencies)}")
        return " | ".join(deps) if deps else "none"

    def get_execution_order(self, plan: TaskPlan) -> list[list[Phase]]:
        """Retourne les phases groupees par niveau d'execution (parallelisables)."""
        if not plan.phases:
            return []

        completed = set()
        order = []

        remaining = list(plan.phases)
        while remaining:
            ready = [
                p for p in remaining
                if all(dep in completed for dep in p.dependencies)
            ]
            if not ready:
                order.append(remaining)
                break
            order.append(ready)
            for p in ready:
                completed.add(p.name)
                remaining.remove(p)

        return order

    def get_dependency_graph(self, plan: TaskPlan) -> dict[str, list[str]]:
        """Retourne le graphe de dependances sous forme de dict."""
        graph = {}
        for phase in plan.phases:
            graph[phase.name] = list(phase.dependencies)
        return graph

    def validate_dependencies(self, plan: TaskPlan) -> list[str]:
        """Verifie la coherence des dependances. Retourne les erreurs."""
        errors = []
        phase_names = {p.name for p in plan.phases}

        for phase in plan.phases:
            for dep in phase.dependencies:
                if dep not in phase_names:
                    errors.append(f"Phase '{phase.name}' depends on unknown phase '{dep}'")

            if phase.name in phase.dependencies:
                errors.append(f"Phase '{phase.name}' depends on itself")

        # Detect cycles
        visited = set()
        path = set()

        def has_cycle(name: str) -> bool:
            if name in path:
                return True
            if name in visited:
                return False
            visited.add(name)
            path.add(name)
            phase = next((p for p in plan.phases if p.name == name), None)
            if phase:
                for dep in phase.dependencies:
                    if has_cycle(dep):
                        return True
            path.discard(name)
            return False

        for phase in plan.phases:
            if has_cycle(phase.name):
                errors.append(f"Circular dependency detected involving '{phase.name}'")
                break

        return errors
