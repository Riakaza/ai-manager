"""Tests V4.3 pour le Task Planner — complexite, phases, dependances, assignations."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.planner import TaskPlanner, Complexity, PlanDecision, Phase, PhaseAssignment
from core.supervisor import Supervisor


@pytest.fixture
def planner():
    return TaskPlanner()


@pytest.fixture
def supervisor():
    return Supervisor()


class TestComplexityDetection:
    """Tache simple → pas de plan. Tache complexe → plan."""

    def test_simple_function_is_simple(self, planner, supervisor):
        task = "Cree une fonction Python pour valider un email"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert plan.complexity == Complexity.SIMPLE
        assert plan.decision == PlanDecision.DIRECT

    def test_simple_fix_is_simple(self, planner, supervisor):
        task = "Corrige ce bug dans la fonction parse"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert plan.complexity == Complexity.SIMPLE
        assert plan.decision == PlanDecision.DIRECT

    def test_short_question_is_simple(self, planner, supervisor):
        task = "Explique la difference entre let et const"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert plan.complexity == Complexity.SIMPLE
        assert plan.decision == PlanDecision.DIRECT

    def test_crud_api_is_medium(self, planner, supervisor):
        task = "Cree une API CRUD pour gerer les utilisateurs"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert plan.complexity == Complexity.MEDIUM
        assert plan.decision == PlanDecision.PLAN

    def test_module_is_medium(self, planner, supervisor):
        task = "Cree un module middleware d'authentification"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert plan.complexity == Complexity.MEDIUM

    def test_saas_is_high(self, planner, supervisor):
        task = "Cree un SaaS complet pour gerer les temoignages clients"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert plan.complexity == Complexity.HIGH
        assert plan.decision == PlanDecision.PLAN

    def test_clone_app_is_high(self, planner, supervisor):
        task = "Cree un concurrent de Testimonial.io avec frontend et backend"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert plan.complexity == Complexity.HIGH

    def test_full_stack_is_high(self, planner, supervisor):
        task = "Cree une application complete avec authentification, paiement et dashboard"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert plan.complexity == Complexity.HIGH

    def test_marketplace_is_high(self, planner, supervisor):
        task = "Cree une marketplace pour freelances"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert plan.complexity == Complexity.HIGH

    def test_payment_keyword_is_high(self, planner, supervisor):
        task = "Cree un systeme de paiement avec Stripe et subscriptions"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert plan.complexity == Complexity.HIGH


class TestPlanCreation:
    """Verification que les plans sont correctement construits."""

    def test_simple_has_no_phases(self, planner, supervisor):
        task = "Cree une fonction helper"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert len(plan.phases) == 0
        assert plan.execution_mode == "direct"

    def test_api_plan_has_phases(self, planner, supervisor):
        task = "Cree une API REST complete avec authentification"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert len(plan.phases) >= 3
        phase_names = [p.name for p in plan.phases]
        assert "Endpoints" in phase_names or "Backend API" in phase_names

    def test_saas_plan_has_many_phases(self, planner, supervisor):
        task = "Cree un SaaS de gestion de projets"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        assert len(plan.phases) >= 5

    def test_saas_has_deployment_phase(self, planner, supervisor):
        task = "Cree un SaaS complet avec deploiement"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        phase_names = [p.name for p in plan.phases]
        assert "Deployment" in phase_names

    def test_phases_have_goals(self, planner, supervisor):
        task = "Cree une API CRUD pour les produits"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        for phase in plan.phases:
            assert phase.goal != ""
            assert phase.name != ""

    def test_phases_have_success_criteria(self, planner, supervisor):
        task = "Cree un SaaS"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        for phase in plan.phases:
            assert len(phase.success_criteria) >= 1

    def test_phases_have_scoring_profiles(self, planner, supervisor):
        task = "Cree une API avec authentification"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        for phase in plan.phases:
            assert phase.scoring_profile != ""

    def test_phases_have_assignments(self, planner, supervisor):
        task = "Cree un SaaS complet"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        for phase in plan.phases:
            assert phase.assignment is not None
            assert phase.assignment.role != ""
            assert phase.assignment.quality_level in ("standard", "high")


class TestDependencies:
    """Les dependances doivent refleter l'ordre logique."""

    def test_backend_depends_on_database(self, planner, supervisor):
        task = "Cree un SaaS complet avec base de donnees"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)

        phases_dict = {p.name: p for p in plan.phases}
        if "Backend API" in phases_dict and "Database" in phases_dict:
            assert "Database" in phases_dict["Backend API"].dependencies

    def test_frontend_depends_on_backend(self, planner, supervisor):
        task = "Cree un SaaS complet avec frontend et backend"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)

        phases_dict = {p.name: p for p in plan.phases}
        if "Frontend" in phases_dict and "Backend API" in phases_dict:
            assert "Backend API" in phases_dict["Frontend"].dependencies

    def test_auth_depends_on_api(self, planner, supervisor):
        task = "Cree un SaaS avec authentification"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)

        phases_dict = {p.name: p for p in plan.phases}
        if "Authentication" in phases_dict:
            assert len(phases_dict["Authentication"].dependencies) > 0

    def test_first_phase_has_no_dependencies(self, planner, supervisor):
        task = "Cree une API REST"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        if plan.phases:
            first = plan.phases[0]
            assert len(first.dependencies) == 0

    def test_no_unknown_dependencies(self, planner, supervisor):
        task = "Cree un SaaS complet avec paiement"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        errors = planner.validate_dependencies(plan)
        assert errors == []

    def test_dependency_graph(self, planner, supervisor):
        task = "Cree un SaaS avec backend et frontend"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        graph = planner.get_dependency_graph(plan)
        assert isinstance(graph, dict)
        if plan.phases:
            assert plan.phases[0].name in graph


class TestExecutionOrder:
    """L'ordre d'execution doit respecter le graphe de dependances."""

    def test_respects_dependencies(self, planner, supervisor):
        task = "Cree un SaaS complet"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)

        order = planner.get_execution_order(plan)
        assert len(order) >= 1

        for phase in order[0]:
            assert len(phase.dependencies) == 0

    def test_dependent_phases_after_their_deps(self, planner, supervisor):
        task = "Cree un SaaS complet avec base de donnees"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)

        order = planner.get_execution_order(plan)
        completed_at_level = {}
        for level_idx, level in enumerate(order):
            for phase in level:
                completed_at_level[phase.name] = level_idx

        for phase in plan.phases:
            for dep in phase.dependencies:
                if dep in completed_at_level and phase.name in completed_at_level:
                    assert completed_at_level[dep] < completed_at_level[phase.name], \
                        f"{phase.name} should come after {dep}"

    def test_parallel_phases_in_same_level(self, planner, supervisor):
        task = "Cree un SaaS avec frontend backend et tests"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)

        order = planner.get_execution_order(plan)
        total_phases_in_order = sum(len(level) for level in order)
        assert total_phases_in_order == len(plan.phases)

    def test_empty_plan_returns_empty_order(self, planner, supervisor):
        task = "Simple function"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        order = planner.get_execution_order(plan)
        assert order == []


class TestAssignments:
    """Chaque phase doit avoir un role et un niveau de qualite."""

    def test_security_phases_have_security_role(self, planner, supervisor):
        task = "Cree un SaaS avec authentification"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)

        for phase in plan.phases:
            if phase.category == "security":
                assert phase.assignment.role == "security"
                assert phase.assignment.quality_level == "high"

    def test_architecture_phase_is_architect(self, planner, supervisor):
        task = "Cree un SaaS complet"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)

        arch_phases = [p for p in plan.phases if p.name == "Architecture"]
        if arch_phases:
            assert arch_phases[0].assignment.role == "architect"

    def test_test_phases_have_tester_role(self, planner, supervisor):
        task = "Cree un SaaS avec tests"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)

        test_phases = [p for p in plan.phases if p.category == "testing"]
        for phase in test_phases:
            assert phase.assignment.role == "tester"


class TestDynamicPlan:
    """Quand aucun template ne correspond, le plan dynamique fonctionne."""

    def test_dynamic_plan_has_structure(self, planner, supervisor):
        task = "Cree un pipeline de traitement de donnees avec validation et retry"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        if plan.decision == PlanDecision.PLAN:
            phase_names = [p.name for p in plan.phases]
            assert "Structure" in phase_names
            assert "Implementation" in phase_names

    def test_high_complexity_dynamic_has_security(self, planner, supervisor):
        task = "Cree un systeme complet de gestion multi-tenant avec encryption"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        if plan.complexity == Complexity.HIGH:
            phase_names = [p.name for p in plan.phases]
            assert "Security & Validation" in phase_names or any("security" in p.category for p in plan.phases)


class TestPlannerIntegration:
    """Integration avec l'orchestrateur."""

    def test_plan_task_method(self):
        from unittest.mock import patch
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            from core.config import Config
            from core.orchestrator import Orchestrator
            config = Config()
            orch = Orchestrator(config)

            result = orch.plan_task("Cree un SaaS de temoignages")
            assert result["complexity"] == "high"
            assert result["decision"] == "plan"
            assert len(result["phases"]) >= 4
            assert len(result["execution_order"]) >= 2
            assert "dependency_graph" in result
            assert "validation_errors" in result
            assert result["validation_errors"] == []

    def test_plan_task_has_assignments(self):
        from unittest.mock import patch
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            from core.config import Config
            from core.orchestrator import Orchestrator
            config = Config()
            orch = Orchestrator(config)

            result = orch.plan_task("Cree un SaaS complet")
            for phase in result["phases"]:
                assert "assignment" in phase
                assert "role" in phase["assignment"]
                assert "quality_level" in phase["assignment"]

    def test_plan_simple_returns_direct(self):
        from unittest.mock import patch
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            from core.config import Config
            from core.orchestrator import Orchestrator
            config = Config()
            orch = Orchestrator(config)

            result = orch.plan_task("Cree une fonction de tri")
            assert result["decision"] == "direct"
            assert len(result["phases"]) == 0

    def test_plan_includes_supervisor_analysis(self):
        from unittest.mock import patch
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            from core.config import Config
            from core.orchestrator import Orchestrator
            config = Config()
            orch = Orchestrator(config)

            result = orch.plan_task("Cree un concurrent de Testimonial.io")
            assert "supervisor_analysis" in result
            assert "difficulty" in result["supervisor_analysis"]
            assert "category" in result["supervisor_analysis"]


class TestDependencyValidation:
    """Le planner doit detecter les problemes de dependances."""

    def test_valid_plan_has_no_errors(self, planner, supervisor):
        task = "Cree un SaaS complet"
        analysis = supervisor.analyze(task)
        plan = planner.plan(task, analysis)
        errors = planner.validate_dependencies(plan)
        assert errors == []

    def test_self_dependency_detected(self, planner):
        plan = type('Plan', (), {'phases': [
            Phase("A", "goal", dependencies=["A"]),
        ]})()
        errors = planner.validate_dependencies(plan)
        assert any("depends on itself" in e for e in errors)

    def test_unknown_dependency_detected(self, planner):
        plan = type('Plan', (), {'phases': [
            Phase("A", "goal", dependencies=["NonExistent"]),
        ]})()
        errors = planner.validate_dependencies(plan)
        assert any("unknown phase" in e for e in errors)

    def test_circular_dependency_detected(self, planner):
        plan = type('Plan', (), {'phases': [
            Phase("A", "goal", dependencies=["B"]),
            Phase("B", "goal", dependencies=["A"]),
        ]})()
        errors = planner.validate_dependencies(plan)
        assert any("Circular" in e for e in errors)
