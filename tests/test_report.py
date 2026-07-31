"""Tests pour le Report Builder — rapports d'execution."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.report import (
    ReportBuilder, ExecutionReport,
    SupervisorReport, PlannerReport, RouterReport,
    JudgeReport, DecisionReport,
)


@pytest.fixture
def builder():
    return ReportBuilder()


def build_full_report():
    rb = ReportBuilder()
    rb.set_supervisor(
        category="backend", difficulty="complex",
        mode="debate", profile="backend_production",
        min_score=80, reasoning="Tache backend complexe.",
    )
    rb.set_planner(
        planning_required=True, complexity="high",
        phases=["Architecture", "Backend", "Tests"],
        dependency_graph={"Architecture": [], "Backend": ["Architecture"], "Tests": ["Backend"]},
        strategy="sequential",
    )
    rb.set_router(
        chosen_model="gemini-3.5-flash", provider="gemini",
        method="adaptive_scoring", reason="bon historique; expertise elevee",
        scores=[
            {"model_id": "gemini-3.5-flash", "total_score": 82.5, "reasons": ["bon historique"]},
            {"model_id": "gemini-3-flash", "total_score": 65.0, "reasons": ["score equilibre"]},
        ],
    )
    rb.add_iteration(
        iteration=1, score=65, confidence="medium",
        decision="reject_correct", issues=["Score bas"],
        corrections=["Ameliorer architecture"], blocking=[],
        duration_ms=3500,
    )
    rb.add_iteration(
        iteration=2, score=85, confidence="high",
        decision="accept", issues=[], corrections=[],
        blocking=[], duration_ms=3200,
    )
    rb.set_judge(
        overall_score=88, strengths=["Code structure", "Gestion erreurs"],
        weaknesses=[], suggestions=["Ajouter type hints"],
        dimensions={"alignment": 90, "completeness": 85, "quality": 88, "safety": 95, "robustness": 80},
    )
    rb.set_blocking(executed=True, critical=0, high=0, issues=[], decision="PASS")
    rb.set_decision(
        decision="ACCEPT", confidence="high", score=85, reason="Score suffisant, aucun blocker"
    )
    rb.set_memory(stored=True, plan_recorded=True, learning="Score 85 pour backend/complex")
    rb.set_cost(tier="high", iterations=2, duration_ms=6700)
    return rb.report


class TestReportBuilder:
    def test_builds_report(self, builder):
        builder.set_supervisor("api", "moderate", "sequential", "default", 75, "Test")
        report = builder.report
        assert isinstance(report, ExecutionReport)
        assert report.supervisor.category == "api"

    def test_all_sections(self):
        report = build_full_report()
        assert report.supervisor.category == "backend"
        assert report.planner.planning_required is True
        assert report.planner.num_phases == 3
        assert report.router.chosen_model == "gemini-3.5-flash"
        assert len(report.iterations) == 2
        assert report.judge.overall_score == 88
        assert report.blocking.critical_count == 0
        assert report.decision.decision == "ACCEPT"
        assert report.memory.task_stored is True
        assert report.cost.iterations_used == 2


class TestCompactReport:
    def test_compact_format(self):
        report = build_full_report()
        compact = report.to_compact()
        assert "AI Manager Summary" in compact
        assert "high" in compact.lower()
        assert "gemini-3.5-flash" in compact
        assert "ACCEPT" in compact
        assert "85" in compact

    def test_compact_is_short(self):
        report = build_full_report()
        compact = report.to_compact()
        lines = [l for l in compact.split("\n") if l.strip()]
        assert len(lines) <= 15

    def test_compact_shows_model_reason(self):
        report = build_full_report()
        compact = report.to_compact()
        assert "bon historique" in compact


class TestVerboseReport:
    def test_verbose_has_all_sections(self):
        report = build_full_report()
        verbose = report.to_verbose()
        assert "[SUPERVISOR]" in verbose
        assert "[PLANNER]" in verbose
        assert "[ROUTER]" in verbose
        assert "[CRITIQUE LOOP]" in verbose
        assert "[JUDGE]" in verbose
        assert "[BLOCKING DETECTOR]" in verbose
        assert "[DECISION ENGINE]" in verbose
        assert "[MEMORY]" in verbose
        assert "[COST]" in verbose

    def test_verbose_shows_iterations(self):
        report = build_full_report()
        verbose = report.to_verbose()
        assert "Iteration 1" in verbose
        assert "Iteration 2" in verbose
        assert "reject_correct" in verbose
        assert "accept" in verbose

    def test_verbose_shows_router_scores(self):
        report = build_full_report()
        verbose = report.to_verbose()
        assert "gemini-3.5-flash" in verbose
        assert "82.5" in verbose

    def test_verbose_shows_judge_dimensions(self):
        report = build_full_report()
        verbose = report.to_verbose()
        assert "alignment" in verbose
        assert "safety" in verbose

    def test_verbose_shows_dependency_graph(self):
        report = build_full_report()
        verbose = report.to_verbose()
        assert "Architecture (root)" in verbose
        assert "Backend <- Architecture" in verbose

    def test_verbose_shows_decision_reason(self):
        report = build_full_report()
        verbose = report.to_verbose()
        assert "Score suffisant" in verbose


class TestSimpleTaskReport:
    def test_simple_task_compact(self, builder):
        builder.set_supervisor("general", "simple", "sequential", "default", 70, "Simple")
        builder.set_planner(planning_required=False, complexity="simple")
        builder.set_router("gemini-3.1-flash-lite", "gemini", "keyword_rule", "Regle simple")
        builder.add_iteration(1, 78, "medium", "accept", duration_ms=1200)
        builder.set_decision("ACCEPT", "medium", 78, "Score suffisant")
        builder.set_memory(stored=True)
        builder.set_cost(tier="low", iterations=1, duration_ms=1200)

        compact = builder.report.to_compact()
        assert "simple" in compact.lower()
        assert "ACCEPT" in compact
        assert "1" in compact  # 1 iteration
