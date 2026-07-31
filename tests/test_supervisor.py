"""Tests pour le Supervisor Agent."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.supervisor import Supervisor, TaskDifficulty, TaskCategory
from core.types import OrchestrationMode, TaskTier


@pytest.fixture
def supervisor():
    return Supervisor()


class TestSupervisorAnalysis:
    def test_detects_simple_task(self, supervisor):
        analysis = supervisor.analyze("Cree une simple utility function")
        assert analysis.difficulty == TaskDifficulty.SIMPLE

    def test_detects_complex_task(self, supervisor):
        analysis = supervisor.analyze("Design a scalable microservice architecture for real-time data")
        assert analysis.difficulty in (TaskDifficulty.COMPLEX, TaskDifficulty.CRITICAL)

    def test_detects_critical_task(self, supervisor):
        analysis = supervisor.analyze("Implemente le systeme de payment production avec encryption")
        assert analysis.difficulty == TaskDifficulty.CRITICAL

    def test_detects_frontend_category(self, supervisor):
        analysis = supervisor.analyze("Cree un component React avec Tailwind CSS")
        assert analysis.category == TaskCategory.FRONTEND

    def test_detects_security_category(self, supervisor):
        analysis = supervisor.analyze("Ajoute l'authentification JWT avec OAuth")
        assert analysis.category == TaskCategory.SECURITY

    def test_detects_testing_category(self, supervisor):
        analysis = supervisor.analyze("Ecris des tests pytest avec fixtures et mocks")
        assert analysis.category == TaskCategory.TESTING

    def test_recommends_debate_for_security(self, supervisor):
        analysis = supervisor.analyze("Implemente un systeme d'auth complet avec OAuth et session management")
        assert analysis.recommended_mode == OrchestrationMode.DEBATE

    def test_recommends_sequential_for_simple(self, supervisor):
        analysis = supervisor.analyze("Cree une simple helper function")
        assert analysis.recommended_mode == OrchestrationMode.SEQUENTIAL

    def test_sets_appropriate_tier(self, supervisor):
        simple = supervisor.analyze("Quick utility helper")
        complex_ = supervisor.analyze("Production payment system with encryption")
        assert simple.recommended_tier == TaskTier.LOW
        assert complex_.recommended_tier == TaskTier.HIGH

    def test_defines_success_criteria(self, supervisor):
        analysis = supervisor.analyze("Cree une API REST")
        assert len(analysis.success_criteria) >= 2
        assert "Code syntaxiquement correct" in analysis.success_criteria

    def test_min_score_scales_with_difficulty(self, supervisor):
        simple = supervisor.analyze("Simple helper")
        critical = supervisor.analyze("Production security auth payment")
        assert critical.min_score > simple.min_score


class TestSupervisorIteration:
    def test_accepts_high_score(self, supervisor):
        feedback = supervisor.evaluate_iteration(
            iteration=1, score=90, max_iterations=3,
            min_score=75, problems=[], previous_scores=[],
        )
        assert not feedback.should_retry
        assert "acceptee" in feedback.specific_instructions.lower()

    def test_retries_low_score(self, supervisor):
        feedback = supervisor.evaluate_iteration(
            iteration=1, score=50, max_iterations=3,
            min_score=75, problems=["Manque gestion erreurs"],
            previous_scores=[],
        )
        assert feedback.should_retry
        assert len(feedback.improvements_needed) > 0

    def test_stops_at_max_iterations(self, supervisor):
        feedback = supervisor.evaluate_iteration(
            iteration=3, score=60, max_iterations=3,
            min_score=75, problems=["Issues"],
            previous_scores=[55, 58],
        )
        assert not feedback.should_retry

    def test_detects_stagnation(self, supervisor):
        feedback = supervisor.evaluate_iteration(
            iteration=3, score=62, max_iterations=5,
            min_score=75, problems=["Issues"],
            previous_scores=[60, 61],
        )
        assert not feedback.should_retry
        assert "stagnation" in feedback.specific_instructions.lower()

    def test_generates_correction_instructions(self, supervisor):
        feedback = supervisor.evaluate_iteration(
            iteration=1, score=40, max_iterations=4,
            min_score=80, problems=["Pas de validation", "Manque tests"],
            previous_scores=[],
        )
        assert feedback.should_retry
        assert "CORRECTIONS" in feedback.specific_instructions
