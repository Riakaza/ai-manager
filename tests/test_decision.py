"""Tests pour le Decision Engine."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.decision import DecisionEngine, Decision, Confidence
from core.scorer import ScoreResult, CriterionScore
from core.blocking import BlockingAnalysis, BlockingIssue, Severity


@pytest.fixture
def engine():
    return DecisionEngine()


def make_score(total: float, passed: bool = True) -> ScoreResult:
    return ScoreResult(
        total=total,
        criteria=[CriterionScore("correctness", total, 0.3)],
        passed=passed,
        reasons=[] if passed else ["Score bas"],
        suggestions=[],
    )


def make_blocking(critical=0, high=0, issues=None) -> BlockingAnalysis:
    issue_list = issues or []
    if critical > 0 and not issues:
        issue_list = [BlockingIssue("security", "Secret hardcode", Severity.CRITICAL, fix_instruction="Utiliser env var")] * critical
    if high > 0 and not issues:
        issue_list += [BlockingIssue("quality", "Code incomplet", Severity.HIGH)] * high
    return BlockingAnalysis(
        has_blockers=critical > 0 or high >= 2,
        critical_count=critical,
        high_count=high,
        issues=issue_list,
    )


class TestDecisionEngine:
    def test_accepts_good_score_no_blockers(self, engine):
        result = engine.decide(
            score_result=make_score(90),
            blocking=make_blocking(),
            min_score=75,
            iteration=1,
            max_iterations=3,
        )
        assert result.decision == Decision.ACCEPT
        assert result.confidence == Confidence.HIGH

    def test_rejects_critical_blocker_regardless_of_score(self, engine):
        result = engine.decide(
            score_result=make_score(95),
            blocking=make_blocking(critical=1),
            min_score=75,
            iteration=1,
            max_iterations=3,
        )
        assert result.decision == Decision.REJECT_CORRECT
        assert result.confidence == Confidence.LOW
        assert len(result.blocking_issues) > 0

    def test_rejects_multiple_high_issues(self, engine):
        result = engine.decide(
            score_result=make_score(80),
            blocking=make_blocking(high=2),
            min_score=75,
            iteration=1,
            max_iterations=3,
        )
        assert result.decision == Decision.REJECT_CORRECT

    def test_rejects_low_score(self, engine):
        result = engine.decide(
            score_result=make_score(50, passed=False),
            blocking=make_blocking(),
            min_score=75,
            iteration=1,
            max_iterations=3,
        )
        assert result.decision == Decision.REJECT_CORRECT

    def test_final_reject_at_max_iterations(self, engine):
        result = engine.decide(
            score_result=make_score(60, passed=False),
            blocking=make_blocking(),
            min_score=75,
            iteration=3,
            max_iterations=3,
        )
        assert result.decision == Decision.REJECT_FINAL

    def test_correction_feedback_is_precise(self, engine):
        issues = [
            BlockingIssue("security", "Mot de passe hardcode", Severity.CRITICAL,
                         fix_instruction="Utiliser os.getenv('PASSWORD')"),
        ]
        result = engine.decide(
            score_result=make_score(80),
            blocking=make_blocking(critical=1, issues=issues),
            min_score=75,
            iteration=1,
            max_iterations=3,
        )
        assert "CORRECTIONS OBLIGATOIRES" in result.correction_feedback
        assert "os.getenv" in result.correction_feedback

    def test_confidence_high_for_great_score(self, engine):
        result = engine.decide(
            score_result=make_score(92),
            blocking=make_blocking(),
            min_score=75,
            iteration=1,
            max_iterations=3,
        )
        assert result.confidence == Confidence.HIGH

    def test_confidence_medium_for_ok_score(self, engine):
        result = engine.decide(
            score_result=make_score(75),
            blocking=make_blocking(),
            min_score=75,
            iteration=1,
            max_iterations=3,
        )
        assert result.confidence == Confidence.MEDIUM

    def test_confidence_low_with_any_blocker(self, engine):
        result = engine.decide(
            score_result=make_score(90),
            blocking=make_blocking(critical=1),
            min_score=75,
            iteration=1,
            max_iterations=3,
        )
        assert result.confidence == Confidence.LOW

    def test_version_comparison(self, engine):
        result = engine.decide(
            score_result=make_score(85),
            blocking=make_blocking(),
            min_score=75,
            iteration=2,
            max_iterations=3,
            previous_issues=["Secret hardcode", "Tests manquants"],
        )
        assert result.decision == Decision.ACCEPT
        assert result.comparison is not None
        assert "Secret hardcode" in result.comparison.problems_resolved

    def test_score_feedback_targets_weak_criteria(self, engine):
        score = ScoreResult(
            total=60,
            criteria=[
                CriterionScore("correctness", 90, 0.3, "OK"),
                CriterionScore("security", 30, 0.2, "eval() detecte"),
                CriterionScore("architecture", 50, 0.25, "Monolithique"),
            ],
            passed=False,
            reasons=["security: eval() detecte"],
            suggestions=["Ameliorer security"],
        )
        result = engine.decide(
            score_result=score,
            blocking=make_blocking(),
            min_score=75,
            iteration=1,
            max_iterations=3,
        )
        assert "security" in result.correction_feedback.lower() or "architecture" in result.correction_feedback.lower()
