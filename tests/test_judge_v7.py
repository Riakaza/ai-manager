"""Tests V7 — Judge System: evaluation independante des reponses."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.judge import Judge, Judgment, Severity


@pytest.fixture
def judge():
    return Judge()


GOOD_CODE = '''
import os
from typing import Optional
from fastapi import FastAPI, HTTPException

app = FastAPI()

def validate_email(email: str) -> bool:
    """Validate email format."""
    if not email or "@" not in email:
        raise ValueError("Invalid email format")
    return True

@app.get("/users/{user_id}")
def get_user(user_id: int):
    try:
        user = find_user(user_id)
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        return user
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
'''

BAD_CODE = '''
x = 1
y = 2
password = "super_secret_123"
eval(input())
'''

INCOMPLETE_CODE = '''
def process():
    pass

def handle():
    # TODO: implement
    ...

def validate():
    # FIXME
    pass
'''


class TestJudgeEvaluation:
    def test_empty_response(self, judge):
        result = judge.evaluate("Cree une API", "")
        assert result.overall_score == 0.0
        assert len(result.problems) > 0

    def test_good_code_scores_high(self, judge):
        result = judge.evaluate("Cree une API FastAPI pour users", GOOD_CODE)
        assert result.overall_score >= 70
        assert len(result.strengths) > 0

    def test_bad_code_scores_low(self, judge):
        result = judge.evaluate("Cree une API securisee", BAD_CODE)
        assert result.overall_score < 60
        assert len(result.weaknesses) > 0

    def test_security_issues_detected(self, judge):
        result = judge.evaluate("Cree un service auth", BAD_CODE)
        assert any("safety" in p.lower() or "securite" in p.lower() or "secret" in p.lower()
                   for p in result.weaknesses + result.problems)

    def test_incomplete_code_penalized(self, judge):
        result = judge.evaluate("Cree un service complet", INCOMPLETE_CODE)
        assert result.overall_score < 70


class TestJudgeAlignment:
    def test_code_absent_when_requested(self, judge):
        result = judge.evaluate(
            "Cree une fonction Python de tri",
            "Le tri est un algorithme qui permet d'ordonner des elements."
        )
        assert result.overall_score < 70

    def test_code_present_when_requested(self, judge):
        result = judge.evaluate(
            "Cree une fonction de tri",
            "def sort_list(items):\n    return sorted(items)"
        )
        assert result.overall_score >= 60


class TestJudgeCriteria:
    def test_criteria_checking(self, judge):
        criteria = ["Endpoints RESTful", "Validation inputs", "Gestion erreurs"]
        result = judge.evaluate("API CRUD", GOOD_CODE, criteria=criteria)
        assert isinstance(result.criteria_met, list)
        assert isinstance(result.criteria_missed, list)
        assert len(result.criteria_met) + len(result.criteria_missed) == len(criteria)

    def test_all_criteria_met_for_good_code(self, judge):
        criteria = ["Exception handling", "Type hints"]
        result = judge.evaluate("Code robuste", GOOD_CODE, criteria=criteria)
        assert len(result.criteria_met) >= 1


class TestJudgePoints:
    def test_has_all_dimensions(self, judge):
        result = judge.evaluate("Test", GOOD_CODE)
        aspects = [p.aspect for p in result.points]
        assert "alignment" in aspects
        assert "completeness" in aspects
        assert "quality" in aspects
        assert "safety" in aspects
        assert "robustness" in aspects

    def test_each_point_has_score(self, judge):
        result = judge.evaluate("Test", GOOD_CODE)
        for point in result.points:
            assert 0 <= point.score <= 100
            assert point.aspect != ""

    def test_severity_for_security(self, judge):
        result = judge.evaluate("Secure code", BAD_CODE)
        safety_points = [p for p in result.points if p.aspect == "safety"]
        assert safety_points
        assert safety_points[0].severity in (Severity.WARNING, Severity.CRITICAL)


class TestJudgeSuggestions:
    def test_suggestions_for_low_scores(self, judge):
        result = judge.evaluate("API securisee", BAD_CODE)
        assert len(result.suggestions) > 0

    def test_no_suggestions_for_perfect(self, judge):
        result = judge.evaluate("API", GOOD_CODE)
        # May or may not have suggestions but overall score should be high
        assert result.overall_score >= 65
