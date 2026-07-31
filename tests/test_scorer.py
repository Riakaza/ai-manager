"""Tests pour le systeme de scoring multi-criteres."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.scorer import Scorer


@pytest.fixture
def scorer():
    return Scorer()


GOOD_CODE = '''import os
from pathlib import Path
from typing import Optional

class FileService:
    def __init__(self, base_dir: str):
        self.base = Path(base_dir)
        if not self.base.exists():
            raise ValueError(f"Directory not found: {base_dir}")

    def read(self, filename: str) -> Optional[str]:
        path = self.base / filename
        if not path.exists():
            return None
        return path.read_text(encoding="utf-8")

    def write(self, filename: str, content: str) -> None:
        path = self.base / filename
        path.write_text(content, encoding="utf-8")

    def list_files(self, pattern: str = "*") -> list[str]:
        return [f.name for f in self.base.glob(pattern)]
'''

BAD_CODE = '''x = eval(input())
exec(x)
password = "admin123"
'''

INCOMPLETE_CODE = "def"


class TestScorer:
    def test_good_code_scores_high(self, scorer):
        result = scorer.score(GOOD_CODE, "Cree une classe FileService")
        assert result.total >= 70
        assert result.passed

    def test_bad_code_scores_low(self, scorer):
        result = scorer.score(BAD_CODE, "Gere les fichiers")
        assert result.total < 70
        assert not result.passed

    def test_empty_code_fails(self, scorer):
        result = scorer.score("", "Test")
        assert result.total < 30

    def test_security_issues_detected(self, scorer):
        result = scorer.score(BAD_CODE, "Code")
        security_score = next(
            (c for c in result.criteria if c.name == "security"), None
        )
        assert security_score is not None
        assert security_score.score < 50

    def test_correctness_catches_syntax_errors(self, scorer):
        code_with_error = "def foo(\n    SyntaxError here"
        result = scorer.score(code_with_error, "Fonction")
        correctness = next(c for c in result.criteria if c.name == "correctness")
        assert correctness.score < 80

    def test_architecture_rewards_structure(self, scorer):
        result = scorer.score(GOOD_CODE, "Classe")
        arch = next(c for c in result.criteria if c.name == "architecture")
        assert arch.score >= 70

    def test_completeness_checks_task_alignment(self, scorer):
        result = scorer.score(
            "def hello(): pass",
            "Cree une classe avec tests unitaires et validation"
        )
        completeness = next(c for c in result.criteria if c.name == "completeness")
        assert completeness.score < 80

    def test_criteria_weights_sum_to_one(self, scorer):
        result = scorer.score(GOOD_CODE, "test")
        total_weight = sum(c.weight for c in result.criteria)
        assert abs(total_weight - 1.0) < 0.01

    def test_suggestions_generated_for_low_scores(self, scorer):
        result = scorer.score("x = 1", "Cree une API REST complete")
        assert len(result.suggestions) > 0

    def test_reasons_explain_failures(self, scorer):
        result = scorer.score(BAD_CODE, "Application securisee")
        assert len(result.reasons) > 0

    def test_accept_threshold(self, scorer):
        assert scorer.accept_threshold == 75
