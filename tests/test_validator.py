"""Tests pour la validation des reponses."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.validator import ResponseValidator


@pytest.fixture
def validator():
    return ResponseValidator()


class TestResponseValidator:
    def test_empty_response_is_invalid(self, validator):
        result = validator.validate("")
        assert not result.is_valid
        assert "vide" in result.errors[0].lower() or "courte" in result.errors[0].lower()

    def test_short_response_is_invalid(self, validator):
        result = validator.validate("hi")
        assert not result.is_valid

    def test_valid_code_response(self, validator):
        code = """def hello():
    print("Hello World")

hello()"""
        result = validator.validate(code)
        assert result.is_valid
        assert result.score > 0.5

    def test_error_markers_reduce_score(self, validator):
        text = "def foo():\n    raise Exception: something failed"
        result = validator.validate(text)
        assert result.score < 1.0

    def test_refusal_is_invalid(self, validator):
        result = validator.validate("Je ne peux pas repondre a cette question car en tant qu'IA...")
        assert not result.is_valid
        assert any("refuse" in e.lower() for e in result.errors)

    def test_repetition_detection(self, validator):
        repeated = "some_variable = some_function_call(argument)\n" * 50
        result = validator.validate(repeated)
        assert any("repetition" in w.lower() for w in result.warnings)

    def test_truncation_detection(self, validator):
        truncated = "def foo():\n    bar = {\n        'key': 'value',\n        'other': {"
        result = validator.validate(truncated)
        assert any("tronque" in w.lower() for w in result.warnings)

    def test_good_code_scores_high(self, validator):
        code = """import os
from pathlib import Path

class FileManager:
    def __init__(self, base_dir: str):
        self.base = Path(base_dir)

    def list_files(self):
        return list(self.base.iterdir())

    def read(self, name: str) -> str:
        return (self.base / name).read_text()
"""
        result = validator.validate(code, "Cree une classe FileManager")
        assert result.is_valid
        assert result.score >= 0.8
