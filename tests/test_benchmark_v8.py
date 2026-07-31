"""Tests V8 — Benchmark Engine: comparaison multi-modeles."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import MagicMock
from core.benchmark import BenchmarkEngine, BenchmarkResult, BenchmarkEntry
from core.scorer import Scorer
from core.judge import Judge
from core.blocking import BlockingDetector
from core.types import ModelInfo, ModelResponse, TaskTier


@pytest.fixture
def models():
    return [
        ModelInfo(id="model-a", provider="prov-a", tier=TaskTier.HIGH),
        ModelInfo(id="model-b", provider="prov-b", tier=TaskTier.MEDIUM),
        ModelInfo(id="model-c", provider="prov-c", tier=TaskTier.LOW),
    ]


@pytest.fixture
def engine():
    return BenchmarkEngine(Scorer(), Judge(), BlockingDetector())


def make_generate_fn(responses: dict):
    """Cree une fonction generate mockee."""
    def generate(prompt, model):
        content = responses.get(model.id, "def hello(): pass")
        return ModelResponse(
            content=content,
            model_id=model.id,
            provider=model.provider,
            duration_ms=100,
        )
    return generate


class TestBenchmarkExecution:
    def test_sequential_benchmark(self, engine, models):
        generate_fn = make_generate_fn({
            "model-a": "def sort(items):\n    return sorted(items)\n",
            "model-b": "def sort(x): return sorted(x)\n",
            "model-c": "pass\n",
        })

        result = engine.run(
            task="Cree une fonction de tri",
            models=models,
            generate_fn=generate_fn,
            mode="sequential",
        )

        assert isinstance(result, BenchmarkResult)
        assert len(result.entries) == 3
        assert result.winner != ""
        assert len(result.ranking) == 3

    def test_parallel_benchmark(self, engine, models):
        generate_fn = make_generate_fn({
            "model-a": "class API:\n    def get(self): pass\n",
            "model-b": "def get(): pass\n",
            "model-c": "x = 1\n",
        })

        result = engine.run(
            task="Cree une API",
            models=models,
            generate_fn=generate_fn,
            mode="parallel",
        )

        assert len(result.entries) == 3
        assert result.mode == "parallel"

    def test_ranking_order(self, engine, models):
        generate_fn = make_generate_fn({
            "model-a": "import os\ndef secure_api():\n    try:\n        return validate()\n    except Exception as e:\n        raise\n",
            "model-b": "def api(): pass\n",
            "model-c": "x\n",
        })

        result = engine.run(
            task="API securisee",
            models=models,
            generate_fn=generate_fn,
        )

        # model-a should rank higher (better code)
        assert result.ranking[0] == "model-a"

    def test_error_handling(self, engine, models):
        def failing_generate(prompt, model):
            if model.id == "model-b":
                raise RuntimeError("API error")
            return ModelResponse(content="def ok(): pass", model_id=model.id, provider=model.provider)

        result = engine.run(
            task="Test",
            models=models,
            generate_fn=failing_generate,
        )

        assert len(result.entries) == 3
        error_entry = next(e for e in result.entries if e.model_id == "model-b")
        assert error_entry.error != ""
        assert error_entry.score == 0.0


class TestBenchmarkScoring:
    def test_entries_have_scores(self, engine, models):
        generate_fn = make_generate_fn({m.id: "def f(): pass\n" for m in models})
        result = engine.run("Test", models, generate_fn)

        for entry in result.entries:
            if not entry.error:
                assert entry.score > 0

    def test_entries_have_judgments(self, engine, models):
        generate_fn = make_generate_fn({m.id: "class Service:\n    def run(self): pass\n" for m in models})
        result = engine.run("Test", models, generate_fn)

        for entry in result.entries:
            if not entry.error:
                assert entry.judgment is not None
                assert entry.judgment.overall_score >= 0

    def test_blocking_penalizes_score(self, engine, models):
        generate_fn = make_generate_fn({
            "model-a": "SECRET_KEY = 'my-secret-key-1234'\ndef auth(): pass\n",
            "model-b": "import os\nSECRET_KEY = os.getenv('SECRET_KEY')\ndef auth(): pass\n",
            "model-c": "def auth(): pass\n",
        })

        result = engine.run("Auth system", models, generate_fn)
        a_entry = next(e for e in result.entries if e.model_id == "model-a")
        b_entry = next(e for e in result.entries if e.model_id == "model-b")
        # model-a has hardcoded secret → lower score
        assert a_entry.score < b_entry.score


class TestBenchmarkComparison:
    def test_compare_produces_report(self, engine, models):
        generate_fn = make_generate_fn({m.id: "def f(): pass\n" for m in models})
        result = engine.run("Test", models, generate_fn)

        comparison = engine.compare(result)
        assert "winner" in comparison
        assert "models" in comparison
        assert len(comparison["models"]) == 3

    def test_summary(self, engine, models):
        generate_fn = make_generate_fn({m.id: "def f(): pass\n" for m in models})
        result = engine.run("Test", models, generate_fn)

        summary = result.summary
        assert "winner" in summary
        assert "scores" in summary
        assert "durations" in summary
        assert summary["models_tested"] == 3
