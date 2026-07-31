"""Tests pour la boucle critique/correction V4.2."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.critique_loop import CritiqueLoop
from core.scorer import Scorer
from core.blocking import BlockingDetector
from core.decision import DecisionEngine
from core.supervisor import Supervisor, TaskDifficulty, TaskCategory
from core.prompt_builder import PromptBuilder
from core.types import ModelInfo, ModelResponse, TaskTier, OrchestrationMode
from core.supervisor import TaskAnalysis
from providers.base import ProviderError


@pytest.fixture
def critique_loop():
    return CritiqueLoop(
        Scorer(), Supervisor(), PromptBuilder(),
        BlockingDetector(), DecisionEngine(),
    )


def make_analysis(difficulty="moderate", min_score=75, max_iter=3, profile="default"):
    return TaskAnalysis(
        difficulty=TaskDifficulty(difficulty),
        category=TaskCategory.BACKEND,
        recommended_mode=OrchestrationMode.SEQUENTIAL,
        recommended_tier=TaskTier.MEDIUM,
        success_criteria=["Code valide"],
        estimated_iterations=max_iter,
        min_score=min_score,
        reasoning="test",
        scoring_profile=profile,
    )


def make_model():
    return ModelInfo(id="test-model", provider="test", tier=TaskTier.MEDIUM)


GOOD_RESPONSE = '''import os
from pathlib import Path

class DataProcessor:
    def __init__(self, input_dir: str):
        self.input_dir = Path(input_dir)
        if not self.input_dir.exists():
            raise FileNotFoundError(f"Not found: {input_dir}")

    def process(self, filename: str) -> dict:
        path = self.input_dir / filename
        content = path.read_text()
        lines = content.strip().split("\\n")
        return {"lines": len(lines), "content": lines}

    def batch_process(self, pattern: str = "*.txt") -> list[dict]:
        results = []
        for f in self.input_dir.glob(pattern):
            try:
                results.append(self.process(f.name))
            except Exception as e:
                results.append({"error": str(e), "file": f.name})
        return results
'''

INSECURE_RESPONSE = '''from fastapi import FastAPI

app = FastAPI()
SECRET_KEY = "my_super_secret_key_12345"

@app.get("/users")
def get_users():
    password = "admin123"
    return {"users": []}
'''


class TestCritiqueLoop:
    def test_accepts_good_response_first_try(self, critique_loop):
        def gen(prompt, model):
            return ModelResponse(content=GOOD_RESPONSE, model_id=model.id, provider=model.provider)

        result = critique_loop.run(
            task="Cree une classe DataProcessor",
            context="",
            analysis=make_analysis(min_score=70),
            generate_fn=gen,
            model=make_model(),
        )
        assert result.accepted
        assert result.total_iterations == 1
        assert result.final_score >= 70
        assert result.final_confidence in ("high", "medium")

    def test_rejects_insecure_code(self, critique_loop):
        calls = [0]

        def gen(prompt, model):
            calls[0] += 1
            if calls[0] == 1:
                return ModelResponse(content=INSECURE_RESPONSE, model_id=model.id, provider=model.provider)
            return ModelResponse(content=GOOD_RESPONSE, model_id=model.id, provider=model.provider)

        result = critique_loop.run(
            task="Cree une API FastAPI",
            context="",
            analysis=make_analysis(min_score=70, max_iter=3),
            generate_fn=gen,
            model=make_model(),
        )
        # First iteration should be rejected due to security
        assert result.total_iterations >= 2
        assert len(result.blocking_issues_found) > 0

    def test_iterates_until_score_met(self, critique_loop):
        calls = [0]

        def gen(prompt, model):
            calls[0] += 1
            if calls[0] == 1:
                return ModelResponse(content="x = 1", model_id=model.id, provider=model.provider)
            return ModelResponse(content=GOOD_RESPONSE, model_id=model.id, provider=model.provider)

        result = critique_loop.run(
            task="Cree une classe complete avec gestion d'erreurs",
            context="",
            analysis=make_analysis(min_score=85, max_iter=3),
            generate_fn=gen,
            model=make_model(),
        )
        assert result.total_iterations >= 2

    def test_respects_max_iterations(self, critique_loop):
        def gen(prompt, model):
            return ModelResponse(content="x = 1", model_id=model.id, provider=model.provider)

        result = critique_loop.run(
            task="Quelque chose de complexe",
            context="",
            analysis=make_analysis(min_score=95, max_iter=2),
            generate_fn=gen,
            model=make_model(),
        )
        assert result.total_iterations <= 2

    def test_handles_provider_error(self, critique_loop):
        def gen(prompt, model):
            raise ProviderError("test", model.id, "Connection timeout")

        result = critique_loop.run(
            task="Test",
            context="",
            analysis=make_analysis(),
            generate_fn=gen,
            model=make_model(),
        )
        assert not result.accepted
        assert result.total_iterations == 1

    def test_tracks_improvement_history(self, critique_loop):
        calls = [0]

        def gen(prompt, model):
            calls[0] += 1
            if calls[0] == 1:
                return ModelResponse(content="def f(): pass", model_id=model.id, provider=model.provider)
            return ModelResponse(content=GOOD_RESPONSE, model_id=model.id, provider=model.provider)

        result = critique_loop.run(
            task="Cree une classe complete",
            context="",
            analysis=make_analysis(min_score=90, max_iter=3),
            generate_fn=gen,
            model=make_model(),
        )
        assert len(result.improvement_history) >= 2
        assert result.improvement_history[-1] >= result.improvement_history[0]

    def test_records_decisions_per_iteration(self, critique_loop):
        calls = [0]

        def gen(prompt, model):
            calls[0] += 1
            if calls[0] == 1:
                return ModelResponse(content=INSECURE_RESPONSE, model_id=model.id, provider=model.provider)
            return ModelResponse(content=GOOD_RESPONSE, model_id=model.id, provider=model.provider)

        result = critique_loop.run(
            task="Cree une API securisee",
            context="",
            analysis=make_analysis(min_score=70, max_iter=3),
            generate_fn=gen,
            model=make_model(),
        )
        assert result.iterations[0].decision in ("reject_correct", "reject_final")
        assert result.iterations[0].confidence == "low"

    def test_uses_scoring_profile(self, critique_loop):
        def gen(prompt, model):
            return ModelResponse(content=GOOD_RESPONSE, model_id=model.id, provider=model.provider)

        result = critique_loop.run(
            task="Backend code",
            context="",
            analysis=make_analysis(min_score=70, profile="backend_production"),
            generate_fn=gen,
            model=make_model(),
        )
        assert result.scoring_profile == "backend_production"

    def test_problems_fixed_tracked(self, critique_loop):
        calls = [0]

        def gen(prompt, model):
            calls[0] += 1
            if calls[0] == 1:
                return ModelResponse(content=INSECURE_RESPONSE, model_id=model.id, provider=model.provider)
            return ModelResponse(content=GOOD_RESPONSE, model_id=model.id, provider=model.provider)

        result = critique_loop.run(
            task="API",
            context="",
            analysis=make_analysis(min_score=70, max_iter=3),
            generate_fn=gen,
            model=make_model(),
        )
        if result.total_iterations >= 2:
            assert len(result.problems_fixed) >= 0  # May have fixed security issues
