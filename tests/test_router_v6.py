"""Tests V6 — Adaptive Router: scoring composite, explications, ranking."""

import sys
import os
import time
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import patch
from core.router import TaskRouter, RoutingDecision, RoutingScore
from core.config import Config
from core.registry import ModelRegistry
from core.memory import PerformanceMemory, PerformanceRecord
from core.types import TaskRequest, TaskTier, OrchestrationMode


@pytest.fixture
def setup():
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test"}):
        config = Config()
        registry = ModelRegistry(config)
        with tempfile.TemporaryDirectory() as tmpdir:
            memory = PerformanceMemory(data_dir=tmpdir)
            router = TaskRouter(config, registry, memory)
            yield router, memory, registry


def seed_memory(memory, model_id, category, score, n=5):
    for _ in range(n):
        memory.record(PerformanceRecord(
            timestamp=time.time(),
            model_id=model_id,
            provider="gemini",
            task_category=category,
            task_difficulty="moderate",
            score=score,
            duration_ms=3000,
            iterations=1,
            success=score >= 70,
            mode_used="sequential",
        ))


class TestAdaptiveRouter:
    def test_route_returns_model(self, setup):
        router, memory, registry = setup
        request = TaskRequest(prompt="Cree une fonction simple")
        model = router.route(request)
        assert model is not None
        assert model.id != ""

    def test_user_override(self, setup):
        router, memory, registry = setup
        request = TaskRequest(
            prompt="Cree une API",
            preferred_model="gemini-3.5-flash",
        )
        decision = router.route_explained(request)
        assert decision.model.id == "gemini-3.5-flash"
        assert decision.decision_method == "user_override"

    def test_provider_override(self, setup):
        router, memory, registry = setup
        request = TaskRequest(
            prompt="Cree une API",
            preferred_provider="gemini",
        )
        decision = router.route_explained(request)
        assert decision.model.provider == "gemini"
        assert decision.decision_method == "provider_override"

    def test_adaptive_scoring_with_memory(self, setup):
        router, memory, registry = setup

        seed_memory(memory, "gemini-3.5-flash", "backend", 90, n=5)
        seed_memory(memory, "gemini-3.1-flash-lite", "backend", 50, n=5)

        request = TaskRequest(
            prompt="Cree un backend FastAPI",
            metadata={"category": "backend", "difficulty": "moderate"},
        )
        decision = router.route_explained(request)
        assert decision.decision_method == "adaptive_scoring"
        assert decision.model.id == "gemini-3.5-flash"

    def test_explained_has_scores(self, setup):
        router, memory, registry = setup
        seed_memory(memory, "gemini-3.5-flash", "api", 85, n=5)
        seed_memory(memory, "gemini-3-flash", "api", 70, n=5)

        request = TaskRequest(
            prompt="API endpoint",
            metadata={"category": "api", "difficulty": "moderate"},
        )
        decision = router.route_explained(request)
        if decision.scores:
            assert all(isinstance(s, RoutingScore) for s in decision.scores)
            assert decision.scores[0].total_score >= decision.scores[-1].total_score

    def test_explained_has_reasons(self, setup):
        router, memory, registry = setup
        seed_memory(memory, "gemini-3.5-flash", "security", 90, n=5)

        request = TaskRequest(
            prompt="Auth system",
            metadata={"category": "security"},
        )
        decision = router.route_explained(request)
        assert decision.reason != ""

    def test_keyword_rules_fallback(self, setup):
        router, memory, registry = setup
        request = TaskRequest(prompt="jwt auth security token")
        decision = router.route_explained(request)
        # Should use keyword rule for security
        assert decision.model.id == "gemini-3.5-flash"

    def test_get_current_ranking(self, setup):
        router, memory, registry = setup
        seed_memory(memory, "gemini-3.5-flash", "backend", 90, n=5)
        seed_memory(memory, "gemini-3-flash", "backend", 70, n=5)

        ranking = router.get_current_ranking(category="backend")
        assert len(ranking) >= 2
        assert ranking[0].total_score >= ranking[1].total_score

    def test_quota_affects_score(self, setup):
        router, memory, registry = setup
        # Exhaust quota for one model
        model = registry.get_model("gemini-3.5-flash")
        for _ in range(model.rpd):
            registry.record_usage(model.id)

        request = TaskRequest(
            prompt="Cree une API",
            metadata={"category": "api"},
        )
        decision = router.route_explained(request)
        # Should NOT choose quota-exceeded model
        assert decision.model.id != "gemini-3.5-flash"
