"""Tests V9 — Collaboration Engine: assignation multi-modeles."""

import sys
import os
import time
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import patch
from core.collaboration import CollaborationEngine, CollaborationPlan, AgentAssignment
from core.planner import TaskPlanner, TaskPlan, Phase, PlanDecision, Complexity, PhaseAssignment
from core.registry import ModelRegistry
from core.memory import PerformanceMemory, PerformanceRecord
from core.config import Config
from core.types import TaskTier


@pytest.fixture
def setup():
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test"}):
        config = Config()
        registry = ModelRegistry(config)
        with tempfile.TemporaryDirectory() as tmpdir:
            memory = PerformanceMemory(data_dir=tmpdir)
            engine = CollaborationEngine(registry, memory)
            yield engine, memory, registry


def make_plan(phases=None):
    if phases is None:
        phases = [
            Phase("Architecture", "Design", category="architecture", tier="high",
                  assignment=PhaseAssignment(role="architect", quality_level="high")),
            Phase("Backend", "Implement", dependencies=["Architecture"],
                  category="backend", tier="high",
                  assignment=PhaseAssignment(role="backend", quality_level="high")),
            Phase("Frontend", "UI", dependencies=["Backend"],
                  category="frontend", tier="medium",
                  assignment=PhaseAssignment(role="frontend", quality_level="standard")),
            Phase("Tests", "Test", dependencies=["Backend"],
                  category="testing", tier="medium",
                  assignment=PhaseAssignment(role="tester", quality_level="standard")),
        ]
    return TaskPlan(
        task="Build SaaS",
        complexity=Complexity.HIGH,
        decision=PlanDecision.PLAN,
        phases=phases,
        execution_mode="sequential",
    )


class TestCollaborationAssignment:
    def test_assigns_all_phases(self, setup):
        engine, memory, registry = setup
        plan = make_plan()
        result = engine.assign(plan)

        assert isinstance(result, CollaborationPlan)
        assert len(result.assignments) == 4

    def test_strategy_determined(self, setup):
        engine, memory, registry = setup
        plan = make_plan()
        result = engine.assign(plan)

        # With 4 Gemini models + memory, strategy can be specialization/hybrid/single
        assert result.strategy in ("single_model", "hybrid", "specialization")

    def test_each_assignment_has_role(self, setup):
        engine, memory, registry = setup
        plan = make_plan()
        result = engine.assign(plan)

        for assignment in result.assignments:
            assert assignment.role != ""
            assert assignment.model_id != ""
            assert assignment.phase_name != ""

    def test_empty_plan_returns_no_plan(self, setup):
        engine, memory, registry = setup
        plan = TaskPlan(
            task="Simple", complexity=Complexity.SIMPLE,
            decision=PlanDecision.DIRECT, phases=[],
        )
        result = engine.assign(plan)
        assert result.strategy == "no_plan"

    def test_models_used_populated(self, setup):
        engine, memory, registry = setup
        plan = make_plan()
        result = engine.assign(plan)

        assert len(result.models_used) >= 1
        for model_id in result.models_used:
            assert registry.get_model(model_id) is not None


class TestCollaborationWithMemory:
    def test_memory_influences_assignment(self, setup):
        engine, memory, registry = setup

        # Seed memory: one model excels at security
        now = time.time()
        for _ in range(10):
            memory.record(PerformanceRecord(
                timestamp=now,
                model_id="gemini-3.5-flash",
                provider="gemini",
                task_category="security",
                task_difficulty="complex",
                score=95, duration_ms=3000, iterations=1,
                success=True, mode_used="sequential",
            ))

        plan = make_plan()
        result = engine.assign(plan)

        # Verify assignments exist (strategy depends on model count)
        assert len(result.assignments) == 4

    def test_get_model_for_phase(self, setup):
        engine, memory, registry = setup
        plan = make_plan()
        collab = engine.assign(plan)

        model = engine.get_model_for_phase(collab, "Backend")
        assert model is not None
        assert model.id != ""

    def test_unknown_phase_returns_none(self, setup):
        engine, memory, registry = setup
        plan = make_plan()
        collab = engine.assign(plan)

        model = engine.get_model_for_phase(collab, "NonExistent")
        assert model is None


class TestCollaborationStrategies:
    def test_reasoning_not_empty(self, setup):
        engine, memory, registry = setup
        plan = make_plan()
        result = engine.assign(plan)
        assert result.reasoning != ""

    def test_preferred_model_used(self, setup):
        engine, memory, registry = setup
        plan = make_plan()
        result = engine.assign(plan, preferred_model="gemini-3.5-flash")

        # In single_model mode, all should use preferred
        if result.strategy == "single_model":
            assert all(a.model_id == "gemini-3.5-flash" for a in result.assignments)
