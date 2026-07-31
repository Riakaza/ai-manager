"""Tests d'integration pour l'orchestrateur complet."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import patch, MagicMock
from core.config import Config
from core.orchestrator import Orchestrator
from core.types import TaskRequest, TaskTier, OrchestrationMode, TaskStatus, ModelResponse
from providers.base import ProviderError


@pytest.fixture
def orchestrator():
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
        config = Config()
        orch = Orchestrator(config)
        return orch


class TestOrchestrator:
    def test_init_loads_config(self, orchestrator):
        assert orchestrator.config is not None
        assert orchestrator.registry is not None

    def test_has_metrics(self, orchestrator):
        stats = orchestrator.get_stats()
        assert "total_calls" in stats

    def test_run_with_mocked_provider(self, orchestrator):
        mock_provider = MagicMock()
        mock_provider.name = "gemini"
        mock_provider.generate.return_value = ModelResponse(
            content="def hello():\n    print('world')",
            model_id="gemini-3.1-flash-lite",
            provider="gemini",
            duration_ms=150,
        )
        orchestrator._providers["gemini"] = mock_provider

        request = TaskRequest(prompt="Cree une fonction hello")
        result = orchestrator.run(request)

        assert result.status == TaskStatus.SUCCESS
        assert "def hello" in result.response.content
        mock_provider.generate.assert_called()

    def test_fallback_on_provider_failure(self, orchestrator):
        call_count = [0]
        mock_provider = MagicMock()
        mock_provider.name = "gemini"

        def side_effect(prompt, model_id, **kwargs):
            call_count[0] += 1
            if call_count[0] <= 1:
                raise ProviderError("gemini", model_id, "timeout")
            return ModelResponse(
                content="class Fallback:\n    pass",
                model_id=model_id,
                provider="gemini",
                duration_ms=200,
            )

        mock_provider.generate.side_effect = side_effect
        orchestrator._providers["gemini"] = mock_provider

        request = TaskRequest(prompt="Test fallback")
        result = orchestrator.run(request)

        assert result.status == TaskStatus.SUCCESS
        assert call_count[0] >= 2

    def test_critique_loop_iterates(self, orchestrator):
        call_count = [0]
        mock_provider = MagicMock()
        mock_provider.name = "gemini"

        def side_effect(prompt, model_id, **kwargs):
            call_count[0] += 1
            return ModelResponse(
                content="def solution():\n    return 'result'\n\nclass Service:\n    pass",
                model_id=model_id,
                provider="gemini",
                duration_ms=100,
            )

        mock_provider.generate.side_effect = side_effect
        orchestrator._providers["gemini"] = mock_provider

        request = TaskRequest(
            prompt="Design a sorting algorithm",
            mode=OrchestrationMode.SEQUENTIAL,
        )
        result = orchestrator.run(request)

        assert result.status == TaskStatus.SUCCESS
        assert call_count[0] >= 1

    def test_add_provider_at_runtime(self, orchestrator):
        mock = MagicMock()
        mock.name = "custom"
        orchestrator.add_provider("custom", mock)
        assert "custom" in orchestrator.get_available_providers()
