"""Tests pour le mecanisme de fallback."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.types import ModelInfo, ModelResponse, TaskRequest, TaskTier, OrchestrationMode, TaskStatus
from core.validator import ResponseValidator
from core.prompt_builder import PromptBuilder
from modes.fallback import FallbackMode
from providers.base import ProviderError, QuotaExceededError


@pytest.fixture
def fallback_mode():
    return FallbackMode(ResponseValidator(), PromptBuilder())


def make_model(model_id: str, provider: str = "gemini", tier: str = "medium") -> ModelInfo:
    return ModelInfo(id=model_id, provider=provider, tier=TaskTier(tier))


class TestFallbackMode:
    def test_uses_first_model_on_success(self, fallback_mode):
        models = [make_model("model-a"), make_model("model-b")]

        def gen(prompt, model):
            return ModelResponse(content="def foo(): pass", model_id=model.id, provider=model.provider)

        request = TaskRequest(prompt="Test task")
        result = fallback_mode.execute(request, gen, models)

        assert result.status == TaskStatus.SUCCESS
        assert result.response.model_id == "model-a"
        assert not result.response.is_fallback

    def test_falls_back_on_provider_error(self, fallback_mode):
        models = [make_model("model-a"), make_model("model-b")]
        call_count = [0]

        def gen(prompt, model):
            call_count[0] += 1
            if model.id == "model-a":
                raise ProviderError("gemini", "model-a", "Service unavailable")
            return ModelResponse(content="def foo(): pass", model_id=model.id, provider=model.provider)

        request = TaskRequest(prompt="Test task")
        result = fallback_mode.execute(request, gen, models)

        assert result.status == TaskStatus.SUCCESS
        assert result.response.model_id == "model-b"
        assert result.response.is_fallback
        assert call_count[0] == 2

    def test_falls_back_on_quota_exceeded(self, fallback_mode):
        models = [make_model("model-a"), make_model("model-b")]

        def gen(prompt, model):
            if model.id == "model-a":
                raise QuotaExceededError("gemini", "model-a")
            return ModelResponse(content="class Bar: pass", model_id=model.id, provider=model.provider)

        request = TaskRequest(prompt="Test task")
        result = fallback_mode.execute(request, gen, models)

        assert result.status == TaskStatus.SUCCESS
        assert result.response.model_id == "model-b"

    def test_all_fail_returns_failed(self, fallback_mode):
        models = [make_model("model-a"), make_model("model-b")]

        def gen(prompt, model):
            raise ProviderError(model.provider, model.id, "Down")

        request = TaskRequest(prompt="Test task")
        result = fallback_mode.execute(request, gen, models)

        assert result.status == TaskStatus.FAILED
        assert result.total_attempts == 2

    def test_falls_back_on_invalid_response(self, fallback_mode):
        models = [make_model("model-a"), make_model("model-b")]

        def gen(prompt, model):
            if model.id == "model-a":
                return ModelResponse(content="", model_id=model.id, provider=model.provider)
            return ModelResponse(content="def valid(): return True", model_id=model.id, provider=model.provider)

        request = TaskRequest(prompt="Test task")
        result = fallback_mode.execute(request, gen, models)

        assert result.status == TaskStatus.SUCCESS
        assert result.response.model_id == "model-b"

    def test_empty_models_list(self, fallback_mode):
        request = TaskRequest(prompt="Test")
        result = fallback_mode.execute(request, lambda p, m: None, [])
        assert result.status == TaskStatus.FAILED
