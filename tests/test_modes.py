"""Tests pour les modes d'orchestration."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.types import ModelInfo, ModelResponse, TaskRequest, TaskTier, TaskStatus, OrchestrationMode
from core.validator import ResponseValidator
from core.prompt_builder import PromptBuilder
from modes.sequential import SequentialMode
from modes.debate import DebateMode
from providers.base import ProviderError


def make_model(model_id: str = "test-model", provider: str = "test") -> ModelInfo:
    return ModelInfo(id=model_id, provider=provider, tier=TaskTier.MEDIUM)


def good_gen(prompt, model):
    return ModelResponse(
        content="def solution():\n    return 42",
        model_id=model.id,
        provider=model.provider,
        duration_ms=100,
    )


def bad_then_good_gen():
    calls = [0]
    def gen(prompt, model):
        calls[0] += 1
        if calls[0] == 1:
            return ModelResponse(content="", model_id=model.id, provider=model.provider)
        return ModelResponse(
            content="def fixed():\n    return True",
            model_id=model.id,
            provider=model.provider,
        )
    return gen


class TestSequentialMode:
    def test_success_on_first_try(self):
        mode = SequentialMode(ResponseValidator(), PromptBuilder())
        request = TaskRequest(prompt="Cree une fonction")
        result = mode.execute(request, good_gen, [make_model()])

        assert result.status == TaskStatus.SUCCESS
        assert result.total_attempts == 1
        assert "def solution" in result.response.content

    def test_retries_on_bad_response(self):
        mode = SequentialMode(ResponseValidator(), PromptBuilder())
        request = TaskRequest(prompt="Cree une fonction", max_retries=3)
        gen = bad_then_good_gen()
        result = mode.execute(request, gen, [make_model()])

        assert result.status == TaskStatus.SUCCESS
        assert result.total_attempts == 2

    def test_fails_after_max_retries(self):
        mode = SequentialMode(ResponseValidator(), PromptBuilder())
        request = TaskRequest(prompt="Test", max_retries=2)

        def always_bad(prompt, model):
            return ModelResponse(content="x", model_id=model.id, provider=model.provider)

        result = mode.execute(request, always_bad, [make_model()])
        assert result.status == TaskStatus.FAILED


class TestDebateMode:
    def test_debate_with_two_models(self):
        mode = DebateMode(ResponseValidator(), PromptBuilder())
        models = [make_model("proposer"), make_model("critic")]
        request = TaskRequest(prompt="Cree un algo de tri")

        result = mode.execute(request, good_gen, models)
        assert result.status == TaskStatus.SUCCESS
        assert result.total_attempts == 3  # propose + critique + synthese

    def test_debate_falls_back_to_sequential_with_one_model(self):
        mode = DebateMode(ResponseValidator(), PromptBuilder())
        request = TaskRequest(prompt="Test")
        result = mode.execute(request, good_gen, [make_model()])

        assert result.status == TaskStatus.SUCCESS
        assert result.mode_used == OrchestrationMode.SEQUENTIAL

    def test_debate_survives_critic_failure(self):
        mode = DebateMode(ResponseValidator(), PromptBuilder())
        models = [make_model("proposer"), make_model("critic")]
        request = TaskRequest(prompt="Code something")
        calls = [0]

        def gen(prompt, model):
            calls[0] += 1
            if calls[0] == 2:  # critic fails
                raise ProviderError("test", model.id, "timeout")
            return ModelResponse(
                content="def algo():\n    return sorted(items)",
                model_id=model.id,
                provider=model.provider,
            )

        result = mode.execute(request, gen, models)
        assert result.status == TaskStatus.SUCCESS
