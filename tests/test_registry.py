"""Tests pour le registre de modeles."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.config import Config
from core.registry import ModelRegistry
from core.types import TaskTier


@pytest.fixture
def registry():
    config = Config()
    return ModelRegistry(config)


class TestModelRegistry:
    def test_loads_gemini_models(self, registry):
        models = registry.get_all_models()
        assert len(models) > 0
        assert any(m.provider == "gemini" for m in models)

    def test_get_model_by_id(self, registry):
        model = registry.get_model("gemini-3.5-flash")
        assert model is not None
        assert model.tier == TaskTier.HIGH
        assert model.provider == "gemini"

    def test_get_models_by_tier(self, registry):
        high = registry.get_models_by_tier(TaskTier.HIGH)
        assert len(high) > 0
        assert all(m.tier == TaskTier.HIGH for m in high)

    def test_fallback_chain_starts_with_requested(self, registry):
        chain = registry.get_fallback_chain("gemini-3.5-flash")
        assert chain[0].id == "gemini-3.5-flash"
        assert len(chain) > 1

    def test_usage_tracking(self, registry):
        assert registry.get_usage("gemini-3.5-flash") == 0
        registry.record_usage("gemini-3.5-flash")
        assert registry.get_usage("gemini-3.5-flash") == 1

    def test_quota_detection(self, registry):
        model = registry.get_model("gemini-3.5-flash")
        assert not registry.is_quota_likely_exceeded("gemini-3.5-flash")
        for _ in range(model.rpd):
            registry.record_usage("gemini-3.5-flash")
        assert registry.is_quota_likely_exceeded("gemini-3.5-flash")

    def test_unknown_model_returns_none(self, registry):
        assert registry.get_model("nonexistent") is None
