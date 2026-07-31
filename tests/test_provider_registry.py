"""Tests for ProviderRegistry — the single source of truth for all providers."""

import pytest
from unittest.mock import MagicMock

from core.provider_registry import (
    ProviderRegistry,
    ProviderInfo,
    ProviderCapabilities,
    ProviderPricing,
    ModelSpec,
)


def _make_config(providers=None, profiles=None, capabilities=None):
    """Create a mock Config that the ProviderRegistry can load from."""
    config = MagicMock()
    config.providers = providers or {}
    config._raw = {
        "providers": providers or {},
        "profiles": profiles or {},
        "capabilities": capabilities or {},
    }
    config.routing = {}
    return config


def _minimal_providers():
    return {
        "gemini": {
            "enabled": True,
            "priority": 1,
            "provider_type": "native",
            "api_key_env": "GEMINI_API_KEY",
            "timeout_seconds": 30.0,
            "max_retries": 3,
            "models": [
                {"id": "gemini-3.5-flash", "tier": "high", "rpm": 20, "rpd": 20, "description": "Best Gemini"},
                {"id": "gemini-3.1-flash-lite", "tier": "low", "rpm": 500, "rpd": 500},
            ],
        },
        "groq": {
            "enabled": True,
            "priority": 2,
            "api_key_env": "GROQ_API_KEY",
            "base_url": "https://api.groq.com/openai/v1",
            "models": [
                {"id": "llama-3.3-70b", "tier": "high", "rpm": 30, "rpd": 14400},
            ],
        },
        "disabled_provider": {
            "enabled": False,
            "priority": 99,
            "api_key_env": "DISABLED_KEY",
            "base_url": "https://api.disabled.com/v1",
            "models": [
                {"id": "disabled-model", "tier": "medium"},
            ],
        },
    }


def _profiles():
    return {
        "gemini-3.5-flash": {
            "speed_score": 70,
            "max_context_tokens": 1000000,
            "specialties": ["code", "reasoning"],
            "roles": {"code_generation": 90, "debugging": 85},
            "preferred_categories": ["complex_tasks"],
        },
        "llama-3.3-70b": {
            "speed_score": 90,
            "max_context_tokens": 128000,
            "specialties": ["code", "math"],
            "roles": {"code_generation": 88, "reasoning": 90},
            "preferred_categories": ["reasoning"],
        },
    }


def _capabilities():
    return {
        "gemini": {
            "streaming": True,
            "tool_calling": True,
            "reasoning": True,
            "vision": True,
        },
        "groq": {
            "streaming": True,
            "tool_calling": True,
        },
    }


@pytest.fixture
def registry():
    config = _make_config(_minimal_providers(), _profiles(), _capabilities())
    return ProviderRegistry(config)


class TestProviderQueries:
    def test_get_all_providers(self, registry):
        providers = registry.get_all_providers()
        assert len(providers) == 3
        names = [p.id for p in providers]
        assert "gemini" in names
        assert "groq" in names
        assert "disabled_provider" in names

    def test_get_enabled_providers(self, registry):
        enabled = registry.get_enabled_providers()
        assert len(enabled) == 2
        names = [p.id for p in enabled]
        assert "gemini" in names
        assert "groq" in names
        assert "disabled_provider" not in names

    def test_get_provider_by_priority(self, registry):
        ordered = registry.get_provider_by_priority()
        assert ordered[0].id == "gemini"
        assert ordered[1].id == "groq"

    def test_get_provider(self, registry):
        p = registry.get_provider("gemini")
        assert p is not None
        assert p.id == "gemini"
        assert p.enabled is True
        assert p.priority == 1
        assert p.provider_type == "native"

    def test_get_provider_not_found(self, registry):
        assert registry.get_provider("nonexistent") is None

    def test_get_capabilities(self, registry):
        caps = registry.get_capabilities("gemini")
        assert caps is not None
        assert caps.streaming is True
        assert caps.tool_calling is True
        assert caps.reasoning is True
        assert caps.vision is True

    def test_get_capabilities_defaults(self, registry):
        caps = registry.get_capabilities("disabled_provider")
        assert caps is not None
        assert caps.streaming is False

    def test_get_provider_type(self, registry):
        assert registry.get_provider_type("gemini") == "native"
        assert registry.get_provider_type("groq") == "openai_compat"

    def test_get_endpoint(self, registry):
        assert registry.get_endpoint("groq") == "https://api.groq.com/openai/v1"
        assert registry.get_endpoint("gemini") == ""


class TestModelQueries:
    def test_get_all_models(self, registry):
        models = registry.get_all_models()
        assert len(models) == 4
        ids = [m.id for m in models]
        assert "gemini-3.5-flash" in ids
        assert "llama-3.3-70b" in ids
        assert "disabled-model" in ids

    def test_get_enabled_models(self, registry):
        models = registry.get_enabled_models()
        assert len(models) == 3
        ids = [m.id for m in models]
        assert "gemini-3.5-flash" in ids
        assert "llama-3.3-70b" in ids
        assert "disabled-model" not in ids

    def test_get_model(self, registry):
        m = registry.get_model("gemini-3.5-flash")
        assert m is not None
        assert m.provider == "gemini"
        assert m.tier == "high"
        assert m.rpm == 20

    def test_get_model_not_found(self, registry):
        assert registry.get_model("nonexistent") is None

    def test_get_models_for_provider(self, registry):
        models = registry.get_models_for_provider("gemini")
        assert len(models) == 2
        assert models[0].id == "gemini-3.5-flash"

    def test_get_model_specialties(self, registry):
        specs = registry.get_model_specialties("gemini-3.5-flash")
        assert "code" in specs
        assert "reasoning" in specs

    def test_get_model_specialties_from_profile(self, registry):
        specs = registry.get_model_specialties("llama-3.3-70b")
        assert "code" in specs
        assert "math" in specs

    def test_get_model_roles(self, registry):
        roles = registry.get_model_roles("gemini-3.5-flash")
        assert roles["code_generation"] == 90
        assert roles["debugging"] == 85

    def test_get_model_context_window(self, registry):
        assert registry.get_model_context_window("gemini-3.5-flash") == 1000000
        assert registry.get_model_context_window("llama-3.3-70b") == 128000

    def test_get_model_speed_score(self, registry):
        assert registry.get_model_speed_score("gemini-3.5-flash") == 70
        assert registry.get_model_speed_score("llama-3.3-70b") == 90

    def test_get_model_pricing(self, registry):
        pricing = registry.get_model_pricing("gemini-3.5-flash")
        assert pricing is not None
        assert pricing.input_cost == 0.0


class TestRoutingHelpers:
    def test_get_models_by_specialty(self, registry):
        code_models = registry.get_models_by_specialty("code")
        ids = [m.id for m in code_models]
        assert "gemini-3.5-flash" in ids
        assert "llama-3.3-70b" in ids

    def test_get_models_by_category(self, registry):
        models = registry.get_models_by_category("complex_tasks")
        assert any(m.id == "gemini-3.5-flash" for m in models)

    def test_get_models_by_tier(self, registry):
        high_models = registry.get_models_by_tier("high")
        assert len(high_models) >= 2

    def test_get_cheapest_models(self, registry):
        cheapest = registry.get_cheapest_models(2)
        assert len(cheapest) == 2

    def test_get_fastest_models(self, registry):
        fastest = registry.get_fastest_models(2)
        assert fastest[0].speed_score >= fastest[1].speed_score

    def test_get_default_provider(self, registry):
        default = registry.get_default_provider()
        assert default == "gemini"

    def test_get_default_model(self, registry):
        default = registry.get_default_model()
        assert default != ""

    def test_get_provider_specialties(self, registry):
        specs = registry.get_provider_specialties("gemini")
        assert "code" in specs
        assert "reasoning" in specs

    def test_supports_capability(self, registry):
        assert registry.supports_capability("gemini", "streaming") is True
        assert registry.supports_capability("gemini", "vision") is True
        assert registry.supports_capability("groq", "vision") is False


class TestDynamicUpdates:
    def test_set_provider_enabled(self, registry):
        registry.set_provider_enabled("disabled_provider", True)
        enabled = registry.get_enabled_providers()
        assert any(p.id == "disabled_provider" for p in enabled)

    def test_reload(self, registry):
        registry.set_provider_enabled("gemini", False)
        registry.reload()
        p = registry.get_provider("gemini")
        assert p.enabled is True


class TestEdgeCases:
    def test_empty_config(self):
        config = _make_config()
        registry = ProviderRegistry(config)
        assert registry.get_all_providers() == []
        assert registry.get_all_models() == []

    def test_provider_no_models(self):
        providers = {"empty": {"enabled": True, "priority": 1, "models": []}}
        config = _make_config(providers)
        registry = ProviderRegistry(config)
        assert len(registry.get_enabled_providers()) == 1
        assert len(registry.get_enabled_models()) == 0

    def test_model_inherits_defaults(self):
        providers = {
            "test": {
                "enabled": True,
                "priority": 1,
                "base_url": "http://test.com/v1",
                "models": [{"id": "test-model"}],
            }
        }
        config = _make_config(providers)
        registry = ProviderRegistry(config)
        m = registry.get_model("test-model")
        assert m.tier == "medium"
        assert m.rpm == 60
        assert m.rpd == 1000
        assert m.context_window == 128000
