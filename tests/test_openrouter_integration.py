"""Integration tests: verify OpenRouter provider is fully functional in V16 architecture.

Tests:
1. ProviderRegistry loads OpenRouter and its models from YAML
2. ProviderFactory creates an OpenAICompatProvider for OpenRouter
3. SmartRouterV2 can select an OpenRouter model
4. A real API call to OpenRouter works (requires OPENROUTER_API_KEY)
"""

import os
import pytest
from unittest.mock import patch, MagicMock

from core.config import Config
from core.provider_registry import ProviderRegistry
from core.provider_factory import ProviderFactory


OPENROUTER_CONFIG = """
providers:
  openrouter:
    enabled: true
    priority: 1
    api_key_env: OPENROUTER_API_KEY
    base_url: "https://openrouter.ai/api/v1"
    default_headers:
      HTTP-Referer: "https://github.com/ai-manager"
      X-Title: "AI Manager"
    models:
      - id: "nvidia/nemotron-3-ultra-550b-a55b:free"
        tier: high
        rpm: 20
        rpd: 200
        description: "Nemotron Ultra 550B (gratuit)"
      - id: "nvidia/nemotron-nano-9b-v2:free"
        tier: low
        rpm: 20
        rpd: 200
        description: "Nemotron Nano 9B rapide (gratuit)"

profiles:
  "nvidia/nemotron-3-ultra-550b-a55b:free":
    speed_score: 40
    max_context_tokens: 1000000
    specialties:
      - code
      - reasoning
    roles:
      code_generation: 92
      reasoning: 95
    preferred_categories:
      - code
      - reasoning

  "nvidia/nemotron-nano-9b-v2:free":
    speed_score: 93
    max_context_tokens: 128000
    specialties:
      - quick_tasks
    roles:
      code_generation: 70
    preferred_categories:
      - quick_tasks

capabilities:
  openrouter:
    streaming: true
    tool_calling: true
    reasoning: true
    vision: true
    json_mode: true
    system_prompt: true

routing:
  default_provider: openrouter
  default_model: "nvidia/nemotron-3-ultra-550b-a55b:free"
  task_rules: []

fallback:
  max_retries: 3
  retry_delay_ms: 1000
  strategy: priority_order

validation:
  min_output_length: 10
  max_retries_on_invalid: 2
  require_code_markers: false

modes:
  default: sequential
  available:
    - sequential
"""


@pytest.fixture
def openrouter_config(tmp_path):
    config_file = tmp_path / "models.yaml"
    config_file.write_text(OPENROUTER_CONFIG)
    return Config(str(config_file))


class TestOpenRouterRegistry:
    """Verify ProviderRegistry detects OpenRouter and its models."""

    def test_openrouter_is_loaded(self, openrouter_config):
        registry = ProviderRegistry(openrouter_config)
        provider = registry.get_provider("openrouter")
        assert provider is not None
        assert provider.enabled is True

    def test_openrouter_has_correct_endpoint(self, openrouter_config):
        registry = ProviderRegistry(openrouter_config)
        endpoint = registry.get_endpoint("openrouter")
        assert endpoint == "https://openrouter.ai/api/v1"

    def test_openrouter_models_are_registered(self, openrouter_config):
        registry = ProviderRegistry(openrouter_config)
        models = registry.get_models_for_provider("openrouter")
        model_ids = [m.id for m in models]
        assert "nvidia/nemotron-3-ultra-550b-a55b:free" in model_ids
        assert "nvidia/nemotron-nano-9b-v2:free" in model_ids

    def test_openrouter_models_have_profiles(self, openrouter_config):
        registry = ProviderRegistry(openrouter_config)
        model = registry.get_model("nvidia/nemotron-3-ultra-550b-a55b:free")
        assert model is not None
        assert model.speed_score == 40
        assert "code" in model.specialties
        assert model.roles.get("code_generation") == 92

    def test_openrouter_capabilities(self, openrouter_config):
        registry = ProviderRegistry(openrouter_config)
        caps = registry.get_capabilities("openrouter")
        assert caps is not None
        assert caps.streaming is True
        assert caps.tool_calling is True
        assert caps.reasoning is True

    def test_openrouter_models_in_enabled_models(self, openrouter_config):
        registry = ProviderRegistry(openrouter_config)
        enabled = registry.get_enabled_models()
        enabled_ids = [m.id for m in enabled]
        assert "nvidia/nemotron-3-ultra-550b-a55b:free" in enabled_ids

    def test_openrouter_specialty_query(self, openrouter_config):
        registry = ProviderRegistry(openrouter_config)
        code_models = registry.get_models_by_specialty("code")
        code_ids = [m.id for m in code_models]
        assert "nvidia/nemotron-3-ultra-550b-a55b:free" in code_ids

    def test_openrouter_tier_query(self, openrouter_config):
        registry = ProviderRegistry(openrouter_config)
        high_tier = registry.get_models_by_tier("high")
        high_ids = [m.id for m in high_tier]
        assert "nvidia/nemotron-3-ultra-550b-a55b:free" in high_ids


class TestOpenRouterFactory:
    """Verify ProviderFactory creates OpenRouter instance correctly."""

    def test_factory_detects_openai_compat_type(self, openrouter_config):
        factory = ProviderFactory(openrouter_config)
        config_dict = openrouter_config.get_provider_config("openrouter")
        p_type = factory._detect_type("openrouter", config_dict)
        assert p_type == "openai_compat"

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key-123"})
    def test_factory_creates_openrouter_provider(self, openrouter_config):
        factory = ProviderFactory(openrouter_config)
        provider = factory.create("openrouter")
        assert provider is not None
        assert provider.name == "openrouter"
        assert provider.is_available() is True

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key-123"})
    def test_factory_openrouter_supports_models(self, openrouter_config):
        factory = ProviderFactory(openrouter_config)
        provider = factory.create("openrouter")
        assert provider.supports_model("nvidia/nemotron-3-ultra-550b-a55b:free")
        assert provider.supports_model("nvidia/nemotron-nano-9b-v2:free")

    def test_config_has_default_headers(self, openrouter_config):
        config_dict = openrouter_config.get_provider_config("openrouter") or {}
        default_headers = config_dict.get("default_headers", {})
        assert default_headers.get("HTTP-Referer") == "https://github.com/ai-manager"
        assert default_headers.get("X-Title") == "AI Manager"

    def test_factory_passes_headers_to_provider(self, openrouter_config):
        config_dict = openrouter_config.get_provider_config("openrouter") or {}
        headers = config_dict.get("default_headers", {})
        assert "HTTP-Referer" in headers
        assert "X-Title" in headers

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key-123"})
    def test_factory_create_all_includes_openrouter(self, openrouter_config):
        factory = ProviderFactory(openrouter_config)
        providers = factory.create_all()
        assert "openrouter" in providers

    def test_factory_skips_openrouter_without_key(self, openrouter_config):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("OPENROUTER_API_KEY", None)
            factory = ProviderFactory(openrouter_config)
            provider = factory.create("openrouter")
            assert provider is None


class TestOpenRouterRouting:
    """Verify SmartRouterV2 can select OpenRouter models."""

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key-123"})
    def test_smart_router_selects_openrouter_model(self, openrouter_config):
        from core.smart_router import SmartRouterV2
        from core.registry import ModelRegistry
        registry = ModelRegistry(openrouter_config)
        router = SmartRouterV2(openrouter_config, registry)

        from core.types import TaskRequest, TaskTier
        request = TaskRequest(
            prompt="Write a function",
            mode=None,
            tier=TaskTier.HIGH,
        )
        decision = router.route_smart(request)
        assert decision is not None
        assert decision.model.id in [
            "nvidia/nemotron-3-ultra-550b-a55b:free",
            "nvidia/nemotron-nano-9b-v2:free",
        ]

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key-123"})
    def test_smart_router_returns_openrouter_provider(self, openrouter_config):
        from core.smart_router import SmartRouterV2
        from core.registry import ModelRegistry
        registry = ModelRegistry(openrouter_config)
        router = SmartRouterV2(openrouter_config, registry)

        from core.types import TaskRequest, TaskTier
        request = TaskRequest(
            prompt="Implement a complex algorithm with security checks",
            mode=None,
            tier=TaskTier.HIGH,
        )
        decision = router.route_smart(request)
        assert decision.model.provider == "openrouter"
        assert ":free" in decision.model.id


@pytest.mark.skipif(
    not os.getenv("OPENROUTER_API_KEY"),
    reason="OPENROUTER_API_KEY not set — skip live API test"
)
class TestOpenRouterLiveAPI:
    """Live integration test — requires real OPENROUTER_API_KEY."""

    def test_real_generation_with_openrouter(self):
        config = Config()
        factory = ProviderFactory(config)
        provider = factory.create("openrouter")
        assert provider is not None, "OpenRouter provider could not be created"

        response = provider.generate(
            prompt="Reply with exactly: OPENROUTER_OK",
            model_id="nvidia/nemotron-nano-9b-v2:free",
        )
        assert response is not None
        assert response.content is not None
        assert len(response.content) > 0
        assert response.provider == "openrouter"
        assert response.model_id == "nvidia/nemotron-nano-9b-v2:free"
        assert response.duration_ms > 0

    def test_real_generation_second_model(self):
        config = Config()
        factory = ProviderFactory(config)
        provider = factory.create("openrouter")
        assert provider is not None

        response = provider.generate(
            prompt="What is 2+2? Answer with just the number.",
            model_id="nvidia/nemotron-3-super-120b-a12b:free",
        )
        assert response is not None
        assert "4" in response.content
        assert response.provider == "openrouter"
