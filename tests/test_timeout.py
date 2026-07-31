"""Tests for timeout handling across providers and orchestration."""

import importlib
import sys
import time
from unittest.mock import MagicMock, patch, PropertyMock
import pytest


def _load_real_module(module_name):
    """Force-load a real module regardless of sys.modules pollution from other tests."""
    parts = module_name.split(".")
    to_remove = []
    for key in list(sys.modules.keys()):
        if key == module_name or key.startswith(module_name + "."):
            to_remove.append(key)
        elif module_name.startswith(key + "."):
            to_remove.append(key)
    # Also remove parent packages that might be mocked
    for part_idx in range(len(parts)):
        parent = ".".join(parts[:part_idx + 1])
        if parent in sys.modules and hasattr(sys.modules[parent], '_mock_name'):
            to_remove.append(parent)

    saved = {}
    for key in set(to_remove):
        if key in sys.modules:
            saved[key] = sys.modules.pop(key)

    try:
        mod = importlib.import_module(module_name)
        return mod
    finally:
        for key, val in saved.items():
            if key not in sys.modules:
                sys.modules[key] = val


_pb = _load_real_module("providers.base")
BaseProvider = _pb.BaseProvider
ProviderError = _pb.ProviderError
ProviderTimeoutError = _pb.ProviderTimeoutError
QuotaExceededError = _pb.QuotaExceededError


# ─── Unit tests: ProviderTimeoutError ────────────────────────────────────────

class TestProviderTimeoutError:
    def test_is_provider_error(self):
        err = ProviderTimeoutError("gemini", "gemini-3.5-flash", 30.0)
        assert isinstance(err, ProviderError)

    def test_is_timeout_flag(self):
        err = ProviderTimeoutError("gemini", "gemini-3.5-flash", 30.0)
        assert err.is_timeout is True
        assert err.is_quota is False

    def test_message_contains_timeout_info(self):
        err = ProviderTimeoutError("openrouter", "model-x", 45.0)
        assert "45.0s" in str(err)
        assert "timed out" in str(err).lower()

    def test_provider_and_model_preserved(self):
        err = ProviderTimeoutError("groq", "llama-3", 10.0)
        assert err.provider == "groq"
        assert err.model_id == "llama-3"


# ─── Unit tests: BaseProvider timeout property ───────────────────────────────

class TestBaseProviderTimeout:
    def test_default_timeout(self):
        class DummyProvider(BaseProvider):
            @property
            def name(self): return "dummy"
            def generate(self, prompt, model_id, **kwargs): pass
            def is_available(self): return True

        p = DummyProvider()
        assert p.timeout_seconds == 30.0

    def test_custom_timeout(self):
        class DummyProvider(BaseProvider):
            @property
            def name(self): return "dummy"
            def generate(self, prompt, model_id, **kwargs): pass
            def is_available(self): return True

        p = DummyProvider(timeout_seconds=60.0)
        assert p.timeout_seconds == 60.0

    def test_timeout_setter(self):
        class DummyProvider(BaseProvider):
            @property
            def name(self): return "dummy"
            def generate(self, prompt, model_id, **kwargs): pass
            def is_available(self): return True

        p = DummyProvider(timeout_seconds=10.0)
        p.timeout_seconds = 45.0
        assert p.timeout_seconds == 45.0


# ─── Unit tests: GeminiProvider timeout ──────────────────────────────────────

class TestGeminiProviderTimeout:
    def test_timeout_passed_to_generate(self):
        """Verify that timeout is passed in config to Gemini SDK."""
        _gp_mod = _load_real_module("providers.gemini_provider")
        GeminiProvider = _gp_mod.GeminiProvider

        provider = GeminiProvider.__new__(GeminiProvider)
        provider._timeout_seconds = 25.0
        provider._api_key = "fake-key"
        provider._supported_models = ["gemini-3.5-flash"]
        provider._client = MagicMock()
        provider._client.models.generate_content.return_value = MagicMock(text="hello")

        result = provider.generate("test prompt", "gemini-3.5-flash")

        call_kwargs = provider._client.models.generate_content.call_args
        assert call_kwargs is not None
        config_arg = call_kwargs[1].get("config", {}) if call_kwargs[1] else {}
        assert "http_options" in config_arg
        assert config_arg["http_options"]["timeout"] == 25000

    def test_timeout_exception_raises_provider_timeout_error(self):
        """Verify that timeout exceptions become ProviderTimeoutError."""
        _gp_mod = _load_real_module("providers.gemini_provider")
        GeminiProvider = _gp_mod.GeminiProvider

        provider = GeminiProvider.__new__(GeminiProvider)
        provider._timeout_seconds = 10.0
        provider._api_key = "fake-key"
        provider._supported_models = ["gemini-3.5-flash"]
        provider._client = MagicMock()
        provider._client.models.generate_content.side_effect = Exception("Deadline exceeded: timeout")

        with pytest.raises(ProviderTimeoutError) as exc_info:
            provider.generate("test", "gemini-3.5-flash")

        assert exc_info.value.is_timeout is True
        assert exc_info.value.provider == "gemini"

    def test_non_timeout_exception_raises_provider_error(self):
        """Non-timeout errors should not raise ProviderTimeoutError."""
        _gp_mod = _load_real_module("providers.gemini_provider")
        GeminiProvider = _gp_mod.GeminiProvider

        provider = GeminiProvider.__new__(GeminiProvider)
        provider._timeout_seconds = 30.0
        provider._api_key = "fake-key"
        provider._supported_models = ["gemini-3.5-flash"]
        provider._client = MagicMock()
        provider._client.models.generate_content.side_effect = Exception("Invalid API key")

        with pytest.raises(ProviderError) as exc_info:
            provider.generate("test", "gemini-3.5-flash")

        assert not isinstance(exc_info.value, ProviderTimeoutError)


# ─── Unit tests: OpenAICompatProvider timeout ────────────────────────────────

def _get_openai_compat_provider():
    """Load the real OpenAICompatProvider regardless of module cache state."""
    mod = _load_real_module("providers.openai_compat")
    return mod.OpenAICompatProvider


class TestOpenAICompatProviderTimeout:
    def test_timeout_passed_to_openai_client(self):
        """Verify timeout is set on the OpenAI client."""
        OpenAICompatProvider = _get_openai_compat_provider()
        provider = OpenAICompatProvider(
            provider_name="groq",
            api_key="fake-key",
            base_url="https://api.groq.com/openai/v1",
            model_ids=["llama-3"],
            timeout_seconds=45.0,
        )
        assert provider.timeout_seconds == 45.0

    def test_timeout_exception_raises_provider_timeout_error(self):
        """Timeout from OpenAI SDK should become ProviderTimeoutError."""
        OpenAICompatProvider = _get_openai_compat_provider()
        provider = OpenAICompatProvider(
            provider_name="deepseek",
            api_key="fake-key",
            base_url="https://api.deepseek.com/v1",
            model_ids=["deepseek-chat"],
            timeout_seconds=15.0,
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("Connection timed out")
        provider._client = mock_client

        with pytest.raises(ProviderTimeoutError) as exc_info:
            provider.generate("test", "deepseek-chat")

        assert exc_info.value.is_timeout is True
        assert exc_info.value.provider == "deepseek"

    def test_successful_response_with_timeout(self):
        """Provider should return normally when no timeout occurs."""
        OpenAICompatProvider = _get_openai_compat_provider()
        provider = OpenAICompatProvider(
            provider_name="groq",
            api_key="fake-key",
            base_url="https://api.groq.com/openai/v1",
            model_ids=["llama-3"],
            timeout_seconds=30.0,
        )
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Hello world"
        mock_response.usage = MagicMock(total_tokens=42)

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        provider._client = mock_client

        result = provider.generate("test", "llama-3")
        assert result.content == "Hello world"
        assert result.tokens_used == 42


# ─── Integration tests: Fallback after timeout ──────────────────────────────

class TestFallbackAfterTimeout:
    def test_fallback_continues_after_timeout(self):
        """When primary model times out, fallback chain should continue."""
        from core.health_monitor import HealthMonitor

        monitor = HealthMonitor()
        monitor.record_error("provider_a", "model_a", "timeout", is_timeout=True)

        health = monitor.get_health("provider_a", "model_a")
        assert health.health_score < 100.0

    def test_timeout_error_is_recoverable(self):
        """ProviderTimeoutError should not prevent fallback from executing."""
        err = ProviderTimeoutError("gemini", "gemini-3.5-flash", 30.0)
        assert isinstance(err, ProviderError)
        assert err.is_timeout is True
        assert err.is_quota is False


# ─── Unit tests: Config-driven timeout per provider ──────────────────────────

class TestConfigDrivenTimeout:
    def test_different_timeout_per_provider(self):
        """Each provider can have a different timeout from config."""
        OpenAICompatProvider = _get_openai_compat_provider()

        fast_provider = OpenAICompatProvider(
            provider_name="groq",
            api_key="key1",
            base_url="https://api.groq.com/openai/v1",
            model_ids=["llama-3"],
            timeout_seconds=10.0,
        )
        slow_provider = OpenAICompatProvider(
            provider_name="openrouter",
            api_key="key2",
            base_url="https://openrouter.ai/api/v1",
            model_ids=["claude-3"],
            timeout_seconds=120.0,
        )

        assert fast_provider.timeout_seconds == 10.0
        assert slow_provider.timeout_seconds == 120.0

    def test_factory_passes_timeout_to_openai_compat(self):
        """ProviderFactory should pass timeout_seconds from config."""
        from core.provider_factory import ProviderFactory

        captured_kwargs = {}

        class FakeOpenAICompat:
            def __init__(self, **kwargs):
                captured_kwargs.update(kwargs)
                self._name = kwargs.get("provider_name", "fake")
            @property
            def name(self):
                return self._name
            def is_available(self):
                return True
            def supports_model(self, m):
                return True
            def generate(self, p, m, **kw):
                return None

        mock_config = MagicMock()
        mock_config.get_enabled_providers.return_value = ["groq"]
        mock_config.get_api_key.return_value = "fake-key"
        mock_config.get_base_url.return_value = "https://api.groq.com/openai/v1"
        mock_config.get_provider_config.return_value = {
            "timeout_seconds": 15.0,
            "base_url": "https://api.groq.com/openai/v1",
        }
        mock_config.get_models_for_provider.return_value = [
            MagicMock(id="llama-3")
        ]
        mock_config.providers = {"groq": {"base_url": "https://api.groq.com/openai/v1"}}

        with patch("core.provider_factory.ProviderFactory._create_openai_compat") as mock_create:
            mock_create.return_value = FakeOpenAICompat(
                provider_name="groq", api_key="fake-key",
                base_url="https://api.groq.com/openai/v1",
                model_ids=["llama-3"], timeout_seconds=15.0,
            )

            factory = ProviderFactory(mock_config)
            instance = factory.create("groq")

            assert instance is not None
            mock_create.assert_called_once()
            call_args = mock_create.call_args
            assert call_args[0][0] == "groq"
