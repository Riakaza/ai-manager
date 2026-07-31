import os
import sys
from unittest.mock import MagicMock, patch
import pytest

# Setup dynamic stubs for providers dependency resolution during tests
class MockBaseProvider:
    def __init__(self, provider_name=None, api_key=None, base_url=None, model_ids=None, **kwargs):
        self.provider_name = provider_name
        self.api_key = api_key
        self.base_url = base_url
        self.model_ids = model_ids or []

    @property
    def name(self) -> str:
        return self.provider_name or "mock"

    def generate(self, prompt: str, model_id: str, **kwargs):
        return "response"

    def is_available(self) -> bool:
        return True

    def supports_model(self, model_id: str) -> bool:
        return model_id in self.model_ids


class MockOpenAICompatProvider(MockBaseProvider):
    pass


sys.modules['providers'] = MagicMock()
sys.modules['providers.base'] = MagicMock()
sys.modules['providers.base'].BaseProvider = MockBaseProvider
sys.modules['providers.openai_compat'] = MagicMock()
sys.modules['providers.openai_compat'].OpenAICompatProvider = MockOpenAICompatProvider


class MockConfig:
    def __init__(self):
        self.enabled_providers = []
        self.provider_configs = {}
        self.api_keys = {}
        self.base_urls = {}
        self.models = {}
        self.providers = {}
        self._config = {'providers': {}}

    def get_enabled_providers(self) -> list[str]:
        return self.enabled_providers

    def get_provider_config(self, name: str) -> dict:
        return self.provider_configs.get(name)

    def get_api_key(self, provider: str) -> str:
        return self.api_keys.get(provider)

    def get_base_url(self, provider: str) -> str:
        return self.base_urls.get(provider)

    def get_models_for_provider(self, provider: str) -> list:
        return self.models.get(provider, [])


from core.provider_factory import ProviderFactory


@pytest.fixture
def mock_config():
    cfg = MockConfig()
    cfg.enabled_providers = ["groq", "gemini"]
    cfg.provider_configs = {
        "groq": {"base_url": "https://api.groq.com/v1"},
        "gemini": {}
    }
    cfg.api_keys = {
        "groq": "groq-key-123",
        "gemini": "gemini-key-123"
    }
    cfg.base_urls = {
        "groq": "https://api.groq.com/v1"
    }
    cfg.models = {
        "groq": ["llama3-8b", "llama3-70b"],
        "gemini": ["gemini-1.5-pro"]
    }
    cfg.providers = {
        "groq": {"base_url": "https://api.groq.com/v1"},
        "gemini": {}
    }
    cfg._config = {
        "providers": {
            "groq": {"base_url": "https://api.groq.com/v1"},
            "gemini": {}
        }
    }
    return cfg


def test_init(mock_config):
    factory = ProviderFactory(mock_config)
    assert factory._config == mock_config
    assert len(factory._type_registry) == 0
    assert len(factory._instances) == 0
    assert len(factory._validation_errors) == 0


def test_register_type(mock_config):
    factory = ProviderFactory(mock_config)
    factory.register_type("custom_provider", MockBaseProvider)
    assert factory._type_registry["custom_provider"] == MockBaseProvider


def test_create_openai_compat_provider(mock_config):
    factory = ProviderFactory(mock_config)
    with patch.object(factory, '_create_openai_compat', return_value=MockOpenAICompatProvider("groq")) as mock_create_compat:
        provider = factory.create("groq")
        assert provider is not None
        mock_create_compat.assert_called_once_with(
            "groq", "groq-key-123", "https://api.groq.com/v1", ["llama3-8b", "llama3-70b"]
        )


def test_create_custom_provider(mock_config):
    factory = ProviderFactory(mock_config)
    factory.register_type("gemini", MockBaseProvider)
    provider = factory.create("gemini")
    assert provider is not None
    assert isinstance(provider, MockBaseProvider)
    assert provider.provider_name == "gemini"
    assert provider.api_key == "gemini-key-123"


def test_create_disabled_provider_returns_none(mock_config):
    factory = ProviderFactory(mock_config)
    mock_config.enabled_providers.remove("groq")
    provider = factory.create("groq")
    assert provider is None


def test_create_missing_api_key_returns_none(mock_config):
    factory = ProviderFactory(mock_config)
    mock_config.api_keys["groq"] = None
    with patch('os.getenv', return_value=None):
        provider = factory.create("groq")
        assert provider is None


def test_create_all_enabled(mock_config):
    factory = ProviderFactory(mock_config)
    factory.register_type("gemini", MockBaseProvider)
    with patch.object(factory, '_create_openai_compat', return_value=MockOpenAICompatProvider("groq")):
        providers = factory.create_all()
        assert "groq" in providers
        assert "gemini" in providers
        assert len(providers) == 2


def test_create_all_skips_disabled(mock_config):
    factory = ProviderFactory(mock_config)
    mock_config.enabled_providers = ["gemini"]
    factory.register_type("gemini", MockBaseProvider)
    providers = factory.create_all()
    assert "groq" not in providers
    assert "gemini" in providers


def test_get_provider_lazy_creation(mock_config):
    factory = ProviderFactory(mock_config)
    factory.register_type("gemini", MockBaseProvider)
    assert "gemini" not in factory._instances
    provider = factory.get_provider("gemini")
    assert provider is not None
    assert "gemini" in factory._instances


def test_get_provider_cached(mock_config):
    factory = ProviderFactory(mock_config)
    factory.register_type("gemini", MockBaseProvider)
    p1 = factory.get_provider("gemini")
    p2 = factory.get_provider("gemini")
    assert p1 is p2


def test_validate_config_valid(mock_config):
    factory = ProviderFactory(mock_config)
    factory.register_type("gemini", MockBaseProvider)
    errors = factory.validate_config()
    assert len(errors) == 0


def test_validate_config_missing_key(mock_config):
    factory = ProviderFactory(mock_config)
    mock_config.api_keys["groq"] = None
    with patch('os.getenv', return_value=None):
        errors = factory.validate_config()
        assert any("no API key set" in err for err in errors)


def test_validate_config_empty_models(mock_config):
    factory = ProviderFactory(mock_config)
    factory.register_type("gemini", MockBaseProvider)
    mock_config.models["groq"] = []
    errors = factory.validate_config()
    assert any("has no models configured" in err for err in errors)


def test_validate_config_duplicate_models(mock_config):
    factory = ProviderFactory(mock_config)
    factory.register_type("gemini", MockBaseProvider)
    mock_config.models["groq"] = ["llama3-8b"]
    mock_config.models["gemini"] = ["llama3-8b"]
    errors = factory.validate_config()
    assert any("Duplicate model ID" in err for err in errors)


def test_get_available_providers(mock_config):
    factory = ProviderFactory(mock_config)
    available = factory.get_available_providers()
    assert "groq" in available
    assert "gemini" in available

    mock_config.api_keys["groq"] = None
    with patch('os.getenv', return_value=None):
        available_after = factory.get_available_providers()
        assert "groq" not in available_after
        assert "gemini" in available_after


def test_reload_recreates(mock_config):
    factory = ProviderFactory(mock_config)
    factory.register_type("gemini", MockBaseProvider)
    with patch.object(factory, '_create_openai_compat', return_value=MockOpenAICompatProvider("groq")):
        factory.create_all()
        assert len(factory._instances) == 2

        recreated = factory.reload()
        assert len(recreated) == 2
        assert len(factory._instances) == 2


def test_detect_type_custom(mock_config):
    factory = ProviderFactory(mock_config)
    factory.register_type("gemini", MockBaseProvider)
    assert factory._detect_type("gemini", {}) == "custom"


def test_detect_type_openai_compat(mock_config):
    factory = ProviderFactory(mock_config)
    assert factory._detect_type("groq", {"base_url": "https://api.groq.com/v1"}) == "openai_compat"


def test_detect_type_unknown(mock_config):
    factory = ProviderFactory(mock_config)
    assert factory._detect_type("unknown_provider", {}) == "unknown"
