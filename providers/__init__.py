"""Provider package — expose base classes and factory function.

Adding a new provider:
1. If OpenAI-compatible: just add to models.yaml with base_url — zero code needed
2. If native SDK: create providers/<name>_provider.py with a class <Name>Provider(BaseProvider)
   The orchestrator auto-discovers it from config (provider_type: native)
"""

from providers.base import BaseProvider, ProviderError, QuotaExceededError
from providers.gemini_provider import GeminiProvider
from providers.openai_compat import OpenAICompatProvider

__all__ = [
    "BaseProvider",
    "ProviderError",
    "QuotaExceededError",
    "GeminiProvider",
    "OpenAICompatProvider",
    "create_provider",
]


def create_provider(name: str, api_key: str, config: dict, models: list):
    """Factory: create the appropriate provider based on config.

    - If provider has a base_url: creates OpenAICompatProvider
    - If provider has a dedicated module (providers/<name>_provider.py): auto-imports it
    - No hardcoded provider list — purely config-driven
    """
    base_url = config.get("base_url")
    if base_url:
        model_ids = [m.id if hasattr(m, 'id') else m for m in models]
        return OpenAICompatProvider(name, api_key, base_url, model_ids)

    # Try auto-discovery of native provider module
    try:
        import importlib
        module = importlib.import_module(f"providers.{name}_provider")
        class_name = f"{name.capitalize()}Provider"
        provider_class = getattr(module, class_name, None)
        if provider_class:
            return provider_class(api_key)
    except (ImportError, AttributeError):
        pass

    return None
