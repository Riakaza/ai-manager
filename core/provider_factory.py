import logging
import os
import threading
from typing import Optional, Type, Dict, List, Any

from core.config import Config
from providers.base import BaseProvider

logger = logging.getLogger("orchestrator.provider_factory")


class ProviderFactory:
    """Factory that creates provider instances from configuration.

    Enables zero-code addition of new providers:
    1. Add provider config to models.yaml
    2. Set API key in environment
    3. That's it — the factory handles instantiation

    Supports:
    - OpenAI-compatible APIs (default for any provider with base_url)
    - Custom provider classes (registered via register_type)
    - Auto-detection of provider type from config
    - Validation at startup

    Usage:
        factory = ProviderFactory(config)
        factory.register_type("gemini", GeminiProvider)  # for special providers

        providers = factory.create_all()  # dict[str, BaseProvider]
        provider = factory.create("groq")  # single provider
    """

    def __init__(self, config: Config):
        self._config = config
        self._type_registry: dict[str, Type[BaseProvider]] = {}
        self._instances: dict[str, BaseProvider] = {}
        self._validation_errors: list[str] = []
        self._lock = threading.Lock()

    def register_type(self, provider_name: str, provider_class: Type[BaseProvider]) -> None:
        """Register a custom provider class for a specific provider name.

        Use this for providers that need special handling (non-OpenAI-compatible).
        Example: Gemini uses its own SDK, not OpenAI format.
        """
        self._type_registry[provider_name] = provider_class
        logger.info(f"Registered custom provider class for '{provider_name}'.")

    def create(self, provider_name: str) -> Optional[BaseProvider]:
        """Create a single provider instance.

        Returns None if:
        - Provider not in config
        - Provider disabled
        - API key missing
        - Creation fails
        """
        enabled_providers = self._config.get_enabled_providers()
        if provider_name not in enabled_providers:
            logger.warning(f"Skipping provider '{provider_name}': not enabled.")
            return None

        api_key = self._config.get_api_key(provider_name)
        if not api_key:
            env_var_name = f"{provider_name.upper()}_API_KEY"
            api_key = os.getenv(env_var_name)

        if not api_key:
            logger.warning(f"Skipping provider '{provider_name}': API key not found in config or environment.")
            return None

        config_dict = self._config.get_provider_config(provider_name) or {}
        p_type = self._detect_type(provider_name, config_dict)
        model_ids = self._get_model_ids(provider_name)

        try:
            config_dict = self._config.get_provider_config(provider_name) or {}
            timeout_seconds = config_dict.get("timeout_seconds", 30.0)

            if p_type == 'custom':
                provider_class = self._type_registry[provider_name]
                base_url = self._config.get_base_url(provider_name)

                import inspect
                try:
                    sig = inspect.signature(provider_class.__init__)
                    kwargs = {}
                    if "provider_name" in sig.parameters:
                        kwargs["provider_name"] = provider_name
                    if "api_key" in sig.parameters:
                        kwargs["api_key"] = api_key
                    if "base_url" in sig.parameters:
                        kwargs["base_url"] = base_url
                    if "model_ids" in sig.parameters:
                        kwargs["model_ids"] = model_ids
                    if "timeout_seconds" in sig.parameters:
                        kwargs["timeout_seconds"] = timeout_seconds

                    if not kwargs:
                        instance = provider_class(provider_name=provider_name, api_key=api_key, base_url=base_url, model_ids=model_ids)
                    else:
                        instance = provider_class(**kwargs)
                except Exception:
                    try:
                        instance = provider_class(provider_name=provider_name, api_key=api_key, base_url=base_url, model_ids=model_ids)
                    except TypeError:
                        instance = provider_class(provider_name=provider_name, api_key=api_key, model_ids=model_ids)

                instance.timeout_seconds = timeout_seconds
                logger.info(f"Successfully created custom provider '{provider_name}'.")
                return instance

            elif p_type == 'openai_compat':
                base_url = self._config.get_base_url(provider_name)
                if not base_url:
                    logger.error(f"Failed to create OpenAI-compatible provider '{provider_name}': base_url missing.")
                    return None
                instance = self._create_openai_compat(provider_name, api_key, base_url, model_ids)
                logger.info(f"Successfully created OpenAI-compatible provider '{provider_name}'.")
                return instance
            else:
                logger.error(f"Failed to create provider '{provider_name}': unknown provider type.")
                return None
        except Exception as e:
            logger.error(f"Error creating provider '{provider_name}': {str(e)}")
            return None

    def create_all(self) -> dict[str, BaseProvider]:
        """Create all enabled providers from config.

        Skips providers that can't be created (logs warnings).
        Returns dict of provider_name -> provider_instance.
        """
        enabled = self._config.get_enabled_providers()
        for provider_name in enabled:
            if provider_name not in self._instances:
                instance = self.create(provider_name)
                if instance:
                    self._instances[provider_name] = instance
        return {k: v for k, v in self._instances.items() if k in enabled}

    def get_provider(self, provider_name: str) -> Optional[BaseProvider]:
        """Get a previously created provider (or create on demand)."""
        with self._lock:
            if provider_name in self._instances:
                return self._instances[provider_name]
            instance = self.create(provider_name)
            if instance:
                self._instances[provider_name] = instance
            return instance

    def validate_config(self) -> list[str]:
        """Validate all provider configurations.

        Returns list of error messages (empty = all valid).
        Checks:
        - API key env var is set
        - base_url is valid (for OpenAI-compat)
        - models list is not empty
        - No duplicate model IDs across providers
        """
        errors = []
        all_providers = set(self._config.get_enabled_providers())

        if hasattr(self._config, '_config') and isinstance(self._config._config, dict):
            providers_section = self._config._config.get('providers', {})
            if isinstance(providers_section, dict):
                all_providers.update(providers_section.keys())

        for name, cfg in self._config.providers.items():
            if cfg:
                all_providers.add(name)

        seen_models = {}
        enabled_providers = set(self._config.get_enabled_providers())

        for provider_name in all_providers:
            is_enabled = provider_name in enabled_providers

            api_key = self._config.get_api_key(provider_name)
            env_var_name = f"{provider_name.upper()}_API_KEY"
            env_key = os.getenv(env_var_name)

            if not api_key and not env_key:
                if is_enabled:
                    errors.append(f"Provider '{provider_name}' is enabled but has no API key set (checked config and {env_var_name}).")
                else:
                    logger.warning(f"Provider '{provider_name}' is disabled and has no API key set.")

            if is_enabled:
                try:
                    models = self._get_model_ids(provider_name)
                    if not models:
                        errors.append(f"Provider '{provider_name}' has no models configured.")
                    else:
                        for model_id in models:
                            if model_id in seen_models:
                                errors.append(f"Duplicate model ID '{model_id}' found in both '{seen_models[model_id]}' and '{provider_name}'.")
                            else:
                                seen_models[model_id] = provider_name
                except Exception as e:
                    errors.append(f"Error reading models for provider '{provider_name}': {str(e)}")

                p_type = self._detect_type(provider_name, self._config.get_provider_config(provider_name) or {})
                if p_type == 'openai_compat':
                    base_url = self._config.get_base_url(provider_name)
                    if not base_url or not (base_url.startswith("http://") or base_url.startswith("https://")):
                        errors.append(f"Provider '{provider_name}' is OpenAI-compatible but has an invalid base_url: '{base_url}'.")

        self._validation_errors = errors
        return errors

    def get_available_providers(self) -> list[str]:
        """Get list of provider names that are enabled and have valid API keys."""
        available = []
        for name in self._config.get_enabled_providers():
            api_key = self._config.get_api_key(name) or os.getenv(f"{name.upper()}_API_KEY")
            if api_key:
                available.append(name)
        return available

    def get_validation_errors(self) -> list[str]:
        """Get errors from last validate_config() call."""
        return self._validation_errors

    def reload(self) -> dict[str, BaseProvider]:
        """Recreate all providers (e.g., after config change)."""
        with self._lock:
            self._instances.clear()
            self._validation_errors.clear()
            return self.create_all()

    def _create_openai_compat(self, provider_name: str, api_key: str, base_url: str, model_ids: list[str]) -> BaseProvider:
        """Create an OpenAI-compatible provider."""
        from providers.openai_compat import OpenAICompatProvider
        config_dict = self._config.get_provider_config(provider_name) or {}
        default_headers = config_dict.get("default_headers", {})
        timeout_seconds = config_dict.get("timeout_seconds", 30.0)
        return OpenAICompatProvider(
            provider_name=provider_name,
            api_key=api_key,
            base_url=base_url,
            model_ids=model_ids,
            default_headers=default_headers,
            timeout_seconds=timeout_seconds,
        )

    def _detect_type(self, provider_name: str, config: dict) -> str:
        """Detect provider type from config.

        Returns 'custom' if registered in type_registry,
        'openai_compat' if base_url present,
        'unknown' otherwise.
        """
        if provider_name in self._type_registry:
            return 'custom'
        base_url = (config or {}).get('base_url') or self._config.get_base_url(provider_name)
        if base_url:
            return 'openai_compat'
        return 'unknown'

    def _get_model_ids(self, provider_name: str) -> list[str]:
        """Extract model IDs from config."""
        models = self._config.get_models_for_provider(provider_name) or []
        model_ids = []
        for model in models:
            if isinstance(model, str):
                model_ids.append(model)
            elif hasattr(model, 'id'):
                model_ids.append(model.id)
            elif hasattr(model, 'model_id'):
                model_ids.append(model.model_id)
            elif isinstance(model, dict) and 'id' in model:
                model_ids.append(model['id'])
            elif isinstance(model, dict) and 'model_id' in model:
                model_ids.append(model['model_id'])
            else:
                model_ids.append(str(model))
        return model_ids
