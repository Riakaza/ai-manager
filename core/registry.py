"""Model Registry — facade over ProviderRegistry for backward compatibility.

All model/provider data comes from ProviderRegistry (the single source of truth).
This class adapts ProviderRegistry's ModelSpec to the simpler ModelInfo type
used by older components (router, collaboration, observability, cost_optimizer).
"""

from typing import Optional

from core.config import Config
from core.types import ModelInfo, TaskTier


class ModelRegistry:
    def __init__(self, config: Config, provider_registry=None):
        self._config = config
        self._provider_registry = provider_registry
        self._models: dict[str, ModelInfo] = {}
        self._providers: dict[str, list[ModelInfo]] = {}
        self._usage: dict[str, int] = {}
        self._load()

    def _load(self):
        if self._provider_registry:
            for model_spec in self._provider_registry.get_enabled_models():
                info = ModelInfo(
                    id=model_spec.id,
                    provider=model_spec.provider,
                    tier=TaskTier(model_spec.tier),
                    rpm=model_spec.rpm,
                    rpd=model_spec.rpd,
                    description=model_spec.description,
                )
                self._models[info.id] = info
                self._usage[info.id] = 0
                if info.provider not in self._providers:
                    self._providers[info.provider] = []
                self._providers[info.provider].append(info)
        else:
            for provider in self._config.get_enabled_providers():
                models = self._config.get_models_for_provider(provider)
                self._providers[provider] = models
                for m in models:
                    self._models[m.id] = m
                    self._usage[m.id] = 0

    def get_model(self, model_id: str) -> Optional[ModelInfo]:
        return self._models.get(model_id)

    def get_models_by_tier(self, tier: TaskTier) -> list[ModelInfo]:
        return [m for m in self._models.values() if m.tier == tier]

    def get_models_by_provider(self, provider: str) -> list[ModelInfo]:
        return self._providers.get(provider, [])

    def get_all_models(self) -> list[ModelInfo]:
        return list(self._models.values())

    def get_fallback_chain(self, starting_model: str) -> list[ModelInfo]:
        start = self._models.get(starting_model)
        if not start:
            return list(self._models.values())

        chain = [start]
        same_provider = [
            m for m in self._providers.get(start.provider, [])
            if m.id != starting_model
        ]
        chain.extend(same_provider)

        for provider, models in self._providers.items():
            if provider != start.provider:
                chain.extend(models)

        return chain

    def record_usage(self, model_id: str):
        self._usage[model_id] = self._usage.get(model_id, 0) + 1

    def get_usage(self, model_id: str) -> int:
        return self._usage.get(model_id, 0)

    def is_quota_likely_exceeded(self, model_id: str) -> bool:
        model = self._models.get(model_id)
        if not model:
            return False
        return self._usage.get(model_id, 0) >= model.rpd

    def reload(self):
        self._models.clear()
        self._providers.clear()
        self._load()
