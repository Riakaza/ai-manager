"""Registre central des modeles et providers disponibles."""

from typing import Optional

from core.config import Config
from core.types import ModelInfo, TaskTier


class ModelRegistry:
    def __init__(self, config: Config):
        self._config = config
        self._models: dict[str, ModelInfo] = {}
        self._providers: dict[str, list[ModelInfo]] = {}
        self._usage: dict[str, int] = {}
        self._load()

    def _load(self):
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
        """Retourne la chaine de fallback en ordre de priorite."""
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
