"""Chargement et gestion de la configuration."""

import os
from pathlib import Path
from typing import Optional

import yaml

from core.types import ModelInfo, TaskTier

CONFIG_DIR = Path(__file__).parent.parent / "config"
DEFAULT_CONFIG = CONFIG_DIR / "models.yaml"


class Config:
    def __init__(self, config_path: Optional[str] = None):
        path = Path(config_path) if config_path else DEFAULT_CONFIG
        with open(path, "r", encoding="utf-8") as f:
            self._raw = yaml.safe_load(f)

        self.providers = self._raw.get("providers", {})
        self.routing = self._raw.get("routing", {})
        self.fallback = self._raw.get("fallback", {})
        self.validation = self._raw.get("validation", {})
        self.modes = self._raw.get("modes", {})
        self.logging = self._raw.get("logging", {})

    def get_enabled_providers(self) -> list[str]:
        return [
            name for name, cfg in self.providers.items()
            if cfg.get("enabled", False)
        ]

    def get_provider_config(self, name: str) -> dict:
        return self.providers.get(name, {})

    def get_models_for_provider(self, provider: str) -> list[ModelInfo]:
        cfg = self.providers.get(provider, {})
        models = []
        for m in cfg.get("models", []):
            models.append(ModelInfo(
                id=m["id"],
                provider=provider,
                tier=TaskTier(m.get("tier", "medium")),
                rpm=m.get("rpm", 0),
                rpd=m.get("rpd", 0),
                description=m.get("description", ""),
            ))
        return models

    def get_api_key(self, provider: str) -> Optional[str]:
        cfg = self.providers.get(provider, {})
        env_var = cfg.get("api_key_env", "")
        return os.getenv(env_var) if env_var else None

    def get_base_url(self, provider: str) -> Optional[str]:
        return self.providers.get(provider, {}).get("base_url")

    def get_default_provider(self) -> str:
        configured = self.routing.get("default_provider", "")
        if configured:
            return configured
        enabled = self.get_enabled_providers()
        return enabled[0] if enabled else ""

    def get_default_model(self) -> str:
        configured = self.routing.get("default_model", "")
        if configured:
            return configured
        enabled = self.get_enabled_providers()
        if enabled:
            models = self.get_models_for_provider(enabled[0])
            if models:
                return models[0].id
        return ""

    def get_task_rules(self) -> list[dict]:
        return self.routing.get("task_rules", [])

    def get_fallback_config(self) -> dict:
        return self.fallback

    def get_validation_config(self) -> dict:
        return self.validation

    @property
    def max_retries(self) -> int:
        return self.fallback.get("max_retries", 3)

    @property
    def retry_delay_ms(self) -> int:
        return self.fallback.get("retry_delay_ms", 1000)
