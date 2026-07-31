"""Provider Registry — unique source de verite pour tous les providers.

Le Registry centralise TOUTES les informations sur les providers:
- endpoint, modeles, capabilities, pricing, rate limits, health, priority
- Le Router, Benchmark, HealthMonitor, RateLimiter interrogent UNIQUEMENT le Registry
- Ajouter un provider = une entree YAML, aucune modification Python
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

from core.config import Config

logger = logging.getLogger("orchestrator.provider_registry")


@dataclass
class ProviderCapabilities:
    """Capacites d'un provider."""
    streaming: bool = False
    tool_calling: bool = False
    reasoning: bool = False
    vision: bool = False
    embedding: bool = False
    json_mode: bool = False
    system_prompt: bool = True


@dataclass
class ProviderPricing:
    """Tarification d'un provider (par 1K tokens)."""
    input_cost: float = 0.0
    output_cost: float = 0.0
    currency: str = "USD"


@dataclass
class ModelSpec:
    """Specification complete d'un modele."""
    id: str
    provider: str
    tier: str = "medium"
    rpm: int = 60
    rpd: int = 1000
    description: str = ""
    context_window: int = 128000
    max_output_tokens: int = 8192
    pricing: ProviderPricing = field(default_factory=ProviderPricing)
    specialties: list[str] = field(default_factory=list)
    roles: dict[str, int] = field(default_factory=dict)
    preferred_categories: list[str] = field(default_factory=list)
    speed_score: int = 50
    tags: list[str] = field(default_factory=list)


@dataclass
class ProviderInfo:
    """Information complete sur un provider."""
    id: str
    name: str
    endpoint: str = ""
    provider_type: str = "openai_compat"
    enabled: bool = False
    priority: int = 10
    api_key_env: str = ""
    capabilities: ProviderCapabilities = field(default_factory=ProviderCapabilities)
    models: list[ModelSpec] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    timeout_seconds: float = 30.0
    max_retries: int = 3


class ProviderRegistry:
    """Registre central — unique source de verite pour les providers et modeles.

    Usage:
        registry = ProviderRegistry(config)
        providers = registry.get_enabled_providers()
        model = registry.get_model("gemini-3.5-flash")
        caps = registry.get_capabilities("groq")
        specialties = registry.get_model_specialties("codestral-latest")
    """

    def __init__(self, config: Config):
        self._config = config
        self._providers: dict[str, ProviderInfo] = {}
        self._models: dict[str, ModelSpec] = {}
        self._load_from_config()

    def _load_from_config(self):
        """Charge tous les providers et modeles depuis la configuration YAML."""
        providers_raw = self._config.providers
        profiles_raw = self._config._raw.get("profiles", {})
        capabilities_raw = self._config._raw.get("capabilities", {})

        for provider_name, provider_cfg in providers_raw.items():
            caps_cfg = capabilities_raw.get(provider_name, {})
            capabilities = ProviderCapabilities(
                streaming=caps_cfg.get("streaming", False),
                tool_calling=caps_cfg.get("tool_calling", False),
                reasoning=caps_cfg.get("reasoning", False),
                vision=caps_cfg.get("vision", False),
                embedding=caps_cfg.get("embedding", False),
                json_mode=caps_cfg.get("json_mode", False),
                system_prompt=caps_cfg.get("system_prompt", True),
            )

            provider_type = provider_cfg.get("provider_type", "openai_compat")
            if not provider_cfg.get("base_url") and provider_type == "openai_compat":
                provider_type = "native"

            provider_info = ProviderInfo(
                id=provider_name,
                name=provider_name,
                endpoint=provider_cfg.get("base_url", ""),
                provider_type=provider_type,
                enabled=provider_cfg.get("enabled", False),
                priority=provider_cfg.get("priority", 10),
                api_key_env=provider_cfg.get("api_key_env", ""),
                capabilities=capabilities,
                tags=provider_cfg.get("tags", []),
                timeout_seconds=provider_cfg.get("timeout_seconds", 30.0),
                max_retries=provider_cfg.get("max_retries", 3),
            )

            models = []
            for model_cfg in provider_cfg.get("models", []):
                model_id = model_cfg["id"]
                profile = profiles_raw.get(model_id, {})

                pricing_cfg = model_cfg.get("pricing", profile.get("pricing", {}))
                pricing = ProviderPricing(
                    input_cost=pricing_cfg.get("input_cost", 0.0),
                    output_cost=pricing_cfg.get("output_cost", 0.0),
                    currency=pricing_cfg.get("currency", "USD"),
                )

                model_spec = ModelSpec(
                    id=model_id,
                    provider=provider_name,
                    tier=model_cfg.get("tier", "medium"),
                    rpm=model_cfg.get("rpm", 60),
                    rpd=model_cfg.get("rpd", 1000),
                    description=model_cfg.get("description", ""),
                    context_window=profile.get("max_context_tokens", model_cfg.get("context_window", 128000)),
                    max_output_tokens=profile.get("max_output_tokens", model_cfg.get("max_output_tokens", 8192)),
                    pricing=pricing,
                    specialties=profile.get("specialties", model_cfg.get("specialties", [])),
                    roles=profile.get("roles", {}),
                    preferred_categories=profile.get("preferred_categories", []),
                    speed_score=profile.get("speed_score", 50),
                    tags=model_cfg.get("tags", []),
                )
                models.append(model_spec)
                self._models[model_id] = model_spec

            provider_info.models = models
            self._providers[provider_name] = provider_info

        logger.info(
            "ProviderRegistry loaded: %d providers, %d models",
            len(self._providers), len(self._models),
        )

    # ─── Provider queries ─────────────────────────────────────────────────

    def get_provider(self, provider_id: str) -> Optional[ProviderInfo]:
        return self._providers.get(provider_id)

    def get_all_providers(self) -> list[ProviderInfo]:
        return list(self._providers.values())

    def get_enabled_providers(self) -> list[ProviderInfo]:
        return [p for p in self._providers.values() if p.enabled]

    def get_provider_by_priority(self) -> list[ProviderInfo]:
        enabled = self.get_enabled_providers()
        return sorted(enabled, key=lambda p: p.priority)

    def get_capabilities(self, provider_id: str) -> Optional[ProviderCapabilities]:
        provider = self._providers.get(provider_id)
        return provider.capabilities if provider else None

    def get_provider_type(self, provider_id: str) -> str:
        provider = self._providers.get(provider_id)
        return provider.provider_type if provider else "unknown"

    def get_endpoint(self, provider_id: str) -> str:
        provider = self._providers.get(provider_id)
        return provider.endpoint if provider else ""

    # ─── Model queries ────────────────────────────────────────────────────

    def get_model(self, model_id: str) -> Optional[ModelSpec]:
        return self._models.get(model_id)

    def get_all_models(self) -> list[ModelSpec]:
        return list(self._models.values())

    def get_enabled_models(self) -> list[ModelSpec]:
        enabled_providers = {p.id for p in self.get_enabled_providers()}
        return [m for m in self._models.values() if m.provider in enabled_providers]

    def get_models_for_provider(self, provider_id: str) -> list[ModelSpec]:
        provider = self._providers.get(provider_id)
        return provider.models if provider else []

    def get_model_specialties(self, model_id: str) -> list[str]:
        model = self._models.get(model_id)
        return model.specialties if model else []

    def get_model_roles(self, model_id: str) -> dict[str, int]:
        model = self._models.get(model_id)
        return model.roles if model else {}

    def get_model_context_window(self, model_id: str) -> int:
        model = self._models.get(model_id)
        return model.context_window if model else 0

    def get_model_speed_score(self, model_id: str) -> int:
        model = self._models.get(model_id)
        return model.speed_score if model else 50

    def get_model_pricing(self, model_id: str) -> Optional[ProviderPricing]:
        model = self._models.get(model_id)
        return model.pricing if model else None

    # ─── Routing helpers ──────────────────────────────────────────────────

    def get_models_by_specialty(self, specialty: str) -> list[ModelSpec]:
        return [m for m in self.get_enabled_models() if specialty in m.specialties]

    def get_models_by_category(self, category: str) -> list[ModelSpec]:
        return [m for m in self.get_enabled_models() if category in m.preferred_categories]

    def get_models_by_tier(self, tier: str) -> list[ModelSpec]:
        return [m for m in self.get_enabled_models() if m.tier == tier]

    def get_cheapest_models(self, limit: int = 3) -> list[ModelSpec]:
        enabled = self.get_enabled_models()
        return sorted(enabled, key=lambda m: m.pricing.input_cost + m.pricing.output_cost)[:limit]

    def get_fastest_models(self, limit: int = 3) -> list[ModelSpec]:
        enabled = self.get_enabled_models()
        return sorted(enabled, key=lambda m: m.speed_score, reverse=True)[:limit]

    def get_default_provider(self) -> str:
        by_priority = self.get_provider_by_priority()
        if by_priority:
            return by_priority[0].id
        return self._config.routing.get("default_provider", "")

    def get_default_model(self) -> str:
        default_model = self._config.routing.get("default_model", "")
        if default_model and default_model in self._models:
            return default_model
        enabled = self.get_enabled_models()
        if enabled:
            return enabled[0].id
        return ""

    # ─── Dynamic updates ──────────────────────────────────────────────────

    def set_provider_enabled(self, provider_id: str, enabled: bool):
        provider = self._providers.get(provider_id)
        if provider:
            provider.enabled = enabled
            logger.info("Provider '%s' enabled=%s", provider_id, enabled)

    def reload(self):
        """Recharge la configuration depuis le YAML."""
        self._providers.clear()
        self._models.clear()
        self._load_from_config()

    # ─── Compatibility helpers ────────────────────────────────────────────

    def get_provider_specialties(self, provider_id: str) -> list[str]:
        """Retourne les specialites agregees de tous les modeles du provider."""
        provider = self._providers.get(provider_id)
        if not provider:
            return []
        all_specs = set()
        for model in provider.models:
            all_specs.update(model.specialties)
        return list(all_specs)

    def supports_capability(self, provider_id: str, capability: str) -> bool:
        """Verifie si un provider supporte une capacite donnee."""
        caps = self.get_capabilities(provider_id)
        if not caps:
            return False
        return getattr(caps, capability, False)
