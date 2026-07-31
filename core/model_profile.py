"""Model Profile system for AI Manager V15.

Manages rich profiles for AI models: competences par role, specialites,
disponibilite, cout, vitesse. Le registry auto-cree des profils par defaut
pour les modeles sans profil explicite dans la configuration.
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict

from core.types import TaskTier, ModelInfo
from core.config import Config
from core.memory import PerformanceMemory

logger = logging.getLogger("orchestrator.model_profile")

VALID_ROLES = {
    "code_generation", "debugging", "architecture", "reasoning", "writing",
    "frontend", "backend", "sql", "tests", "security", "devops", "documentation"
}


@dataclass
class ModelProfile:
    model_id: str
    provider: str
    version: str = "1.0"
    estimated_cost_per_1k_tokens: float = 0.0
    speed_score: int = 50
    max_context_tokens: int = 8192
    specialties: List[str] = field(default_factory=list)
    roles: Dict[str, float] = field(default_factory=dict)
    preferred_categories: List[str] = field(default_factory=list)
    availability: float = 1.0
    tier: TaskTier = TaskTier.MEDIUM
    description: str = ""

    def __post_init__(self):
        self.availability = max(0.0, min(1.0, float(self.availability)))
        self.speed_score = max(1, min(100, int(self.speed_score)))


class ModelProfileRegistry:
    """Registry des profils de modeles.

    Charge les profils depuis la section 'profiles' du yaml (optionnelle),
    et auto-cree des profils par defaut pour tous les modeles detectes.
    """

    def __init__(self, config: Config, memory: Optional[PerformanceMemory] = None):
        self.config = config
        self.memory = memory
        self._profiles: Dict[str, ModelProfile] = {}

        raw_profiles = config._raw.get("profiles", {}) if hasattr(config, "_raw") else {}

        for provider in config.providers.keys():
            models = config.get_models_for_provider(provider)
            for model_info in models:
                if model_info.id in raw_profiles:
                    data = dict(raw_profiles[model_info.id])
                    if "tier" in data and isinstance(data["tier"], str):
                        data["tier"] = TaskTier(data["tier"])
                    try:
                        self._profiles[model_info.id] = ModelProfile(**data)
                        logger.debug("Loaded explicit profile for %s", model_info.id)
                    except TypeError as exc:
                        logger.warning("Failed to load profile for %s: %s — using default", model_info.id, exc)
                        self._profiles[model_info.id] = self.create_default_profile(model_info)
                else:
                    self._profiles[model_info.id] = self.create_default_profile(model_info)
                    logger.debug("Auto-created default profile for %s", model_info.id)

    def create_default_profile(self, model_info: ModelInfo) -> ModelProfile:
        """Cree un profil par defaut a partir d'un ModelInfo."""
        speed_by_tier = {
            TaskTier.HIGH: 60,
            TaskTier.MEDIUM: 75,
            TaskTier.LOW: 90,
        }
        speed = speed_by_tier.get(model_info.tier, 70)
        return ModelProfile(
            model_id=model_info.id,
            provider=model_info.provider,
            speed_score=speed,
            tier=model_info.tier,
            description=model_info.description,
            roles={role: 50.0 for role in VALID_ROLES},
        )

    def get_profile(self, model_id: str) -> Optional[ModelProfile]:
        """Retourne le profil d'un modele, ou None s'il n'existe pas."""
        return self._profiles.get(model_id)

    def get_profiles_by_role(self, role: str, min_competence: float = 50.0) -> List[ModelProfile]:
        """Retourne les profils ayant une competence >= min pour ce role."""
        return [
            p for p in self._profiles.values()
            if p.roles.get(role, 0.0) >= min_competence
        ]

    def get_profiles_by_specialty(self, specialty: str) -> List[ModelProfile]:
        """Retourne les profils ayant cette specialite."""
        return [p for p in self._profiles.values() if specialty in p.specialties]

    def get_all_profiles(self) -> List[ModelProfile]:
        """Retourne tous les profils enregistres."""
        return list(self._profiles.values())

    def enrich_from_history(self, model_id: str) -> None:
        """Met a jour le profil avec les donnees historiques de PerformanceMemory."""
        if not self.memory:
            return
        stats = self.memory.get_model_stats(model_id)
        if not stats:
            logger.debug("No history found for %s", model_id)
            return
        profile = self.get_profile(model_id)
        if profile:
            profile.speed_score = max(1, min(100, int(stats.speed_score)))
            profile.availability = max(0.0, min(1.0, float(stats.reliability)))
            logger.info(
                "Enriched profile %s: speed_score=%d, availability=%.3f",
                model_id, profile.speed_score, profile.availability,
            )

    def to_json(self, model_id: str) -> str:
        """Serialise un profil en JSON. Retourne '{}' si le profil n'existe pas."""
        profile = self.get_profile(model_id)
        if not profile:
            return "{}"
        data = asdict(profile)
        data["tier"] = profile.tier.value
        return json.dumps(data)
