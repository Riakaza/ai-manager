"""Interface de base pour tous les providers."""

from abc import ABC, abstractmethod
from typing import Optional

from core.types import ModelResponse


class BaseProvider(ABC):
    """Chaque provider (Gemini, Qwen, DeepSeek, GLM...) implemente cette interface."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def generate(self, prompt: str, model_id: str, **kwargs) -> ModelResponse:
        """Genere une reponse. Leve une exception en cas d'erreur."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Verifie si le provider est utilisable (cle API presente, etc)."""
        ...

    def supports_model(self, model_id: str) -> bool:
        """Verifie si ce provider gere ce modele."""
        return False


class ProviderError(Exception):
    """Erreur specifique a un provider."""
    def __init__(self, provider: str, model_id: str, message: str, is_quota: bool = False):
        self.provider = provider
        self.model_id = model_id
        self.is_quota = is_quota
        super().__init__(f"[{provider}/{model_id}] {message}")


class QuotaExceededError(ProviderError):
    """Quota depasse pour un modele."""
    def __init__(self, provider: str, model_id: str):
        super().__init__(provider, model_id, "Quota exceeded", is_quota=True)
