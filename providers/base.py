"""Interface de base pour tous les providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from core.types import ModelResponse


class BaseProvider(ABC):
    """Chaque provider (Gemini, Qwen, DeepSeek, GLM...) implemente cette interface."""

    def __init__(self, timeout_seconds: float = 30.0):
        self._timeout_seconds = timeout_seconds

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @timeout_seconds.setter
    def timeout_seconds(self, value: float):
        self._timeout_seconds = value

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
    def __init__(self, provider: str, model_id: str, message: str, is_quota: bool = False, is_timeout: bool = False):
        self.provider = provider
        self.model_id = model_id
        self.is_quota = is_quota
        self.is_timeout = is_timeout
        super().__init__(f"[{provider}/{model_id}] {message}")


class ProviderTimeoutError(ProviderError):
    """Timeout lors d'un appel provider."""
    def __init__(self, provider: str, model_id: str, timeout_seconds: float):
        super().__init__(
            provider, model_id,
            f"Request timed out after {timeout_seconds}s",
            is_timeout=True,
        )


class QuotaExceededError(ProviderError):
    """Quota depasse pour un modele."""
    def __init__(self, provider: str, model_id: str):
        super().__init__(provider, model_id, "Quota exceeded", is_quota=True)
