"""Interface de base pour les modes d'orchestration."""

from abc import ABC, abstractmethod
from typing import Callable

from core.types import TaskRequest, TaskResult, ModelInfo


class BaseMode(ABC):
    """Chaque mode definit comment les modeles cooperent."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def execute(
        self,
        request: TaskRequest,
        generate_fn: Callable,
        models: list[ModelInfo],
    ) -> TaskResult:
        """
        Execute la tache selon la logique du mode.
        generate_fn(prompt, model_info) -> ModelResponse
        """
        ...
