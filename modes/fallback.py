"""Mode fallback: essaie les modeles en cascade jusqu'au succes."""

import time
from typing import Callable

from core.types import (
    ModelInfo, TaskRequest, TaskResult,
    TaskStatus, OrchestrationMode,
)
from core.validator import ResponseValidator
from core.prompt_builder import PromptBuilder
from modes.base import BaseMode
from providers.base import ProviderError


class FallbackMode(BaseMode):
    def __init__(self, validator: ResponseValidator, prompt_builder: PromptBuilder):
        self._validator = validator
        self._prompt_builder = prompt_builder

    @property
    def name(self) -> str:
        return "fallback"

    def execute(
        self,
        request: TaskRequest,
        generate_fn: Callable,
        models: list[ModelInfo],
    ) -> TaskResult:
        if not models:
            return TaskResult(status=TaskStatus.FAILED, total_attempts=0)

        history = []
        start_time = time.time()
        prompt = self._prompt_builder.build(request.prompt, request.context)

        for i, model in enumerate(models):
            try:
                response = generate_fn(prompt, model)
                response.is_fallback = (i > 0)
                response.attempt = i + 1

                validation = self._validator.validate(response.content, request.prompt)
                history.append({
                    "attempt": i + 1,
                    "model": model.id,
                    "provider": model.provider,
                    "duration_ms": response.duration_ms,
                    "valid": validation.is_valid,
                    "score": validation.score,
                    "is_fallback": i > 0,
                })

                if validation.is_valid:
                    return TaskResult(
                        status=TaskStatus.SUCCESS,
                        response=response,
                        validation=validation,
                        total_attempts=i + 1,
                        total_duration_ms=(time.time() - start_time) * 1000,
                        history=history,
                        mode_used=OrchestrationMode.FALLBACK,
                    )

            except ProviderError as e:
                history.append({
                    "attempt": i + 1,
                    "model": model.id,
                    "provider": model.provider,
                    "error": str(e),
                    "is_quota": e.is_quota,
                })
                continue

        return TaskResult(
            status=TaskStatus.FAILED,
            total_attempts=len(models),
            total_duration_ms=(time.time() - start_time) * 1000,
            history=history,
            mode_used=OrchestrationMode.FALLBACK,
        )
