"""Mode sequentiel: un modele genere, validation, retry si echec."""

import time
from typing import Callable

from core.types import (
    ModelInfo, ModelResponse, TaskRequest, TaskResult,
    TaskStatus, ValidationResult, OrchestrationMode,
)
from core.validator import ResponseValidator
from core.prompt_builder import PromptBuilder
from modes.base import BaseMode
from providers.base import ProviderError


class SequentialMode(BaseMode):
    def __init__(self, validator: ResponseValidator, prompt_builder: PromptBuilder):
        self._validator = validator
        self._prompt_builder = prompt_builder

    @property
    def name(self) -> str:
        return "sequential"

    def execute(
        self,
        request: TaskRequest,
        generate_fn: Callable,
        models: list[ModelInfo],
    ) -> TaskResult:
        if not models:
            return TaskResult(status=TaskStatus.FAILED, total_attempts=0)

        primary = models[0]
        history = []
        start_time = time.time()
        last_response = None
        last_validation = None

        prompt = self._prompt_builder.build(request.prompt, request.context)

        for attempt in range(1, request.max_retries + 1):
            try:
                response = generate_fn(prompt, primary)
                response.attempt = attempt
                last_response = response

                validation = self._validator.validate(response.content, request.prompt)
                last_validation = validation

                history.append({
                    "attempt": attempt,
                    "model": primary.id,
                    "provider": primary.provider,
                    "duration_ms": response.duration_ms,
                    "valid": validation.is_valid,
                    "score": validation.score,
                    "errors": validation.errors,
                })

                if validation.is_valid:
                    return TaskResult(
                        status=TaskStatus.SUCCESS,
                        response=response,
                        validation=validation,
                        total_attempts=attempt,
                        total_duration_ms=(time.time() - start_time) * 1000,
                        history=history,
                        mode_used=OrchestrationMode.SEQUENTIAL,
                    )

                if attempt < request.max_retries:
                    prompt = self._prompt_builder.build_improvement(
                        request.prompt, response.content, validation.errors
                    )

            except ProviderError as e:
                history.append({
                    "attempt": attempt,
                    "model": primary.id,
                    "error": str(e),
                })
                if e.is_quota:
                    break

        return TaskResult(
            status=TaskStatus.FAILED,
            response=last_response,
            validation=last_validation,
            total_attempts=len(history),
            total_duration_ms=(time.time() - start_time) * 1000,
            history=history,
            mode_used=OrchestrationMode.SEQUENTIAL,
        )
