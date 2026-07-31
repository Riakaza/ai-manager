"""Mode specialisation: chaque modele gere un aspect de la tache."""

import time
from typing import Callable

from core.types import (
    ModelInfo, TaskRequest, TaskResult,
    TaskStatus, OrchestrationMode, ModelResponse,
)
from core.validator import ResponseValidator
from core.prompt_builder import PromptBuilder
from modes.base import BaseMode
from providers.base import ProviderError


class SpecializationMode(BaseMode):
    def __init__(self, validator: ResponseValidator, prompt_builder: PromptBuilder):
        self._validator = validator
        self._prompt_builder = prompt_builder

    @property
    def name(self) -> str:
        return "specialization"

    def execute(
        self,
        request: TaskRequest,
        generate_fn: Callable,
        models: list[ModelInfo],
    ) -> TaskResult:
        if not models:
            return TaskResult(status=TaskStatus.FAILED, total_attempts=0)

        subtasks = self._split_task(request)
        if len(subtasks) == 1 or len(models) == 1:
            from modes.sequential import SequentialMode
            fallback = SequentialMode(self._validator, self._prompt_builder)
            return fallback.execute(request, generate_fn, models)

        history = []
        start_time = time.time()
        results = []

        for i, subtask in enumerate(subtasks):
            model = models[i % len(models)]
            prompt = self._prompt_builder.build(subtask, request.context)
            try:
                response = generate_fn(prompt, model)
                results.append(response.content)
                history.append({
                    "subtask": subtask[:80],
                    "model": model.id,
                    "duration_ms": response.duration_ms,
                    "success": True,
                })
            except ProviderError as e:
                history.append({
                    "subtask": subtask[:80],
                    "model": model.id,
                    "error": str(e),
                    "success": False,
                })

        if not results:
            return TaskResult(
                status=TaskStatus.FAILED,
                total_attempts=len(subtasks),
                total_duration_ms=(time.time() - start_time) * 1000,
                history=history,
                mode_used=OrchestrationMode.SPECIALIZATION,
            )

        combined = "\n\n# ---\n\n".join(results)
        final_response = ModelResponse(
            content=combined,
            model_id="combined",
            provider="multi",
            duration_ms=(time.time() - start_time) * 1000,
        )

        validation = self._validator.validate(combined, request.prompt)

        return TaskResult(
            status=TaskStatus.SUCCESS if validation.is_valid else TaskStatus.FAILED,
            response=final_response,
            validation=validation,
            total_attempts=len(subtasks),
            total_duration_ms=(time.time() - start_time) * 1000,
            history=history,
            mode_used=OrchestrationMode.SPECIALIZATION,
        )

    def _split_task(self, request: TaskRequest) -> list[str]:
        """Decoupe la tache en sous-taches basiques."""
        parts = request.metadata.get("subtasks")
        if parts:
            return parts

        prompt = request.prompt
        if "\n" in prompt and len(prompt.split("\n")) > 2:
            lines = [l.strip() for l in prompt.split("\n") if l.strip()]
            if len(lines) >= 2:
                return lines

        return [prompt]
