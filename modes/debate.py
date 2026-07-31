"""Mode debat: proposition -> contradiction -> synthese."""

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


class DebateMode(BaseMode):
    def __init__(self, validator: ResponseValidator, prompt_builder: PromptBuilder):
        self._validator = validator
        self._prompt_builder = prompt_builder

    @property
    def name(self) -> str:
        return "debate"

    def execute(
        self,
        request: TaskRequest,
        generate_fn: Callable,
        models: list[ModelInfo],
    ) -> TaskResult:
        if len(models) < 2:
            from modes.sequential import SequentialMode
            fallback = SequentialMode(self._validator, self._prompt_builder)
            return fallback.execute(request, generate_fn, models)

        proposer = models[0]
        critic = models[1]
        synthesizer = models[0]

        history = []
        start_time = time.time()

        # Phase 1: Proposition
        proposal_prompt = self._prompt_builder.build_debate_proposal(request.prompt, request.context)
        try:
            proposal = generate_fn(proposal_prompt, proposer)
            history.append({
                "phase": "proposal",
                "model": proposer.id,
                "duration_ms": proposal.duration_ms,
            })
        except ProviderError as e:
            return TaskResult(
                status=TaskStatus.FAILED,
                total_attempts=1,
                total_duration_ms=(time.time() - start_time) * 1000,
                history=[{"phase": "proposal", "error": str(e)}],
                mode_used=OrchestrationMode.DEBATE,
            )

        # Phase 2: Critique
        counter_prompt = self._prompt_builder.build_debate_counter(request.prompt, proposal.content)
        try:
            critique = generate_fn(counter_prompt, critic)
            history.append({
                "phase": "critique",
                "model": critic.id,
                "duration_ms": critique.duration_ms,
            })
        except ProviderError as e:
            # Si le critique echoue, on retourne la proposition directement
            validation = self._validator.validate(proposal.content, request.prompt)
            return TaskResult(
                status=TaskStatus.SUCCESS if validation.is_valid else TaskStatus.FAILED,
                response=proposal,
                validation=validation,
                total_attempts=2,
                total_duration_ms=(time.time() - start_time) * 1000,
                history=history,
                mode_used=OrchestrationMode.DEBATE,
            )

        # Phase 3: Synthese
        synthesis_prompt = self._prompt_builder.build_debate_synthesis(
            request.prompt, proposal.content, critique.content
        )
        try:
            final = generate_fn(synthesis_prompt, synthesizer)
            history.append({
                "phase": "synthesis",
                "model": synthesizer.id,
                "duration_ms": final.duration_ms,
            })
        except ProviderError:
            final = proposal

        validation = self._validator.validate(final.content, request.prompt)
        history.append({
            "phase": "validation",
            "valid": validation.is_valid,
            "score": validation.score,
        })

        return TaskResult(
            status=TaskStatus.SUCCESS if validation.is_valid else TaskStatus.FAILED,
            response=final,
            validation=validation,
            total_attempts=3,
            total_duration_ms=(time.time() - start_time) * 1000,
            history=history,
            mode_used=OrchestrationMode.DEBATE,
        )
