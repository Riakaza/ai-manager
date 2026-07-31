"""Provider Gemini via google-genai SDK."""

import logging
import time
from typing import Optional

from core.types import ModelResponse
from providers.base import BaseProvider, ProviderError, ProviderTimeoutError, QuotaExceededError

logger = logging.getLogger("orchestrator.provider.gemini")


class GeminiProvider(BaseProvider):
    def __init__(self, api_key: str, timeout_seconds: float = 30.0):
        super().__init__(timeout_seconds=timeout_seconds)
        from google import genai
        self._client = genai.Client(api_key=api_key)
        self._api_key = api_key
        self._supported_models = [
            "gemini-3.5-flash",
            "gemini-3.1-flash-lite",
            "gemini-3-flash",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
        ]

    @property
    def name(self) -> str:
        return "gemini"

    def is_available(self) -> bool:
        return bool(self._api_key)

    def supports_model(self, model_id: str) -> bool:
        return model_id in self._supported_models

    def generate(self, prompt: str, model_id: str, **kwargs) -> ModelResponse:
        if not self.supports_model(model_id):
            raise ProviderError(self.name, model_id, f"Modele non supporte: {model_id}")

        start = time.time()
        try:
            response = self._client.models.generate_content(
                model=model_id,
                contents=prompt,
                config={"http_options": {"timeout": int(self._timeout_seconds * 1000)}},
            )
            duration = (time.time() - start) * 1000
            text = response.text or ""
            return ModelResponse(
                content=text,
                model_id=model_id,
                provider=self.name,
                duration_ms=duration,
            )
        except Exception as e:
            duration = (time.time() - start) * 1000
            error_str = str(e).lower()

            if "timeout" in error_str or "deadline" in error_str:
                logger.warning("Gemini timeout for %s after %.0fms", model_id, duration)
                raise ProviderTimeoutError(self.name, model_id, self._timeout_seconds)

            if "quota" in error_str or "429" in error_str or "resource_exhausted" in error_str:
                raise QuotaExceededError(self.name, model_id)

            raise ProviderError(self.name, model_id, str(e))
