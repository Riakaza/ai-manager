"""Provider compatible OpenAI (Qwen, DeepSeek, GLM, etc)."""

import logging
import time
from typing import Optional

from core.types import ModelResponse
from providers.base import BaseProvider, ProviderError, ProviderTimeoutError, QuotaExceededError

logger = logging.getLogger("orchestrator.provider.openai_compat")


class OpenAICompatProvider(BaseProvider):
    """
    Provider generique pour toute API compatible OpenAI.
    Fonctionne avec: Qwen (DashScope), DeepSeek, GLM, OpenRouter, Together, etc.
    """

    def __init__(self, provider_name: str, api_key: str, base_url: str, model_ids: list[str],
                 default_headers: Optional[dict[str, str]] = None, timeout_seconds: float = 30.0):
        super().__init__(timeout_seconds=timeout_seconds)
        self._name = provider_name
        self._api_key = api_key
        self._base_url = base_url
        self._model_ids = model_ids
        self._default_headers = default_headers or {}
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                default_headers=self._default_headers or None,
                timeout=self._timeout_seconds,
            )
        return self._client

    @property
    def name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return bool(self._api_key and self._base_url)

    def supports_model(self, model_id: str) -> bool:
        return model_id in self._model_ids

    def generate(self, prompt: str, model_id: str, **kwargs) -> ModelResponse:
        if not self.supports_model(model_id):
            raise ProviderError(self.name, model_id, f"Modele non supporte: {model_id}")

        client = self._get_client()
        start = time.time()

        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get("temperature", 0.7),
                max_tokens=kwargs.get("max_tokens", 4096),
                timeout=self._timeout_seconds,
            )
            duration = (time.time() - start) * 1000
            text = response.choices[0].message.content or ""
            tokens = response.usage.total_tokens if response.usage else 0

            return ModelResponse(
                content=text,
                model_id=model_id,
                provider=self.name,
                duration_ms=duration,
                tokens_used=tokens,
            )
        except Exception as e:
            duration = (time.time() - start) * 1000
            error_str = str(e).lower()

            if "timeout" in error_str or "timed out" in error_str or "deadline" in error_str:
                logger.warning("%s timeout for %s after %.0fms", self._name, model_id, duration)
                raise ProviderTimeoutError(self.name, model_id, self._timeout_seconds)

            if "quota" in error_str or "429" in error_str or "rate" in error_str:
                raise QuotaExceededError(self.name, model_id)

            raise ProviderError(self.name, model_id, str(e))
