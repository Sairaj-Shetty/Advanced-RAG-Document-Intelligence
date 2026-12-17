"""LLM providers.

* :class:`OpenAICompatibleProvider` - any OpenAI-compatible chat-completions
  endpoint (OpenAI, Azure-compatible gateways, Groq, Together, local Ollama /
  vLLM / llama.cpp servers). Selected when ``LLM_PROVIDER=openai`` (or ``auto``
  with ``OPENAI_API_KEY`` set).
* :class:`ExtractiveProvider` - fully offline deterministic answer composition
  from retrieved evidence. Used when no API key is configured so the platform
  (including the evaluation runs) works without external services.
* :class:`MockLLMProvider` - scripted responses for automated tests.
"""

from __future__ import annotations

import time
from typing import Protocol

import httpx

from ragdoc.config import Settings, get_settings
from ragdoc.logging_conf import get_logger

logger = get_logger(__name__)


class ProviderError(RuntimeError):
    pass


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str: ...


class OpenAICompatibleProvider:
    name = "openai"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        max_tokens: int = 700,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ProviderError("OPENAI_API_KEY is not configured")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.max_retries = max_retries

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens or self.max_tokens,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url}/chat/completions"
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, json=payload, headers=headers)
                if resp.status_code >= 500 or resp.status_code == 429:
                    last_error = ProviderError(f"LLM HTTP {resp.status_code}: {resp.text[:300]}")
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"] or ""
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last_error = exc
                time.sleep(1.0 * (attempt + 1))
        raise ProviderError(f"LLM request failed after retries: {last_error}")


class MockLLMProvider:
    """Deterministic scripted provider used by the test-suite."""

    name = "mock"

    def __init__(self, responses: list[str] | None = None, default: str | None = None) -> None:
        self.responses = list(responses or [])
        self.default = default
        self.calls: list[dict] = []

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        if self.responses:
            return self.responses.pop(0)
        if self.default is not None:
            return self.default
        return "Mock answer based on evidence. [E1]"


class ExtractiveProvider:
    """Marker provider: answers are composed by the extractive engine.

    ``complete`` is not used; :class:`~ragdoc.generation.answering.GroundedAnswerer`
    branches to the extractive path for this provider.
    """

    name = "extractive"

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:  # pragma: no cover
        raise ProviderError("The extractive provider does not expose chat completions.")


def build_provider(settings: Settings | None = None) -> LLMProvider:
    settings = settings or get_settings()
    provider = settings.effective_llm_provider
    if provider == "openai":
        return OpenAICompatibleProvider(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_model,
            timeout=settings.llm_timeout_seconds,
            max_tokens=settings.llm_max_tokens,
        )
    if provider == "extractive":
        return ExtractiveProvider()
    raise ProviderError(f"Unknown LLM provider '{provider}'")


_current_provider: LLMProvider | None = None


def get_provider() -> LLMProvider:
    global _current_provider
    if _current_provider is None:
        _current_provider = build_provider()
    return _current_provider


def set_provider(provider: LLMProvider | None) -> None:
    """Override the process-wide provider (tests / evaluation harness)."""
    global _current_provider
    _current_provider = provider


def reset_provider() -> None:
    set_provider(None)
