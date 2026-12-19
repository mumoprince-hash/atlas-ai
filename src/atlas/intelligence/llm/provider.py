"""OpenAI-compatible HTTP LLM client.

Reads its contract from the environment (``ATLAS_LLM_BASE_URL``,
``ATLAS_LLM_MODEL``, ``ATLAS_LLM_API_KEY``). All three must be present for the
provider to report ``available()``. An injectable ``post_fn`` keeps the module
unit-testable without a live network; the default uses ``httpx``.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class LlmConfig:
    base_url: str
    model: str
    api_key: str
    timeout_seconds: float = 30.0


class LlmUnavailable(RuntimeError):
    """Raised when the LLM is not configured or returns a malformed response."""


def config_from_env() -> LlmConfig | None:
    base = os.environ.get("ATLAS_LLM_BASE_URL", "").strip()
    model = os.environ.get("ATLAS_LLM_MODEL", "").strip()
    key = os.environ.get("ATLAS_LLM_API_KEY", "").strip()
    if not (base and model and key):
        return None
    # Local models (e.g. Ollama on CPU) can take far longer than a hosted API on
    # the first call, which also loads the weights. Configurable, default 120s.
    timeout_default = 120.0
    raw_timeout = os.environ.get("ATLAS_LLM_TIMEOUT_SECONDS", "").strip()
    try:
        timeout = float(raw_timeout) if raw_timeout else timeout_default
    except ValueError:
        timeout = timeout_default
    return LlmConfig(base_url=base, model=model, api_key=key, timeout_seconds=timeout)


PostFn = Callable[[str, dict, dict], dict]


class LlmProvider:
    """Minimal OpenAI-compatible chat-completions client."""

    def __init__(
        self,
        config: LlmConfig | None = None,
        *,
        post_fn: PostFn | None = None,
    ) -> None:
        self._config = config
        self._post_fn = post_fn

    @classmethod
    def from_env(cls, *, post_fn: PostFn | None = None) -> "LlmProvider":
        return cls(config_from_env(), post_fn=post_fn)

    def available(self) -> bool:
        return self._config is not None

    @property
    def model(self) -> str | None:
        return self._config.model if self._config else None

    @property
    def base_url(self) -> str | None:
        return self._config.base_url if self._config else None

    def _completions_url(self) -> str:
        assert self._config is not None  # noqa: S101 - available() guards callers
        base = self._config.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> str:
        if self._config is None:
            raise LlmUnavailable(
                "LLM not configured: set ATLAS_LLM_BASE_URL, ATLAS_LLM_MODEL and ATLAS_LLM_API_KEY"
            )
        payload = {
            "model": self._config.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {
            "Authorization": f"Bearer {self._config.api_key}",
            "Content-Type": "application/json",
        }
        data = self._post(self._completions_url(), payload, headers)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:  # noqa: PERF203
            raise LlmUnavailable(f"malformed LLM response: {data!r}") from exc
        if not isinstance(content, str):
            raise LlmUnavailable(f"non-string content in LLM response: {data!r}")
        return content

    def _post(self, url: str, payload: dict, headers: dict) -> dict:
        if self._post_fn is not None:
            return self._post_fn(url, payload, headers)
        with httpx.Client(timeout=self._config.timeout_seconds) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return response.json()


# Exposed for route-level status reporting; cached per process (env does not
# change at runtime in normal operation).
_env_provider: LlmProvider | None = None


def default_provider() -> LlmProvider:
    global _env_provider
    if _env_provider is None:
        _env_provider = LlmProvider.from_env()
    return _env_provider


def _reset_default_provider() -> None:
    """Test seam."""
    global _env_provider
    _env_provider = None
