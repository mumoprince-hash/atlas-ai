"""LLM integration layer for the ATLAS Elite parity layer (Phase G2).

Exposes:
- :class:`LlmConfig` / :func:`config_from_env` (env-contract driven)
- :class:`LlmProvider` (OpenAI-compatible ``/chat/completions`` client)
- :class:`LlmUnavailable`
- :func:`parse_strategy_response` / :func:`stub_strategy_response` (deterministic
  fallback so the agent pipeline is fully functional without a live key)

Honesty rule: :meth:`LlmProvider.available` is ``False`` unless all three env vars
are set. Nothing claims a live connection without evidence.
"""
from atlas.intelligence.llm.provider import (
    LlmConfig,
    LlmProvider,
    LlmUnavailable,
    config_from_env,
    default_provider,
)
from atlas.intelligence.llm.stub import (
    parse_strategy_response,
    stub_strategy_response,
)

__all__ = [
    "LlmConfig",
    "LlmProvider",
    "LlmUnavailable",
    "config_from_env",
    "default_provider",
    "parse_strategy_response",
    "stub_strategy_response",
]
