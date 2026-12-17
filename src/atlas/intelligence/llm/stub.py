"""Deterministic stub + tolerant JSON parser for the strategy-agent pipeline.

When no live LLM is configured the agent still produces a structured, gate-checked
decision. :func:`stub_strategy_response` returns a JSON string the parser accepts;
:func:`parse_strategy_response` tolerates prose-wrapped JSON (LLMs often add
preamble) and degrades gracefully to ``{"parse_error": ...}``.
"""
from __future__ import annotations

import json
import re
from typing import Any


def stub_strategy_response(
    symbol: str = "EUR/USD",
    side: str = "buy",
    sharpe: float = 1.8,
    max_drawdown: float = 0.08,
) -> str:
    """Return a deterministic, parser-compatible strategy JSON document."""
    document = {
        "decision": {
            "symbol": symbol,
            "side": side,
            "entry": 1.0850,
            "stop": 1.0820,
            "target": 1.0910,
            "rationale": (
                f"deterministic stub: {side} {symbol}; trend aligned on the test window"
            ),
        },
        "gates": {
            "min_sharpe": 1.5,
            "max_drawdown": 0.2,
            "max_train_test_gap": 0.8,
        },
        "metrics": {
            "sharpe": sharpe,
            "max_drawdown": max_drawdown,
            "total_return_pct": 3.4,
            "win_rate": 0.55,
            "trades": 12,
        },
    }
    return json.dumps(document)


# Match the first balanced-ish JSON object in a text blob (handles prose preamble).
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_strategy_response(text: str) -> dict[str, Any]:
    """Parse an LLM strategy response, tolerating surrounding prose."""
    if not text:
        return {"parse_error": "empty response"}
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    match = _JSON_OBJECT_RE.search(text)
    if match:
        try:
            return json.loads(match.group(0))
        except (json.JSONDecodeError, TypeError):
            return {"parse_error": "could not decode JSON object", "raw": text[:500]}
    return {"parse_error": "no JSON object found", "raw": text[:500]}
