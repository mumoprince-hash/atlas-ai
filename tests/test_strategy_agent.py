"""Tests for the strategy agent pipeline + numeric gates (incl. overfit rejection)."""
from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from atlas.application.api import app
from atlas.intelligence.llm import LlmConfig, LlmProvider, stub_strategy_response
from atlas.intelligence.strategy_agent import GateConfig, StrategyAgent
from atlas.models import Candle


def sine_candles(n: int = 200, amplitude: float = 10.0, period: float = 12.0, base: float = 100.0) -> list[Candle]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    out: list[Candle] = []
    for i in range(n):
        close = base + amplitude * math.sin(i / period)
        out.append(
            Candle(
                symbol="TEST",
                timeframe="1h",
                timestamp=start + timedelta(hours=i),
                open=close,
                high=close + 0.5,
                low=close - 0.5,
                close=close,
                volume=1000.0,
                source="test",
                asset_class="test",
            )
        )
    return out


CANDLES = sine_candles()


def test_analyze_returns_structured_result():
    agent = StrategyAgent()
    result = agent.analyze("TEST", CANDLES)
    for key in ("decision", "gates", "metrics", "llm_used", "symbol"):
        assert key in result
    assert isinstance(result["decision"]["approved"], bool)
    assert "actual_sharpe" in result["gates"]
    assert result["llm_used"] is False  # no env key in tests
    assert result["metrics"]["trades"] >= 1


def test_permissive_gates_approve():
    agent = StrategyAgent(
        gates=GateConfig(min_sharpe=-100, max_drawdown=100, max_train_test_gap=100, min_trades=0)
    )
    result = agent.analyze("TEST", CANDLES)
    assert result["decision"]["approved"] is True


def test_strict_min_sharpe_rejects():
    agent = StrategyAgent(gates=GateConfig(min_sharpe=10_000))
    result = agent.analyze("TEST", CANDLES)
    assert result["decision"]["approved"] is False
    assert any("sharpe" in r for r in result["decision"]["rejection_reasons"])


def test_overfit_gap_gate_rejects():
    """A rallying train window and a crashing holdout create a large Sharpe gap → rejected."""

    def drifted(n: int, drift: float, base: float = 100.0) -> list[Candle]:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        out: list[Candle] = []
        for i in range(n):
            close = base + drift * i + 6.0 * math.sin(i / 8.0)
            out.append(
                Candle(
                    symbol="TEST",
                    timeframe="1h",
                    timestamp=start + timedelta(hours=i),
                    open=close,
                    high=close + 0.5,
                    low=close - 0.5,
                    close=close,
                    volume=1000.0,
                    source="test",
                    asset_class="test",
                )
            )
        return out

    train = drifted(160, drift=+0.6)
    test = drifted(60, drift=-1.0, base=train[-1].close)
    series = train + test
    # All other gates permissive so ONLY the train/test gap gate can reject.
    agent = StrategyAgent(
        gates=GateConfig(
            min_sharpe=-100,
            max_drawdown=100,
            max_train_test_gap=0.3,
            min_trades=0,
        )
    )
    result = agent.analyze("TEST", series, fast=5, slow=10)
    assert result["decision"]["approved"] is False
    assert any("gap" in r for r in result["decision"]["rejection_reasons"])


def test_llm_used_when_configured():
    def post_fn(url, payload, headers):
        return {"choices": [{"message": {"content": stub_strategy_response(side="buy")}}]}

    llm = LlmProvider(LlmConfig("https://x/v1", "m", "k"), post_fn=post_fn)
    agent = StrategyAgent(llm=llm, gates=GateConfig(min_trades=0, min_sharpe=-100, max_drawdown=100, max_train_test_gap=100))
    result = agent.analyze("TEST", CANDLES)
    assert result["llm_used"] is True


def test_emits_stage_events():
    events: list[str] = []
    agent = StrategyAgent(gates=GateConfig(min_trades=0, min_sharpe=-100))
    agent.analyze("TEST", CANDLES, emit=lambda e: events.append(e.stage))
    assert "done" in events
    assert len(events) >= 4  # loading_data, computing_indicators, backtesting, evaluating_gates, ...


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------
def test_agent_analyze_endpoint():
    payload = {
        "symbol": "TEST",
        "fast": 10,
        "slow": 20,
        "candles": [
            {"open": 100 + i, "high": 101 + i, "low": 99 + i, "close": 100 + i, "volume": 10}
            for i in range(120)
        ],
    }
    client = TestClient(app)
    resp = client.post("/elite/agent/analyze", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert "decision" in body and "gates" in body and "metrics" in body


def test_agent_stream_endpoint_emits_stages():
    payload = {
        "symbol": "TEST",
        "candles": [
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 10}
            for _ in range(60)
        ],
    }
    client = TestClient(app)
    with client.stream("POST", "/elite/agent/stream", json=payload) as resp:
        assert resp.status_code == 200
        stages = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                import json

                evt = json.loads(line[6:])
                if "stage" in evt:
                    stages.append(evt["stage"])
        assert "done" in stages
        assert len(set(stages)) >= 2
