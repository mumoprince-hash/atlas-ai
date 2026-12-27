"""Autopilot engine tests (autonomous demo-trading bot).

Hermetic: uses a temp BotLedger DB, injects a fake recommendation read, and
stubs run_demo_trade so no live market data or real order is touched.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from atlas.application.autopilot import Autopilot, AutopilotConfig, BotLedger


@pytest.fixture()
def ledger(tmp_path: Path) -> BotLedger:
    return BotLedger(tmp_path / "bot_runs.db")


def _fake_read(confidence: float = 0.7, side: str = "long") -> dict:
    levels = {"entry": 100.0, "stop": 99.0, "target": 102.0}
    return {
        "recommendations": [
            {
                "symbol": "BTC/USD",
                "asset_class": "crypto",
                "side": side,
                "confidence": confidence,
                "levels": levels,
                "actionable": True,
            }
        ]
    }


def test_ledger_records_cycle_and_decision(ledger: BotLedger) -> None:
    ledger.start_cycle("cyc_test")
    ledger.record("cyc_test", symbol="BTC/USD", action="open", filled=True, risk_approved=True)
    ledger.finish_cycle("cyc_test", "ok", "n=1")
    hist = ledger.history()
    assert any(c["cycle_id"] == "cyc_test" for c in hist["cycles"])
    assert any(d["symbol"] == "BTC/USD" and d["filled"] == 1 for d in hist["decisions"])


def test_run_cycle_opens_when_riskgate_approves(monkeypatch, ledger: BotLedger) -> None:
    autopilot = Autopilot(ledger, AutopilotConfig(), enabled=False)

    class _Acct:
        total_equity = 10_000.0
        available_balance = 9_000.0

    class _Store:
        def get_account(self, account_id):
            return _Acct()

        def list_positions(self, account_id):
            return []

        def list_trades(self, account_id):
            return []

    class _Engine:
        store = _Store()

    monkeypatch.setattr("atlas.application.api.app_state", type("S", (), {"paper_engine": _Engine()})())
    monkeypatch.setattr("atlas.application.elite_routes.mark_open_positions", lambda ids=None: 0)
    monkeypatch.setattr("atlas.markets.recommendations.recommend", lambda **kw: _fake_read())
    monkeypatch.setattr(
        "atlas.application.elite_routes.run_demo_trade",
        lambda body: {
            "executed": True,
            "order": {"side": "buy", "average_fill_price": 100.0, "filled_quantity": 0.5, "order_id": "ord_1"},
            "risk": {"approved": True},
        },
    )

    result = asyncio.run(autopilot.run_cycle())
    assert result["status"] == "ok"
    assert result["opened"] == 1
    hist = ledger.history()
    assert any(d["action"] == "open" and d["filled"] == 1 for d in hist["decisions"])


def test_riskgate_rejection_is_blocked_not_filled(monkeypatch, ledger: BotLedger) -> None:
    autopilot = Autopilot(ledger, AutopilotConfig(), enabled=False)

    class _Acct:
        total_equity = 10_000.0
        available_balance = 9_000.0

    class _Store:
        def get_account(self, account_id):
            return _Acct()

        def list_positions(self, account_id):
            return []

        def list_trades(self, account_id):
            return []

    class _Engine:
        store = _Store()

    monkeypatch.setattr("atlas.application.api.app_state", type("S", (), {"paper_engine": _Engine()})())
    monkeypatch.setattr("atlas.application.elite_routes.mark_open_positions", lambda ids=None: 0)
    monkeypatch.setattr("atlas.markets.recommendations.recommend", lambda **kw: _fake_read())
    monkeypatch.setattr(
        "atlas.application.elite_routes.run_demo_trade",
        lambda body: {
            "executed": False,
            "reason": "RiskGate rejected the order: too large",
            "order": None,
            "risk": {"approved": False, "reason": "too large"},
        },
    )

    result = asyncio.run(autopilot.run_cycle())
    assert result["blocked"] == 1
    hist = ledger.history()
    blocked = [d for d in hist["decisions"] if d["action"] == "block"]
    assert blocked and blocked[0]["filled"] == 0 and blocked[0]["risk_approved"] == 0


def test_below_threshold_skips(monkeypatch, ledger: BotLedger) -> None:
    autopilot = Autopilot(ledger, AutopilotConfig(min_confidence=0.8), enabled=False)

    class _Acct:
        total_equity = 10_000.0
        available_balance = 9_000.0

    class _Store:
        def get_account(self, account_id):
            return _Acct()

        def list_positions(self, account_id):
            return []

        def list_trades(self, account_id):
            return []

    class _Engine:
        store = _Store()

    monkeypatch.setattr("atlas.application.api.app_state", type("S", (), {"paper_engine": _Engine()})())
    monkeypatch.setattr("atlas.application.elite_routes.mark_open_positions", lambda ids=None: 0)
    monkeypatch.setattr("atlas.markets.recommendations.recommend", lambda **kw: _fake_read(confidence=0.55))

    result = asyncio.run(autopilot.run_cycle())
    hist = ledger.history()
    assert any(d["action"] == "skip" and "conviction" in (d["note"] or "") for d in hist["decisions"])


def test_daily_drawdown_kill_switch_halts_new_entries(monkeypatch, ledger: BotLedger) -> None:
    autopilot = Autopilot(ledger, AutopilotConfig(daily_drawdown_pct=0.03), enabled=False)

    class _Acct:
        total_equity = 10_000.0
        available_balance = 9_000.0

    class _Store:
        def get_account(self, account_id):
            return _Acct()

        def list_positions(self, account_id):
            return []

        def list_trades(self, account_id):
            return []

    class _Engine:
        store = _Store()

    monkeypatch.setattr("atlas.application.api.app_state", type("S", (), {"paper_engine": _Engine()})())
    monkeypatch.setattr("atlas.application.elite_routes.mark_open_positions", lambda ids=None: 0)
    monkeypatch.setattr("atlas.markets.recommendations.recommend", lambda **kw: _fake_read())

    # First cycle establishes a peak of 10,000.
    monkeypatch.setattr("atlas.application.elite_routes.run_demo_trade", lambda body: {"executed": False, "reason": "noop", "order": None, "risk": {"approved": False}})
    asyncio.run(autopilot.run_cycle())
    assert autopilot._session_peak_equity == 10_000.0

    # Now equity drops 4% -> kill-switch must activate and skip new entries.
    _Acct.total_equity = 9_600.0
    result = asyncio.run(autopilot.run_cycle())
    assert autopilot._kill_active is True
    assert result["kill_active"] is True


def test_adaptive_bias_deprioritizes_losing_symbol(monkeypatch, ledger: BotLedger) -> None:
    autopilot = Autopilot(ledger, AutopilotConfig(), enabled=False)

    class _Trade:
        def __init__(self, symbol: str, pnl: float) -> None:
            self.symbol = symbol
            self.realized_pnl = pnl

    class _Store:
        def list_trades(self, account_id):
            return [_Trade("DOGE/USD", -10.0) for _ in range(6)]

    class _Engine:
        store = _Store()

    monkeypatch.setattr("atlas.application.api.app_state", type("S", (), {"paper_engine": _Engine()})())
    bias = autopilot._adaptive_bias()
    assert bias.get("DOGE/USD") == -1.0

    perf = autopilot.performance()
    doge = next(s for s in perf["symbols"] if s["symbol"] == "DOGE/USD")
    assert doge["sample_size"] == 6
    assert doge["deprioritized"] is True
