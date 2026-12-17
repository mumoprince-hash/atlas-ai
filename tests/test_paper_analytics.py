"""Tests for paper equity-curve / risk-metric analytics (pure + store adapter)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from atlas.application.api import app
from atlas.paper import PaperExecutionEngine, PaperStore
from atlas.paper import analytics as A


def test_equity_curve_cumulative():
    assert A.equity_curve(100.0, [10.0, -5.0, 20.0]) == [100.0, 110.0, 105.0, 125.0]


def test_max_drawdown_known_value():
    equity = [100.0, 110.0, 105.0, 120.0]
    # peak 110 -> trough 105 = 5/110
    assert A.max_drawdown(equity) == pytest.approx(5.0 / 110.0)


def test_max_drawdown_zero_when_monotonic():
    assert A.max_drawdown([100.0, 101.0, 102.0]) == 0.0


def test_risk_metrics_keys_and_shapes():
    m = A.risk_metrics([100.0, 110.0, 105.0, 120.0])
    for key in (
        "total_return_pct",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "volatility",
        "observations",
    ):
        assert key in m
    assert m["observations"] == 4
    assert m["sharpe"] is not None and m["sharpe"] > 0
    assert m["calmar"] == pytest.approx((20.0 / 100.0) / (5.0 / 110.0))


def test_risk_metrics_short_series():
    m = A.risk_metrics([100.0])
    assert m["max_drawdown"] == 0.0
    assert m["sharpe"] is None


def test_trade_stats():
    s = A.trade_stats([10.0, -5.0, 3.0, -2.0])
    assert s["total_trades"] == 4
    assert s["wins"] == 2 and s["losses"] == 2
    assert s["win_rate"] == 0.5
    assert s["profit_factor"] == pytest.approx(13.0 / 7.0)


def test_trade_stats_no_losses_infinite_profit_factor():
    s = A.trade_stats([1.0, 2.0])
    assert s["profit_factor"] is None  # no losses to divide by
    assert s["win_rate"] == 1.0


# ---------------------------------------------------------------------------
# Adapter against the real paper store
# ---------------------------------------------------------------------------
def build_engine(tmp_path: Path) -> PaperExecutionEngine:
    return PaperExecutionEngine(PaperStore(tmp_path / "paper.db"))


def test_account_performance_empty_account(tmp_path):
    engine = build_engine(tmp_path)
    engine.create_account(account_id="empty", name="e", initial_capital=10000.0)
    report = A.account_performance(engine, "empty")
    assert report["starting_equity"] == 10000.0
    assert report["ending_equity"] == 10000.0
    assert report["equity_curve"] == [10000.0]
    assert report["trades"]["total_trades"] == 0
    assert "metrics" in report


def test_account_performance_after_round_trip(tmp_path):
    engine = build_engine(tmp_path)
    engine.create_account(account_id="rt", name="rt", initial_capital=10000.0)
    engine.submit_order(
        account_id="rt",
        symbol="BTC/USD",
        side="buy",
        order_type="market",
        quantity=1,
        idempotency_key="buy-1",
        reference_price=100.0,
    )
    engine.submit_order(
        account_id="rt",
        symbol="BTC/USD",
        side="sell",
        order_type="market",
        quantity=1,
        idempotency_key="sell-1",
        reference_price=110.0,
    )
    report = A.account_performance(engine, "rt")
    assert isinstance(report["ending_equity"], float)
    assert len(report["equity_curve"]) >= 1
    assert report["trades"]["total_trades"] >= 1
    assert all(k in report["metrics"] for k in ("sharpe", "max_drawdown", "calmar"))


def test_paper_performance_endpoint(tmp_path):
    # Use the shared app_state engine (separate store); create a unique account.
    from atlas.application.api import app_state

    acct_id = "perf-endpoint-test"
    try:
        app_state.paper_engine.get_account(acct_id)
    except Exception:
        app_state.paper_engine.create_account(
            account_id=acct_id, name="endpoint", initial_capital=5000.0
        )
    client = TestClient(app)
    resp = client.get(f"/elite/paper/{acct_id}/performance")
    assert resp.status_code == 200
    data = resp.json()
    assert data["account_id"] == acct_id
    assert "metrics" in data and "trades" in data
