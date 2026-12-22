"""Tests for the studio features: backtesting, confluence, notifications, alert auto-trade.

All market data is synthetic and injected; nothing here touches the network.
"""
from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from atlas.application import api as api_mod
from atlas.application import notifications as notify
from atlas.application.alert_store import AlertStore
from atlas.application.api import app
from atlas.markets import backtest as bt
from atlas.markets import recommendations as rec
from atlas.models import Candle


def make_candles(
    symbol: str = "TEST/USD",
    n: int = 200,
    drift: float = 1.0,
    base: float = 500.0,
    timeframe: str = "1h",
    wick: float = 0.25,
    start: datetime | None = None,
) -> list[Candle]:
    start = start or datetime(2026, 1, 1, tzinfo=UTC)
    step = timedelta(hours=1) if timeframe == "1h" else timedelta(days=1)
    out: list[Candle] = []
    price = base
    for i in range(n):
        open_ = price
        close = open_ + drift
        out.append(
            Candle(
                symbol=symbol,
                timeframe=timeframe,
                timestamp=start + step * i,
                open=open_,
                high=max(open_, close) + wick,
                low=min(open_, close) - wick,
                close=close,
                volume=1000.0 + i,
                source="test",
                asset_class="crypto",
            )
        )
        price = close
    return out


# ---------------------------------------------------------------------------
# Confirming timeframe plumbing
# ---------------------------------------------------------------------------
def test_resample_keeps_complete_bars_only():
    hourly = make_candles(n=50)
    daily = rec._resample(hourly, 24, "1d")
    assert len(daily) == 2  # 48 complete hours, the running group is dropped
    assert daily[0].open == hourly[0].open
    assert daily[0].close == hourly[23].close
    assert daily[0].high == max(c.high for c in hourly[:24])
    assert daily[0].low == min(c.low for c in hourly[:24])


def test_trend_reads_are_causal():
    series = make_candles(n=80)
    frame = rec._frame(series, "1h")
    assert frame is not None
    assert rec._trend_at(frame, len(series) - 1) == "up"
    falling = make_candles(n=80, drift=-1.0)
    down_frame = rec._frame(falling, "1h")
    assert rec._trend_at(down_frame, len(falling) - 1) == "down"
    # Too few bars to read: reported as unavailable rather than guessed.
    assert rec._frame(make_candles(n=10), "1h") is None


def test_confluence_blocks_a_long_when_the_higher_timeframe_falls():
    market = rec.Market("BTC/USD", "crypto", "1h", "coinbase", 6)
    primary = make_candles("BTC/USD", n=200, drift=1.0)
    confirming = ("1d", make_candles("BTC/USD", n=80, drift=-1.0, base=900.0))
    item = rec._analyze(market, primary, None, confirming, require_confluence=True)
    assert item["signal_side"] == "long"
    assert item["confluence"]["trend"] == "down"
    assert item["confluence"]["agrees"] is False
    assert item["confluence"]["enforced"] is True
    assert item["blocked_by_confluence"] is True
    assert item["actionable"] is False
    # The levels are still reported so a trader can see what was rejected.
    assert item["levels"]["stop"] < item["levels"]["entry"] < item["levels"]["target"]


def test_confluence_is_reported_but_not_enforced_by_default():
    """The gate is measured, and it is off by default: it lowered accuracy."""
    market = rec.Market("BTC/USD", "crypto", "1h", "coinbase", 6)
    primary = make_candles("BTC/USD", n=200, drift=1.0)
    confirming = ("1d", make_candles("BTC/USD", n=80, drift=-1.0, base=900.0))
    item = rec._analyze(market, primary, None, confirming)
    assert item["confluence"]["trend"] == "down"
    assert item["confluence"]["enforced"] is False
    assert item["blocked_by_confluence"] is False
    assert item["actionable"] is True


def test_confluence_passes_when_the_higher_timeframe_agrees():
    market = rec.Market("BTC/USD", "crypto", "1h", "coinbase", 6)
    primary = make_candles("BTC/USD", n=200, drift=1.0)
    confirming = ("1d", make_candles("BTC/USD", n=80, drift=2.0, base=900.0))
    item = rec._analyze(market, primary, None, confirming, require_confluence=True)
    assert item["confluence"]["trend"] == "up"
    assert item["confluence"]["passed"] is True
    assert item["blocked_by_confluence"] is False
    assert item["actionable"] is True


def test_confluence_unavailable_does_not_block():
    market = rec.Market("BTC/USD", "crypto", "1h", "coinbase", 6)
    primary = make_candles("BTC/USD", n=200, drift=1.0)
    item = rec._analyze(market, primary, None, ("1d", make_candles(n=12)), require_confluence=True)
    assert item["confluence"]["available"] is False
    assert item["confluence"]["passed"] is False
    # An unmeasurable confirming series must not silently kill every idea.
    assert item["blocked_by_confluence"] is False
    assert item["actionable"] is True


# ---------------------------------------------------------------------------
# Backtesting studio
# ---------------------------------------------------------------------------
def test_barrier_exit_prefers_the_stop():
    candles = [
        Candle("X", "1h", datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=i), 100, 100, 100, 100)
        for i in range(5)
    ]
    # One bar spans both barriers: the pessimistic assumption wins.
    candles[1] = Candle("X", "1h", candles[1].timestamp, 100, 120, 80, 100)
    outcome, price, index = bt._barrier_exit(candles, 0, 3, 1, 95.0, 110.0, [100.0] * 5)
    assert outcome == "stop"
    assert price == 95.0
    assert index == 1


def test_barrier_exit_hits_target_and_falls_back_to_horizon():
    candles = [
        Candle("X", "1h", datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=i), 100, 100, 100, 100)
        for i in range(5)
    ]
    candles[2] = Candle("X", "1h", candles[2].timestamp, 100, 115, 99, 105)
    outcome, price, _ = bt._barrier_exit(candles, 0, 3, 1, 95.0, 110.0, [100.0] * 5)
    assert (outcome, price) == ("target", 110.0)

    quiet = [
        Candle("X", "1h", datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=i), 100, 101, 99, 100.5)
        for i in range(5)
    ]
    outcome, price, index = bt._barrier_exit(
        quiet, 0, 2, 1, 90.0, 130.0, [c.close for c in quiet]
    )
    assert outcome == "horizon"
    assert price == 100.5
    assert index == 2


def test_max_drawdown_is_peak_to_trough():
    curve = [
        {"timestamp": "a", "equity": 100.0},
        {"timestamp": "b", "equity": 120.0},
        {"timestamp": "c", "equity": 90.0},
        {"timestamp": "d", "equity": 130.0},
    ]
    assert bt._max_drawdown_pct(curve) == -25.0


def test_backtest_runs_end_to_end_on_injected_candles():
    payload = bt.run(samples=20, equity=10_000.0, risk_pct=0.005, candle_getter=_fake_getter(1.0))
    assert payload["window"]["test_points"] > 0
    assert payload["settings"]["starting_equity"] == 10_000.0
    assert payload["buy_and_hold"]["instruments"] > 0
    assert payload["max_drawdown_pct"] <= 0
    assert "notes" in payload and payload["notes"]
    curve = payload["equity_curve"]
    assert curve, "an equity curve must always be returned"
    if payload["stats"]["trades"]:
        assert abs(curve[-1]["equity"] - payload["stats"]["final_equity"]) < 0.5
        assert payload["stats"]["trades"] == len(
            [t for t in payload["trades"]]
        ) or payload["stats"]["trades"] > len(payload["trades"])


def _fake_getter(drift: float):
    def getter(symbol: str, timeframe: str, bars: int) -> list[Candle]:
        return make_candles(symbol, n=min(bars, 200), drift=drift)

    return getter


def test_backtest_endpoint(monkeypatch):
    monkeypatch.setattr(rec, "default_candle_getter", _fake_getter(1.0))
    rec.reset_cache()
    bt.reset_cache()
    client = TestClient(app)
    resp = client.get("/elite/backtest?samples=20&refresh=true")
    assert resp.status_code == 200
    data = resp.json()
    assert "stats" in data and "equity_curve" in data
    assert data["window"]["test_points"] > 0


# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------
def test_notification_status_is_honest_when_unconfigured(monkeypatch):
    for name in (
        notify.WEBHOOK_URL_ENV,
        notify.TELEGRAM_TOKEN_ENV,
        notify.TELEGRAM_CHAT_ENV,
        notify.SMTP_HOST_ENV,
        notify.SMTP_TO_ENV,
        notify.SMTP_FROM_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    state = notify.status()
    assert state["configured_count"] == 0
    assert state["channels"]
    result = notify.send("test", "subject", "message")
    assert result["delivered"] == []
    assert result["detail"] == "no notification channel is configured"
    # A secret must never appear in the status payload.
    assert "password" not in str(state).lower()


def test_notification_delivers_and_dedupes_ideas(monkeypatch):
    sent: list[tuple[str, str, dict]] = []

    def stub(subject: str, message: str, payload: dict) -> None:
        sent.append((subject, message, payload))

    monkeypatch.setenv(notify.WEBHOOK_URL_ENV, "http://127.0.0.1:9/hook")
    monkeypatch.setattr(notify, "_SENDERS", {"webhook": stub})
    notify.reset_state()

    idea = {
        "symbol": "BTC/USD",
        "side": "long",
        "confidence": 0.6,
        "actionable": True,
        "last_price": 100.0,
        "timeframe": "1h",
        "decision_candle_timestamp": "2026-01-01T00:00:00+00:00",
        "confluence": {"timeframe": "1d"},
    }
    first = notify.notify_ideas([idea])
    assert first["delivered"] == ["webhook"]
    assert first["items"] == 1
    second = notify.notify_ideas([idea])
    assert second["delivered"] == []
    assert second["items"] == 0
    assert len(sent) == 1
    notify.reset_state()


def test_notification_endpoints(monkeypatch):
    monkeypatch.delenv(notify.WEBHOOK_URL_ENV, raising=False)
    client = TestClient(app)
    status = client.get("/elite/notifications/status")
    assert status.status_code == 200
    assert "channels" in status.json()
    test = client.post("/elite/notifications/test", json={"subject": "s", "message": "m"})
    assert test.status_code == 200
    assert test.json()["delivered"] == []


# ---------------------------------------------------------------------------
# Alert auto-trade
# ---------------------------------------------------------------------------
def test_alert_store_round_trips_auto_trade(tmp_path):
    store = AlertStore(tmp_path / "alerts.db")
    alert = store.create_alert(
        owner_id="u1",
        instrument_id="CRYPTO:BTC/USD:COINBASE",
        symbol="BTC/USD",
        asset_class="crypto",
        direction="above",
        trigger_price=100.0,
        auto_trade=True,
        account_id="demo",
        risk_pct=0.01,
    )
    assert alert.auto_trade is True
    assert alert.account_id == "demo"
    assert alert.risk_pct == 0.01

    updated = store.update_alert(alert.alert_id, "u1", auto_trade=False)
    assert updated.auto_trade is False
    reread = store.get_alert(alert.alert_id)
    assert reread is not None and reread.auto_trade is False
    # Disabling auto-trade keeps the account binding.
    assert reread.account_id == "demo"


def test_alert_store_migrates_a_v1_database(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(str(path))
    conn.execute(
        """
        CREATE TABLE price_alerts (
            alert_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL,
            instrument_id TEXT NOT NULL, symbol TEXT NOT NULL,
            asset_class TEXT NOT NULL, direction TEXT NOT NULL,
            trigger_price REAL NOT NULL, triggered INTEGER NOT NULL DEFAULT 0,
            triggered_at TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO price_alerts VALUES ('a1','u1','X','SYM','crypto','above',10.0,0,NULL,'t','t')"
    )
    conn.commit()
    conn.close()

    store = AlertStore(path)
    alert = store.get_alert("a1")
    assert alert is not None
    assert alert.auto_trade is False
    assert alert.account_id is None


def test_sweep_fires_an_alert_without_trading(monkeypatch, tmp_path):
    store = AlertStore(tmp_path / "sweep.db")
    alert = store.create_alert(
        owner_id="default",
        instrument_id="CRYPTO:BTC/USD:COINBASE",
        symbol="BTC/USD",
        asset_class="crypto",
        direction="above",
        trigger_price=100.0,
    )
    monkeypatch.setattr(api_mod.app_state, "alert_store", store)
    monkeypatch.setattr(
        rec,
        "candles_by_symbol",
        lambda symbols, refresh=False: (
            {s: make_candles(s, n=60, base=200.0) for s in symbols},
            [],
        ),
    )
    result = api_mod.sweep_alerts_for_owner("default")
    assert result["checked"] == 1
    assert result["triggered"] == 1
    assert result["executed"] == 0
    assert result["results"][0]["status"] == "triggered"
    assert store.get_alert(alert.alert_id).triggered is True


def test_sweep_reports_no_live_price(monkeypatch, tmp_path):
    store = AlertStore(tmp_path / "sweep2.db")
    store.create_alert(
        owner_id="default",
        instrument_id="CRYPTO:DOGE/USD:COINBASE",
        symbol="DOGE/USD",
        asset_class="crypto",
        direction="below",
        trigger_price=1.0,
        auto_trade=True,
    )
    monkeypatch.setattr(api_mod.app_state, "alert_store", store)
    monkeypatch.setattr(rec, "candles_by_symbol", lambda symbols, refresh=False: ({}, []))
    result = api_mod.sweep_alerts_for_owner("default")
    assert result["results"][0]["status"] == "no_live_price"
    assert result["triggered"] == 0


def test_auto_trade_endpoint_toggles_the_flag(tmp_path):
    store = AlertStore(tmp_path / "toggle.db")
    alert = store.create_alert(
        owner_id="default",
        instrument_id="CRYPTO:BTC/USD:COINBASE",
        symbol="BTC/USD",
        asset_class="crypto",
        direction="above",
        trigger_price=100.0,
    )
    original = api_mod.app_state.alert_store
    api_mod.app_state.alert_store = store
    try:
        client = TestClient(app)
        resp = client.put(
            f"/alerts/{alert.alert_id}/auto-trade",
            json={"enabled": True, "account_id": "demo", "risk_pct": 0.004},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["auto_trade"] is True
        assert body["account_id"] == "demo"
        assert body["risk_pct"] == 0.004
        listing = client.get("/alerts").json()
        assert listing[0]["auto_trade"] is True
    finally:
        api_mod.app_state.alert_store = original
