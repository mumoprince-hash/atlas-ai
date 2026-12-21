"""Tests for the pre-trade recommendation engine and its prediction self-vet.

All market data is synthetic and injected; nothing here touches the network.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from atlas.application.api import app
from atlas.ledger.service import LedgerService
from atlas.ledger.store import LedgerStore
from atlas.markets import recommendations as rec
from atlas.markets import track_record as track
from atlas.markets.recommendations import Market
from atlas.models import Candle


def make_candles(
    symbol: str = "TEST/USD",
    n: int = 120,
    drift: float = 1.0,
    base: float = 500.0,
    timeframe: str = "1h",
    wick: float = 0.25,
) -> list[Candle]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    out: list[Candle] = []
    price = base
    for i in range(n):
        open_ = price
        close = open_ + drift
        out.append(
            Candle(
                symbol=symbol,
                timeframe=timeframe,
                timestamp=start + timedelta(hours=i),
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


def fake_getter(drift: float):
    def getter(symbol: str, timeframe: str, bars: int) -> list[Candle]:
        return make_candles(symbol, n=min(bars, 160), drift=drift)

    return getter


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def test_uptrend_scores_long():
    score = rec.score_series(make_candles(drift=1.0))
    assert score.side == "long"
    assert score.confidence >= rec.ACTION_THRESHOLD
    assert score.reasons


def test_downtrend_scores_short():
    score = rec.score_series(make_candles(drift=-1.0))
    assert score.side == "short"
    assert score.confidence >= rec.ACTION_THRESHOLD


def test_flat_market_stays_neutral():
    # Alternating +/- moves: no persistent direction, so the model must abstain.
    start = datetime(2026, 1, 1, tzinfo=UTC)
    candles: list[Candle] = []
    price = 100.0
    for i in range(120):
        open_ = price
        close = open_ + (0.2 if i % 2 == 0 else -0.2)
        candles.append(
            Candle(
                symbol="TEST/USD",
                timeframe="1h",
                timestamp=start + timedelta(hours=i),
                open=open_,
                high=max(open_, close) + 0.05,
                low=min(open_, close) - 0.05,
                close=close,
                volume=1000.0,
                source="test",
                asset_class="crypto",
            )
        )
        price = close
    score = rec.score_series(candles)
    assert score.side == "no_trade"
    assert score.confidence < rec.ACTION_THRESHOLD


def test_score_is_causal():
    """A score at bar i must not change when later bars are added."""
    candles = make_candles(drift=0.7)
    cutoff = len(candles) - 20
    truncated = rec._bundle(candles[: cutoff + 1])
    full = rec._bundle(candles)
    early = rec.score_at(truncated, cutoff)
    late = rec.score_at(full, cutoff)
    assert early.score == late.score
    assert early.side == late.side


def test_levels_respect_atr_and_rr():
    levels = rec.build_levels(close=100.0, atr=2.0, side="long")
    assert levels is not None
    assert levels["stop"] == pytest.approx(97.0)
    assert levels["target"] == pytest.approx(106.0)
    assert levels["rr"] == pytest.approx(2.0)


def test_build_levels_none_without_atr():
    assert rec.build_levels(close=100.0, atr=None, side="long") is None
    assert rec.build_levels(close=100.0, atr=1.0, side="no_trade") is None


def test_size_position_risks_requested_fraction():
    sizing = rec.size_position(equity=10_000.0, risk_pct=0.01, entry=100.0, stop=99.0)
    assert sizing["risk_amount"] == pytest.approx(100.0 * rec.RISK_HEADROOM)
    assert sizing["actual_risk"] < 100.0  # strictly inside the RiskGate limit
    assert sizing["actual_risk"] == pytest.approx(sizing["risk_amount"], rel=1e-6)
    assert sizing["capped_by_cash"] is False


def test_size_position_caps_at_cash():
    sizing = rec.size_position(equity=1_000.0, risk_pct=0.01, entry=100.0, stop=99.9)
    assert sizing["capped_by_cash"] is True
    assert sizing["notional"] == pytest.approx(1_000.0, rel=1e-6)


# ---------------------------------------------------------------------------
# Scan / recommend
# ---------------------------------------------------------------------------
def test_scan_covers_whole_universe_and_reports_skips():
    scan = rec.scan_markets(refresh=True, candle_getter=fake_getter(1.0))
    assert scan["universe_size"] == len(rec.UNIVERSE)
    assert scan["scanned"] == len(rec.UNIVERSE)
    # Registry instruments that still have no provider (kraken) are reported, not hidden.
    symbols = {s["symbol"] for s in scan["skipped"]}
    assert "BTC/USDT" in symbols
    assert all("reason" in s for s in scan["skipped"])


def test_universe_covers_every_served_asset_class():
    classes = {m.asset_class for m in rec.UNIVERSE}
    assert {"crypto", "forex", "stocks", "etf", "indices", "metals", "commodities"} <= classes
    yahoo_markets = [m for m in rec.UNIVERSE if m.provider == "yahoo"]
    assert yahoo_markets, "yahoo coverage must be wired"
    assert all(m.timeframe == "1d" for m in yahoo_markets)


def test_default_getter_routes_yahoo_instruments(monkeypatch):
    calls: dict[str, tuple] = {}

    class StubYahoo:
        def fetch(self, source_symbol: str, timeframe: str, bars: int):
            calls["args"] = (source_symbol, timeframe, bars)
            return make_candles("SPX", n=bars, drift=1.0, timeframe="1d")

    monkeypatch.setattr(rec, "_yahoo_adapter", lambda: StubYahoo())
    candles = rec.default_candle_getter("SPX", "1d", 80)
    # Canonical app id maps onto the provider ticker.
    assert calls["args"] == ("^GSPC", "1d", 80)
    assert candles


def test_scan_records_per_instrument_failures():
    def broken(symbol: str, timeframe: str, bars: int):
        if symbol == "BTC/USD":
            raise RuntimeError("provider down")
        return make_candles(symbol, n=120, drift=0.5)

    scan = rec.scan_markets(refresh=True, candle_getter=broken)
    assert scan["scanned"] == len(rec.UNIVERSE) - 1
    assert any(s["symbol"] == "BTC/USD" and "provider down" in s["reason"] for s in scan["skipped"])


def test_recommend_ranks_by_confidence_and_sizes():
    payload = rec.recommend(limit=5, equity=10_000.0, candle_getter=fake_getter(1.0))
    assert payload["live"] is False
    assert payload["count"] <= 5
    confidences = [r["confidence"] for r in payload["recommendations"]]
    assert confidences == sorted(confidences, reverse=True)
    for item in payload["recommendations"]:
        assert item["actionable"] is True
        assert item["sizing"]["quantity"] > 0


def test_recommend_asset_class_filter():
    payload = rec.recommend(asset_class="forex", candle_getter=fake_getter(-1.0))
    assert payload["recommendations"]
    assert all(r["asset_class"] == "forex" for r in payload["recommendations"])


# ---------------------------------------------------------------------------
# Self-vet (walk-forward)
# ---------------------------------------------------------------------------
def test_walk_forward_grades_every_call():
    market = Market("TEST/USD", "crypto", "1h", "test", 5)
    result = rec.walk_forward(market, make_candles(drift=0.5), samples=20)
    assert result["samples"] > 0
    assert result["samples"] == len(result["rows"])
    assert 0.0 <= result["accuracy_pct"] <= 100.0
    for row in result["rows"]:
        assert row["correct"] == (row["return_pct"] > 0)


def test_walk_forward_short_series_is_reported_not_guessed():
    market = Market("TEST/USD", "crypto", "1h", "test", 24)
    result = rec.walk_forward(market, make_candles(drift=0.5, n=40))
    assert result["samples"] == 0
    assert "reason" in result


def test_walk_forward_gains_are_side_adjusted():
    """A correct short has a positive trade return even though price fell."""
    market = Market("TEST/USD", "crypto", "1h", "test", 5)
    result = rec.walk_forward(market, make_candles(drift=-0.5), samples=10)
    assert result["rows"]
    assert all(row["side"] == "short" for row in result["rows"])
    assert all(row["return_pct"] > 0 for row in result["rows"])
    assert result["accuracy_pct"] == 100.0


def test_self_vet_aggregates_percentages():
    result = rec.self_vet(samples=10, refresh=True, candle_getter=fake_getter(1.0))
    assert result["overall"]["samples"] > 0
    assert 0.0 <= result["overall"]["accuracy_pct"] <= 100.0
    assert result["by_instrument"]
    assert {b["band"] for b in result["by_confidence"]}


# ---------------------------------------------------------------------------
# Ledger integration
# ---------------------------------------------------------------------------
def _idea(symbol: str = "BTC/USD", side: str = "long", ts: str | None = None) -> dict:
    return {
        "symbol": symbol,
        "asset_class": "crypto",
        "timeframe": "1h",
        "provider": "coinbase",
        "side": side,
        "actionable": True,
        "confidence": 0.62,
        "last_price": 100.0,
        "atr": 1.0,
        "levels": {"entry": 100.0, "stop": 98.5, "target": 103.0, "rr": 2.0},
        "components": {"ema_trend": 1.0, "macd": 1.0},
        "reasons": ["EMA20 above EMA50"],
        "horizon_bars": 2,
        "decision_candle_timestamp": ts or "2026-01-01T01:00:00+00:00",
        "decision_bar_index": 1,
    }


def test_persist_predictions_is_deduplicated(tmp_path):
    service = LedgerService(LedgerStore(tmp_path / "ledger.db"))
    assert track.persist_predictions(service, [_idea()]) == 1
    assert track.persist_predictions(service, [_idea()]) == 0
    rows = service.list_predictions(model_id=track.MODEL_ID)
    assert len(rows) == 1
    assert rows[0].direction == 1
    assert rows[0].prediction_type == "strategy_signal"


def test_report_resolves_and_grades(tmp_path):
    service = LedgerService(LedgerStore(tmp_path / "ledger.db"))
    track.persist_predictions(service, [_idea()])

    candles = make_candles("BTC/USD", n=10, drift=1.0)  # rises after the decision bar
    report = track.report(
        service,
        candle_getter=lambda symbol, timeframe, bars: candles,
        limit=10,
    )
    assert report["totals"]["predictions"] == 1
    assert report["totals"]["matured"] == 1
    assert report["accuracy"]["accuracy_pct"] == 100.0
    row = report["rows"][0]
    assert row["correct"] is True
    assert row["return_pct"] > 0


def test_report_marks_a_wrong_call(tmp_path):
    service = LedgerService(LedgerStore(tmp_path / "ledger.db"))
    track.persist_predictions(service, [_idea()])

    candles = make_candles("BTC/USD", n=10, drift=-1.0)  # falls after the decision bar
    report = track.report(
        service,
        candle_getter=lambda symbol, timeframe, bars: candles,
        limit=10,
    )
    assert report["accuracy"]["accuracy_pct"] == 0.0
    assert report["rows"][0]["correct"] is False
    assert report["rows"][0]["return_pct"] < 0


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------
def test_recommendations_endpoint(monkeypatch):
    monkeypatch.setattr(rec, "default_candle_getter", fake_getter(1.0))
    rec.reset_cache()
    client = TestClient(app)
    resp = client.get("/elite/recommendations?limit=3&refresh=true&record=false")
    assert resp.status_code == 200
    data = resp.json()
    assert data["universe_size"] == len(rec.UNIVERSE)
    assert data["count"] <= 3
    assert "skipped" in data
    assert data["recorded_predictions"] == 0


def test_self_vet_endpoint(monkeypatch):
    monkeypatch.setattr(rec, "default_candle_getter", fake_getter(1.0))
    rec.reset_cache()
    client = TestClient(app)
    resp = client.get("/elite/self-vet?samples=8&refresh=true")
    assert resp.status_code == 200
    assert "overall" in resp.json()


def test_demo_trade_rejects_unknown_symbol():
    client = TestClient(app)
    resp = client.post(
        "/elite/demo/trade",
        json={"account_id": "demo-test", "symbol": "NOTREAL/XYZ"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["executed"] is False
    assert "universe" in data["reason"]


def test_demo_trade_accepts_long_short_vocabulary(monkeypatch):
    """The ideas feed sends long/short; the order path must not reject it."""
    monkeypatch.setattr(rec, "default_candle_getter", fake_getter(1.0))
    rec.reset_cache()
    client = TestClient(app)
    # Fake uptrend => live read is long, so a "sell" request must be refused as a
    # contradiction (proving "sell" mapped onto the order vocabulary at all).
    resp = client.post(
        "/elite/demo/trade",
        json={"account_id": "demo", "symbol": "BTC/USD", "side": "sell"},
    )
    assert "contradicts the live read" in resp.json()["reason"]

    resp = client.post(
        "/elite/demo/trade",
        json={"account_id": "demo", "symbol": "BTC/USD", "side": "hold"},
    )
    assert "unknown side" in resp.json()["reason"]


def test_demo_trade_executes_a_short_and_keeps_equity_honest(monkeypatch):
    """SHORT reads must fill, stop above entry, and not inflate account equity."""
    monkeypatch.setattr(rec, "default_candle_getter", fake_getter(-1.0))
    rec.reset_cache()
    client = TestClient(app)
    account_id = "short-exec-test"
    client.post("/elite/demo/account", json={"account_id": account_id, "initial_capital": 10_000})

    resp = client.post("/elite/demo/trade", json={"account_id": account_id, "symbol": "BTC/USD"})
    data = resp.json()
    assert data["executed"] is True, data["reason"]
    order = data["order"]
    assert order["side"] == "sell"
    assert order["status"] == "FILLED"
    # Stop sits above the entry for a short.
    assert float(order["stop_loss_price"]) > float(order["average_fill_price"])
    # Short proceeds live in cash; equity must stay near the starting balance.
    assert data["account"]["total_equity"] == pytest.approx(10_000.0, rel=0.02)

    # The position can be flattened again through the close endpoint.
    positions = client.get(f"/elite/paper/{account_id}/positions").json()["positions"]
    assert len(positions) == 1
    closed = client.post(
        f"/elite/paper/{account_id}/positions/{positions[0]['position_id']}/close"
    ).json()
    assert closed["closed"] is True
    assert client.get(f"/elite/paper/{account_id}/positions").json()["count"] == 0
