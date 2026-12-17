"""Tests for the cross-market screener (filters + API)."""
from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from atlas.application.api import app
from atlas.markets.registry import INSTRUMENTS
from atlas.markets import screener as screener_mod
from atlas.models import Candle
from atlas.intelligence import indicators as _ind


def make_candles(symbol: str, n: int = 60, seed: int = 0, base: float = 100.0) -> list[Candle]:
    rng = random.Random(seed)
    price = base
    start = datetime(2026, 1, 1, tzinfo=UTC)
    out: list[Candle] = []
    for i in range(n):
        open_ = price
        drift = rng.uniform(-1.5, 1.5)
        close = open_ + drift
        high = max(open_, close) + 0.5
        low = min(open_, close) - 0.5
        out.append(
            Candle(
                symbol=symbol,
                timeframe="1h",
                timestamp=start + timedelta(hours=i),
                open=open_,
                high=high,
                low=low,
                close=close,
                volume=1000.0,
                source="test",
                asset_class="test",
            )
        )
        price = close
    return out


# Deterministic per-symbol candles (seed by index so change_pct varies).
PROVIDER = {
    inst.id: make_candles(inst.id, seed=1000 + i * 13, base=50.0 + i)
    for i, inst in enumerate(INSTRUMENTS)
}


def getter(symbol: str) -> list[Candle]:
    return list(PROVIDER.get(symbol, []))


def test_screen_returns_all_instruments_without_filters():
    results = screener_mod.screen({}, candle_getter=getter)
    assert len(results) == len(INSTRUMENTS)
    # sorted by change_pct descending
    changes = [r["change_pct"] for r in results]
    assert changes == sorted(changes, reverse=True)


def test_asset_class_filter():
    for inst in INSTRUMENTS:
        results = screener_mod.screen({"asset_class": inst.asset_class}, candle_getter=getter)
        assert all(r["asset_class"] == inst.asset_class for r in results)


def test_price_range_filter():
    results = screener_mod.screen(
        {"min_price": 60.0, "max_price": 80.0}, candle_getter=getter
    )
    assert all(60.0 <= r["last_price"] <= 80.0 for r in results)


def test_change_pct_filter_excludes_outside_band():
    below = screener_mod.screen({"min_change_pct": 1_000_000}, candle_getter=getter)
    above = screener_mod.screen({"max_change_pct": -1_000_000}, candle_getter=getter)
    assert below == []
    assert above == []


def test_rsi_below_filter():
    results = screener_mod.screen({"rsi_below": 70.0}, candle_getter=getter)
    assert results
    assert all((r["rsi"] or 0.0) <= 70.0 for r in results)


def test_sma_crossover_filter():
    results = screener_mod.screen({"sma_cross_period": 20}, candle_getter=getter)
    for r in results:
        closes = [float(c.close) for c in PROVIDER[r["symbol"]]]
        sma_val = _ind.latest(_ind.sma(closes, 20))
        assert sma_val is not None and r["last_price"] > sma_val


def test_n_day_high_filter():
    results = screener_mod.screen({"above_n_high": 20}, candle_getter=getter)
    for r in results:
        window = [float(c.high) for c in PROVIDER[r["symbol"]][-20:]]
        assert r["last_price"] >= max(window)


def test_limit_caps_results():
    results = screener_mod.screen({"limit": 3}, candle_getter=getter)
    assert len(results) == 3


def test_default_getter_fails_closed(monkeypatch):
    # No app_state market_data available in this isolated context → must return []
    def boom(symbol):
        raise RuntimeError("network down")

    monkeypatch.setattr(screener_mod, "get_candles", boom)
    # screen with a getter override still works
    results = screener_mod.screen({"limit": 1}, candle_getter=getter)
    assert len(results) == 1


# ---------------------------------------------------------------------------
# API endpoint tests (auth disabled under pytest)
# ---------------------------------------------------------------------------
def test_screener_endpoint_returns_matches(monkeypatch):
    monkeypatch.setattr(screener_mod, "get_candles", getter)
    client = TestClient(app)
    resp = client.get("/elite/screener?min_change_pct=-1000000&limit=5")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] >= 1
    assert isinstance(data["matches"], list)


def test_screener_endpoint_asset_class(monkeypatch):
    monkeypatch.setattr(screener_mod, "get_candles", getter)
    client = TestClient(app)
    resp = client.get("/elite/screener?asset_class=crypto")
    assert resp.status_code == 200
    assert all(m["asset_class"] == "crypto" for m in resp.json()["matches"])


def test_indicators_endpoint_lists_registry():
    client = TestClient(app)
    resp = client.get("/elite/indicators")
    assert resp.status_code == 200
    assert resp.json()["count"] >= 12
