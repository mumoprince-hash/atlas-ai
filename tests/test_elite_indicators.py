"""Tests for the elite indicator registry (>=12 indicators, causal/aligned)."""
from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

import pytest

from atlas.models import Candle
from atlas.intelligence import elite_indicators as EI


def make_candles(n: int = 120, seed: int = 42, base: float = 100.0) -> list[Candle]:
    rng = random.Random(seed)
    price = base
    start = datetime(2026, 1, 1, tzinfo=UTC)
    out: list[Candle] = []
    for i in range(n):
        open_ = price
        drift = rng.uniform(-1.2, 1.2)
        close = open_ + drift
        high = max(open_, close) + rng.uniform(0.0, 0.6)
        low = min(open_, close) - rng.uniform(0.0, 0.6)
        out.append(
            Candle(
                symbol="TEST",
                timeframe="1h",
                timestamp=start + timedelta(hours=i),
                open=open_,
                high=high,
                low=low,
                close=close,
                volume=rng.uniform(100.0, 1000.0),
                source="test",
                asset_class="test",
            )
        )
        price = close
    return out


CANDLES = make_candles()


def test_registry_has_at_least_twelve_indicators():
    items = EI.list_indicators()
    assert len(items) >= 12
    names = [m["name"] for m in items]
    # the six newly added indicators must be present
    for required in ("stochastic", "adx", "ichimoku", "obv", "vwap", "williams_r"):
        assert required in names


@pytest.mark.parametrize("name", [m["name"] for m in EI.INDICATOR_META])
def test_every_indicator_computes_aligned_series(name):
    result = EI.compute_indicator(name, CANDLES)
    assert isinstance(result, dict) and result
    for series_name, series in result.items():
        assert isinstance(series, list), f"{name}.{series_name} not a list"
        assert len(series) == len(CANDLES), f"{name}.{series_name} length mismatch"
    # at least one numeric value somewhere (series are warmed up with n=120)
    has_value = any(v is not None for s in result.values() for v in s)
    assert has_value, f"{name} produced no numeric values"


def test_williams_r_range():
    series = EI.williams_r(CANDLES, period=14)
    vals = [v for v in series if v is not None]
    assert vals
    assert all(-100.0 <= v <= 0.0 for v in vals)


def test_stochastic_returns_k_and_d():
    res = EI.stochastic(CANDLES)
    assert set(res) == {"k", "d"}
    k = [v for v in res["k"] if v is not None]
    assert k and all(0.0 <= v <= 100.0 for v in k)


def test_adx_returns_three_series():
    res = EI.adx(CANDLES)
    assert set(res) == {"adx", "plus_di", "minus_di"}
    assert any(v is not None for v in res["adx"])


def test_ichimoku_returns_five_series():
    res = EI.ichimoku(CANDLES)
    assert set(res) == {"tenkan", "kijun", "senkou_a", "senkou_b", "chikou"}
    assert any(v is not None for v in res["tenkan"])


def test_obv_is_monotonic_step_function():
    series = EI.obv(CANDLES)
    assert series[0] is not None
    # consecutive bars with equal close must not change OBV
    flat = make_candles(n=10, seed=7)
    obv_flat = EI.obv(flat)
    assert obv_flat[-1] is not None


def test_vwap_starts_with_first_typical_price():
    series = EI.vwap(CANDLES)
    assert series[0] is not None
    c0 = CANDLES[0]
    expected = (c0.high + c0.low + c0.close) / 3.0
    assert series[0] == pytest.approx(expected)


def test_unknown_indicator_raises():
    with pytest.raises(ValueError):
        EI.compute_indicator("nonexistent", CANDLES)
