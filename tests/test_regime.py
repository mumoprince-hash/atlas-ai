from datetime import UTC, datetime, timedelta

from atlas.intelligence.regime import Regime, detect_regime
from atlas.models import Candle


def series(closes, spread=0.2):
    start = datetime(2024, 1, 1, tzinfo=UTC)
    candles = []
    for index, close in enumerate(closes):
        previous = closes[index - 1] if index else close
        candles.append(
            Candle(
                symbol="TEST",
                timeframe="1d",
                timestamp=start + timedelta(days=index),
                open=previous,
                high=max(previous, close) + spread,
                low=min(previous, close) - spread,
                close=close,
                volume=100,
            )
        )
    return candles


def test_rising_series_is_a_trend_up_regime():
    state = detect_regime(series([100.0 + 0.4 * index for index in range(80)]))
    assert state is not None
    assert state.regime == Regime.TREND_UP
    assert state.trend_sign == 1
    assert state.efficiency > 0.8


def test_falling_series_is_a_trend_down_regime():
    state = detect_regime(series([140.0 - 0.4 * index for index in range(80)]))
    assert state is not None
    assert state.regime == Regime.TREND_DOWN
    assert state.trend_sign == -1


def test_alternating_series_is_range_bound():
    closes = [100.0 if index % 2 == 0 else 100.2 for index in range(80)]
    state = detect_regime(series(closes, spread=0.05))
    assert state is not None
    assert state.regime == Regime.RANGE
    assert state.trend_sign == 0


def test_regime_needs_enough_history():
    assert detect_regime(series([100.0 + index for index in range(10)])) is None
