import math
from datetime import UTC, datetime, timedelta

import pytest

from atlas.intelligence.indicators import (
    atr,
    bollinger,
    donchian,
    ema_aligned,
    kaufman_efficiency,
    latest,
    macd,
    pct_change,
    rolling_std,
    rsi,
    sma,
    true_range,
    zscore,
)
from atlas.models import Candle


def candle(index, close, spread=0.1):
    return Candle(
        symbol="TEST",
        timeframe="1d",
        timestamp=datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=index),
        open=close,
        high=close + spread,
        low=close - spread,
        close=close,
        volume=100,
    )


def test_sma_warms_up_and_matches_manual_values():
    assert sma([1, 2, 3, 4, 5], 3) == [None, None, 2.0, 3.0, 4.0]


def test_sma_returns_all_none_when_history_is_too_short():
    assert sma([1, 2], 5) == [None, None]


def test_ema_is_seeded_with_sma():
    series = ema_aligned([1, 2, 3, 4, 5], 3)
    assert series[:2] == [None, None]
    assert series[2] == pytest.approx(2.0)
    assert series[3] == pytest.approx(3.0)
    assert series[4] == pytest.approx(4.0)


def test_rolling_std_of_constant_series_is_zero():
    series = rolling_std([5, 5, 5, 5], 2)
    assert series[0] is None
    assert series[-1] == pytest.approx(0.0)


def test_rsi_extremes_and_flat_series():
    rising = list(range(1, 40))
    falling = list(reversed(rising))
    flat = [100.0] * 40
    assert rsi(rising, 14)[-1] == pytest.approx(100.0)
    assert rsi(falling, 14)[-1] == pytest.approx(0.0)
    assert rsi(flat, 14)[-1] == pytest.approx(50.0)


def test_true_range_and_atr_for_constant_two_point_range():
    candles = [candle(index, 100.0, spread=1.0) for index in range(20)]
    assert true_range(candles)[-1] == pytest.approx(2.0)
    atr_series = atr(candles, 14)
    assert atr_series[12] is None
    assert atr_series[-1] == pytest.approx(2.0)


def test_bollinger_bands_collapse_on_constant_series():
    middle, upper, lower = bollinger([5.0] * 30, 20, 2.0)
    assert middle[-1] == pytest.approx(5.0)
    assert upper[-1] == pytest.approx(5.0)
    assert lower[-1] == pytest.approx(5.0)


def test_donchian_channel_uses_the_rolling_window():
    candles = [candle(index, 100.0 + index) for index in range(10)]
    upper, lower, middle = donchian(candles, 3)
    assert upper[-1] == pytest.approx(candles[-1].high)
    assert lower[-1] == pytest.approx(candles[-3].low)
    assert middle[-1] == pytest.approx((upper[-1] + lower[-1]) / 2)


def test_macd_series_align_and_histogram_is_the_difference():
    values = [float(index) for index in range(1, 70)]
    line, signal, histogram = macd(values, 12, 26, 9)
    assert len(line) == len(signal) == len(histogram) == len(values)
    assert line[24] is None
    assert line[-1] is not None and signal[-1] is not None
    assert histogram[-1] == pytest.approx(line[-1] - signal[-1])


def test_zscore_is_zero_for_constant_series():
    assert zscore([7.0] * 30, 20)[-1] == pytest.approx(0.0)


def test_pct_change_warmup_and_values():
    result = pct_change([100.0, 110.0, 99.0])
    assert result[0] is None
    assert result[1] == pytest.approx(0.10)
    assert result[2] == pytest.approx(-0.10)


def test_kaufman_efficiency_separates_trend_from_chop():
    assert kaufman_efficiency([1, 2, 3, 4, 5], 4) == pytest.approx(1.0)
    assert kaufman_efficiency([1, 2, 1, 2, 1], 4) == pytest.approx(0.0)


def test_latest_returns_final_value():
    assert latest([None, 1.0, 2.0]) == 2.0
    assert latest([]) is None


def test_indicators_reject_non_positive_periods():
    with pytest.raises(ValueError):
        sma([1, 2], 0)
    with pytest.raises(ValueError):
        rolling_std([1, 2], -1)
    with pytest.raises(ValueError):
        donchian([candle(0, 100)], 0)


def test_rolling_std_matches_manual_calculation():
    values = [2.0, 4.0, 6.0]
    result = rolling_std(values, 3)
    assert result[-1] == pytest.approx(math.sqrt(8 / 3))
