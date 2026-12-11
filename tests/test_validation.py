from datetime import UTC, datetime, timedelta

from atlas.data.validate import assess, clean_candles, find_gaps
from atlas.models import Candle


def candle(ts, close=100.0, **overrides):
    values = {
        "symbol": "TEST",
        "timeframe": "1d",
        "timestamp": ts,
        "open": close - 0.5,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": 10.0,
        "source": "fixture",
    }
    values.update(overrides)
    return Candle(**values)


def ts(day, hour=0):
    return datetime(2024, 1, day, hour, tzinfo=UTC)


def test_clean_removes_duplicates_keeping_latest_value():
    raw = [candle(ts(1), 100), candle(ts(1), 101), candle(ts(2), 102)]
    cleaned, duplicates, invalid, repaired = clean_candles(raw)
    assert duplicates == 1
    assert invalid == 0
    assert repaired == 0
    assert [c.close for c in cleaned] == [101, 102]


def test_clean_drops_zero_and_impossible_prices():
    raw = [
        candle(ts(1)),
        candle(ts(2), close=0),
        candle(ts(3), open=10, high=5, low=4, close=6),
    ]
    cleaned, _, invalid, _ = clean_candles(raw)
    assert invalid == 2
    assert [c.timestamp for c in cleaned] == [ts(1)]


def test_tiny_ohlc_envelope_violation_is_repaired_not_dropped():
    # Real FX feeds often report a close a few pips above the high.
    raw = [candle(ts(1), close=1.10005, high=1.1000, low=1.0990, open=1.0995)]
    cleaned, _, invalid, repaired = clean_candles(raw)
    assert invalid == 0
    assert repaired == 1
    assert cleaned[0].high == 1.10005


def test_gross_ohlc_violation_is_rejected():
    raw = [candle(ts(1), close=2.0, high=1.0, low=0.9, open=1.0)]
    cleaned, _, invalid, repaired = clean_candles(raw)
    assert invalid == 1
    assert repaired == 0
    assert cleaned == []


def test_weekend_gap_is_not_flagged_for_daily_data():
    friday = ts(5)
    monday = ts(8)
    gaps = find_gaps([candle(friday), candle(monday)], "1d")
    assert gaps == []


def test_late_session_stamp_weekend_is_suppressed():
    # Yahoo daily FX bars are stamped at 23:00 UTC of the previous day.
    thursday_late = ts(4, hour=23)
    sunday_late = ts(7, hour=23)
    gaps = find_gaps([candle(thursday_late), candle(sunday_late)], "1d")
    assert gaps == []


def test_single_weekday_closure_is_treated_as_a_holiday():
    thursday = ts(4)
    monday = ts(8)
    gaps = find_gaps([candle(thursday), candle(monday)], "1d")
    assert gaps == []


def test_multi_weekday_outage_is_flagged():
    monday = ts(1)
    friday = ts(5)
    gaps = find_gaps([candle(monday), candle(friday)], "1d")
    assert len(gaps) == 1
    assert gaps[0].seconds == (friday - monday).total_seconds()


def test_intraday_gap_is_flagged():
    first = ts(1, hour=0)
    third = ts(1, hour=3)
    gaps = find_gaps([candle(first), candle(third)], "1h")
    assert len(gaps) == 1


def test_assess_reports_counts_and_staleness():
    raw = [candle(ts(1)), candle(ts(2)), candle(ts(2), 105), candle(ts(3), close=0)]
    _cleaned, report = assess(raw, "1d", now=ts(3) + timedelta(days=30))
    assert report.total == 4
    assert report.valid == 2
    assert report.duplicates == 1
    assert report.invalid == 1
    assert report.stale is True
    assert not report.ok
    assert report.usable is True
    assert report.latest == ts(2)


def test_assess_clean_dataset_is_ok():
    raw = [candle(ts(1)), candle(ts(2)), candle(ts(3))]
    _cleaned, report = assess(raw, "1d", now=ts(3) + timedelta(hours=1))
    assert report.ok
    assert report.gaps == 0
    assert report.earliest == ts(1)
    assert report.latest == ts(3)
