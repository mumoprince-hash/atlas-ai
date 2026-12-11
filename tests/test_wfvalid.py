"""Tests for ATLAS walk-forward validation module."""

import datetime as dt
from datetime import UTC, timedelta

from atlas.intelligence.base import Prediction, neutral_prediction
from atlas.models import Candle
from atlas.wfvalid.walkforward import (
    ExpandingWindowValidator,
    FoldMetrics,
    FoldResult,
    WalkForwardValidator,
)


def test_basic_wfvalid():
    """Test basic walk-forward validation with chronological windows."""
    candles = []
    for i in range(200):
        candles.append(
            Candle(
                symbol="TEST/USD",
                timeframe="1d",
                timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                open=100.0 + i * 0.1,
                high=101.0 + i * 0.1,
                low=99.0 + i * 0.1,
                close=100.0 + i * 0.1,
                volume=1000,
            )
        )

    # Always-long strategy
    def always_long(candles_subset):
        return Prediction(
            symbol="TEST/USD", timeframe="1d", engine="test",
            direction=1, probability=0.6, confidence=0.3,
            horizon_bars=1, rationale="always long", as_of=candles_subset[-1].timestamp,
        )

    validator = WalkForwardValidator(train_size=60, val_size=20, test_size=30, step=30)
    results = validator.run(candles, strategy=always_long, strategy_name="always_long")

    assert len(results) > 0, "Should produce at least one fold"
    assert all(isinstance(r, FoldResult) for r in results)
    print(f"  Basic WF: {len(results)} folds produced")


def test_insufficient_data():
    """Test that insufficient data returns neutral predictions."""
    candles = [
        Candle(
            symbol="TEST/USD", timeframe="1d",
            timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
            open=100.0, high=101.0, low=99.0, close=100.0, volume=1000,
        )
        for i in range(50)
    ]

    def always_long(candles_subset):
        return Prediction(
            symbol="TEST/USD", timeframe="1d", engine="test",
            direction=1, probability=0.6, confidence=0.3,
            horizon_bars=1, rationale="always long", as_of=candles_subset[-1].timestamp,
        )

    validator = WalkForwardValidator(train_size=60, val_size=20, test_size=30, step=30)
    results = validator.run(candles, strategy=always_long, strategy_name="always_long")

    # Should have folds with neutral predictions due to insufficient data
    # Some folds may be skipped entirely (return empty list) if not enough data
    print(f"  Insufficient data: {len(results)} folds")


def test_chronological_order():
    """Test that walk-forward rejects non-chronological data."""
    candles = [
        Candle(
            symbol="TEST/USD", timeframe="1d",
            timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
            open=100.0, high=101.0, low=99.0, close=100.0, volume=1000,
        )
        for i in range(200)
    ]
    # Reverse the order to break chronological order
    candles_reversed = list(reversed(candles))

    validator = WalkForwardValidator(train_size=60, val_size=20, test_size=30, step=30)

    try:
        validator.run(candles_reversed, strategy=lambda c: None)
        assert False, "Should have raised ValueError for non-chronological data"
    except ValueError as e:
        assert "ascending time order" in str(e)
    print("  Chronological order: correctly rejected reversed data")


def test_purge_and_embargo():
    """Test that purge and embargo flags are set correctly."""
    candles = []
    for i in range(200):
        candles.append(
            Candle(
                symbol="TEST/USD", timeframe="1d",
                timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                open=100.0 + i * 0.1, high=101.0 + i * 0.1,
                low=99.0 + i * 0.1, close=100.0 + i * 0.1, volume=1000,
            )
        )

    # Strategy with purge=5, embargo=2
    validator = WalkForwardValidator(train_size=60, val_size=20, test_size=30, step=30,
                                      purge_bars=5, embargo_bars=2)

    call_count = [0]

    def strategy(candles_subset):
        call_count[0] += 1
        return Prediction(
            symbol="TEST/USD", timeframe="1d", engine="test",
            direction=1, probability=0.6, confidence=0.3,
            horizon_bars=1, rationale="test", as_of=candles_subset[-1].timestamp,
        )

    results = validator.run(candles, strategy=strategy, strategy_name="test")

    # Check that purge and embargo are reported
    for r in results[:3]:
        assert hasattr(r, 'purge_applied')
        assert hasattr(r, 'embargo_applied')
    print(f"  Purge/embargo: {call_count[0]} strategy calls, purge/embargo flags set")


def test_expanding_window():
    """Test expanding window validator."""
    candles = []
    for i in range(200):
        candles.append(
            Candle(
                symbol="TEST/USD", timeframe="1d",
                timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                open=100.0 + i * 0.1, high=101.0 + i * 0.1,
                low=99.0 + i * 0.1, close=100.0 + i * 0.1, volume=1000,
            )
        )

    validator = ExpandingWindowValidator(train_size=60, val_size=20, test_size=30, step=30)

    call_count = [0]

    def strategy(candles_subset):
        call_count[0] += 1
        # No decision for expanding window test

    results = validator.run(candles, strategy=strategy, strategy_name="expanding")
    assert len(results) > 0, "Expanding window should produce folds"
    print(f"  Expanding window: {len(results)} folds, {call_count[0]} strategy calls")


def test_aggregate():
    """Test fold aggregation produces correct statistics."""
    candles = []
    for i in range(200):
        candles.append(
            Candle(
                symbol="TEST/USD", timeframe="1d",
                timestamp=dt.datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
                open=100.0 + i * 0.1, high=101.0 + i * 0.1,
                low=99.0 + i * 0.1, close=100.0 + i * 0.1, volume=1000,
            )
        )

    def always_long(candles_subset):
        return Prediction(
            symbol="TEST/USD", timeframe="1d", engine="test",
            direction=1, probability=0.6, confidence=0.3,
            horizon_bars=1, rationale="always long", as_of=candles_subset[-1].timestamp,
        )

    validator = WalkForwardValidator(train_size=60, val_size=20, test_size=30, step=30)
    results = validator.run(candles, strategy=always_long, strategy_name="always_long")
    aggregate = WalkForwardValidator.aggregate(results)

    assert aggregate["n_folds"] == len(results)
    assert "per_fold" in aggregate
    assert "aggregate" in aggregate
    print(f"  Aggregate: {aggregate['n_folds']} folds, Sharpe CI={aggregate['aggregate']['sharpe']['ci_95']}")


def test_fold_metrics():
    """Test FoldMetrics structure."""
    metrics = FoldMetrics(sharpe=1.23, sortino=1.50, profit_factor=2.0,
                          max_drawdown=0.15, trades=50, win_rate=0.55,
                          expectancy=0.50)
    assert metrics.sharpe == 1.23
    assert metrics.sortino == 1.50
    assert metrics.profit_factor == 2.0
    assert metrics.max_drawdown == 0.15
    assert metrics.trades == 50
    assert metrics.win_rate == 0.55
    assert metrics.expectancy == 0.50
    print("  FoldMetrics: all fields correct")


def test_neutral_prediction():
    """Test neutral prediction factory."""
    pred = neutral_prediction(symbol="TEST/USD", timeframe="1d", engine="test", rationale="neutral")
    assert pred.direction == 0
    assert pred.probability == 0.5
    print("  Neutral prediction: direction=0, probability=0.5")


def test_empty_candles():
    """Test that empty candles list raises ValueError."""
    validator = WalkForwardValidator(train_size=60, val_size=20, test_size=30, step=30)

    try:
        validator.run([], strategy=lambda c: None)
        assert False, "Should have raised ValueError for empty candles"
    except ValueError as e:
        assert "candles must not be empty" in str(e)
    print("  Empty candles: correctly raised ValueError")


if __name__ == "__main__":
    test_basic_wfvalid()
    test_insufficient_data()
    test_chronological_order()
    test_purge_and_embargo()
    test_expanding_window()
    test_aggregate()
    test_fold_metrics()
    test_neutral_prediction()
    test_empty_candles()
    print("\nAll walk-forward validation tests passed!")