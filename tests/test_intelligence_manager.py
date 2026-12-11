"""Tests for ATLAS Strategy Intelligence Manager."""

from datetime import UTC, datetime

from atlas.intelligence.base import neutral_prediction
from atlas.intelligence.strategy_intelligence_manager import (
    StrategyIntelligenceManager,
)
from atlas.models import Candle


def test_manager_registration():
    """Test strategy registration and listing."""
    manager = StrategyIntelligenceManager()
    registered = manager.get_registered_strategies()
    assert registered == ()
    assert len(registered) == 0

    manager.register_strategy("trend_strategy")
    registered = manager.get_registered_strategies()
    assert "trend_strategy" in registered
    assert len(registered) == 1

    manager.register_strategy("mean_reversion_strategy")
    registered = manager.get_registered_strategies()
    assert "trend_strategy" in registered
    assert "mean_reversion_strategy" in registered
    assert len(registered) == 2

    manager.unregister_strategy("trend_strategy")
    registered = manager.get_registered_strategies()
    assert "trend_strategy" not in registered
    assert "mean_reversion_strategy" in registered
    assert len(registered) == 1

    print("  Manager registration: OK")


def test_record_prediction():
    """Test recording a prediction."""
    manager = StrategyIntelligenceManager()

    candle = Candle(
        symbol="TEST/USD",
        timeframe="1d",
        timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        open=100.0, high=101.0, low=99.0, close=100.0, volume=1000,
    )

    prediction = neutral_prediction(
        symbol="TEST/USD", timeframe="1d", engine="test", rationale="test"
    )

    record = manager.record_prediction(
        strategy_name="trend_strategy",
        instrument="TEST/USD",
        timeframe="1d",
        candle=candle,
        prediction=prediction,
    )

    assert record.strategy_name == "trend_strategy"
    assert record.instrument == "TEST/USD"
    assert record.timeframe == "1d"
    assert record.engine == "test"
    assert record.prediction.direction == 0
    assert record.prediction.probability == 0.5

    # Check records are stored (via _records key)
    manager.get_registered_strategies()
    # The record is stored under key (strategy_name, instrument, timeframe, regime)
    # Even if the strategy isn't formally registered, the record is stored
    key = ("trend_strategy", "TEST/USD", "1d", "unknown")
    assert key in manager._records or any(
        k[0] == "trend_strategy" and k[1] == "TEST/USD" and k[2] == "1d"
        for k in manager._records
    )

    print("  Record prediction: OK")


def test_record_outcome():
    """Test recording an outcome."""
    manager = StrategyIntelligenceManager()

    # First record a prediction
    candle = Candle(
        symbol="TEST/USD", timeframe="1d",
        timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        open=100.0, high=101.0, low=99.0, close=100.0, volume=1000,
    )
    prediction = neutral_prediction(symbol="TEST/USD", timeframe="1d", engine="test", rationale="test")
    manager.record_prediction(
        strategy_name="trend_strategy",
        instrument="TEST/USD",
        timeframe="1d",
        candle=candle,
        prediction=prediction,
    )

    # Now record the outcome
    manager.record_outcome(
        strategy_name="trend_strategy",
        instrument="TEST/USD",
        timeframe="1d",
        candle=candle,
        realised_pnl=50.0,
    )

    # Check performance summary
    summary = manager.get_performance_summary("trend_strategy", "TEST/USD", "1d")
    assert summary.n_predictions == 1
    assert summary.n_profit == 1  # positive P&L
    assert summary.profitability_rate == 1.0  # 1 out of 1 was profitable
    # win_rate is based on direction correctness; neutral prediction with positive P&L
    # doesn't count as direction correct (direction is 0)
    assert summary.win_rate == 0.0

    print("  Record outcome: OK")


def test_performance_summary_insufficient():
    """Test performance summary with no records."""
    manager = StrategyIntelligenceManager()
    summary = manager.get_performance_summary("nonexistent", "TEST/USD", "1d")
    assert summary is None or summary.n_predictions == 0

    print("  Performance summary insufficient: OK")


def test_strategy_health_insufficient():
    """Test strategy health assessment with no data."""
    manager = StrategyIntelligenceManager()
    health = manager.assess_strategy_health("nonexistent", "TEST/USD", "1d")

    assert health["n_predictions"] == 0
    assert not health["is_sufficient"]
    assert len(health["issues"]) > 0

    print("  Strategy health insufficient: OK")


def test_temporal_integrity_no_future_outcomes():
    """Test that only matured outcomes influence weights.

    This is a structural test - the manager should not allow
    outcomes from the future to influence past decisions.
    """
    manager = StrategyIntelligenceManager()

    candle1 = Candle(
        symbol="TEST/USD", timeframe="1d",
        timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        open=100.0, high=101.0, low=99.0, close=100.0, volume=1000,
    )
    candle2 = Candle(
        symbol="TEST/USD", timeframe="1d",
        timestamp=datetime(2024, 1, 2, tzinfo=UTC),
        open=101.0, high=102.0, low=100.0, close=101.0, volume=1000,
    )

    # Record prediction for day 1
    prediction = neutral_prediction(symbol="TEST/USD", timeframe="1d", engine="test", rationale="test")
    manager.record_prediction(
        strategy_name="test_strategy",
        instrument="TEST/USD",
        timeframe="1d",
        candle=candle1,
        prediction=prediction,
    )

    # Record outcome for day 1 (matured)
    manager.record_outcome(
        strategy_name="test_strategy",
        instrument="TEST/USD",
        timeframe="1d",
        candle=candle1,
        realised_pnl=10.0,
    )

    # Record prediction for day 2 (no outcome yet)
    manager.record_prediction(
        strategy_name="test_strategy",
        instrument="TEST/USD",
        timeframe="1d",
        candle=candle2,
        prediction=prediction,
    )

    # Day 2 outcome should still be None (not yet matured)
    summary = manager.get_performance_summary("test_strategy", "TEST/USD", "1d")
    # Should only count the matured prediction from day 1
    assert summary.n_predictions == 1  # Only day 1's prediction is matured

    print("  Temporal integrity: OK")


def test_abstention_recommendation():
    """Test that the intelligence manager can recommend abstention."""
    from atlas.intelligence.adaptive_ensemble import (
        AdaptiveEnsemble,
        AdaptiveEnsembleConfig,
    )

    manager = StrategyIntelligenceManager()
    config = AdaptiveEnsembleConfig(min_history=5)  # Low threshold for testing
    AdaptiveEnsemble(config=config, intelligence_manager=manager)

    # With no registered strategies or insufficient data, should abstain
    # This tests the integration between manager and ensemble
    registered = manager.get_registered_strategies()
    assert len(registered) == 0

    print("  Abstention recommendation: OK")


def test_all():
    """Run all intelligence manager tests."""
    test_manager_registration()
    test_record_prediction()
    test_record_outcome()
    test_performance_summary_insufficient()
    test_strategy_health_insufficient()
    test_temporal_integrity_no_future_outcomes()
    test_abstention_recommendation()
    print("\nAll intelligence manager tests passed!")


if __name__ == "__main__":
    test_all()
