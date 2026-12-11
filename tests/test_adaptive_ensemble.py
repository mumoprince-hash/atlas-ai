"""Tests for ATLAS Adaptive Ensemble."""


from atlas.intelligence.adaptive_ensemble import (
    AdaptiveEnsemble,
    direction_valid,
)
from atlas.intelligence.base import neutral_prediction
from atlas.intelligence.strategy_intelligence_manager import (
    StrategyIntelligenceManager,
)


def test_ensemble_empty_predictions():
    """Test ensemble with no predictions."""
    ensemble = AdaptiveEnsemble()
    combined = ensemble.combine(
        predictions=[],
        instruments=["TEST/USD"],
        timeframe="1d",
    )
    assert combined.direction == 0
    assert combined.probability == 0.5
    assert combined.confidence == 0.0

    print("  Ensemble empty predictions: OK")


def test_ensemble_all_excluded():
    """Test ensemble when all strategies are excluded."""
    from atlas.intelligence.strategy_intelligence_manager import (
        StrategyIntelligenceManager,
    )

    manager = StrategyIntelligenceManager()
    ensemble = AdaptiveEnsemble(intelligence_manager=manager)

    # Register a strategy with the SAME name as the prediction engine
    manager.register_strategy("test")

    combined = ensemble.combine(
        predictions=[neutral_prediction(symbol="TEST/USD", timeframe="1d", engine="test", rationale="test")],
        instruments=["TEST/USD"],
        timeframe="1d",
    )

    # Should abstain since strategy has no data / excluded
    assert combined.direction == 0

    print("  Ensemble all excluded: OK")


def test_direction_valid():
    """Test direction validation."""
    assert direction_valid(1) == True
    assert direction_valid(-1) == True
    assert direction_valid(0) == True
    assert direction_valid(2) == False

    print("  Direction valid: OK")


def test_adapt_weights_insufficient():
    """Test weight adaptation with insufficient data."""
    manager = StrategyIntelligenceManager()
    ensemble = AdaptiveEnsemble(intelligence_manager=manager)

    # Adapt weights with no data
    ensemble.adapt_weights(instrument="TEST/USD", timeframe="1d")

    # No strategies registered, so weights should be empty
    assert ensemble.weights.total_weight() == 0

    print("  Adapt weights insufficient: OK")


def test_should_abstain_no_predictions():
    """Test abstention with no predictions."""
    ensemble = AdaptiveEnsemble()
    abstain, _reason = ensemble.should_abstain(
        instrument="TEST/USD",
        timeframe="1d",
        predictions=[],
    )
    assert abstain == True

    print("  Should abstain no predictions: OK")


def test_all():
    """Run all adaptive ensemble tests."""
    test_ensemble_empty_predictions()
    test_ensemble_all_excluded()
    test_direction_valid()
    test_adapt_weights_insufficient()
    test_should_abstain_no_predictions()
    print("\nAll adaptive ensemble tests passed!")


if __name__ == "__main__":
    test_all()
