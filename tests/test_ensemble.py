from datetime import UTC, datetime

from atlas.intelligence.base import Prediction
from atlas.intelligence.ensemble import (
    EnsembleConfig,
    combine_predictions,
    prediction_to_signal,
)
from atlas.intelligence.regime import Regime, RegimeState
from atlas.models import Side

AS_OF = datetime(2024, 1, 1, tzinfo=UTC)


def reading(engine, direction, probability, confidence):
    return Prediction(
        symbol="TEST/USD",
        timeframe="1d",
        engine=engine,
        direction=direction,
        probability=probability,
        confidence=confidence,
        horizon_bars=1,
        rationale="test",
        as_of=AS_OF,
    )


def regime():
    return RegimeState(
        regime=Regime.TREND_UP,
        efficiency=0.7,
        trend_gap_atr=0.6,
        atr_pct=0.01,
        volatility_ratio=1.1,
        rationale="test regime",
    )


def test_combine_agreeing_engines_produces_a_long_bias():
    combined = combine_predictions(
        [reading("technical", 1, 0.68, 0.45), reading("quant", 1, 0.62, 0.35)],
        symbol="TEST/USD",
        timeframe="1d",
        as_of=AS_OF,
        regime=regime(),
    )
    assert combined.direction == 1
    assert 0.62 < combined.probability < 0.68
    assert combined.confidence > 0
    assert combined.regime == "trend_up"
    assert combined.diagnostics["technical_probability"] == 0.68


def test_combine_conflicting_engines_stays_neutral():
    combined = combine_predictions(
        [reading("technical", 1, 0.80, 0.6), reading("quant", -1, 0.20, 0.6)],
        symbol="TEST/USD",
        timeframe="1d",
        as_of=AS_OF,
        regime=None,
        config=EnsembleConfig(min_confidence=0.0, min_probability_edge=0.03),
    )
    assert combined.probability == 0.5
    assert combined.direction == 0


def test_combine_without_engines_is_neutral():
    combined = combine_predictions(
        [],
        symbol="TEST/USD",
        timeframe="1d",
        as_of=AS_OF,
        regime=None,
    )
    assert combined.direction == 0
    assert combined.confidence == 0.0


def test_prediction_to_signal_maps_direction_and_respects_threshold():
    bullish = reading("ensemble", 1, 0.65, 0.35)
    signal = prediction_to_signal(bullish)
    assert signal is not None
    assert signal.side == Side.BUY
    assert signal.strategy == "ensemble_v1"

    neutral = reading("ensemble", 0, 0.50, 0.0)
    assert prediction_to_signal(neutral) is None
    assert prediction_to_signal(bullish, min_confidence=0.9) is None
