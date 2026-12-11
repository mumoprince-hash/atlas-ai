from datetime import UTC, datetime, timedelta

from atlas.intelligence.regime import detect_regime
from atlas.intelligence.technical import TechnicalEngine
from atlas.models import Candle


def candles_for(closes):
    start = datetime(2024, 1, 1, tzinfo=UTC)
    candles = []
    for index, close in enumerate(closes):
        previous = closes[index - 1] if index else close
        candles.append(
            Candle(
                symbol="TEST/USD",
                timeframe="1d",
                timestamp=start + timedelta(days=index),
                open=previous,
                high=max(previous, close) + 0.1,
                low=min(previous, close) - 0.1,
                close=close,
                volume=1000,
            )
        )
    return candles


def test_technical_engine_turns_an_uptrend_into_a_long_bias():
    candles = candles_for([100.0 + 0.5 * index for index in range(80)])
    prediction = TechnicalEngine().analyze(candles)
    assert prediction.direction == 1
    assert prediction.probability > 0.5
    assert prediction.confidence > 0.2
    assert prediction.diagnostics["trend"] > 0


def test_technical_engine_turns_a_downtrend_into_a_short_bias():
    candles = candles_for([140.0 - 0.5 * index for index in range(80)])
    prediction = TechnicalEngine().analyze(candles)
    assert prediction.direction == -1
    assert prediction.probability < 0.5
    assert prediction.diagnostics["trend"] < 0


def test_technical_engine_stays_neutral_without_enough_history():
    candles = candles_for([100.0 + index for index in range(10)])
    prediction = TechnicalEngine().analyze(candles)
    assert prediction.direction == 0
    assert prediction.confidence == 0.0
    assert prediction.engine == "technical"


def test_technical_engine_accepts_a_precomputed_regime():
    candles = candles_for([100.0 + 0.5 * index for index in range(80)])
    regime = detect_regime(candles)
    assert regime is not None
    prediction = TechnicalEngine().analyze(candles, regime)
    assert prediction.regime == regime.regime.value
