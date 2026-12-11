from datetime import UTC, datetime, timedelta

from atlas.intelligence.quant import QuantEngine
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
                high=max(previous, close) + 0.2,
                low=min(previous, close) - 0.2,
                close=close,
                volume=1000,
            )
        )
    return candles


def test_quant_engine_stays_neutral_without_enough_history():
    prediction = QuantEngine().analyze(candles_for([100.0 + index for index in range(20)]))
    assert prediction.direction == 0
    assert prediction.engine == "quant"
    assert prediction.probability == 0.5


def test_quant_engine_fits_only_on_observed_history():
    candles = candles_for([100.0 + 0.4 * index for index in range(160)])
    prediction = QuantEngine().analyze(candles)
    assert 0.0 <= prediction.probability <= 1.0
    assert 0.0 <= prediction.confidence <= 1.0
    assert prediction.diagnostics["train_samples"] >= 100
    assert prediction.diagnostics["fit_accuracy"] >= 0.5


def test_quant_engine_leans_up_in_a_persistent_uptrend():
    candles = candles_for([100.0 + 0.4 * index for index in range(160)])
    prediction = QuantEngine().analyze(candles)
    assert prediction.probability > 0.5
    assert prediction.direction == 1


def test_quant_engine_leans_down_in_a_persistent_downtrend():
    candles = candles_for([180.0 - 0.4 * index for index in range(160)])
    prediction = QuantEngine().analyze(candles)
    assert prediction.probability < 0.5
    assert prediction.direction == -1


def test_quant_engine_reports_shrinkage_and_diagnostics():
    candles = candles_for([100.0 + 0.4 * index for index in range(160)])
    prediction = QuantEngine().analyze(candles)
    assert 0.2 <= prediction.diagnostics["shrink"] <= 1.0
    assert "base_rate" in prediction.diagnostics
    assert "raw_probability" in prediction.diagnostics
