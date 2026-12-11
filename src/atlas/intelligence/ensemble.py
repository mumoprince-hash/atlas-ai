"""Intelligence orchestration: combine independent engine readings.

The orchestrator is deliberately a combiner, not a trader. It produces one
auditable :class:`Prediction`; the risk gate remains the authority that can
reject any trade proposal built from it.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Candle, Side, Signal, utc_now
from .base import Prediction, neutral_prediction
from .quant import QuantEngine
from .regime import RegimeState, detect_regime
from .technical import TechnicalEngine


@dataclass(frozen=True)
class EnsembleConfig:
    min_confidence: float = 0.15
    min_probability_edge: float = 0.03
    weight_floor: float = 0.05


class IntelligenceOrchestrator:
    name = "ensemble"

    def __init__(
        self,
        *,
        technical: TechnicalEngine | None = None,
        quant: QuantEngine | None = None,
        config: EnsembleConfig | None = None,
    ) -> None:
        self.technical = technical or TechnicalEngine()
        self.quant = quant or QuantEngine()
        self.config = config or EnsembleConfig()

    def analyze(self, candles: list[Candle] | tuple[Candle, ...]) -> Prediction:
        if len(candles) < 2:
            return neutral_prediction(
                symbol=candles[-1].symbol if candles else "unknown",
                timeframe=candles[-1].timeframe if candles else "unknown",
                engine=self.name,
                rationale="not enough bars for ensemble analysis",
                as_of=candles[-1].timestamp if candles else None,
            )

        sequence = list(candles)
        regime = detect_regime(sequence)

        def safely(engine, *args) -> Prediction:
            try:
                return engine.analyze(*args)
            except (ValueError, ZeroDivisionError) as exc:
                return neutral_prediction(
                    symbol=sequence[-1].symbol,
                    timeframe=sequence[-1].timeframe,
                    engine=getattr(engine, "name", "engine"),
                    rationale=f"engine failed safely: {exc}",
                    as_of=sequence[-1].timestamp,
                )

        readings = [
            safely(self.technical, sequence, regime),
            safely(self.quant, sequence),
        ]

        combined = combine_predictions(
            readings,
            symbol=sequence[-1].symbol,
            timeframe=sequence[-1].timeframe,
            as_of=sequence[-1].timestamp,
            regime=regime,
            config=self.config,
        )
        return combined


def combine_predictions(
    readings: list[Prediction],
    *,
    symbol: str,
    timeframe: str,
    as_of,
    regime: RegimeState | None,
    config: EnsembleConfig | None = None,
) -> Prediction:
    config = config or EnsembleConfig()
    usable = [reading for reading in readings if reading.horizon_bars == 1]
    if not usable:
        return neutral_prediction(
            symbol=symbol,
            timeframe=timeframe,
            engine="ensemble",
            rationale="no usable engine readings",
            as_of=as_of,
            regime=regime.regime.value if regime else "unknown",
        )

    weights = [max(config.weight_floor, reading.confidence) for reading in usable]
    total_weight = sum(weights)
    probability = (
        sum(weight * reading.probability for weight, reading in zip(weights, usable, strict=True))
        / total_weight
    )
    dispersion = (
        sum(
            weight * abs(reading.probability - probability)
            for weight, reading in zip(weights, usable, strict=True)
        )
        / total_weight
    )
    agreement = max(0.0, 1.0 - 2.0 * dispersion)
    mean_confidence = (
        sum(weight * reading.confidence for weight, reading in zip(weights, usable, strict=True))
        / total_weight
    )
    confidence = min(1.0, mean_confidence * (0.5 + 0.5 * agreement))

    if (
        probability >= 0.5 + config.min_probability_edge
        and confidence >= config.min_confidence
    ):
        direction = 1
    elif (
        probability <= 0.5 - config.min_probability_edge
        and confidence >= config.min_confidence
    ):
        direction = -1
    else:
        direction = 0

    component_text = ", ".join(
        f"{reading.engine}={reading.probability:.2f}" for reading in usable
    )
    rationale = (
        f"ensemble P(up)={probability:.2f}, confidence={confidence:.2f} "
        f"({component_text}); {regime.rationale if regime else 'regime unknown'}"
    )
    diagnostics = {
        f"{reading.engine}_probability": reading.probability
        for reading in usable
    }
    diagnostics.update(
        {
            "agreement": agreement,
            "dispersion": dispersion,
            "mean_confidence": mean_confidence,
        }
    )
    if regime:
        diagnostics["regime_efficiency"] = regime.efficiency
        diagnostics["regime_atr_pct"] = regime.atr_pct

    return Prediction(
        symbol=symbol,
        timeframe=timeframe,
        engine="ensemble",
        direction=direction,
        probability=probability,
        confidence=confidence,
        horizon_bars=1,
        rationale=rationale,
        as_of=as_of,
        regime=regime.regime.value if regime else "unknown",
        diagnostics=diagnostics,
    )


def prediction_to_signal(
    prediction: Prediction,
    *,
    min_confidence: float = 0.0,
) -> Signal | None:
    """Convert an actionable prediction into a structured signal.

    No order is created here. A downstream risk gate must still approve any
    proposal built from the signal.
    """
    if prediction.direction == 0 or prediction.confidence < min_confidence:
        return None
    side = Side.BUY if prediction.direction > 0 else Side.SELL
    confidence = min(1.0, max(prediction.confidence, 2.0 * abs(prediction.probability - 0.5)))
    return Signal(
        symbol=prediction.symbol,
        timeframe=prediction.timeframe,
        side=side,
        confidence=confidence,
        strategy=f"{prediction.engine}_v1",
        rationale=prediction.rationale,
        created_at=prediction.as_of or utc_now(),
    )
