"""Bridge the intelligence engines into the backtest strategy interface."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..intelligence import IntelligenceOrchestrator, Prediction
from ..intelligence.indicators import atr
from ..models import Candle
from .engine import BacktestDecision


@dataclass(frozen=True)
class IntelligenceStrategyConfig:
    min_confidence: float = 0.20
    min_probability_edge: float = 0.04
    stop_atr: float = 2.0
    take_profit_atr: float | None = 4.0
    allow_short: bool = True
    exit_on_neutral: bool = False
    atr_period: int = 14

    def __post_init__(self) -> None:
        if self.stop_atr <= 0:
            raise ValueError("stop_atr must be positive")
        if self.take_profit_atr is not None and self.take_profit_atr <= 0:
            raise ValueError("take_profit_atr must be positive or None")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        if not 0.0 <= self.min_probability_edge <= 0.5:
            raise ValueError("min_probability_edge must be between 0 and 0.5")


class IntelligenceStrategy:
    """Turn ensemble predictions into one-position backtest decisions."""

    def __init__(
        self,
        orchestrator: IntelligenceOrchestrator | None = None,
        config: IntelligenceStrategyConfig | None = None,
    ) -> None:
        self.orchestrator = orchestrator or IntelligenceOrchestrator()
        self.config = config or IntelligenceStrategyConfig()
        self.predictions: list[Prediction] = []

    def reset(self) -> None:
        self.predictions.clear()

    def __call__(
        self, history: Sequence[Candle], current_target: int
    ) -> BacktestDecision | None:
        return self.decide(history, current_target)

    def decide(
        self, history: Sequence[Candle], current_target: int
    ) -> BacktestDecision | None:
        sequence = list(history)
        if len(sequence) < 2:
            return None
        prediction = self.orchestrator.analyze(sequence)
        self.predictions.append(prediction)

        if prediction.direction == 0:
            if self.config.exit_on_neutral and current_target != 0:
                return BacktestDecision(
                    target=0,
                    confidence=prediction.confidence,
                    probability=prediction.probability,
                    rationale="ensemble turned neutral",
                )
            return None

        if prediction.direction < 0 and not self.config.allow_short:
            return None
        edge = abs(prediction.probability - 0.5)
        if (
            prediction.confidence < self.config.min_confidence
            or edge < self.config.min_probability_edge
        ):
            return None

        atr_last = atr(sequence, self.config.atr_period)[-1]
        if atr_last is None or atr_last <= 0:
            return None
        stop_distance = atr_last * self.config.stop_atr
        if stop_distance <= 0:
            return None
        take_distance = (
            atr_last * self.config.take_profit_atr
            if self.config.take_profit_atr is not None
            else None
        )
        return BacktestDecision(
            target=prediction.direction,
            stop_distance=stop_distance,
            take_profit_distance=take_distance,
            confidence=prediction.confidence,
            probability=prediction.probability,
            rationale=prediction.rationale,
        )
