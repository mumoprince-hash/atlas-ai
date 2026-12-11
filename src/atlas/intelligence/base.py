"""Shared vocabulary for ATLAS intelligence engines.

An engine turns market observations into a :class:`Prediction`. Predictions
are *not* orders: they carry a direction, a probability, a confidence and the
reasoning needed to audit the call. Only the orchestrator/risk stack may turn
one into a paper trade.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from ..models import utc_now

DIRECTION_NAMES = {-1: "SHORT", 0: "NEUTRAL", 1: "LONG"}


@dataclass(frozen=True)
class Prediction:
    symbol: str
    timeframe: str
    engine: str
    direction: int
    probability: float
    confidence: float
    horizon_bars: int
    rationale: str
    as_of: datetime
    regime: str = "unknown"
    diagnostics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.direction not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0 or 1")
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must be between 0 and 1")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if self.horizon_bars < 1:
            raise ValueError("horizon_bars must be positive")

    @property
    def direction_name(self) -> str:
        return DIRECTION_NAMES[self.direction]

    @property
    def edge(self) -> float:
        """Signed distance from an uninformative 50/50 forecast."""
        return (self.probability - 0.5) * self.direction


def neutral_prediction(
    *,
    symbol: str,
    timeframe: str,
    engine: str,
    rationale: str,
    as_of: datetime | None = None,
    horizon_bars: int = 1,
    regime: str = "unknown",
) -> Prediction:
    return Prediction(
        symbol=symbol,
        timeframe=timeframe,
        engine=engine,
        direction=0,
        probability=0.5,
        confidence=0.0,
        horizon_bars=horizon_bars,
        rationale=rationale,
        as_of=as_of or utc_now(),
        regime=regime,
    )
