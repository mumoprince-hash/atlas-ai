"""Market-regime detection.

Regime is a description of the tape, not a trade. Engines use it to change how
much weight they put on trend, momentum and mean-reversion evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from statistics import median

from ..models import Candle
from .indicators import atr, ema_aligned, kaufman_efficiency


class Regime(str, Enum):
    TREND_UP = "trend_up"
    TREND_DOWN = "trend_down"
    RANGE = "range"
    VOLATILE = "volatile"


@dataclass(frozen=True)
class RegimeState:
    regime: Regime
    efficiency: float
    trend_gap_atr: float
    atr_pct: float
    volatility_ratio: float
    rationale: str

    @property
    def is_trend(self) -> bool:
        return self.regime in (Regime.TREND_UP, Regime.TREND_DOWN)

    @property
    def trend_sign(self) -> int:
        if self.regime == Regime.TREND_UP:
            return 1
        if self.regime == Regime.TREND_DOWN:
            return -1
        return 0


def detect_regime(
    candles: list[Candle] | tuple[Candle, ...],
    *,
    fast: int = 10,
    slow: int = 30,
    atr_period: int = 14,
) -> RegimeState | None:
    """Classify the latest bar's regime, or return ``None`` with too little data."""
    if fast >= slow:
        raise ValueError("fast must be smaller than slow")
    if len(candles) < max(slow, atr_period) + 2:
        return None

    closes = [float(candle.close) for candle in candles]
    fast_ema = ema_aligned(closes, fast)
    slow_ema = ema_aligned(closes, slow)
    atr_series = atr(candles, atr_period)

    fast_last = fast_ema[-1]
    slow_last = slow_ema[-1]
    atr_last = atr_series[-1]
    if fast_last is None or slow_last is None or atr_last is None or atr_last <= 0:
        return None

    efficiency = kaufman_efficiency(closes, slow) or 0.0
    trend_gap_atr = (fast_last - slow_last) / atr_last
    atr_pct = atr_last / closes[-1] if closes[-1] > 0 else 0.0

    history_pct = [
        float(value) / close
        for value, close in zip(atr_series, closes, strict=True)
        if value is not None and close > 0
    ]
    baseline = median(history_pct) if history_pct else 0.0
    volatility_ratio = atr_pct / baseline if baseline > 0 else 1.0

    if volatility_ratio >= 1.8 and efficiency < 0.40:
        regime = Regime.VOLATILE
    elif efficiency >= 0.30 and abs(trend_gap_atr) >= 0.20:
        regime = Regime.TREND_UP if trend_gap_atr > 0 else Regime.TREND_DOWN
    else:
        regime = Regime.RANGE

    rationale = (
        f"regime={regime.value} efficiency={efficiency:.2f} "
        f"ema_gap={trend_gap_atr:+.2f} ATR volatility={atr_pct:.3%} "
        f"({volatility_ratio:.2f}x baseline)"
    )
    return RegimeState(
        regime=regime,
        efficiency=efficiency,
        trend_gap_atr=trend_gap_atr,
        atr_pct=atr_pct,
        volatility_ratio=volatility_ratio,
        rationale=rationale,
    )
