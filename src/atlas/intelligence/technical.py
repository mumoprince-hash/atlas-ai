"""Technical intelligence engine.

Combines trend, momentum, mean-reversion and breakout evidence into a single
directional probability. Weights depend on the detected market regime:

* trends -> trend and momentum dominate;
* ranges -> mean reversion dominates;
* volatile tape -> all evidence is scaled down.

This is deliberately a transparent scoring model, not a black box. Every
component is recorded in ``Prediction.diagnostics`` so a result can be
reproduced and challenged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..models import Candle
from .base import Prediction, neutral_prediction
from .indicators import (
    atr,
    bollinger,
    clamp,
    donchian,
    ema_aligned,
    latest,
    macd,
    rsi,
)
from .regime import Regime, RegimeState, detect_regime


@dataclass(frozen=True)
class TechnicalConfig:
    fast_ema: int = 10
    slow_ema: int = 30
    rsi_period: int = 14
    atr_period: int = 14
    bb_period: int = 20
    bb_deviations: float = 2.0
    channel_period: int = 20
    direction_threshold: float = 0.12
    probability_scale: float = 2.5
    confidence_scale: float = 1.25
    min_bars: int = 40


@dataclass(frozen=True)
class _Weights:
    trend: float
    momentum: float
    mean_reversion: float
    breakout: float
    scale: float = 1.0


def _weights_for(regime: Regime) -> _Weights:
    if regime in (Regime.TREND_UP, Regime.TREND_DOWN):
        return _Weights(trend=0.50, momentum=0.35, mean_reversion=0.0, breakout=0.15)
    if regime == Regime.RANGE:
        return _Weights(trend=0.10, momentum=0.15, mean_reversion=0.65, breakout=0.10)
    return _Weights(
        trend=0.20, momentum=0.25, mean_reversion=0.40, breakout=0.15, scale=0.70
    )


class TechnicalEngine:
    name = "technical"

    def __init__(self, config: TechnicalConfig | None = None) -> None:
        self.config = config or TechnicalConfig()

    def analyze(
        self,
        candles: list[Candle] | tuple[Candle, ...],
        regime_state: RegimeState | None = None,
    ) -> Prediction:
        config = self.config
        if len(candles) < config.min_bars:
            last = candles[-1] if candles else None
            return neutral_prediction(
                symbol=last.symbol if last else "unknown",
                timeframe=last.timeframe if last else "unknown",
                engine=self.name,
                rationale=(
                    f"technical engine needs {config.min_bars} bars, "
                    f"received {len(candles)}"
                ),
                as_of=last.timestamp if last else None,
            )

        closes = [float(candle.close) for candle in candles]
        fast_ema = ema_aligned(closes, config.fast_ema)
        slow_ema = ema_aligned(closes, config.slow_ema)
        rsi_series = rsi(closes, config.rsi_period)
        atr_series = atr(candles, config.atr_period)
        _, _, macd_histogram = macd(closes)
        bb_middle, bb_upper, _ = bollinger(
            closes, config.bb_period, config.bb_deviations
        )
        channel_upper, channel_lower, _ = donchian(candles, config.channel_period)

        close = closes[-1]
        fast_last = latest(fast_ema)
        slow_last = latest(slow_ema)
        rsi_last = latest(rsi_series)
        atr_last = latest(atr_series)
        histogram_last = latest(macd_histogram)
        middle_last = latest(bb_middle)
        upper_last = latest(bb_upper)
        if (
            fast_last is None
            or slow_last is None
            or rsi_last is None
            or histogram_last is None
            or middle_last is None
            or upper_last is None
        ):
            last = candles[-1]
            return neutral_prediction(
                symbol=last.symbol,
                timeframe=last.timeframe,
                engine=self.name,
                rationale="technical indicators still warming up",
                as_of=last.timestamp,
            )

        if atr_last is None or atr_last <= 0.0:
            atr_last = max(close * 1e-4, 1e-9)

        state = regime_state or detect_regime(list(candles))
        regime = state.regime if state else Regime.RANGE

        trend = math.tanh((fast_last - slow_last) / atr_last)
        momentum = 0.5 * clamp((rsi_last - 50.0) / 25.0) + 0.5 * math.tanh(
            histogram_last / atr_last
        )

        band_width = upper_last - middle_last
        if band_width > 0.0:
            band_z = (close - middle_last) / band_width
        else:
            band_z = 0.0
        mean_reversion = math.tanh(-band_z / 2.0)

        breakout = 0.0
        if len(channel_upper) >= 2:
            prior_upper = channel_upper[-2]
            prior_lower = channel_lower[-2]
            if prior_upper is not None and close > prior_upper:
                breakout = 1.0
            elif prior_lower is not None and close < prior_lower:
                breakout = -1.0

        weights = _weights_for(regime)
        raw = (
            weights.trend * trend
            + weights.momentum * momentum
            + weights.mean_reversion * mean_reversion
            + weights.breakout * breakout
        ) * weights.scale

        if raw >= config.direction_threshold:
            direction = 1
        elif raw <= -config.direction_threshold:
            direction = -1
        else:
            direction = 0

        probability = 1.0 / (1.0 + math.exp(-config.probability_scale * raw))
        confidence = min(1.0, abs(raw) * config.confidence_scale)

        contributions = {
            "trend": weights.trend * trend,
            "momentum": weights.momentum * momentum,
            "mean_reversion": weights.mean_reversion * mean_reversion,
            "breakout": weights.breakout * breakout,
        }
        strongest = max(contributions, key=lambda key: abs(contributions[key]))
        rationale = (
            f"technical score {raw:+.2f}; strongest {strongest} "
            f"{contributions[strongest]:+.2f}; {state.rationale if state else 'range'}"
        )

        last = candles[-1]
        return Prediction(
            symbol=last.symbol,
            timeframe=last.timeframe,
            engine=self.name,
            direction=direction,
            probability=probability,
            confidence=confidence,
            horizon_bars=1,
            rationale=rationale,
            as_of=last.timestamp,
            regime=regime.value,
            diagnostics={
                "trend": trend,
                "momentum": momentum,
                "mean_reversion": mean_reversion,
                "breakout": breakout,
                "raw_score": raw,
                "rsi": rsi_last,
                "atr_pct": atr_last / close if close > 0 else 0.0,
            },
        )
