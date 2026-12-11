from collections.abc import Sequence

from .models import Candle, Side, Signal, utc_now


def ema(values: Sequence[float], period: int) -> list[float]:
    if period <= 0:
        raise ValueError("period must be positive")
    if not values:
        return []
    alpha = 2 / (period + 1)
    result = [float(values[0])]
    for value in values[1:]:
        result.append(alpha * float(value) + (1 - alpha) * result[-1])
    return result


def ema_crossover_signal(
    candles: Sequence[Candle],
    fast_period: int = 5,
    slow_period: int = 12,
) -> Signal | None:
    # Educational baseline only; not a validated trading strategy.
    if fast_period >= slow_period:
        raise ValueError("fast_period must be smaller than slow_period")
    if len(candles) < slow_period + 1:
        return None
    if any(not candle.is_valid() for candle in candles):
        return None

    closes = [c.close for c in candles]
    fast = ema(closes, fast_period)
    slow = ema(closes, slow_period)
    crossed_up = fast[-2] <= slow[-2] and fast[-1] > slow[-1]
    crossed_down = fast[-2] >= slow[-2] and fast[-1] < slow[-1]
    if not (crossed_up or crossed_down):
        return None

    side = Side.BUY if crossed_up else Side.SELL
    return Signal(
        symbol=candles[-1].symbol,
        timeframe=candles[-1].timeframe,
        side=side,
        confidence=0.50,
        strategy="ema_crossover_baseline",
        rationale="Fast EMA crossed slow EMA; educational signal, not a forecast.",
        created_at=utc_now(),
    )
