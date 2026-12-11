"""Model-family-neutral research comparison helpers.

These helpers are shared by the XGBoost and LightGBM comparison harnesses so
that every participant is measured on exactly the same candles, feature rows,
chronological split, evaluation window and transaction-cost model.

Nothing here trains a model. It only builds deterministic synthetic data,
point-in-time features, next-bar labels, chronological splits and cost-aware
research metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from atlas.intelligence.base import Prediction
from atlas.models import Candle

#: The six existing ATLAS strategy families.
STRATEGY_FAMILIES: tuple[str, ...] = (
    "trend",
    "mean_reversion",
    "momentum",
    "breakout",
    "volatility",
    "regime_switching",
)

#: Default round-trip transaction cost, as a fraction of notional.
DEFAULT_TRANSACTION_COST_PCT = 0.0005


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------


def make_synthetic_candles(
    n_bars: int = 400,
    *,
    seed: int = 42,
    symbol: str = "SYNTH/USD",
    timeframe: str = "1d",
) -> list[Candle]:
    """Build a deterministic synthetic candle series.

    The series concatenates a trending phase, a choppy range phase and a
    volatile down phase so every strategy family has a chance to produce
    signals.  The generator is seeded, so runs are reproducible.
    """
    if n_bars < 60:
        raise ValueError("n_bars must be >= 60 to produce a usable series")

    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1, tzinfo=UTC)
    candles: list[Candle] = []
    price = 100.0
    previous_close = price

    third = n_bars // 3
    for i in range(n_bars):
        if i < third:
            drift, vol = 0.0010, 0.008
        elif i < 2 * third:
            drift, vol = 0.0, 0.005
        else:
            drift, vol = -0.0008, 0.016

        close = previous_close * (1.0 + drift + float(rng.normal(0.0, vol)))
        open_ = previous_close
        spread = max(abs(close - open_), previous_close * vol)
        high = max(open_, close) + spread * float(rng.uniform(0.1, 0.6))
        low = min(open_, close) - spread * float(rng.uniform(0.1, 0.6))

        candles.append(
            Candle(
                symbol=symbol,
                timeframe=timeframe,
                timestamp=start + timedelta(days=i),
                open=round(open_, 6),
                high=round(high, 6),
                low=round(max(low, 0.01), 6),
                close=round(close, 6),
                volume=1000.0 + float(rng.integers(0, 500)),
                source="synthetic",
                asset_class="research",
            )
        )
        previous_close = close

    return candles


# ---------------------------------------------------------------------------
# Point-in-time dataset
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResearchDataset:
    """Feature matrix and labels aligned to candle indices."""

    X: np.ndarray
    y_direction: np.ndarray
    y_return: np.ndarray
    indices: np.ndarray
    feature_names: tuple[str, ...]


def build_research_dataset(
    candles: list[Candle],
    *,
    lookback: int = 5,
    horizon: int = 1,
    neutral_band: float = 0.0,
) -> ResearchDataset:
    """Build leak-free features and next-bar labels from candles.

    For row ``k`` the decision bar is ``i = indices[k]``.  Features use only
    closes up to and including bar ``i``; the label uses the close at
    ``i + horizon``.
    """
    if lookback < 2:
        raise ValueError("lookback must be >= 2")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    closes = np.array([float(c.close) for c in candles], dtype=float)
    highs = np.array([float(c.high) for c in candles], dtype=float)
    lows = np.array([float(c.low) for c in candles], dtype=float)

    feature_names = (
        *(f"ret_lag{lag}" for lag in range(lookback, 0, -1)),
        "ret_cumulative",
        "rolling_std",
        "range_position",
    )

    rows: list[list[float]] = []
    indices: list[int] = []
    for i in range(lookback, len(candles) - horizon):
        window = closes[i - lookback : i + 1]
        if np.any(window <= 0):
            continue
        returns = np.diff(window) / window[:-1]
        if not np.all(np.isfinite(returns)):
            continue
        rolling_range = highs[i] - lows[i]
        range_position = 0.0 if rolling_range <= 0 else (closes[i] - lows[i]) / rolling_range
        rows.append(
            [
                *[float(value) for value in returns],
                float(window[-1] / window[0] - 1.0),
                float(np.std(returns)),
                float(range_position),
            ]
        )
        indices.append(i)

    if not rows:
        raise ValueError("Candle series is too short to build a dataset")

    index_array = np.array(indices, dtype=int)
    forward_returns = closes[index_array + horizon] / closes[index_array] - 1.0
    if neutral_band > 0:
        direction = np.where(
            forward_returns > neutral_band,
            1,
            np.where(forward_returns < -neutral_band, -1, 0),
        )
    else:
        direction = np.sign(forward_returns).astype(int)

    return ResearchDataset(
        X=np.array(rows, dtype=float),
        y_direction=direction.astype(int),
        y_return=forward_returns.astype(float),
        indices=index_array,
        feature_names=feature_names,
    )


def chronological_split(
    n_rows: int,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[int, int]:
    """Return ``(train_end, val_end)`` row boundaries (exclusive)."""
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be in (0, 1)")
    if not 0 < val_ratio < 1 - train_ratio:
        raise ValueError("val_ratio leaves no holdout rows")

    train_end = int(n_rows * train_ratio)
    val_end = train_end + int(n_rows * val_ratio)
    if train_end < 10 or val_end <= train_end or n_rows - val_end < 5:
        raise ValueError(
            f"Not enough rows for a chronological split: n_rows={n_rows}, "
            f"train_end={train_end}, val_end={val_end}"
        )
    return train_end, val_end


# ---------------------------------------------------------------------------
# Cost-aware metrics
# ---------------------------------------------------------------------------


def cost_aware_metrics(
    realized_returns: np.ndarray,
    directions: np.ndarray,
    *,
    transaction_cost_pct: float = DEFAULT_TRANSACTION_COST_PCT,
    horizon: int = 1,
) -> dict[str, float]:
    """Compute cost-aware research metrics for a direction series.

    A position is opened only for a non-neutral direction; the gross return
    is ``direction * realized_return`` and the net return subtracts one
    transaction cost.  This is a research measurement, not a backtest of an
    executable strategy: it assumes next-bar close execution at the labelled
    horizon and no slippage model beyond the fixed cost.
    """
    if transaction_cost_pct < 0:
        raise ValueError("transaction_cost_pct must be >= 0")
    if len(realized_returns) != len(directions):
        raise ValueError("realized_returns and directions must be aligned")

    realized = np.asarray(realized_returns, dtype=float)
    directional = np.asarray(directions, dtype=int)
    active = directional != 0

    n_actions = int(np.count_nonzero(active))
    metrics: dict[str, float] = {
        "n_evaluation_bars": float(len(realized)),
        "n_actionable_signals": float(n_actions),
        "signal_rate": float(n_actions / len(realized)) if len(realized) else 0.0,
        "transaction_cost_pct": float(transaction_cost_pct),
        "horizon_bars": float(horizon),
    }

    if n_actions == 0:
        metrics.update(
            {
                "directional_accuracy": 0.0,
                "hit_rate": 0.0,
                "mean_gross_return": 0.0,
                "mean_net_return": 0.0,
                "cumulative_net_return": 0.0,
            }
        )
        return metrics

    active_realized = realized[active]
    active_directions = directional[active]
    gross = active_directions * active_realized
    net = gross - transaction_cost_pct
    non_zero_realized = active_realized != 0

    if np.any(non_zero_realized):
        directional_accuracy = float(
            np.mean(
                np.sign(active_directions[non_zero_realized])
                == np.sign(active_realized[non_zero_realized])
            )
        )
    else:
        directional_accuracy = 0.0

    metrics.update(
        {
            "directional_accuracy": directional_accuracy,
            "hit_rate": float(np.mean(gross > 0)),
            "mean_gross_return": float(np.mean(gross)),
            "mean_net_return": float(np.mean(net)),
            "cumulative_net_return": float(np.sum(net)),
        }
    )
    return metrics


# ---------------------------------------------------------------------------
# Strategy families
# ---------------------------------------------------------------------------


def default_strategies() -> dict[str, Any]:
    """Instantiate the six existing strategy families with defaults."""
    from atlas.intelligence.regime import Regime
    from atlas.strategies.breakout import BreakoutStrategy
    from atlas.strategies.mean_reversion import MeanReversionStrategy
    from atlas.strategies.momentum import MomentumStrategy
    from atlas.strategies.regime_switching import RegimeSwitchingStrategy
    from atlas.strategies.trend import TrendStrategy
    from atlas.strategies.volatility import VolatilityAwareStrategy

    trend = TrendStrategy()
    mean_reversion = MeanReversionStrategy()
    momentum = MomentumStrategy()
    breakout = BreakoutStrategy()
    volatility = VolatilityAwareStrategy(wrapped_strategy=TrendStrategy())
    regime_switching = RegimeSwitchingStrategy(
        strategies={
            Regime.TREND_UP: trend,
            Regime.TREND_DOWN: TrendStrategy(),
            Regime.RANGE: MeanReversionStrategy(),
            Regime.VOLATILE: VolatilityAwareStrategy(wrapped_strategy=MomentumStrategy()),
        },
        default_strategy=TrendStrategy(),
    )
    return {
        "trend": trend,
        "mean_reversion": mean_reversion,
        "momentum": momentum,
        "breakout": breakout,
        "volatility": volatility,
        "regime_switching": regime_switching,
    }


def strategy_directions(
    candles: list[Candle],
    strategy: Any,
    indices: np.ndarray,
) -> np.ndarray:
    """Run a strategy at each decision index using only past bars.

    ``strategy.decide`` receives ``candles[: i + 1]`` — the decision bar is
    visible, future bars are not.
    """
    directions = np.zeros(len(indices), dtype=int)
    for position, index in enumerate(indices):
        history = candles[: int(index) + 1]
        decision: Prediction | None = strategy.decide(history)
        if decision is not None:
            directions[position] = int(decision.direction)
    return directions
