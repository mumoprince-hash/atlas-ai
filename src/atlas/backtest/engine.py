"""Cost-aware, single-position backtest engine.

Execution rules (all deliberate, all conservative):

* A decision is made on a completed bar's close.
* The resulting order is filled at the **next bar's open**. A signal can never
  use the bar it will be filled in.
* Entry and exit fills cross half the spread and pay adverse slippage.
* Fees are charged on notional on both sides.
* Position size is risk-based: ``equity * risk_per_trade / stop_distance``,
  capped by ``max_leverage``.
* When a bar contains both the stop and the target, the stop is assumed to
  trigger first. Gaps through a stop fill at the open, not at the stop price.
* Any position still open on the final bar is closed at that bar's close.

This is a research simulator, not a broker. Nothing here can send a live order.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise

from ..models import Candle
from ..timeframes import is_supported
from .costs import CostModel
from .metrics import calibration_curve, compute_metrics
from .results import BacktestResult, EquityPoint, Trade

Strategy = Callable[[Sequence[Candle], int], "BacktestDecision | None"]


@dataclass(frozen=True)
class BacktestDecision:
    target: int
    stop_distance: float = 0.0
    take_profit_distance: float | None = None
    confidence: float = 0.0
    probability: float = 0.5
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.target not in (-1, 0, 1):
            raise ValueError("target must be -1, 0 or 1")
        if self.stop_distance < 0:
            raise ValueError("stop_distance must be non-negative")
        if self.target != 0 and self.stop_distance <= 0:
            raise ValueError("a directional decision needs a positive stop distance")
        if self.take_profit_distance is not None and self.take_profit_distance <= 0:
            raise ValueError("take_profit_distance must be positive or None")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must be between 0 and 1")


@dataclass(frozen=True)
class BacktestConfig:
    starting_equity: float = 100.0
    risk_per_trade: float = 0.01
    max_leverage: float = 1.0
    max_hold_bars: int | None = None
    min_bars: int = 2

    def __post_init__(self) -> None:
        if self.starting_equity <= 0:
            raise ValueError("starting_equity must be positive")
        if not 0.0 < self.risk_per_trade <= 1.0:
            raise ValueError("risk_per_trade must be in (0, 1]")
        if self.max_leverage <= 0:
            raise ValueError("max_leverage must be positive")
        if self.max_hold_bars is not None and self.max_hold_bars < 1:
            raise ValueError("max_hold_bars must be positive or None")
        if self.min_bars < 2:
            raise ValueError("min_bars must be at least 2")


@dataclass
class _Position:
    direction: int
    quantity: float
    entry_price: float
    entry_time: datetime
    entry_index: int
    stop_price: float
    take_price: float | None
    entry_fee: float
    confidence: float
    probability: float


def _exit_price(position: _Position, candle: Candle) -> tuple[float, str] | None:
    """Return ``(price, reason)`` if the bar exits the position."""
    if position.direction > 0:
        if candle.open <= position.stop_price:
            return candle.open, "stop_gap"
        if position.take_price is not None and candle.open >= position.take_price:
            return candle.open, "take_profit_gap"
        if candle.low <= position.stop_price:
            return position.stop_price, "stop"
        if position.take_price is not None and candle.high >= position.take_price:
            return position.take_price, "take_profit"
        return None

    if candle.open >= position.stop_price:
        return candle.open, "stop_gap"
    if position.take_price is not None and candle.open <= position.take_price:
        return candle.open, "take_profit_gap"
    if candle.high >= position.stop_price:
        return position.stop_price, "stop"
    if position.take_price is not None and candle.low <= position.take_price:
        return position.take_price, "take_profit"
    return None


class Backtester:
    def __init__(
        self,
        config: BacktestConfig | None = None,
        costs: CostModel | None = None,
    ) -> None:
        self.config = config or BacktestConfig()
        self.costs = costs or CostModel()

    def run(
        self,
        candles: list[Candle] | tuple[Candle, ...],
        strategy: Strategy,
    ) -> BacktestResult:
        sequence = list(candles)
        if len(sequence) < self.config.min_bars:
            raise ValueError(
                f"backtest needs at least {self.config.min_bars} candles, "
                f"received {len(sequence)}"
            )
        self._validate(sequence)

        symbol = sequence[0].symbol
        timeframe = sequence[0].timeframe
        reset = getattr(strategy, "reset", None)
        if callable(reset):
            reset()

        config = self.config
        costs = self.costs
        equity = config.starting_equity
        position: _Position | None = None
        pending: BacktestDecision | None = None
        trades: list[Trade] = []
        points: list[tuple[datetime, float, int]] = []
        skipped = 0

        def close_position(
            price: float, timestamp: datetime, reason: str, index: int
        ) -> None:
            nonlocal equity, position
            assert position is not None
            if position.direction > 0:
                fill = costs.sell_fill(price)
            else:
                fill = costs.buy_fill(price)
            gross = (fill - position.entry_price) * position.quantity * position.direction
            exit_fee = costs.fee(fill * position.quantity)
            equity += gross - exit_fee
            trades.append(
                Trade(
                    symbol=symbol,
                    side="buy" if position.direction > 0 else "sell",
                    quantity=position.quantity,
                    entry_time=position.entry_time,
                    entry_price=position.entry_price,
                    exit_time=timestamp,
                    exit_price=fill,
                    gross_pnl=gross,
                    fees=position.entry_fee + exit_fee,
                    net_pnl=gross - position.entry_fee - exit_fee,
                    bars_held=max(0, index - position.entry_index),
                    exit_reason=reason,
                    confidence=position.confidence,
                    probability=position.probability,
                )
            )
            position = None

        def open_position(
            direction: int,
            price: float,
            decision: BacktestDecision,
            timestamp: datetime,
            index: int,
        ) -> bool:
            nonlocal equity, position
            if decision.stop_distance <= 0 or equity <= 0:
                return False
            fill = costs.buy_fill(price) if direction > 0 else costs.sell_fill(price)
            stop_price = fill - direction * decision.stop_distance
            if fill <= 0 or stop_price <= 0:
                return False
            risk_budget = equity * config.risk_per_trade
            quantity = risk_budget / decision.stop_distance
            quantity = min(quantity, equity * config.max_leverage / fill)
            if quantity <= 0:
                return False
            entry_fee = costs.fee(fill * quantity)
            if entry_fee >= equity:
                return False
            equity -= entry_fee
            take_price = None
            if decision.take_profit_distance is not None:
                candidate = fill + direction * decision.take_profit_distance
                if candidate > 0:
                    take_price = candidate
            position = _Position(
                direction=direction,
                quantity=quantity,
                entry_price=fill,
                entry_time=timestamp,
                entry_index=index,
                stop_price=stop_price,
                take_price=take_price,
                entry_fee=entry_fee,
                confidence=decision.confidence,
                probability=decision.probability,
            )
            return True

        for index, candle in enumerate(sequence):
            if (
                position is not None
                and config.max_hold_bars is not None
                and index - position.entry_index >= config.max_hold_bars
            ):
                close_position(candle.open, candle.timestamp, "max_hold", index)

            if pending is not None:
                desired = pending.target
                current = position.direction if position is not None else 0
                if desired != current:
                    if position is not None:
                        close_position(candle.open, candle.timestamp, "signal", index)
                    if desired != 0 and not open_position(
                        desired, candle.open, pending, candle.timestamp, index
                    ):
                        skipped += 1
                pending = None

            if position is not None:
                outcome = _exit_price(position, candle)
                if outcome is not None:
                    close_position(outcome[0], candle.timestamp, outcome[1], index)

            unrealized = (
                (candle.close - position.entry_price)
                * position.quantity
                * position.direction
                if position is not None
                else 0.0
            )
            points.append(
                (candle.timestamp, equity + unrealized, 1 if position is not None else 0)
            )

            if index < len(sequence) - 1:
                decision = strategy(sequence[: index + 1], position.direction if position else 0)
                if decision is not None:
                    current = position.direction if position is not None else 0
                    if decision.target != current:
                        pending = decision

        if position is not None:
            last = sequence[-1]
            close_position(last.close, last.timestamp, "end_of_data", len(sequence) - 1)
            timestamp, _, _ = points[-1]
            points[-1] = (timestamp, equity, 0)

        equity_curve = _drawdown_curve(points, config.starting_equity)
        metrics = compute_metrics(
            equity_curve,
            trades,
            timeframe=timeframe,
            starting_equity=config.starting_equity,
        )
        predictions = tuple(getattr(strategy, "predictions", ()) or ())
        calibration = _score_predictions(predictions, sequence)

        return BacktestResult(
            symbol=symbol,
            timeframe=timeframe,
            bars=len(sequence),
            starting_equity=config.starting_equity,
            ending_equity=equity,
            equity_curve=tuple(equity_curve),
            trades=tuple(trades),
            metrics=metrics,
            calibration=calibration,
            prediction_count=len(predictions),
            skipped_signals=skipped,
        )

    @staticmethod
    def _validate(candles: Sequence[Candle]) -> None:
        if not is_supported(candles[0].timeframe):
            raise ValueError(f"unsupported timeframe {candles[0].timeframe!r}")
        for candle in candles:
            if not candle.is_valid():
                raise ValueError(
                    f"invalid candle at {candle.timestamp.isoformat()}"
                )
        for previous, current in pairwise(candles):
            if current.timestamp <= previous.timestamp:
                raise ValueError("candles must be in strictly ascending time order")


def _drawdown_curve(
    points: Sequence[tuple[datetime, float, int]], starting_equity: float
) -> list[EquityPoint]:
    curve: list[EquityPoint] = []
    peak = starting_equity
    for timestamp, equity, exposure in points:
        peak = max(peak, equity)
        drawdown = equity / peak - 1.0 if peak > 0 else 0.0
        curve.append(
            EquityPoint(
                timestamp=timestamp,
                equity=equity,
                exposure=exposure,
                drawdown=min(0.0, drawdown),
            )
        )
    return curve


def _score_predictions(predictions, candles: Sequence[Candle]):
    index_by_time = {candle.timestamp: index for index, candle in enumerate(candles)}
    probabilities: list[float] = []
    outcomes: list[float] = []
    for prediction in predictions:
        index = index_by_time.get(prediction.as_of)
        if index is None:
            continue
        forward = index + prediction.horizon_bars
        if forward >= len(candles):
            continue
        probabilities.append(prediction.probability)
        outcomes.append(1.0 if candles[forward].close > candles[index].close else 0.0)
    return calibration_curve(probabilities, outcomes)
