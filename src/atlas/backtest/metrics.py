"""Backtest performance and probability-calibration statistics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from statistics import fmean, stdev

from ..timeframes import periods_per_year
from .results import (
    BacktestMetrics,
    CalibrationBin,
    CalibrationReport,
    EquityPoint,
    Trade,
)


def compute_metrics(
    equity_curve: Sequence[EquityPoint],
    trades: Sequence[Trade],
    *,
    timeframe: str,
    starting_equity: float,
) -> BacktestMetrics:
    ending_equity = equity_curve[-1].equity if equity_curve else starting_equity
    net_return = (
        ending_equity / starting_equity - 1.0 if starting_equity > 0 else 0.0
    )

    returns = [
        current.equity / previous.equity - 1.0
        for previous, current in pairwise(equity_curve)
        if previous.equity > 0
    ]
    annualization = math.sqrt(periods_per_year(timeframe))
    if len(returns) > 1:
        mean_return = fmean(returns)
        deviation = stdev(returns)
        sharpe = mean_return / deviation * annualization if deviation > 0 else 0.0
        downside = math.sqrt(
            sum(min(value, 0.0) ** 2 for value in returns) / len(returns)
        )
        sortino = mean_return / downside * annualization if downside > 0 else 0.0
    else:
        sharpe = 0.0
        sortino = 0.0

    max_drawdown = -min((point.drawdown for point in equity_curve), default=0.0)
    max_drawdown = max(0.0, max_drawdown)

    net_pnls = [trade.net_pnl for trade in trades]
    wins = [value for value in net_pnls if value > 0]
    losses = [value for value in net_pnls if value < 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = math.inf if gross_profit > 0 else 0.0

    count = len(trades)
    return BacktestMetrics(
        starting_equity=starting_equity,
        ending_equity=ending_equity,
        net_return=net_return,
        max_drawdown=max_drawdown,
        sharpe=sharpe,
        sortino=sortino,
        profit_factor=profit_factor,
        trades=count,
        wins=len(wins),
        losses=len(losses),
        win_rate=len(wins) / count if count else 0.0,
        average_win=fmean(wins) if wins else 0.0,
        average_loss=fmean(losses) if losses else 0.0,
        expectancy=fmean(net_pnls) if net_pnls else 0.0,
        total_fees=sum(trade.fees for trade in trades),
        average_bars_held=fmean(trade.bars_held for trade in trades) if count else 0.0,
        exposure=(
            sum(1 for point in equity_curve if point.exposure != 0) / len(equity_curve)
            if equity_curve
            else 0.0
        ),
    )


def calibration_curve(
    probabilities: Sequence[float],
    outcomes: Sequence[float],
    *,
    bins: int = 5,
) -> CalibrationReport:
    """Compare forecast probabilities with realised up-move frequency."""
    if len(probabilities) != len(outcomes):
        raise ValueError("probabilities and outcomes must have equal length")
    if bins <= 0:
        raise ValueError("bins must be positive")
    if not probabilities:
        return CalibrationReport(bins=(), brier_score=None, samples=0)

    grouped: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for probability, outcome in zip(probabilities, outcomes, strict=True):
        if not 0.0 <= probability <= 1.0:
            raise ValueError("probabilities must be between 0 and 1")
        index = min(int(probability * bins), bins - 1)
        grouped[index].append((probability, outcome))

    result: list[CalibrationBin] = []
    for index, group in enumerate(grouped):
        lower = index / bins
        upper = (index + 1) / bins
        if not group:
            result.append(
                CalibrationBin(
                    lower=lower,
                    upper=upper,
                    count=0,
                    predicted_mean=None,
                    observed_rate=None,
                )
            )
            continue
        predicted = fmean(item[0] for item in group)
        observed = fmean(item[1] for item in group)
        result.append(
            CalibrationBin(
                lower=lower,
                upper=upper,
                count=len(group),
                predicted_mean=predicted,
                observed_rate=observed,
            )
        )

    brier = fmean(
        (probability - outcome) ** 2
        for probability, outcome in zip(probabilities, outcomes, strict=True)
    )
    return CalibrationReport(
        bins=tuple(result), brier_score=brier, samples=len(probabilities)
    )
