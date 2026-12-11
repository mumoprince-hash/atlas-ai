"""Result records produced by the backtester."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class EquityPoint:
    timestamp: datetime
    equity: float
    exposure: int
    drawdown: float


@dataclass(frozen=True)
class Trade:
    symbol: str
    side: str
    quantity: float
    entry_time: datetime
    entry_price: float
    exit_time: datetime
    exit_price: float
    gross_pnl: float
    fees: float
    net_pnl: float
    bars_held: int
    exit_reason: str
    confidence: float
    probability: float


@dataclass(frozen=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    predicted_mean: float | None
    observed_rate: float | None


@dataclass(frozen=True)
class CalibrationReport:
    bins: tuple[CalibrationBin, ...]
    brier_score: float | None
    samples: int


@dataclass(frozen=True)
class BacktestMetrics:
    starting_equity: float
    ending_equity: float
    net_return: float
    max_drawdown: float
    sharpe: float
    sortino: float
    profit_factor: float
    trades: int
    wins: int
    losses: int
    win_rate: float
    average_win: float
    average_loss: float
    expectancy: float
    total_fees: float
    average_bars_held: float
    exposure: float


@dataclass(frozen=True)
class BacktestResult:
    symbol: str
    timeframe: str
    bars: int
    starting_equity: float
    ending_equity: float
    equity_curve: tuple[EquityPoint, ...]
    trades: tuple[Trade, ...]
    metrics: BacktestMetrics
    calibration: CalibrationReport
    prediction_count: int
    skipped_signals: int
