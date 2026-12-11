"""Portfolio-level risk analytics for ATLAS paper trading.

Extends risk assessment from individual trade limits (RiskGate) to
portfolio-level measures: VaR, max drawdown, concentration, correlation.

All functions are read-only consumers of PaperStore state.  No risk
configuration is modified.  No orders are submitted.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from decimal import Decimal
from statistics import fmean
from typing import Any


@dataclass(frozen=True)
class PortfolioRiskMetrics:
    """Portfolio-level risk metrics for a single paper account."""

    account_id: str
    total_equity: Decimal
    var_95: float | None
    var_99: float | None
    max_drawdown: float
    concentration_risk: float
    correlation_risk: float | None
    beta: float | None
    daily_var: float | None
    utilization_rate: float


@dataclass(frozen=True)
class ConcentrationCheck:
    """Concentration check for a single position."""

    symbol: str
    position_pct: float
    limit_pct: float
    breached: bool


@dataclass(frozen=True)
class CorrelationMatrix:
    """Pairwise instrument correlation matrix."""

    symbols: tuple[str, ...]
    matrix: tuple[tuple[float, ...], ...]
    max_pairwise_correlation: float | None


@dataclass(frozen=True)
class PortfolioRiskReport:
    """Structured portfolio risk report."""

    session_id: str
    account_metrics: PortfolioRiskMetrics
    concentration: tuple[ConcentrationCheck, ...]
    correlation: CorrelationMatrix | None
    overall_risk_score: float
    timestamp: str


def _sorted_equity_curve(
    positions: tuple[Any, ...],
    trades: tuple[Any, ...],
    account_equity: Decimal,
) -> list[float]:
    """Reconstruct a historical equity curve from trades and current equity.

    Equity points are computed by applying trade net P&L sequentially to
    the starting equity (current equity minus all realised trade P&L).
    Points are returned in chronological order of trade closed_at.
    """
    trades_sorted = sorted(trades, key=lambda t: (t.closed_at, t.trade_id))
    total_realised = sum((t.net_pnl for t in trades_sorted), Decimal(0))
    starting_equity = account_equity - total_realised

    curve: list[float] = []
    running_equity = starting_equity
    for trade in trades_sorted:
        running_equity += trade.net_pnl
        curve.append(float(running_equity))
    # Append the final (current) equity as the last point.
    curve.append(float(account_equity))
    return curve


def calculate_var(
    equity_curve: list[float], *, confidence: float = 0.95
) -> float | None:
    """Historical simulation Value at Risk.

    Returns VaR as a non-negative loss measure (fraction of equity).
    Requires at least 10 valid equity observations.
    Returns None when insufficient observations exist.
    """
    if len(equity_curve) < 10:
        return None

    returns: list[float] = []
    for previous, current in itertools.pairwise(equity_curve):
        if previous <= 0:
            continue
        returns.append(current / previous - 1.0)

    if len(returns) < 10:
        return None

    sorted_returns = sorted(returns)
    # Historical simulation: VaR at confidence level c is the (1-c) quantile
    # of the loss distribution (negative returns).
    alpha = 1.0 - confidence
    index = math.ceil(alpha * len(sorted_returns)) - 1
    index = max(0, min(index, len(sorted_returns) - 1))
    var = -sorted_returns[index]
    # VaR is a non-negative loss measure.
    return max(0.0, var)


def calculate_max_drawdown(equity_curve: list[float]) -> float:
    """Peak-to-trough equity decline as a fraction (0 to 1).

    Returns 0.0 for empty or invalid curves.
    """
    if not equity_curve:
        return 0.0

    peak = equity_curve[0]
    max_dd = 0.0
    for value in equity_curve:
        peak = max(peak, value)
        drawdown = (peak - value) / peak if peak > 0 else 0.0
        max_dd = max(max_dd, drawdown)
    return max(0.0, min(1.0, max_dd))


def check_concentration(
    positions: tuple[Any, ...],
    account_equity: Decimal,
    *,
    limits: dict[str, float] | None = None,
) -> tuple[ConcentrationCheck, ...]:
    """Check each position's concentration against configurable limits.

    Position percentage is based on absolute notional value
    (|quantity × mark price|) as a fraction of account equity.
    """
    if account_equity <= 0:
        raise ValueError("account_equity must be positive")

    limits = limits or {}
    default_limit = 0.20  # 20% default concentration limit

    checks: list[ConcentrationCheck] = []
    for pos in positions:
        notional = abs(pos.quantity) * pos.current_mark_price
        position_pct = float(notional / account_equity) if account_equity > 0 else 0.0
        limit_pct = limits.get(pos.symbol, default_limit)
        breached = position_pct > limit_pct
        checks.append(
            ConcentrationCheck(
                symbol=pos.symbol,
                position_pct=position_pct,
                limit_pct=limit_pct,
                breached=breached,
            )
        )

    return tuple(checks)


def calculate_correlation(
    returns_matrix: dict[str, list[float]],
) -> CorrelationMatrix | None:
    """Pairwise instrument correlation matrix.

    Returns None when fewer than 2 symbols or insufficient observations.
    Matrix is symmetric with diagonal = 1.0.
    """
    symbols = tuple(sorted(returns_matrix.keys()))
    if len(symbols) < 2:
        return None

    # Align returns by index (assumes same-length observation windows).
    min_len = min(
        len(returns_matrix[s]) for s in symbols if returns_matrix[s]
    )
    if min_len < 2:
        return None

    aligned: dict[str, list[float]] = {}
    for s in symbols:
        rets = returns_matrix[s]
        if len(rets) < 2:
            return None
        aligned[s] = rets[:min_len]

    matrix: list[list[float]] = []
    max_corr: float | None = None
    for i, s1 in enumerate(symbols):
        row: list[float] = []
        for j, s2 in enumerate(symbols):
            if i == j:
                row.append(1.0)
                continue
            x = aligned[s1]
            y = aligned[s2]
            mean_x = fmean(x)
            mean_y = fmean(y)
            denom_x = math.sqrt(sum((v - mean_x) ** 2 for v in x))
            denom_y = math.sqrt(sum((v - mean_y) ** 2 for v in y))
            if denom_x == 0 or denom_y == 0:
                corr = 0.0  # constant series → no correlation
            else:
                numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y, strict=True))
                corr = numerator / (denom_x * denom_y)
                corr = max(-1.0, min(1.0, corr))
            row.append(corr)
            if i < j and (max_corr is None or abs(corr) > abs(max_corr)):
                max_corr = corr
        matrix.append(row)

    return CorrelationMatrix(
        symbols=symbols,
        matrix=tuple(tuple(row) for row in matrix),
        max_pairwise_correlation=max_corr,
    )


def _risk_score(
    var_95: float | None,
    max_drawdown: float,
    concentration_risk: float,
    correlation_risk: float | None,
) -> float:
    """Normalise portfolio risk into a 0-1 score.

    Weights: VaR (30%), drawdown (30%), concentration (20%), correlation (20%).
    Missing components are treated as 0 contribution but reduce confidence.
    """
    components: list[float] = []
    weights: list[float] = []

    if var_95 is not None:
        components.append(min(1.0, var_95 / 0.05))  # 5% VaR = full score
        weights.append(0.30)
    if max_drawdown > 0:
        components.append(min(1.0, max_drawdown / 0.20))  # 20% DD = full score
        weights.append(0.30)
    if concentration_risk > 0:
        components.append(min(1.0, concentration_risk / 0.50))  # 50% conc = full score
        weights.append(0.20)
    if correlation_risk is not None:
        components.append(min(1.0, abs(correlation_risk)))
        weights.append(0.20)

    if not components or sum(weights) == 0:
        return 0.0

    weighted = sum(c * w for c, w in zip(components, weights, strict=True))
    total_weight = sum(weights)
    return max(0.0, min(1.0, weighted / total_weight))


def generate_portfolio_risk_report(
    *,
    session_id: str,
    account_id: str,
    account_equity: Decimal,
    positions: tuple[Any, ...],
    trades: tuple[Any, ...],
    limits: dict[str, float] | None = None,
    returns_matrix: dict[str, list[float]] | None = None,
    timestamp: str | None = None,
) -> PortfolioRiskReport:
    """Generate a complete portfolio risk report from actual persisted records.

    All inputs are read from existing PaperStore state.  No risk
    configuration is modified.
    """
    from datetime import UTC, datetime

    if timestamp is None:
        timestamp = datetime.now(UTC).isoformat()

    equity_curve = _sorted_equity_curve(positions, trades, account_equity)

    var_95 = calculate_var(equity_curve, confidence=0.95)
    var_99 = calculate_var(equity_curve, confidence=0.99) if len(equity_curve) >= 10 else None
    max_dd = calculate_max_drawdown(equity_curve)
    concentration = check_concentration(positions, account_equity, limits=limits)
    concentration_risk = (
        max((c.position_pct for c in concentration), default=0.0) if concentration else 0.0
    )

    correlation = None
    correlation_risk = None
    if returns_matrix is not None:
        correlation = calculate_correlation(returns_matrix)
        correlation_risk = correlation.max_pairwise_correlation if correlation else None

    overall_risk_score = _risk_score(var_95, max_dd, concentration_risk, correlation_risk)

    metrics = PortfolioRiskMetrics(
        account_id=account_id,
        total_equity=account_equity,
        var_95=var_95,
        var_99=var_99,
        max_drawdown=max_dd,
        concentration_risk=concentration_risk,
        correlation_risk=correlation_risk,
        beta=None,  # No valid benchmark source available
        daily_var=var_95,  # Daily VaR uses the same historical simulation
        utilization_rate=concentration_risk,
    )

    return PortfolioRiskReport(
        session_id=session_id,
        account_metrics=metrics,
        concentration=concentration,
        correlation=correlation,
        overall_risk_score=overall_risk_score,
        timestamp=timestamp,
    )
