"""Equity-curve and risk/performance analytics for the ATLAS paper engine.

Provides deterministic, dependency-free metric functions operating on an equity
series or realized PnL list, plus :func:`account_performance` that materializes a
curve from a real paper account's closed trades. All formulas are explicit and
unit-tested; nothing is network-bound.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import mean, pstdev

from atlas.paper.engine import PaperExecutionEngine


# ---------------------------------------------------------------------------
# Equity curve construction
# ---------------------------------------------------------------------------
def equity_curve(starting_equity: float, realized_pnls: Sequence[float]) -> list[float]:
    """Build a cumulative equity curve from a starting value and realized PnLs."""
    curve = [float(starting_equity)]
    for pnl in realized_pnls:
        curve.append(curve[-1] + float(pnl))
    return curve


# ---------------------------------------------------------------------------
# Risk metrics
# ---------------------------------------------------------------------------
def _returns(equity: Sequence[float]) -> list[float]:
    out: list[float] = []
    for i in range(1, len(equity)):
        prev = equity[i - 1]
        if prev == 0:
            continue
        out.append((equity[i] - prev) / prev)
    return out


def max_drawdown(equity: Sequence[float]) -> float:
    """Largest peak-to-trough decline, as a positive fraction (0.0 if none)."""
    if not equity:
        return 0.0
    peak = equity[0]
    worst = 0.0
    for value in equity:
        peak = max(peak, value)
        if peak > 0:
            dd = (peak - value) / peak
            worst = max(worst, dd)
    return worst


def risk_metrics(
    equity: Sequence[float],
    periods_per_year: int = 252,
) -> dict[str, float | None]:
    """Compute Sharpe, Sortino, max drawdown and Calmar from an equity series.

    Returns ``None`` for ratios whose denominator is zero (no risk to measure).
    """
    n = len(equity)
    if n < 2:
        return {
            "total_return_pct": 0.0,
            "sharpe": None,
            "sortino": None,
            "max_drawdown": 0.0,
            "calmar": None,
            "volatility": None,
            "observations": n,
        }
    rets = _returns(equity)
    total_return_pct = (equity[-1] - equity[0]) / equity[0] * 100.0 if equity[0] != 0 else 0.0

    vol = pstdev(rets) if len(rets) >= 2 else 0.0
    mu = mean(rets) if rets else 0.0
    sharpe = (mu / vol * math.sqrt(periods_per_year)) if vol > 0 else None

    downside = [r for r in rets if r < 0]
    downside_vol = pstdev(downside) if len(downside) >= 2 else (downside[0] if len(downside) == 1 else 0.0)
    sortino = (mu / downside_vol * math.sqrt(periods_per_year)) if downside_vol > 0 else None

    mdd = max_drawdown(equity)
    calmar = (total_return_pct / 100.0) / mdd if mdd > 0 else None

    return {
        "total_return_pct": total_return_pct,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": mdd,
        "calmar": calmar,
        "volatility": vol,
        "observations": n,
    }


# ---------------------------------------------------------------------------
# Trade statistics
# ---------------------------------------------------------------------------
def trade_stats(realized_pnls: Sequence[float]) -> dict[str, float | int | None]:
    """Win rate, profit factor, expectancy from a list of realized PnLs."""
    pnls = [float(p) for p in realized_pnls]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    total = len(pnls)
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else None
    return {
        "total_trades": total,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": (len(wins) / total) if total else None,
        "profit_factor": profit_factor,
        "expectancy": (mean(pnls) if pnls else None),
        "avg_win": (mean(wins) if wins else None),
        "avg_loss": (mean(losses) if losses else None),
    }


# ---------------------------------------------------------------------------
# Account adapter (reads the real paper store)
# ---------------------------------------------------------------------------
def account_performance(
    engine: PaperExecutionEngine,
    account_id: str,
    periods_per_year: int = 252,
    max_curve_points: int = 1000,
) -> dict:
    """Materialize a performance report for a paper account from its closed trades."""
    account = engine.get_account(account_id)
    trades = engine.store.list_trades(account_id)

    # Tolerant field access: TradeRecord schema is stable but we guard any drift.
    def _ts(t):
        return getattr(t, "closed_at", None) or getattr(t, "timestamp", None)

    ordered = sorted(trades, key=lambda t: (_ts(t) is None, _ts(t) or 0))
    realized = [float(getattr(t, "realized_pnl", 0.0) or 0.0) for t in ordered]

    starting = (
        getattr(account, "initial_capital", None)
        or getattr(account, "starting_equity", None)
        or getattr(account, "balance", 100.0)
    )
    starting = float(starting)
    curve = equity_curve(starting, realized)
    shown = curve if len(curve) <= max_curve_points else curve[-max_curve_points:]

    return {
        "account_id": account_id,
        "starting_equity": starting,
        "ending_equity": curve[-1] if curve else starting,
        "equity_curve": shown,
        "equity_curve_truncated": len(curve) > max_curve_points,
        "metrics": risk_metrics(curve, periods_per_year),
        "trades": trade_stats(realized),
    }
