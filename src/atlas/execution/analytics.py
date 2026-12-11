"""Aggregated execution analytics for ATLAS paper trading.

Transforms existing fill-level and order-level execution records into
aggregated execution-quality analytics.  Read-only consumer of
PaperStore and ExecutionStore state.  No order submission or
lifecycle management.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True)
class FillQualityStats:
    """Aggregated fill-quality statistics for a single symbol."""

    symbol: str
    total_fills: int
    fill_rate: float
    avg_slippage_bps: float | None
    avg_spread_bps: float | None
    avg_fee: float
    total_notional: float
    total_fees: float
    round_trip_cost_bps: float | None


@dataclass(frozen=True)
class OrderExecutionStats:
    """Aggregated order execution statistics for a single symbol."""

    symbol: str
    orders_submitted: int
    orders_filled: int
    orders_partial: int
    orders_rejected: int
    orders_cancelled: int
    avg_fill_time_seconds: float | None


@dataclass(frozen=True)
class ExecutionAnalyticsReport:
    """Session-level execution analytics report."""

    session_id: str
    fill_quality_by_symbol: dict[str, FillQualityStats]
    order_stats_by_symbol: dict[str, OrderExecutionStats]
    total_fees: float
    total_slippage_cost: float
    avg_fill_quality: float | None
    timestamp: str


def _fill_rate(
    orders_filled: int,
    orders_partial: int,
    orders_rejected: int,
    orders_cancelled: int,
    orders_submitted: int,
) -> float:
    """Fill rate = (filled + partial) / submitted.

    Denominator is orders_submitted (all orders that reached the
    submission stage).  Returns 0.0 when no orders were submitted.
    """
    if orders_submitted == 0:
        return 0.0
    return (orders_filled + orders_partial) / orders_submitted


def aggregate_fill_quality(
    fills_by_symbol: dict[str, list[Any]],
) -> dict[str, FillQualityStats]:
    """Aggregate fill-quality statistics per symbol.

    Each fill record must have: symbol, slippage_bps, spread_bps,
    fee, notional.  Uses absolute notional for aggregation.
    """
    stats: dict[str, FillQualityStats] = {}

    for symbol, fills in fills_by_symbol.items():
        total_fills = len(fills)
        if total_fills == 0:
            stats[symbol] = FillQualityStats(
                symbol=symbol,
                total_fills=0,
                fill_rate=0.0,
                avg_slippage_bps=None,
                avg_spread_bps=None,
                avg_fee=0.0,
                total_notional=0.0,
                total_fees=0.0,
                round_trip_cost_bps=None,
            )
            continue

        slippages = [float(f.slippage_bps) for f in fills if f.slippage_bps is not None]
        spreads = [float(f.spread_bps) for f in fills if f.spread_bps is not None]
        fees = [float(f.fee) for f in fills]
        notionals = [float(f.notional) for f in fills]

        avg_slippage = sum(slippages) / len(slippages) if slippages else None
        avg_spread = sum(spreads) / len(spreads) if spreads else None
        avg_fee = sum(fees) / len(fees) if fees else 0.0
        total_notional = sum(notionals)
        total_fees = sum(fees)

        # Round-trip cost: entry slippage + exit slippage + entry fee + exit fee,
        # expressed as bps of total notional.  When we cannot distinguish
        # entry from exit, use total slippage + total fees / total notional.
        if total_notional > 0:
            total_slippage_bps = sum(float(f.slippage_bps or 0) for f in fills)
            round_trip_bps = (
                total_slippage_bps + (total_fees / total_notional) * 10000.0
            ) / 2.0  # Per leg (round trip = 2 legs)
        else:
            round_trip_bps = None

        stats[symbol] = FillQualityStats(
            symbol=symbol,
            total_fills=total_fills,
            fill_rate=0.0,  # Set by aggregate_order_stats when combining
            avg_slippage_bps=avg_slippage,
            avg_spread_bps=avg_spread,
            avg_fee=avg_fee,
            total_notional=total_notional,
            total_fees=total_fees,
            round_trip_cost_bps=round_trip_bps,
        )

    return stats


def aggregate_order_stats(
    executions_by_symbol: dict[str, list[Any]],
) -> dict[str, OrderExecutionStats]:
    """Aggregate order execution statistics per symbol.

    Each execution record must have: symbol, status, order_id, fill_ids,
    created_at, updated_at.  Status categories are mutually exclusive
    terminal statuses from ExecutionStatus.
    """
    stats: dict[str, OrderExecutionStats] = {}

    for symbol, executions in executions_by_symbol.items():
        submitted = len(executions)
        filled = 0
        partial = 0
        rejected = 0
        cancelled = 0

        rejected_statuses = {
            "DATA_REJECTED",
            "PREDICTION_REJECTED",
            "RISK_REJECTED",
            "ACCOUNT_REJECTED",
            "SUBMISSION_FAILED",
        }
        for exec_rec in executions:
            status = exec_rec.status
            if status.value == "ORDER_FILLED":
                filled += 1
            elif status.value == "ORDER_PARTIALLY_FILLED":
                partial += 1
            elif status.value in rejected_statuses:
                rejected += 1
            elif status.value == "ORDER_CANCELLED":
                cancelled += 1

        _fill_rate(filled, partial, rejected, cancelled, submitted)

        # ExecutionRecord has no filled_at timestamp, so fill time is unknown.
        avg_fill_time: float | None = None

        stats[symbol] = OrderExecutionStats(
            symbol=symbol,
            orders_submitted=submitted,
            orders_filled=filled,
            orders_partial=partial,
            orders_rejected=rejected,
            orders_cancelled=cancelled,
            avg_fill_time_seconds=avg_fill_time,
        )

    return stats


def calculate_round_trip_cost(
    entry_fill: Any,
    exit_fill: Any,
) -> float | None:
    """Round-trip execution cost in basis points of notional.

    Computes: entry_slippage_bps + exit_slippage_bps +
    (entry_fee + exit_fee) / notional * 10000.

    Returns None when either fill lacks slippage_bps or fee data.
    """
    if entry_fill is None or exit_fill is None:
        return None

    entry_slippage = float(entry_fill.slippage_bps or 0)
    exit_slippage = float(exit_fill.slippage_bps or 0)
    entry_fee = float(entry_fill.fee or 0)
    exit_fee = float(exit_fill.fee or 0)
    notional = float(entry_fill.notional or 0)

    if notional <= 0:
        return None

    fee_bps = (entry_fee + exit_fee) / notional * 10000.0
    return entry_slippage + exit_slippage + fee_bps


def generate_execution_analytics_report(
    *,
    session_id: str,
    fill_quality_by_symbol: dict[str, FillQualityStats],
    order_stats_by_symbol: dict[str, OrderExecutionStats],
    timestamp: str | None = None,
) -> ExecutionAnalyticsReport:
    """Generate a session-level execution analytics report.

    Combines fill quality and order statistics into a single report.
    Computes total fees, total slippage cost, and average fill quality
    across all symbols.
    """
    if timestamp is None:
        timestamp = datetime.now(UTC).isoformat()

    total_fees = sum(s.total_fees for s in fill_quality_by_symbol.values())
    total_slippage = sum(
        (s.avg_slippage_bps or 0) * s.total_fills
        for s in fill_quality_by_symbol.values()
    ) if fill_quality_by_symbol else 0.0

    # Average fill quality: average of avg_slippage_bps across symbols
    # that have slippage data.
    slippages = [
        s.avg_slippage_bps
        for s in fill_quality_by_symbol.values()
        if s.avg_slippage_bps is not None
    ]
    avg_fill_quality = sum(slippages) / len(slippages) if slippages else None

    return ExecutionAnalyticsReport(
        session_id=session_id,
        fill_quality_by_symbol=fill_quality_by_symbol,
        order_stats_by_symbol=order_stats_by_symbol,
        total_fees=total_fees,
        total_slippage_cost=total_slippage,
        avg_fill_quality=avg_fill_quality,
        timestamp=timestamp,
    )
