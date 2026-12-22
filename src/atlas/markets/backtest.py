"""Walk-forward backtesting studio for the recommendation model.

The self-vet endpoint answers "was the direction right?". This module answers the
next question a trader actually asks: *what would that record have done to an
account?* It replays the same fitted model over the same history, but exits each
trade on real stop/target barriers instead of grading a fixed-horizon close, sizes
every position with the same RiskGate-compatible sizing the live path uses, and
compounds the result into an equity curve.

Design rules
------------
- **No look-ahead.** Folds are refitted only on rows whose horizon resolved before
  the decision timestamp, exactly like :func:`atlas.markets.recommendations.self_vet`.
  Barriers are resolved forward, never backward.
- **Same sizing as live.** :func:`size_position` decides the quantity, so the
  drawdown here is the drawdown the RiskGate would have allowed.
- **One position per instrument at a time.** A symbol cannot be re-entered while an
  earlier simulated trade is still open; overlapping entries would be a fictional
  leverage that the live path does not permit.
- **Honest comparison.** Buy-and-hold is computed over the identical window on the
  identical instruments, so the verdict is measured, not asserted.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from atlas.markets.model import LogisticModel
from atlas.markets.recommendations import (
    LONG_PROB,
    MIN_CANDLES,
    SHORT_PROB,
    STOP_ATR_MULT,
    TARGET_R_MULTIPLE,
    UNIVERSE,
    CandleGetter,
    DirectionModels,
    Market,
    _bundle,
    _dataset,
    _fit_models_from_rows,
    _load_candles,
    size_position,
)
from atlas.timeframes import duration_seconds

# Backtest cadence. Fewer refits than the self-vet replay keeps the endpoint
# responsive while still walking the model forward through the window.
BACKTEST_REFIT_STRIDE = 120
# Only the most recent training rows are used, mirroring the recency weighting
# the live fit applies: a decade-old regime should not dominate today's weights.
BACKTEST_MAX_TRAIN_ROWS = 6000
BACKTEST_DEFAULT_SAMPLES = 120
BACKTEST_MAX_CURVE_POINTS = 160
BACKTEST_TTL_SECONDS = 300.0


@dataclass(frozen=True)
class _Frame:
    """Per-instrument series plus everything needed to resolve a simulated trade."""

    market: Market
    candles: list[Any]
    closes: list[float]
    rows: list[dict[str, Any]]


def _barrier_exit(
    candles: list[Any],
    index: int,
    horizon: int,
    direction: int,
    stop: float,
    target: float,
    closes: list[float],
) -> tuple[str, float, int]:
    """Resolve a trade by stop/target barrier, falling back to the horizon close.

    The stop is checked before the target inside the same bar: if a bar spans both
    levels there is no way to know the intra-bar order, so the pessimistic
    assumption is used.
    """
    end = min(index + horizon, len(candles) - 1)
    for j in range(index + 1, end + 1):
        high = float(candles[j].high)
        low = float(candles[j].low)
        if direction > 0:
            if low <= stop:
                return "stop", stop, j
            if high >= target:
                return "target", target, j
        else:
            if high >= stop:
                return "stop", stop, j
            if low <= target:
                return "target", target, j
    return "horizon", closes[end], end


def _max_drawdown_pct(curve: list[dict[str, Any]]) -> float:
    peak = None
    worst = 0.0
    for point in curve:
        equity = float(point["equity"])
        peak = equity if peak is None else max(peak, equity)
        if peak and peak > 0:
            worst = min(worst, (equity - peak) / peak * 100.0)
    return round(worst, 2)


def _frames(by_symbol: dict[str, list[Any]]) -> tuple[dict[str, _Frame], list[dict]]:
    frames: dict[str, _Frame] = {}
    failures: list[dict] = []
    for market in UNIVERSE:
        candles = by_symbol.get(market.symbol)
        if not candles or len(candles) < MIN_CANDLES + market.horizon_bars + 1:
            continue
        try:
            rows = _dataset(_bundle(candles), candles, market)
        except Exception as exc:  # noqa: BLE001 - one bad series must not kill the run
            failures.append(
                {
                    "symbol": market.symbol,
                    "reason": f"{type(exc).__name__}: {exc}"[:240],
                }
            )
            continue
        if not rows:
            continue
        for row in rows:
            row["symbol"] = market.symbol
            row["asset_class"] = market.asset_class
        frames[market.symbol] = _Frame(
            market, list(candles), [float(c.close) for c in candles], rows
        )
    return frames, failures


def _buy_and_hold(frames: dict[str, _Frame], start: datetime, end: datetime) -> dict[str, Any]:
    """Equal-weight buy-and-hold over the identical window and instruments."""
    returns: list[float] = []
    by_class: dict[str, list[float]] = {}
    for frame in frames.values():
        series = [c for c in frame.candles if start <= c.timestamp <= end]
        if len(series) < 2:
            continue
        first = float(series[0].close)
        last = float(series[-1].close)
        if first <= 0:
            continue
        change = (last - first) / first
        returns.append(change)
        by_class.setdefault(frame.market.asset_class, []).append(change)
    if not returns:
        return {"instruments": 0, "return_pct": None, "by_asset_class": []}
    return {
        "instruments": len(returns),
        "return_pct": round(sum(returns) / len(returns) * 100.0, 2),
        "by_asset_class": [
            {
                "asset_class": asset_class,
                "instruments": len(values),
                "return_pct": round(sum(values) / len(values) * 100.0, 2),
            }
            for asset_class, values in sorted(by_class.items())
        ],
    }


def _stats(trades: list[dict[str, Any]], equity: float, start_equity: float) -> dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": None,
            "final_equity": round(equity, 2),
            "total_return_pct": round((equity - start_equity) / start_equity * 100.0, 2),
            "avg_trade_pct": None,
            "avg_win_pct": None,
            "avg_loss_pct": None,
            "profit_factor": None,
            "expectancy_pct": None,
            "avg_r_multiple": None,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
        }
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gross_profit = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    trade_returns = [t["return_pct"] for t in trades]
    r_multiples = [t["r_multiple"] for t in trades]
    return {
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(len(wins) / len(trades) * 100.0, 2),
        "final_equity": round(equity, 2),
        "total_return_pct": round((equity - start_equity) / start_equity * 100.0, 2),
        "avg_trade_pct": round(sum(trade_returns) / len(trade_returns), 4),
        "avg_win_pct": round(sum(t["return_pct"] for t in wins) / len(wins), 4) if wins else None,
        "avg_loss_pct": round(sum(t["return_pct"] for t in losses) / len(losses), 4) if losses else None,
        "profit_factor": round(gross_profit / gross_loss, 3) if gross_loss > 0 else None,
        "expectancy_pct": round(sum(trade_returns) / len(trade_returns), 4),
        "avg_r_multiple": round(sum(r_multiples) / len(r_multiples), 3) if r_multiples else None,
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
    }


def _group(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(str(row[key]), []).append(row)
    out: list[dict[str, Any]] = []
    for name, items in sorted(buckets.items()):
        wins = sum(1 for item in items if item["pnl"] > 0)
        out.append(
            {
                key: name,
                "trades": len(items),
                "wins": wins,
                "win_rate_pct": round(wins / len(items) * 100.0, 2),
                "pnl": round(sum(item["pnl"] for item in items), 2),
                "avg_return_pct": round(
                    sum(item["return_pct"] for item in items) / len(items), 4
                ),
            }
        )
    return out


def _downsample(curve: list[dict[str, Any]], limit: int = BACKTEST_MAX_CURVE_POINTS) -> list[dict[str, Any]]:
    if len(curve) <= limit:
        return curve
    step = max(1, len(curve) // limit)
    sampled = curve[::step]
    if sampled[-1]["timestamp"] != curve[-1]["timestamp"]:
        sampled = sampled + [curve[-1]]
    return sampled


def run(
    *,
    samples: int = BACKTEST_DEFAULT_SAMPLES,
    equity: float = 10_000.0,
    risk_pct: float = 0.005,
    refresh: bool = False,
    candle_getter: CandleGetter | None = None,
) -> dict[str, Any]:
    """Simulate the recommendation model over the walk-forward window."""
    by_symbol, failures = _load_candles(refresh=refresh, candle_getter=candle_getter)
    frames, frame_failures = _frames(by_symbol)
    failures = failures + frame_failures
    if not frames:
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "live": candle_getter is None,
            "window": {"samples_per_symbol": samples, "test_points": 0},
            "settings": _settings(equity, risk_pct),
            "model": {"family": "not fitted", "walk_forward_folds": 0},
            "stats": _stats([], equity, equity),
            "max_drawdown_pct": 0.0,
            "buy_and_hold": {"instruments": 0, "return_pct": None, "by_asset_class": []},
            "equity_curve": [],
            "trades": [],
            "by_asset_class": [],
            "by_side": [],
            "by_outcome": [],
            "skipped": sorted(failures, key=lambda f: f.get("symbol", "")),
            "notes": ["no instrument had enough history to simulate"],
        }

    pooled: list[dict[str, Any]] = []
    for frame in frames.values():
        for row in frame.rows:
            horizon_seconds = duration_seconds(frame.market.timeframe) * frame.market.horizon_bars
            row["resolved_at"] = row["timestamp"] + timedelta(seconds=horizon_seconds)
        pooled.extend(frame.rows)
    pooled.sort(key=lambda row: row["resolved_at"])

    test_points: list[dict[str, Any]] = []
    for frame in frames.values():
        test_points.extend(frame.rows[-max(1, samples) :])
    test_points.sort(key=lambda row: row["timestamp"])

    start_equity = float(equity)
    current = start_equity
    busy_until: dict[str, int] = {}
    trades: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = [
        {"timestamp": test_points[0]["timestamp"].isoformat(), "equity": round(current, 2)}
    ]
    folds = 0
    last_book = DirectionModels(None, {})
    neutral = 0

    for start in range(0, len(test_points), BACKTEST_REFIT_STRIDE):
        chunk = test_points[start : start + BACKTEST_REFIT_STRIDE]
        cutoff = chunk[0]["timestamp"]
        train = [row for row in pooled if row["resolved_at"] <= cutoff]
        if len(train) > BACKTEST_MAX_TRAIN_ROWS:
            train = train[-BACKTEST_MAX_TRAIN_ROWS:]
        last_book = _fit_models_from_rows(train, cutoff)
        if last_book.fitted:
            folds += 1

        for row in chunk:
            frame = frames[row["symbol"]]
            model = last_book.for_class(row["asset_class"])
            if model is not None:
                probability = model.probability(row["features"])
                if probability >= LONG_PROB:
                    side = "long"
                elif probability <= SHORT_PROB:
                    side = "short"
                else:
                    neutral += 1
                    continue
            else:
                side = row["legacy_side"]
                if side == "no_trade":
                    neutral += 1
                    continue
            atr = row.get("atr")
            entry = float(row["entry"])
            if atr is None or atr <= 0 or entry <= 0:
                continue
            direction = 1 if side == "long" else -1
            stop = entry - direction * STOP_ATR_MULT * atr
            target = entry + direction * STOP_ATR_MULT * atr * TARGET_R_MULTIPLE
            if stop <= 0 or target <= 0:
                continue
            # One position per instrument at a time.
            if row["index"] <= busy_until.get(row["symbol"], -1):
                continue
            sizing = size_position(
                equity=current, risk_pct=risk_pct, entry=entry, stop=stop
            )
            quantity = float(sizing.get("quantity") or 0.0)
            if quantity <= 0:
                continue

            outcome, exit_price, exit_index = _barrier_exit(
                frame.candles,
                row["index"],
                frame.market.horizon_bars,
                direction,
                stop,
                target,
                frame.closes,
            )
            pnl = (exit_price - entry) * direction * quantity
            risk_amount = abs(entry - stop) * quantity
            current += pnl
            busy_until[row["symbol"]] = exit_index
            closed_at = frame.candles[exit_index].timestamp
            trades.append(
                {
                    "symbol": row["symbol"],
                    "asset_class": row["asset_class"],
                    "side": side,
                    "opened_at": row["timestamp"].isoformat(),
                    "closed_at": closed_at.isoformat(),
                    "entry": round(entry, 8),
                    "exit": round(float(exit_price), 8),
                    "stop": round(stop, 8),
                    "target": round(target, 8),
                    "quantity": round(quantity, 8),
                    "outcome": outcome,
                    "pnl": round(pnl, 2),
                    "return_pct": round((exit_price - entry) / entry * direction * 100.0, 4),
                    "r_multiple": round(pnl / risk_amount, 3) if risk_amount > 0 else None,
                    "equity_after": round(current, 2),
                }
            )
            curve.append({"timestamp": closed_at.isoformat(), "equity": round(current, 2)})

    window_start = test_points[0]["timestamp"]
    # The graded window ends when the last test row resolves, not "now": giving the
    # benchmark extra future bars would make the comparison dishonest.
    last_point = test_points[-1]
    last_frame = frames[last_point["symbol"]]
    window_end = last_point["timestamp"] + timedelta(
        seconds=duration_seconds(last_frame.market.timeframe) * last_frame.market.horizon_bars
    )
    stats = _stats(trades, current, start_equity)
    drawdown = _max_drawdown_pct(curve)
    benchmark = _buy_and_hold(frames, window_start, window_end)
    pooled_model: LogisticModel | None = last_book.pooled

    notes = [
        "Barrier exits are resolved conservatively: when a bar spans both stop and target, the stop is assumed to have been hit first.",
        "One position per instrument at a time; a new entry waits until the previous simulated trade closes.",
        "Sizing uses the live risk-per-trade budget, so equity can be capped by available cash exactly as the paper engine caps it.",
        "Fees, slippage and funding are not modelled; real fills are worse than this curve.",
    ]
    if stats["trades"] == 0:
        notes.insert(0, "No simulated trade cleared the probability band and the sizing floor in this window.")

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "live": candle_getter is None,
        "window": {
            "samples_per_symbol": samples,
            "test_points": len(test_points),
            "start": window_start.isoformat(),
            "end": window_end.isoformat(),
            "instruments": len(frames),
        },
        "settings": _settings(equity, risk_pct),
        "model": {
            "family": "ridge-logistic" if folds else "legacy-vote (not enough labels to fit)",
            "walk_forward_folds": folds,
            "neutral_skips": neutral,
            "training_rows_last_fit": pooled_model.samples if pooled_model else 0,
            "per_class_models": sorted(last_book.per_class),
            "coefficients": pooled_model.coefficients if pooled_model else None,
        },
        "stats": stats,
        "max_drawdown_pct": drawdown,
        "buy_and_hold": benchmark,
        "edge_vs_buy_and_hold_pct": (
            round(stats["total_return_pct"] - benchmark["return_pct"], 2)
            if benchmark.get("return_pct") is not None
            else None
        ),
        "equity_curve": _downsample(curve),
        "trades": trades[-200:],
        "by_asset_class": _group(trades, "asset_class"),
        "by_side": _group(trades, "side"),
        "by_outcome": _group(trades, "outcome"),
        "skipped": sorted(failures, key=lambda f: f.get("symbol", "")),
        "notes": notes,
    }


def _settings(equity: float, risk_pct: float) -> dict[str, Any]:
    return {
        "starting_equity": equity,
        "risk_pct": risk_pct,
        "stop_atr_multiple": STOP_ATR_MULT,
        "target_r_multiple": TARGET_R_MULTIPLE,
        "refit_stride": BACKTEST_REFIT_STRIDE,
        "max_train_rows": BACKTEST_MAX_TRAIN_ROWS,
        "long_probability": LONG_PROB,
        "short_probability": SHORT_PROB,
    }


_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"ts": 0.0, "key": None, "payload": None}


def run_cached(
    *,
    samples: int = BACKTEST_DEFAULT_SAMPLES,
    equity: float = 10_000.0,
    risk_pct: float = 0.005,
    refresh: bool = False,
) -> dict[str, Any]:
    """Same as :func:`run` with a short-lived cache (a simulation takes seconds)."""
    key = (samples, round(float(equity), 2), round(float(risk_pct), 6))
    if not refresh:
        with _CACHE_LOCK:
            fresh = (time.monotonic() - float(_CACHE["ts"])) < BACKTEST_TTL_SECONDS
            if fresh and _CACHE["key"] == key and _CACHE["payload"] is not None:
                return dict(_CACHE["payload"])
    payload = run(samples=samples, equity=equity, risk_pct=risk_pct, refresh=refresh)
    with _CACHE_LOCK:
        _CACHE["ts"] = time.monotonic()
        _CACHE["key"] = key
        _CACHE["payload"] = dict(payload)
    return payload


def reset_cache() -> None:
    with _CACHE_LOCK:
        _CACHE["ts"] = 0.0
        _CACHE["key"] = None
        _CACHE["payload"] = None
