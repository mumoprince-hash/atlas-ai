"""Prediction ledger integration for pre-trade recommendations.

Two jobs:

1. :func:`persist_predictions` -- write each actionable recommendation into the
   append-only prediction ledger (deduplicated per instrument/bar/model).
2. :func:`report` -- resolve matured predictions against real candles and grade
   them: which calls were right, which were wrong, and what the hit rate is in
   percentages (overall, per instrument, and by confidence band).

Resolution only ever uses real market data for the prediction's own instrument.
Predictions whose decision candle is no longer inside the fetch window stay
``INSUFFICIENT_DATA`` instead of being guessed.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from atlas.ledger.service import LedgerService

from atlas.markets.recommendations import CandleGetter, candles_by_symbol

MODEL_ID = "atlas.recommendations.v1"
MODEL_FAMILY = "atlas"
MODEL_VERSION = "1.0.0"
MAX_RESOLVE = 400
# Only predictions sourced from a real provider are graded. Anything recorded
# from synthetic/injected candles can never be honestly resolved, so it is
# excluded rather than counted as a pass or a fail.
REAL_SOURCES = frozenset({"coinbase", "frankfurter", "yahoo"})


def _gradeable(ledger_service: LedgerService, limit: int | None = None) -> list:
    predictions = [
        p
        for p in ledger_service.list_predictions(model_id=MODEL_ID)
        if p.data_source in REAL_SOURCES
    ]
    if limit is not None:
        predictions = predictions[-limit:]
    return predictions


def persist_predictions(
    ledger_service: LedgerService,
    items: Sequence[dict],
    *,
    model_id: str = MODEL_ID,
) -> int:
    """Record actionable ideas in the ledger. Returns the number of new rows."""
    try:
        existing = {
            (p.instrument, p.decision_candle_timestamp)
            for p in ledger_service.list_predictions(model_id=model_id)
        }
    except Exception:  # noqa: BLE001 - ledger must never break the read path
        existing = set()

    recorded = 0
    for item in items:
        if not item.get("actionable") or not item.get("levels"):
            continue
        key = (item["symbol"], item["decision_candle_timestamp"])
        if key in existing:
            continue
        direction = 1 if item["side"] == "long" else -1
        payload: dict[str, Any] = {
            "instrument": item["symbol"],
            "timeframe": item["timeframe"],
            "direction": direction,
            "probability": item["confidence"],
            "confidence": item["confidence"],
            "horizon_bars": item["horizon_bars"],
            "decision_timestamp": item["decision_candle_timestamp"],
            "prediction_timestamp": datetime.now(UTC).isoformat(),
            "decision_candle_timestamp": item["decision_candle_timestamp"],
            "decision_bar_index": item["decision_bar_index"],
            "data_source": item.get("provider") or "unknown",
            "predicted_value": item["last_price"],
        }
        snapshot = {
            "components": item.get("components", {}),
            "levels": item.get("levels"),
            "last_price": item.get("last_price"),
            "atr": item.get("atr"),
        }
        metadata = {
            "entry": (item.get("levels") or {}).get("entry"),
            "stop": (item.get("levels") or {}).get("stop"),
            "target": (item.get("levels") or {}).get("target"),
            "rr": (item.get("levels") or {}).get("rr"),
            "reasons": item.get("reasons", []),
        }
        try:
            ledger_service.record_prediction(
                payload,
                asset_class=item["asset_class"],
                prediction_type="strategy_signal",
                model_family=MODEL_FAMILY,
                model_id=model_id,
                model_version=MODEL_VERSION,
                feature_schema=tuple(snapshot["components"].keys()),
                feature_snapshot=snapshot,
                data_source=item.get("provider") or "unknown",
                metadata=metadata,
            )
        except Exception:  # noqa: BLE001 - a ledger write failure is not a trade blocker
            continue
        existing.add(key)
        recorded += 1
    return recorded


def resolve(ledger_service: LedgerService, *, candle_getter: CandleGetter | None = None) -> dict[str, Any]:
    """Mature every pending prediction whose horizon has real candles after it."""
    predictions = _gradeable(ledger_service, MAX_RESOLVE)
    pending = []
    for pred in predictions:
        outcome = ledger_service.store.get_outcome_by_prediction(pred.prediction_id)
        if outcome is None or outcome.outcome_status.value == "PENDING":
            pending.append(pred)

    grouped: dict[tuple[str, str], list] = {}
    for pred in pending:
        grouped.setdefault((pred.instrument, pred.timeframe), []).append(pred)

    matured = 0
    failed: list[dict] = []
    candles_map, fetch_failures = candles_by_symbol(
        [symbol for symbol, _ in grouped], candle_getter=candle_getter
    )
    failed.extend(fetch_failures)
    for (symbol, timeframe), group in grouped.items():
        candles = candles_map.get(symbol)
        if not candles:
            if not any(f.get("symbol") == symbol for f in fetch_failures):
                failed.append({"symbol": symbol, "reason": "no candles available"})
            continue
        for pred in group:
            try:
                outcome = ledger_service.evaluate_outcome(pred.prediction_id, candles)
            except Exception as exc:  # noqa: BLE001
                failed.append(
                    {
                        "symbol": symbol,
                        "prediction_id": pred.prediction_id,
                        "reason": f"{type(exc).__name__}: {exc}"[:200],
                    }
                )
                continue
            if outcome.outcome_status.value == "MATURED":
                matured += 1

    return {
        "checked": len(pending),
        "matured": matured,
        "failed": failed,
        "instruments": len(grouped),
    }


def _side_from_direction(direction: int | None) -> str:
    if direction == 1:
        return "long"
    if direction == -1:
        return "short"
    return "flat"


def _stats(rows: list[dict]) -> dict[str, Any]:
    scored = [r for r in rows if r["correct"] is not None]
    if not scored:
        return {
            "scored": 0,
            "correct": 0,
            "wrong": 0,
            "accuracy_pct": None,
            "avg_return_pct": None,
            "avg_confidence_pct": None,
            "avg_confidence_when_correct_pct": None,
            "avg_confidence_when_wrong_pct": None,
            "brier_score": None,
        }
    correct_rows = [r for r in scored if r["correct"]]
    wrong_rows = [r for r in scored if not r["correct"]]
    returns = [r["return_pct"] for r in scored if r["return_pct"] is not None]
    confidences = [r["confidence_pct"] for r in scored]
    brier = sum(
        ((r["confidence_pct"] / 100.0) - (1.0 if r["correct"] else 0.0)) ** 2 for r in scored
    ) / len(scored)
    return {
        "scored": len(scored),
        "correct": len(correct_rows),
        "wrong": len(wrong_rows),
        "accuracy_pct": round(len(correct_rows) / len(scored) * 100.0, 2),
        "avg_return_pct": round(sum(returns) / len(returns), 4) if returns else None,
        "avg_confidence_pct": round(sum(confidences) / len(confidences), 2),
        "avg_confidence_when_correct_pct": (
            round(sum(r["confidence_pct"] for r in correct_rows) / len(correct_rows), 2)
            if correct_rows
            else None
        ),
        "avg_confidence_when_wrong_pct": (
            round(sum(r["confidence_pct"] for r in wrong_rows) / len(wrong_rows), 2)
            if wrong_rows
            else None
        ),
        "brier_score": round(brier, 4),
    }


def report(
    ledger_service: LedgerService,
    *,
    candle_getter: CandleGetter | None = None,
    limit: int = 200,
    resolve_pending: bool = True,
) -> dict[str, Any]:
    """Resolve pending predictions, then grade everything the ledger holds."""
    resolution = (
        resolve(ledger_service, candle_getter=candle_getter)
        if resolve_pending
        else {"checked": 0, "matured": 0, "failed": [], "instruments": 0}
    )
    predictions = _gradeable(ledger_service, limit)
    predictions = list(reversed(predictions))  # newest first

    rows: list[dict] = []
    for pred in predictions:
        outcome = ledger_service.store.get_outcome_by_prediction(pred.prediction_id)
        status = outcome.outcome_status.value if outcome else "UNRESOLVED"
        refs = outcome.source_candle_references if outcome else {}
        entry_close = refs.get("decision_close")
        exit_close = refs.get("target_close")
        return_pct = None
        if outcome is not None and outcome.realized_forward_return is not None:
            # Side-adjusted: what the predicted call would have earned.
            direction = pred.direction or 0
            return_pct = round(outcome.realized_forward_return * direction * 100.0, 4)
        correct: bool | None = None
        if status == "MATURED" and outcome is not None and outcome.actual_direction is not None:
            correct = pred.direction == outcome.actual_direction and pred.direction in (1, -1)
        rows.append(
            {
                "prediction_id": pred.prediction_id,
                "symbol": pred.instrument,
                "asset_class": pred.asset_class,
                "timeframe": pred.timeframe,
                "side": _side_from_direction(pred.direction),
                "confidence_pct": round((pred.predicted_confidence or 0.0) * 100.0, 2),
                "decided_at": pred.decision_candle_timestamp,
                "horizon_bars": pred.horizon_bars,
                "entry_close": entry_close,
                "exit_close": exit_close,
                "return_pct": return_pct,
                "status": status,
                "correct": correct,
                "data_source": pred.data_source,
                "reasons": (pred.metadata or {}).get("reasons", []),
            }
        )

    by_instrument: dict[str, list[dict]] = {}
    for row in rows:
        by_instrument.setdefault(row["symbol"], []).append(row)

    counts = {
        "predictions": len(rows),
        "matured": sum(1 for r in rows if r["status"] == "MATURED"),
        "pending": sum(1 for r in rows if r["status"] == "PENDING"),
        "insufficient_data": sum(1 for r in rows if r["status"] == "INSUFFICIENT_DATA"),
        "invalid": sum(1 for r in rows if r["status"] == "INVALID"),
        "unresolved": sum(1 for r in rows if r["status"] == "UNRESOLVED"),
    }

    return {
        "model_id": MODEL_ID,
        "generated_at": datetime.now(UTC).isoformat(),
        "resolution": resolution,
        "totals": counts,
        "accuracy": _stats(rows),
        "by_instrument": [
            {"symbol": symbol, **_stats(group)} for symbol, group in sorted(by_instrument.items())
        ],
        "rows": rows,
    }
