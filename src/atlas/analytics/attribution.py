"""Cross-cutting attribution for ATLAS paper trading.

Connects strategy, model and market-regime performance information by
reusing existing evaluation components:

- StrategyIntelligenceManager (strategy attribution)
- LedgerService.report() (model/instrument prediction counts)
- calibration evaluator (Brier score, log loss, directional accuracy)
- OrchestrationStore (regime data from cycles)

All functions are read-only consumers.  No model promotion, no order
submission, no risk-limit modification.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True)
class ModelAttribution:
    """Attribution of performance to a single model within an instrument/regime."""

    model_id: str
    instrument: str
    regime: str
    prediction_count: int
    directional_accuracy: float | None
    brier_score: float | None
    log_loss: float | None
    pnl_contribution: float


@dataclass(frozen=True)
class RegimeAttribution:
    """Attribution of performance within a market regime."""

    regime: str
    period_start: str
    period_end: str
    prediction_count: int
    directional_accuracy: float | None
    expectancy: float
    strategy_contributions: dict[str, float]


@dataclass(frozen=True)
class CrossCuttingAttribution:
    """Cross-cutting view: strategy × instrument × regime."""

    strategy_name: str
    instrument: str
    regime: str
    prediction_count: int
    outcome_count: int
    directional_accuracy: float | None
    expectancy: float
    pnl_contribution: float
    weight_contribution: float


@dataclass(frozen=True)
class CrossCuttingAttributionReport:
    """Cross-cutting attribution report for a validation session."""

    session_id: str
    model_attributions: tuple[ModelAttribution, ...]
    regime_attributions: tuple[RegimeAttribution, ...]
    strategy_attributions: tuple[CrossCuttingAttribution, ...]
    timestamp: str


def _directional_accuracy(
    predictions: list[Any],
    outcomes: list[Any],
) -> float | None:
    """Directional accuracy = fraction where sign(prediction) == sign(outcome).

    Requires at least 10 matched prediction/outcome pairs for statistical
    sufficiency.  Returns None when insufficient data.
    """
    if len(predictions) < 10:
        return None
    correct = 0
    total = 0
    for pred, out in zip(predictions, outcomes, strict=True):
        pred_dir = getattr(pred, "direction", 0)
        out_dir = getattr(out, "actual_direction", 0)
        if pred_dir is None or out_dir is None:
            continue
        if (pred_dir > 0 and out_dir > 0) or (pred_dir < 0 and out_dir < 0) or (
            pred_dir == 0 and out_dir == 0
        ):
            correct += 1
        total += 1
    if total == 0:
        return None
    return correct / total


def attribute_by_model(
    ledger_report: dict[str, Any],
    execution_records: list[Any],
) -> tuple[ModelAttribution, ...]:
    """Attribute performance to individual models.

    Uses LedgerService.report() by_model data (prediction counts,
    directional accuracy) and execution records for P&L contribution.
    """
    by_model = ledger_report.get("by_model", {})
    attributions: list[ModelAttribution] = []

    for model_id, info in by_model.items():
        pred_count = info.get("count", 0)
        directional_acc = info.get("directional_correct")
        directional_total = info.get("directional_scored")
        if directional_acc is not None and directional_total and directional_total >= 10:
            da = directional_acc / directional_total
        else:
            da = None

        # P&L contribution from execution records linked to this model
        pnl_contribution = 0.0
        for exec_rec in execution_records:
            if exec_rec.prediction_id and str(exec_rec.prediction_id).startswith(
                model_id
            ):
                # Use realized P&L from execution metadata if available
                pnl_contribution += float(
                    (exec_rec.metadata or {}).get("realized_pnl", 0)
                )

        attributions.append(
            ModelAttribution(
                model_id=model_id,
                instrument="",  # Not available from by_model aggregation
                regime="",
                prediction_count=pred_count,
                directional_accuracy=da,
                brier_score=None,  # Not available from report summary
                log_loss=None,  # Not available from report summary
                pnl_contribution=pnl_contribution,
            )
        )

    return tuple(attributions)


def attribute_by_regime(
    regime_data: list[dict[str, Any]],
    execution_records: list[Any],
) -> tuple[RegimeAttribution, ...]:
    """Attribute performance within observed market regimes.

    Regime data comes from OrchestrationStore cycle records which include
    regime information in metadata.
    """
    attributions: list[RegimeAttribution] = []

    for regime_info in regime_data:
        regime = regime_info.get("regime", "unknown")
        pred_count = regime_info.get("prediction_count", 0)
        period_start = regime_info.get("period_start", "")
        period_end = regime_info.get("period_end", "")

        # Directional accuracy from regime data
        da = regime_info.get("directional_accuracy")
        if da is not None and pred_count < 10:
            da = None  # Insufficient samples

        # Expectancy from regime data
        expectancy = regime_info.get("expectancy", 0.0)

        # Strategy contributions within this regime
        strategy_contributions: dict[str, float] = {}
        for contrib in regime_info.get("strategy_contributions", {}).items():
            strategy_contributions[str(contrib[0])] = float(contrib[1])

        attributions.append(
            RegimeAttribution(
                regime=regime,
                period_start=period_start,
                period_end=period_end,
                prediction_count=pred_count,
                directional_accuracy=da,
                expectancy=expectancy,
                strategy_contributions=strategy_contributions,
            )
        )

    return tuple(attributions)


def attribute_by_strategy(
    strategy_summaries: dict[tuple[str, str, str, str], Any],
) -> tuple[CrossCuttingAttribution, ...]:
    """Attribute performance to strategies using StrategyIntelligenceManager
    summaries.

    Each summary key is (strategy_name, instrument, timeframe, regime).
    """
    attributions: list[CrossCuttingAttribution] = []

    for (strategy_name, instrument, timeframe, regime), summary in (
        strategy_summaries.items()
    ):
        pred_count = summary.n_predictions
        outcome_count = summary.n_profit + summary.n_loss

        # Directional accuracy: win_rate if sufficient samples
        da = None
        if pred_count >= 10 and summary.win_rate is not None:
            da = summary.win_rate

        expectancy = summary.expectancy if hasattr(summary, "expectancy") else 0.0
        pnl_contribution = expectancy * pred_count if pred_count > 0 else 0.0
        weight_contribution = (
            summary.mean_confidence if hasattr(summary, "mean_confidence") else 0.0
        )

        attributions.append(
            CrossCuttingAttribution(
                strategy_name=strategy_name,
                instrument=instrument,
                regime=regime,
                prediction_count=pred_count,
                outcome_count=outcome_count,
                directional_accuracy=da,
                expectancy=expectancy,
                pnl_contribution=pnl_contribution,
                weight_contribution=weight_contribution,
            )
        )

    return tuple(attributions)


def generate_attribution_report(
    *,
    session_id: str,
    model_attributions: tuple[ModelAttribution, ...],
    regime_attributions: tuple[RegimeAttribution, ...],
    strategy_attributions: tuple[CrossCuttingAttribution, ...],
    timestamp: str | None = None,
) -> CrossCuttingAttributionReport:
    """Generate a cross-cutting attribution report."""
    if timestamp is None:
        timestamp = datetime.now(UTC).isoformat()

    return CrossCuttingAttributionReport(
        session_id=session_id,
        model_attributions=model_attributions,
        regime_attributions=regime_attributions,
        strategy_attributions=strategy_attributions,
        timestamp=timestamp,
    )
