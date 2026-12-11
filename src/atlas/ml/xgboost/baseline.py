"""Reproducible XGBoost vs. strategy-family research comparison.

The shared data, feature, split and cost helpers live in
:mod:`atlas.ml.research` so that XGBoost and LightGBM are measured on exactly
the same candles, rows, evaluation window and transaction costs.

Fairness rules enforced here:

* one synthetic candle series, shared by every participant,
* one evaluation window, shared by every participant,
* point-in-time features only (bar ``i`` uses bars ``<= i``),
* labels use the *next* bar (``i + horizon``), never the decision bar,
* the final holdout rows are never used for training or model selection,
* one transaction cost applied identically to every participant,
* classification metrics and cost-aware research metrics are reported
  separately.

Nothing here claims that XGBoost outperforms the strategies. It only reports
measurements so a human can read them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from atlas.ml.research import (
    DEFAULT_TRANSACTION_COST_PCT,
    STRATEGY_FAMILIES,
    ResearchDataset,
    build_research_dataset,
    chronological_split,
    cost_aware_metrics,
    default_strategies,
    make_synthetic_candles,
    strategy_directions,
)
from atlas.ml.xgboost.config import XGBoostConfig

__all__ = [
    "DEFAULT_TRANSACTION_COST_PCT",
    "STRATEGY_FAMILIES",
    "ResearchDataset",
    "build_research_dataset",
    "chronological_split",
    "cost_aware_metrics",
    "default_strategies",
    "format_comparison",
    "make_synthetic_candles",
    "run_synthetic_comparison",
    "strategy_directions",
]


# ---------------------------------------------------------------------------
# Full comparison
# ---------------------------------------------------------------------------


def run_synthetic_comparison(
    *,
    n_bars: int = 400,
    seed: int = 42,
    horizon: int = 1,
    lookback: int = 5,
    transaction_cost_pct: float = DEFAULT_TRANSACTION_COST_PCT,
    config: XGBoostConfig | None = None,
    symbol: str = "SYNTH/USD",
    timeframe: str = "1d",
) -> dict[str, Any]:
    """Compare XGBoost against all six strategy families on one dataset.

    Returns a structured report with separate ``classification`` and
    ``cost_aware`` sections plus the shared evaluation assumptions.
    """
    from atlas.ml.xgboost.classifier import XGBoostDirectionClassifier
    from atlas.ml.xgboost.evaluation import compute_classification_metrics

    candles = make_synthetic_candles(n_bars, seed=seed, symbol=symbol, timeframe=timeframe)
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)

    train_end, val_end = chronological_split(len(dataset.X))
    X, y_direction, y_return = dataset.X, dataset.y_direction, dataset.y_return

    classifier = XGBoostDirectionClassifier()
    classifier.set_feature_names(list(dataset.feature_names))
    classifier.fit(
        X[:train_end],
        y_direction[:train_end],
        config or XGBoostConfig(random_state=seed),
        X_val=X[train_end:val_end],
        y_val=y_direction[train_end:val_end],
    )

    eval_indices = dataset.indices[val_end:]
    eval_returns = y_return[val_end:]
    eval_truth = y_direction[val_end:]

    xgb_directions = np.zeros(len(eval_indices), dtype=int)
    xgb_probabilities = np.zeros(len(eval_indices), dtype=float)
    for position in range(len(eval_indices)):
        prediction = classifier.predict(X[val_end + position : val_end + position + 1])
        if prediction is not None:
            xgb_directions[position] = int(prediction.direction)
            xgb_probabilities[position] = float(prediction.probability)

    classification = {
        "xgboost": compute_classification_metrics(eval_truth, xgb_directions),
        "n_evaluation_bars": float(len(eval_truth)),
        "mean_raw_probability": float(np.mean(xgb_probabilities))
        if len(xgb_probabilities)
        else 0.0,
        "probability_calibrated": 0.0,
    }

    cost_aware: dict[str, dict[str, float]] = {
        "xgboost": cost_aware_metrics(
            eval_returns,
            xgb_directions,
            transaction_cost_pct=transaction_cost_pct,
            horizon=horizon,
        )
    }
    for name, strategy in default_strategies().items():
        directions = strategy_directions(candles, strategy, eval_indices)
        cost_aware[name] = cost_aware_metrics(
            eval_returns,
            directions,
            transaction_cost_pct=transaction_cost_pct,
            horizon=horizon,
        )

    return {
        "instrument": symbol,
        "timeframe": timeframe,
        "assumptions": {
            "data_source": "deterministic synthetic",
            "seed": float(seed),
            "n_bars": float(n_bars),
            "feature_names": list(dataset.feature_names),
            "label_horizon_bars": float(horizon),
            "transaction_cost_pct": float(transaction_cost_pct),
            "train_rows": float(train_end),
            "validation_rows": float(val_end - train_end),
            "evaluation_rows": float(len(eval_indices)),
            "evaluation_start_candle": float(eval_indices[0]),
            "evaluation_end_candle": float(eval_indices[-1]),
            "holdout_used_for_selection": 0.0,
            "future_information_in_features": 0.0,
        },
        "classification": classification,
        "cost_aware": cost_aware,
    }


def format_comparison(report: dict[str, Any]) -> str:
    """Render a comparison report as human-readable text."""
    assumptions = report["assumptions"]
    lines: list[str] = []
    lines.append("SHARED EVALUATION ASSUMPTIONS")
    lines.append("-" * 60)
    lines.append(f"Instrument: {report['instrument']}  Timeframe: {report['timeframe']}")
    lines.append(f"Data source: {assumptions['data_source']} (seed={int(assumptions['seed'])})")
    lines.append(
        "Rows: "
        f"train={int(assumptions['train_rows'])} "
        f"validation={int(assumptions['validation_rows'])} "
        f"evaluation={int(assumptions['evaluation_rows'])}"
    )
    lines.append(
        "Evaluation candles: "
        f"{int(assumptions['evaluation_start_candle'])}.."
        f"{int(assumptions['evaluation_end_candle'])}"
    )
    lines.append(f"Label horizon: {int(assumptions['label_horizon_bars'])} bar(s)")
    lines.append(f"Transaction cost (all participants): {assumptions['transaction_cost_pct']:.4%}")
    lines.append(
        "Final holdout used for model selection: "
        f"{'yes' if assumptions['holdout_used_for_selection'] else 'no'}"
    )
    lines.append("")

    classification = report["classification"]
    lines.append("CLASSIFICATION METRICS (XGBoost)")
    lines.append("-" * 60)
    for key in ("accuracy", "balanced_accuracy", "precision", "recall", "f1"):
        if key in classification["xgboost"]:
            lines.append(f"{key}: {classification['xgboost'][key]:.4f}")
    lines.append(
        "Raw probabilities: uncalibrated (calibration deferred to M6.5)"
    )
    lines.append("")

    lines.append("COST-AWARE RESEARCH METRICS (identical cost and window)")
    lines.append("-" * 60)
    lines.append(
        f"{'participant':<18}{'signals':>8}{'dir.acc':>9}{'hit':>8}"
        f"{'mean net':>11}{'cum net':>11}"
    )
    for name, metrics in report["cost_aware"].items():
        lines.append(
            f"{name:<18}"
            f"{int(metrics['n_actionable_signals']):>8}"
            f"{metrics['directional_accuracy']:>9.3f}"
            f"{metrics['hit_rate']:>8.3f}"
            f"{metrics['mean_net_return']:>11.6f}"
            f"{metrics['cumulative_net_return']:>11.6f}"
        )
    lines.append("")
    lines.append(
        "These are measurements on one synthetic sample. They are not evidence "
        "that any participant outperforms another in live markets."
    )
    return "\n".join(lines)
