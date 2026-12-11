"""Reproducible LightGBM vs. XGBoost vs. strategy-family comparison.

All participants share the exact same synthetic candles, point-in-time
features, chronological split boundaries, evaluation window and transaction
cost model (see :mod:`atlas.ml.research`).

Scope rules enforced here:

* classification, regression and cost-aware results are reported in
  separate sections;
* regression predictions are never compared to direction classification
  targets as if they were the same thing;
* cost-aware metrics use classifier direction signals only;
* the final holdout is never used for training or model selection;
* no model is declared superior. Measurements are reported for a human to
  read, on one synthetic sample.

XGBoost is imported lazily and only for the comparison. The LightGBM model
family does not depend on XGBoost; if XGBoost is unavailable the report simply
omits it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from atlas.ml.lightgbm.classifier import LightGBMDirectionClassifier
from atlas.ml.lightgbm.config import LightGBMConfig
from atlas.ml.lightgbm.evaluation import (
    compute_classification_metrics,
    compute_regression_metrics,
)
from atlas.ml.lightgbm.regressor import LightGBMReturnRegressor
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
    "run_comparison",
    "strategy_directions",
]

#: Default LightGBM hyperparameters for the comparison harness. These are
#: family defaults, not tuned on the holdout.
_COMPARISON_ROUNDS = 60


def _train_lightgbm(
    dataset: ResearchDataset,
    train_end: int,
    val_end: int,
    *,
    seed: int,
    classifier_config: LightGBMConfig | None = None,
) -> tuple[LightGBMDirectionClassifier, LightGBMReturnRegressor]:
    X, y_direction, y_return = dataset.X, dataset.y_direction, dataset.y_return
    classifier = LightGBMDirectionClassifier()
    classifier.set_feature_names(list(dataset.feature_names))
    classifier.fit(
        X[:train_end],
        y_direction[:train_end],
        classifier_config
        or LightGBMConfig(
            n_estimators=_COMPARISON_ROUNDS,
            num_leaves=15,
            max_depth=4,
            learning_rate=0.1,
            random_state=seed,
        ),
        X_val=X[train_end:val_end],
        y_val=y_direction[train_end:val_end],
    )
    regressor = LightGBMReturnRegressor()
    regressor.set_feature_names(list(dataset.feature_names))
    regressor.fit(
        X[:train_end],
        y_return[:train_end],
        LightGBMConfig(
            n_estimators=_COMPARISON_ROUNDS,
            num_leaves=15,
            max_depth=4,
            learning_rate=0.1,
            objective="regression",
            random_state=seed,
        ),
        X_val=X[train_end:val_end],
        y_val=y_return[train_end:val_end],
    )
    return classifier, regressor


def _train_xgboost(
    dataset: ResearchDataset,
    train_end: int,
    val_end: int,
    *,
    seed: int,
) -> tuple[Any, Any] | None:
    """Train XGBoost competitors, or return None when it is unavailable."""
    try:
        from atlas.ml.xgboost.classifier import XGBoostDirectionClassifier
        from atlas.ml.xgboost.config import XGBoostConfig
        from atlas.ml.xgboost.regressor import XGBoostReturnRegressor
    except ImportError:  # pragma: no cover - xgboost is a hard test dependency
        return None

    X, y_direction, y_return = dataset.X, dataset.y_direction, dataset.y_return
    classifier = XGBoostDirectionClassifier()
    classifier.set_feature_names(list(dataset.feature_names))
    classifier.fit(
        X[:train_end],
        y_direction[:train_end],
        XGBoostConfig(
            n_estimators=_COMPARISON_ROUNDS,
            max_depth=4,
            learning_rate=0.1,
            random_state=seed,
        ),
        X_val=X[train_end:val_end],
        y_val=y_direction[train_end:val_end],
    )
    regressor = XGBoostReturnRegressor()
    regressor.set_feature_names(list(dataset.feature_names))
    regressor.fit(
        X[:train_end],
        y_return[:train_end],
        XGBoostConfig(
            n_estimators=_COMPARISON_ROUNDS,
            max_depth=4,
            learning_rate=0.1,
            random_state=seed,
        ),
        X_val=X[train_end:val_end],
        y_val=y_return[train_end:val_end],
    )
    return classifier, regressor


def _classifier_outputs(
    classifier: Any,
    X: np.ndarray,
    start: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect direction labels and aligned 3-column probabilities."""
    n = len(X) - start
    directions = np.zeros(n, dtype=int)
    probabilities = np.zeros((n, 3), dtype=float)
    for position in range(n):
        row = X[start + position : start + position + 1]
        prediction = classifier.predict(row)
        if prediction is not None:
            directions[position] = int(prediction.direction)
        proba = classifier.predict_proba(row)
        if proba is not None:
            probabilities[position] = np.asarray(proba, dtype=float)
    return directions, probabilities


def _regressor_outputs(regressor: Any, X: np.ndarray, start: int) -> np.ndarray:
    n = len(X) - start
    predictions = np.full(n, np.nan, dtype=float)
    for position in range(n):
        value = regressor.predict_return(X[start + position : start + position + 1])
        if value is not None:
            predictions[position] = float(value)
    return predictions


def run_comparison(
    *,
    n_bars: int = 400,
    seed: int = 42,
    horizon: int = 1,
    lookback: int = 5,
    transaction_cost_pct: float = DEFAULT_TRANSACTION_COST_PCT,
    config: LightGBMConfig | None = None,
    symbol: str = "SYNTH/USD",
    timeframe: str = "1d",
    include_xgboost: bool = True,
) -> dict[str, Any]:
    """Compare LightGBM, XGBoost and the six strategy families.

    Returns separate ``classification``, ``regression`` and ``cost_aware``
    sections plus the shared evaluation assumptions.
    """
    candles = make_synthetic_candles(n_bars, seed=seed, symbol=symbol, timeframe=timeframe)
    dataset = build_research_dataset(candles, lookback=lookback, horizon=horizon)

    train_end, val_end = chronological_split(len(dataset.X))
    X = dataset.X
    eval_indices = dataset.indices[val_end:]
    eval_returns = dataset.y_return[val_end:]
    eval_truth = dataset.y_direction[val_end:]

    lgb_classifier, lgb_regressor = _train_lightgbm(
        dataset, train_end, val_end, seed=seed, classifier_config=config
    )
    lgb_directions, lgb_probabilities = _classifier_outputs(lgb_classifier, X, val_end)

    classification: dict[str, Any] = {
        "lightgbm": compute_classification_metrics(
            eval_truth, lgb_directions, y_proba=lgb_probabilities
        ),
    }

    lgb_return_predictions = _regressor_outputs(lgb_regressor, X, val_end)
    lgb_mask = np.isfinite(lgb_return_predictions)
    regression: dict[str, Any] = {
        "lightgbm": compute_regression_metrics(
            eval_returns[lgb_mask], lgb_return_predictions[lgb_mask]
        ),
        "lightgbm_abstentions": float(np.count_nonzero(~lgb_mask)),
        "n_evaluation_bars": float(len(eval_returns)),
    }

    cost_aware: dict[str, dict[str, float]] = {
        "lightgbm": cost_aware_metrics(
            eval_returns,
            lgb_directions,
            transaction_cost_pct=transaction_cost_pct,
            horizon=horizon,
        )
    }

    xgboost_included = False
    if include_xgboost:
        models = _train_xgboost(dataset, train_end, val_end, seed=seed)
        if models is not None:
            xgb_classifier, xgb_regressor = models
            xgb_directions, xgb_probabilities = _classifier_outputs(
                xgb_classifier, X, val_end
            )
            classification["xgboost"] = compute_classification_metrics(
                eval_truth, xgb_directions, y_proba=xgb_probabilities
            )
            xgb_return_predictions = _regressor_outputs(xgb_regressor, X, val_end)
            xgb_mask = np.isfinite(xgb_return_predictions)
            regression["xgboost"] = compute_regression_metrics(
                eval_returns[xgb_mask], xgb_return_predictions[xgb_mask]
            )
            regression["xgboost_abstentions"] = float(
                np.count_nonzero(~xgb_mask)
            )
            cost_aware["xgboost"] = cost_aware_metrics(
                eval_returns,
                xgb_directions,
                transaction_cost_pct=transaction_cost_pct,
                horizon=horizon,
            )
            xgboost_included = True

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
            "xgboost_included": xgboost_included,
            "hyperparameters_tuned_on_holdout": 0.0,
            "note": "simplified synthetic data; every engine receives the same rows",
        },
        "classification": classification,
        "regression": regression,
        "cost_aware": cost_aware,
    }


def _format_block(
    title: str,
    metrics: dict[str, Any],
    keys: tuple[str, ...],
) -> list[str]:
    lines = [title, "-" * 60]
    for key in keys:
        value = metrics.get(key)
        if value is None:
            continue
        lines.append(f"  {key}: {value:.6f}")
    return lines


def format_comparison(report: dict[str, Any]) -> str:
    """Render a comparison report as human-readable text."""
    assumptions = report["assumptions"]
    lines: list[str] = []
    lines.append("SHARED EVALUATION ASSUMPTIONS")
    lines.append("-" * 60)
    lines.append(f"Instrument: {report['instrument']}  Timeframe: {report['timeframe']}")
    lines.append(
        f"Data source: {assumptions['data_source']} (seed={int(assumptions['seed'])})"
    )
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
    lines.append(
        f"Transaction cost (all participants): {assumptions['transaction_cost_pct']:.4%}"
    )
    lines.append(
        "Final holdout used for model selection: "
        f"{'yes' if assumptions['holdout_used_for_selection'] else 'no'}"
    )
    lines.append(
        f"XGBoost included: {'yes' if assumptions['xgboost_included'] else 'no'}"
    )
    lines.append("")

    lines.append("CLASSIFICATION METRICS (direction target)")
    for name in ("lightgbm", "xgboost"):
        if name in report["classification"]:
            lines.extend(
                _format_block(
                    f"{name}",
                    report["classification"][name],
                    (
                        "accuracy",
                        "balanced_accuracy",
                        "precision",
                        "recall",
                        "f1",
                        "log_loss",
                        "brier_score",
                    ),
                )
            )
    lines.append("  probabilities: raw and uncalibrated (calibration deferred to M6.5)")
    lines.append("")

    lines.append("REGRESSION METRICS (forward-return target; separate from classification)")
    for name in ("lightgbm", "xgboost"):
        if name in report["regression"]:
            lines.extend(
                _format_block(
                    f"{name}",
                    report["regression"][name],
                    ("mae", "rmse", "r_squared", "directional_accuracy"),
                )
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
        "that any participant outperforms another, and classification accuracy "
        "is not evidence of profitability."
    )
    return "\n".join(lines)
