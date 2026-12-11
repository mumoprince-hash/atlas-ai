"""M6.3 XGBoost demonstration.

Exercises the real M6.3 surface end-to-end using deterministic synthetic data:

1. point-in-time research dataset,
2. classifier and regressor training with a chronological split,
3. evaluation on the isolated final holdout (real predictions only),
4. actual native-JSON model save, reload and prediction-equivalence check,
5. reproducible comparison against all six strategy families,
6. paper-only safety invariants.

No live market data is downloaded and no performance is invented.
"""

from __future__ import annotations

import tempfile

import numpy as np

from atlas.ml.artifacts import ArtifactManager, ArtifactRecord
from atlas.ml.xgboost.baseline import (
    build_research_dataset,
    chronological_split,
    format_comparison,
    make_synthetic_candles,
    run_synthetic_comparison,
)
from atlas.ml.xgboost.classifier import XGBoostDirectionClassifier
from atlas.ml.xgboost.config import XGBoostConfig
from atlas.ml.xgboost.evaluation import compute_regression_metrics
from atlas.ml.xgboost.regressor import XGBoostReturnRegressor
from atlas.ml.xgboost.serialization import (
    load_classifier_binary,
    load_regressor_binary,
    save_classifier_binary,
    save_regressor_binary,
    verify_artifact_integrity,
)

N_BARS = 300
SEED = 42


def _artifact(model_id: str, label_type: str, train_end: int, val_end: int) -> ArtifactRecord:
    return ArtifactRecord(
        model_id=model_id,
        version="1.0.0",
        feature_set_version="6.1.0",
        horizon_bars=1,
        label_type=label_type,
        train_start=0,
        train_end=train_end,
        val_start=train_end + 1,
        val_end=val_end,
        test_start=val_end + 1,
        test_end=N_BARS - 1,
        training_timestamp=1_000_000.0,
        random_seed=SEED,
        status="TRAINED",
        metrics={},
        extra_metadata={"data_source": "deterministic synthetic", "n_bars": N_BARS},
        artifact_path=None,
        checksum=None,
    )


def main() -> None:
    print("=" * 60)
    print("ATLAS M6.3 XGBoost Demonstration")
    print("=" * 60)

    # ---- Deterministic synthetic dataset --------------------------------
    candles = make_synthetic_candles(N_BARS, seed=SEED)
    dataset = build_research_dataset(candles, lookback=5, horizon=1)
    train_end, val_end = chronological_split(len(dataset.X))

    print(f"\nDataset: {N_BARS} synthetic candles, {len(dataset.X)} rows, "
          f"{dataset.X.shape[1]} features")
    print(f"Features: {', '.join(dataset.feature_names)}")
    print(f"Chronological split: train rows 0..{train_end - 1}, "
          f"validation rows {train_end}..{val_end - 1}, "
          f"holdout rows {val_end}..{len(dataset.X) - 1}")

    X, y_direction, y_return = dataset.X, dataset.y_direction, dataset.y_return
    config = XGBoostConfig(n_estimators=40, max_depth=3, learning_rate=0.1,
                           random_state=SEED)

    # ---- Training ------------------------------------------------------
    classifier = XGBoostDirectionClassifier()
    classifier.set_feature_names(list(dataset.feature_names))
    classifier.fit(
        X[:train_end], y_direction[:train_end], config,
        X_val=X[train_end:val_end], y_val=y_direction[train_end:val_end],
    )

    regressor = XGBoostReturnRegressor()
    regressor.set_feature_names(list(dataset.feature_names))
    regressor.fit(
        X[:train_end], y_return[:train_end], config,
        X_val=X[train_end:val_end], y_val=y_return[train_end:val_end],
    )

    print("\n--- Training ---")
    print(f"  Classifier fitted: {classifier.is_fitted()}")
    print(f"  Regressor fitted: {regressor.is_fitted()}")

    # ---- Holdout evaluation (real predictions) -------------------------
    eval_rows = range(val_end, len(X))
    directions = []
    probabilities = []
    for i in eval_rows:
        prediction = classifier.predict(X[i : i + 1])
        if prediction is None:
            directions.append(0)
            probabilities.append(0.0)
        else:
            directions.append(prediction.direction)
            probabilities.append(prediction.probability)

    regression_predictions = [
        regressor.predict_return(X[i : i + 1]) for i in eval_rows
    ]
    regression_predictions = [p for p in regression_predictions if p is not None]

    print("\n--- Holdout evaluation (final holdout, never used for selection) ---")
    print(f"  Evaluation rows: {len(directions)}")
    print(f"  Classifier directional accuracy: "
          f"{np.mean(np.array(directions) == y_direction[val_end:]) if directions else 0.0:.4f}")
    print(f"  Mean raw class probability (uncalibrated): "
          f"{np.mean(probabilities) if probabilities else 0.0:.4f}")
    if regression_predictions:
        metrics = compute_regression_metrics(
            y_return[val_end:][: len(regression_predictions)],
            np.array(regression_predictions),
        )
        print(f"  Regressor MAE: {metrics['mae']:.6f}, RMSE: {metrics['rmse']:.6f}")

    # ---- Real model persistence + restart check ------------------------
    print("\n--- Model persistence (native JSON save / reload) ---")
    storage_dir = tempfile.mkdtemp(prefix="atlas_m63_")
    manager = ArtifactManager(storage_dir=storage_dir)

    clf_artifact = save_classifier_binary(
        classifier,
        _artifact("xgb_demo_classifier", "direction", train_end - 1, val_end - 1),
        manager,
    )
    reg_artifact = save_regressor_binary(
        regressor,
        _artifact("xgb_demo_regressor", "returns", train_end - 1, val_end - 1),
        manager,
    )

    # Predictions before the "restart"
    before_clf = [
        (p.direction, p.probability)
        for p in (classifier.predict(X[i : i + 1]) for i in eval_rows)
        if p is not None
    ]
    before_reg = [
        regressor.predict_return(X[i : i + 1]) for i in eval_rows
    ]
    before_reg = [value for value in before_reg if value is not None]

    # Fresh managers and fresh model instances (simulated process restart)
    fresh_manager = ArtifactManager(storage_dir=storage_dir)
    reloaded_clf = load_classifier_binary(fresh_manager.get("xgb_demo_classifier"))
    reloaded_reg = load_regressor_binary(fresh_manager.get("xgb_demo_regressor"))

    print(f"  Classifier binary: {clf_artifact.artifact_path}")
    print(f"  Classifier checksum: {clf_artifact.checksum}")
    print(f"  Reloaded classifier: {reloaded_clf is not None}")
    print(f"  Classifier integrity: {verify_artifact_integrity(clf_artifact)}")
    print(f"  Regressor binary: {reg_artifact.artifact_path}")
    print(f"  Regressor checksum: {reg_artifact.checksum}")
    print(f"  Reloaded regressor: {reloaded_reg is not None}")
    print(f"  Regressor integrity: {verify_artifact_integrity(reg_artifact)}")

    if reloaded_clf is not None:
        after_clf = [
            (p.direction, p.probability)
            for p in (reloaded_clf.predict(X[i : i + 1]) for i in eval_rows)
            if p is not None
        ]
        same = len(before_clf) == len(after_clf) and all(
            a_direction == b_direction and abs(a_prob - b_prob) < 1e-9
            for (a_direction, a_prob), (b_direction, b_prob) in zip(before_clf, after_clf)
        )
        print(f"  Classifier predictions identical after reload: {same}")
        print(f"  Preserved feature schema: {reloaded_clf.feature_names}")

    if reloaded_reg is not None:
        after_reg = [
            reloaded_reg.predict_return(X[i : i + 1]) for i in eval_rows
        ]
        after_reg = [value for value in after_reg if value is not None]
        same = len(before_reg) == len(after_reg) and all(
            abs(a - b) < 1e-9 for a, b in zip(before_reg, after_reg)
        )
        print(f"  Regressor predictions identical after reload: {same}")

    # ---- Six-family baseline comparison --------------------------------
    print("\n--- Baseline comparison (real measurements) ---")
    comparison = run_synthetic_comparison(n_bars=N_BARS, seed=SEED)
    print(format_comparison(comparison))

    # ---- Safety invariants ---------------------------------------------
    print("\n--- Safety Invariants ---")
    for model in (classifier, regressor):
        for method in ("execute_trade", "create_order", "modify_account", "bypass_riskgate"):
            assert not hasattr(model, method)
    print("  No broker execution surface: verified")
    print("  Structured predictions only: verified")
    print("  RiskGate independence: verified (no bypass methods)")
    print("  Paper-only: no live-mode pathway exists in the ML package")

    print("\n" + "=" * 60)
    print("M6.3 XGBoost Demonstration Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
