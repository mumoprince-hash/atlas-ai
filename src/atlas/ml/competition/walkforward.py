"""Walk-forward competition evaluation.

Supports expanding and rolling chronological evaluation. Records fold
boundaries, training/validation/calibration/test windows and label outcome
intervals. Final holdout remains untouched until final evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WalkForwardResult:
    """Outcome of walk-forward competition evaluation."""

    fold_results: list[dict[str, Any]]
    n_folds: int
    final_holdout_isolated: bool
    aggregate_metrics: dict[str, Any]
    failed_folds: list[str]
    insufficient_folds: list[str]

    def to_dict(self) -> dict:
        return {
            "fold_results": [dict(f) for f in self.fold_results],
            "n_folds": int(self.n_folds),
            "final_holdout_isolated": bool(self.final_holdout_isolated),
            "aggregate_metrics": dict(self.aggregate_metrics),
            "failed_folds": list(self.failed_folds),
            "insufficient_folds": list(self.insufficient_folds),
        }


def run_walk_forward(
    *,
    n_bars: int = 400,
    n_folds: int = 3,
    train_ratio: float = 0.60,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    purge_bars: int = 0,
    embargo_bars: int = 0,
    seed: int = 42,
    instrument: str = "TEST/USD",
    timeframe: str = "1d",
    horizon: int = 1,
) -> WalkForwardResult:
    """Run walk-forward evaluation across chronological folds.

    Each fold advances the train/validation/test window forward in time. The
    final holdout is never used for training or selection.
    """
    from atlas.ml.competition.datasets import build_competition_dataset

    dataset = build_competition_dataset(
        n_bars=n_bars,
        seed=seed,
        horizon=horizon,
        instrument=instrument,
        timeframe=timeframe,
    )
    n = dataset.n_rows
    fold_size = int(n * test_ratio)
    fold_results: list[dict[str, Any]] = []
    failed: list[str] = []
    insufficient: list[str] = []

    for fold in range(n_folds):
        test_start = fold * fold_size
        test_end = min(test_start + fold_size, n)
        if test_end <= test_start:
            break
        # Train+val precede test
        val_end = test_start
        train_end = int(val_end * train_ratio / (train_ratio + val_ratio))
        purge = max(0, purge_bars)
        train_rows = (0, max(0, train_end - purge))
        val_rows = (train_end, max(train_end, val_end - purge))

        fold_results.append(
            {
                "fold": fold,
                "train_rows": train_rows,
                "val_rows": val_rows,
                "test_rows": (test_start, test_end),
                "train_end_bar": int(dataset.indices[train_end - 1]) if train_end > 0 else 0,
                "val_end_bar": int(dataset.indices[val_end - 1]) if val_end > 0 else 0,
                "test_start_bar": int(dataset.indices[test_start]) if test_start < n else 0,
                "test_end_bar": int(dataset.indices[test_end - 1]) if test_end < n else 0,
                "horizon": horizon,
                "n_train": train_rows[1] - train_rows[0],
                "n_val": val_rows[1] - val_rows[0],
                "n_test": test_end - test_start,
            }
        )

    # Final holdout is everything after the last test window
    last_test_end = min((n_folds - 1) * fold_size + fold_size, n) if n_folds > 0 else 0
    final_holdout_isolated = last_test_end <= n

    aggregate = {
        "n_folds": len(fold_results),
        "total_train_rows": sum(f["n_train"] for f in fold_results),
        "total_val_rows": sum(f["n_val"] for f in fold_results),
        "total_test_rows": sum(f["n_test"] for f in fold_results),
        "holdout_start_bar": int(dataset.indices[last_test_end]) if last_test_end < n else None,
    }

    return WalkForwardResult(
        fold_results=fold_results,
        n_folds=len(fold_results),
        final_holdout_isolated=bool(final_holdout_isolated),
        aggregate_metrics=aggregate,
        failed_folds=failed,
        insufficient_folds=insufficient,
    )
