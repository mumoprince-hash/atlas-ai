"""Standardised competition dataset construction.

Builds one deterministic feature/label dataset that every competitor receives
identically, preserving chronological boundaries, decision-bar indices and
outcome-bar indices. No future information leaks into earlier predictions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from atlas.ml.research import build_research_dataset, make_synthetic_candles


@dataclass(frozen=True)
class CompetitionDataset:
    """A single dataset used identically by all competitors.

    X is the feature matrix aligned to decision bars; y_direction and y_return
    are the labels. indices maps each row to its decision bar; outcome_indices
    maps each row to its outcome bar. All arrays share row order.
    """

    X: np.ndarray
    y_direction: np.ndarray
    y_return: np.ndarray
    indices: np.ndarray
    outcome_indices: np.ndarray
    feature_names: tuple[str, ...]
    instrument: str
    timeframe: str
    horizon_bars: int
    feature_set_version: str
    n_rows: int

    def split_rows(
        self,
        *,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        purge_bars: int = 0,
        embargo_bars: int = 0,
    ) -> dict:
        """Return chronological train/val/test row slices with purging.

        Returns a dict with train/val/test (start, end) row boundaries.
        The final test slice is held out until final evaluation.
        """
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 1e-9:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must sum to 1.0, got {total}"
            )
        n = self.n_rows
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        purge = max(0, purge_bars)
        embargo = max(0, embargo_bars)
        # Purge after train/val for label-horizon safety; embargo between train/val
        train_rows = (0, max(0, train_end - purge))
        val_start = max(train_rows[1], train_end + embargo)
        val_rows = (val_start, max(val_start, val_end - purge))
        test_start = max(val_rows[1], val_end + embargo)
        test_rows = (test_start, n)
        return {
            "train": train_rows,
            "validation": val_rows,
            "test": test_rows,
        }

    def train_val_test_split(
        self,
        *,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        purge_bars: int = 0,
        embargo_bars: int = 0,
    ) -> dict:
        """Split into chronological train/validation/test with row slices."""
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 1e-9:
            raise ValueError("ratios must sum to 1.0")
        return self.split_rows(
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            purge_bars=purge_bars,
            embargo_bars=embargo_bars,
        )


def build_competition_dataset(
    *,
    n_bars: int = 400,
    seed: int = 42,
    lookback: int = 5,
    horizon: int = 1,
    instrument: str = "TEST/USD",
    timeframe: str = "1d",
    feature_set_version: str = "6.1.0",
    neutral_band: float = 0.0,
) -> CompetitionDataset:
    """Build one deterministic, leak-free dataset shared by all competitors.

    For row k the decision bar is indices[k]; features use only closes up to
    and including bar indices[k]; the label uses bar indices[k] + horizon.
    outcome_indices[k] = indices[k] + horizon.
    """
    candles = make_synthetic_candles(
        n_bars, seed=seed, symbol=instrument, timeframe=timeframe
    )
    dataset = build_research_dataset(
        candles, lookback=lookback, horizon=horizon, neutral_band=neutral_band
    )
    n_rows = len(dataset.X)
    outcome_indices = dataset.indices + horizon
    return CompetitionDataset(
        X=dataset.X,
        y_direction=dataset.y_direction,
        y_return=dataset.y_return,
        indices=dataset.indices,
        outcome_indices=outcome_indices,
        feature_names=tuple(dataset.feature_names),
        instrument=instrument,
        timeframe=timeframe,
        horizon_bars=horizon,
        feature_set_version=feature_set_version,
        n_rows=n_rows,
    )


def rows_for_window(
    dataset: CompetitionDataset,
    start_row: int,
    end_row: int,
) -> dict:
    """Return the aligned arrays for a row window [start_row, end_row)."""
    if start_row < 0 or end_row > dataset.n_rows or start_row >= end_row:
        raise ValueError(
            f"Invalid window [{start_row}, {end_row}) for {dataset.n_rows} rows"
        )
    return {
        "X": dataset.X[start_row:end_row],
        "y_direction": dataset.y_direction[start_row:end_row],
        "y_return": dataset.y_return[start_row:end_row],
        "decision_bars": dataset.indices[start_row:end_row],
        "outcome_bars": dataset.outcome_indices[start_row:end_row],
        "n_rows": end_row - start_row,
    }


def make_synthetic_candles_for_competition(
    *,
    n_bars: int = 400,
    seed: int = 42,
    instrument: str = "TEST/USD",
    timeframe: str = "1d",
) -> Any:
    """Build deterministic synthetic candles for a competition run."""
    from atlas.ml.research import make_synthetic_candles

    return make_synthetic_candles(
        n_bars, seed=seed, symbol=instrument, timeframe=timeframe
    )
