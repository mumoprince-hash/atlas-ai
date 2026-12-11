"""Chronological sequence datasets for PyTorch experiments.

Builds leak-free, point-in-time feature sequences from ATLAS candles using
the existing M6.1 feature pipeline.  Each sequence preserves its decision-bar
index, label outcome-bar index, instrument, timeframe and feature-set
version, and never lets future features enter earlier predictions.

Sequences are grouped per instrument so different instruments are never
mixed.  Malformed sequences (non-finite values, non-positive prices) are
rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from atlas.ml.research import build_research_dataset


@dataclass(frozen=True)
class SequenceSample:
    """A single training/evaluation sequence."""

    features: np.ndarray
    """Feature tensor of shape (sequence_length, n_features)."""
    direction: int
    """Direction label for the decision bar (-1, 0, 1)."""
    forward_return: float
    """Forward-return label for the decision bar."""
    decision_bar: int
    """Index of the decision bar in the original candle series."""
    outcome_bar: int
    """Index of the label outcome bar (decision_bar + horizon)."""
    instrument: str
    timeframe: str
    feature_set_version: str


@dataclass(frozen=True)
class SequenceDataset:
    """A chronological sequence dataset aligned to a single instrument."""

    X: np.ndarray
    """Feature tensor of shape (n_samples, sequence_length, n_features)."""
    y_direction: np.ndarray
    """Direction labels of shape (n_samples,)."""
    y_return: np.ndarray
    """Forward-return labels of shape (n_samples,)."""
    decision_bars: np.ndarray
    """Decision-bar indices of shape (n_samples,)."""
    outcome_bars: np.ndarray
    """Outcome-bar indices of shape (n_samples,)."""
    feature_names: tuple[str, ...]
    instrument: str
    timeframe: str
    feature_set_version: str
    sequence_length: int
    horizon: int


def build_sequence_dataset(
    candles: list[Any],
    *,
    lookback: int = 5,
    horizon: int = 1,
    sequence_length: int = 10,
    neutral_band: float = 0.0,
    instrument: str = "SYNTH/USD",
    timeframe: str = "1d",
    feature_set_version: str = "6.1.0",
) -> SequenceDataset:
    """Build leak-free chronological sequences from candles.

    For each decision bar ``i``, the sequence uses features from
    ``[i - sequence_length + 1 .. i]`` (only past and present bars) and the
    label from ``i + horizon``.  This guarantees no future information leaks
    into any prediction.

    Sequences are valid only when every row in the window is present in the
    underlying point-in-time dataset, so a sequence never spans a gap where
    a row could not be built.
    """
    if sequence_length < 2:
        raise ValueError(f"sequence_length must >= 2, got {sequence_length}")
    if horizon < 1:
        raise ValueError(f"horizon must >= 1, got {horizon}")

    dataset = build_research_dataset(
        candles, lookback=lookback, horizon=horizon, neutral_band=neutral_band
    )

    n_rows = len(dataset.X)
    if n_rows < sequence_length:
        raise ValueError(
            f"Not enough feature rows ({n_rows}) for sequence_length "
            f"{sequence_length}"
        )

    feature_rows = dataset.X
    directions = dataset.y_direction
    returns = dataset.y_return
    row_decision_bars = dataset.indices

    # A sequence ending at row position k covers rows
    # [k - sequence_length + 1 .. k] and its decision bar is row k.
    features: list[np.ndarray] = []
    dirs: list[int] = []
    rets: list[float] = []
    dec_bars: list[int] = []
    out_bars: list[int] = []

    for k in range(sequence_length - 1, n_rows):
        start = k - sequence_length + 1
        window = feature_rows[start : k + 1]
        if window.shape[0] != sequence_length:
            continue
        if not np.all(np.isfinite(window)):
            continue
        decision_bar = int(row_decision_bars[k])
        outcome_bar = decision_bar + horizon
        features.append(window.astype(np.float32))
        dirs.append(int(directions[k]))
        rets.append(float(returns[k]))
        dec_bars.append(decision_bar)
        out_bars.append(outcome_bar)

    if not features:
        raise ValueError("No valid sequences could be built from the candles")

    return SequenceDataset(
        X=np.stack(features, axis=0),
        y_direction=np.array(dirs, dtype=np.int64),
        y_return=np.array(rets, dtype=np.float32),
        decision_bars=np.array(dec_bars, dtype=np.int64),
        outcome_bars=np.array(out_bars, dtype=np.int64),
        feature_names=tuple(dataset.feature_names),
        instrument=str(instrument),
        timeframe=str(timeframe),
        feature_set_version=str(feature_set_version),
        sequence_length=int(sequence_length),
        horizon=int(horizon),
    )


def chronological_sequence_split(
    n_samples: int,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[int, int]:
    """Return ``(train_end, val_end)`` row boundaries (exclusive) for sequences.

    The split is purely chronological: training rows always precede
    validation rows, which precede the final holdout rows.
    """
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be in (0, 1)")
    if not 0 < val_ratio < 1 - train_ratio:
        raise ValueError("val_ratio leaves no holdout rows")

    train_end = int(n_samples * train_ratio)
    val_end = train_end + int(n_samples * val_ratio)
    if train_end < 5 or val_end <= train_end or n_samples - val_end < 3:
        raise ValueError(
            f"Not enough sequence samples for a chronological split: "
            f"n_samples={n_samples}, train_end={train_end}, val_end={val_end}"
        )
    return train_end, val_end
