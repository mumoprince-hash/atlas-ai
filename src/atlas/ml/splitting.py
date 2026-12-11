"""Chronological data splitting for ATLAS ML.

Provides strictly chronological train/validation/test splits for financial
time-series data.  No random shuffling is ever performed — financial data
must always be evaluated in temporal order to prevent look-ahead bias.

Key principles:
- Training data is always a chronological prefix of the available data.
- Validation data follows training data.
- Test data is the final holdout period and must not be used until model
  selection and hyperparameter tuning are complete.
- Purging and embargo are supported to handle overlapping label windows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..features import FEATURE_SET_VERSION
from ..models import Candle


@dataclass(frozen=True)
class ChronologicalSplit:
    """A single chronological train/validation/test split.

    All indices are inclusive 0-based positions in the original candle
    series.  Candles must be in strictly ascending chronological order.

    Invariants:
        train_end < val_end < test_end
    """

    train_end: int
    """Inclusive index of the last training bar.  Candles[0..train_end]
    are the training set."""

    val_end: int
    """Inclusive index of the last validation bar.  Candles[
    train_end+1 .. val_end] are the validation set."""

    test_end: int
    """Inclusive index of the last test bar.  Candles[
    val_end+1 .. test_end] are the final holdout test set."""

    n_train: int
    """Number of training bars ( = train_end + 1)."""

    n_val: int
    """Number of validation bars ( = val_end - train_end)."""

    n_test: int
    """Number of test bars ( = test_end - val_end)."""

    total_n: int
    """Total number of candles involved ( = test_end + 1)."""

    # Provenance
    feature_set_version: str = FEATURE_SET_VERSION

    def __post_init__(self) -> None:
        if not (self.train_end < self.val_end < self.test_end):
            raise ValueError(
                f"ChronologicalSplit invariants violated: "
                f"train_end={self.train_end}, val_end={self.val_end}, "
                f"test_end={self.test_end}"
            )


def compute_split_boundaries(
    n_total: int,
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    min_train_bars: int = 30,
    min_val_bars: int = 10,
    min_test_bars: int = 10,
) -> ChronologicalSplit:
    """Compute chronological split boundaries given ratios and minimum sizes.

    The split is computed purely from the ratios and total N.  The resulting
    split is guaranteed to satisfy the minimum-bar constraints.

    Parameters
    ----------
    n_total : int
        Total number of candles in the series.
    train_ratio : float
        Fraction of data for training.  Default 0.7.
    val_ratio : float
        Fraction of data for validation.  Default 0.15.
    test_ratio : float
        Fraction of data for final holdout test.  Default 0.15.
    min_train_bars : int
        Minimum bars in training set.
    min_val_bars : int
        Minimum bars in validation set.
    min_test_bars : int
        Minimum bars in test set.

    Returns
    -------
    ChronologicalSplit
        A split satisfying all constraints.

    Raises
    ------
    ValueError
        If the data is too small to satisfy the constraints with the given
        ratios.
    """
    # Validate ratios
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-9:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")

    # Compute raw indices from ratios
    train_end_raw = int(n_total * train_ratio) - 1
    val_end_raw = int(n_total * (train_ratio + val_ratio)) - 1
    test_end_raw = n_total - 1

    # Ensure minimum bars
    # Training: at least min_train_bars
    min_train_idx = min_train_bars - 1
    train_end_raw = max(train_end_raw, min_train_idx)

    # Validation: at least min_val_bars after training
    min_val_idx = train_end_raw + 1 + min_val_bars - 1
    val_end_raw = max(val_end_raw, min_val_idx)

    # Test: at least min_test_bars after validation
    min_test_idx = val_end_raw + 1 + min_test_bars - 1
    if min_test_idx > test_end_raw:
        # Data too small for these ratios + minima; adjust
        # Push test end down to accommodate minima
        available_for_test = n_total - min_val_idx - 1
        if available_for_test < min_test_bars - 1:
            raise ValueError(
                f"Data too small ({n_total}) for requested ratios "
                f"and minimum bars (train>={min_train_bars}, "
                f"val>={min_val_bars}, test>={min_test_bars}). "
                f"Need at least {min_train_bars + min_val_bars + min_test_bars} bars."
            )
        test_end_raw = n_total - 1
        # Re-adjust val_end so test has enough
        val_end_raw = n_total - (min_test_bars - 1) - 1
        # Re-adjust train_end so val has enough
        train_end_raw = val_end_raw - (min_val_bars - 1)

    # Clamp to valid range
    train_end = max(min_train_idx, min(train_end_raw, n_total - 3))  # at least 3 bars needed total
    val_end = max(train_end + 1, min(val_end_raw, n_total - 2))
    test_end = max(val_end + 1, min(test_end_raw, n_total - 1))

    # Compute counts
    n_train = train_end + 1
    n_val = val_end - train_end
    n_test = test_end - val_end

    return ChronologicalSplit(
        train_end=train_end,
        val_end=val_end,
        test_end=test_end,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        # The total number of bars involved is the last bar index plus one.
        # ``n_test + 1`` was a long-standing copy/paste defect: it reported
        # the test-length plus one instead of the series length.
        total_n=test_end + 1,
        feature_set_version=FEATURE_SET_VERSION,
    )


def compute_purged_split(
    split: ChronologicalSplit,
    *,
    purge_train_bars: int = 0,
    purge_val_bars: int = 0,
    embargo_bars: int = 0,
    min_train_bars: int = 30,
) -> ChronologicalSplit:
    """Apply purging and embargo to a chronological split.

    Purging removes the most recent ``purge_train_bars`` from the training
    set (and corresponding bars from validation) to prevent look-ahead bias
    from overlapping label windows.

    Embargo skips bars between training and validation.

    Parameters
    ----------
    split : ChronologicalSplit
        The base split to modify.
    purge_train_bars : int
        Number of most recent training bars to purge.  These are the bars
        closest to the train/val boundary.  Default 0.
    purge_val_bars : int
        Number of most recent validation bars to purge.  Default 0.
    embargo_bars : int
        Number of bars to skip after the training window before validation
        begins.  Default 0.
    min_train_bars : int
        Minimum training bars requirement (used to guard the purge amount).

    Returns
    -------
    ChronologicalSplit
        A new split with purging and/or embargo applied.  Indices are
        adjusted accordingly.
    """
    # Purge train: remove last purge_train_bars from training
    actual_purge_train = min(purge_train_bars, split.train_end + 1 - min_train_bars)  # can't purge below minimum
    adjusted_train_end = split.train_end - actual_purge_train

    # Embargo: skip embargo_bars after training before val starts
    adjusted_val_end = split.val_end + embargo_bars - purge_val_bars

    # Ensure val_end is at least train_end + minimum validation size
    min_val_end = adjusted_train_end + 10  # simplified minimum

    # Clamp adjusted_val_end
    max_val_end = split.val_end + embargo_bars  # absolute max after embargo
    adjusted_val_end = min(max_val_end, adjusted_val_end)
    adjusted_val_end = max(min_val_end, adjusted_val_end)

    # Test starts after val
    adjusted_test_end = split.test_end + embargo_bars

    # Compute new counts
    new_n_train = adjusted_train_end + 1
    new_n_val = adjusted_val_end - adjusted_train_end
    new_n_test = adjusted_test_end - adjusted_val_end

    # Verify invariant
    if not (adjusted_train_end < adjusted_val_end < adjusted_test_end):
        # Fall back to original split if adjustment breaks invariants
        return split

    return ChronologicalSplit(
        train_end=adjusted_train_end,
        val_end=adjusted_val_end,
        test_end=adjusted_test_end,
        n_train=new_n_train,
        n_val=new_n_val,
        n_test=new_n_test,
        total_n=adjusted_test_end + 1,
        feature_set_version=split.feature_set_version,
    )


def validate_split_integrity(
    candles: Sequence[Candle],
    split: ChronologicalSplit,
    *,
    label_horizon: int = 1,
    check_leakage: bool = True,
) -> tuple[bool, str | None]:
    """Validate that a chronological split respects label leakage boundaries.

    For a prediction at bar i with horizon h, the label depends on information
    through bar i+h.  This function checks that no training bar's label
    information extends into the validation or test periods.

    Parameters
    ----------
    candles : Sequence[Candle]
        The full candle series in chronological order.
    split : ChronologicalSplit
        The split to validate.
    label_horizon : int
        The prediction horizon used to generate labels.  Default 1 (next bar).
    check_leakage : bool
        Whether to perform leakage checking.  Always True for production use.

    Returns
    -------
    Tuple[bool, Optional[str]]
        (is_valid, reason) where reason describes the first leakage issue
        found, or None if the split is valid.
    """
    n = len(candles)

    # Basic boundary checks
    if split.test_end >= n:
        return False, f"test_end={split.test_end} exceeds candle series length {n - 1}"

    # Check that label information from training bars doesn't extend into val/test
    # For direction labels: label at bar i depends on close at bar i + label_horizon
    # For returns labels: same
    # The latest training bar is split.train_end.
    # Its label depends on bar split.train_end + label_horizon.
    # This must not extend into validation (which starts at train_end + 1)
    # or test period.

    latest_label_bar = split.train_end + label_horizon
    val_start = split.train_end + 1
    test_start = split.val_end + 1

    leakage_reasons: list[str] = []

    if latest_label_bar >= val_start:
        leakage_reasons.append(
            f"Training label horizon ({label_horizon}) extends from bar "
            f"{split.train_end} to bar {latest_label_bar}, which overlaps "
            f"validation starting at bar {val_start}.  Consider increasing "
            f"the train/val boundary or reducing label_horizon."
        )

    if latest_label_bar >= test_start:
        leakage_reasons.append(
            f"Training label horizon ({label_horizon}) extends from bar "
            f"{split.train_end} to bar {latest_label_bar}, which overlaps "
            f"test starting at bar {test_start}.  Consider increasing "
            f"the train/val boundary or reducing label_horizon."
        )

    # Also check validation labels
    latest_val_label_bar = split.val_end + label_horizon
    if latest_val_label_bar >= test_start:
        leakage_reasons.append(
            f"Validation label horizon ({label_horizon}) extends from bar "
            f"{split.val_end} to bar {latest_val_label_bar}, which overlaps "
            f"test starting at bar {test_start}.  Consider reducing "
            f"label_horizon or moving the train/val boundary."
        )

    if leakage_reasons:
        return False, "; ".join(leakage_reasons)

    return True, None


# Convenience: standard ATLAS split ratios
ATLAS_TRAIN_RATIO = 0.7
ATLAS_VAL_RATIO = 0.15
ATLAS_TEST_RATIO = 0.15

ATLAS_SPLIT_CONFIG = {
    "train_ratio": ATLAS_TRAIN_RATIO,
    "val_ratio": ATLAS_VAL_RATIO,
    "test_ratio": ATLAS_TEST_RATIO,
    "min_train_bars": 30,
    "min_val_bars": 10,
    "min_test_bars": 10,
}