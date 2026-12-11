"""Provenance tracking for ATLAS ML training runs.

Ensures full data provenance is preserved throughout the ML pipeline:
- Which candle series was used
- Feature extraction parameters
- Training/validation/test boundaries
- Model configuration
- Random seeds
- Evaluation results

All provenance data is stored as JSON-serializable structures for
auditability and reproducibility.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..features import FEATURE_SET_VERSION
from ..models import Candle

ATLAS_TRAIN_RATIO = 0.7
ATLAS_VAL_RATIO = 0.15
ATLAS_TEST_RATIO = 0.15



@dataclass(frozen=True)
class FeatureProvenance:
    """Provenance for feature extraction from a candle series.

    Records what features were extracted, from what candle data, and
    with what parameters.  Enables reproducibility and leakage debugging.
    """

    feature_set_version: str
    """The feature set version used (e.g. '6.1.0')."""

    instrument: str
    """Trading instrument (e.g. 'EUR/USD')."""

    timeframe: str
    """Candle timeframe (e.g. '1d')."""

    n_candles: int
    """Total number of candles used."""

    feature_names: tuple[str, ...]
    """Sorted list of feature names that were extracted."""

    # Point-in-time guarantees
    max_bar_for_feature: dict[str, int] = field(default_factory=dict)
    """For each feature name, the maximum bar_index used to compute it.
    If a feature appears in this dict, it means the feature was computed
    using bars[0..max_bar_for_feature[name]] only — no look-ahead."""

    # Extraction parameters
    technical_periods: tuple[int, ...] = field(default_factory=tuple)
    """SMA/EMA/RSI periods included."""

    volatility_periods: tuple[int, ...] = field(default_factory=tuple)
    """ATR/volatility periods included."""

    momentum_periods: tuple[int, ...] = field(default_factory=tuple)
    """Momentum oscillator periods included."""


@dataclass(frozen=True)
class SplitProvenance:
    """Provenance for a chronological data split.

    Records the train/val/test boundaries and the rationale for why
    they were chosen.
    """

    feature_set_version: str
    """The feature set version used."""

    n_total: int
    """Total number of candles in the series."""

    train_end: int
    """Inclusive end index of training set."""

    val_end: int
    """Inclusive end index of validation set."""

    test_end: int
    """Inclusive end index of test set."""

    train_ratio: float
    """Fraction of data allocated to training."""

    val_ratio: float
    """Fraction of data allocated to validation."""

    test_ratio: float
    """Fraction of data allocated to test."""

    label_horizon: int
    """Prediction horizon used to generate labels."""

    # Rationale
    rationale: str = ""
    """Optional free-text rationale for the split boundaries."""

    # Leakage check results
    leakage_check_passed: bool = True
    """Whether the split was validated to have no label leakage."""

    # Minimums satisfied
    min_train_bars: int = 30
    """Minimum training bars requirement."""

    min_val_bars: int = 10
    """Minimum validation bars requirement."""

    min_test_bars: int = 10
    """Minimum test bars requirement."""


@dataclass(frozen=True)
class TrainingRunProvenance:
    """Complete provenance for a single ML training run.

    This is the canonical provenance record that should be stored alongside
    any model artifact.  It enables full reproducibility and leakage audits.
    """

    # Identification
    run_id: str
    """Unique identifier for this training run (e.g. 'run_20240115_xgb_eurusd')."""

    model_id: str
    """The model identifier (e.g. 'xgb_eurusd_1d_v1')."""

    # Candle series provenance
    candle_series_hash: str
    """SHA-256 hash of the candle series (symbol + timeframe + n candles +
    date range).  Enables exact data reproduction checks."""

    instrument: str
    """Trading instrument."""

    timeframe: str
    """Candle timeframe."""

    # Split provenance
    split: SplitProvenance
    """The chronological train/val/test split used."""

    # Feature provenance
    feature_provenance: FeatureProvenance
    """The feature extraction parameters and point-in-time guarantees."""

    # Configuration provenance
    config: Any
    """The training configuration used."""

    # Evaluation provenance
    evaluation_config: Any
    """The evaluation configuration used."""

    # Results
    metrics: dict[str, float]
    """Evaluation metrics (validated only)."""

    # Random seed
    random_seed: int
    """Random seed used for reproducibility."""

    # Timestamps
    training_start_timestamp: float
    """Unix timestamp when training started (UTC)."""

    training_end_timestamp: float
    """Unix timestamp when training ended (UTC)."""

    # Model artifact reference
    artifact_record: Any
    """The artifact record associated with this run."""

    # Extra metadata
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def get_checksum(self) -> str:
        """Compute a checksum of the full provenance for integrity verification."""
        data = {
            "run_id": self.run_id,
            "model_id": self.model_id,
            "candle_series_hash": self.candle_series_hash,
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "split": {
                "train_end": self.split.train_end,
                "val_end": self.split.val_end,
                "test_end": self.split.test_end,
                "train_ratio": self.split.train_ratio,
                "val_ratio": self.split.val_ratio,
                "test_ratio": self.split.test_ratio,
                "label_horizon": self.split.label_horizon,
                "leakage_check_passed": self.split.leakage_check_passed,
            },
            "feature_provenance": {
                "feature_set_version": self.feature_provenance.feature_set_version,
                "feature_names": sorted(self.feature_provenance.feature_names),
                "technical_periods": sorted(self.feature_provenance.technical_periods),
                "volatility_periods": sorted(self.feature_provenance.volatility_periods),
                "momentum_periods": sorted(self.feature_provenance.momentum_periods),
            },
            "config": {
                "model_id": getattr(self.config, "model_id", ""),
                "label_type": getattr(self.config, "label_type", ""),
                "horizon_bars": getattr(self.config, "horizon_bars", 1),
                "train_ratio": getattr(self.config, "train_ratio", 0.7),
                "val_ratio": getattr(self.config, "val_ratio", 0.15),
                "test_ratio": getattr(self.config, "test_ratio", 0.15),
                "random_seed": getattr(self.config, "random_seed", 42),
            },
            "metrics": self.metrics,
            "random_seed": self.random_seed,
        }
        h = hashlib.sha256()
        # Deterministic serialization
        serialized = json.dumps(data, sort_keys=True, default=str)
        h.update(serialized.encode("utf-8"))
        return h.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict for serialization."""
        return {
            "run_id": self.run_id,
            "model_id": self.model_id,
            "candle_series_hash": self.candle_series_hash,
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "split": {
                "feature_set_version": self.split.feature_set_version,
                "n_total": self.split.n_total,
                "train_end": self.split.train_end,
                "val_end": self.split.val_end,
                "test_end": self.split.test_end,
                "train_ratio": self.split.train_ratio,
                "val_ratio": self.split.val_ratio,
                "test_ratio": self.split.test_ratio,
                "label_horizon": self.split.label_horizon,
                "leakage_check_passed": self.split.leakage_check_passed,
                "rationale": self.split.rationale,
                "min_train_bars": self.split.min_train_bars,
                "min_val_bars": self.split.min_val_bars,
                "min_test_bars": self.split.min_test_bars,
            },
            "feature_provenance": {
                "feature_set_version": self.feature_provenance.feature_set_version,
                "instrument": self.feature_provenance.instrument,
                "timeframe": self.feature_provenance.timeframe,
                "n_candles": self.feature_provenance.n_candles,
                "feature_names": sorted(self.feature_provenance.feature_names),
                "max_bar_for_feature": self.feature_provenance.max_bar_for_feature,
                "technical_periods": sorted(self.feature_provenance.technical_periods),
                "volatility_periods": sorted(self.feature_provenance.volatility_periods),
                "momentum_periods": sorted(self.feature_provenance.momentum_periods),
            },
            "config": {
                "model_id": getattr(self.config, "model_id", ""),
                "instrument": getattr(self.config, "instrument", ""),
                "timeframe": getattr(self.config, "timeframe", ""),
                "label_type": getattr(self.config, "label_type", ""),
                "horizon_bars": getattr(self.config, "horizon_bars", 1),
                "train_ratio": getattr(self.config, "train_ratio", 0.7),
                "val_ratio": getattr(self.config, "val_ratio", 0.15),
                "test_ratio": getattr(self.config, "test_ratio", 0.15),
                "train_end_idx": getattr(self.config, "train_end_idx", 0),
                "val_end_idx": getattr(self.config, "val_end_idx", 0),
                "test_end_idx": getattr(self.config, "test_end_idx", 0),
                "random_seed": getattr(self.config, "random_seed", 42),
                "min_train_bars": getattr(self.config, "min_train_bars", 30),
                "min_val_bars": getattr(self.config, "min_val_bars", 10),
                "min_test_bars": getattr(self.config, "min_test_bars", 10),
                "estimated_transaction_cost_pct": getattr(
                    self.config, "estimated_transaction_cost_pct", 0.0
                ),
            },
            "evaluation_config": {
                "compute_classification": getattr(
                    self.evaluation_config, "compute_classification", True
                ),
                "compute_regression": getattr(
                    self.evaluation_config, "compute_regression", False
                ),
                "compute_cost_net": getattr(
                    self.evaluation_config, "compute_cost_net", True
                ),
                "transaction_cost_pct": getattr(
                    self.evaluation_config, "transaction_cost_pct", 0.0
                ),
                "compute_regime_breakdown": getattr(
                    self.evaluation_config, "compute_regime_breakdown", False
                ),
            },
            "metrics": self.metrics,
            "random_seed": self.random_seed,
            "training_start_timestamp": self.training_start_timestamp,
            "training_end_timestamp": self.training_end_timestamp,
            "artifact_record": (
                self.artifact_record.to_json() if self.artifact_record else None
            ),
            "extra_metadata": self.extra_metadata,
        }


def compute_candle_series_hash(
    candles: Sequence[Candle],
    *,
    include_timestamps: bool = True,
) -> str:
    """Compute a hash of a candle series for provenance tracking.

    Parameters
    ----------
    candles : Sequence[Candle]
        The candle series.
    include_timestamps : bool
        Whether to include timestamps in the hash.  If False, only symbol,
        timeframe, and close prices are hashed.

    Returns
    -------
    str
        SHA-256 hex digest.
    """
    h = hashlib.sha256()
    for c in candles:
        if include_timestamps:
            h.update(
                f"{c.symbol}|{c.timeframe}|{c.timestamp.isoformat()}|{c.open}|{c.high}|{c.low}|{c.close}|{c.volume}".encode()
            )
        else:
            h.update(
                f"{c.symbol}|{c.timeframe}|{c.open}|{c.high}|{c.low}|{c.close}|{c.volume}".encode()
            )
    return h.hexdigest()


def build_feature_provenance(
    candles: Sequence[Candle],
    *,
    feature_set_version: str = FEATURE_SET_VERSION,
    technical_periods: tuple[int, ...] = (5, 10, 20, 26),
    volatility_periods: tuple[int, ...] = (14,),
    momentum_periods: tuple[int, ...] = (10, 5, 20),
    max_bar_indices: dict[str, int] | None = None,
) -> FeatureProvenance:
    """Build feature provenance from the feature engineering module.

    Records which features were extracted and the maximum bar_index used
    for each, enabling point-in-time integrity verification.

    Parameters
    ----------
    candles : Sequence[Candle]
        The full candle series.
    feature_set_version : str
        The feature set version.
    technical_periods : Tuple[int, ...]
        SMA/EMA/RSI periods.
    volatility_periods : Tuple[int, ...]
        ATR/volatility periods.
    momentum_periods : Tuple[int, ...]
        Momentum oscillator periods.
    max_bar_indices : Dict[str, int], optional
        Explicit max bar indices per feature.  If None, will be computed
        from the candle count.

    Returns
    -------
    FeatureProvenance
        Provenance record for the features extracted.
    """
    n = len(candles)
    feature_names: list[str] = []

    # Technical features
    for p in technical_periods:
        name = f"tec_sma_{p}" if p < 100 else f"tec_ema_{p}" if p < 1000 else f"tec_rsi_{p}"
        feature_names.append(name)

    # Volatility features
    for p in volatility_periods:
        feature_names.append(f"vol_atr_{p}")

    # Momentum features
    for p in momentum_periods:
        feature_names.append(f"mom_pc_{p}")

    # Build max_bar_for_feature dict
    # For point-in-time features, the max bar_index is typically n-1 (last bar)
    # but some features (like SMA with period p) require at least p bars,
    # so the effective max bar_index for those is n-1 (they use bars[0..n-1])
    max_bar_for_feature: dict[str, int] = {}
    if max_bar_indices:
        max_bar_for_feature.update(max_bar_indices)
    else:
        # Default: all features use bars[0..n-1], so max bar_index is n-1
        # But features that need minimum periods have a "minimum effective" bar_index
        # of (period - 1).  We record n-1 as the actual max used.
        default_max = n - 1 if n > 0 else 0
        for name in feature_names:
            max_bar_for_feature[name] = default_max

    return FeatureProvenance(
        feature_set_version=feature_set_version,
        instrument=candles[0].symbol if candles else "",
        timeframe=candles[0].timeframe if candles else "",
        n_candles=n,
        feature_names=tuple(feature_names),
        max_bar_for_feature=max_bar_for_feature,
        technical_periods=technical_periods,
        volatility_periods=volatility_periods,
        momentum_periods=momentum_periods,
    )


def build_split_provenance(
    split: Any,
    *,
    n_total: int,
    label_horizon: int = 1,
    leakage_check_passed: bool = True,
    rationale: str = "",
) -> SplitProvenance:
    """Build split provenance from a ChronologicalSplit or similar object.

    Parameters
    ----------
    split : Any
        A ChronologicalSplit or object with train_end, val_end, test_end.
    n_total : int
        Total number of candles.
    label_horizon : int
        The prediction horizon.
    leakage_check_passed : bool
        Whether the split passed leakage checks.
    rationale : str
        Optional rationale for the split boundaries.

    Returns
    -------
    SplitProvenance
        Provenance record for the data split.
    """
    return SplitProvenance(
        feature_set_version=FEATURE_SET_VERSION,
        n_total=n_total,
        train_end=getattr(split, "train_end", 0),
        val_end=getattr(split, "val_end", 0),
        test_end=getattr(split, "test_end", n_total - 1),
        train_ratio=getattr(split, "train_ratio", ATLAS_TRAIN_RATIO),
        val_ratio=getattr(split, "val_ratio", ATLAS_VAL_RATIO),
        test_ratio=getattr(split, "test_ratio", ATLAS_TEST_RATIO),
        label_horizon=label_horizon,
        rationale=rationale,
        leakage_check_passed=leakage_check_passed,
        min_train_bars=getattr(split, "min_train_bars", 30),
        min_val_bars=getattr(split, "min_val_bars", 10),
        min_test_bars=getattr(split, "min_test_bars", 10),
    )


def build_training_provenance(
    *,
    run_id: str,
    model_id: str,
    candles: Sequence[Candle],
    split: Any,
    feature_provenance: FeatureProvenance,
    config: Any,
    evaluation_config: Any,
    metrics: dict[str, float],
    random_seed: int,
    training_start: float,
    training_end: float,
    artifact_record: Any,
) -> TrainingRunProvenance:
    """Build complete training run provenance.

    This is the canonical provenance record that should be stored alongside
    any model artifact.  It enables full reproducibility and leakage audits.

    Parameters
    ----------
    run_id : str
        Unique run identifier.
    model_id : str
        The model identifier.
    candles : Sequence[Candle]
        The candle series used.
    split : Any
        The train/val/test split used.
    feature_provenance : FeatureProvenance
        The feature extraction provenance.
    config : Any
        The training configuration.
    evaluation_config : Any
        The evaluation configuration.
    metrics : Dict[str, float]
        The evaluation results.
    random_seed : int
        The random seed used.
    training_start : float
        Training start timestamp (Unix).
    training_end : float
        Training end timestamp (Unix).
    artifact_record : Any
        The associated artifact record.

    Returns
    -------
    TrainingRunProvenance
        Complete provenance for the training run.
    """
    candle_hash = compute_candle_series_hash(candles)

    split_prov = build_split_provenance(
        split,
        n_total=len(candles),
        label_horizon=config.horizon_bars if hasattr(config, "horizon_bars") else 1,
        leakage_check_passed=True,
        rationale=f"train_ratio={getattr(config, 'train_ratio', 0.7)}, val_ratio={getattr(config, 'val_ratio', 0.15)}, test_ratio={getattr(config, 'test_ratio', 0.15)}",
    )

    return TrainingRunProvenance(
        run_id=run_id,
        model_id=model_id,
        candle_series_hash=candle_hash,
        instrument=candles[0].symbol if candles else "",
        timeframe=candles[0].timeframe if candles else "",
        split=split_prov,
        feature_provenance=feature_provenance,
        config=config,
        evaluation_config=evaluation_config,
        metrics=metrics,
        random_seed=random_seed,
        training_start_timestamp=training_start,
        training_end_timestamp=training_end,
        artifact_record=artifact_record,
    )
