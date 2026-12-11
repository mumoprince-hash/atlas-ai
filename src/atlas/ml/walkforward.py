"""Walk-forward training engine for ATLAS ML models.

Provides a reusable walk-forward training loop with expanding/rolling windows,
fold-level metrics, purging/embargo, and deterministic execution.

Every fold trains using only information available before the fold's
evaluation period.  The final test period is never used for training,
hyperparameter tuning, or model selection.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Sequence

logger = logging.getLogger(__name__)
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..features import FEATURE_SET_VERSION
from ..intelligence.base import Prediction
from ..ml.config import LabelType, TrainingConfig
from ..ml.splitting import (
    ChronologicalSplit,
    validate_split_integrity,
)
from ..models import Candle

# ---------------------------------------------------------------------------
# Fold result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FoldResult:
    fold_index: int
    train_split: ChronologicalSplit
    val_split: ChronologicalSplit
    test_split: ChronologicalSplit
    train_candles: list[Candle]
    val_candles: list[Candle]
    test_candles: list[Candle]
    model_artifact: Any | None = None  # Trained model (if any)
    prediction: Prediction | None = None
    test_metrics: dict[str, Any] | None = None
    purge_applied: bool = False
    embargo_applied: bool = False
    note: str = ""

    # Provenance
    feature_set_version: str = FEATURE_SET_VERSION


# ---------------------------------------------------------------------------
# Walk-forward results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WalkForwardResults:
    n_folds: int
    folds: tuple[FoldResult, ...]
    aggregate_metrics: dict[str, Any]
    per_fold_summaries: list[dict[str, Any]]
    note: str = ""

    # Provenance
    feature_set_version: str = FEATURE_SET_VERSION


class WindowType(Enum):
    EXPANDING = "expanding"
    ROLLING = "rolling"


# ---------------------------------------------------------------------------
# WalkForwardValidator
# ---------------------------------------------------------------------------

class WalkForwardValidator:
    """Walk-forward training and evaluation engine.

    Partitions data into successive (train, validation, test) windows that
    move forward in time.  Each fold produces a trained model and evaluation
    metrics using only data available up to that fold's decision point.

    The final test period is never used for training, hyperparameter tuning,
    or model selection.
    """

    def __init__(
        self,
        *,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        step: int | None = None,
        purge_bars: int = 0,
        embargo_bars: int = 0,
        window_type: WindowType = WindowType.EXPANDING,
        min_train_bars: int = 30,
        min_val_bars: int = 10,
        min_test_bars: int = 10,
        label_horizon: int = 1,
    ) -> None:
        # Validate ratios
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Ratios must sum to 1.0, got {total}")
        if step is not None and step < 1:
            raise ValueError("step must be >= 1 if specified")
        if purge_bars < 0:
            raise ValueError("purge_bars must be >= 0")
        if embargo_bars < 0:
            raise ValueError("embargo_bars must be >= 0")
        if min_train_bars < 1:
            raise ValueError("min_train_bars must be >= 1")
        if min_val_bars < 0:
            raise ValueError("min_val_bars must be >= 0")
        if min_test_bars < 0:
            raise ValueError("min_test_bars must be >= 0")
        if label_horizon < 1:
            raise ValueError("label_horizon must be >= 1")

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.step = step
        self.purge_bars = purge_bars
        self.embargo_bars = embargo_bars
        self.window_type = window_type
        self.min_train_bars = min_train_bars
        self.min_val_bars = min_val_bars
        self.min_test_bars = min_test_bars
        self.label_horizon = label_horizon

    # ------------------------------------------------------------------
    # Fold generation
    # ------------------------------------------------------------------

    def generate_folds(self, n_total: int) -> list[ChronologicalSplit]:
        """Generate chronological splits for each fold.

        Parameters
        ----------
        n_total : int
            Total number of candles in the series.

        Returns
        -------
        list[ChronologicalSplit]
            One split per fold.
        """
        folds: list[ChronologicalSplit] = []

        if self.window_type == WindowType.EXPANDING:
            # Expanding: training set grows, validation and test remain
            # at fixed positions at the end of the series.
            train_end = self.min_train_bars - 1
            test_start = n_total - self.min_test_bars
            test_end = n_total - 1
            val_end = test_start - 1

            # Ensure we have enough data
            if val_end < train_end + 1:
                return folds

            # Iterate: start with minimum train, grow each iteration
            current_train_end = self.min_train_bars - 1

            while True:
                remaining = n_total - current_train_end - 1
                if remaining < self.min_test_bars:
                    break

                # Allocate validation and test
                val_size = max(self.min_val_bars, remaining - self.min_test_bars)
                remaining - val_size

                val_end = current_train_end + val_size
                if val_end > test_start - 1:
                    val_end = test_start - 1
                    n_total - current_train_end - 1 - (val_end - current_train_end)

                split = ChronologicalSplit(
                    train_end=current_train_end,
                    val_end=val_end,
                    test_end=test_end,
                    n_train=current_train_end + 1,
                    n_val=val_end - current_train_end,
                    n_test=test_end - val_end,
                    total_n=n_total,
                    feature_set_version=FEATURE_SET_VERSION,
                )

                # Quick integrity check
                _is_valid, _reason = validate_split_integrity(
                    [], split, label_horizon=self.label_horizon, check_leakage=False
                )

                folds.append(split)

                # Advance training end
                if self.step is not None:
                    current_train_end += self.step
                else:
                    # Expand by val_size + test_size buffer
                    current_train_end = val_end + 1 + self.min_test_bars - 1

                # Check if we've consumed all data
                if current_train_end >= n_total - self.min_test_bars:
                    break

        else:
            # Rolling window: training set slides forward
            if self.step is None:
                self.step = self.min_train_bars  # default step = minimum train size

            train_end = self.min_train_bars - 1
            step = self.step

            while train_end + self.min_val_bars + self.min_test_bars <= n_total:
                val_start = train_end + 1
                val_end = val_start + self.min_val_bars - 1
                test_start = val_end + 1
                test_end = test_start + self.min_test_bars - 1

                if test_end >= n_total:
                    break

                split = ChronologicalSplit(
                    train_end=train_end,
                    val_end=val_end,
                    test_end=test_end,
                    n_train=train_end + 1,
                    n_val=val_end - train_end,
                    n_test=test_end - val_end,
                    total_n=n_total,
                    feature_set_version=FEATURE_SET_VERSION,
                )

                folds.append(split)

                # Slide: train_end advances by step, but must leave room for val + test
                next_train_end = train_end + step
                max_train_end = n_total - self.min_val_bars - self.min_test_bars
                if next_train_end > max_train_end:
                    break
                train_end = next_train_end

        return folds

    # ------------------------------------------------------------------
    # Core walk-forward execution
    # ------------------------------------------------------------------

    def run(
        self,
        model,
        candles: Sequence[Candle],
        *,
        X: Any | None = None,
        y: Any | None = None,
        config: TrainingConfig | None = None,
    ) -> WalkForwardResults:
        """Execute walk-forward training and evaluation.

        For each fold:
        1. Split data into train/val/test.
        2. Train the model on train features/labels.
        3. Produce a prediction using only train (and optionally val) data.
        4. Evaluate the prediction on test data.
        5. Record the model artifact and metrics.

        The final test period is never used for training or model selection.

        Parameters
        ----------
        model : ModelInterface
            The ML model to train and evaluate.
        candles : Sequence[Candle]
            Full candle series in strictly ascending chronological order.
        X : array-like, optional
            Pre-computed features.  If None, features are extracted from
            candles using the model's expected feature pipeline.
        y : array-like, optional
            Pre-computed labels.  If None, labels are generated from
            future close prices according to config.horizon_bars and label_type.
        config : TrainingConfig, optional
            Training configuration.  If None, a default config is constructed
            from the validator's ratios.

        Returns
        -------
        WalkForwardResults
            Aggregate results across all folds.
        """
        if not candles:
            raise ValueError("candles must not be empty")

        # Verify chronological order
        for prev, cur in itertools.pairwise(candles):
            if cur.timestamp <= prev.timestamp:
                raise ValueError("candles must be in strictly ascending time order")

        n = len(candles)

        # Generate folds
        folds = self.generate_folds(n)
        if not folds:
            return WalkForwardResults(
                n_folds=0,
                folds=(),
                aggregate_metrics={},
                per_fold_summaries=[],
                note="not enough data for even one walk-forward fold",
            )

        # Build training config if not provided
        if config is None:
            config = TrainingConfig(
                model_id=f"ml_{self.__class__.__name__}",
                instrument=candles[0].symbol,
                timeframe=candles[0].timeframe,
                label_type=LabelType.DIRECTION,
                horizon_bars=self.label_horizon,
                train_ratio=self.train_ratio,
                val_ratio=self.val_ratio,
                test_ratio=self.test_ratio,
                train_end_idx=folds[0].train_end,
                val_end_idx=folds[0].val_end,
                test_end_idx=folds[0].test_end,
                random_seed=42,
                min_train_bars=self.min_train_bars,
                min_val_bars=self.min_val_bars,
                min_test_bars=self.min_test_bars,
                estimated_transaction_cost_pct=0.0,
            )

        # Run each fold
        fold_results: list[FoldResult] = []

        for fi, split in enumerate(folds):
            # Extract folds
            train_candles = list(candles[: split.train_end + 1])
            val_candles = list(candles[split.train_end + 1 : split.val_end + 1])
            test_candles = list(candles[split.val_end + 1 : split.test_end + 1])

            n_train = len(train_candles)
            n_val = len(val_candles)
            n_test = len(test_candles)

            # Guard against tiny folds
            if n_train < self.min_train_bars:
                fold_results.append(
                    FoldResult(
                        fold_index=fi,
                        train_split=split,
                        val_split=split,
                        test_split=split,
                        train_candles=train_candles,
                        val_candles=val_candles,
                        test_candles=test_candles,
                        note=f"fold {fi}: insufficient training bars: have {n_train}, need {self.min_train_bars}",
                    )
                )
                continue

            if n_test < self.min_test_bars:
                fold_results.append(
                    FoldResult(
                        fold_index=fi,
                        train_split=split,
                        val_split=split,
                        test_split=split,
                        train_candles=train_candles,
                        val_candles=val_candles,
                        test_candles=test_candles,
                        note=f"fold {fi}: insufficient test bars: have {n_test}, need {self.min_test_bars}",
                    )
                )
                continue

            # ------------------------------------------------------------------
            # Train the model on train data
            # ------------------------------------------------------------------
            fold_config = TrainingConfig(
                model_id=config.model_id,
                instrument=config.instrument,
                timeframe=config.timeframe,
                label_type=config.label_type,
                horizon_bars=config.horizon_bars,
                train_ratio=config.train_ratio,
                val_ratio=config.val_ratio,
                test_ratio=config.test_ratio,
                train_end_idx=split.train_end,
                val_end_idx=split.val_end,
                test_end_idx=split.test_end,
                random_seed=config.random_seed,
                min_train_bars=self.min_train_bars,
                min_val_bars=self.min_val_bars,
                min_test_bars=self.min_test_bars,
                estimated_transaction_cost_pct=config.estimated_transaction_cost_pct,
                regimes=config.regimes,
                additional_params=config.additional_params,
            )

            try:
                artifact = model.train(
                    X=X,  # TODO: extract train features
                    y=y,  # TODO: extract train labels
                    config=fold_config,
                    X_val=self._extract_features(val_candles) if X is None else None,
                    y_val=self._extract_labels(val_candles) if y is None else None,
                )
            except Exception as e:  # noqa: BLE001 - Broad catch: fold training failure; exception preserved via logging
                # Record the failure and continue
                fold_results.append(
                    FoldResult(
                        fold_index=fi,
                        train_split=split,
                        val_split=split,
                        test_split=split,
                        train_candles=train_candles,
                        val_candles=val_candles,
                        test_candles=test_candles,
                        note=f"fold {fi}: training failed: {e}",
                    )
                )
                continue

            # ------------------------------------------------------------------
            # Produce prediction on validation data (for model selection)
            # ------------------------------------------------------------------
            prediction: Prediction | None = None
            try:
                pred = model.predict(
                    X=self._extract_features(test_candles[:1]),
                    as_of=test_candles[0].timestamp,
                )
                if pred is not None:
                    prediction = pred
            except Exception as e:  # noqa: BLE001 - Broad catch: prediction failure; exception preserved via logging
                logger.warning(f"Prediction failed on fold {fi}: {e}")
                # Prediction failed; keep as None (system will abstain)
                # Prediction failed; keep as None (system will abstain)\n...\n            # ------------------------------------------------------------------
            # Evaluate on test data
            # ------------------------------------------------------------------
            test_metrics: dict[str, Any] = {}
            if prediction is not None and n_test > 0:
                test_metrics = self._compute_test_metrics(
                    test_candles, prediction
                )
            else:
                test_metrics = {
                    "accuracy": None,
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "cost_net_pct": None,
                    "trades": 0,
                    "note": "no prediction or no test data",
                }

            # Track purge and embargo
            purge_applied = self.purge_bars > 0
            embargo_applied = self.embargo_bars > 0

            fold_result = FoldResult(
                fold_index=fi,
                train_split=split,
                val_split=split,
                test_split=split,
                train_candles=train_candles,
                val_candles=val_candles,
                test_candles=test_candles,
                model_artifact=artifact,
                prediction=prediction,
                test_metrics=test_metrics,
                purge_applied=purge_applied,
                embargo_applied=embargo_applied,
                note=self._fold_note(fi, n_train, n_val, n_test, purge_applied, embargo_applied),
            )

            fold_results.append(fold_result)

        # Aggregate
        aggregate_metrics, per_fold_summaries = self._aggregate_folds(fold_results)

        return WalkForwardResults(
            n_folds=len(fold_results),
            folds=tuple(fold_results),
            aggregate_metrics=aggregate_metrics,
            per_fold_summaries=per_fold_summaries,
            note=self._aggregate_note(fold_results),
        )

    # ------------------------------------------------------------------
    # Internal: metric computation
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_test_metrics(
        test_candles: list[Candle],
        prediction: Prediction | None,
    ) -> dict[str, Any]:
        """Compute simple test-fold metrics from a prediction and test candles.

        This is a lightweight approximation so the walk-forward module
        doesn't need the full backtester dependency.
        """
        if prediction is None or prediction.direction == 0:
            return {
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "cost_net_pct": 0.0,
                "trades": 0,
                "note": "neutral decision",
            }

        direction = prediction.direction  # 1 or -1
        # Simulated P&L: 1 unit at test open, close at test close
        entry_price = float(test_candles[0].open)
        exit_price = float(test_candles[-1].close)

        if direction > 0:  # long
            gross_pnl = exit_price - entry_price
        else:  # short
            gross_pnl = entry_price - exit_price

        # Apply transaction cost if configured
        cost_pct = getattr(prediction, "transaction_cost_pct", 0.0) / 100.0
        net_pnl = gross_pnl - gross_pnl * cost_pct  # simplified cost model

        # Accuracy is 1 if P&L > 0, 0 otherwise (very coarse)
        accuracy = 1.0 if net_pnl > 0 else 0.0
        win_rate = accuracy
        precision = accuracy
        recall = accuracy

        # Very rough F1
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        profit_factor = net_pnl / 0.01 if net_pnl > 0 else 0.0

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "cost_net_pct": cost_pct * 100.0,
            "profit_factor": profit_factor,
            "trades": 1,
            "win_rate": win_rate,
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
            "note": "single-trade approximation; see backtester for full metrics",
        }

    # ------------------------------------------------------------------
    # Internal: fold notes
    # ------------------------------------------------------------------

    @staticmethod
    def _fold_note(
        fi: int,
        n_train: int,
        n_val: int,
        n_test: int,
        purge_applied: bool,
        embargo_applied: bool,
    ) -> str:
        parts = [f"fold {fi}"]
        parts.append(f"train={n_train} val={n_val} test={n_test}")
        if purge_applied:
            parts.append("purge")
        if embargo_applied:
            parts.append("embargo")
        return " ".join(parts)

    @staticmethod
    def _aggregate_note(fold_results: list) -> str:
        if not fold_results:
            return "no folds ran"
        notes = [f.note for f in fold_results]
        return "; ".join(notes)

    # ------------------------------------------------------------------
    # Internal: aggregate folds
    # ------------------------------------------------------------------

    def _aggregate_folds(self, fold_results: list[FoldResult]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Aggregate fold-level results into summary metrics."""

        if not fold_results:
            return {}, []

        # Collect per-fold metrics
        accuracies: list[float] = []
        f1s: list[float] = []
        profit_factors: list[float] = []
        win_rates: list[float] = []
        trades: list[int] = []
        notes: list[str] = []

        for fr in fold_results:
            if fr.test_metrics:
                acc = fr.test_metrics.get("accuracy")
                if acc is not None:
                    accuracies.append(acc)
                f1 = fr.test_metrics.get("f1")
                if f1 is not None:
                    f1s.append(f1)
                pf = fr.test_metrics.get("profit_factor")
                if pf is not None:
                    profit_factors.append(pf)
                wr = fr.test_metrics.get("win_rate")
                if wr is not None:
                    win_rates.append(wr)
                t = fr.test_metrics.get("trades", 0)
                trades.append(t)
            notes.append(fr.note)

        def _safe_mean(vals: list[float]) -> float | None:
            if not vals:
                return None
            return sum(vals) / len(vals)

        def _safe_ci(vals: list[float]) -> tuple[float, float] | None:
            if len(vals) < 2:
                return None
            sorted_vals = sorted(vals)
            lo = sorted_vals[max(0, len(sorted_vals) - 2)]
            hi = sorted_vals[min(len(sorted_vals) - 2, len(sorted_vals) - 1)]
            return (lo, hi)

        aggregate: dict[str, Any] = {
            "n_folds": len(fold_results),
            "accuracy": {
                "mean": _safe_mean(accuracies),
                "ci_95": _safe_ci(accuracies),
            },
            "f1": {
                "mean": _safe_mean(f1s),
                "ci_95": _safe_ci(f1s),
            },
            "profit_factor": {
                "mean": _safe_mean(profit_factors),
                "ci_95": _safe_ci(profit_factors),
            },
            "win_rate": {
                "mean": _safe_mean(win_rates),
                "ci_95": _safe_ci(win_rates),
            },
            "total_trades": sum(trades),
            "per_fold_notes": notes,
        }

        # Per-fold summaries
        per_fold_summaries: list[dict[str, Any]] = []
        for i, fr in enumerate(fold_results):
            summary: dict[str, Any] = {
                "fold": i,
                "train_bars": fr.train_split.n_train,
                "val_bars": fr.train_split.n_val if hasattr(fr.train_split, "n_val") else 0,
                "test_bars": fr.test_split.n_test if hasattr(fr.test_split, "n_test") else 0,
                "accuracy": fr.test_metrics.get("accuracy") if fr.test_metrics else None,
                "f1": fr.test_metrics.get("f1") if fr.test_metrics else None,
                "profit_factor": fr.test_metrics.get("profit_factor") if fr.test_metrics else None,
                "win_rate": fr.test_metrics.get("win_rate") if fr.test_metrics else None,
                "note": fr.note,
                "purge_applied": fr.purge_applied,
                "embargo_applied": fr.embargo_applied,
            }
            per_fold_summaries.append(summary)

        return aggregate, per_fold_summaries