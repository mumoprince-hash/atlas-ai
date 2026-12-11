"""Regime and segment diagnostics for probability calibration.

ATLAS must not fit a separate calibrator for every slice of the data merely
because slicing is possible.  These helpers measure calibration quality per
instrument, timeframe, regime, horizon and confidence range, attach the
sample count to every group, and state plainly when a group is too small to
support a conclusion.  They never create calibrators.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from .evaluator import evaluate_probabilities
from .interfaces import CalibrationConfig, CalibrationError

Record = dict[str, Any]


def _group_key(record: Record, key: str) -> str:
    if key == "confidence_range":
        raise KeyError("Use confidence_range_diagnostics for confidence ranges")
    value = record.get(key)
    return "unknown" if value is None or value == "" else str(value)


def _evaluate_records(
    records: Sequence[Record],
    config: CalibrationConfig,
    *,
    min_group_samples: int,
) -> dict[str, Any]:
    if not records:
        return {
            "n_samples": 0,
            "class_counts": {},
            "sufficient": False,
            "reason": "no samples in this group",
            "metrics_raw": {},
            "metrics_calibrated": None,
            "improvement": {},
        }

    y = np.array([int(record["y"]) for record in records], dtype=int)
    raw = np.array([record["raw_proba"] for record in records], dtype=float)
    calibrated_present = all(
        record.get("calibrated_proba") is not None for record in records
    )

    reason: str | None = None
    if len(records) < min_group_samples:
        reason = (
            f"only {len(records)} sample(s); minimum for a group claim is "
            f"{min_group_samples}"
        )

    metrics_raw = evaluate_probabilities(raw, y, n_bins=config.n_bins)
    metrics_calibrated: dict[str, Any] | None = None
    improvement: dict[str, float] = {}
    if calibrated_present:
        calibrated = np.array(
            [record["calibrated_proba"] for record in records], dtype=float
        )
        metrics_calibrated = evaluate_probabilities(
            calibrated, y, n_bins=config.n_bins
        )
        for metric in (
            "brier_score",
            "log_loss",
            "expected_calibration_error",
            "maximum_calibration_error",
        ):
            improvement[metric] = float(
                metrics_raw[metric] - metrics_calibrated[metric]
            )

    if reason is None:
        classes = metrics_raw["class_counts"]
        if len(classes) < 2:
            reason = "only one observed class in this group"
        elif any(int(count) < config.min_samples_per_class for count in classes.values()):
            reason = (
                "at least one class has fewer than "
                f"{config.min_samples_per_class} samples"
            )

    return {
        "n_samples": len(records),
        "class_counts": metrics_raw["class_counts"],
        "sufficient": reason is None,
        "reason": reason or "sufficient samples",
        "metrics_raw": metrics_raw,
        "metrics_calibrated": metrics_calibrated,
        "improvement": improvement,
    }


def breakdown(
    records: Sequence[Record],
    key: str,
    *,
    config: CalibrationConfig | None = None,
    min_group_samples: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Group calibration records by ``key`` and report per-group evidence."""
    config = config or CalibrationConfig()
    minimum = (
        config.min_evaluation_samples
        if min_group_samples is None
        else int(min_group_samples)
    )
    groups: dict[str, list[Record]] = {}
    for record in records:
        groups.setdefault(_group_key(record, key), []).append(record)
    return {
        group: _evaluate_records(group_records, config, min_group_samples=minimum)
        for group, group_records in sorted(groups.items())
    }


def confidence_range_diagnostics(
    records: Sequence[Record],
    *,
    config: CalibrationConfig | None = None,
    thresholds: Iterable[float] = (0.5, 0.6, 0.7, 0.8, 0.9),
    min_group_samples: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Report calibration quality by predicted-confidence range."""
    config = config or CalibrationConfig()
    minimum = (
        config.min_evaluation_samples
        if min_group_samples is None
        else int(min_group_samples)
    )
    edges = [0.0, *sorted(float(value) for value in thresholds), 1.0001]

    groups: dict[str, list[Record]] = {}
    for record in records:
        calibrated = record.get("calibrated_proba")
        source = calibrated if calibrated is not None else record["raw_proba"]
        confidence = float(np.max(np.asarray(source, dtype=float)))
        for lower, upper in itertools.pairwise(edges):
            if lower <= confidence < upper:
                label = f"{lower:.2f}-{min(upper, 1.0):.2f}"
                groups.setdefault(label, []).append(record)
                break
    return {
        group: _evaluate_records(group_records, config, min_group_samples=minimum)
        for group, group_records in sorted(groups.items())
    }


def should_fit_regime_calibrator(
    n_samples: int,
    config: CalibrationConfig | None = None,
) -> tuple[bool, str]:
    """Decide whether a regime has enough evidence for its own calibrator.

    A regime-specific calibrator needs at least the general calibration
    minimum.  Even then this helper only says the sample is large enough for
    the question to be asked; it does not fit anything.
    """
    config = config or CalibrationConfig()
    if n_samples < config.min_calibration_samples:
        return False, (
            f"{n_samples} sample(s) is below the {config.min_calibration_samples} "
            "required to fit a regime-specific calibrator"
        )
    return True, (
        f"{n_samples} sample(s) meets the general calibration minimum; "
        "a regime-specific calibrator still needs an independent evaluation "
        "window before it can be trusted"
    )


def calibration_report(
    records: Sequence[Record],
    *,
    config: CalibrationConfig | None = None,
    min_group_samples: int | None = None,
) -> dict[str, Any]:
    """Assemble segmentation diagnostics for one evaluation window.

    Records are dictionaries with ``y``, ``raw_proba``, optional
    ``calibrated_proba``, and the segmentation keys ``instrument``,
    ``timeframe``, ``regime`` and ``horizon_bars``.
    """
    config = config or CalibrationConfig()
    if not records:
        raise CalibrationError("calibration_report requires at least one record")

    report: dict[str, Any] = {"n_samples": len(records)}
    for key, name in (
        ("instrument", "by_instrument"),
        ("timeframe", "by_timeframe"),
        ("regime", "by_regime"),
        ("horizon_bars", "by_horizon"),
    ):
        if any(record.get(key) is not None for record in records):
            report[name] = breakdown(
                records,
                key,
                config=config,
                min_group_samples=min_group_samples,
            )
    report["by_confidence_range"] = confidence_range_diagnostics(
        records, config=config, min_group_samples=min_group_samples
    )

    regime_groups = report.get("by_regime") or {}
    regime_recommendations = {
        regime: {
            "n_samples": group["n_samples"],
            "sufficient": group["sufficient"],
            "reason": group["reason"],
            "fit_regime_specific_calibrator": should_fit_regime_calibrator(
                group["n_samples"], config
            )[0],
            "recommendation": should_fit_regime_calibrator(
                group["n_samples"], config
            )[1],
        }
        for regime, group in regime_groups.items()
    }
    report["regime_calibration_policy"] = {
        "policy": (
            "Regime-specific calibrators are not fitted automatically. "
            "Insufficient regime samples are reported, never silently pooled "
            "or used to justify a separate calibrator."
        ),
        "regimes": regime_recommendations,
    }
    return report


def records_from_arrays(
    raw_proba: np.ndarray,
    y: np.ndarray,
    *,
    calibrated_proba: np.ndarray | None = None,
    instrument: str = "unknown",
    timeframe: str = "unknown",
    regime: str = "unknown",
    horizon_bars: int = 1,
) -> list[Record]:
    """Build diagnostic records from aligned arrays."""
    raw_proba = np.asarray(raw_proba, dtype=float)
    y = np.asarray(y, dtype=int)
    if len(raw_proba) != len(y):
        raise CalibrationError("raw_proba and y must be aligned")
    calibrated = (
        None if calibrated_proba is None else np.asarray(calibrated_proba, dtype=float)
    )
    if calibrated is not None and len(calibrated) != len(y):
        raise CalibrationError("calibrated_proba and y must be aligned")

    records: list[Record] = []
    for index in range(len(y)):
        records.append(
            {
                "y": int(y[index]),
                "raw_proba": raw_proba[index].tolist(),
                "calibrated_proba": (
                    None if calibrated is None else calibrated[index].tolist()
                ),
                "instrument": instrument,
                "timeframe": timeframe,
                "regime": regime,
                "horizon_bars": int(horizon_bars),
            }
        )
    return records


def group_summary_rows(report: dict[str, Any], section: str) -> list[tuple[str, int, bool]]:
    """Flatten a report section into ``(group, n_samples, sufficient)`` rows."""
    return [
        (group, int(payload["n_samples"]), bool(payload["sufficient"]))
        for group, payload in (report.get(section) or {}).items()
    ]


__all__ = [
    "Record",
    "breakdown",
    "calibration_report",
    "confidence_range_diagnostics",
    "group_summary_rows",
    "records_from_arrays",
    "should_fit_regime_calibrator",
]
