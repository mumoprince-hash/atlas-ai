"""Data-drift monitoring over feature distributions.

Compares reference and monitoring windows per feature using PSI, KS,
mean/variance shift, missing-rate and range-anomaly detectors.  Windows are
row-index based and must not overlap in a way that lets future data influence
the reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .detectors import (
    KSTestDetector,
    MeanShiftDetector,
    MissingRateDetector,
    PSIDetector,
    RangeAnomalyDetector,
    VarianceShiftDetector,
)
from .interfaces import (
    DataDriftSpec,
    DriftCheck,
    DriftResult,
    DriftSeverity,
)

_ALL_DETECTORS = (
    ("psi", lambda: PSIDetector(), DriftCheck.PSI),
    ("ks", lambda: KSTestDetector(), DriftCheck.KS),
    ("mean_shift", lambda: MeanShiftDetector(), DriftCheck.MEAN_SHIFT),
    ("var_shift", lambda: VarianceShiftDetector(), DriftCheck.VAR_SHIFT),
    ("missing_rate", lambda: MissingRateDetector(), DriftCheck.MISSING_RATE),
    ("range_anomaly", lambda: RangeAnomalyDetector(), DriftCheck.RANGE_ANOMALY),
)


@dataclass(frozen=True)
class FeatureDriftReport:
    """Per-feature drift results."""

    feature_name: str
    results: tuple[DriftResult, ...]
    max_severity: DriftSeverity

    @property
    def drifted(self) -> bool:
        return self.max_severity in (DriftSeverity.WARN, DriftSeverity.ACTION)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "max_severity": self.max_severity.value,
            "drifted": self.drifted,
            "checks": [result.to_dict() for result in self.results],
        }


@dataclass(frozen=True)
class DataDriftReport:
    """Complete data-drift report for one instrument/timeframe."""

    instrument: str
    timeframe: str
    reference_window: tuple[int, int]
    monitoring_window: tuple[int, int]
    features: tuple[FeatureDriftReport, ...]
    max_severity: DriftSeverity
    n_features: int

    @property
    def drifted(self) -> bool:
        return self.max_severity in (DriftSeverity.WARN, DriftSeverity.ACTION)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "reference_window": list(self.reference_window),
            "monitoring_window": list(self.monitoring_window),
            "max_severity": self.max_severity.value,
            "drifted": self.drifted,
            "n_features": int(self.n_features),
            "features": [feature.to_dict() for feature in self.features],
        }


def scan_feature_drift(
    reference: np.ndarray,
    current: np.ndarray,
    feature_names: tuple[str, ...],
    *,
    spec: DataDriftSpec,
) -> DataDriftReport:
    """Scan all features for drift between reference and current windows.

    ``reference`` and ``current`` are 2D arrays with shape
    (n_rows, n_features) aligned to ``feature_names``.  NaN/inf values are
    treated as missing for the missing-rate detector and excluded where
    appropriate for other detectors.
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.ndim != 2 or current.ndim != 2:
        raise ValueError("reference and current must be 2-dimensional")
    if reference.shape[1] != current.shape[1]:
        raise ValueError("reference and current must have the same feature count")
    if len(feature_names) != reference.shape[1]:
        raise ValueError("feature_names length must match column count")

    reports: list[FeatureDriftReport] = []
    max_severity = DriftSeverity.NONE
    for col_index, name in enumerate(feature_names):
        ref_col = reference[:, col_index]
        cur_col = current[:, col_index]
        feature_results: list[DriftResult] = []
        for _, factory, check in _ALL_DETECTORS:
            detector = factory()
            if detector.check_kind is not check:  # pragma: no cover - defensive
                continue
            # Only detectors with check_distributions are used here.
            if not hasattr(detector, "check_distributions"):
                continue
            result = detector.check_distributions(  # type: ignore[attr-defined]
                ref_col,
                cur_col,
                threshold=_threshold_for(detector.check_kind),
                detail={"feature_name": name},
            )
            feature_results.append(result)
            if result.severity.value in ("warn", "action"):
                pass
        feature_max = max((r.severity for r in feature_results), key=_severity_rank)
        reports.append(
            FeatureDriftReport(
                feature_name=name,
                results=tuple(feature_results),
                max_severity=feature_max,
            )
        )
        if feature_max.value in ("warn", "action") and _severity_rank(feature_max) > _severity_rank(max_severity):
            max_severity = feature_max

    return DataDriftReport(
        instrument=spec.instrument,
        timeframe=spec.timeframe,
        reference_window=spec.reference_window,
        monitoring_window=spec.monitoring_window,
        features=tuple(reports),
        max_severity=max_severity,
        n_features=len(feature_names),
    )


def _threshold_for(check: DriftCheck) -> float:
    defaults = {
        DriftCheck.PSI: 0.25,
        DriftCheck.KS: 0.2,
        DriftCheck.MEAN_SHIFT: 1.0,
        DriftCheck.VAR_SHIFT: 2.0,
        DriftCheck.MISSING_RATE: 0.05,
        DriftCheck.RANGE_ANOMALY: 0.05,
    }
    return float(defaults.get(check, 0.1))


def _severity_rank(severity: DriftSeverity) -> int:
    return {
        DriftSeverity.NONE: 0,
        DriftSeverity.INFO: 1,
        DriftSeverity.WARN: 2,
        DriftSeverity.ACTION: 3,
    }.get(severity, 0)
