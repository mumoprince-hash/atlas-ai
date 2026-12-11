"""Drift detector base class and concrete statistical detectors.

All detectors are deterministic NumPy implementations.  They operate on
already-aligned feature/label arrays and never access future information.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .interfaces import DriftCheck, DriftDomain, DriftResult, DriftSeverity

_EPS = 1e-12


def _severity_from_ratio(ratio: float, warn: float = 1.5, action: float = 2.5) -> DriftSeverity:
    """Map a statistic/threshold ratio to a severity."""
    if ratio >= action:
        return DriftSeverity.ACTION
    if ratio >= warn:
        return DriftSeverity.WARN
    if ratio >= 1.0:
        return DriftSeverity.INFO
    return DriftSeverity.NONE


def _bound(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


class DriftDetector:
    """Base class for drift detectors.

    Subclasses implement :meth:`evaluate` and return a :class:`DriftResult`.
    """

    domain: DriftDomain
    check_kind: DriftCheck

    def evaluate(
        self, statistic: float, threshold: float, *, detail: dict[str, Any] | None = None
    ) -> DriftResult:
        """Evaluate a statistic against a threshold."""
        ratio = statistic / threshold if threshold > _EPS else float("inf")
        severity = _severity_from_ratio(ratio)
        return DriftResult(
            domain=self.domain,
            check=self.check_kind,
            statistic=float(statistic),
            threshold=float(threshold),
            severity=severity,
            detail=dict(detail or {}),
        )


# ---------------------------------------------------------------------------
# Population Stability Index (PSI)
# ---------------------------------------------------------------------------


def _psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index between expected and actual distributions."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if expected.size == 0 or actual.size == 0:
        return 0.0
    # Build quantile-based bins from the reference (expected) distribution.
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    breaks = np.quantile(expected, quantiles)
    breaks = np.unique(breaks)
    if breaks.size < 2:
        return 0.0
    expected_counts = np.histogram(expected, bins=breaks)[0]
    actual_counts = np.histogram(actual, bins=breaks)[0]
    expected_pct = np.where(expected_counts == 0, _EPS, expected_counts / expected_counts.sum())
    actual_pct = np.where(actual_counts == 0, _EPS, actual_counts / actual_counts.sum())
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


class PSIDetector(DriftDetector):
    """Population Stability Index detector for data drift."""

    domain = DriftDomain.DATA
    check_kind = DriftCheck.PSI

    def __init__(self, *, n_bins: int = 10) -> None:
        self.n_bins = int(n_bins)

    def check_distributions(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        *,
        threshold: float = 0.25,
        detail: dict[str, Any] | None = None,
    ) -> DriftResult:
        statistic = _psi(reference, current, n_bins=self.n_bins)
        return self.evaluate(statistic, threshold, detail={**(detail or {}), "n_bins": self.n_bins})


def make_psi_detector(*, n_bins: int = 10) -> PSIDetector:
    return PSIDetector(n_bins=n_bins)


# ---------------------------------------------------------------------------
# Kolmogorov-Smirnov detector
# ---------------------------------------------------------------------------


def _ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (max CDF difference)."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.size == 0 or current.size == 0:
        return 0.0
    combined = np.sort(np.unique(np.concatenate([reference, current])))
    if combined.size == 0:
        return 0.0
    ref_cdf = np.searchsorted(np.sort(reference), combined, side="right") / reference.size
    cur_cdf = np.searchsorted(np.sort(current), combined, side="right") / current.size
    return float(np.max(np.abs(ref_cdf - cur_cdf)))


class KSTestDetector(DriftDetector):
    """Kolmogorov-Smirnov two-sample distribution detector."""

    domain = DriftDomain.DATA
    check_kind = DriftCheck.KS

    def check_distributions(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        *,
        threshold: float = 0.2,
        detail: dict[str, Any] | None = None,
    ) -> DriftResult:
        statistic = _ks_statistic(reference, current)
        return self.evaluate(statistic, threshold, detail={**(detail or {}), "n_reference": int(reference.size), "n_current": int(current.size)})


def make_ks_detector() -> KSTestDetector:
    return KSTestDetector()


# ---------------------------------------------------------------------------
# Feature mean / variance shift detectors
# ---------------------------------------------------------------------------


class MeanShiftDetector(DriftDetector):
    """Detects shifts in feature mean relative to reference spread."""

    domain = DriftDomain.DATA
    check_kind = DriftCheck.MEAN_SHIFT

    def check_distributions(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        *,
        threshold: float = 1.0,
        detail: dict[str, Any] | None = None,
    ) -> DriftResult:
        reference = np.asarray(reference, dtype=float)
        current = np.asarray(current, dtype=float)
        if reference.size == 0 or current.size == 0:
            return self.evaluate(0.0, threshold, detail=detail)
        ref_mean = float(np.mean(reference))
        ref_std = float(np.std(reference)) or _EPS
        cur_mean = float(np.mean(current))
        statistic = abs(cur_mean - ref_mean) / ref_std
        return self.evaluate(statistic, threshold, detail={**(detail or {}), "reference_mean": ref_mean, "current_mean": cur_mean})


def make_mean_shift_detector() -> MeanShiftDetector:
    return MeanShiftDetector()


class VarianceShiftDetector(DriftDetector):
    """Detects shifts in feature variance relative to reference variance."""

    domain = DriftDomain.DATA
    check_kind = DriftCheck.VAR_SHIFT

    def check_distributions(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        *,
        threshold: float = 2.0,
        detail: dict[str, Any] | None = None,
    ) -> DriftResult:
        reference = np.asarray(reference, dtype=float)
        current = np.asarray(current, dtype=float)
        if reference.size == 0 or current.size == 0:
            return self.evaluate(0.0, threshold, detail=detail)
        ref_var = float(np.var(reference)) or _EPS
        cur_var = float(np.var(current))
        statistic = cur_var / ref_var if ref_var > _EPS else float("inf")
        return self.evaluate(statistic, threshold, detail={**(detail or {}), "reference_var": ref_var, "current_var": cur_var})


def make_variance_shift_detector() -> VarianceShiftDetector:
    return VarianceShiftDetector()


# ---------------------------------------------------------------------------
# Missing-value rate detector
# ---------------------------------------------------------------------------


class MissingRateDetector(DriftDetector):
    """Detects changes in the fraction of missing values."""

    domain = DriftDomain.DATA
    check_kind = DriftCheck.MISSING_RATE

    def check_distributions(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        *,
        threshold: float = 0.05,
        detail: dict[str, Any] | None = None,
    ) -> DriftResult:
        reference = np.asarray(reference, dtype=float)
        current = np.asarray(current, dtype=float)
        if reference.size == 0 or current.size == 0:
            return self.evaluate(0.0, threshold, detail=detail)
        ref_rate = float(np.mean(~np.isfinite(reference)))
        cur_rate = float(np.mean(~np.isfinite(current)))
        statistic = abs(cur_rate - ref_rate)
        return self.evaluate(statistic, threshold, detail={**(detail or {}), "reference_missing_rate": ref_rate, "current_missing_rate": cur_rate})


def make_missing_rate_detector() -> MissingRateDetector:
    return MissingRateDetector()


# ---------------------------------------------------------------------------
# Range anomaly detector
# ---------------------------------------------------------------------------


class RangeAnomalyDetector(DriftDetector):
    """Detects when current values fall outside the reference range."""

    domain = DriftDomain.DATA
    check_kind = DriftCheck.RANGE_ANOMALY

    def check_distributions(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        *,
        threshold: float = 0.05,
        detail: dict[str, Any] | None = None,
    ) -> DriftResult:
        reference = np.asarray(reference, dtype=float)
        current = np.asarray(current, dtype=float)
        if reference.size == 0 or current.size == 0:
            return self.evaluate(0.0, threshold, detail=detail)
        ref_min = float(np.min(reference))
        ref_max = float(np.max(reference))
        outside = int(np.count_nonzero((current < ref_min) | (current > ref_max)))
        statistic = outside / current.size if current.size else 0.0
        return self.evaluate(statistic, threshold, detail={**(detail or {}), "reference_min": ref_min, "reference_max": ref_max, "outside_count": outside})


def make_range_anomaly_detector() -> RangeAnomalyDetector:
    return RangeAnomalyDetector()
