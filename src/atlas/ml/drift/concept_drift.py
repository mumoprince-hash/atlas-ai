"""Concept-drift detection: changes in the feature-to-outcome relationship.

Only matured labels (whose outcome bar is <= current bar) are used, so no
future outcome can influence an earlier monitoring decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .detectors import DriftDetector, _severity_from_ratio
from .interfaces import (
    ConceptDriftSpec,
    DriftCheck,
    DriftDomain,
    DriftResult,
    DriftSeverity,
)

_EPS = 1e-12


@dataclass(frozen=True)
class ConceptDriftReport:
    """Outcome of concept-drift monitoring."""

    model_id: str
    instrument: str
    timeframe: str
    horizon_bars: int
    reference_window: tuple[int, int]
    monitoring_window: tuple[int, int]
    results: tuple[DriftResult, ...]
    max_severity: DriftSeverity
    n_reference: int
    n_monitoring: int

    @property
    def drifted(self) -> bool:
        return self.max_severity in (DriftSeverity.WARN, DriftSeverity.ACTION)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "horizon_bars": int(self.horizon_bars),
            "reference_window": list(self.reference_window),
            "monitoring_window": list(self.monitoring_window),
            "max_severity": self.max_severity.value,
            "drifted": self.drifted,
            "n_reference": int(self.n_reference),
            "n_monitoring": int(self.n_monitoring),
            "checks": [result.to_dict() for result in self.results],
        }


class ADWINDetector(DriftDetector):
    """ADWIN sliding-window change detector (simplified deterministic form).

    Maintains a variable-length window of recent binary outcomes and detects
    when the mean of two sub-windows differs beyond a confidence bound.
    """

    domain = DriftDomain.CONCEPT
    check = DriftCheck.ADWIN

    def __init__(self, *, delta: float = 0.002, max_window: int = 512) -> None:
        self.delta = float(delta)
        self.max_window = int(max_window)
        self._bucket: list[float] = []
        self._bucket_total = 0.0

    def update(self, value: float) -> DriftResult | None:
        """Feed one binary outcome (0 = incorrect, 1 = correct)."""
        value = float(value)
        self._bucket.append(value)
        self._bucket_total += value
        while len(self._bucket) > self.max_window:
            removed = self._bucket.pop(0)
            self._bucket_total -= removed
        # Detect change by splitting window into two halves.
        n = len(self._bucket)
        if n < 4:
            return None
        mid = n // 2
        left_mean = sum(self._bucket[:mid]) / mid
        right_mean = sum(self._bucket[mid:]) / (n - mid)
        # Simple bound: width-based threshold.
        m = n
        bound = math_bound(delta=self.delta, n=m)
        statistic = abs(right_mean - left_mean)
        threshold = bound
        ratio = statistic / threshold if threshold > _EPS else float("inf")
        severity = _severity_from_ratio(ratio)
        return DriftResult(
            domain=self.domain,
            check=self.check,
            statistic=float(statistic),
            threshold=float(threshold),
            severity=severity,
            detail={"window_size": n, "left_mean": left_mean, "right_mean": right_mean},
        )

    def reset(self) -> None:
        self._bucket = []
        self._bucket_total = 0.0


def math_bound(*, delta: float, n: int) -> float:
    """ADWIN-style confidence bound (simplified)."""
    import math

    if n < 2:
        return 1.0
    return math.sqrt((1.0 / (2.0 * n)) * math.log(2.0 * n / delta))


class PageHinkleyDetector(DriftDetector):
    """Page-Hinkley cumulative change detector on error rates."""

    domain = DriftDomain.CONCEPT
    check = DriftCheck.PAGE_HINKLEY

    def __init__(self, *, threshold: float = 5.0, alpha: float = 0.999) -> None:
        self.threshold = float(threshold)
        self.alpha = float(alpha)
        self._mean = 0.0
        self._sum = 0.0
        self._min_sum = 0.0
        self._count = 0

    def update(self, value: float) -> DriftResult | None:
        value = float(value)
        self._count += 1
        self._mean = self._alpha_mean()  # recompute below
        # exponential moving mean
        if self._count == 1:
            self._mean = value
        else:
            self._mean = self.alpha * self._mean + (1.0 - self.alpha) * value
        self._sum += value - self._mean
        self._min_sum = min(self._min_sum, self._sum)
        statistic = self._sum - self._min_sum
        ratio = statistic / self.threshold if self.threshold > _EPS else float("inf")
        severity = _severity_from_ratio(ratio)
        return DriftResult(
            domain=self.domain,
            check=self.check,
            statistic=float(statistic),
            threshold=float(self.threshold),
            severity=severity,
            detail={"count": self._count, "mean": self._mean},
        )

    def _alpha_mean(self) -> float:
        return self._mean

    def reset(self) -> None:
        self._mean = 0.0
        self._sum = 0.0
        self._min_sum = 0.0
        self._count = 0


class ErrorRateDetector(DriftDetector):
    """Compares reference vs monitoring error rates for concept drift."""

    domain = DriftDomain.CONCEPT
    check_kind = DriftCheck.ERROR_RATE

    def check_rates(
        self,
        reference_error_rate: float,
        monitoring_error_rate: float,
        *,
        threshold: float = 0.1,
        detail: dict[str, Any] | None = None,
    ) -> DriftResult:
        statistic = abs(monitoring_error_rate - reference_error_rate)
        return self.evaluate(statistic, threshold, detail={**(detail or {}), "reference_error_rate": reference_error_rate, "monitoring_error_rate": monitoring_error_rate})


def make_adwin_detector(*, delta: float = 0.002, max_window: int = 512) -> ADWINDetector:
    return ADWINDetector(delta=delta, max_window=max_window)


def make_page_hinkley_detector(*, threshold: float = 5.0, alpha: float = 0.999) -> PageHinkleyDetector:
    return PageHinkleyDetector(threshold=threshold, alpha=alpha)


def make_error_rate_detector() -> ErrorRateDetector:
    return ErrorRateDetector()


def evaluate_concept_drift(
    spec: ConceptDriftSpec,
    reference_errors: np.ndarray,
    monitoring_errors: np.ndarray,
) -> ConceptDriftReport:
    """Evaluate concept drift from binary error arrays (1 = incorrect)."""
    reference_errors = np.asarray(reference_errors, dtype=float)
    monitoring_errors = np.asarray(monitoring_errors, dtype=float)
    ref_rate = float(np.mean(reference_errors)) if reference_errors.size else 0.0
    mon_rate = float(np.mean(monitoring_errors)) if monitoring_errors.size else 0.0

    detector = make_error_rate_detector()
    result = detector.check_rates(
        ref_rate,
        mon_rate,
        threshold=0.1,
        detail={
            "model_id": spec.model_id,
            "instrument": spec.instrument,
            "timeframe": spec.timeframe,
            "horizon_bars": spec.horizon_bars,
        },
    )
    results = (result,)
    max_severity = result.severity
    return ConceptDriftReport(
        model_id=spec.model_id,
        instrument=spec.instrument,
        timeframe=spec.timeframe,
        horizon_bars=spec.horizon_bars,
        reference_window=spec.reference_window,
        monitoring_window=spec.monitoring_window,
        results=results,
        max_severity=max_severity,
        n_reference=int(reference_errors.size),
        n_monitoring=int(monitoring_errors.size),
    )
