"""Configurable drift evidence thresholds.

Thresholds are explicit and recorded with every drift decision so a reviewer
can see exactly which bar a signal had to clear.  They are ATLAS research
defaults, not universal truths.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DriftThresholds:
    """Explicit, configurable drift evidence thresholds."""

    # Data drift
    psi_warn: float = 0.20
    psi_action: float = 0.25
    ks_warn: float = 0.15
    ks_action: float = 0.20
    mean_shift_warn: float = 0.8
    mean_shift_action: float = 1.0
    var_shift_warn: float = 1.5
    var_shift_action: float = 2.0
    missing_rate_warn: float = 0.03
    missing_rate_action: float = 0.05
    range_anomaly_warn: float = 0.03
    range_anomaly_action: float = 0.05

    # Concept drift
    adwin_warn: float = 0.05
    adwin_action: float = 0.08
    page_hinkley_warn: float = 4.0
    page_hinkley_action: float = 5.0
    error_rate_warn: float = 0.05
    error_rate_action: float = 0.10

    # Performance drift
    accuracy_drop_warn: float = 0.03
    accuracy_drop_action: float = 0.05
    brier_worsening_warn: float = 0.02
    brier_worsening_action: float = 0.05
    ece_worsening_warn: float = 0.03
    ece_worsening_action: float = 0.08

    # Calibration drift
    brier_deterioration_warn: float = 0.02
    brier_deterioration_action: float = 0.05
    log_loss_deterioration_warn: float = 0.10
    log_loss_deterioration_action: float = 0.20
    ece_change_warn: float = 0.03
    ece_change_action: float = 0.08

    # Regime drift
    regime_distribution_shift_warn: float = 0.10
    regime_distribution_shift_action: float = 0.15
    regime_transition_rate_warn: float = 0.15
    regime_transition_rate_action: float = 0.25

    # Sample sufficiency
    min_reference_samples: int = 30
    min_monitoring_samples: int = 30
    min_regime_samples: int = 10

    def severity_for(self, check: str, statistic: float) -> str:
        """Map a statistic to a severity string using warn/action thresholds."""
        warn = getattr(self, f"{check}_warn", None)
        action = getattr(self, f"{check}_action", None)
        if action is not None and statistic >= action:
            return "action"
        if warn is not None and statistic >= warn:
            return "warn"
        if statistic > 0:
            return "info"
        return "none"
