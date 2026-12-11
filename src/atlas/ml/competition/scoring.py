"""Transparent, configurable competitor scoring.

Scores combine predictive quality, calibration quality, risk-adjusted
performance, drawdown and stability into a weighted score. Component scores
and weights are exposed so no weak performance is hidden behind a composite.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .configuration import CompetitionConfig


@dataclass(frozen=True)
class ScoredCompetitor:
    """A competitor with its score breakdown."""

    competitor_id: str
    family: str
    score: float
    components: dict[str, float]
    n_samples: int
    evidence_sufficient: bool
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "competitor_id": self.competitor_id,
            "family": self.family,
            "score": float(self.score),
            "components": dict(self.components),
            "n_samples": self.n_samples,
            "evidence_sufficient": self.evidence_sufficient,
            "reasons": list(self.reasons),
        }


def _safe(value, default=0.0):
    try:
        v = float(value)
        if math.isnan(v):
            return default
        return v
    except (TypeError, ValueError):
        return default


def _sigmoid(x):
    return 1.0 / (1.0 + np_exp(-x))


def np_exp(x):
    import math

    return math.exp(x)


def score_competitors(
    metrics_list,
    *,
    config: CompetitionConfig | None = None,
) -> list[ScoredCompetitor]:
    """Score a list of CompetitorMetrics transparently.

    Component scores (all in [0, 1] where higher is better):
    - predictive: accuracy / directional accuracy / r-squared blend
    - calibration: inverse of expected calibration error + brier
    - risk: sharpe / max drawdown / profit factor blend
    - stability: inverse of metric dispersion across folds (placeholder)
    """
    config = config or CompetitionConfig()
    scored: list[ScoredCompetitor] = []

    for m in metrics_list:
        components: dict[str, float] = {}

        # --- Predictive quality ---
        clf = m.classification
        reg = m.regression
        pred_components = []
        pred_weights = []
        if clf.get("accuracy") is not None:
            pred_components.append(_safe(clf["accuracy"]))
            pred_weights.append(0.4)
        if clf.get("directional_accuracy") is not None:
            pred_components.append(_safe(clf["directional_accuracy"]))
            pred_weights.append(0.4)
        if clf.get("balanced_accuracy") is not None:
            pred_components.append(_safe(clf["balanced_accuracy"]))
            pred_weights.append(0.2)
        if reg.get("r_squared") is not None:
            pred_components.append(max(0.0, _safe(reg["r_squared"])))
            pred_weights.append(0.5)
        if reg.get("directional_accuracy") is not None:
            pred_components.append(_safe(reg["directional_accuracy"]))
            pred_weights.append(0.5)
        predictive = (
            sum(c * w for c, w in zip(pred_components, pred_weights))
            / sum(pred_weights)
            if pred_weights
            else 0.0
        )
        components["predictive"] = float(predictive)

        # --- Calibration quality ---
        cal_components = []
        cal_weights = []
        ece = _safe(clf.get("expected_calibration_error"))
        brier = _safe(clf.get("brier_score"))
        if ece is not None:
            cal_components.append(max(0.0, 1.0 - min(ece * 2.0, 1.0)))
            cal_weights.append(0.5)
        if brier is not None:
            cal_components.append(max(0.0, 1.0 - min(brier * 2.0, 1.0)))
            cal_weights.append(0.5)
        calibration = (
            sum(c * w for c, w in zip(cal_components, cal_weights))
            / sum(cal_weights)
            if cal_weights
            else 0.0
        )
        components["calibration"] = float(calibration)

        # --- Risk-adjusted performance ---
        ca = m.cost_aware
        risk_components = []
        risk_weights = []
        sharpe = _safe(ca.get("sharpe"))
        if sharpe is not None:
            risk_components.append(_sigmoid(sharpe))
            risk_weights.append(0.4)
        max_dd = _safe(ca.get("max_drawdown"))
        if max_dd is not None:
            risk_components.append(max(0.0, 1.0 - min(max_dd * 2.0, 1.0)))
            risk_weights.append(0.3)
        pf = _safe(ca.get("profit_factor"))
        if pf is not None and pf != float("inf"):
            risk_components.append(min(1.0, max(0.0, (pf - 0.5) / 1.5)))
            risk_weights.append(0.3)
        risk = (
            sum(c * w for c, w in zip(risk_components, risk_weights))
            / sum(risk_weights)
            if risk_weights
            else 0.0
        )
        components["risk"] = float(risk)

        # --- Stability ---
        # Placeholder: single-slice stability defaults to neutral until
        # multi-fold robustness results are available.
        stability = 0.5
        components["stability"] = float(stability)

        # --- Composite score ---
        weights = {
            "predictive": config.predictive_weight,
            "calibration": config.calibration_weight,
            "risk": config.risk_weight,
            "stability": config.stability_weight,
        }
        total_weight = sum(weights.values()) or 1.0
        score = sum(
            components[k] * (weights[k] / total_weight) for k in components
        )

        # --- Evidence sufficiency ---
        evidence_reasons = []
        evidence_sufficient = True
        if m.n_samples < config.min_test_samples:
            evidence_sufficient = False
            evidence_reasons.append(
                f"insufficient samples: {m.n_samples} < {config.min_test_samples}"
            )
        if clf.get("expected_calibration_error") is None and clf.get("brier_score") is None:
            # Not necessarily insufficient, but note lack of calibration evidence
            pass
        # Threshold checks
        if (
            config.min_accuracy_improvement is not None
            and clf.get("accuracy") is not None
            and clf["accuracy"] < config.min_accuracy_improvement
        ):
            evidence_sufficient = False
            evidence_reasons.append(
                f"accuracy {clf['accuracy']:.4f} below minimum "
                f"{config.min_accuracy_improvement}"
            )
        if (
            config.min_sharpe is not None
            and ca.get("sharpe") is not None
            and ca["sharpe"] < config.min_sharpe
        ):
            evidence_sufficient = False
            evidence_reasons.append(
                f"sharpe {ca['sharpe']:.3f} below minimum {config.min_sharpe}"
            )

        scored_entry = ScoredCompetitor(
            competitor_id=m.competitor_id,
            family=m.family,
            score=float(score),
            components=components,
            n_samples=m.n_samples,
            evidence_sufficient=evidence_sufficient,
            reasons=tuple(evidence_reasons),
        )
        scored.append(scored_entry)

    scored.sort(key=lambda s: s.score, reverse=True)
    return scored


def rank_competitors(scored: list[ScoredCompetitor]) -> list[ScoredCompetitor]:
    """Return competitors ranked by score (highest first).

    Does not declare an overall winner unless evidence is sufficient.
    """
    return sorted(scored, key=lambda s: s.score, reverse=True)


def best_competitor(scored: list[ScoredCompetitor]) -> ScoredCompetitor | None:
    """Return the top competitor only if evidence is sufficient.

    Returns None when no competitor has sufficient evidence -- no model is
    silently declared the winner on weak evidence.
    """
    eligible = [s for s in scored if s.evidence_sufficient]
    if not eligible:
        return None
    return eligible[0]
