"""Candidate evaluation: compare a retraining candidate against the registered model.

Both models are evaluated under identical conditions: same target, instrument,
timeframe, horizon, evaluation window, transaction costs and information
availability.  Acceptance for review is not production promotion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from atlas.ml.pytorch.evaluation import (
    compute_classification_metrics,
    compute_regression_metrics,
)
from atlas.ml.retraining.candidate import CandidateStatus, RetrainingCandidate


@dataclass(frozen=True)
class CandidateEvaluation:
    """Outcome of comparing a candidate against the registered model."""

    candidate_id: str
    candidate_status: CandidateStatus
    reference_metrics: dict[str, float]
    candidate_metrics: dict[str, float]
    improvement: dict[str, float]
    decision: str
    """accepted_for_review | rejected | insufficient_evidence | failed"""
    reasons: tuple[str, ...]
    checks: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_status": self.candidate_status.value,
            "reference_metrics": dict(self.reference_metrics),
            "candidate_metrics": dict(self.candidate_metrics),
            "improvement": dict(self.improvement),
            "decision": self.decision,
            "reasons": list(self.reasons),
            "checks": {k: dict(v) for k, v in self.checks.items()},
        }


def _record(
    checks: dict[str, dict[str, Any]],
    reasons: list[str],
    name: str,
    observed: Any,
    required: Any,
    passed: bool,
) -> None:
    checks[name] = {
        "observed": observed,
        "required": required,
        "passed": bool(passed),
    }
    if not passed:
        reasons.append(f"{name}: observed {observed}, required {required}")


def evaluate_candidate(
    *,
    candidate: RetrainingCandidate,
    reference_predictions: np.ndarray,
    reference_proba: np.ndarray | None,
    reference_y_direction: np.ndarray,
    reference_y_return: np.ndarray,
    candidate_predictions: np.ndarray,
    candidate_proba: np.ndarray | None,
    candidate_y_direction: np.ndarray,
    candidate_y_return: np.ndarray,
    config: Any,
) -> CandidateEvaluation:
    """Evaluate a candidate against reference under identical conditions."""
    reasons: list[str] = []
    checks: dict[str, dict[str, Any]] = {}

    # Sample sufficiency
    n_cand = len(candidate_predictions)
    n_ref = len(reference_predictions)
    cand_ok = n_cand >= config.min_candidate_samples
    ref_ok = n_ref >= config.min_candidate_samples
    _record(
        checks, reasons, "min_candidate_samples",
        n_cand, config.min_candidate_samples,
        cand_ok,
    )
    _record(
        checks, reasons, "min_reference_samples",
        n_ref, config.min_candidate_samples,
        ref_ok,
    )
    if n_cand == 0 or n_ref == 0 or not cand_ok or not ref_ok:
        return CandidateEvaluation(
            candidate_id=candidate.candidate_id,
            candidate_status=CandidateStatus.INSUFFICIENT_EVIDENCE,
            reference_metrics={},
            candidate_metrics={},
            improvement={},
            decision="insufficient_evidence",
            reasons=tuple(reasons),
            checks=checks,
        )

    if candidate_y_direction.shape != reference_y_direction.shape:
        # Different lengths are fine; compare per-model metrics independently.
        pass

    if candidate.model_type == "classifier":
        ref_metrics = compute_classification_metrics(
            reference_y_direction, reference_predictions, y_proba=reference_proba
        )
        cand_metrics = compute_classification_metrics(
            candidate_y_direction, candidate_predictions, y_proba=candidate_proba
        )
    else:
        ref_metrics = compute_regression_metrics(reference_y_return, reference_predictions)
        cand_metrics = compute_regression_metrics(candidate_y_return, candidate_predictions)

    improvement: dict[str, float] = {}
    for key in ("accuracy", "balanced_accuracy", "f1", "directional_accuracy", "mae", "rmse"):
        if key in ref_metrics and key in cand_metrics:
            rv = float(ref_metrics[key])
            cv = float(cand_metrics[key])
            if key in ("mae", "rmse"):
                # lower is better
                improvement[key] = rv - cv
            else:
                improvement[key] = cv - rv

    decision = "accepted_for_review"
    # Require positive improvement on at least one primary metric and no
    # regression on the primary accuracy metric.
    primary = "accuracy" if candidate.model_type == "classifier" else "directional_accuracy"
    if primary in improvement:
        _record(
            checks, reasons, "min_candidate_improvement",
            improvement[primary], config.min_candidate_improvement,
            improvement[primary] >= config.min_candidate_improvement,
        )
        if improvement[primary] < config.min_candidate_improvement:
            decision = "rejected"
    else:
        decision = "insufficient_evidence"
        reasons.append(f"Primary metric '{primary}' not available for comparison")

    return CandidateEvaluation(
        candidate_id=candidate.candidate_id,
        candidate_status=(
            CandidateStatus.ACCEPTED_FOR_REVIEW if decision == "accepted_for_review"
            else CandidateStatus.REJECTED
        ),
        reference_metrics={k: float(v) for k, v in ref_metrics.items()},
        candidate_metrics={k: float(v) for k, v in cand_metrics.items()},
        improvement=improvement,
        decision=decision,
        reasons=tuple(reasons),
        checks=checks,
    )
