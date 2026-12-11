"""Retraining candidate: a model trained in response to drift evidence.

A candidate is created from a retraining proposal, trained on historical
data under chronological constraints, and evaluated against the currently
registered model under identical conditions.  Acceptance for review is not
production promotion.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any


class CandidateStatus(str, Enum):
    """Lifecycle status of a retraining candidate."""

    PROPOSED = "proposed"
    """A retraining proposal has been created; no training yet."""
    TRAINING = "training"
    """The candidate is currently being trained."""
    TRAINED = "trained"
    """Training completed; awaiting evaluation."""
    ACCEPTED_FOR_REVIEW = "accepted_for_review"
    """The candidate passed evaluation and is accepted for review (not promotion)."""
    REJECTED = "rejected"
    """The candidate did not meet the comparison thresholds."""
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    """Not enough reliable evidence to accept or reject."""
    FAILED = "failed"
    """Training or evaluation failed."""


@dataclass(frozen=True)
class RetrainingCandidate:
    """A candidate model produced by controlled retraining."""

    candidate_id: str
    model_id: str
    architecture: str
    model_type: str
    instrument: str
    timeframe: str
    horizon_bars: int
    status: CandidateStatus
    created_at: float
    trained_at: float | None = None
    evaluated_at: float | None = None
    artifact_path: str | None = None
    artifact_checksum: str | None = None
    calibration_artifact_id: str | None = None
    reference_model_id: str | None = None
    training_window: tuple[int, int] | None = None
    validation_window: tuple[int, int] | None = None
    holdout_window: tuple[int, int] | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    comparison: dict[str, Any] = field(default_factory=dict)
    rejection_reason: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "model_id": self.model_id,
            "architecture": self.architecture,
            "model_type": self.model_type,
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "horizon_bars": int(self.horizon_bars),
            "status": self.status.value,
            "created_at": float(self.created_at),
            "trained_at": self.trained_at,
            "evaluated_at": self.evaluated_at,
            "artifact_path": self.artifact_path,
            "artifact_checksum": self.artifact_checksum,
            "calibration_artifact_id": self.calibration_artifact_id,
            "reference_model_id": self.reference_model_id,
            "training_window": list(self.training_window) if self.training_window else None,
            "validation_window": list(self.validation_window) if self.validation_window else None,
            "holdout_window": list(self.holdout_window) if self.holdout_window else None,
            "metrics": dict(self.metrics),
            "comparison": dict(self.comparison),
            "rejection_reason": self.rejection_reason,
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RetrainingCandidate:
        return cls(
            candidate_id=str(data["candidate_id"]),
            model_id=str(data["model_id"]),
            architecture=str(data["architecture"]),
            model_type=str(data.get("model_type", "classifier")),
            instrument=str(data["instrument"]),
            timeframe=str(data["timeframe"]),
            horizon_bars=int(data.get("horizon_bars", 1)),
            status=CandidateStatus(str(data.get("status", CandidateStatus.PROPOSED.value))),
            created_at=float(data.get("created_at", 0.0)),
            trained_at=data.get("trained_at"),
            evaluated_at=data.get("evaluated_at"),
            artifact_path=data.get("artifact_path"),
            artifact_checksum=data.get("artifact_checksum"),
            calibration_artifact_id=data.get("calibration_artifact_id"),
            reference_model_id=data.get("reference_model_id"),
            training_window=tuple(int(v) for v in data["training_window"]) if data.get("training_window") else None,
            validation_window=tuple(int(v) for v in data["validation_window"]) if data.get("validation_window") else None,
            holdout_window=tuple(int(v) for v in data["holdout_window"]) if data.get("holdout_window") else None,
            metrics={str(k): float(v) for k, v in (data.get("metrics") or {}).items()},
            comparison=dict(data.get("comparison") or {}),
            rejection_reason=data.get("rejection_reason"),
            provenance=dict(data.get("provenance") or {}),
        )

    def with_status(self, status: CandidateStatus, **changes: Any) -> RetrainingCandidate:
        updated = replace(self, status=status, **changes)
        return updated
