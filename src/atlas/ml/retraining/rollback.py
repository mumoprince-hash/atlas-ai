"""Rollback proposal for controlled retraining.

Preserves previous registered versions, model artifacts, calibration
artifacts, checksums and registry history.  A rollback proposal does not
automatically switch models in a way that can bypass registry eligibility
or RiskGate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RollbackProposal:
    """A proposal to roll back to a previous model version."""

    proposal_id: str
    model_id: str
    current_version: str
    target_version: str
    reason: str
    proposed_at: float
    status: str = "proposed"
    """proposed | approved | rejected | executed"""
    previous_artifact_path: str | None = None
    previous_artifact_checksum: str | None = None
    previous_calibration_artifact_id: str | None = None
    previous_calibration_checksum: str | None = None
    registry_snapshot: dict[str, Any] = field(default_factory=dict)
    approved_by: str | None = None
    approved_at: float | None = None
    executed_by: str | None = None
    executed_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "model_id": self.model_id,
            "current_version": self.current_version,
            "target_version": self.target_version,
            "reason": self.reason,
            "proposed_at": float(self.proposed_at),
            "status": self.status,
            "previous_artifact_path": self.previous_artifact_path,
            "previous_artifact_checksum": self.previous_artifact_checksum,
            "previous_calibration_artifact_id": self.previous_calibration_artifact_id,
            "previous_calibration_checksum": self.previous_calibration_checksum,
            "registry_snapshot": dict(self.registry_snapshot),
            "approved_by": self.approved_by,
            "approved_at": self.approved_at,
            "executed_by": self.executed_by,
            "executed_at": self.executed_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RollbackProposal:
        return cls(
            proposal_id=str(data["proposal_id"]),
            model_id=str(data["model_id"]),
            current_version=str(data["current_version"]),
            target_version=str(data["target_version"]),
            reason=str(data["reason"]),
            proposed_at=float(data.get("proposed_at", 0.0)),
            status=str(data.get("status", "proposed")),
            previous_artifact_path=data.get("previous_artifact_path"),
            previous_artifact_checksum=data.get("previous_artifact_checksum"),
            previous_calibration_artifact_id=data.get("previous_calibration_artifact_id"),
            previous_calibration_checksum=data.get("previous_calibration_checksum"),
            registry_snapshot=dict(data.get("registry_snapshot") or {}),
            approved_by=data.get("approved_by"),
            approved_at=data.get("approved_at"),
            executed_by=data.get("executed_by"),
            executed_at=data.get("executed_at"),
        )
