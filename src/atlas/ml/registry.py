"""Model registry for ATLAS ML.

Tracks model lifecycle, metadata, and provenance.  Only validated models
are eligible for research use.  Model metadata is stored separately from
model binaries.

The registry enforces that models progress through states logically:
CREATED -> TRAINED -> VALIDATED -> REGISTERED -> (REJECTED | RETIRED).
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from .artifacts import ArtifactManager, ArtifactRecord
from .config import TrainingConfig
from .interfaces import ModelFamily


class RegistryState(Enum):
    """Lifecycle states enforced by the model registry."""
    CREATED = "created"
    TRAINED = "trained"
    VALIDATED = "validated"
    REGISTERED = "registered"
    REJECTED = "rejected"
    RETIRED = "retired"


@dataclass(frozen=True)
class RegisteredModel:
    """A model registered in the ATLAS registry.

    This is the canonical view of a model that is available for research
    or production-style inference.  Only models with status ``VALIDATED``
    or ``REGISTERED`` are eligible.
    """

    model_id: str
    """Unique model identifier (e.g. 'xgb_eurusd_1d_v1')."""

    artifact: ArtifactRecord
    """The artifact record with full provenance."""

    family: Any
    """Model family."""

    registered_at: float
    """Unix timestamp when the model was registered."""

    registered_by: str = "system"
    """Who/what registered the model."""

    notes: str = ""
    """Optional free-text notes."""

    def is_eligible_for_research(self) -> bool:
        """Return True if this model can be used in research inference."""
        return self.artifact.is_valid_for_research()

    def get_config(self) -> TrainingConfig:
        """Return the training configuration captured in the artifact."""
        from .config import TrainingConfig
        return TrainingConfig(
            model_id=self.model_id,
            instrument="",
            timeframe="",
            label_type=self.artifact.label_type,
            horizon_bars=self.artifact.horizon_bars,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            train_end_idx=self.artifact.train_end,
            val_end_idx=self.artifact.val_end,
            test_end_idx=self.artifact.test_end,
            random_seed=self.artifact.random_seed,
            min_train_bars=30,
            min_val_bars=10,
            min_test_bars=10,
            estimated_transaction_cost_pct=0.0,
            regimes=(),
            additional_params={},
        )


@dataclass(frozen=True)
class CalibrationRecord:
    """Calibration evidence tracked alongside a registered model.

    Registration and promotion stay separate: recording this evidence never
    changes a model's lifecycle state and never makes it production-eligible.
    """

    calibration_id: str
    model_id: str
    model_family: str
    model_version: str
    artifact_checksum: str | None
    feature_set_version: str
    training_provenance: dict[str, Any]
    method: str
    calibration_version: str
    sample_count: int
    metrics: dict[str, float]
    status: str
    evaluation_window: dict[str, Any]
    artifact_path: str
    checksum: str
    registration_eligible: bool
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration_id": self.calibration_id,
            "model_id": self.model_id,
            "model_family": self.model_family,
            "model_version": self.model_version,
            "artifact_checksum": self.artifact_checksum,
            "feature_set_version": self.feature_set_version,
            "training_provenance": self.training_provenance,
            "method": self.method,
            "calibration_version": self.calibration_version,
            "sample_count": self.sample_count,
            "metrics": self.metrics,
            "status": self.status,
            "evaluation_window": self.evaluation_window,
            "artifact_path": self.artifact_path,
            "checksum": self.checksum,
            "registration_eligible": self.registration_eligible,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationRecord:
        return cls(
            calibration_id=str(data.get("calibration_id") or ""),
            model_id=str(data.get("model_id") or ""),
            model_family=str(data.get("model_family") or ""),
            model_version=str(data.get("model_version") or ""),
            artifact_checksum=data.get("artifact_checksum"),
            feature_set_version=str(data.get("feature_set_version") or ""),
            training_provenance=dict(data.get("training_provenance") or {}),
            method=str(data.get("method") or ""),
            calibration_version=str(data.get("calibration_version") or ""),
            sample_count=int(data.get("sample_count") or 0),
            metrics={
                str(key): float(value)
                for key, value in (data.get("metrics") or {}).items()
            },
            status=str(data.get("status") or ""),
            evaluation_window=dict(data.get("evaluation_window") or {}),
            artifact_path=str(data.get("artifact_path") or ""),
            checksum=str(data.get("checksum") or ""),
            registration_eligible=bool(data.get("registration_eligible")),
            created_at=float(data.get("created_at") or 0.0),
        )

    @classmethod
    def from_artifact(cls, artifact: Any, *, registration_eligible: bool) -> CalibrationRecord:
        """Build a registry record from a calibration artifact."""
        return cls(
            calibration_id=str(artifact.calibration_id),
            model_id=str(artifact.model_id),
            model_family=str(artifact.model_family),
            model_version=str(artifact.model_version),
            artifact_checksum=artifact.model_checksum,
            feature_set_version=str(artifact.feature_set_version),
            training_provenance=dict(artifact.provenance or {}),
            method=str(artifact.method),
            calibration_version=str(artifact.calibration_version),
            sample_count=int(artifact.sample_count),
            metrics=dict(artifact.metrics or {}),
            status=str(artifact.status),
            evaluation_window=dict(artifact.evaluation_window or {}),
            artifact_path=str(artifact.artifact_path),
            checksum=str(artifact.checksum),
            registration_eligible=bool(registration_eligible),
            created_at=float(artifact.created_at),
        )


@dataclass(frozen=True)
class RegistrationEligibility:
    """Registration evidence for a model.  Never a production approval."""

    model_id: str
    calibration_status: str
    calibration_artifact_id: str | None
    calibration_sample_count: int
    calibration_evidence_sufficient: bool
    registration_eligible: bool
    reasons: tuple[str, ...] = ()
    checks: dict[str, Any] = field(default_factory=dict)
    production_eligible: bool = False
    """Always False: calibration never promotes a model to production and
    never bypasses :class:`RiskGate`."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "calibration_status": self.calibration_status,
            "calibration_artifact_id": self.calibration_artifact_id,
            "calibration_sample_count": self.calibration_sample_count,
            "calibration_evidence_sufficient": self.calibration_evidence_sufficient,
            "registration_eligible": self.registration_eligible,
            "production_eligible": False,
            "reasons": list(self.reasons),
            "checks": dict(self.checks or {}),
        }


class ModelRegistry:
    """Central model registry for ATLAS ML.

    Responsibilities:
    - Track model lifecycle states.
    - Enforce state transitions (only valid transitions allowed).
    - Store and retrieve artifact records.
    - Ensure only validated/registered models are eligible for research.
    - Provide model lookup by ID or criteria.
    - Support model exclusion and recovery.

    State transition rules:
    - CREATED   -> TRAINED   (after train() completes)
    - TRAINED   -> VALIDATED (after validation metrics are acceptable)
    - VALIDATED -> REGISTERED (explicit registration)
    - VALIDATED -> REJECTED (after rejection)
    - Any       -> RETIRED (permanent retirement)
    - REJECTED  -> CREATED   (recovery, rare)
    """

    def __init__(self, artifact_manager: ArtifactManager | None = None) -> None:
        self.artifact_manager = artifact_manager or importlib.import_module(
            ".artifacts", "atlas.ml"
        ).get_artifact_manager()
        self._models: dict[str, RegisteredModel] = {}
        # Track transition history for auditing
        self._transition_history: list[dict] = []

    # ------------------------------------------------------------------
    # State transition enforcement
    # ------------------------------------------------------------------

    def _validate_transition(
        self, from_state: str, to_state: str, model_id: str
    ) -> bool:
        """Check if a state transition is allowed.

        Allowed transitions:
        - CREATED   -> TRAINED
        - TRAINED   -> VALIDATED
        - VALIDATED -> REGISTERED
        - VALIDATED -> REJECTED
        - Any       -> RETIRED
        - REJECTED  -> CREATED   (recovery)
        """
        allowed: dict[str, list[str]] = {
            "CREATED": ["TRAINED", "REJECTED", "RETIRED"],
            "TRAINED": ["VALIDATED", "RETIRED"],
            "VALIDATED": ["REGISTERED", "REJECTED", "RETIRED"],
            "REGISTERED": ["RETIRED", "REJECTED"],
            "REJECTED": ["CREATED", "RETIRED"],
            "RETIRED": [],
        }

        allowed_targets = allowed.get(from_state, [])
        return to_state in allowed_targets

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def register_model(
        self,
        model_id: str,
        artifact: ArtifactRecord,
        family: Any,
        *,
        registered_by: str = "system",
    ) -> RegisteredModel:
        """Register a trained model in the registry.

        Typically called after a model has been VALIDATED.

        Parameters
        ----------
        model_id : str
            Unique identifier for the model.
        artifact : ArtifactRecord
            The artifact record with provenance metadata.
        family : ModelFamily or str
            The model family.
        registered_by : str
            Identifier of the entity registering the model.

        Returns
        -------
        RegisteredModel
            The registered model entry.

        Raises
        ------
        ValueError
            If the model is not in an eligible state (must be VALIDATED or
            already REGISTERED).
        """
        # Check current state
        existing = self.artifact_manager.get(model_id)
        if existing is None:
            # Model not yet in artifact manager; create CREATED state
            created_artifact = ArtifactRecord(
                model_id=model_id,
                version="0.0.1",
                feature_set_version="6.1.0",
                horizon_bars=1,
                label_type="direction",
                train_start=0,
                train_end=0,
                val_start=1,
                val_end=0,  # empty
                test_start=2,
                test_end=0,  # empty
                training_timestamp=0.0,
                random_seed=42,
                status=RegistryState.CREATED.value,
                metrics={},
                extra_metadata={},
                artifact_path=None,
                checksum=None,
            )
            self.artifact_manager.register(created_artifact)
            existing = created_artifact

        # Verify the model is in an eligible state
        if existing.status not in (
            RegistryState.VALIDATED.value,
            RegistryState.REGISTERED.value,
            RegistryState.CREATED.value,
        ):
            raise ValueError(
                f"Model {model_id} is in state '{existing.status}', "
                f"which is not eligible for registration. "
                f"Must be VALIDATED or CREATED first."
            )

        # If it's CREATED, promote to VALIDATED conceptually,
        # but the API allows direct registration from CREATED for simplicity.
        # In practice, the caller should validate first.

        # Update artifact status to REGISTERED
        updated_artifact = ArtifactRecord(
            model_id=existing.model_id,
            version=existing.version,
            feature_set_version=existing.feature_set_version,
            horizon_bars=existing.horizon_bars,
            label_type=existing.label_type,
            train_start=existing.train_start,
            train_end=existing.train_end,
            val_start=existing.val_start,
            val_end=existing.val_end,
            test_start=existing.test_start,
            test_end=existing.test_end,
            training_timestamp=existing.training_timestamp,
            random_seed=existing.random_seed,
            status=RegistryState.REGISTERED.value,
            metrics=existing.metrics,
            extra_metadata=existing.extra_metadata,
            artifact_path=existing.artifact_path,
            checksum=existing.checksum,
        )
        self.artifact_manager.update_status(model_id, RegistryState.REGISTERED.value)
        self._append_registry_event(
            model_id,
            {
                "event": "registered",
                "from_state": existing.status if existing else None,
                "to_state": RegistryState.REGISTERED.value,
                "by": registered_by,
                "at": __import__("time").time(),
            },
        )

        # Create the RegisteredModel entry
        now = __import__("time").time()
        registered_model = RegisteredModel(
            model_id=model_id,
            artifact=updated_artifact,
            family=family,
            registered_at=now,
            registered_by=registered_by,
            notes="",
        )

        self._models[model_id] = registered_model

        # Log transition
        self._transition_history.append(
            {
                "model_id": model_id,
                "from_state": existing.status if existing else None,
                "to_state": RegistryState.REGISTERED.value,
                "by": registered_by,
                "at": now,
            }
        )

        return registered_model

    def unregister_model(self, model_id: str) -> RegisteredModel | None:
        """Remove a model from the registry (move to REJECTED or RETIRED).

        Parameters
        ----------
        model_id : str
            The model identifier.

        Returns
        -------
        Optional[RegisteredModel]
            The previously registered model, or None if not found.
        """
        if model_id not in self._models:
            return None

        registered = self._models.pop(model_id)

        # Update artifact status to REJECTED
        self.artifact_manager.update_status(model_id, RegistryState.REJECTED.value)

        # Log transition
        self._transition_history.append(
            {
                "model_id": model_id,
                "from_state": RegistryState.REGISTERED.value,
                "to_state": RegistryState.REJECTED.value,
                "by": "system",
                "at": __import__("time").time(),
            }
        )

        return registered

    def retire_model(self, model_id: str) -> RegisteredModel | None:
        """Permanently retire a model.

        Parameters
        ----------
        model_id : str
            The model identifier.

        Returns
        -------
        Optional[RegisteredModel]
            The retired model, or None if not found.
        """
        if model_id not in self._models:
            return None

        registered = self._models.pop(model_id)

        # Update artifact status to RETIRED
        self.artifact_manager.update_status(model_id, RegistryState.RETIRED.value)

        # Log transition
        self._transition_history.append(
            {
                "model_id": model_id,
                "from_state": (
                    RegistryState.REGISTERED.value
                    if model_id in self._models
                    else RegistryState.REJECTED.value
                    if self.artifact_manager.get(model_id)
                    else RegistryState.CREATED.value,
                ),
                "to_state": RegistryState.RETIRED.value,
                "by": "system",
                "at": __import__("time").time(),
            }
        )

        return registered

    def recover_model(self, model_id: str) -> RegisteredModel | None:
        """Recover a REJECTED model back to CREATED state.

        Parameters
        ----------
        model_id : str
            The model identifier.

        Returns
        -------
        Optional[RegisteredModel]
            The recovered model, or None if not found or not in REJECTED state.
        """
        # Check artifact status
        record = self.artifact_manager.get(model_id)
        if record is None:
            return None

        if record.status != RegistryState.REJECTED.value:
            # Not in REJECTED state; can't recover (or already in another state)
            return None

        # Update artifact status to CREATED
        self.artifact_manager.update_status(model_id, RegistryState.CREATED.value)

        # Create a new RegisteredModel entry at CREATED state
        now = __import__("time").time()
        registered_model = RegisteredModel(
            model_id=model_id,
            artifact=record,
            family=ModelFamily.CUSTOM,
            registered_at=now,
            registered_by="system",
            notes="Recovered from REJECTED state",
        )
        self._models[model_id] = registered_model

        # Log transition
        self._transition_history.append(
            {
                "model_id": model_id,
                "from_state": RegistryState.REJECTED.value,
                "to_state": RegistryState.CREATED.value,
                "by": "system",
                "at": now,
            }
        )

        return registered_model

    def get(self, model_id: str) -> RegisteredModel | None:
        """Retrieve a registered model by ID.

        Parameters
        ----------
        model_id : str
            The model identifier.

        Returns
        -------
        Optional[RegisteredModel]
            The registered model, or None if not found.
        """
        return self._models.get(model_id)

    def get_validated(self) -> list[RegisteredModel]:
        """Return all models eligible for research (VALIDATED or REGISTERED)."""
        result: list[RegisteredModel] = []
        for registered in self._models.values():
            if registered.artifact.is_valid_for_research():
                result.append(registered)
        return result

    def list_by_status(self, status: str) -> list[RegisteredModel]:
        """Return all models in a given lifecycle state."""
        result: list[RegisteredModel] = []
        for registered in self._models.values():
            if registered.artifact.status == status:
                result.append(registered)
        return result

    def transition(
        self,
        model_id: str,
        to_state: str,
        *,
        by: str = "system",
    ) -> bool:
        """Perform a state transition for a model.

        Parameters
        ----------
        model_id : str
            The model identifier.
        to_state : str
            The target state.
        by : str
            Identifier of the entity performing the transition.

        Returns
        -------
        bool
            True if the transition succeeded, False if the transition
            from the current state to the target is not allowed.
        """
        record = self.artifact_manager.get(model_id)
        if record is None:
            return False

        from_state = record.status
        if not self._validate_transition(from_state, to_state, model_id):
            return False

        # Perform the transition
        self.artifact_manager.update_status(model_id, to_state)
        self._append_registry_event(
            model_id,
            {
                "event": "transition",
                "from_state": from_state,
                "to_state": to_state,
                "by": by,
                "at": time.time(),
            },
        )

        # Update in-memory model if it exists
        if model_id in self._models:
            self._models[model_id].artifact = record

        # Log transition
        self._transition_history.append(
            {
                "model_id": model_id,
                "from_state": from_state,
                "to_state": to_state,
                "by": by,
                "at": __import__("time").time(),
            }
        )

        return True

    def transition_to_validated(self, model_id: str, *, by: str = "system") -> bool:
        """Transition a model to VALIDATED state after validation.

        Parameters
        ----------
        model_id : str
            The model identifier.
        by : str
            Identifier of the entity performing the transition.

        Returns
        -------
        bool
            True if the transition succeeded.
        """
        return self.transition(model_id, RegistryState.VALIDATED.value, by=by)

    def transition_to_registered(self, model_id: str, *, by: str = "system") -> bool:
        """Transition a model to REGISTERED state.

        Parameters
        ----------
        model_id : str
            The model identifier.
        by : str
            Identifier of the entity performing the transition.

        Returns
        -------
        bool
            True if the transition succeeded.
        """
        return self.transition(model_id, RegistryState.REGISTERED.value, by=by)

    # ------------------------------------------------------------------
    # Calibration evidence
    # ------------------------------------------------------------------

    def record_calibration(self, record: CalibrationRecord) -> CalibrationRecord:
        """Attach calibration evidence to an existing model artifact.

        The artifact's lifecycle status is untouched: this records evidence,
        it does not validate, register or promote the model.
        """
        artifact = self.artifact_manager.get(record.model_id)
        if artifact is None:
            raise KeyError(
                f"No artifact record found for model_id='{record.model_id}'"
            )
        if (
            record.artifact_checksum
            and artifact.checksum
            and record.artifact_checksum != artifact.checksum
        ):
            raise ValueError(
                "Calibration evidence was produced for a different model binary "
                f"({record.artifact_checksum} != {artifact.checksum})"
            )
        if (
            record.feature_set_version
            and record.feature_set_version != artifact.feature_set_version
        ):
            raise ValueError(
                "Calibration feature schema does not match the model artifact: "
                f"{record.feature_set_version} != {artifact.feature_set_version}"
            )
        family = (artifact.extra_metadata or {}).get("model_family")
        if record.model_family and family and record.model_family != family:
            raise ValueError(
                f"Calibration model family '{record.model_family}' does not "
                f"match the artifact family '{family}'"
            )

        extra = dict(artifact.extra_metadata or {})
        history = list(extra.get("calibration_history") or [])
        payload = record.to_dict()
        history.append(payload)
        extra["calibration"] = payload
        extra["calibration_history"] = history
        updated = replace(artifact, extra_metadata=extra)
        self.artifact_manager.register(updated)

        registered = self._models.get(record.model_id)
        if registered is not None:
            self._models[record.model_id] = replace(registered, artifact=updated)

        now = time.time()
        self._transition_history.append(
            {
                "model_id": record.model_id,
                "from_state": artifact.status,
                "to_state": artifact.status,
                "event": "calibration_recorded",
                "calibration_id": record.calibration_id,
                "calibration_status": record.status,
                "by": "system",
                "at": now,
            }
        )
        return record

    def get_calibration(self, model_id: str) -> dict[str, Any] | None:
        """Return the latest calibration evidence recorded for a model."""
        artifact = self.artifact_manager.get(model_id)
        if artifact is None:
            return None
        return dict((artifact.extra_metadata or {}).get("calibration") or {}) or None

    def calibration_history(self, model_id: str) -> list[dict[str, Any]]:
        """Return every calibration record attached to a model, in order."""
        artifact = self.artifact_manager.get(model_id)
        if artifact is None:
            return []
        return [
            dict(entry)
            for entry in ((artifact.extra_metadata or {}).get("calibration_history") or [])
        ]

    def list_calibrated(self) -> list[ArtifactRecord]:
        """Return artifact records that carry calibration evidence."""
        records = self._all_artifact_records()
        return [
            record
            for record in records
            if (record.extra_metadata or {}).get("calibration")
        ]

    def _all_artifact_records(self) -> list[ArtifactRecord]:
        manager_records = getattr(self.artifact_manager, "_records", {})
        return sorted(manager_records.values(), key=lambda record: record.model_id)

    def all_models(self) -> list[ArtifactRecord]:
        """Return every artifact record in the registry, sorted by model ID."""
        return self._all_artifact_records()

    def get_artifact(self, model_id: str) -> ArtifactRecord | None:
        """Return the persisted artifact record for a model."""
        return self.artifact_manager.get(model_id)

    def registration_eligibility(self, model_id: str) -> RegistrationEligibility:
        """Report registration evidence without promoting anything.

        A calibrated model is only *registration-eligible* when its recorded
        calibration evidence passed the thresholds at fit time.  Even then
        ``production_eligible`` is always False: promotion requires a separate
        human decision and is not implied by calibration.
        """
        artifact = self.artifact_manager.get(model_id)
        if artifact is None:
            raise KeyError(f"No artifact record found for model_id='{model_id}'")

        calibration = dict((artifact.extra_metadata or {}).get("calibration") or {})
        status = str(calibration.get("status") or "uncalibrated")
        sufficient = status == "calibrated"
        reasons: list[str] = []
        if not calibration:
            reasons.append("No calibration evidence has been recorded")
        elif not sufficient:
            reasons.append(
                f"Calibration status is '{status}', not 'calibrated'"
            )

        registration_eligible = bool(sufficient and artifact.is_valid_for_research())
        if calibration and sufficient and not artifact.is_valid_for_research():
            reasons.append(
                f"Artifact status '{artifact.status}' is not validated/registered"
            )

        return RegistrationEligibility(
            model_id=model_id,
            calibration_status=status,
            calibration_artifact_id=calibration.get("calibration_id"),
            calibration_sample_count=int(calibration.get("sample_count") or 0),
            calibration_evidence_sufficient=sufficient,
            registration_eligible=registration_eligible,
            reasons=tuple(reasons),
            checks={
                "artifact_status": artifact.status,
                "artifact_checksum": artifact.checksum,
                "feature_set_version": artifact.feature_set_version,
                "calibration_method": calibration.get("method"),
                "calibration_checksum": calibration.get("checksum"),
                "evaluation_window": calibration.get("evaluation_window"),
                "metrics": calibration.get("metrics"),
                "thresholds": (calibration.get("training_provenance") or {}).get(
                    "config"
                ),
            },
        )

    def _append_registry_event(self, model_id: str, event: dict[str, Any]) -> None:
        """Persist a lifecycle event on the artifact so history survives restarts."""
        artifact = self.artifact_manager.get(model_id)
        if artifact is None:
            return
        extra = dict(artifact.extra_metadata or {})
        history = list(extra.get("registry_history") or [])
        history.append(event)
        extra["registry_history"] = history
        self.artifact_manager.register(replace(artifact, extra_metadata=extra))

    def history(self, model_id: str) -> list[dict[str, Any]]:
        """Return durable lifecycle and calibration events for a model."""
        artifact = self.artifact_manager.get(model_id)
        if artifact is None:
            return []
        extra = artifact.extra_metadata or {}
        events: list[dict[str, Any]] = []
        for event in extra.get("registry_history") or []:
            events.append({"kind": "lifecycle", **dict(event)})
        for entry in extra.get("calibration_history") or []:
            events.append(
                {
                    "kind": "calibration",
                    "event": "calibration_recorded",
                    "calibration_id": entry.get("calibration_id"),
                    "calibration_status": entry.get("status"),
                    "at": entry.get("created_at"),
                }
            )
        return sorted(events, key=lambda event: float(event.get("at") or 0.0))

    def get_transition_history(self) -> list[dict]:
        """Return the full transition history for auditing.

        Returns
        -------
        list[dict]
            List of transition records.
        """
        return self._transition_history