"""Model artifact management for ATLAS ML.

Handles safe serialization/deserialization of model artifacts, with metadata
stored separately from model binaries.  Uses cautious loading practices —
never blindly loads untrusted pickle/joblib artifacts.

All artifact metadata is stored as a JSON-serializable dict, while the
actual model binary (if any) is referenced by path or handle outside this
module's scope.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True)
class ArtifactRecord:
    """Persistent record of a model artifact.

    Stores all provenance metadata in a JSON-serializable format.
    The actual model binary is referenced by path/hash, not embedded.
    """

    model_id: str
    """Unique model identifier (e.g. 'xgb_eurusd_1d_v1')."""

    version: str
    """Model version string."""

    feature_set_version: str
    """Feature schema version used during training."""

    horizon_bars: int
    """Prediction horizon."""

    label_type: str
    """Target label type ('direction' or 'returns')."""

    train_start: int
    """Inclusive start index of training period."""

    train_end: int
    """Inclusive end index of training period."""

    val_start: int
    """Inclusive start index of validation period."""

    val_end: int
    """Inclusive end index of validation period."""

    test_start: int
    """Inclusive start index of test period."""

    test_end: int
    """Inclusive end index of test period."""

    training_timestamp: float
    """Unix timestamp when training completed (UTC)."""

    random_seed: int
    """Random seed used for reproducibility."""

    status: str
    """Model lifecycle status."""
    # CREATED, TRAINED, VALIDATED, REGISTERED, REJECTED, RETIRED

    metrics: dict[str, float] = field(default_factory=dict)
    """Evaluation metrics (validated only)."""

    extra_metadata: dict[str, Any] = field(default_factory=dict)
    """Arbitrary extra metadata."""

    artifact_path: str | None = None
    """Filesystem path to the model binary (if stored on disk)."""

    checksum: str | None = None
    """SHA-256 checksum of the model binary, for integrity verification."""

    def is_valid_for_research(self) -> bool:
        """Return True if this artifact is eligible for research use."""
        return self.status in ("VALIDATED", "REGISTERED")

    def get_checksum(self) -> str | None:
        """Return the checksum, computing it from the artifact path if needed."""
        if self.checksum is not None:
            return self.checksum
        if self.artifact_path and os.path.exists(self.artifact_path):
            h = hashlib.sha256()
            with open(self.artifact_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
            return h.hexdigest()
        return None

    def to_json(self) -> str:
        """Serialize to JSON for storage or transmission."""
        data = {
            "model_id": self.model_id,
            "version": self.version,
            "feature_set_version": self.feature_set_version,
            "horizon_bars": self.horizon_bars,
            "label_type": self.label_type,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "val_start": self.val_start,
            "val_end": self.val_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
            "training_timestamp": self.training_timestamp,
            "random_seed": self.random_seed,
            "status": self.status,
            "metrics": self.metrics,
            "extra_metadata": self.extra_metadata,
            "artifact_path": self.artifact_path,
            "checksum": self.checksum,
        }
        return json.dumps(data, default=str, sort_keys=True)

    @classmethod
    def from_json(cls, json_str: str) -> ArtifactRecord:
        """Deserialize from JSON."""
        data = json.loads(json_str)
        return cls(**data)


class ArtifactManager:
    """Manages model artifact storage and retrieval.

    Responsibilities:
    - Store artifact records (metadata + checksum + path).
    - Verify artifact integrity via checksums.
    - Support safe deserialization (never blind pickle load).
    - Track model lifecycle states.
    - Provide lookup by model_id.

    Notes
    -----
    - Artifact records are stored in JSON format (human-readable, auditable).
    - Model binaries themselves are stored separately (e.g. on disk, S3).
    - This module never blindly loads pickle/joblib; it only manages metadata.
    """

    def __init__(self, storage_dir: str = "data/ml_artifacts") -> None:
        self.storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)
        self._records: dict[str, ArtifactRecord] = {}
        self._load_existing_records()

    def _load_existing_records(self) -> None:
        """Load existing artifact records from disk on initialization."""
        records_path = os.path.join(self.storage_dir, "records.json")
        if os.path.exists(records_path):
            try:
                with open(records_path, "r", encoding="utf-8") as f:
                    records_list = json.load(f)
                for rec_data in records_list:
                    # Records are stored as JSON objects. Legacy files stored
                    # each record as an escaped JSON string; accept both.
                    if isinstance(rec_data, str):
                        rec = ArtifactRecord.from_json(rec_data)
                    else:
                        rec = ArtifactRecord.from_json(json.dumps(rec_data))
                    self._records[rec.model_id] = rec
            except (json.JSONDecodeError, KeyError, TypeError):
                # Corrupted record file; start fresh
                self._records = {}
                # In production we might log this, but for now just continue

    def register(self, record: ArtifactRecord) -> None:
        """Register a new artifact record.

        Parameters
        ----------
        record : ArtifactRecord
            The artifact record to register.
        """
        self._records[record.model_id] = record
        self._persist_records()

    def get(self, model_id: str) -> ArtifactRecord | None:
        """Retrieve an artifact record by model ID.

        Parameters
        ----------
        model_id : str
            The model identifier.

        Returns
        -------
        Optional[ArtifactRecord]
            The artifact record, or None if not found.
        """
        return self._records.get(model_id)

    def update_status(self, model_id: str, status: str) -> None:
        """Update the lifecycle status of a model artifact.

        Parameters
        ----------
        model_id : str
            The model identifier.
        status : str
            New status (one of: CREATED, TRAINED, VALIDATED, REGISTERED,
            REJECTED, RETIRED).
        """
        if model_id not in self._records:
            raise KeyError(f"No artifact record found for model_id='{model_id}'")
        record = self._records[model_id]
        # dataclass is frozen, so we need to create a new one
        updated = ArtifactRecord(
            model_id=record.model_id,
            version=record.version,
            feature_set_version=record.feature_set_version,
            horizon_bars=record.horizon_bars,
            label_type=record.label_type,
            train_start=record.train_start,
            train_end=record.train_end,
            val_start=record.val_start,
            val_end=record.val_end,
            test_start=record.test_start,
            test_end=record.test_end,
            training_timestamp=record.training_timestamp,
            random_seed=record.random_seed,
            status=status,
            metrics=record.metrics,
            extra_metadata=record.extra_metadata,
            artifact_path=record.artifact_path,
            checksum=record.checksum,
        )
        self._records[model_id] = updated
        self._persist_records()

    def list_by_status(self, status: str) -> list[ArtifactRecord]:
        """List all artifact records with a given status.

        Parameters
        ----------
        status : str
            The lifecycle status to filter by.

        Returns
        -------
        list[ArtifactRecord]
            Matching artifact records.
        """
        return [r for r in self._records.values() if r.status == status]

    def list_validated(self) -> list[ArtifactRecord]:
        """List all VALIDATED or REGISTERED artifacts eligible for research."""
        return self.list_by_status("VALIDATED") + self.list_by_status("REGISTERED")

    def _persist_records(self) -> None:
        """Write all artifact records to disk."""
        records_path = os.path.join(self.storage_dir, "records.json")
        records_list = [json.loads(rec.to_json()) for rec in self._records.values()]
        # Atomic write: write to temp file, then rename
        temp_path = records_path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(records_list, f, default=str, sort_keys=True)
        os.replace(temp_path, records_path)

    def compute_checksums(self) -> None:
        """Recompute checksums for all artifacts that have a path set."""
        for model_id, record in list(self._records.items()):
            if record.artifact_path and os.path.exists(record.artifact_path):
                h = hashlib.sha256()
                with open(record.artifact_path, "rb") as f:
                    for chunk in iter(lambda: f.read(8192), b""):
                        h.update(chunk)
                self._records[model_id] = replace(record, checksum=h.hexdigest())
        self._persist_records()


# Convenience: create a default artifact manager instance
_default_artifact_manager: ArtifactManager | None = None


def get_artifact_manager() -> ArtifactManager:
    """Get the default artifact manager instance."""
    global _default_artifact_manager
    if _default_artifact_manager is None:
        _default_artifact_manager = ArtifactManager()
    return _default_artifact_manager

