"""Durable, checksum-verified calibration artifact persistence.

Calibrators are stored as plain JSON parameters — never pickle or joblib.
Metadata is stored in the same JSON document because it is small, auditable
and has no executable content.  Loading verifies:

* the file exists and has a JSON suffix,
* the artifact format version is supported,
* the recorded SHA-256 checksum matches the document content,
* the calibrator parameters restore cleanly,
* the model association (model ID, model checksum, feature schema, labels)
  matches the model being calibrated.

Only after all of that is a calibrator returned.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass, replace
from typing import Any

from atlas.ml.artifacts import ArtifactRecord

from .interfaces import (
    DEFAULT_LABELS,
    CalibrationArtifactError,
    CalibrationError,
    CalibrationMethod,
    CalibrationStatus,
)
from .isotonic import IsotonicCalibrator
from .sigmoid import SigmoidCalibrator

#: Version of the calibration artifact format written here.
CALIBRATION_FORMAT_VERSION = "1"

#: Separately versioned semantics of the calibration procedure.
CALIBRATION_VERSION = "1.0.0"

_ARTIFACT_SUFFIX = ".json"
_FORBIDDEN_SUFFIXES = (".pkl", ".pickle", ".joblib")


@dataclass(frozen=True)
class CalibrationArtifact:
    """Persisted calibration metadata plus calibrator parameters."""

    calibration_id: str
    model_id: str
    model_family: str
    model_version: str
    model_checksum: str | None
    method: str
    calibration_version: str
    feature_set_version: str
    feature_names: tuple[str, ...]
    labels: tuple[int, ...]
    instrument: str
    timeframe: str
    horizon_bars: int
    sample_count: int
    class_counts: dict[str, int]
    status: str
    eligible: bool
    metrics: dict[str, float]
    evaluation_window: dict[str, Any]
    plan: dict[str, Any]
    calibrator: dict[str, Any]
    provenance: dict[str, Any]
    created_at: float
    artifact_path: str = ""
    checksum: str = ""

    @property
    def is_usable(self) -> bool:
        return bool(self.eligible) and self.status == CalibrationStatus.CALIBRATED.value

    def payload(self) -> dict[str, Any]:
        """Canonical, checksum-covered content (no path, no checksum)."""
        return {
            "format_version": CALIBRATION_FORMAT_VERSION,
            "calibration_id": self.calibration_id,
            "model_id": self.model_id,
            "model_family": self.model_family,
            "model_version": self.model_version,
            "model_checksum": self.model_checksum,
            "method": self.method,
            "calibration_version": self.calibration_version,
            "feature_set_version": self.feature_set_version,
            "feature_names": list(self.feature_names),
            "labels": [int(label) for label in self.labels],
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "horizon_bars": int(self.horizon_bars),
            "sample_count": int(self.sample_count),
            "class_counts": {str(k): int(v) for k, v in self.class_counts.items()},
            "status": self.status,
            "eligible": bool(self.eligible),
            "metrics": {key: float(value) for key, value in self.metrics.items()},
            "evaluation_window": self.evaluation_window,
            "plan": self.plan,
            "calibrator": self.calibrator,
            "provenance": self.provenance,
            "created_at": float(self.created_at),
        }

    def to_dict(self) -> dict[str, Any]:
        document = self.payload()
        document["artifact_path"] = self.artifact_path
        document["checksum"] = self.checksum
        return document

    @classmethod
    def from_dict(cls, document: dict[str, Any]) -> CalibrationArtifact:
        try:
            return cls(
                calibration_id=str(document["calibration_id"]),
                model_id=str(document["model_id"]),
                model_family=str(document.get("model_family") or ""),
                model_version=str(document.get("model_version") or ""),
                model_checksum=document.get("model_checksum"),
                method=str(document["method"]),
                calibration_version=str(document.get("calibration_version") or ""),
                feature_set_version=str(document.get("feature_set_version") or ""),
                feature_names=tuple(str(name) for name in document.get("feature_names") or ()),
                labels=tuple(int(label) for label in document.get("labels") or ()),
                instrument=str(document.get("instrument") or ""),
                timeframe=str(document.get("timeframe") or ""),
                horizon_bars=int(document.get("horizon_bars") or 1),
                sample_count=int(document.get("sample_count") or 0),
                class_counts={
                    str(key): int(value)
                    for key, value in (document.get("class_counts") or {}).items()
                },
                status=str(document.get("status") or ""),
                eligible=bool(document.get("eligible")),
                metrics={
                    str(key): float(value)
                    for key, value in (document.get("metrics") or {}).items()
                },
                evaluation_window=dict(document.get("evaluation_window") or {}),
                plan=dict(document.get("plan") or {}),
                calibrator=dict(document.get("calibrator") or {}),
                provenance=dict(document.get("provenance") or {}),
                created_at=float(document.get("created_at") or 0.0),
                artifact_path=str(document.get("artifact_path") or ""),
                checksum=str(document.get("checksum") or ""),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CalibrationArtifactError(
                f"Malformed calibration artifact: {exc}"
            ) from None


# ---------------------------------------------------------------------------
# Checksums
# ---------------------------------------------------------------------------


def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_checksum(payload: dict[str, Any]) -> str:
    """Return the SHA-256 of the canonical JSON payload."""
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def calibrations_dir(storage_dir: str) -> str:
    path = os.path.join(storage_dir, "calibrations")
    os.makedirs(path, exist_ok=True)
    return path


def _artifact_path(storage_dir: str, calibration_id: str) -> str:
    return os.path.join(calibrations_dir(storage_dir), f"{calibration_id}{_ARTIFACT_SUFFIX}")


# ---------------------------------------------------------------------------
# Building artifacts
# ---------------------------------------------------------------------------


def build_calibration_artifact(
    result: Any,
    *,
    storage_dir: str,
    model_artifact: ArtifactRecord,
    calibration_id: str | None = None,
    calibration_version: str = CALIBRATION_VERSION,
    created_at: float | None = None,
) -> CalibrationArtifact:
    """Build a persistable artifact from a ``CalibrationFitResult``."""
    if result.calibrator is None:
        raise CalibrationError(
            "Cannot persist a calibration artifact without a fitted calibrator: "
            + "; ".join(result.eligibility.reasons or ("no evidence",))
        )

    extra = model_artifact.extra_metadata or {}
    evidence = result.evidence
    metrics: dict[str, float] = {}
    if evidence is not None:
        metrics.update(evidence.metrics_calibrated or {})
        for name, value in (evidence.improvement or {}).items():
            metrics[f"improvement_{name}"] = float(value)
        metrics.update(
            {
                f"raw_{name}": float(value)
                for name, value in (evidence.metrics_raw or {}).items()
            }
        )

    metadata = result.metadata or {}
    plan = metadata.get("plan") or result.plan.to_dict()
    provenance = {
        "created_at": created_at if created_at is not None else time.time(),
        "config": metadata.get("config") or {},
        "model_labels": metadata.get("model_labels") or [],
        "calibration_rows": metadata.get("calibration_decision_rows") or [],
        "calibration_class_counts": metadata.get("calibration_class_counts") or {},
        "evaluation_class_counts": metadata.get("evaluation_class_counts") or {},
        "leakage_checks": {
            "holdout_used_for_calibration": False,
            "validation_used_for_calibration": False,
            "calibration_precedes_evaluation": True,
        },
        "evaluation_rows": (evidence.evaluation_window.get("decision_rows") if evidence else None),
        "reliability_raw": list(evidence.reliability_raw) if evidence else [],
        "reliability_calibrated": list(evidence.reliability_calibrated) if evidence else [],
        "stability": dict(evidence.stability) if evidence else {},
        "eligibility": result.eligibility.to_dict(),
    }

    return CalibrationArtifact(
        calibration_id=calibration_id or f"cal_{model_artifact.model_id}_{uuid.uuid4().hex[:8]}",
        model_id=model_artifact.model_id,
        model_family=str(extra.get("model_family") or ""),
        model_version=model_artifact.version,
        model_checksum=model_artifact.checksum,
        method=result.calibrator.method.value,
        calibration_version=calibration_version,
        feature_set_version=model_artifact.feature_set_version,
        feature_names=tuple(str(name) for name in (extra.get("feature_names") or ())),
        labels=tuple(int(label) for label in result.calibrator.labels),
        instrument=str(extra.get("instrument") or ""),
        timeframe=str(extra.get("timeframe") or ""),
        horizon_bars=int(model_artifact.horizon_bars),
        # Count the predictions actually used to fit the calibrator; the
        # evaluation sample size lives in the evaluation metrics.
        sample_count=int(result.calibrator.n_samples),
        class_counts=dict(result.calibrator.class_counts or {}),
        status=result.status.value,
        eligible=result.eligibility.is_eligible,
        metrics=metrics,
        evaluation_window=dict(evidence.evaluation_window if evidence else {}),
        plan=plan,
        calibrator=result.calibrator.to_dict(),
        provenance=provenance,
        created_at=float(provenance["created_at"]),
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_calibration(artifact: CalibrationArtifact, storage_dir: str) -> CalibrationArtifact:
    """Write a calibration artifact atomically and return it with its checksum."""
    if not artifact.calibration_id:
        raise CalibrationError("calibration_id is required")
    for unsafe in _FORBIDDEN_SUFFIXES:
        if artifact.calibration_id.lower().endswith(unsafe):
            raise CalibrationError("Unsafe calibration artifact identifier")

    path = _artifact_path(storage_dir, artifact.calibration_id)
    checksum = compute_checksum(artifact.payload())
    persisted = replace(artifact, artifact_path=path, checksum=checksum)
    document = persisted.to_dict()

    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
    os.replace(tmp_path, path)
    return persisted


def verify_calibration_integrity(
    artifact: CalibrationArtifact,
) -> tuple[bool, str | None]:
    """Verify required fields and the document checksum."""
    for name in (
        "calibration_id",
        "model_id",
        "method",
        "calibration_version",
        "feature_set_version",
        "status",
    ):
        if not getattr(artifact, name, ""):
            return False, f"Missing required field: {name}"
    if artifact.method not in (CalibrationMethod.SIGMOID.value, CalibrationMethod.ISOTONIC.value):
        return False, f"Unsupported calibration method: {artifact.method}"
    if artifact.status not in (
        CalibrationStatus.CALIBRATED.value,
        CalibrationStatus.INSUFFICIENT_EVIDENCE.value,
    ):
        return False, f"Unsupported calibration status: {artifact.status}"
    if not artifact.checksum:
        return False, "Calibration artifact has no checksum"
    actual = compute_checksum(artifact.payload())
    if actual != artifact.checksum:
        return False, "Checksum mismatch — calibration artifact may be corrupted"
    return True, None


def _read_document(path: str) -> dict[str, Any]:
    for suffix in _FORBIDDEN_SUFFIXES:
        if path.lower().endswith(suffix):
            raise CalibrationArtifactError(
                "Refusing to load a calibration artifact with unsafe suffix "
                f"'{suffix}'. ATLAS only loads JSON calibration documents."
            )
    if not os.path.exists(path):
        raise CalibrationArtifactError(f"Calibration artifact not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationArtifactError(f"Cannot read calibration artifact: {exc}") from None
    if not isinstance(document, dict):
        raise CalibrationArtifactError("Calibration artifact is not a JSON object")
    recorded_format = document.get("format_version")
    if str(recorded_format) != CALIBRATION_FORMAT_VERSION:
        raise CalibrationArtifactError(
            f"Incompatible calibration format version {recorded_format!r}; "
            f"this ATLAS build supports {CALIBRATION_FORMAT_VERSION!r}"
        )
    return document


def load_calibration(
    calibration_id: str,
    storage_dir: str,
    *,
    expected_model_id: str | None = None,
    expected_model_checksum: str | None = None,
    expected_feature_set_version: str | None = None,
    expected_feature_names: list[str] | None = None,
    expected_labels: tuple[int, ...] | None = None,
) -> CalibrationArtifact:
    """Load and verify a calibration artifact, checking model association."""
    path = _artifact_path(storage_dir, calibration_id)
    document = _read_document(path)
    artifact = CalibrationArtifact.from_dict(document)
    is_valid, error = verify_calibration_integrity(artifact)
    if not is_valid:
        raise CalibrationArtifactError(error or "Calibration artifact is invalid")

    if expected_model_id is not None and artifact.model_id != expected_model_id:
        raise CalibrationArtifactError(
            f"Calibration artifact belongs to model '{artifact.model_id}', "
            f"not '{expected_model_id}'"
        )
    if (
        expected_model_checksum is not None
        and artifact.model_checksum is not None
        and artifact.model_checksum != expected_model_checksum
    ):
        raise CalibrationArtifactError(
            "Calibration artifact was fitted for a different model binary "
            "(checksum mismatch)"
        )
    if (
        expected_feature_set_version is not None
        and artifact.feature_set_version != expected_feature_set_version
    ):
        raise CalibrationArtifactError(
            f"Calibration feature schema '{artifact.feature_set_version}' does "
            f"not match expected '{expected_feature_set_version}'"
        )
    if (
        expected_feature_names is not None
        and artifact.feature_names
        and list(artifact.feature_names) != list(expected_feature_names)
    ):
        raise CalibrationArtifactError(
            "Calibration artifact feature names do not match the model schema"
        )
    if expected_labels is not None:
        unknown = sorted(set(artifact.labels) - set(expected_labels))
        if unknown:
            raise CalibrationArtifactError(
                f"Calibration artifact references labels {unknown} that the "
                f"model cannot emit ({expected_labels})"
            )
    return artifact


def build_calibrator(artifact: CalibrationArtifact) -> Any:
    """Restore a fitted calibrator object from artifact parameters."""
    payload = dict(artifact.calibrator or {})
    if artifact.method == CalibrationMethod.ISOTONIC.value:
        calibrator = IsotonicCalibrator.from_dict(payload)
    elif artifact.method == CalibrationMethod.SIGMOID.value:
        calibrator = SigmoidCalibrator.from_dict(payload)
    else:  # pragma: no cover - guarded during verification
        raise CalibrationArtifactError(
            f"Unsupported calibration method: {artifact.method}"
        )
    if tuple(calibrator.labels) != tuple(artifact.labels):
        raise CalibrationArtifactError(
            "Calibration artifact class encoding does not match its parameters: "
            f"{calibrator.labels} != {artifact.labels}"
        )
    return calibrator


def load_calibrator_for_model(
    calibration_id: str,
    storage_dir: str,
    model_artifact: ArtifactRecord,
) -> tuple[Any, CalibrationArtifact]:
    """Load a calibrator and verify it belongs to ``model_artifact``."""
    extra = model_artifact.extra_metadata or {}
    artifact = load_calibration(
        calibration_id,
        storage_dir,
        expected_model_id=model_artifact.model_id,
        expected_model_checksum=model_artifact.checksum,
        expected_feature_set_version=model_artifact.feature_set_version,
        expected_feature_names=[
            str(name) for name in (extra.get("feature_names") or [])
        ] or None,
        expected_labels=DEFAULT_LABELS,
    )
    calibrator = build_calibrator(artifact)
    return calibrator, artifact


def list_calibrations(storage_dir: str) -> list[CalibrationArtifact]:
    """List all readable calibration artifacts in a storage directory."""
    directory = calibrations_dir(storage_dir)
    artifacts: list[CalibrationArtifact] = []
    for name in sorted(os.listdir(directory)):
        if not name.endswith(_ARTIFACT_SUFFIX):
            continue
        try:
            artifacts.append(load_calibration(name[: -len(_ARTIFACT_SUFFIX)], storage_dir))
        except CalibrationArtifactError:
            continue
    return artifacts


__all__ = [
    "CALIBRATION_FORMAT_VERSION",
    "CALIBRATION_VERSION",
    "CalibrationArtifact",
    "build_calibration_artifact",
    "build_calibrator",
    "calibrations_dir",
    "compute_checksum",
    "list_calibrations",
    "load_calibration",
    "load_calibrator_for_model",
    "save_calibration",
    "verify_calibration_integrity",
]
