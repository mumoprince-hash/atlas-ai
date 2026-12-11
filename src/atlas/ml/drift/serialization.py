"""Durable JSON persistence for drift artifacts.

Drift scan artifacts are stored as plain JSON with SHA-256 checksums.  Never
pickle/joblib.  Loading verifies format version, checksum, and field
integrity before returning an artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass, replace
from typing import Any

#: Version of the drift artifact format written here.
DRIFT_FORMAT_VERSION = "1"

_ARTIFACT_SUFFIX = ".json"
_FORBIDDEN_SUFFIXES = (".pkl", ".pickle", ".joblib")


@dataclass(frozen=True)
class DriftArtifact:
    """Persisted drift scan metadata."""

    artifact_id: str
    domain: str
    instrument: str
    timeframe: str
    model_id: str | None
    reference_window: tuple[int, int]
    monitoring_window: tuple[int, int]
    n_checks: int
    n_drifted: int
    max_severity: str
    results: list[dict[str, Any]]
    provenance: dict[str, Any]
    created_at: float
    artifact_path: str = ""
    checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": DRIFT_FORMAT_VERSION,
            "artifact_id": self.artifact_id,
            "domain": self.domain,
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "model_id": self.model_id,
            "reference_window": list(self.reference_window),
            "monitoring_window": list(self.monitoring_window),
            "n_checks": int(self.n_checks),
            "n_drifted": int(self.n_drifted),
            "max_severity": self.max_severity,
            "results": list(self.results),
            "provenance": dict(self.provenance),
            "created_at": float(self.created_at),
            "artifact_path": self.artifact_path,
            "checksum": self.checksum,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DriftArtifact:
        return cls(
            artifact_id=str(data["artifact_id"]),
            domain=str(data["domain"]),
            instrument=str(data["instrument"]),
            timeframe=str(data["timeframe"]),
            model_id=data.get("model_id"),
            reference_window=tuple(int(v) for v in data.get("reference_window", [0, 0])),
            monitoring_window=tuple(int(v) for v in data.get("monitoring_window", [0, 0])),
            n_checks=int(data.get("n_checks", 0)),
            n_drifted=int(data.get("n_drifted", 0)),
            max_severity=str(data.get("max_severity", "none")),
            results=list(data.get("results") or []),
            provenance=dict(data.get("provenance") or {}),
            created_at=float(data.get("created_at", 0.0)),
            artifact_path=str(data.get("artifact_path", "")),
            checksum=str(data.get("checksum", "")),
        )


def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_checksum(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def drift_dir(storage_dir: str) -> str:
    path = os.path.join(storage_dir, "drift")
    os.makedirs(path, exist_ok=True)
    return path


def _artifact_path(storage_dir: str, artifact_id: str) -> str:
    return os.path.join(drift_dir(storage_dir), f"{artifact_id}.json")


def build_drift_artifact(
    *,
    storage_dir: str,
    domain: str,
    instrument: str,
    reference_window: tuple[int, int],
    monitoring_window: tuple[int, int],
    results: list[dict[str, Any]],
    provenance: dict[str, Any] | None = None,
    model_id: str | None = None,
    artifact_id: str | None = None,
    created_at: float | None = None,
) -> DriftArtifact:
    n_drifted = sum(1 for r in results if r.get("severity") in ("warn", "action"))
    max_severity = "none"
    severity_rank = {"none": 0, "info": 1, "warn": 2, "action": 3}
    for r in results:
        sev = str(r.get("severity", "none"))
        if severity_rank.get(sev, 0) > severity_rank.get(max_severity, 0):
            max_severity = sev
    return DriftArtifact(
        artifact_id=artifact_id or f"drift_{uuid.uuid4().hex[:12]}",
        domain=domain,
        instrument=instrument,
        timeframe=str((provenance or {}).get("timeframe", "")),
        model_id=model_id,
        reference_window=tuple(int(v) for v in reference_window),
        monitoring_window=tuple(int(v) for v in monitoring_window),
        n_checks=len(results),
        n_drifted=n_drifted,
        max_severity=max_severity,
        results=list(results),
        provenance=dict(provenance or {}),
        created_at=float(created_at if created_at is not None else time.time()),
    )


def save_drift_artifact(artifact: DriftArtifact, storage_dir: str) -> DriftArtifact:
    if not artifact.artifact_id:
        raise ValueError("artifact_id is required")
    for unsafe in _FORBIDDEN_SUFFIXES:
        if artifact.artifact_id.lower().endswith(unsafe):
            raise ValueError("Unsafe drift artifact identifier")
    path = _artifact_path(storage_dir, artifact.artifact_id)
    checksum = compute_checksum(artifact.to_dict())
    persisted = replace(artifact, artifact_path=path, checksum=checksum)
    document = persisted.to_dict()
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
    os.replace(tmp_path, path)
    return persisted


def verify_drift_artifact_integrity(artifact: DriftArtifact) -> tuple[bool, str | None]:
    for name in ("artifact_id", "domain", "instrument", "max_severity"):
        if not getattr(artifact, name, ""):
            return False, f"Missing required field: {name}"
    if not artifact.checksum:
        return False, "Drift artifact has no checksum"
    actual = compute_checksum(artifact.to_dict())
    if actual != artifact.checksum:
        return False, "Checksum mismatch — drift artifact may be corrupted"
    return True, None


def _read_document(path: str) -> dict[str, Any]:
    for suffix in _FORBIDDEN_SUFFIXES:
        if path.lower().endswith(suffix):
            raise ValueError(f"Refusing to load drift artifact with unsafe suffix '{suffix}'")
    if not os.path.exists(path):
        raise ValueError(f"Drift artifact not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read drift artifact: {exc}") from None
    if not isinstance(document, dict):
        raise TypeError("Drift artifact is not a JSON object")
    if str(document.get("format_version")) != DRIFT_FORMAT_VERSION:
        raise ValueError(
            f"Incompatible drift format version {document.get('format_version')!r}; "
            f"this build supports {DRIFT_FORMAT_VERSION!r}"
        )
    return document


def load_drift_artifact(
    artifact_id: str,
    storage_dir: str,
) -> DriftArtifact:
    path = _artifact_path(storage_dir, artifact_id)
    document = _read_document(path)
    artifact = DriftArtifact.from_dict(document)
    is_valid, error = verify_drift_artifact_integrity(artifact)
    if not is_valid:
        raise ValueError(error or "Drift artifact is invalid")
    return artifact


def list_drift_artifacts(storage_dir: str) -> list[DriftArtifact]:
    directory = drift_dir(storage_dir)
    artifacts: list[DriftArtifact] = []
    for name in sorted(os.listdir(directory)):
        if not name.endswith(_ARTIFACT_SUFFIX):
            continue
        try:
            artifacts.append(load_drift_artifact(name[: -len(_ARTIFACT_SUFFIX)], storage_dir))
        except ValueError:
            continue
    return artifacts
