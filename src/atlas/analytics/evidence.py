"""Evidence persistence for M6.15 analytical results.

Provides append-only, checksum-verified storage for validation evidence
artifacts.  Reuses the integrity and serialization patterns from
`atlas.ml.competition.persistence` (SHA-256 checksums, atomic writes,
deterministic JSON serialization).

Artifacts are stored in `data/analytics/evidence/` by default.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

#: Version of the evidence artifact format.
EVIDENCE_FORMAT_VERSION = "1"

_ARTIFACT_SUFFIX = ".json"
_FORBIDDEN_SUFFIXES = (".pkl", ".pickle", ".joblib")


@dataclass(frozen=True)
class EvidenceArtifact:
    """Persisted evidence artifact with checksum verification."""

    artifact_id: str
    artifact_type: str
    data: dict[str, Any]
    checksum: str
    created_at: float
    storage_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": EVIDENCE_FORMAT_VERSION,
            "artifact_id": self.artifact_id,
            "artifact_type": self.artifact_type,
            "data": dict(self.data),
            "checksum": self.checksum,
            "created_at": float(self.created_at),
            "storage_path": self.storage_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvidenceArtifact:
        return cls(
            artifact_id=str(data["artifact_id"]),
            artifact_type=str(data["artifact_type"]),
            data=dict(data.get("data") or {}),
            checksum=str(data.get("checksum", "")),
            created_at=float(data.get("created_at", 0.0)),
            storage_path=str(data.get("storage_path", "")),
        )


def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    """Deterministic JSON serialization for checksum computation."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_checksum(payload: dict[str, Any]) -> str:
    """Compute SHA-256 checksum of a payload dict."""
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def evidence_dir(storage_dir: str | Path) -> Path:
    """Return (and create) the evidence storage directory."""
    path = Path(storage_dir) / "evidence"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _artifact_path(storage_dir: str | Path, artifact_id: str) -> Path:
    return evidence_dir(storage_dir) / f"{artifact_id}{_ARTIFACT_SUFFIX}"


def _is_safe_artifact_id(artifact_id: str) -> bool:
    """Reject artifact IDs with unsafe suffixes."""
    return not any(
        artifact_id.lower().endswith(suffix) for suffix in _FORBIDDEN_SUFFIXES
    )


def save_evidence_artifact(
    artifact_type: str,
    data: dict[str, Any],
    storage_dir: str | Path,
    *,
    artifact_id: str | None = None,
    created_at: float | None = None,
) -> EvidenceArtifact:
    """Save an evidence artifact atomically with SHA-256 checksum.

    The artifact is written to a temporary file then atomically renamed,
    ensuring no partial writes are ever visible.
    """
    if artifact_id is None:
        artifact_id = f"ev_{uuid.uuid4().hex[:12]}"
    if not _is_safe_artifact_id(artifact_id):
        raise ValueError("Unsafe evidence artifact identifier")

    path = _artifact_path(storage_dir, artifact_id)
    if path.exists():
        raise ValueError(f"Evidence artifact already exists: {artifact_id}")

    # Compute created_at once to ensure checksum matches the stored artifact.
    created_at_value = float(created_at if created_at is not None else time.time())

    # Compute checksum on content excluding storage_path and checksum fields
    doc_for_checksum = {
        "format_version": EVIDENCE_FORMAT_VERSION,
        "artifact_id": artifact_id,
        "artifact_type": artifact_type,
        "data": dict(data),
        "created_at": created_at_value,
    }
    checksum = compute_checksum(doc_for_checksum)

    artifact = EvidenceArtifact(
        artifact_id=artifact_id,
        artifact_type=artifact_type,
        data=dict(data),
        checksum=checksum,
        created_at=created_at_value,
    )
    document = artifact.to_dict()

    tmp_path = str(path) + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
    os.replace(tmp_path, path)

    return replace(artifact, storage_path=str(path))


def verify_evidence_artifact_integrity(
    artifact: EvidenceArtifact,
) -> tuple[bool, str | None]:
    """Verify an artifact's checksum and required fields."""
    if not artifact.artifact_id:
        return False, "Missing required field: artifact_id"
    if not artifact.artifact_type:
        return False, "Missing required field: artifact_type"
    if not artifact.checksum:
        return False, "Evidence artifact has no checksum"

    doc_for_checksum = {
        "format_version": EVIDENCE_FORMAT_VERSION,
        "artifact_id": artifact.artifact_id,
        "artifact_type": artifact.artifact_type,
        "data": dict(artifact.data),
        "created_at": artifact.created_at,
    }
    actual = compute_checksum(doc_for_checksum)
    if actual != artifact.checksum:
        return False, "Checksum mismatch — evidence artifact may be corrupted"
    return True, None


def _read_document(path: Path) -> dict[str, Any]:
    """Read and validate an evidence artifact JSON document."""
    if not path.exists():
        raise ValueError(f"Evidence artifact not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read evidence artifact: {exc}") from None
    if not isinstance(document, dict):
        raise TypeError("Evidence artifact is not a JSON object")
    if str(document.get("format_version")) != EVIDENCE_FORMAT_VERSION:
        raise ValueError(
            f"Incompatible evidence format version "
            f"{document.get('format_version')!r}; this build supports "
            f"{EVIDENCE_FORMAT_VERSION!r}"
        )
    return document


def load_evidence_artifact(
    artifact_id: str,
    storage_dir: str | Path,
) -> EvidenceArtifact | None:
    """Load an evidence artifact and verify its integrity.

    Returns None if the artifact does not exist.
    Raises ValueError if the artifact exists but fails integrity checks.
    """
    path = _artifact_path(storage_dir, artifact_id)
    if not path.exists():
        return None
    document = _read_document(path)
    artifact = EvidenceArtifact.from_dict(document)
    is_valid, error = verify_evidence_artifact_integrity(artifact)
    if not is_valid:
        raise ValueError(error or "Evidence artifact is invalid")
    return artifact


def list_evidence_artifacts(
    storage_dir: str | Path,
    artifact_type: str | None = None,
) -> list[EvidenceArtifact]:
    """List all evidence artifacts, optionally filtered by type."""
    directory = evidence_dir(storage_dir)
    artifacts: list[EvidenceArtifact] = []
    if not directory.exists():
        return artifacts
    for name in sorted(os.listdir(directory)):
        if not name.endswith(_ARTIFACT_SUFFIX):
            continue
        artifact_id = name[: -len(_ARTIFACT_SUFFIX)]
        try:
            artifact = load_evidence_artifact(artifact_id, storage_dir)
            if artifact_type is None or artifact.artifact_type == artifact_type:
                artifacts.append(artifact)
        except ValueError:
            continue  # Skip corrupted artifacts in listing
    return artifacts


def generate_evidence_report(
    session_id: str,
    artifacts: list[EvidenceArtifact],
) -> str:
    """Generate a human-readable evidence report from artifacts."""
    lines: list[str] = [
        "=" * 60,
        "M6.15 Evidence Report",
        "=" * 60,
        "",
        f"Session: {session_id}",
        f"Artifacts: {len(artifacts)}",
        "",
    ]

    # Group by type
    by_type: dict[str, list[EvidenceArtifact]] = {}
    for art in artifacts:
        by_type.setdefault(art.artifact_type, []).append(art)

    for art_type in sorted(by_type):
        lines.append(f"Type: {art_type}")
        for art in sorted(by_type[art_type], key=lambda a: a.created_at):
            valid, error = verify_evidence_artifact_integrity(art)
            status = "VALID" if valid else f"CORRUPT: {error}"
            lines.append(
                f"  {art.artifact_id} @ {art.created_at:.0f} [{status}]"
            )
        lines.append("")

    lines.append("=" * 60)
    return "\n".join(lines)
