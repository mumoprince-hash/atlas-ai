"""Durable persistence for competition artifacts.

Competition results are stored as plain JSON with SHA-256 checksums. Never
pickle/joblib. Loading verifies format version, checksum and field integrity
before returning an artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, replace
from typing import Any

#: Version of the competition artifact format.
COMPETITION_FORMAT_VERSION = "1"

_ARTIFACT_SUFFIX = ".json"
_FORBIDDEN_SUFFIXES = (".pkl", ".pickle", ".joblib")


@dataclass(frozen=True)
class CompetitionArtifact:
    """Persisted competition result metadata."""

    competition_id: str
    config: dict[str, Any]
    competitors: dict[str, Any]
    scores: list[Any]
    slice_metrics: dict[str, Any]
    winner: str | None
    reasons: tuple[str, ...]
    insufficient_evidence: tuple[str, ...]
    holdout_isolated: bool
    leakage_checked: bool
    provenance: dict[str, Any]
    created_at: float
    artifact_path: str = ""
    checksum: str = ""

    def to_dict(self) -> dict:
        return {
            "format_version": COMPETITION_FORMAT_VERSION,
            "competition_id": self.competition_id,
            "config": dict(self.config),
            "competitors": {
                k: (v.to_dict() if hasattr(v, "to_dict") else dict(v))
                for k, v in self.competitors.items()
            },
            "scores": [s.to_dict() if hasattr(s, "to_dict") else dict(s) for s in self.scores],
            "slice_metrics": dict(self.slice_metrics),
            "winner": self.winner,
            "reasons": list(self.reasons),
            "insufficient_evidence": list(self.insufficient_evidence),
            "holdout_isolated": bool(self.holdout_isolated),
            "leakage_checked": bool(self.leakage_checked),
            "provenance": dict(self.provenance),
            "created_at": float(self.created_at),
            "artifact_path": self.artifact_path,
            "checksum": self.checksum,
        }

    @classmethod
    def from_dict(cls, data: dict) -> CompetitionArtifact:
        return cls(
            competition_id=str(data["competition_id"]),
            config=dict(data.get("config") or {}),
            competitors=dict(data.get("competitors") or {}),
            scores=list(data.get("scores") or []),
            slice_metrics=dict(data.get("slice_metrics") or {}),
            winner=data.get("winner"),
            reasons=tuple(data.get("reasons") or []),
            insufficient_evidence=tuple(data.get("insufficient_evidence") or []),
            holdout_isolated=bool(data.get("holdout_isolated", True)),
            leakage_checked=bool(data.get("leakage_checked", True)),
            provenance=dict(data.get("provenance") or {}),
            created_at=float(data.get("created_at", 0.0)),
            artifact_path=str(data.get("artifact_path", "")),
            checksum=str(data.get("checksum", "")),
        )


def _canonical_bytes(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_checksum(payload: dict) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def competition_dir(storage_dir: str) -> str:
    path = os.path.join(storage_dir, "competitions")
    os.makedirs(path, exist_ok=True)
    return path


def _artifact_path(storage_dir: str, competition_id: str) -> str:
    return os.path.join(competition_dir(storage_dir), f"{competition_id}.json")


def build_competition_artifact(
    *,
    storage_dir: str,
    competition_id: str | None = None,
    config: Any,
    competitors: dict[str, Any],
    scores: list[Any],
    slice_metrics: dict[str, Any],
    winner: str | None,
    reasons: tuple[str, ...],
    insufficient_evidence: tuple[str, ...],
    holdout_isolated: bool,
    leakage_checked: bool,
    provenance: dict[str, Any] | None = None,
    created_at: float | None = None,
) -> CompetitionArtifact:
    return CompetitionArtifact(
        competition_id=competition_id or f"comp_{uuid.uuid4().hex[:12]}",
        config=asdict(config) if hasattr(config, "__dataclass_fields__") else dict(config),
        competitors=dict(competitors),
        scores=list(scores),
        slice_metrics=dict(slice_metrics),
        winner=winner,
        reasons=tuple(reasons),
        insufficient_evidence=tuple(insufficient_evidence),
        holdout_isolated=bool(holdout_isolated),
        leakage_checked=bool(leakage_checked),
        provenance=dict(provenance or {}),
        created_at=float(created_at if created_at is not None else time.time()),
    )


def save_competition_artifact(
    artifact: CompetitionArtifact, storage_dir: str
) -> CompetitionArtifact:
    if not artifact.competition_id:
        raise ValueError("competition_id is required")
    for unsafe in _FORBIDDEN_SUFFIXES:
        if artifact.competition_id.lower().endswith(unsafe):
            raise ValueError("Unsafe competition artifact identifier")
    path = _artifact_path(storage_dir, artifact.competition_id)
    # Compute checksum on content excluding artifact_path and checksum fields
    doc_for_checksum = {
        k: v
        for k, v in artifact.to_dict().items()
        if k not in ("artifact_path", "checksum")
    }
    checksum = compute_checksum(doc_for_checksum)
    persisted = replace(artifact, artifact_path=path, checksum=checksum)
    document = persisted.to_dict()
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
    os.replace(tmp_path, path)
    return persisted


def verify_competition_artifact_integrity(
    artifact: CompetitionArtifact,
) -> tuple[bool, str | None]:
    for name in ("competition_id", "config", "winner"):
        if not getattr(artifact, name, None) and name != "winner":
            return False, f"Missing required field: {name}"
    if not artifact.checksum:
        return False, "Competition artifact has no checksum"
    actual = compute_checksum(
        {k: v for k, v in artifact.to_dict().items() if k not in ("artifact_path", "checksum")}
    )
    if actual != artifact.checksum:
        return False, "Checksum mismatch — competition artifact may be corrupted"
    return True, None


def _read_document(path: str) -> dict:
    for suffix in _FORBIDDEN_SUFFIXES:
        if path.lower().endswith(suffix):
            raise ValueError(f"Refusing to load artifact with unsafe suffix '{suffix}'")
    if not os.path.exists(path):
        raise ValueError(f"Competition artifact not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read competition artifact: {exc}") from None
    if not isinstance(document, dict):
        raise TypeError("Competition artifact is not a JSON object")
    if str(document.get("format_version")) != COMPETITION_FORMAT_VERSION:
        raise ValueError(
            f"Incompatible competition format version "
            f"{document.get('format_version')!r}; this build supports "
            f"{COMPETITION_FORMAT_VERSION!r}"
        )
    return document


def load_competition_artifact(competition_id: str, storage_dir: str) -> CompetitionArtifact:
    path = _artifact_path(storage_dir, competition_id)
    document = _read_document(path)
    artifact = CompetitionArtifact.from_dict(document)
    is_valid, error = verify_competition_artifact_integrity(artifact)
    if not is_valid:
        raise ValueError(error or "Competition artifact is invalid")
    return artifact


def list_competition_artifacts(storage_dir: str) -> list[CompetitionArtifact]:
    directory = competition_dir(storage_dir)
    artifacts: list[CompetitionArtifact] = []
    if not os.path.exists(directory):
        return artifacts
    for name in sorted(os.listdir(directory)):
        if not name.endswith(_ARTIFACT_SUFFIX):
            continue
        try:
            artifacts.append(
                load_competition_artifact(name[: -len(_ARTIFACT_SUFFIX)], storage_dir)
            )
        except ValueError:
            continue
    return artifacts
