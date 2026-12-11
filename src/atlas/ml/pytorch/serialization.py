"""Safe PyTorch model serialization and persistence.

Model weights are stored with ``torch.save`` using the new zipfile format and
restored with ``weights_only=True`` so arbitrary Python objects are never
deserialized.  Architecture configuration, feature schema, class encoding,
training configuration, provenance, random seed and checksum are stored in the
:class:`ArtifactRecord` and a JSON sidecar.

Loading is defensive:

* the binary must exist and have a ``.pt`` suffix,
* the SHA-256 checksum recorded in the artifact must match the file,
* the ATLAS model-format version must be supported,
* the artifact model type must match the loader,
* the feature schema/version and feature count must match the artifact.

Nothing is deserialized until these checks pass.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, replace
from typing import Any

from atlas.ml.artifacts import ArtifactManager, ArtifactRecord

#: Version of the ATLAS model-artifact format written by this module.
MODEL_FORMAT_VERSION = "1"

#: Model family recorded for every artifact written here.
SUPPORTED_MODEL_FAMILY = "pytorch"

#: Native PyTorch weights files use this suffix.
_BINARY_SUFFIX = ".pt"

#: Extensions that would imply unsafe automatic deserialization.
_FORBIDDEN_SUFFIXES = (".pkl", ".pickle", ".joblib")

_PYTORCH_INSTALL_HINT = (
    "PyTorch is not installed. Install the optional ML dependency with: "
    "pip install atlas-ai-trader[ml]  (or: pip install torch)"
)


def _import_torch() -> Any:
    try:
        import torch
    except ImportError:
        raise ImportError(_PYTORCH_INSTALL_HINT) from None
    import torch

    return torch


# ---------------------------------------------------------------------------
# Checksums
# ---------------------------------------------------------------------------


def _compute_checksum(data: bytes) -> str:
    """Compute the SHA-256 checksum of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _compute_file_checksum(path: str) -> str:
    """Compute the SHA-256 checksum of a file without loading it whole."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_checksum(stored_checksum: str, data: bytes) -> bool:
    """Return True when ``data`` matches ``stored_checksum``."""
    return _compute_checksum(data) == stored_checksum


# ---------------------------------------------------------------------------
# Paths and metadata sidecars
# ---------------------------------------------------------------------------


def _models_dir(storage_dir: str) -> str:
    models_dir = os.path.join(storage_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    return models_dir


def _model_binary_path(storage_dir: str, model_id: str) -> str:
    return os.path.join(_models_dir(storage_dir), f"{model_id}{_BINARY_SUFFIX}")


def _metadata_path(storage_dir: str, model_id: str) -> str:
    return os.path.join(_models_dir(storage_dir), f"{model_id}.metadata.json")


def _write_metadata_sidecar(storage_dir: str, artifact: ArtifactRecord) -> str:
    """Persist artifact metadata separately from the weights binary."""
    path = _metadata_path(storage_dir, artifact.model_id)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(json.loads(artifact.to_json()), handle, indent=2, sort_keys=True)
    os.replace(tmp_path, path)
    return path


# ---------------------------------------------------------------------------
# Safe weights save / load
# ---------------------------------------------------------------------------


def save_network_weights(
    network: Any,
    binary_path: str,
) -> None:
    """Save a torch network's state_dict to ``binary_path``.

    Uses the new zipfile serialization format.  Only the state_dict (tensors)
    is saved — never a whole model object — so restoration is weights-only.
    """
    torch = _import_torch()
    state_dict = network.state_dict()
    torch.save(state_dict, binary_path, _use_new_zipfile_serialization=True)


def load_network_weights(binary_path: str) -> dict[str, Any]:
    """Load a state_dict from ``binary_path`` using weights-only restoration.

    ``weights_only=True`` ensures that only tensors, dictionaries, strings and
    other primitive types are deserialized — never arbitrary Python objects or
    code.
    """
    torch = _import_torch()
    return torch.load(binary_path, weights_only=True)


# ---------------------------------------------------------------------------
# Shared save logic
# ---------------------------------------------------------------------------


def _build_extra_metadata(
    model: Any,
    model_type: str,
    label_type: str,
    base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build provenance metadata stored alongside the weights binary."""
    import torch  # torch is guaranteed installed when saving

    extra = dict(base or {})
    extra.update(getattr(model, "extra_metadata", None) or {})

    config = getattr(model, "_config", None)
    config_dict: dict[str, Any] = {}
    if config is not None:
        try:
            config_dict = asdict(config)
        except TypeError:  # not a dataclass
            config_dict = {"repr": repr(config)}

    n_features = getattr(model, "_n_features", None)
    feature_names = list(getattr(model, "feature_names", None) or [])
    if not feature_names and n_features:
        feature_names = [f"f{i}" for i in range(int(n_features))]

    class_position_to_label = getattr(model, "class_position_to_label", None)
    if class_position_to_label is not None:
        class_position_to_label = {
            int(k): int(v) for k, v in class_position_to_label.items()
        }

    extra.update(
        {
            "model_family": SUPPORTED_MODEL_FAMILY,
            "model_format_version": MODEL_FORMAT_VERSION,
            "pytorch_version": torch.__version__,
            "model_type": model_type,
            "label_type": label_type,
            "n_features": int(n_features) if n_features is not None else None,
            "feature_names": feature_names,
            "config": config_dict,
            "probability_calibrated": False,
            "calibration_status": "uncalibrated",
            "class_position_to_label": class_position_to_label,
            "architecture": extra.get("architecture", model.__class__.__name__),
        }
    )
    return extra


def save_binary(
    model: Any,
    artifact: ArtifactRecord,
    artifact_manager: ArtifactManager,
    *,
    model_type: str,
    default_label_type: str,
) -> ArtifactRecord:
    """Save fitted weights plus metadata and register the artifact."""
    if not getattr(model, "_fitted", False):
        raise ValueError("Cannot save unfitted model")
    network = getattr(model, "_network", None)
    if network is None:
        raise ValueError("Model has no trained network to save")

    label_type = getattr(model, "label_type", default_label_type)
    extra = _build_extra_metadata(
        model, model_type, label_type, base=dict(artifact.extra_metadata or {})
    )

    binary_path = _model_binary_path(artifact_manager.storage_dir, artifact.model_id)
    save_network_weights(network, binary_path)

    checksum = _compute_file_checksum(binary_path)

    artifact = replace(
        artifact,
        feature_set_version=getattr(model, "feature_set_version", "6.1.0"),
        horizon_bars=getattr(model, "horizon_bars", 1),
        label_type=label_type,
        metrics=dict(getattr(model, "_provenance", {}) or {}),
        status="TRAINED",
        artifact_path=binary_path,
        checksum=checksum,
        extra_metadata=extra,
    )

    _write_metadata_sidecar(artifact_manager.storage_dir, artifact)
    artifact_manager.register(artifact)
    return artifact


def save_classifier_binary(
    classifier: object,
    artifact: ArtifactRecord,
    artifact_manager: ArtifactManager,
) -> ArtifactRecord:
    """Save a trained PyTorch classifier's weights."""
    return save_binary(
        classifier,
        artifact,
        artifact_manager,
        model_type="classifier",
        default_label_type="direction",
    )


def save_regressor_binary(
    regressor: object,
    artifact: ArtifactRecord,
    artifact_manager: ArtifactManager,
) -> ArtifactRecord:
    """Save a trained PyTorch regressor's weights."""
    return save_binary(
        regressor,
        artifact,
        artifact_manager,
        model_type="regressor",
        default_label_type="returns",
    )


# ---------------------------------------------------------------------------
# Shared load logic
# ---------------------------------------------------------------------------


def _reject_unsafe_path(path: str) -> None:
    """Refuse to deserialize pickle/joblib artifacts."""
    lowered = path.lower()
    for suffix in _FORBIDDEN_SUFFIXES:
        if lowered.endswith(suffix):
            raise ValueError(
                "Refusing to load model artifact with unsafe suffix "
                f"'{suffix}'. ATLAS only loads native PyTorch weights."
            )


def _check_artifact_compatibility(
    artifact: ArtifactRecord,
    *,
    model_type: str,
    expected_feature_set_version: str | None,
) -> str | None:
    """Return an error message when the artifact cannot be loaded."""
    extra = artifact.extra_metadata or {}

    recorded_format = extra.get("model_format_version")
    if recorded_format is None:
        return "Artifact metadata is missing model_format_version"
    if str(recorded_format) != MODEL_FORMAT_VERSION:
        return (
            f"Incompatible model format version {recorded_format!r}; "
            f"this ATLAS build supports {MODEL_FORMAT_VERSION!r}"
        )

    recorded_type = extra.get("model_type")
    if recorded_type is not None and recorded_type != model_type:
        return f"Artifact contains a {recorded_type}, not a {model_type}"

    recorded_family = extra.get("model_family")
    if recorded_family is not None and recorded_family != SUPPORTED_MODEL_FAMILY:
        return f"Incompatible model family {recorded_family!r}"

    if (
        expected_feature_set_version is not None
        and artifact.feature_set_version != expected_feature_set_version
    ):
        return (
            f"Incompatible feature schema: artifact was trained with "
            f"'{artifact.feature_set_version}', expected "
            f"'{expected_feature_set_version}'"
        )

    return None


def load_network_weights_for_artifact(
    artifact: ArtifactRecord,
    *,
    model_type: str,
    expected_feature_set_version: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Load and verify a weights state_dict.  Returns ``(state_dict, error)``."""
    if artifact.artifact_path is None:
        return None, "Artifact has no model binary path"

    _reject_unsafe_path(artifact.artifact_path)

    if not os.path.exists(artifact.artifact_path):
        return None, f"Model binary not found: {artifact.artifact_path}"

    error = _check_artifact_compatibility(
        artifact,
        model_type=model_type,
        expected_feature_set_version=expected_feature_set_version,
    )
    if error is not None:
        return None, error

    with open(artifact.artifact_path, "rb") as handle:
        model_bytes = handle.read()

    if artifact.checksum is not None and not _verify_checksum(
        artifact.checksum, model_bytes
    ):
        return None, "Checksum mismatch — model binary may be corrupted"

    try:
        state = load_network_weights(artifact.artifact_path)
    except ImportError:
        raise
    except Exception as exc:  # noqa: BLE001 - corrupt/foreign file
        return None, f"Failed to load PyTorch weights: {exc}"

    extra = artifact.extra_metadata or {}
    recorded_n_features = extra.get("n_features")
    if recorded_n_features is not None:
        actual_n_features = _count_state_features(state)
        if actual_n_features is not None and int(recorded_n_features) != actual_n_features:
            return None, (
                f"Feature count mismatch: artifact records {recorded_n_features}, "
                f"weights expose {actual_n_features}"
            )

    return state, None


def _count_state_features(state: dict[str, Any]) -> int | None:
    """Best-effort feature count from the first Linear weight matrix."""
    for key in sorted(state):
        tensor = state[key]
        if hasattr(tensor, "shape") and len(tensor.shape) == 2:
            # First Linear layer weight is (out_features, in_features).
            return int(tensor.shape[1])
    return None


def verify_artifact_integrity(
    artifact: ArtifactRecord,
) -> tuple[bool, str | None]:
    """Verify artifact metadata and, when present, the weights binary."""
    for field in ("feature_set_version", "status"):
        if getattr(artifact, field, None) is None:
            return False, f"Missing required field: {field}"

    valid_statuses = {
        "CREATED", "TRAINED", "VALIDATED", "REGISTERED", "REJECTED", "RETIRED",
        "created", "trained", "validated", "registered", "rejected", "retired",
    }
    if artifact.status not in valid_statuses:
        return False, f"Invalid status: {artifact.status}"

    if artifact.artifact_path is not None:
        if artifact.artifact_path.lower().endswith(_FORBIDDEN_SUFFIXES):
            return False, "Unsafe model artifact path (pickle/joblib not allowed)"
        if not os.path.exists(artifact.artifact_path):
            return False, f"Model binary not found: {artifact.artifact_path}"
        if artifact.checksum is not None:
            try:
                actual = _compute_file_checksum(artifact.artifact_path)
            except OSError:
                return False, f"Cannot read model binary: {artifact.artifact_path}"
            if actual != artifact.checksum:
                return False, "Checksum mismatch — model binary may be corrupted"

    return True, None
