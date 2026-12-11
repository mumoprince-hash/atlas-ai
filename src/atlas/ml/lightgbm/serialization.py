"""LightGBM model serialization and persistence for ATLAS ML.

Model binaries are saved with LightGBM's *native* persistence
(``Booster.save_model`` text model files), never with pickle/joblib.  Metadata
is stored separately from the binary in the :class:`ArtifactRecord` and in a
JSON sidecar next to the model file.

Loading is defensive:

* the binary must exist and have a ``.txt`` suffix,
* the SHA-256 checksum recorded in the artifact must match the file,
* the ATLAS model-format version must be supported,
* the artifact model type and family must match the loader,
* the feature schema/version, feature count and feature names must match,
* the persisted class encoding must be present and consistent.

Nothing is deserialized until these checks pass.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, replace
from typing import Any

from atlas.ml.artifacts import ArtifactManager, ArtifactRecord
from atlas.ml.registry import ModelRegistry

#: Version of the ATLAS model-artifact format written by this module.
MODEL_FORMAT_VERSION = "1"

#: Model family recorded for every artifact written here.
SUPPORTED_MODEL_FAMILY = "lightgbm"

#: Native LightGBM text model files use this suffix.
_BINARY_SUFFIX = ".txt"

#: Extensions that would imply unsafe automatic deserialization.
_FORBIDDEN_SUFFIXES = (".pkl", ".pickle", ".joblib")

LIGHTGBM_INSTALL_HINT = (
    "LightGBM is not installed. Install the optional ML dependency with: "
    "pip install atlas-ai-trader[ml]  (or: pip install lightgbm)"
)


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
    """Return the filesystem path for a model binary file."""
    return os.path.join(_models_dir(storage_dir), f"{model_id}{_BINARY_SUFFIX}")


def _metadata_path(storage_dir: str, model_id: str) -> str:
    """Return the filesystem path for a model metadata sidecar."""
    return os.path.join(_models_dir(storage_dir), f"{model_id}.metadata.json")


def _write_metadata_sidecar(storage_dir: str, artifact: ArtifactRecord) -> str:
    """Persist artifact metadata separately from the model binary."""
    path = _metadata_path(storage_dir, artifact.model_id)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(json.loads(artifact.to_json()), handle, indent=2, sort_keys=True)
    os.replace(tmp_path, path)
    return path


def _import_lightgbm() -> Any:
    """Import LightGBM lazily, raising a clear installation message."""
    try:
        import lightgbm
    except ImportError:
        raise ImportError(LIGHTGBM_INSTALL_HINT) from None
    return lightgbm


def _save_native_model(booster: Any, binary_path: str) -> None:
    """Save a fitted LightGBM booster using native persistence."""
    booster.save_model(binary_path)


def _load_native_model(binary_path: str) -> Any:
    """Load a native LightGBM model file into a genuinely fresh Booster."""
    lightgbm = _import_lightgbm()
    return lightgbm.Booster(model_file=binary_path)


# ---------------------------------------------------------------------------
# Shared save logic
# ---------------------------------------------------------------------------


def _build_extra_metadata(
    model: Any,
    model_type: str,
    label_type: str,
    base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build provenance metadata stored alongside the model binary."""
    lightgbm = _import_lightgbm()

    extra = dict(base or {})
    extra.update(getattr(model, "extra_metadata", None) or {})

    config = getattr(model, "_config", None)
    config_dict: dict[str, Any] = {}
    if config is not None:
        try:
            config_dict = asdict(config)
        except TypeError:  # not a dataclass
            config_dict = {"repr": repr(config)}

    booster = getattr(model, "_model", None)
    n_features = getattr(model, "_n_features", None)
    if n_features is None and booster is not None:
        n_features = int(booster.num_feature())

    feature_names = list(getattr(model, "feature_names", None) or [])
    if not feature_names and n_features:
        feature_names = [f"f{i}" for i in range(int(n_features))]

    extra.update(
        {
            "model_family": SUPPORTED_MODEL_FAMILY,
            "model_format_version": MODEL_FORMAT_VERSION,
            "lightgbm_version": lightgbm.__version__,
            "model_type": model_type,
            "label_type": label_type,
            "n_features": int(n_features) if n_features is not None else None,
            "feature_names": feature_names,
            "config": config_dict,
            "probability_calibrated": False,
            "calibration_status": "uncalibrated",
        }
    )

    if model_type == "classifier":
        encoding = getattr(model, "class_index_to_label", None)
        if encoding:
            extra["class_index_to_label"] = {int(k): int(v) for k, v in encoding.items()}
            extra["n_classes"] = len(encoding)
            extra["classes"] = sorted(int(v) for v in encoding.values())
    else:
        extra["objective"] = getattr(model, "objective", config_dict.get("objective"))
        extra["probability_applicable"] = False
    return extra


def _save_binary(
    model: Any,
    artifact: ArtifactRecord,
    artifact_manager: ArtifactManager,
    *,
    model_type: str,
    default_label_type: str,
) -> ArtifactRecord:
    """Save a fitted model binary plus metadata and register the artifact."""
    if not getattr(model, "_fitted", False):
        raise ValueError("Cannot save unfitted model")
    booster = getattr(model, "_model", None)
    if booster is None:
        raise ValueError("Model has no trained LightGBM booster to save")

    label_type = getattr(model, "label_type", default_label_type)
    extra = _build_extra_metadata(
        model, model_type, label_type, base=dict(artifact.extra_metadata or {})
    )

    binary_path = _model_binary_path(artifact_manager.storage_dir, artifact.model_id)
    _save_native_model(booster, binary_path)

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
    """Save a trained LightGBM classifier as a native model file."""
    return _save_binary(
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
    """Save a trained LightGBM regressor as a native model file."""
    return _save_binary(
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
                f"'{suffix}'. ATLAS only loads native LightGBM model files."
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


def _load_binary(
    artifact: ArtifactRecord,
    *,
    model_type: str,
    expected_feature_set_version: str | None,
) -> tuple[Any | None, str | None]:
    """Load and verify a model binary.  Returns ``(booster, error)``."""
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

    if artifact.checksum is not None and not _verify_checksum(artifact.checksum, model_bytes):
        return None, "Checksum mismatch — model binary may be corrupted"

    try:
        booster = _load_native_model(artifact.artifact_path)
    except ImportError:
        raise
    except Exception as exc:  # noqa: BLE001 - corrupt/foreign file
        return None, f"Failed to load LightGBM model: {exc}"

    extra = artifact.extra_metadata or {}
    recorded_n_features = extra.get("n_features")
    if recorded_n_features is not None:
        actual_n_features = int(booster.num_feature())
        if int(recorded_n_features) != actual_n_features:
            return None, (
                f"Feature count mismatch: artifact records {recorded_n_features}, "
                f"model exposes {actual_n_features}"
            )

    recorded_names = extra.get("feature_names")
    if recorded_names:
        loaded_names = list(booster.feature_name())
        if [str(name) for name in recorded_names] != loaded_names:
            return None, (
                "Feature name/order mismatch: artifact records "
                f"{recorded_names}, model exposes {loaded_names}"
            )

    return booster, None


def _restore_config(extra: dict[str, Any], default: Any) -> Any:
    from atlas.ml.lightgbm.config import LightGBMConfig

    config = extra.get("config")
    if not isinstance(config, dict) or not config:
        return None
    try:
        return LightGBMConfig(
            **{k: v for k, v in config.items() if k in LightGBMConfig.__dataclass_fields__}
        )
    except (TypeError, ValueError):
        return default


def _restore_model(
    model: Any,
    artifact: ArtifactRecord,
    booster: Any,
    *,
    model_type: str,
) -> Any:
    """Attach a freshly loaded booster and recorded metadata to a new model."""
    extra = artifact.extra_metadata or {}

    model._model = booster
    model._fitted = True
    model._n_features = int(booster.num_feature())
    model.feature_set_version = artifact.feature_set_version
    model.horizon_bars = artifact.horizon_bars
    model.label_type = artifact.label_type
    model._provenance = dict(artifact.metrics or {})
    model.extra_metadata = dict(extra)

    feature_names = extra.get("feature_names")
    if feature_names:
        model.feature_names = [str(name) for name in feature_names]

    model._config = _restore_config(extra, getattr(model, "_config", None))

    if model_type == "classifier":
        recorded_encoding = extra.get("class_index_to_label")
        if not recorded_encoding:
            raise ValueError(
                "Classifier artifact is missing its persisted class encoding"
            )
        encoding = {int(k): int(v) for k, v in recorded_encoding.items()}
        recorded_classes = sorted(int(v) for v in encoding.values())
        recorded_n_classes = extra.get("n_classes")
        if recorded_n_classes is not None and int(recorded_n_classes) != len(encoding):
            raise ValueError(
                "Classifier artifact class count does not match its class encoding"
            )
        model.class_index_to_label = encoding
        model.classification_classes = recorded_classes
        model._n_classes = len(encoding)

        # Booster output width is the ultimate source of truth for the encoding.
        per_iteration = int(booster.num_model_per_iteration())
        expected_columns = 1 if len(encoding) == 2 else len(encoding)
        if per_iteration != expected_columns:
            raise ValueError(
                f"Loaded LightGBM booster exposes {per_iteration} model(s) per "
                f"iteration but the class encoding expects {expected_columns}"
            )
    else:
        model.objective = extra.get("objective") or "regression"

    return model


def load_classifier_binary(
    artifact: ArtifactRecord,
    *,
    expected_feature_set_version: str | None = None,
) -> object | None:
    """Load a trained LightGBM classifier from its native model file.

    Returns ``None`` when the artifact is missing, corrupted or incompatible
    with the requested feature schema.  Raises ``ValueError`` for unsafe
    artifact paths (pickle/joblib) and ``ImportError`` when LightGBM is absent.
    """
    from atlas.ml.lightgbm.classifier import LightGBMDirectionClassifier

    booster, _error = _load_binary(
        artifact,
        model_type="classifier",
        expected_feature_set_version=expected_feature_set_version,
    )
    if booster is None:
        return None

    model = LightGBMDirectionClassifier()
    return _restore_model(model, artifact, booster, model_type="classifier")


def load_regressor_binary(
    artifact: ArtifactRecord,
    *,
    expected_feature_set_version: str | None = None,
) -> object | None:
    """Load a trained LightGBM regressor from its native model file."""
    from atlas.ml.lightgbm.regressor import LightGBMReturnRegressor

    booster, _error = _load_binary(
        artifact,
        model_type="regressor",
        expected_feature_set_version=expected_feature_set_version,
    )
    if booster is None:
        return None

    model = LightGBMReturnRegressor()
    return _restore_model(model, artifact, booster, model_type="regressor")


# ---------------------------------------------------------------------------
# Integrity and durability helpers
# ---------------------------------------------------------------------------


def verify_artifact_integrity(artifact: ArtifactRecord) -> tuple[bool, str | None]:
    """Verify artifact metadata and, when present, the model binary."""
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


def reload_artifact(
    artifact_id: str,
    artifact_manager: ArtifactManager,
    model_registry: ModelRegistry,
) -> dict[str, Any] | None:
    """Reload artifact metadata from a fresh manager (restart durability)."""
    artifact = artifact_manager.get(artifact_id)
    if artifact is None:
        return None

    is_valid, error = verify_artifact_integrity(artifact)
    if not is_valid:
        return {
            "artifact": artifact,
            "integrity_valid": False,
            "integrity_error": error,
            "model_registry_has": model_registry.get(artifact_id) is not None,
        }

    result: dict[str, Any] = {
        "artifact": artifact,
        "integrity_valid": True,
        "persistence_success": True,
        "model_id": artifact.model_id,
        "model_family": artifact.extra_metadata.get("model_family"),
        "status": artifact.status,
        "feature_set_version": artifact.feature_set_version,
        "horizon_bars": artifact.horizon_bars,
        "metrics": artifact.metrics,
        "checksum": artifact.checksum,
        "artifact_path": artifact.artifact_path,
    }

    registry_model = model_registry.get(artifact_id)
    result["registry_has_model"] = registry_model is not None
    if registry_model is not None:
        result["registry_status"] = (
            registry_model.artifact.status if registry_model.artifact else None
        )

    return result
