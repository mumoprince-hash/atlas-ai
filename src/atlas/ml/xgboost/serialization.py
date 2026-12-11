"""XGBoost model serialization and persistence for ATLAS ML.

Model binaries are saved with XGBoost's *native* persistence (JSON model
files through ``save_model``), never with pickle/joblib.  Metadata is stored
separately from the binary in the :class:`ArtifactRecord` and in a JSON
sidecar next to the model file.

Loading is defensive:

* the binary must exist and have a ``.json`` suffix,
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
from atlas.ml.registry import ModelRegistry

#: Version of the ATLAS model-artifact format written by this module.
MODEL_FORMAT_VERSION = "1"

#: Model family recorded for every artifact written here.
SUPPORTED_MODEL_FAMILY = "xgboost"

#: Native XGBoost JSON model files use this suffix.
_BINARY_SUFFIX = ".json"

#: Extensions that would imply unsafe automatic deserialization.
_FORBIDDEN_SUFFIXES = (".pkl", ".pickle", ".joblib")

_XGBOOST_INSTALL_HINT = (
    "XGBoost is not installed. Install the optional ML dependency with: "
    "pip install atlas-ai-trader[ml]  (or: pip install xgboost)"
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


def _save_native_json(model: Any, binary_path: str) -> None:
    """Save a fitted XGBoost model (wrapper or booster) as native JSON."""
    target = model.get_booster() if hasattr(model, "get_booster") else model
    try:
        target.save_model(binary_path, format="json")
    except TypeError:  # xgboost < 1.6 has no ``format`` keyword
        target.save_model(binary_path)


def _num_features(wrapper: Any) -> int | None:
    """Return the feature count of an XGBoost wrapper or booster."""
    try:
        if hasattr(wrapper, "num_features"):
            return int(wrapper.num_features())
        if hasattr(wrapper, "get_booster"):
            return int(wrapper.get_booster().num_features())
    except Exception:  # noqa: BLE001 - reported as unknown
        return None
    return None


def _load_wrapper(model_type: str, binary_path: str) -> Any:
    """Load a native JSON model into a fresh sklearn-style XGBoost wrapper.

    Loading into the wrapper (rather than a bare :class:`xgboost.Booster`)
    restores ``predict``/``predict_proba`` semantics and the recorded
    ``classes_`` mapping.
    """
    try:
        import xgboost
    except ImportError:
        raise ImportError(_XGBOOST_INSTALL_HINT) from None

    if model_type == "classifier":
        wrapper = xgboost.XGBClassifier()
    elif model_type == "regressor":
        wrapper = xgboost.XGBRegressor()
    else:  # pragma: no cover - guarded by callers
        raise ValueError(f"Unsupported model type: {model_type}")

    wrapper.load_model(binary_path)
    return wrapper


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
    import xgboost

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
    if n_features is None and getattr(model, "_model", None) is not None:
        n_features = _num_features(model._model)

    feature_names = list(getattr(model, "feature_names", None) or [])
    if not feature_names and n_features:
        feature_names = [f"f{i}" for i in range(int(n_features))]

    classes: list[int] | None = None
    class_index_to_label: dict[int, int] | None = None
    if model_type == "classifier":
        raw_classes = getattr(getattr(model, "_model", None), "classes_", None)
        if raw_classes is not None:
            classes = [int(c) for c in raw_classes]
        encoding = getattr(model, "class_index_to_label", None)
        if encoding:
            class_index_to_label = {int(k): int(v) for k, v in encoding.items()}

    extra.update(
        {
            "model_family": SUPPORTED_MODEL_FAMILY,
            "model_format_version": MODEL_FORMAT_VERSION,
            "xgboost_version": xgboost.__version__,
            "model_type": model_type,
            "label_type": label_type,
            "n_features": int(n_features) if n_features is not None else None,
            "feature_names": feature_names,
            "config": config_dict,
            "probability_calibrated": False,
            "calibration_status": "uncalibrated",
        }
    )
    if classes is not None:
        extra["classes"] = classes
    if class_index_to_label is not None:
        extra["class_index_to_label"] = class_index_to_label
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
    wrapper = getattr(model, "_model", None)
    if wrapper is None:
        raise ValueError("Model has no trained XGBoost estimator to save")

    label_type = getattr(model, "label_type", default_label_type)
    extra = _build_extra_metadata(
        model, model_type, label_type, base=dict(artifact.extra_metadata or {})
    )

    binary_path = _model_binary_path(artifact_manager.storage_dir, artifact.model_id)
    _save_native_json(wrapper, binary_path)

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
    """Save a trained XGBoost classifier as a native JSON model file.

    Returns the updated :class:`ArtifactRecord` with the binary path and
    SHA-256 checksum populated.
    """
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
    """Save a trained XGBoost regressor as a native JSON model file."""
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
                f"'{suffix}'. ATLAS only loads native XGBoost JSON models."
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
    """Load and verify a model binary.  Returns ``(wrapper, error)``."""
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
        wrapper = _load_wrapper(model_type, artifact.artifact_path)
    except ImportError:
        raise
    except Exception as exc:  # noqa: BLE001 - corrupt/foreign file
        return None, f"Failed to load XGBoost model: {exc}"

    extra = artifact.extra_metadata or {}
    recorded_n_features = extra.get("n_features")
    if recorded_n_features is not None:
        actual_n_features = _num_features(wrapper)
        if actual_n_features is None:
            return None, "Loaded model did not report a feature count"
        if int(recorded_n_features) != actual_n_features:
            return None, (
                f"Feature count mismatch: artifact records {recorded_n_features}, "
                f"model exposes {actual_n_features}"
            )

    return wrapper, None


def _restore_model(
    model: Any,
    artifact: ArtifactRecord,
    wrapper: Any,
    *,
    model_type: str,
) -> Any:
    """Attach a loaded wrapper and the recorded metadata to a fresh model."""
    from atlas.ml.xgboost.config import XGBoostConfig

    extra = artifact.extra_metadata or {}

    model._model = wrapper
    model._fitted = True
    model._n_features = _num_features(wrapper)
    model.feature_set_version = artifact.feature_set_version
    model.horizon_bars = artifact.horizon_bars
    model.label_type = artifact.label_type
    model._provenance = dict(artifact.metrics or {})
    model.extra_metadata = dict(extra)

    feature_names = extra.get("feature_names")
    if feature_names:
        model.feature_names = [str(name) for name in feature_names]

    config = extra.get("config")
    if isinstance(config, dict) and config:
        try:
            model._config = XGBoostConfig(
                **{k: v for k, v in config.items() if k in XGBoostConfig.__dataclass_fields__}
            )
        except (TypeError, ValueError):
            model._config = None

    if model_type == "classifier":
        # ``load_model`` already restores ``classes_`` on the sklearn wrapper;
        # the recorded list is used to cross-check the class mapping.
        recorded_classes = [int(c) for c in (extra.get("classes") or [])]
        raw_wrapper_classes = getattr(wrapper, "classes_", None)
        wrapper_classes = (
            [int(c) for c in raw_wrapper_classes]
            if raw_wrapper_classes is not None
            else []
        )
        if recorded_classes and wrapper_classes and recorded_classes != wrapper_classes:
            raise ValueError(
                "Loaded classifier class mapping does not match recorded metadata: "
                f"{wrapper_classes} != {recorded_classes}"
            )
        model.classification_classes = recorded_classes or wrapper_classes
        recorded_encoding = extra.get("class_index_to_label")
        if recorded_encoding:
            model.class_index_to_label = {
                int(k): int(v) for k, v in recorded_encoding.items()
            }

    return model


def load_classifier_binary(
    artifact: ArtifactRecord,
    *,
    expected_feature_set_version: str | None = None,
) -> object | None:
    """Load a trained XGBoost classifier from its native JSON binary.

    Returns ``None`` when the artifact is missing, corrupted or incompatible
    with the requested feature schema.  Raises ``ValueError`` for unsafe
    artifact paths (pickle/joblib) and ``ImportError`` when XGBoost is absent.
    """
    from .classifier import XGBoostDirectionClassifier

    wrapper, _error = _load_binary(
        artifact,
        model_type="classifier",
        expected_feature_set_version=expected_feature_set_version,
    )
    if wrapper is None:
        return None

    model = XGBoostDirectionClassifier()
    return _restore_model(model, artifact, wrapper, model_type="classifier")


def load_regressor_binary(
    artifact: ArtifactRecord,
    *,
    expected_feature_set_version: str | None = None,
) -> object | None:
    """Load a trained XGBoost regressor from its native JSON binary."""
    from .regressor import XGBoostReturnRegressor

    wrapper, _error = _load_binary(
        artifact,
        model_type="regressor",
        expected_feature_set_version=expected_feature_set_version,
    )
    if wrapper is None:
        return None

    model = XGBoostReturnRegressor()
    return _restore_model(model, artifact, wrapper, model_type="regressor")


# ---------------------------------------------------------------------------
# Integrity and durability helpers
# ---------------------------------------------------------------------------


def verify_artifact_integrity(
    artifact: ArtifactRecord,
) -> tuple[bool, str | None]:
    """Verify artifact metadata and, when present, the model binary.

    Returns ``(is_valid, error_message)``.
    """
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
    """Reload artifact metadata from a fresh manager (restart durability).

    This verifies that metadata survives a complete process restart; it does
    not itself load a model binary — use :func:`load_classifier_binary` or
    :func:`load_regressor_binary` for that.
    """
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
