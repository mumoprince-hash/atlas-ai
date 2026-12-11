from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime
from typing import Any

from atlas.intelligence.base import Prediction

from .models import canonical_json, sha256_text, utc_now_iso


def _dt_iso(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def prediction_to_ledger_payload(
    prediction: Any,
    *,
    instrument: str | None = None,
    asset_class: str = "unknown",
    prediction_type: str | None = None,
    model_family: str | None = None,
    model_id: str | None = None,
    model_version: str = "unknown",
    model_artifact_checksum: str | None = None,
    feature_set_version: str | None = None,
    feature_schema: list[str] | tuple[str, ...] | None = None,
    feature_ordering: list[str] | tuple[str, ...] | None = None,
    feature_snapshot: dict[str, Any] | None = None,
    decision_timestamp: str | None = None,
    prediction_timestamp: str | None = None,
    decision_candle_timestamp: str | None = None,
    decision_bar_index: int | None = None,
    intended_target_definition: str | None = None,
    data_source: str = "unknown",
    candle_data_checksum: str | None = None,
    calibration_status: str | None = None,
    calibration_artifact_id: str | None = None,
    calibration_artifact_checksum: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize supported prediction objects into a ledger payload.

    Supports atlas.intelligence.base.Prediction / ModelPrediction-like objects and dicts.
    Does not execute trades or modify risk/model state.
    """
    if is_dataclass(prediction) and not isinstance(prediction, type):
        data = asdict(prediction)
    elif isinstance(prediction, dict):
        data = dict(prediction)
    else:
        raise TypeError(f"unsupported prediction type: {type(prediction)!r}")

    symbol = instrument or data.get("symbol") or data.get("instrument")
    if not symbol:
        raise ValueError("instrument/symbol is required")
    timeframe = data.get("timeframe")
    if not timeframe:
        raise ValueError("timeframe is required")

    direction = data.get("direction")
    probability = data.get("probability")
    confidence = data.get("confidence")
    horizon_bars = int(data.get("horizon_bars", 1))
    as_of = data.get("as_of")
    decision_ts = decision_timestamp or data.get("decision_timestamp") or (_dt_iso(as_of) if as_of is not None else None)
    if decision_ts is None:
        raise ValueError("decision_timestamp/as_of is required")
    pred_ts = prediction_timestamp or data.get("prediction_timestamp") or utc_now_iso()
    candle_ts = decision_candle_timestamp or data.get("decision_candle_timestamp") or decision_ts
    schema = tuple(feature_schema or data.get("feature_schema") or ())
    ordering = tuple(feature_ordering or data.get("feature_ordering") or schema)
    snapshot = feature_snapshot or data.get("feature_snapshot") or {}
    snapshot_checksum = sha256_text(canonical_json({"schema": list(schema), "ordering": list(ordering), "values": snapshot}))

    ptype = prediction_type
    if ptype is None:
        if "predicted_value" in data and probability is None and confidence is None:
            ptype = "regression"
        elif data.get("engine") == "adaptive_ensemble" or data.get("engine") == "ensemble":
            ptype = "ensemble"
        elif data.get("engine", "").startswith("strategy_") or data.get("engine") in {"trend", "mean_reversion", "momentum", "breakout", "volatility", "regime_switching"}:
            ptype = "strategy_signal"
        else:
            ptype = "classification"

    target_def = intended_target_definition
    if target_def is None:
        if ptype == "regression":
            target_def = f"forward_return_h{horizon_bars}"
        else:
            target_def = f"directional_outcome_h{horizon_bars}"

    calib_status = calibration_status or data.get("calibration_status")
    md = {
        "source_engine": data.get("engine"),
        "rationale": data.get("rationale"),
        "regime": data.get("regime"),
        "diagnostics": data.get("diagnostics", {}),
    }
    if metadata:
        md.update(metadata)

    return {
        "instrument": str(symbol),
        "asset_class": asset_class,
        "timeframe": str(timeframe),
        "direction": int(direction) if direction is not None else None,
        "prediction_type": ptype,
        "predicted_probability": float(probability) if probability is not None else None,
        "predicted_confidence": float(confidence) if confidence is not None else None,
        "predicted_value": float(data["predicted_value"]) if data.get("predicted_value") is not None else None,
        "calibration_status": calib_status,
        "calibration_artifact_id": calibration_artifact_id,
        "calibration_artifact_checksum": calibration_artifact_checksum,
        "model_family": model_family or data.get("model_family") or data.get("engine") or "unknown",
        "model_id": model_id or data.get("model_id") or data.get("engine") or "unknown",
        "model_version": str(model_version),
        "model_artifact_checksum": model_artifact_checksum,
        "feature_set_version": feature_set_version,
        "feature_schema": schema,
        "feature_ordering": ordering,
        "decision_timestamp": decision_ts,
        "prediction_timestamp": pred_ts,
        "decision_candle_timestamp": candle_ts,
        "decision_bar_index": decision_bar_index,
        "horizon_bars": horizon_bars,
        "intended_target_definition": target_def,
        "data_source": data_source,
        "candle_data_checksum": candle_data_checksum,
        "feature_snapshot": snapshot,
        "feature_snapshot_checksum": snapshot_checksum,
        "metadata": md,
    }


def from_intelligence_prediction(prediction: Prediction, **kwargs: Any) -> dict[str, Any]:
    return prediction_to_ledger_payload(prediction, **kwargs)
