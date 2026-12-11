from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class PredictionStatus(str, Enum):
    RECORDED = "RECORDED"
    PENDING_OUTCOME = "PENDING_OUTCOME"
    MATURED = "MATURED"
    INVALID = "INVALID"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class OutcomeStatus(str, Enum):
    PENDING = "PENDING"
    MATURED = "MATURED"
    INVALID = "INVALID"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class PredictionRecord:
    prediction_id: str
    instrument: str
    asset_class: str
    timeframe: str
    direction: int | None
    prediction_type: str  # classification|regression|strategy_signal|ensemble
    predicted_probability: float | None
    predicted_confidence: float | None
    predicted_value: float | None
    calibration_status: str | None
    calibration_artifact_id: str | None
    calibration_artifact_checksum: str | None
    model_family: str
    model_id: str
    model_version: str
    model_artifact_checksum: str | None
    feature_set_version: str | None
    feature_schema: tuple[str, ...]
    feature_ordering: tuple[str, ...]
    decision_timestamp: str
    prediction_timestamp: str
    decision_candle_timestamp: str
    decision_bar_index: int | None
    horizon_bars: int
    intended_target_definition: str
    data_source: str
    candle_data_checksum: str | None
    feature_snapshot: dict[str, Any]
    feature_snapshot_checksum: str | None
    status: PredictionStatus
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OutcomeRecord:
    outcome_id: str
    prediction_id: str
    outcome_type: str
    decision_timestamp: str
    measurement_start_timestamp: str
    measurement_end_timestamp: str
    actual_value: float | None
    actual_direction: int | None
    realized_forward_return: float | None
    outcome_status: OutcomeStatus
    source_candle_references: dict[str, Any]
    outcome_calculation_version: str
    maturity_timestamp: str | None
    created_at: str
    idempotency_key: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PredictionLinkRecord:
    link_id: str
    prediction_id: str
    account_id: str | None = None
    trade_proposal_id: str | None = None
    risk_decision_id: str | None = None
    order_id: str | None = None
    fill_id: str | None = None
    position_id: str | None = None
    closed_trade_id: str | None = None
    link_type: str = "paper_trade"
    created_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)
