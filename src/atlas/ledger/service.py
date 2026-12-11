from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from atlas.models import Candle

from .adapters import prediction_to_ledger_payload
from .models import (
    OutcomeRecord,
    OutcomeStatus,
    PredictionLinkRecord,
    PredictionRecord,
    PredictionStatus,
    canonical_json,
    sha256_text,
    utc_now_iso,
)
from .store import LedgerStore, LedgerStoreError

OUTCOME_CALC_VERSION = "m610-v1"


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class LedgerService:
    def __init__(self, store: LedgerStore) -> None:
        self.store = store

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def record_prediction(self, prediction: Any = None, /, **kwargs: Any) -> PredictionRecord:
        if prediction is None and "payload" in kwargs:
            payload = prediction_to_ledger_payload(kwargs.pop("payload"), **kwargs)
        elif prediction is None:
            payload = prediction_to_ledger_payload(kwargs)
        else:
            payload = prediction_to_ledger_payload(prediction, **kwargs)
        required = ["instrument", "asset_class", "timeframe", "prediction_type", "model_family", "model_id", "model_version", "decision_timestamp", "prediction_timestamp", "decision_candle_timestamp", "horizon_bars", "intended_target_definition", "data_source"]
        missing = [k for k in required if k not in payload]
        if missing:
            raise ValueError(f"missing prediction payload fields: {missing}")
        record = PredictionRecord(
            prediction_id=payload.get("prediction_id") or _id("pred"),
            instrument=payload["instrument"],
            asset_class=payload.get("asset_class", "unknown"),
            timeframe=payload["timeframe"],
            direction=payload.get("direction"),
            prediction_type=payload["prediction_type"],
            predicted_probability=payload.get("predicted_probability"),
            predicted_confidence=payload.get("predicted_confidence"),
            predicted_value=payload.get("predicted_value"),
            calibration_status=payload.get("calibration_status"),
            calibration_artifact_id=payload.get("calibration_artifact_id"),
            calibration_artifact_checksum=payload.get("calibration_artifact_checksum"),
            model_family=payload["model_family"],
            model_id=payload["model_id"],
            model_version=str(payload.get("model_version", "unknown")),
            model_artifact_checksum=payload.get("model_artifact_checksum"),
            feature_set_version=payload.get("feature_set_version"),
            feature_schema=tuple(payload.get("feature_schema") or ()),
            feature_ordering=tuple(payload.get("feature_ordering") or payload.get("feature_schema") or ()),
            decision_timestamp=payload["decision_timestamp"],
            prediction_timestamp=payload["prediction_timestamp"],
            decision_candle_timestamp=payload["decision_candle_timestamp"],
            decision_bar_index=payload.get("decision_bar_index"),
            horizon_bars=int(payload["horizon_bars"]),
            intended_target_definition=payload["intended_target_definition"],
            data_source=payload.get("data_source", "unknown"),
            candle_data_checksum=payload.get("candle_data_checksum"),
            feature_snapshot=dict(payload.get("feature_snapshot") or {}),
            feature_snapshot_checksum=payload.get("feature_snapshot_checksum"),
            status=PredictionStatus.PENDING_OUTCOME,
            created_at=payload.get("created_at") or utc_now_iso(),
            metadata=dict(payload.get("metadata") or {}),
        )
        self.store.insert_prediction(record)
        return record

    # ------------------------------------------------------------------
    # Outcome evaluation
    # ------------------------------------------------------------------
    def evaluate_outcome(
        self,
        prediction_id: str,
        candles: list[Candle] | tuple[Candle, ...],
        *,
        outcome_type: str | None = None,
        calculation_version: str = OUTCOME_CALC_VERSION,
        max_staleness_seconds: int | None = None,
    ) -> OutcomeRecord:
        pred = self.store.get_prediction(prediction_id)
        if pred is None:
            raise LedgerStoreError(f"prediction not found: {prediction_id}")
        ot = outcome_type or ("regression" if pred.prediction_type == "regression" else "directional")
        idempotency_key = sha256_text(canonical_json({
            "prediction_id": pred.prediction_id,
            "outcome_type": ot,
            "horizon_bars": pred.horizon_bars,
            "calculation_version": calculation_version,
            "decision_candle_timestamp": pred.decision_candle_timestamp,
        }))
        existing = self.store.get_outcome_by_prediction(pred.prediction_id, outcome_type=ot, calculation_version=calculation_version)
        if existing is not None and existing.idempotency_key == idempotency_key:
            return existing

        original = list(candles)
        # Validate chronological order strictly on provided sequence
        for i in range(1, len(original)):
            if original[i].timestamp <= original[i - 1].timestamp:
                return self._store_outcome(pred, ot, calculation_version, idempotency_key, OutcomeStatus.INVALID,
                    reason="non-chronological candle series", refs={})
        series = original
        if max_staleness_seconds is not None and series:
            latest = series[-1].timestamp
            decision_dt = _parse_iso(pred.decision_candle_timestamp)
            age = (latest - decision_dt).total_seconds()
            if age < 0:
                return self._store_outcome(pred, ot, calculation_version, idempotency_key, OutcomeStatus.INVALID,
                    reason="stale/invalid future data ordering", refs={"age_seconds": age})

        # locate decision candle
        decision_idx = pred.decision_bar_index
        decision_candle = None
        if decision_idx is not None and 0 <= decision_idx < len(series):
            if series[decision_idx].timestamp.isoformat() == pred.decision_candle_timestamp:
                decision_candle = series[decision_idx]
            else:
                decision_idx = None
        if decision_candle is None:
            for i, c in enumerate(series):
                if c.timestamp.isoformat() == pred.decision_candle_timestamp:
                    decision_idx = i
                    decision_candle = c
                    break
        if decision_candle is None or decision_idx is None:
            return self._store_outcome(pred, ot, calculation_version, idempotency_key, OutcomeStatus.INSUFFICIENT_DATA,
                reason="decision candle not found", refs={"decision_candle_timestamp": pred.decision_candle_timestamp})

        if not decision_candle.is_valid():
            return self._store_outcome(pred, ot, calculation_version, idempotency_key, OutcomeStatus.INVALID,
                reason="invalid decision candle", refs={"decision_index": decision_idx})

        target_idx = decision_idx + pred.horizon_bars
        if target_idx >= len(series):
            return self._store_outcome(pred, ot, calculation_version, idempotency_key, OutcomeStatus.PENDING,
                reason="insufficient future candles", refs={"decision_index": decision_idx, "required_index": target_idx, "available": len(series) - 1})

        # Ensure no missing/invalid candles in required window.
        window = series[decision_idx : target_idx + 1]
        for c in window:
            if not c.is_valid():
                return self._store_outcome(pred, ot, calculation_version, idempotency_key, OutcomeStatus.INVALID,
                    reason="invalid candle in outcome window", refs={"decision_index": decision_idx, "target_index": target_idx})
        target_candle = series[target_idx]
        if target_candle.timestamp <= decision_candle.timestamp:
            return self._store_outcome(pred, ot, calculation_version, idempotency_key, OutcomeStatus.INVALID,
                reason="target candle not after decision candle", refs={})

        # Compute outcome (only after full horizon exists)
        start_price = float(decision_candle.close)
        end_price = float(target_candle.close)
        if start_price == 0:
            return self._store_outcome(pred, ot, calculation_version, idempotency_key, OutcomeStatus.INVALID,
                reason="zero decision close", refs={"decision_index": decision_idx, "target_index": target_idx})
        forward_return = (end_price - start_price) / start_price
        actual_direction = 1 if end_price > start_price else (-1 if end_price < start_price else 0)
        actual_value = forward_return if ot == "regression" else float(actual_direction)
        refs = {
            "decision_index": decision_idx,
            "target_index": target_idx,
            "decision_candle_timestamp": decision_candle.timestamp.isoformat(),
            "target_candle_timestamp": target_candle.timestamp.isoformat(),
            "decision_close": start_price,
            "target_close": end_price,
        }
        return self._store_outcome(
            pred, ot, calculation_version, idempotency_key, OutcomeStatus.MATURED,
            reason=None, refs=refs,
            actual_value=actual_value,
            actual_direction=actual_direction,
            realized_forward_return=forward_return,
            measurement_start=decision_candle.timestamp.isoformat(),
            measurement_end=target_candle.timestamp.isoformat(),
        )

    def _store_outcome(
        self,
        pred: PredictionRecord,
        outcome_type: str,
        calculation_version: str,
        idempotency_key: str,
        status: OutcomeStatus,
        *,
        reason: str | None,
        refs: dict[str, Any],
        actual_value: float | None = None,
        actual_direction: int | None = None,
        realized_forward_return: float | None = None,
        measurement_start: str | None = None,
        measurement_end: str | None = None,
    ) -> OutcomeRecord:
        now = utc_now_iso()
        record = OutcomeRecord(
            outcome_id=_id("out"),
            prediction_id=pred.prediction_id,
            outcome_type=outcome_type,
            decision_timestamp=pred.decision_timestamp,
            measurement_start_timestamp=measurement_start or pred.decision_candle_timestamp,
            measurement_end_timestamp=measurement_end or pred.decision_candle_timestamp,
            actual_value=actual_value,
            actual_direction=actual_direction,
            realized_forward_return=realized_forward_return,
            outcome_status=status,
            source_candle_references=refs,
            outcome_calculation_version=calculation_version,
            maturity_timestamp=now if status == OutcomeStatus.MATURED else None,
            created_at=now,
            idempotency_key=idempotency_key,
            metadata={"reason": reason} if reason else {},
        )
        return self.store.insert_outcome(record)

    # ------------------------------------------------------------------
    # Links
    # ------------------------------------------------------------------
    def link_prediction(
        self,
        prediction_id: str,
        *,
        account_id: str | None = None,
        trade_proposal_id: str | None = None,
        risk_decision_id: str | None = None,
        order_id: str | None = None,
        fill_id: str | None = None,
        position_id: str | None = None,
        closed_trade_id: str | None = None,
        link_type: str = "paper_trade",
        metadata: dict[str, Any] | None = None,
        link_id: str | None = None,
    ) -> PredictionLinkRecord:
        if self.store.get_prediction(prediction_id) is None:
            raise LedgerStoreError(f"prediction not found: {prediction_id}")
        md = dict(metadata or {})
        # Deterministic logical identity for idempotent cross-DB retries/reconciliation.
        # Same execution-to-prediction logical relationship => same link id.
        execution_id = md.get("execution_id")
        if execution_id:
            identity = {
                "prediction_id": prediction_id,
                "link_type": link_type,
                "execution_id": execution_id,
            }
        else:
            identity = {
                "prediction_id": prediction_id,
                "account_id": account_id,
                "trade_proposal_id": trade_proposal_id,
                "risk_decision_id": risk_decision_id,
                "order_id": order_id,
                "fill_id": fill_id,
                "position_id": position_id,
                "closed_trade_id": closed_trade_id,
                "link_type": link_type,
            }
        logical_id = link_id or ("plink_" + sha256_text(canonical_json(identity))[:24])
        link = PredictionLinkRecord(
            link_id=logical_id,
            prediction_id=prediction_id,
            account_id=account_id,
            trade_proposal_id=trade_proposal_id,
            risk_decision_id=risk_decision_id,
            order_id=order_id,
            fill_id=fill_id,
            position_id=position_id,
            closed_trade_id=closed_trade_id,
            link_type=link_type,
            created_at=utc_now_iso(),
            metadata=md,
        )
        return self.store.insert_link(link)

    # ------------------------------------------------------------------
    # Queries / reporting
    # ------------------------------------------------------------------
    def get_prediction(self, prediction_id: str) -> PredictionRecord | None:
        return self.store.get_prediction(prediction_id)

    def list_predictions(self, **filters: Any) -> list[PredictionRecord]:
        return self.store.list_predictions(**filters)

    def list_pending(self) -> list[PredictionRecord]:
        # Pending = predictions with no matured outcome (includes no outcome / pending outcome)
        preds = self.store.list_predictions()
        out: list[PredictionRecord] = []
        for p in preds:
            o = self.store.get_outcome_by_prediction(p.prediction_id)
            if o is None or o.outcome_status == OutcomeStatus.PENDING:
                out.append(p)
        return out

    def matured_outcomes(self) -> list[OutcomeRecord]:
        return self.store.list_outcomes(status=OutcomeStatus.MATURED.value)

    def matured_outcomes_for_intelligence(self) -> list[OutcomeRecord]:
        """Only matured outcomes may be used by downstream intelligence."""
        return [o for o in self.matured_outcomes() if o.outcome_status == OutcomeStatus.MATURED]

    def report(self) -> dict[str, Any]:
        preds = self.store.list_predictions()
        outcomes = self.store.list_outcomes()
        matured = [o for o in outcomes if o.outcome_status == OutcomeStatus.MATURED]
        by_model: dict[str, dict[str, Any]] = {}
        by_instrument: dict[str, dict[str, Any]] = {}
        for p in preds:
            by_model.setdefault(p.model_id, {"count": 0, "matured": 0}).update()
            by_model[p.model_id]["count"] += 1
            by_instrument.setdefault(p.instrument, {"count": 0, "matured": 0})
            by_instrument[p.instrument]["count"] += 1
        for o in matured:
            p = self.store.get_prediction(o.prediction_id)
            if p is None:
                continue
            by_model.setdefault(p.model_id, {"count": 0, "matured": 0})["matured"] += 1
            by_instrument.setdefault(p.instrument, {"count": 0, "matured": 0})["matured"] += 1
            # directional accuracy only for comparable types
            if p.prediction_type in {"classification", "strategy_signal", "ensemble"} and p.direction is not None and o.actual_direction is not None:
                m = by_model[p.model_id]
                m["directional_scored"] = m.get("directional_scored", 0) + 1
                m["directional_correct"] = m.get("directional_correct", 0) + int(p.direction == o.actual_direction)
            if o.realized_forward_return is not None:
                m = by_model[p.model_id]
                m.setdefault("forward_returns", []).append(o.realized_forward_return)
        # finalize return summaries
        for m in by_model.values():
            returns = m.pop("forward_returns", [])
            if returns:
                m["mean_forward_return"] = sum(returns) / len(returns)
                m["return_count"] = len(returns)
        return {
            "prediction_count": len(preds),
            "outcome_count": len(outcomes),
            "matured_count": len(matured),
            "pending_count": sum(1 for o in outcomes if o.outcome_status == OutcomeStatus.PENDING),
            "invalid_count": sum(1 for o in outcomes if o.outcome_status == OutcomeStatus.INVALID),
            "insufficient_data_count": sum(1 for o in outcomes if o.outcome_status == OutcomeStatus.INSUFFICIENT_DATA),
            "maturity_rate": (len(matured) / len(outcomes)) if outcomes else None,
            "by_model": by_model,
            "by_instrument": by_instrument,
        }

    def reconcile(self) -> dict[str, Any]:
        issues = []
        issues.extend(self.store.integrity_check())
        issues.extend(self.store.foreign_key_check())
        preds = self.store.list_predictions()
        seen = set()
        for p in preds:
            if p.prediction_id in seen:
                issues.append(f"duplicate prediction_id {p.prediction_id}")
            seen.add(p.prediction_id)
        outcomes = self.store.list_outcomes()
        seen_ok = set()
        for o in outcomes:
            if o.idempotency_key in seen_ok:
                issues.append(f"duplicate outcome idempotency_key {o.idempotency_key}")
            seen_ok.add(o.idempotency_key)
            if self.store.get_prediction(o.prediction_id) is None:
                issues.append(f"outcome {o.outcome_id} missing prediction {o.prediction_id}")
        return {"ok": len(issues) == 0, "issues": issues, "prediction_count": len(preds), "outcome_count": len(outcomes)}
