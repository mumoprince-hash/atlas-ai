from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import (
    OutcomeRecord,
    OutcomeStatus,
    PredictionLinkRecord,
    PredictionRecord,
    PredictionStatus,
)

SCHEMA_VERSION = 1


class LedgerStoreError(RuntimeError):
    pass


def _dt_now() -> str:
    return datetime.now(UTC).isoformat()


class LedgerStore:
    """SQLite persistence for prediction ledger (append-only predictions/outcomes)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            with suppress(Exception):
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    def _initialize(self) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER NOT NULL,
                    applied_at TEXT NOT NULL
                )
                """
            )
            row = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
            current = int(row["v"]) if row and row["v"] is not None else 0
            if current < 1:
                self._apply_v1(conn)
                conn.execute("INSERT INTO schema_version(version, applied_at) VALUES (?, ?)", (1, _dt_now()))
            elif current > SCHEMA_VERSION:
                raise LedgerStoreError(f"Database schema version {current} is newer than supported {SCHEMA_VERSION}")

    def _apply_v1(self, conn: sqlite3.Connection) -> None:
        statements = [
            """
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY,
                instrument TEXT NOT NULL,
                asset_class TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                direction INTEGER,
                prediction_type TEXT NOT NULL,
                predicted_probability REAL,
                predicted_confidence REAL,
                predicted_value REAL,
                calibration_status TEXT,
                calibration_artifact_id TEXT,
                calibration_artifact_checksum TEXT,
                model_family TEXT NOT NULL,
                model_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                model_artifact_checksum TEXT,
                feature_set_version TEXT,
                feature_schema_json TEXT NOT NULL,
                feature_ordering_json TEXT NOT NULL,
                decision_timestamp TEXT NOT NULL,
                prediction_timestamp TEXT NOT NULL,
                decision_candle_timestamp TEXT NOT NULL,
                decision_bar_index INTEGER,
                horizon_bars INTEGER NOT NULL,
                intended_target_definition TEXT NOT NULL,
                data_source TEXT NOT NULL,
                candle_data_checksum TEXT,
                feature_snapshot_json TEXT NOT NULL,
                feature_snapshot_checksum TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_predictions_instrument ON predictions(instrument)",
            "CREATE INDEX IF NOT EXISTS idx_predictions_model ON predictions(model_id)",
            "CREATE INDEX IF NOT EXISTS idx_predictions_timeframe ON predictions(timeframe)",
            "CREATE INDEX IF NOT EXISTS idx_predictions_decision_ts ON predictions(decision_timestamp)",
            "CREATE INDEX IF NOT EXISTS idx_predictions_status ON predictions(status)",
            """
            CREATE TABLE IF NOT EXISTS outcomes (
                outcome_id TEXT PRIMARY KEY,
                prediction_id TEXT NOT NULL REFERENCES predictions(prediction_id) ON DELETE RESTRICT,
                outcome_type TEXT NOT NULL,
                decision_timestamp TEXT NOT NULL,
                measurement_start_timestamp TEXT NOT NULL,
                measurement_end_timestamp TEXT NOT NULL,
                actual_value REAL,
                actual_direction INTEGER,
                realized_forward_return REAL,
                outcome_status TEXT NOT NULL,
                source_candle_references_json TEXT NOT NULL,
                outcome_calculation_version TEXT NOT NULL,
                maturity_timestamp TEXT,
                created_at TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_outcomes_prediction ON outcomes(prediction_id)",
            "CREATE INDEX IF NOT EXISTS idx_outcomes_status ON outcomes(outcome_status)",
            """
            CREATE TABLE IF NOT EXISTS prediction_links (
                link_id TEXT PRIMARY KEY,
                prediction_id TEXT NOT NULL REFERENCES predictions(prediction_id) ON DELETE RESTRICT,
                account_id TEXT,
                trade_proposal_id TEXT,
                risk_decision_id TEXT,
                order_id TEXT,
                fill_id TEXT,
                position_id TEXT,
                closed_trade_id TEXT,
                link_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_links_prediction ON prediction_links(prediction_id)",
            "CREATE INDEX IF NOT EXISTS idx_links_order ON prediction_links(order_id)",
            """
            CREATE TABLE IF NOT EXISTS prediction_events (
                event_id TEXT PRIMARY KEY,
                prediction_id TEXT NOT NULL REFERENCES predictions(prediction_id) ON DELETE RESTRICT,
                event_type TEXT NOT NULL,
                event_timestamp TEXT NOT NULL,
                payload_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_events_prediction ON prediction_events(prediction_id)",
        ]
        for stmt in statements:
            conn.execute(stmt)

    # ------------------------------------------------------------------
    # Predictions (append-only)
    # ------------------------------------------------------------------
    def insert_prediction(self, record: PredictionRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    prediction_id, instrument, asset_class, timeframe, direction, prediction_type,
                    predicted_probability, predicted_confidence, predicted_value, calibration_status,
                    calibration_artifact_id, calibration_artifact_checksum, model_family, model_id,
                    model_version, model_artifact_checksum, feature_set_version, feature_schema_json,
                    feature_ordering_json, decision_timestamp, prediction_timestamp, decision_candle_timestamp,
                    decision_bar_index, horizon_bars, intended_target_definition, data_source,
                    candle_data_checksum, feature_snapshot_json, feature_snapshot_checksum, status, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._prediction_row(record),
            )
            conn.execute(
                """
                INSERT INTO prediction_events (event_id, prediction_id, event_type, event_timestamp, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (f"evt_{record.prediction_id}_created", record.prediction_id, "PREDICTION_RECORDED", record.created_at, json.dumps({"status": record.status.value}, sort_keys=True)),
            )

    def get_prediction(self, prediction_id: str) -> PredictionRecord | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM predictions WHERE prediction_id = ?", (prediction_id,)).fetchone()
        return self._prediction_from_row(row) if row else None

    def list_predictions(
        self,
        *,
        instrument: str | None = None,
        model_id: str | None = None,
        timeframe: str | None = None,
        status: str | None = None,
        start_ts: str | None = None,
        end_ts: str | None = None,
        limit: int | None = None,
    ) -> list[PredictionRecord]:
        q = "SELECT * FROM predictions WHERE 1=1"
        params: list[Any] = []
        if instrument:
            q += " AND instrument = ?"
            params.append(instrument)
        if model_id:
            q += " AND model_id = ?"
            params.append(model_id)
        if timeframe:
            q += " AND timeframe = ?"
            params.append(timeframe)
        if status:
            q += " AND status = ?"
            params.append(status)
        if start_ts:
            q += " AND decision_timestamp >= ?"
            params.append(start_ts)
        if end_ts:
            q += " AND decision_timestamp <= ?"
            params.append(end_ts)
        q += " ORDER BY decision_timestamp ASC, prediction_id ASC"
        if limit is not None:
            q += " LIMIT ?"
            params.append(int(limit))
        with self.read_conn() as conn:
            rows = conn.execute(q, params).fetchall()
        return [self._prediction_from_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Outcomes (append-only, idempotent)
    # ------------------------------------------------------------------
    def insert_outcome(self, record: OutcomeRecord) -> OutcomeRecord:
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM outcomes WHERE idempotency_key = ?",
                (record.idempotency_key,),
            ).fetchone()
            if existing is not None:
                return self._outcome_from_row(existing)
            conn.execute(
                """
                INSERT INTO outcomes (
                    outcome_id, prediction_id, outcome_type, decision_timestamp, measurement_start_timestamp,
                    measurement_end_timestamp, actual_value, actual_direction, realized_forward_return,
                    outcome_status, source_candle_references_json, outcome_calculation_version,
                    maturity_timestamp, created_at, idempotency_key, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._outcome_row(record),
            )
            # record event (append-only). Do not mutate prediction row.
            conn.execute(
                """
                INSERT INTO prediction_events (event_id, prediction_id, event_type, event_timestamp, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    f"evt_{record.outcome_id}",
                    record.prediction_id,
                    f"OUTCOME_{record.outcome_status.value}",
                    record.created_at,
                    json.dumps({"outcome_id": record.outcome_id, "idempotency_key": record.idempotency_key}, sort_keys=True),
                ),
            )
            return record

    def get_outcome_by_prediction(
        self, prediction_id: str, *, outcome_type: str | None = None, calculation_version: str | None = None
    ) -> OutcomeRecord | None:
        q = "SELECT * FROM outcomes WHERE prediction_id = ?"
        params: list[Any] = [prediction_id]
        if outcome_type:
            q += " AND outcome_type = ?"
            params.append(outcome_type)
        if calculation_version:
            q += " AND outcome_calculation_version = ?"
            params.append(calculation_version)
        q += " ORDER BY created_at DESC LIMIT 1"
        with self.read_conn() as conn:
            row = conn.execute(q, params).fetchone()
        return self._outcome_from_row(row) if row else None

    def list_outcomes(self, *, prediction_id: str | None = None, status: str | None = None) -> list[OutcomeRecord]:
        q = "SELECT * FROM outcomes WHERE 1=1"
        params: list[Any] = []
        if prediction_id:
            q += " AND prediction_id = ?"
            params.append(prediction_id)
        if status:
            q += " AND outcome_status = ?"
            params.append(status)
        q += " ORDER BY created_at ASC, outcome_id ASC"
        with self.read_conn() as conn:
            rows = conn.execute(q, params).fetchall()
        return [self._outcome_from_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Links (append-only)
    # ------------------------------------------------------------------
    def insert_link(self, record: PredictionLinkRecord) -> PredictionLinkRecord:
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM prediction_links WHERE link_id = ?",
                (record.link_id,),
            ).fetchone()
            if existing is not None:
                return self._link_from_row(existing)
            conn.execute(
                """
                INSERT INTO prediction_links (
                    link_id, prediction_id, account_id, trade_proposal_id, risk_decision_id,
                    order_id, fill_id, position_id, closed_trade_id, link_type, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.link_id, record.prediction_id, record.account_id, record.trade_proposal_id,
                    record.risk_decision_id, record.order_id, record.fill_id, record.position_id,
                    record.closed_trade_id, record.link_type, record.created_at,
                    json.dumps(record.metadata, sort_keys=True, default=str),
                ),
            )
            return record

    def list_links(self, prediction_id: str) -> list[PredictionLinkRecord]:
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM prediction_links WHERE prediction_id = ? ORDER BY created_at ASC",
                (prediction_id,),
            ).fetchall()
        return [self._link_from_row(r) for r in rows]

    def list_predictions_with_links(self, *, has_trade: bool | None = None) -> list[PredictionRecord]:
        if has_trade is None:
            return self.list_predictions()
        if has_trade:
            q = """
                SELECT DISTINCT p.* FROM predictions p
                JOIN prediction_links l ON l.prediction_id = p.prediction_id
                WHERE l.order_id IS NOT NULL OR l.closed_trade_id IS NOT NULL OR l.trade_proposal_id IS NOT NULL
                ORDER BY p.decision_timestamp ASC
            """
        else:
            q = """
                SELECT p.* FROM predictions p
                LEFT JOIN prediction_links l ON l.prediction_id = p.prediction_id
                WHERE l.link_id IS NULL
                ORDER BY p.decision_timestamp ASC
            """
        with self.read_conn() as conn:
            rows = conn.execute(q).fetchall()
        return [self._prediction_from_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Integrity
    # ------------------------------------------------------------------
    def integrity_check(self) -> list[str]:
        with self.read_conn() as conn:
            rows = conn.execute("PRAGMA integrity_check").fetchall()
        results = [str(r[0]) for r in rows]
        return [] if results == ["ok"] else results

    def foreign_key_check(self) -> list[str]:
        with self.read_conn() as conn:
            rows = conn.execute("PRAGMA foreign_key_check").fetchall()
        return [str(tuple(r)) for r in rows]

    # ------------------------------------------------------------------
    # Mapping
    # ------------------------------------------------------------------
    @staticmethod
    def _prediction_row(r: PredictionRecord) -> tuple[Any, ...]:
        return (
            r.prediction_id, r.instrument, r.asset_class, r.timeframe, r.direction, r.prediction_type,
            r.predicted_probability, r.predicted_confidence, r.predicted_value, r.calibration_status,
            r.calibration_artifact_id, r.calibration_artifact_checksum, r.model_family, r.model_id,
            r.model_version, r.model_artifact_checksum, r.feature_set_version,
            json.dumps(list(r.feature_schema)), json.dumps(list(r.feature_ordering)),
            r.decision_timestamp, r.prediction_timestamp, r.decision_candle_timestamp,
            r.decision_bar_index, r.horizon_bars, r.intended_target_definition, r.data_source,
            r.candle_data_checksum, json.dumps(r.feature_snapshot, sort_keys=True, default=str),
            r.feature_snapshot_checksum, r.status.value, r.created_at,
            json.dumps(r.metadata, sort_keys=True, default=str),
        )

    @staticmethod
    def _prediction_from_row(row: sqlite3.Row) -> PredictionRecord:
        return PredictionRecord(
            prediction_id=row["prediction_id"],
            instrument=row["instrument"],
            asset_class=row["asset_class"],
            timeframe=row["timeframe"],
            direction=row["direction"],
            prediction_type=row["prediction_type"],
            predicted_probability=row["predicted_probability"],
            predicted_confidence=row["predicted_confidence"],
            predicted_value=row["predicted_value"],
            calibration_status=row["calibration_status"],
            calibration_artifact_id=row["calibration_artifact_id"],
            calibration_artifact_checksum=row["calibration_artifact_checksum"],
            model_family=row["model_family"],
            model_id=row["model_id"],
            model_version=row["model_version"],
            model_artifact_checksum=row["model_artifact_checksum"],
            feature_set_version=row["feature_set_version"],
            feature_schema=tuple(json.loads(row["feature_schema_json"])),
            feature_ordering=tuple(json.loads(row["feature_ordering_json"])),
            decision_timestamp=row["decision_timestamp"],
            prediction_timestamp=row["prediction_timestamp"],
            decision_candle_timestamp=row["decision_candle_timestamp"],
            decision_bar_index=row["decision_bar_index"],
            horizon_bars=int(row["horizon_bars"]),
            intended_target_definition=row["intended_target_definition"],
            data_source=row["data_source"],
            candle_data_checksum=row["candle_data_checksum"],
            feature_snapshot=json.loads(row["feature_snapshot_json"]),
            feature_snapshot_checksum=row["feature_snapshot_checksum"],
            status=PredictionStatus(row["status"]),
            created_at=row["created_at"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _outcome_row(r: OutcomeRecord) -> tuple[Any, ...]:
        return (
            r.outcome_id, r.prediction_id, r.outcome_type, r.decision_timestamp,
            r.measurement_start_timestamp, r.measurement_end_timestamp, r.actual_value,
            r.actual_direction, r.realized_forward_return, r.outcome_status.value,
            json.dumps(r.source_candle_references, sort_keys=True, default=str),
            r.outcome_calculation_version, r.maturity_timestamp, r.created_at,
            r.idempotency_key, json.dumps(r.metadata, sort_keys=True, default=str),
        )

    @staticmethod
    def _outcome_from_row(row: sqlite3.Row) -> OutcomeRecord:
        return OutcomeRecord(
            outcome_id=row["outcome_id"],
            prediction_id=row["prediction_id"],
            outcome_type=row["outcome_type"],
            decision_timestamp=row["decision_timestamp"],
            measurement_start_timestamp=row["measurement_start_timestamp"],
            measurement_end_timestamp=row["measurement_end_timestamp"],
            actual_value=row["actual_value"],
            actual_direction=row["actual_direction"],
            realized_forward_return=row["realized_forward_return"],
            outcome_status=OutcomeStatus(row["outcome_status"]),
            source_candle_references=json.loads(row["source_candle_references_json"]),
            outcome_calculation_version=row["outcome_calculation_version"],
            maturity_timestamp=row["maturity_timestamp"],
            created_at=row["created_at"],
            idempotency_key=row["idempotency_key"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _link_from_row(row: sqlite3.Row) -> PredictionLinkRecord:
        return PredictionLinkRecord(
            link_id=row["link_id"],
            prediction_id=row["prediction_id"],
            account_id=row["account_id"],
            trade_proposal_id=row["trade_proposal_id"],
            risk_decision_id=row["risk_decision_id"],
            order_id=row["order_id"],
            fill_id=row["fill_id"],
            position_id=row["position_id"],
            closed_trade_id=row["closed_trade_id"],
            link_type=row["link_type"],
            created_at=row["created_at"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )
