from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import CycleEvent, CycleRecord, CycleStatus, SessionRecord, SessionStatus

SCHEMA_VERSION = 1


class OrchestrationStoreError(RuntimeError):
    pass


def _dt_now() -> str:
    return datetime.now(UTC).isoformat()


class OrchestrationStore:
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
            conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL)")
            row = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
            current = int(row["v"]) if row and row["v"] is not None else 0
            if current < 1:
                for stmt in [
                    '''CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        account_id TEXT NOT NULL,
                        status TEXT NOT NULL,
                        config_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        started_at TEXT,
                        stopped_at TEXT,
                        last_cycle_id TEXT,
                        cycle_count INTEGER NOT NULL DEFAULT 0,
                        success_count INTEGER NOT NULL DEFAULT 0,
                        failure_count INTEGER NOT NULL DEFAULT 0,
                        metadata_json TEXT NOT NULL DEFAULT '{}'
                    )''',
                    '''CREATE TABLE IF NOT EXISTS cycles (
                        cycle_id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        account_id TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        timeframe TEXT NOT NULL,
                        status TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        completed_at TEXT,
                        duration_ms INTEGER,
                        prediction_id TEXT,
                        proposal_id TEXT,
                        execution_id TEXT,
                        order_id TEXT,
                        risk_decision_id TEXT,
                        reason TEXT,
                        data_source TEXT,
                        decision_timestamp TEXT,
                        decision_candle_timestamp TEXT,
                        metadata_json TEXT NOT NULL DEFAULT '{}'
                    )''',
                    '''CREATE INDEX IF NOT EXISTS idx_cycles_session ON cycles(session_id, started_at)''',
                    '''CREATE INDEX IF NOT EXISTS idx_cycles_account_symbol ON cycles(account_id, symbol, timeframe, started_at)''',
                    '''CREATE INDEX IF NOT EXISTS idx_cycles_status ON cycles(status)''',
                    '''CREATE TABLE IF NOT EXISTS cycle_events (
                        event_id TEXT PRIMARY KEY,
                        cycle_id TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        payload_json TEXT NOT NULL DEFAULT '{}'
                    )''',
                    '''CREATE INDEX IF NOT EXISTS idx_cycle_events_cycle ON cycle_events(cycle_id, timestamp)''',
                ]:
                    conn.execute(stmt)
                conn.execute("INSERT INTO schema_version(version, applied_at) VALUES (?, ?)", (1, _dt_now()))
            elif current > SCHEMA_VERSION:
                raise OrchestrationStoreError(f"unsupported schema version {current}")

    # sessions
    def insert_session(self, rec: SessionRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO sessions(session_id,account_id,status,config_json,created_at,updated_at,started_at,stopped_at,last_cycle_id,cycle_count,success_count,failure_count,metadata_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (rec.session_id, rec.account_id, rec.status.value, json.dumps(rec.config, sort_keys=True), rec.created_at, rec.updated_at, rec.started_at, rec.stopped_at, rec.last_cycle_id, rec.cycle_count, rec.success_count, rec.failure_count, json.dumps(rec.metadata, sort_keys=True)),
            )

    def update_session(self, rec: SessionRecord) -> None:
        with self.transaction() as conn:
            cur = conn.execute(
                """UPDATE sessions SET status=?,config_json=?,updated_at=?,started_at=?,stopped_at=?,last_cycle_id=?,cycle_count=?,success_count=?,failure_count=?,metadata_json=? WHERE session_id=?""",
                (rec.status.value, json.dumps(rec.config, sort_keys=True), rec.updated_at, rec.started_at, rec.stopped_at, rec.last_cycle_id, rec.cycle_count, rec.success_count, rec.failure_count, json.dumps(rec.metadata, sort_keys=True), rec.session_id),
            )
            if cur.rowcount != 1:
                raise OrchestrationStoreError(f"session not found: {rec.session_id}")

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        return self._session(row) if row else None

    def list_sessions(self) -> list[SessionRecord]:
        with self.read_conn() as conn:
            rows = conn.execute("SELECT * FROM sessions ORDER BY created_at ASC").fetchall()
        return [self._session(r) for r in rows]

    # cycles
    def insert_cycle(self, rec: CycleRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO cycles(cycle_id,session_id,account_id,symbol,timeframe,status,started_at,completed_at,duration_ms,prediction_id,proposal_id,execution_id,order_id,risk_decision_id,reason,data_source,decision_timestamp,decision_candle_timestamp,metadata_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (rec.cycle_id, rec.session_id, rec.account_id, rec.symbol, rec.timeframe, rec.status.value, rec.started_at, rec.completed_at, rec.duration_ms, rec.prediction_id, rec.proposal_id, rec.execution_id, rec.order_id, rec.risk_decision_id, rec.reason, rec.data_source, rec.decision_timestamp, rec.decision_candle_timestamp, json.dumps(rec.metadata, sort_keys=True)),
            )

    def update_cycle(self, rec: CycleRecord) -> None:
        with self.transaction() as conn:
            cur = conn.execute(
                """UPDATE cycles SET status=?,completed_at=?,duration_ms=?,prediction_id=?,proposal_id=?,execution_id=?,order_id=?,risk_decision_id=?,reason=?,data_source=?,decision_timestamp=?,decision_candle_timestamp=?,metadata_json=? WHERE cycle_id=?""",
                (rec.status.value, rec.completed_at, rec.duration_ms, rec.prediction_id, rec.proposal_id, rec.execution_id, rec.order_id, rec.risk_decision_id, rec.reason, rec.data_source, rec.decision_timestamp, rec.decision_candle_timestamp, json.dumps(rec.metadata, sort_keys=True), rec.cycle_id),
            )
            if cur.rowcount != 1:
                raise OrchestrationStoreError(f"cycle not found: {rec.cycle_id}")

    def get_cycle(self, cycle_id: str) -> CycleRecord | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM cycles WHERE cycle_id=?", (cycle_id,)).fetchone()
        return self._cycle(row) if row else None

    def list_cycles(self, *, session_id: str | None = None, account_id: str | None = None) -> list[CycleRecord]:
        q = "SELECT * FROM cycles WHERE 1=1"
        params: list[Any] = []
        if session_id:
            q += " AND session_id=?"; params.append(session_id)
        if account_id:
            q += " AND account_id=?"; params.append(account_id)
        q += " ORDER BY started_at ASC"
        with self.read_conn() as conn:
            rows = conn.execute(q, params).fetchall()
        return [self._cycle(r) for r in rows]

    def has_active_cycle(self, *, account_id: str, symbol: str, timeframe: str) -> bool:
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM cycles WHERE account_id=? AND symbol=? AND timeframe=? AND status IN (?, ?) LIMIT 1",
                (account_id, symbol, timeframe, CycleStatus.PENDING.value, CycleStatus.RUNNING.value),
            ).fetchone()
        return row is not None

    def insert_event(self, event: CycleEvent) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO cycle_events(event_id,cycle_id,event_type,timestamp,payload_json) VALUES (?,?,?,?,?)",
                (event.event_id, event.cycle_id, event.event_type, event.timestamp, json.dumps(event.payload, sort_keys=True, default=str)),
            )

    def list_events(self, cycle_id: str) -> list[CycleEvent]:
        with self.read_conn() as conn:
            rows = conn.execute("SELECT * FROM cycle_events WHERE cycle_id=? ORDER BY timestamp ASC", (cycle_id,)).fetchall()
        return [CycleEvent(event_id=r["event_id"], cycle_id=r["cycle_id"], event_type=r["event_type"], timestamp=r["timestamp"], payload=json.loads(r["payload_json"] or "{}")) for r in rows]

    @staticmethod
    def _session(row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            session_id=row["session_id"], account_id=row["account_id"], status=SessionStatus(row["status"]),
            config=json.loads(row["config_json"] or "{}"), created_at=row["created_at"], updated_at=row["updated_at"],
            started_at=row["started_at"], stopped_at=row["stopped_at"], last_cycle_id=row["last_cycle_id"],
            cycle_count=int(row["cycle_count"]), success_count=int(row["success_count"]), failure_count=int(row["failure_count"]),
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _cycle(row: sqlite3.Row) -> CycleRecord:
        return CycleRecord(
            cycle_id=row["cycle_id"], session_id=row["session_id"], account_id=row["account_id"], symbol=row["symbol"],
            timeframe=row["timeframe"], status=CycleStatus(row["status"]), started_at=row["started_at"], completed_at=row["completed_at"],
            duration_ms=row["duration_ms"], prediction_id=row["prediction_id"], proposal_id=row["proposal_id"], execution_id=row["execution_id"],
            order_id=row["order_id"], risk_decision_id=row["risk_decision_id"], reason=row["reason"], data_source=row["data_source"],
            decision_timestamp=row["decision_timestamp"], decision_candle_timestamp=row["decision_candle_timestamp"], metadata=json.loads(row["metadata_json"] or "{}"),
        )
