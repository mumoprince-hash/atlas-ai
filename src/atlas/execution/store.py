from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import ExecutionEvent, ExecutionRecord, ExecutionStatus

SCHEMA_VERSION = 1


class ExecutionStoreError(RuntimeError):
    pass


def _dt_now() -> str:
    return datetime.now(UTC).isoformat()


class ExecutionStore:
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
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS executions (
                        execution_id TEXT PRIMARY KEY,
                        proposal_id TEXT NOT NULL,
                        prediction_id TEXT NOT NULL,
                        account_id TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        side TEXT NOT NULL,
                        quantity TEXT NOT NULL,
                        order_type TEXT NOT NULL,
                        status TEXT NOT NULL,
                        idempotency_key TEXT NOT NULL,
                        risk_decision_id TEXT,
                        risk_approved INTEGER,
                        risk_reason TEXT,
                        order_id TEXT,
                        fill_ids_json TEXT NOT NULL DEFAULT '[]',
                        position_id TEXT,
                        closed_trade_ids_json TEXT NOT NULL DEFAULT '[]',
                        rejection_reason TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        metadata_json TEXT NOT NULL DEFAULT '{}',
                        UNIQUE(account_id, idempotency_key)
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_exec_account ON executions(account_id, created_at)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_exec_prediction ON executions(prediction_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_exec_proposal ON executions(proposal_id)")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS execution_events (
                        event_id TEXT PRIMARY KEY,
                        execution_id TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        payload_json TEXT NOT NULL DEFAULT '{}'
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_exec_events_exec ON execution_events(execution_id)")
                conn.execute("INSERT INTO schema_version(version, applied_at) VALUES (?, ?)", (1, _dt_now()))
            elif current > SCHEMA_VERSION:
                raise ExecutionStoreError(f"unsupported schema version {current}")

    def insert_execution(self, rec: ExecutionRecord, *, conn: sqlite3.Connection | None = None) -> None:
        sql = """
            INSERT INTO executions (
                execution_id, proposal_id, prediction_id, account_id, symbol, side, quantity, order_type,
                status, idempotency_key, risk_decision_id, risk_approved, risk_reason, order_id,
                fill_ids_json, position_id, closed_trade_ids_json, rejection_reason, created_at, updated_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = self._row(rec)
        if conn is not None:
            conn.execute(sql, params)
        else:
            with self.transaction() as c:
                c.execute(sql, params)

    def update_execution(self, rec: ExecutionRecord, *, conn: sqlite3.Connection | None = None) -> None:
        sql = """
            UPDATE executions SET
                status=?, risk_decision_id=?, risk_approved=?, risk_reason=?, order_id=?,
                fill_ids_json=?, position_id=?, closed_trade_ids_json=?, rejection_reason=?,
                updated_at=?, metadata_json=?
            WHERE execution_id=?
        """
        params = (
            rec.status.value, rec.risk_decision_id,
            None if rec.risk_approved is None else (1 if rec.risk_approved else 0),
            rec.risk_reason, rec.order_id,
            json.dumps(list(rec.fill_ids)), rec.position_id, json.dumps(list(rec.closed_trade_ids)),
            rec.rejection_reason, rec.updated_at, json.dumps(rec.metadata, sort_keys=True, default=str),
            rec.execution_id,
        )
        if conn is not None:
            cur = conn.execute(sql, params)
            if cur.rowcount != 1:
                raise ExecutionStoreError(f"execution not found: {rec.execution_id}")
        else:
            with self.transaction() as c:
                cur = c.execute(sql, params)
                if cur.rowcount != 1:
                    raise ExecutionStoreError(f"execution not found: {rec.execution_id}")

    def add_event(self, event: ExecutionEvent, *, conn: sqlite3.Connection | None = None) -> None:
        sql = "INSERT INTO execution_events(event_id, execution_id, event_type, timestamp, payload_json) VALUES (?, ?, ?, ?, ?)"
        params = (event.event_id, event.execution_id, event.event_type, event.timestamp, json.dumps(event.payload, sort_keys=True, default=str))
        if conn is not None:
            conn.execute(sql, params)
        else:
            with self.transaction() as c:
                c.execute(sql, params)

    def get_execution(self, execution_id: str) -> ExecutionRecord | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM executions WHERE execution_id=?", (execution_id,)).fetchone()
        return self._from_row(row) if row else None

    def get_by_idempotency(self, account_id: str, idempotency_key: str) -> ExecutionRecord | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM executions WHERE account_id=? AND idempotency_key=?", (account_id, idempotency_key)).fetchone()
        return self._from_row(row) if row else None

    def get_by_proposal(self, proposal_id: str) -> ExecutionRecord | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM executions WHERE proposal_id=? ORDER BY created_at DESC LIMIT 1", (proposal_id,)).fetchone()
        return self._from_row(row) if row else None

    def get_by_account_proposal(self, account_id: str, proposal_id: str) -> ExecutionRecord | None:
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM executions WHERE account_id=? AND proposal_id=? ORDER BY created_at DESC LIMIT 1",
                (account_id, proposal_id),
            ).fetchone()
        return self._from_row(row) if row else None

    def list_executions(self, *, account_id: str | None = None) -> list[ExecutionRecord]:
        q = "SELECT * FROM executions WHERE 1=1"
        params: list[Any] = []
        if account_id:
            q += " AND account_id=?"
            params.append(account_id)
        q += " ORDER BY created_at ASC"
        with self.read_conn() as conn:
            rows = conn.execute(q, params).fetchall()
        return [self._from_row(r) for r in rows]

    @staticmethod
    def _row(r: ExecutionRecord) -> tuple[Any, ...]:
        return (
            r.execution_id, r.proposal_id, r.prediction_id, r.account_id, r.symbol, r.side,
            str(r.quantity), r.order_type, r.status.value, r.idempotency_key, r.risk_decision_id,
            None if r.risk_approved is None else (1 if r.risk_approved else 0),
            r.risk_reason, r.order_id, json.dumps(list(r.fill_ids)), r.position_id,
            json.dumps(list(r.closed_trade_ids)), r.rejection_reason, r.created_at, r.updated_at,
            json.dumps(r.metadata, sort_keys=True, default=str),
        )

    @staticmethod
    def _from_row(row: sqlite3.Row) -> ExecutionRecord:
        return ExecutionRecord(
            execution_id=row["execution_id"],
            proposal_id=row["proposal_id"],
            prediction_id=row["prediction_id"],
            account_id=row["account_id"],
            symbol=row["symbol"],
            side=row["side"],
            quantity=float(row["quantity"]),
            order_type=row["order_type"],
            status=ExecutionStatus(row["status"]),
            idempotency_key=row["idempotency_key"],
            risk_decision_id=row["risk_decision_id"],
            risk_approved=None if row["risk_approved"] is None else bool(row["risk_approved"]),
            risk_reason=row["risk_reason"],
            order_id=row["order_id"],
            fill_ids=tuple(json.loads(row["fill_ids_json"] or "[]")),
            position_id=row["position_id"],
            closed_trade_ids=tuple(json.loads(row["closed_trade_ids_json"] or "[]")),
            rejection_reason=row["rejection_reason"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )
