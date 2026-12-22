"""Price alert store (M4.7+).

Durable per-user price alerts. When a market price crosses an alert's trigger
level, the alert fires and can be delivered to the user (in-app notification,
email, webhook - depends on deployment).

Alerts are scoped to owner_id (authenticated user id, or "default" when auth
is disabled). All user-owned entities have enforceable ownership.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class PriceAlert:
    alert_id: str
    owner_id: str
    instrument_id: str  # canonical instrument id, e.g. "CRYPTO:BTC/USD:COINBASE"
    symbol: str  # human symbol, e.g. "BTC/USD"
    asset_class: str  # "forex", "crypto", "stocks", ...
    direction: str  # "above" or "below" - trigger when price goes above/below level
    trigger_price: float
    triggered: bool = False  # set to True once the alert has fired
    triggered_at: str | None = None  # ISO8601 UTC when triggered
    # Auto-execution: when the alert fires, open a demo trade in ``account_id``
    # sized by the live recommendation and approved by RiskGate. Off by default
    # because an alert firing is not the same thing as a tradeable edge.
    auto_trade: bool = False
    account_id: str | None = None
    risk_pct: float | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "owner_id": self.owner_id,
            "instrument_id": self.instrument_id,
            "symbol": self.symbol,
            "asset_class": self.asset_class,
            "direction": self.direction,
            "trigger_price": self.trigger_price,
            "triggered": self.triggered,
            "triggered_at": self.triggered_at,
            "auto_trade": self.auto_trade,
            "account_id": self.account_id,
            "risk_pct": self.risk_pct,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class AlertStoreError(RuntimeError):
    """Base alert store error."""


class AlertStore:
    """Durable alert store scoped to owner_id."""

    SCHEMA_VERSION = 2

    def __init__(self, db_path: str | Path = "data/market_data/alerts.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS price_alerts (
                    alert_id      TEXT PRIMARY KEY,
                    owner_id      TEXT NOT NULL,
                    instrument_id TEXT NOT NULL,
                    symbol        TEXT NOT NULL,
                    asset_class   TEXT NOT NULL,
                    direction     TEXT NOT NULL CHECK (direction IN ('above', 'below')),
                    trigger_price REAL NOT NULL,
                    triggered     INTEGER NOT NULL DEFAULT 0,
                    triggered_at  TEXT,
                    auto_trade    INTEGER NOT NULL DEFAULT 0,
                    account_id    TEXT,
                    risk_pct      REAL,
                    created_at    TEXT NOT NULL,
                    updated_at    TEXT NOT NULL
                )
                """
            )
            self._migrate(conn)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_price_alerts_owner "
                "ON price_alerts(owner_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_price_alerts_owner_instrument "
                "ON price_alerts(owner_id, instrument_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_price_alerts_triggered "
                "ON price_alerts(triggered)"
            )

    def _migrate(self, conn: sqlite3.Connection) -> None:
        """Add the auto-execution columns to databases created before v2."""
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(price_alerts)")}
        additions = {
            "auto_trade": "ALTER TABLE price_alerts ADD COLUMN auto_trade INTEGER NOT NULL DEFAULT 0",
            "account_id": "ALTER TABLE price_alerts ADD COLUMN account_id TEXT",
            "risk_pct": "ALTER TABLE price_alerts ADD COLUMN risk_pct REAL",
        }
        for column, statement in additions.items():
            if column not in existing:
                conn.execute(statement)

    def _dt_now(self) -> str:
        return datetime.now(UTC).isoformat()

    def _parse_time(self, value: Any) -> datetime:
        if isinstance(value, datetime):
            return value
        return datetime.fromisoformat(str(value))

    def get_alerts(
        self,
        owner_id: str,
        instrument_id: str | None = None,
        triggered: bool | None = None,
    ) -> list[PriceAlert]:
        """List alerts for an owner, optionally filtered by instrument/triggered state."""
        query = "SELECT * FROM price_alerts WHERE owner_id = ?"
        params: list[Any] = [owner_id]
        if instrument_id is not None:
            query += " AND instrument_id = ?"
            params.append(instrument_id)
        if triggered is not None:
            query += " AND triggered = ?"
            params.append(1 if triggered else 0)
        query += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_alert(r) for r in rows]

    def get_alert(self, alert_id: str) -> PriceAlert | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM price_alerts WHERE alert_id = ?",
                (alert_id,),
            ).fetchone()
        return self._row_to_alert(row) if row else None

    def create_alert(
        self,
        owner_id: str,
        instrument_id: str,
        symbol: str,
        asset_class: str,
        direction: str,
        trigger_price: float,
        *,
        auto_trade: bool = False,
        account_id: str | None = None,
        risk_pct: float | None = None,
    ) -> PriceAlert:
        import uuid

        alert_id = f"alert_{uuid.uuid4().hex[:12]}"
        now = self._dt_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO price_alerts
                (alert_id, owner_id, instrument_id, symbol, asset_class, direction,
                 trigger_price, triggered, triggered_at, auto_trade, account_id,
                 risk_pct, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert_id,
                    owner_id,
                    instrument_id,
                    symbol,
                    asset_class,
                    direction,
                    trigger_price,
                    0,
                    None,
                    1 if auto_trade else 0,
                    account_id,
                    risk_pct,
                    now,
                    now,
                ),
            )
        return self.get_alert(alert_id)

    def update_alert(
        self,
        alert_id: str,
        owner_id: str,
        **changes: Any,
    ) -> PriceAlert:
        alert = self.get_alert(alert_id)
        if alert is None:
            raise AlertStoreError(f"alert not found: {alert_id}")
        if alert.owner_id != owner_id:
            raise AlertStoreError(f"alert {alert_id} is not owned by {owner_id}")

        allowed = {"direction", "trigger_price", "auto_trade", "account_id", "risk_pct"}
        for key, value in changes.items():
            if key in allowed and value is not None:
                setattr(alert, key, bool(value) if key == "auto_trade" else value)
        alert.updated_at = self._dt_now()

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE price_alerts
                SET direction=?, trigger_price=?, auto_trade=?, account_id=?,
                    risk_pct=?, updated_at=?
                WHERE alert_id=?
                """,
                (
                    alert.direction,
                    alert.trigger_price,
                    1 if alert.auto_trade else 0,
                    alert.account_id,
                    alert.risk_pct,
                    alert.updated_at,
                    alert.alert_id,
                ),
            )
        return alert

    def delete_alert(self, alert_id: str, owner_id: str) -> bool:
        alert = self.get_alert(alert_id)
        if alert is None:
            return False
        if alert.owner_id != owner_id:
            return False
        with self._connect() as conn:
            conn.execute("DELETE FROM price_alerts WHERE alert_id = ?", (alert_id,))
        return True

    def mark_triggered(self, alert_id: str, triggered_at: str | None = None) -> bool:
        """Mark an alert as triggered (called when price crosses the level)."""
        alert = self.get_alert(alert_id)
        if alert is None:
            return False
        if alert.triggered:
            return False  # already fired
        now = triggered_at or self._dt_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE price_alerts
                SET triggered=1, triggered_at=?, updated_at=?
                WHERE alert_id=?
                """,
                (now, now, alert_id),
            )
        return True

    def get_triggerable_alerts(self) -> list[PriceAlert]:
        """Return all untriggered alerts that could be checked against current prices."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM price_alerts WHERE triggered = 0 ORDER BY created_at ASC"
            ).fetchall()
        return [self._row_to_alert(r) for r in rows]

    def _row_to_alert(self, row: sqlite3.Row) -> PriceAlert:
        keys = set(row.keys())
        return PriceAlert(
            alert_id=row["alert_id"],
            owner_id=row["owner_id"],
            instrument_id=row["instrument_id"],
            symbol=row["symbol"],
            asset_class=row["asset_class"],
            direction=row["direction"],
            trigger_price=row["trigger_price"],
            triggered=bool(row["triggered"]),
            triggered_at=row["triggered_at"],
            auto_trade=bool(row["auto_trade"]) if "auto_trade" in keys else False,
            account_id=row["account_id"] if "account_id" in keys else None,
            risk_pct=row["risk_pct"] if "risk_pct" in keys else None,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
