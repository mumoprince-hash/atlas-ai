"""Trade journal store (M4.8+).

Durable per-user trade journal. Users record their trades with reasoning,
emotions, ratings, and outcomes. This is separate from execution records -
it's the trader's own reflection on each trade.

Journal entries are scoped to owner_id (authenticated user id, or "default"
when auth is disabled). All user-owned entities have enforceable ownership.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class TradeJournalEntry:
    entry_id: str
    owner_id: str
    instrument_id: str
    symbol: str
    side: str  # "buy" or "sell"
    entry_price: float
    exit_price: float | None
    quantity: float
    pnl: float | None  # realized P&L in currency
    entry_time: str  # ISO8601 UTC
    exit_time: str | None
    emotion: str | None  # "fearful", "confident", "greedy", "neutral", "anxious"
    rating: int | None  # 1-5 star rating of the trade execution
    notes: str | None  # trader's reasoning/reflection
    tags: str | None  # comma-separated tags
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "owner_id": self.owner_id,
            "instrument_id": self.instrument_id,
            "symbol": self.symbol,
            "side": self.side,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "quantity": self.quantity,
            "pnl": self.pnl,
            "entry_time": self.entry_time,
            "exit_time": self.exit_time,
            "emotion": self.emotion,
            "rating": self.rating,
            "notes": self.notes,
            "tags": self.tags,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class TradeJournalStoreError(RuntimeError):
    """Base trade journal store error."""


class TradeJournalStore:
    """Durable trade journal store scoped to owner_id."""

    SCHEMA_VERSION = 1

    def __init__(self, db_path: str | Path = "data/market_data/trade_journal.db") -> None:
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
                CREATE TABLE IF NOT EXISTS trade_journal (
                    entry_id    TEXT PRIMARY KEY,
                    owner_id    TEXT NOT NULL,
                    instrument_id TEXT NOT NULL,
                    symbol      TEXT NOT NULL,
                    side        TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price  REAL,
                    quantity    REAL NOT NULL,
                    pnl         REAL,
                    entry_time  TEXT NOT NULL,
                    exit_time   TEXT,
                    emotion     TEXT,
                    rating      INTEGER,
                    notes       TEXT,
                    tags        TEXT,
                    created_at  TEXT NOT NULL,
                    updated_at  TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trade_journal_owner "
                "ON trade_journal(owner_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trade_journal_owner_instrument "
                "ON trade_journal(owner_id, instrument_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trade_journal_entry_time "
                "ON trade_journal(entry_time)"
            )

    def _dt_now(self) -> str:
        return datetime.now(UTC).isoformat()

    def _parse_time(self, value: Any) -> datetime:
        if isinstance(value, datetime):
            return value
        return datetime.fromisoformat(str(value))

    def get_entries(
        self,
        owner_id: str,
        instrument_id: str | None = None,
        side: str | None = None,
        limit: int = 100,
    ) -> list[TradeJournalEntry]:
        query = "SELECT * FROM trade_journal WHERE owner_id = ?"
        params: list[Any] = [owner_id]
        if instrument_id is not None:
            query += " AND instrument_id = ?"
            params.append(instrument_id)
        if side is not None:
            query += " AND side = ?"
            params.append(side)
        query += " ORDER BY entry_time DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def get_entry(self, entry_id: str) -> TradeJournalEntry | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM trade_journal WHERE entry_id = ?",
                (entry_id,),
            ).fetchone()
        return self._row_to_entry(row) if row else None

    def create_entry(
        self,
        owner_id: str,
        instrument_id: str,
        symbol: str,
        side: str,
        entry_price: float,
        quantity: float,
        entry_time: str,
        exit_price: float | None = None,
        exit_time: str | None = None,
        emotion: str | None = None,
        rating: int | None = None,
        notes: str | None = None,
        tags: str | None = None,
    ) -> TradeJournalEntry:
        import uuid

        entry_id = f"tj_{uuid.uuid4().hex[:12]}"
        now = self._dt_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO trade_journal
                (entry_id, owner_id, instrument_id, symbol, side, entry_price,
                 exit_price, quantity, pnl, entry_time, exit_time, emotion,
                 rating, notes, tags, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    owner_id,
                    instrument_id,
                    symbol,
                    side,
                    entry_price,
                    exit_price,
                    quantity,
                    None,  # pnl - calculated if exit_price provided
                    entry_time,
                    exit_time,
                    emotion,
                    rating,
                    notes,
                    tags,
                    now,
                    now,
                ),
            )
        return self.get_entry(entry_id)

    def update_entry(
        self,
        entry_id: str,
        owner_id: str,
        **changes: Any,
    ) -> TradeJournalEntry:
        entry = self.get_entry(entry_id)
        if entry is None:
            raise TradeJournalStoreError(f"entry not found: {entry_id}")
        if entry.owner_id != owner_id:
            raise TradeJournalStoreError(f"entry {entry_id} is not owned by {owner_id}")

        allowed = {
            "instrument_id", "symbol", "side", "entry_price", "exit_price",
            "quantity", "entry_time", "exit_time", "emotion", "rating",
            "notes", "tags",
        }
        for key in changes:
            if key not in allowed:
                continue
            setattr(entry, key, changes[key])

        # Recalculate P&L if both entry and exit prices exist
        if entry.exit_price is not None and entry.entry_price is not None:
            if entry.side == "buy":
                entry.pnl = (entry.exit_price - entry.entry_price) * entry.quantity
            else:
                entry.pnl = (entry.entry_price - entry.exit_price) * entry.quantity

        entry.updated_at = self._dt_now()

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE trade_journal
                SET instrument_id=?, symbol=?, side=?, entry_price=?, exit_price=?,
                    quantity=?, pnl=?, entry_time=?, exit_time=?, emotion=?,
                    rating=?, notes=?, tags=?, updated_at=?
                WHERE entry_id=?
                """,
                (
                    entry.instrument_id,
                    entry.symbol,
                    entry.side,
                    entry.entry_price,
                    entry.exit_price,
                    entry.quantity,
                    entry.pnl,
                    entry.entry_time,
                    entry.exit_time,
                    entry.emotion,
                    entry.rating,
                    entry.notes,
                    entry.tags,
                    entry.updated_at,
                    entry.entry_id,
                ),
            )
        return entry

    def delete_entry(self, entry_id: str, owner_id: str) -> bool:
        entry = self.get_entry(entry_id)
        if entry is None:
            return False
        if entry.owner_id != owner_id:
            return False
        with self._connect() as conn:
            conn.execute("DELETE FROM trade_journal WHERE entry_id = ?", (entry_id,))
        return True

    def _row_to_entry(self, row: sqlite3.Row) -> TradeJournalEntry:
        return TradeJournalEntry(
            entry_id=row["entry_id"],
            owner_id=row["owner_id"],
            instrument_id=row["instrument_id"],
            symbol=row["symbol"],
            side=row["side"],
            entry_price=row["entry_price"],
            exit_price=row["exit_price"],
            quantity=row["quantity"],
            pnl=row["pnl"],
            entry_time=row["entry_time"],
            exit_time=row["exit_time"],
            emotion=row["emotion"],
            rating=row["rating"],
            notes=row["notes"],
            tags=row["tags"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
