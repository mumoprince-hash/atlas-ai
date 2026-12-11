"""Durable watchlist storage (M4.6 Phase F).

Watchlists are scoped to an account_id and persisted in SQLite.
Each account maintains its own list of watched instruments.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


class WatchlistStoreError(RuntimeError):
    """Base watchlist store error."""


def _dt_now() -> str:
    return datetime.now(UTC).isoformat()


class WatchlistStore:
    """Durable watchlist store scoped to account_id.

    Each account maintains its own list of watched instruments.
    Uses SQLite with schema versioning, following the same patterns
    as LedgerStore and ExecutionStore.
    """

    def __init__(self, db_path: str | Path = "data/market_data/watchlists.db") -> None:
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
                conn.execute(
                    "INSERT INTO schema_version(version, applied_at) VALUES (?, ?)",
                    (1, _dt_now()),
                )
            elif current > SCHEMA_VERSION:
                raise WatchlistStoreError(
                    f"Database schema version {current} is newer than supported {SCHEMA_VERSION}"
                )

    def _apply_v1(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS watchlists (
                account_id TEXT NOT NULL,
                instrument_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                asset_class TEXT NOT NULL,
                added_at TEXT NOT NULL,
                PRIMARY KEY (account_id, instrument_id)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_watchlists_account ON watchlists(account_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_watchlists_instrument ON watchlists(instrument_id)"
        )

    # ------------------------------------------------------------------
    # Watchlist operations
    # ------------------------------------------------------------------

    def add_watchlist_item(
        self,
        *,
        account_id: str,
        instrument_id: str,
        symbol: str,
        asset_class: str,
        added_at: str | None = None,
    ) -> None:
        """Add an instrument to the watchlist.

        Duplicate additions are idempotent: re-adding the same
        (account_id, instrument_id) updates the added_at timestamp
        but does not create a duplicate row.
        """
        now = added_at or _dt_now()
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM watchlists WHERE account_id = ? AND instrument_id = ?",
                (account_id, instrument_id),
            ).fetchone()
            if existing is not None:
                # Idempotent: update timestamp only
                conn.execute(
                    "UPDATE watchlists SET added_at = ? WHERE account_id = ? AND instrument_id = ?",
                    (now, account_id, instrument_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO watchlists (
                        account_id, instrument_id, symbol, asset_class, added_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (account_id, instrument_id, symbol, asset_class, now),
                )

    def remove_watchlist_item(self, *, account_id: str, instrument_id: str) -> bool:
        """Remove an instrument from the watchlist.

        Returns True if a row was deleted, False if it did not exist.
        """
        with self.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM watchlists WHERE account_id = ? AND instrument_id = ?",
                (account_id, instrument_id),
            )
            return cur.rowcount > 0

    def list_watchlist(self, *, account_id: str) -> list[dict[str, Any]]:
        """Return all watchlist items for an account, ordered by added_at."""
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT account_id, instrument_id, symbol, asset_class, added_at
                FROM watchlists
                WHERE account_id = ?
                ORDER BY added_at ASC, instrument_id ASC
                """,
                (account_id,),
            ).fetchall()
        return [
            {
                "account_id": row["account_id"],
                "instrument_id": row["instrument_id"],
                "symbol": row["symbol"],
                "asset_class": row["asset_class"],
                "added_at": row["added_at"],
            }
            for row in rows
        ]

    def get_watchlist_item(
        self, *, account_id: str, instrument_id: str
    ) -> dict[str, Any] | None:
        """Return a single watchlist item or None."""
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT account_id, instrument_id, symbol, asset_class, added_at
                FROM watchlists
                WHERE account_id = ? AND instrument_id = ?
                """,
                (account_id, instrument_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "account_id": row["account_id"],
            "instrument_id": row["instrument_id"],
            "symbol": row["symbol"],
            "asset_class": row["asset_class"],
            "added_at": row["added_at"],
        }

    def list_accounts(self) -> list[str]:
        """Return all account_ids that have watchlist items."""
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT account_id FROM watchlists ORDER BY account_id ASC"
            ).fetchall()
        return [row["account_id"] for row in rows]

    # ------------------------------------------------------------------
    # Integrity
    # ------------------------------------------------------------------

    def integrity_check(self) -> list[str]:
        """Run SQLite integrity and foreign key checks."""
        with self.read_conn() as conn:
            rows = conn.execute("PRAGMA integrity_check").fetchall()
        results = [str(r[0]) for r in rows]
        return [] if results == ["ok"] else results

    def watchlist_count(self, *, account_id: str) -> int:
        """Return the number of items in an account's watchlist."""
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM watchlists WHERE account_id = ?",
                (account_id,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def clear_all(self) -> int:
        """Remove all watchlist items (for testing/reset purposes)."""
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM watchlists")
            return cur.rowcount
