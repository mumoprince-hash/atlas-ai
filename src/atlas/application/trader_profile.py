"""Trader profile / personalization (M4.8 foundation).

Each ATLAS user has a trading identity: the markets, instruments, style,
timeframes and sessions they care about. The profile personalizes the
Home, Market Observatory, Opportunity Scanner and AI Intelligence views.

Stored per authenticated user (user_id). When auth is disabled (local/dev),
falls back to user_id "default". Preferences never override RiskGate.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


DEFAULT_MARKETS = ["forex"]
DEFAULT_INSTRUMENTS = ["EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "AUD/USD", "USD/CAD", "NZD/USD"]
DEFAULT_TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]
DEFAULT_STYLES = ["scalping", "day_trading", "swing_trading", "investing"]
DEFAULT_SESSIONS = ["sydney", "tokyo", "london", "new_york"]


@dataclass
class TraderProfile:
    user_id: str
    primary_market: str = "forex"
    markets: list[str] = field(default_factory=lambda: list(DEFAULT_MARKETS))
    instruments: list[str] = field(default_factory=lambda: list(DEFAULT_INSTRUMENTS))
    trading_style: str = "day_trading"
    timeframes: list[str] = field(default_factory=lambda: list(DEFAULT_TIMEFRAMES))
    sessions: list[str] = field(default_factory=lambda: list(DEFAULT_SESSIONS))
    notifications: bool = True
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["updated_at"] = datetime.now(UTC).isoformat()
        return d

    @staticmethod
    def from_row(row: sqlite3.Row) -> "TraderProfile":
        return TraderProfile(
            user_id=row["user_id"],
            primary_market=row["primary_market"],
            markets=json.loads(row["markets"] or "[]"),
            instruments=json.loads(row["instruments"] or "[]"),
            trading_style=row["trading_style"],
            timeframes=json.loads(row["timeframes"] or "[]"),
            sessions=json.loads(row["sessions"] or "[]"),
            notifications=bool(row["notifications"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


class TraderProfileStore:
    """Durable per-user trader profile store (SQLite)."""

    SCHEMA_VERSION = 1

    def __init__(self, db_path: str | Path = "data/trader_profiles.db") -> None:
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
                CREATE TABLE IF NOT EXISTS trader_profiles (
                    user_id          TEXT PRIMARY KEY,
                    primary_market   TEXT NOT NULL DEFAULT 'forex',
                    markets          TEXT NOT NULL DEFAULT '[]',
                    instruments      TEXT NOT NULL DEFAULT '[]',
                    trading_style    TEXT NOT NULL DEFAULT 'day_trading',
                    timeframes       TEXT NOT NULL DEFAULT '[]',
                    sessions         TEXT NOT NULL DEFAULT '[]',
                    notifications    INTEGER NOT NULL DEFAULT 1,
                    created_at       TEXT NOT NULL,
                    updated_at       TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trader_profiles_user_id "
                "ON trader_profiles(user_id)"
            )

    def get_or_create(self, user_id: str) -> TraderProfile:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM trader_profiles WHERE user_id = ?", (user_id,)
            ).fetchone()
            if row is not None:
                return TraderProfile.from_row(row)
            profile = TraderProfile(user_id=user_id)
            conn.execute(
                """
                INSERT INTO trader_profiles
                (user_id, primary_market, markets, instruments, trading_style,
                 timeframes, sessions, notifications, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile.user_id, profile.primary_market,
                    json.dumps(profile.markets), json.dumps(profile.instruments),
                    profile.trading_style, json.dumps(profile.timeframes),
                    json.dumps(profile.sessions), int(profile.notifications),
                    profile.created_at, profile.updated_at,
                ),
            )
            return profile

    def update(self, user_id: str, **changes: Any) -> TraderProfile:
        profile = self.get_or_create(user_id)
        allowed = {
            "primary_market", "markets", "instruments", "trading_style",
            "timeframes", "sessions", "notifications",
        }
        for key, value in changes.items():
            if key not in allowed:
                continue
            setattr(profile, key, value)
        profile.updated_at = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE trader_profiles
                SET primary_market=?, markets=?, instruments=?, trading_style=?,
                    timeframes=?, sessions=?, notifications=?, updated_at=?
                WHERE user_id=?
                """,
                (
                    profile.primary_market, json.dumps(profile.markets),
                    json.dumps(profile.instruments), profile.trading_style,
                    json.dumps(profile.timeframes), json.dumps(profile.sessions),
                    int(profile.notifications), profile.updated_at, profile.user_id,
                ),
            )
        return profile

    def list_all(self) -> list[TraderProfile]:
        """Admin/debug: all profiles (used for acceptance evidence)."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM trader_profiles ORDER BY user_id").fetchall()
        return [TraderProfile.from_row(r) for r in rows]
