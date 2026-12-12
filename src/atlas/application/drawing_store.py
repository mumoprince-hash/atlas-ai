"""Durable drawing-tool persistence (M4.6+).

Chart drawings (trendlines, horizontals, rectangles, Fibonacci) are persisted
per instrument so they survive reloads and are available across devices.

Scoped to an owner (authenticated user id, or "default" when auth is disabled).
All user-owned entities have enforceable ownership.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class ChartDrawing:
    drawing_id: str
    owner_id: str
    instrument_id: str
    type: str  # "trendline" | "horizontal" | "rectangle" | "fibonacci"
    points: list[dict[str, Any]]  # [{t, p}]
    color: str
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "drawing_id": self.drawing_id,
            "owner_id": self.owner_id,
            "instrument_id": self.instrument_id,
            "type": self.type,
            "points": self.points,
            "color": self.color,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class DrawingStoreError(RuntimeError):
    """Base drawing store error."""


def _dt_now() -> str:
    return datetime.now(UTC).isoformat()


class DrawingStore:
    """Durable drawing store scoped to owner_id + instrument_id."""

    SCHEMA_VERSION = 1

    def __init__(self, db_path: str | Path = "data/market_data/drawings.db") -> None:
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
                CREATE TABLE IF NOT EXISTS chart_drawings (
                    drawing_id   TEXT PRIMARY KEY,
                    owner_id     TEXT NOT NULL,
                    instrument_id TEXT NOT NULL,
                    type         TEXT NOT NULL,
                    points       TEXT NOT NULL DEFAULT '[]',
                    color        TEXT NOT NULL DEFAULT '#3b82f6',
                    created_at   TEXT NOT NULL,
                    updated_at   TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chart_drawings_owner_instrument "
                "ON chart_drawings(owner_id, instrument_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chart_drawings_drawing_id "
                "ON chart_drawings(drawing_id)"
            )

    def list_drawings(self, owner_id: str, instrument_id: str) -> list[ChartDrawing]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT drawing_id, owner_id, instrument_id, type, points, color,
                       created_at, updated_at
                FROM chart_drawings
                WHERE owner_id = ? AND instrument_id = ?
                ORDER BY created_at ASC
                """,
                (owner_id, instrument_id),
            ).fetchall()
        return [self._row_to_drawing(r) for r in rows]

    def upsert_drawing(
        self,
        owner_id: str,
        instrument_id: str,
        drawing_id: str | None,
        type: str,
        points: list[dict[str, Any]],
        color: str,
    ) -> ChartDrawing:
        """Insert or update a drawing. Returns the saved drawing."""
        now = _dt_now()
        if drawing_id:
            existing = self.get_drawing(drawing_id)
            if existing is None:
                raise DrawingStoreError(f"drawing not found: {drawing_id}")
            if existing.owner_id != owner_id:
                raise DrawingStoreError(f"drawing {drawing_id} is not owned by {owner_id}")
            did = drawing_id
            created_at = existing.created_at
        else:
            import uuid

            did = f"draw_{uuid.uuid4().hex[:12]}"
            created_at = now

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chart_drawings
                (drawing_id, owner_id, instrument_id, type, points, color, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(drawing_id) DO UPDATE SET
                    type=excluded.type,
                    points=excluded.points,
                    color=excluded.color,
                    updated_at=excluded.updated_at
                """,
                (
                    did,
                    owner_id,
                    instrument_id,
                    type,
                    json.dumps(points),
                    color,
                    created_at,
                    now,
                ),
            )
        return self.get_drawing(did)

    def get_drawing(self, drawing_id: str) -> ChartDrawing | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT drawing_id, owner_id, instrument_id, type, points, color,
                       created_at, updated_at
                FROM chart_drawings
                WHERE drawing_id = ?
                """,
                (drawing_id,),
            ).fetchone()
        return self._row_to_drawing(row) if row else None

    def delete_drawing(self, drawing_id: str, owner_id: str) -> bool:
        """Delete a drawing if owned by owner_id. Returns True if deleted."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT owner_id FROM chart_drawings WHERE drawing_id = ?",
                (drawing_id,),
            ).fetchone()
            if row is None:
                return False
            if row["owner_id"] != owner_id:
                return False
            conn.execute("DELETE FROM chart_drawings WHERE drawing_id = ?", (drawing_id,))
            return True

    def delete_all_for_instrument(self, owner_id: str, instrument_id: str) -> int:
        """Delete all drawings for an owner/instrument. Returns count deleted."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                DELETE FROM chart_drawings
                WHERE owner_id = ? AND instrument_id = ?
                """,
                (owner_id, instrument_id),
            )
            return cur.rowcount

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _row_to_drawing(self, row: sqlite3.Row) -> ChartDrawing:
        return ChartDrawing(
            drawing_id=row["drawing_id"],
            owner_id=row["owner_id"],
            instrument_id=row["instrument_id"],
            type=row["type"],
            points=json.loads(row["points"] or "[]"),
            color=row["color"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
