"""SQLite durable market-data storage (M4.3).

Dedicated DB for market data (separate from paper/accounting/execution ledgers).
Stores Decimals as TEXT and timestamps as UTC ISO-8601 TEXT. Fails closed on
invalid/corrupt records.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .models import (
    AssetClass,
    Candle,
    DataProvenance,
    DataQualityFlag,
    InstrumentId,
    InstrumentStatus,
    QuoteTick,
    ensure_utc,
)
from .storage import CandleQuery, UpsertResult

SCHEMA_VERSION = 1


class MarketDataStoreError(RuntimeError):
    """Base storage error."""


class MarketDataSchemaError(MarketDataStoreError):
    pass


class MarketDataCorruptionError(MarketDataStoreError):
    pass


class MarketDataIntegrityError(MarketDataStoreError):
    pass


def _dt_now() -> str:
    return datetime.now(UTC).isoformat()


def _dt_to_text(ts: datetime, *, name: str) -> str:
    return ensure_utc(ts, name=name).isoformat()


def _dt_from_text(value: Any, *, name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise MarketDataCorruptionError(f"{name} is missing/invalid")
    raw = value
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as e:
        raise MarketDataCorruptionError(f"{name} is not valid ISO datetime: {value!r}") from e
    if dt.tzinfo is None:
        raise MarketDataCorruptionError(f"{name} must be timezone-aware UTC")
    return dt.astimezone(UTC)


def _dec_to_text(value: Decimal | None, *, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, Decimal) or not value.is_finite():
        raise MarketDataIntegrityError(f"{name} must be finite Decimal")
    # Preserve exact representation; normalize avoids exponent noise like 1E+1 but keeps value.
    return format(value.normalize(), "f") if value == value.to_integral() and "." not in format(value, "f") else format(value, "f")


def _dec_from_text(value: Any, *, name: str) -> Decimal:
    if not isinstance(value, str) or not value.strip():
        raise MarketDataCorruptionError(f"{name} is missing/invalid decimal text")
    try:
        d = Decimal(value)
    except (InvalidOperation, ValueError) as e:
        raise MarketDataCorruptionError(f"{name} is not valid decimal: {value!r}") from e
    if not d.is_finite():
        raise MarketDataCorruptionError(f"{name} is non-finite")
    return d


def _opt_dec_from_text(value: Any, *, name: str) -> Decimal | None:
    if value is None:
        return None
    return _dec_from_text(value, name=name)


def _json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _json_loads(value: Any, *, name: str) -> Any:
    if not isinstance(value, str):
        raise MarketDataCorruptionError(f"{name} is missing/invalid JSON")
    try:
        return json.loads(value)
    except json.JSONDecodeError as e:
        raise MarketDataCorruptionError(f"{name} is invalid JSON") from e


@dataclass(frozen=True)
class MarketDataMigrationReport:
    db_path: str
    before_version: int
    after_version: int
    applied_versions: tuple[int, ...]


class SQLiteMarketDataStore:
    """Durable SQLite-backed store for instruments/candles/quotes."""

    def __init__(self, db_path: str | Path = "data/market_data/market_data.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.last_migration_report = self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = FULL")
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

    def _initialize(self) -> MarketDataMigrationReport:
        with self.transaction() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            row = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
            current = int(row["v"]) if row and row["v"] is not None else 0
            before = current
            if current > SCHEMA_VERSION:
                raise MarketDataSchemaError(
                    f"unsupported newer market_data schema version {current} (supported={SCHEMA_VERSION}); refusing to downgrade"
                )
            applied: list[int] = []
            if current < 1:
                self._apply_v1(conn)
                conn.execute("INSERT INTO schema_version(version, applied_at) VALUES (?, ?)", (1, _dt_now()))
                applied.append(1)
                current = 1
            return MarketDataMigrationReport(str(self.db_path), before_version=before, after_version=current, applied_versions=tuple(applied))

    @staticmethod
    def _apply_v1(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS instruments (
                canonical_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                asset_class TEXT NOT NULL,
                base_currency TEXT,
                quote_currency TEXT,
                exchange TEXT,
                venue TEXT,
                status TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_instruments_symbol ON instruments(symbol)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS instrument_provider_mappings (
                provider TEXT NOT NULL,
                provider_instrument_id TEXT NOT NULL,
                canonical_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (provider, provider_instrument_id),
                UNIQUE (provider, canonical_id),
                FOREIGN KEY (canonical_id) REFERENCES instruments(canonical_id) ON DELETE RESTRICT
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_inst_map_canonical ON instrument_provider_mappings(canonical_id)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS candles (
                instrument_id TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                open_time TEXT NOT NULL,
                close_time TEXT NOT NULL,
                open TEXT NOT NULL,
                high TEXT NOT NULL,
                low TEXT NOT NULL,
                close TEXT NOT NULL,
                volume TEXT NOT NULL,
                is_complete INTEGER NOT NULL,
                source TEXT NOT NULL,
                provider_generated_at TEXT,
                received_at TEXT,
                validated_at TEXT,
                validation_passed INTEGER NOT NULL,
                quality_flags_json TEXT NOT NULL,
                notes_json TEXT NOT NULL,
                source_transition TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (instrument_id, timeframe, open_time),
                FOREIGN KEY (instrument_id) REFERENCES instruments(canonical_id) ON DELETE RESTRICT
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_candles_lookup ON candles(instrument_id, timeframe, open_time)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_candles_source ON candles(source)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS quotes (
                quote_id INTEGER PRIMARY KEY AUTOINCREMENT,
                instrument_id TEXT NOT NULL,
                bid TEXT,
                ask TEXT,
                last TEXT,
                bid_size TEXT,
                ask_size TEXT,
                last_size TEXT,
                exchange_timestamp TEXT,
                receive_timestamp TEXT,
                sequence INTEGER,
                source TEXT NOT NULL,
                provider_generated_at TEXT,
                received_at TEXT,
                validated_at TEXT,
                validation_passed INTEGER NOT NULL,
                quality_flags_json TEXT NOT NULL,
                notes_json TEXT NOT NULL,
                source_transition TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (instrument_id) REFERENCES instruments(canonical_id) ON DELETE RESTRICT
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_quotes_inst_exchange_ts ON quotes(instrument_id, exchange_timestamp)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_quotes_inst_receive_ts ON quotes(instrument_id, receive_timestamp)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_quotes_inst_id ON quotes(instrument_id, quote_id)")

    # ------------------------------------------------------------------ instruments
    def register_instrument(self, instrument: InstrumentId, *, conn: sqlite3.Connection | None = None) -> None:
        def _do(c: sqlite3.Connection) -> None:
            now = _dt_now()
            existing = c.execute("SELECT * FROM instruments WHERE canonical_id=?", (instrument.canonical_id,)).fetchone()
            if existing is None:
                c.execute(
                    """
                    INSERT INTO instruments(canonical_id,symbol,asset_class,base_currency,quote_currency,exchange,venue,status,description,created_at,updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        instrument.canonical_id, instrument.symbol, instrument.asset_class.value, instrument.base_currency,
                        instrument.quote_currency, instrument.exchange, instrument.venue, instrument.status.value,
                        instrument.description, now, now,
                    ),
                )
            else:
                # Reject conflicting identity metadata for same canonical id.
                expected = (
                    instrument.symbol, instrument.asset_class.value, instrument.base_currency, instrument.quote_currency,
                    instrument.exchange, instrument.venue,
                )
                actual = (
                    existing["symbol"], existing["asset_class"], existing["base_currency"], existing["quote_currency"],
                    existing["exchange"], existing["venue"],
                )
                if expected != actual:
                    raise MarketDataIntegrityError(f"conflicting instrument metadata for {instrument.canonical_id}")
                c.execute("UPDATE instruments SET status=?, description=?, updated_at=? WHERE canonical_id=?", (instrument.status.value, instrument.description, now, instrument.canonical_id))

            for provider, provider_id in instrument.provider_ids.items():
                row = c.execute(
                    "SELECT canonical_id FROM instrument_provider_mappings WHERE provider=? AND provider_instrument_id=?",
                    (provider, provider_id),
                ).fetchone()
                if row is None:
                    # also ensure this provider doesn't already map to a different id for same canonical? UNIQUE(provider, canonical_id) handles.
                    try:
                        c.execute(
                            "INSERT INTO instrument_provider_mappings(provider, provider_instrument_id, canonical_id, created_at) VALUES (?,?,?,?)",
                            (provider, provider_id, instrument.canonical_id, now),
                        )
                    except sqlite3.IntegrityError as e:
                        raise MarketDataIntegrityError(
                            f"conflicting provider mapping for provider={provider} canonical={instrument.canonical_id} provider_id={provider_id}: {e}"
                        ) from e
                elif str(row["canonical_id"]) != instrument.canonical_id:
                    raise MarketDataIntegrityError(
                        f"provider mapping conflict: {provider}:{provider_id} already mapped to {row['canonical_id']}, not {instrument.canonical_id}"
                    )

        if conn is not None:
            _do(conn)
        else:
            with self.transaction() as c:
                _do(c)

    def get_instrument(self, canonical_id: str) -> InstrumentId | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM instruments WHERE canonical_id=?", (canonical_id,)).fetchone()
            if row is None:
                return None
            mappings = conn.execute(
                "SELECT provider, provider_instrument_id FROM instrument_provider_mappings WHERE canonical_id=? ORDER BY provider",
                (canonical_id,),
            ).fetchall()
        return self._instrument_from_row(row, mappings)

    def get_instrument_by_provider(self, provider: str, provider_instrument_id: str) -> InstrumentId | None:
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT i.* FROM instruments i
                JOIN instrument_provider_mappings m ON m.canonical_id = i.canonical_id
                WHERE m.provider=? AND m.provider_instrument_id=?
                """,
                (provider, provider_instrument_id),
            ).fetchone()
            if row is None:
                return None
            mappings = conn.execute(
                "SELECT provider, provider_instrument_id FROM instrument_provider_mappings WHERE canonical_id=? ORDER BY provider",
                (row["canonical_id"],),
            ).fetchall()
        return self._instrument_from_row(row, mappings)

    @staticmethod
    def _instrument_from_row(row: sqlite3.Row, mappings: list[sqlite3.Row]) -> InstrumentId:
        try:
            return InstrumentId(
                canonical_id=str(row["canonical_id"]),
                symbol=str(row["symbol"]),
                asset_class=AssetClass(str(row["asset_class"])),
                base_currency=row["base_currency"],
                quote_currency=row["quote_currency"],
                exchange=row["exchange"],
                venue=row["venue"],
                provider_ids={str(m["provider"]): str(m["provider_instrument_id"]) for m in mappings},
                status=InstrumentStatus(str(row["status"])),
                description=str(row["description"] or ""),
            )
        except Exception as e:
            raise MarketDataCorruptionError(f"corrupt instrument row {row['canonical_id']!r}: {e}") from e

    def _require_instrument(self, conn: sqlite3.Connection, instrument_id: str) -> None:
        row = conn.execute("SELECT 1 FROM instruments WHERE canonical_id=?", (instrument_id,)).fetchone()
        if row is None:
            raise MarketDataIntegrityError(f"instrument not registered: {instrument_id}")

    # ------------------------------------------------------------------ candles
    def upsert_candles(self, candles: Iterable[Candle]) -> UpsertResult:
        inserted = updated = skipped = 0
        total = 0
        with self.transaction() as conn:
            for candle in candles:
                total += 1
                self._require_instrument(conn, candle.instrument_id)
                key = (candle.instrument_id, candle.timeframe, _dt_to_text(candle.open_time, name="open_time"))
                existing = conn.execute(
                    """
                    SELECT open_time, close_time, open, high, low, close, volume, is_complete, source,
                           provider_generated_at, received_at, validated_at, validation_passed,
                           quality_flags_json, notes_json, source_transition
                    FROM candles WHERE instrument_id=? AND timeframe=? AND open_time=?
                    """,
                    key,
                ).fetchone()
                row = self._candle_row(candle)
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO candles(
                            instrument_id,timeframe,open_time,close_time,open,high,low,close,volume,is_complete,
                            source,provider_generated_at,received_at,validated_at,validation_passed,
                            quality_flags_json,notes_json,source_transition,created_at,updated_at
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        row,
                    )
                    inserted += 1
                elif self._candle_db_equal(existing, candle):
                    skipped += 1
                else:
                    conn.execute(
                        """
                        UPDATE candles SET
                            close_time=?, open=?, high=?, low=?, close=?, volume=?, is_complete=?,
                            source=?, provider_generated_at=?, received_at=?, validated_at=?, validation_passed=?,
                            quality_flags_json=?, notes_json=?, source_transition=?, updated_at=?
                        WHERE instrument_id=? AND timeframe=? AND open_time=?
                        """,
                        (
                            row[3], row[4], row[5], row[6], row[7], row[8], row[9],
                            row[10], row[11], row[12], row[13], row[14], row[15], row[16], row[17], row[19],
                            row[0], row[1], row[2],
                        ),
                    )
                    updated += 1
        return UpsertResult(inserted=inserted, updated=updated, skipped=skipped, total=total)

    @staticmethod
    def _candle_row(c: Candle) -> tuple[Any, ...]:
        p = c.provenance
        now = _dt_now()
        return (
            c.instrument_id,
            c.timeframe,
            _dt_to_text(c.open_time, name="open_time"),
            _dt_to_text(c.close_time, name="close_time"),
            _dec_to_text(c.open, name="open"),
            _dec_to_text(c.high, name="high"),
            _dec_to_text(c.low, name="low"),
            _dec_to_text(c.close, name="close"),
            _dec_to_text(c.volume, name="volume"),
            1 if c.is_complete else 0,
            p.source,
            _dt_to_text(p.provider_generated_at, name="provider_generated_at") if p.provider_generated_at else None,
            _dt_to_text(p.received_at, name="received_at") if p.received_at else None,
            _dt_to_text(p.validated_at, name="validated_at") if p.validated_at else None,
            1 if p.validation_passed else 0,
            _json_dumps([f.value for f in p.quality_flags]),
            _json_dumps(list(p.notes)),
            p.source_transition,
            now,
            now,
        )

    @staticmethod
    def _candle_db_equal(row: sqlite3.Row, c: Candle) -> bool:
        p = c.provenance
        return (
            _dt_from_text(row["close_time"], name="close_time") == c.close_time
            and _dec_from_text(row["open"], name="open") == c.open
            and _dec_from_text(row["high"], name="high") == c.high
            and _dec_from_text(row["low"], name="low") == c.low
            and _dec_from_text(row["close"], name="close") == c.close
            and _dec_from_text(row["volume"], name="volume") == c.volume
            and int(row["is_complete"]) == (1 if c.is_complete else 0)
            and str(row["source"]) == p.source
            and ((row["provider_generated_at"] is None and p.provider_generated_at is None) or (row["provider_generated_at"] is not None and p.provider_generated_at is not None and _dt_from_text(row["provider_generated_at"], name="provider_generated_at") == p.provider_generated_at))
            and ((row["received_at"] is None and p.received_at is None) or (row["received_at"] is not None and p.received_at is not None and _dt_from_text(row["received_at"], name="received_at") == p.received_at))
            and ((row["validated_at"] is None and p.validated_at is None) or (row["validated_at"] is not None and p.validated_at is not None and _dt_from_text(row["validated_at"], name="validated_at") == p.validated_at))
            and int(row["validation_passed"]) == (1 if p.validation_passed else 0)
            and tuple(_json_loads(row["quality_flags_json"], name="quality_flags_json")) == tuple(f.value for f in p.quality_flags)
            and tuple(_json_loads(row["notes_json"], name="notes_json")) == tuple(p.notes)
            and row["source_transition"] == p.source_transition
        )

    def get_candles(self, query: CandleQuery) -> list[Candle]:
        sql = "SELECT * FROM candles WHERE instrument_id=? AND timeframe=?"
        params: list[Any] = [query.instrument_id, query.timeframe]
        if query.start is not None:
            sql += " AND open_time >= ?"
            params.append(_dt_to_text(query.start, name="start"))
        if query.end is not None:
            sql += " AND open_time <= ?"
            params.append(_dt_to_text(query.end, name="end"))
        sql += " ORDER BY open_time DESC" if not query.ascending else " ORDER BY open_time ASC"
        if query.limit is not None:
            if query.limit < 0:
                raise ValueError("limit must be >= 0")
            sql += " LIMIT ?"
            params.append(query.limit)
        with self.read_conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._candle_from_row(r) for r in rows]

    def latest_candle(self, instrument_id: str, timeframe: str) -> Candle | None:
        rows = self.get_candles(CandleQuery(instrument_id=instrument_id, timeframe=timeframe, ascending=False, limit=1))
        return rows[0] if rows else None

    @staticmethod
    def _candle_from_row(row: sqlite3.Row) -> Candle:
        try:
            flags = _json_loads(row["quality_flags_json"], name="quality_flags_json")
            notes = _json_loads(row["notes_json"], name="notes_json")
            prov = DataProvenance(
                source=str(row["source"]),
                provider_generated_at=_dt_from_text(row["provider_generated_at"], name="provider_generated_at") if row["provider_generated_at"] is not None else None,
                received_at=_dt_from_text(row["received_at"], name="received_at") if row["received_at"] is not None else None,
                validated_at=_dt_from_text(row["validated_at"], name="validated_at") if row["validated_at"] is not None else None,
                validation_passed=bool(int(row["validation_passed"])),
                quality_flags=tuple(DataQualityFlag(f) for f in flags),
                notes=tuple(str(n) for n in notes),
                source_transition=row["source_transition"],
            )
            return Candle(
                instrument_id=str(row["instrument_id"]),
                timeframe=str(row["timeframe"]),
                open_time=_dt_from_text(row["open_time"], name="open_time"),
                close_time=_dt_from_text(row["close_time"], name="close_time"),
                open=_dec_from_text(row["open"], name="open"),
                high=_dec_from_text(row["high"], name="high"),
                low=_dec_from_text(row["low"], name="low"),
                close=_dec_from_text(row["close"], name="close"),
                volume=_dec_from_text(row["volume"], name="volume"),
                provenance=prov,
                is_complete=bool(int(row["is_complete"])),
            )
        except MarketDataCorruptionError:
            raise
        except Exception as e:
            raise MarketDataCorruptionError(f"corrupt candle row for {row['instrument_id']!r} {row['timeframe']!r} {row['open_time']!r}: {e}") from e

    # ------------------------------------------------------------------ quotes
    def append_quote(self, quote: QuoteTick) -> int:
        with self.transaction() as conn:
            return self._append_quote(conn, quote)

    def _append_quote(self, conn: sqlite3.Connection, quote: QuoteTick) -> int:
        self._require_instrument(conn, quote.instrument_id)
        p = quote.provenance
        cur = conn.execute(
            """
            INSERT INTO quotes(
                instrument_id,bid,ask,last,bid_size,ask_size,last_size,
                exchange_timestamp,receive_timestamp,sequence,source,
                provider_generated_at,received_at,validated_at,validation_passed,
                quality_flags_json,notes_json,source_transition,created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                quote.instrument_id,
                _dec_to_text(quote.bid, name="bid") if quote.bid is not None else None,
                _dec_to_text(quote.ask, name="ask") if quote.ask is not None else None,
                _dec_to_text(quote.last, name="last") if quote.last is not None else None,
                _dec_to_text(quote.bid_size, name="bid_size") if quote.bid_size is not None else None,
                _dec_to_text(quote.ask_size, name="ask_size") if quote.ask_size is not None else None,
                _dec_to_text(quote.last_size, name="last_size") if quote.last_size is not None else None,
                _dt_to_text(quote.exchange_timestamp, name="exchange_timestamp") if quote.exchange_timestamp else None,
                _dt_to_text(quote.receive_timestamp, name="receive_timestamp") if quote.receive_timestamp else None,
                quote.sequence,
                p.source,
                _dt_to_text(p.provider_generated_at, name="provider_generated_at") if p.provider_generated_at else None,
                _dt_to_text(p.received_at, name="received_at") if p.received_at else None,
                _dt_to_text(p.validated_at, name="validated_at") if p.validated_at else None,
                1 if p.validation_passed else 0,
                _json_dumps([f.value for f in p.quality_flags]),
                _json_dumps(list(p.notes)),
                p.source_transition,
                _dt_now(),
            ),
        )
        return int(cur.lastrowid)

    def latest_quote(self, instrument_id: str) -> QuoteTick | None:
        rows = self.get_quotes(instrument_id=instrument_id, limit=1, ascending=False)
        return rows[0] if rows else None

    def get_quotes(
        self,
        *,
        instrument_id: str,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
        ascending: bool = True,
    ) -> list[QuoteTick]:
        # Time range filter uses exchange_timestamp when present; if absent, receive_timestamp.
        # This is documented and deterministic.
        ts_col = "COALESCE(exchange_timestamp, receive_timestamp)"
        sql = "SELECT * FROM quotes WHERE instrument_id=?"
        params: list[Any] = [instrument_id]
        if start is not None:
            sql += f" AND {ts_col} >= ?"
            params.append(_dt_to_text(start, name="start"))
        if end is not None:
            sql += f" AND {ts_col} <= ?"
            params.append(_dt_to_text(end, name="end"))
        order = "ASC" if ascending else "DESC"
        sql += f" ORDER BY {ts_col} {order}, quote_id {order}"
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be >= 0")
            sql += " LIMIT ?"
            params.append(limit)
        with self.read_conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._quote_from_row(r) for r in rows]

    @staticmethod
    def _quote_from_row(row: sqlite3.Row) -> QuoteTick:
        try:
            flags = _json_loads(row["quality_flags_json"], name="quality_flags_json")
            notes = _json_loads(row["notes_json"], name="notes_json")
            prov = DataProvenance(
                source=str(row["source"]),
                provider_generated_at=_dt_from_text(row["provider_generated_at"], name="provider_generated_at") if row["provider_generated_at"] is not None else None,
                received_at=_dt_from_text(row["received_at"], name="received_at") if row["received_at"] is not None else None,
                validated_at=_dt_from_text(row["validated_at"], name="validated_at") if row["validated_at"] is not None else None,
                validation_passed=bool(int(row["validation_passed"])),
                quality_flags=tuple(DataQualityFlag(f) for f in flags),
                notes=tuple(str(n) for n in notes),
                source_transition=row["source_transition"],
            )
            return QuoteTick(
                instrument_id=str(row["instrument_id"]),
                bid=_opt_dec_from_text(row["bid"], name="bid"),
                ask=_opt_dec_from_text(row["ask"], name="ask"),
                last=_opt_dec_from_text(row["last"], name="last"),
                bid_size=_opt_dec_from_text(row["bid_size"], name="bid_size"),
                ask_size=_opt_dec_from_text(row["ask_size"], name="ask_size"),
                last_size=_opt_dec_from_text(row["last_size"], name="last_size"),
                exchange_timestamp=_dt_from_text(row["exchange_timestamp"], name="exchange_timestamp") if row["exchange_timestamp"] is not None else None,
                receive_timestamp=_dt_from_text(row["receive_timestamp"], name="receive_timestamp") if row["receive_timestamp"] is not None else None,
                sequence=int(row["sequence"]) if row["sequence"] is not None else None,
                provenance=prov,
            )
        except MarketDataCorruptionError:
            raise
        except Exception as e:
            raise MarketDataCorruptionError(f"corrupt quote row id={row['quote_id']!r}: {e}") from e
