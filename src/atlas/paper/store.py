from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from .models import (
    AccountState,
    AccountStatus,
    FillRecord,
    OrderRecord,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionRecord,
    PositionStatus,
    TradeRecord,
    money,
    utc_now_iso,
)

SCHEMA_VERSION = 2


def _d(value: Any) -> Decimal:
    if value is None:
        return Decimal(0)
    return Decimal(str(value))


def _dt_now() -> str:
    return datetime.now(UTC).isoformat()


class PaperStoreError(RuntimeError):
    pass


class PaperStore:
    """SQLite persistence for paper trading state.

    This store is the authoritative source for account/order/position state.
    JSON exports may be produced by callers but are not authoritative.
    """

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
            row = conn.execute(
                "SELECT MAX(version) AS v FROM schema_version"
            ).fetchone()
            current = int(row["v"]) if row and row["v"] is not None else 0
            if current < 1:
                self._apply_v1(conn)
                conn.execute(
                    "INSERT INTO schema_version(version, applied_at) VALUES (?, ?)",
                    (1, _dt_now()),
                )
                current = 1
            if current < 2:
                self._apply_v2(conn)
                conn.execute(
                    "INSERT INTO schema_version(version, applied_at) VALUES (?, ?)",
                    (2, _dt_now()),
                )
                current = 2
            if current > SCHEMA_VERSION:
                raise PaperStoreError(
                    f"Database schema version {current} is newer than supported {SCHEMA_VERSION}"
                )

    def _apply_v1(self, conn: sqlite3.Connection) -> None:
        statements = [
            """
            CREATE TABLE IF NOT EXISTS accounts (
                account_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                base_currency TEXT NOT NULL,
                initial_capital TEXT NOT NULL,
                cash_balance TEXT NOT NULL,
                available_balance TEXT NOT NULL,
                reserved_margin TEXT NOT NULL,
                realized_pnl TEXT NOT NULL,
                unrealized_pnl TEXT NOT NULL,
                total_equity TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL REFERENCES accounts(account_id) ON DELETE RESTRICT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                order_type TEXT NOT NULL,
                quantity TEXT NOT NULL,
                filled_quantity TEXT NOT NULL,
                remaining_quantity TEXT NOT NULL,
                requested_price TEXT,
                limit_price TEXT,
                average_fill_price TEXT,
                stop_loss_price TEXT,
                take_profit_price TEXT,
                fee_total TEXT NOT NULL,
                status TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                reject_reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                submitted_at TEXT,
                filled_at TEXT,
                cancelled_at TEXT,
                expires_at TEXT,
                note TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                UNIQUE(account_id, idempotency_key)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_orders_account_status ON orders(account_id, status)",
            "CREATE INDEX IF NOT EXISTS idx_orders_account_symbol ON orders(account_id, symbol)",
            """
            CREATE TABLE IF NOT EXISTS fills (
                fill_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE RESTRICT,
                account_id TEXT NOT NULL REFERENCES accounts(account_id) ON DELETE RESTRICT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity TEXT NOT NULL,
                price TEXT NOT NULL,
                fee TEXT NOT NULL,
                slippage_bps TEXT NOT NULL,
                spread_bps TEXT NOT NULL,
                notional TEXT NOT NULL,
                realized_pnl TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                liquidity TEXT NOT NULL,
                note TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_fills_order ON fills(order_id)",
            "CREATE INDEX IF NOT EXISTS idx_fills_account_ts ON fills(account_id, timestamp)",
            """
            CREATE TABLE IF NOT EXISTS positions (
                position_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL REFERENCES accounts(account_id) ON DELETE RESTRICT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity TEXT NOT NULL,
                average_entry_price TEXT NOT NULL,
                current_mark_price TEXT NOT NULL,
                stop_loss_price TEXT,
                take_profit_price TEXT,
                unrealized_pnl TEXT NOT NULL,
                realized_pnl TEXT NOT NULL,
                status TEXT NOT NULL,
                opened_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                closed_at TEXT,
                opening_order_id TEXT REFERENCES orders(order_id) ON DELETE SET NULL,
                last_order_id TEXT REFERENCES orders(order_id) ON DELETE SET NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_positions_account_status ON positions(account_id, status)",
            "CREATE INDEX IF NOT EXISTS idx_positions_account_symbol ON positions(account_id, symbol, status)",
            """
            CREATE TABLE IF NOT EXISTS trades (
                trade_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL REFERENCES accounts(account_id) ON DELETE RESTRICT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity TEXT NOT NULL,
                entry_price TEXT NOT NULL,
                exit_price TEXT NOT NULL,
                gross_pnl TEXT NOT NULL,
                fees TEXT NOT NULL,
                net_pnl TEXT NOT NULL,
                opened_at TEXT NOT NULL,
                closed_at TEXT NOT NULL,
                entry_order_id TEXT,
                exit_order_id TEXT,
                position_id TEXT,
                note TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_trades_account_closed ON trades(account_id, closed_at)",
        ]
        for stmt in statements:
            conn.execute(stmt)

    def _apply_v2(self, conn: sqlite3.Connection) -> None:
        """Add explicit fee-attribution columns (M6.9 accounting audit).

        Backward compatible: existing rows get zero defaults; engine reconciliation
        will report inconsistencies rather than silently repairing corrupted history.
        """
        # positions: entry fee tracking for partial-close attribution
        pos_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(positions)").fetchall()}
        if "entry_fee_total" not in pos_cols:
            conn.execute("ALTER TABLE positions ADD COLUMN entry_fee_total TEXT NOT NULL DEFAULT '0.00000000'")
        if "entry_fee_remaining" not in pos_cols:
            conn.execute("ALTER TABLE positions ADD COLUMN entry_fee_remaining TEXT NOT NULL DEFAULT '0.00000000'")
        # trades: explicit fee breakdown
        trade_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(trades)").fetchall()}
        if "entry_fee_allocated" not in trade_cols:
            conn.execute("ALTER TABLE trades ADD COLUMN entry_fee_allocated TEXT NOT NULL DEFAULT '0.00000000'")
        if "exit_fee" not in trade_cols:
            conn.execute("ALTER TABLE trades ADD COLUMN exit_fee TEXT NOT NULL DEFAULT '0.00000000'")

    # ------------------------------------------------------------------
    # Accounts
    # ------------------------------------------------------------------
    def create_account(
        self,
        *,
        account_id: str,
        name: str,
        base_currency: str = "USD",
        initial_capital: Decimal | float | str = "0",
        metadata: dict[str, Any] | None = None,
    ) -> AccountState:
        now = utc_now_iso()
        cap = money(initial_capital, name="initial_capital")
        if cap < 0:
            raise ValueError("initial_capital must not be negative")
        record = AccountState(
            account_id=account_id,
            name=name,
            base_currency=base_currency.upper(),
            initial_capital=cap,
            cash_balance=cap,
            available_balance=cap,
            reserved_margin=Decimal("0.00000000"),
            realized_pnl=Decimal("0.00000000"),
            unrealized_pnl=Decimal("0.00000000"),
            total_equity=cap,
            status=AccountStatus.ACTIVE.value,
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO accounts (
                    account_id, name, base_currency, initial_capital, cash_balance,
                    available_balance, reserved_margin, realized_pnl, unrealized_pnl,
                    total_equity, status, created_at, updated_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._account_row(record),
            )
        return record

    def get_account(self, account_id: str) -> AccountState | None:
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
        return self._account_from_row(row) if row else None

    def list_accounts(self) -> list[AccountState]:
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM accounts ORDER BY created_at ASC"
            ).fetchall()
        return [self._account_from_row(r) for r in rows]

    def save_account(self, account: AccountState, *, conn: sqlite3.Connection | None = None) -> None:
        sql = """
            UPDATE accounts SET
                name=?, base_currency=?, initial_capital=?, cash_balance=?,
                available_balance=?, reserved_margin=?, realized_pnl=?, unrealized_pnl=?,
                total_equity=?, status=?, created_at=?, updated_at=?, metadata_json=?
            WHERE account_id=?
        """
        params = (
            account.name,
            account.base_currency,
            str(account.initial_capital),
            str(account.cash_balance),
            str(account.available_balance),
            str(account.reserved_margin),
            str(account.realized_pnl),
            str(account.unrealized_pnl),
            str(account.total_equity),
            account.status,
            account.created_at,
            account.updated_at,
            json.dumps(account.metadata, sort_keys=True),
            account.account_id,
        )
        if conn is not None:
            cur = conn.execute(sql, params)
            if cur.rowcount != 1:
                raise PaperStoreError(f"account not found: {account.account_id}")
            return
        with self.transaction() as c:
            cur = c.execute(sql, params)
            if cur.rowcount != 1:
                raise PaperStoreError(f"account not found: {account.account_id}")

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------
    def insert_order(self, order: OrderRecord, *, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT INTO orders (
                order_id, account_id, symbol, side, order_type, quantity,
                filled_quantity, remaining_quantity, requested_price, limit_price,
                average_fill_price, stop_loss_price, take_profit_price, fee_total,
                status, idempotency_key, reject_reason, created_at, updated_at,
                submitted_at, filled_at, cancelled_at, expires_at, note, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            self._order_row(order),
        )

    def update_order(self, order: OrderRecord, *, conn: sqlite3.Connection) -> None:
        cur = conn.execute(
            """
            UPDATE orders SET
                symbol=?, side=?, order_type=?, quantity=?, filled_quantity=?,
                remaining_quantity=?, requested_price=?, limit_price=?, average_fill_price=?,
                stop_loss_price=?, take_profit_price=?, fee_total=?, status=?,
                idempotency_key=?, reject_reason=?, created_at=?, updated_at=?,
                submitted_at=?, filled_at=?, cancelled_at=?, expires_at=?, note=?, metadata_json=?
            WHERE order_id=? AND account_id=?
            """,
            (
                order.symbol,
                order.side.value,
                order.order_type.value,
                str(order.quantity),
                str(order.filled_quantity),
                str(order.remaining_quantity),
                str(order.requested_price) if order.requested_price is not None else None,
                str(order.limit_price) if order.limit_price is not None else None,
                str(order.average_fill_price) if order.average_fill_price is not None else None,
                str(order.stop_loss_price) if order.stop_loss_price is not None else None,
                str(order.take_profit_price) if order.take_profit_price is not None else None,
                str(order.fee_total),
                order.status.value,
                order.idempotency_key,
                order.reject_reason,
                order.created_at,
                order.updated_at,
                order.submitted_at,
                order.filled_at,
                order.cancelled_at,
                order.expires_at,
                order.note,
                json.dumps(order.metadata, sort_keys=True),
                order.order_id,
                order.account_id,
            ),
        )
        if cur.rowcount != 1:
            raise PaperStoreError(f"order not found: {order.order_id}")

    def get_order(self, order_id: str) -> OrderRecord | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        return self._order_from_row(row) if row else None

    def get_order_by_idempotency(self, account_id: str, idempotency_key: str) -> OrderRecord | None:
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE account_id=? AND idempotency_key=?",
                (account_id, idempotency_key),
            ).fetchone()
        return self._order_from_row(row) if row else None

    def list_orders(self, account_id: str, *, status: str | None = None) -> list[OrderRecord]:
        q = "SELECT * FROM orders WHERE account_id=?"
        params: list[Any] = [account_id]
        if status is not None:
            q += " AND status=?"
            params.append(status)
        q += " ORDER BY created_at ASC, order_id ASC"
        with self.read_conn() as conn:
            rows = conn.execute(q, params).fetchall()
        return [self._order_from_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Fills
    # ------------------------------------------------------------------
    def insert_fill(self, fill: FillRecord, *, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT INTO fills (
                fill_id, order_id, account_id, symbol, side, quantity, price, fee,
                slippage_bps, spread_bps, notional, realized_pnl, timestamp, liquidity, note, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fill.fill_id,
                fill.order_id,
                fill.account_id,
                fill.symbol,
                fill.side.value,
                str(fill.quantity),
                str(fill.price),
                str(fill.fee),
                str(fill.slippage_bps),
                str(fill.spread_bps),
                str(fill.notional),
                str(fill.realized_pnl),
                fill.timestamp,
                fill.liquidity,
                fill.note,
                json.dumps(fill.metadata, sort_keys=True),
            ),
        )

    def list_fills(self, account_id: str, *, order_id: str | None = None) -> list[FillRecord]:
        q = "SELECT * FROM fills WHERE account_id=?"
        params: list[Any] = [account_id]
        if order_id is not None:
            q += " AND order_id=?"
            params.append(order_id)
        q += " ORDER BY timestamp ASC, fill_id ASC"
        with self.read_conn() as conn:
            rows = conn.execute(q, params).fetchall()
        return [self._fill_from_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------
    def insert_position(self, position: PositionRecord, *, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT INTO positions (
                position_id, account_id, symbol, side, quantity, average_entry_price,
                current_mark_price, stop_loss_price, take_profit_price, unrealized_pnl,
                realized_pnl, status, opened_at, updated_at, closed_at,
                opening_order_id, last_order_id, entry_fee_total, entry_fee_remaining, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            self._position_row(position),
        )

    def update_position(self, position: PositionRecord, *, conn: sqlite3.Connection) -> None:
        cur = conn.execute(
            """
            UPDATE positions SET
                symbol=?, side=?, quantity=?, average_entry_price=?, current_mark_price=?,
                stop_loss_price=?, take_profit_price=?, unrealized_pnl=?, realized_pnl=?,
                status=?, opened_at=?, updated_at=?, closed_at=?, opening_order_id=?,
                last_order_id=?, entry_fee_total=?, entry_fee_remaining=?, metadata_json=?
            WHERE position_id=? AND account_id=?
            """,
            (
                position.symbol,
                position.side.value,
                str(position.quantity),
                str(position.average_entry_price),
                str(position.current_mark_price),
                str(position.stop_loss_price) if position.stop_loss_price is not None else None,
                str(position.take_profit_price) if position.take_profit_price is not None else None,
                str(position.unrealized_pnl),
                str(position.realized_pnl),
                position.status.value,
                position.opened_at,
                position.updated_at,
                position.closed_at,
                position.opening_order_id,
                position.last_order_id,
                str(position.entry_fee_total),
                str(position.entry_fee_remaining),
                json.dumps(position.metadata, sort_keys=True),
                position.position_id,
                position.account_id,
            ),
        )
        if cur.rowcount != 1:
            raise PaperStoreError(f"position not found: {position.position_id}")

    def get_position(self, position_id: str) -> PositionRecord | None:
        with self.read_conn() as conn:
            row = conn.execute("SELECT * FROM positions WHERE position_id=?", (position_id,)).fetchone()
        return self._position_from_row(row) if row else None

    def get_open_position(self, account_id: str, symbol: str) -> PositionRecord | None:
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM positions
                WHERE account_id=? AND symbol=? AND status=?
                ORDER BY opened_at DESC LIMIT 1
                """,
                (account_id, symbol, PositionStatus.OPEN.value),
            ).fetchone()
        return self._position_from_row(row) if row else None

    def list_positions(self, account_id: str, *, status: str | None = None) -> list[PositionRecord]:
        q = "SELECT * FROM positions WHERE account_id=?"
        params: list[Any] = [account_id]
        if status is not None:
            q += " AND status=?"
            params.append(status)
        q += " ORDER BY opened_at ASC, position_id ASC"
        with self.read_conn() as conn:
            rows = conn.execute(q, params).fetchall()
        return [self._position_from_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Trades
    # ------------------------------------------------------------------
    def insert_trade(self, trade: TradeRecord, *, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, account_id, symbol, side, quantity, entry_price, exit_price,
                gross_pnl, fees, net_pnl, opened_at, closed_at, entry_order_id, exit_order_id,
                position_id, note, entry_fee_allocated, exit_fee, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade.trade_id, trade.account_id, trade.symbol, trade.side.value,
                str(trade.quantity), str(trade.entry_price), str(trade.exit_price),
                str(trade.gross_pnl), str(trade.fees), str(trade.net_pnl),
                trade.opened_at, trade.closed_at, trade.entry_order_id, trade.exit_order_id,
                trade.position_id, trade.note,
                str(trade.entry_fee_allocated), str(trade.exit_fee),
                json.dumps(trade.metadata, sort_keys=True),
            ),
        )

    def list_trades(self, account_id: str) -> list[TradeRecord]:
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM trades WHERE account_id=? ORDER BY closed_at ASC, trade_id ASC",
                (account_id,),
            ).fetchall()
        return [self._trade_from_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Integrity / maintenance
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
    # Row mapping
    # ------------------------------------------------------------------
    @staticmethod
    def _account_row(a: AccountState) -> tuple[Any, ...]:
        return (
            a.account_id, a.name, a.base_currency, str(a.initial_capital), str(a.cash_balance),
            str(a.available_balance), str(a.reserved_margin), str(a.realized_pnl),
            str(a.unrealized_pnl), str(a.total_equity), a.status, a.created_at, a.updated_at,
            json.dumps(a.metadata, sort_keys=True),
        )

    @staticmethod
    def _account_from_row(row: sqlite3.Row) -> AccountState:
        return AccountState(
            account_id=row["account_id"],
            name=row["name"],
            base_currency=row["base_currency"],
            initial_capital=_d(row["initial_capital"]),
            cash_balance=_d(row["cash_balance"]),
            available_balance=_d(row["available_balance"]),
            reserved_margin=_d(row["reserved_margin"]),
            realized_pnl=_d(row["realized_pnl"]),
            unrealized_pnl=_d(row["unrealized_pnl"]),
            total_equity=_d(row["total_equity"]),
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _order_row(o: OrderRecord) -> tuple[Any, ...]:
        return (
            o.order_id, o.account_id, o.symbol, o.side.value, o.order_type.value,
            str(o.quantity), str(o.filled_quantity), str(o.remaining_quantity),
            str(o.requested_price) if o.requested_price is not None else None,
            str(o.limit_price) if o.limit_price is not None else None,
            str(o.average_fill_price) if o.average_fill_price is not None else None,
            str(o.stop_loss_price) if o.stop_loss_price is not None else None,
            str(o.take_profit_price) if o.take_profit_price is not None else None,
            str(o.fee_total), o.status.value, o.idempotency_key, o.reject_reason,
            o.created_at, o.updated_at, o.submitted_at, o.filled_at, o.cancelled_at,
            o.expires_at, o.note, json.dumps(o.metadata, sort_keys=True),
        )

    @staticmethod
    def _order_from_row(row: sqlite3.Row) -> OrderRecord:
        return OrderRecord(
            order_id=row["order_id"],
            account_id=row["account_id"],
            symbol=row["symbol"],
            side=OrderSide(row["side"]),
            order_type=OrderType(row["order_type"]),
            quantity=_d(row["quantity"]),
            filled_quantity=_d(row["filled_quantity"]),
            remaining_quantity=_d(row["remaining_quantity"]),
            requested_price=_d(row["requested_price"]) if row["requested_price"] is not None else None,
            limit_price=_d(row["limit_price"]) if row["limit_price"] is not None else None,
            average_fill_price=_d(row["average_fill_price"]) if row["average_fill_price"] is not None else None,
            stop_loss_price=_d(row["stop_loss_price"]) if row["stop_loss_price"] is not None else None,
            take_profit_price=_d(row["take_profit_price"]) if row["take_profit_price"] is not None else None,
            fee_total=_d(row["fee_total"]),
            status=OrderStatus(row["status"]),
            idempotency_key=row["idempotency_key"],
            reject_reason=row["reject_reason"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            submitted_at=row["submitted_at"],
            filled_at=row["filled_at"],
            cancelled_at=row["cancelled_at"],
            expires_at=row["expires_at"],
            note=row["note"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _fill_from_row(row: sqlite3.Row) -> FillRecord:
        return FillRecord(
            fill_id=row["fill_id"],
            order_id=row["order_id"],
            account_id=row["account_id"],
            symbol=row["symbol"],
            side=OrderSide(row["side"]),
            quantity=_d(row["quantity"]),
            price=_d(row["price"]),
            fee=_d(row["fee"]),
            slippage_bps=_d(row["slippage_bps"]),
            spread_bps=_d(row["spread_bps"]),
            notional=_d(row["notional"]),
            realized_pnl=_d(row["realized_pnl"]),
            timestamp=row["timestamp"],
            liquidity=row["liquidity"],
            note=row["note"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _position_row(p: PositionRecord) -> tuple[Any, ...]:
        return (
            p.position_id, p.account_id, p.symbol, p.side.value, str(p.quantity),
            str(p.average_entry_price), str(p.current_mark_price),
            str(p.stop_loss_price) if p.stop_loss_price is not None else None,
            str(p.take_profit_price) if p.take_profit_price is not None else None,
            str(p.unrealized_pnl), str(p.realized_pnl), p.status.value,
            p.opened_at, p.updated_at, p.closed_at, p.opening_order_id, p.last_order_id,
            str(p.entry_fee_total), str(p.entry_fee_remaining),
            json.dumps(p.metadata, sort_keys=True),
        )

    @staticmethod
    def _position_from_row(row: sqlite3.Row) -> PositionRecord:
        # v2 columns may be absent only in malformed DBs; migration adds them.
        keys = set(row.keys())
        entry_fee_total = _d(row["entry_fee_total"]) if "entry_fee_total" in keys else Decimal("0.00000000")
        entry_fee_remaining = _d(row["entry_fee_remaining"]) if "entry_fee_remaining" in keys else Decimal("0.00000000")
        return PositionRecord(
            position_id=row["position_id"],
            account_id=row["account_id"],
            symbol=row["symbol"],
            side=OrderSide(row["side"]),
            quantity=_d(row["quantity"]),
            average_entry_price=_d(row["average_entry_price"]),
            current_mark_price=_d(row["current_mark_price"]),
            stop_loss_price=_d(row["stop_loss_price"]) if row["stop_loss_price"] is not None else None,
            take_profit_price=_d(row["take_profit_price"]) if row["take_profit_price"] is not None else None,
            unrealized_pnl=_d(row["unrealized_pnl"]),
            realized_pnl=_d(row["realized_pnl"]),
            status=PositionStatus(row["status"]),
            opened_at=row["opened_at"],
            updated_at=row["updated_at"],
            closed_at=row["closed_at"],
            opening_order_id=row["opening_order_id"],
            last_order_id=row["last_order_id"],
            entry_fee_total=entry_fee_total,
            entry_fee_remaining=entry_fee_remaining,
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _trade_from_row(row: sqlite3.Row) -> TradeRecord:
        keys = set(row.keys())
        entry_fee_allocated = _d(row["entry_fee_allocated"]) if "entry_fee_allocated" in keys else Decimal("0.00000000")
        exit_fee = _d(row["exit_fee"]) if "exit_fee" in keys else _d(row["fees"])
        return TradeRecord(
            trade_id=row["trade_id"],
            account_id=row["account_id"],
            symbol=row["symbol"],
            side=OrderSide(row["side"]),
            quantity=_d(row["quantity"]),
            entry_price=_d(row["entry_price"]),
            exit_price=_d(row["exit_price"]),
            gross_pnl=_d(row["gross_pnl"]),
            fees=_d(row["fees"]),
            net_pnl=_d(row["net_pnl"]),
            opened_at=row["opened_at"],
            closed_at=row["closed_at"],
            entry_order_id=row["entry_order_id"],
            exit_order_id=row["exit_order_id"],
            position_id=row["position_id"],
            note=row["note"],
            entry_fee_allocated=entry_fee_allocated,
            exit_fee=exit_fee,
            metadata=json.loads(row["metadata_json"] or "{}"),
        )
