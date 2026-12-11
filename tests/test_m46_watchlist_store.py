"""M4.6 Watchlist store tests.

Tests durable watchlist persistence scoped to account_id.
"""


from atlas.market_data.watchlist_store import WatchlistStore


def _make_store(tmp_path) -> WatchlistStore:
    return WatchlistStore(db_path=str(tmp_path / "watchlists.db"))


class TestWatchlistStore:
    """Test WatchlistStore durability and scoping."""

    def test_add_and_retrieve_item(self, tmp_path):
        """Add an item and retrieve it."""
        store = _make_store(tmp_path)
        store.add_watchlist_item(
            account_id="user-1",
            instrument_id="CRYPTO:BTC/USD:COINBASE",
            symbol="BTC/USD",
            asset_class="crypto",
            added_at="2024-01-01T10:00:00Z",
        )
        item = store.get_watchlist_item(
            account_id="user-1", instrument_id="CRYPTO:BTC/USD:COINBASE"
        )
        assert item is not None
        assert item["instrument_id"] == "CRYPTO:BTC/USD:COINBASE"
        assert item["symbol"] == "BTC/USD"
        assert item["asset_class"] == "crypto"
        assert item["account_id"] == "user-1"

    def test_remove_item_stays_removed(self, tmp_path):
        """Remove an item and verify it stays removed."""
        store = _make_store(tmp_path)
        store.add_watchlist_item(
            account_id="user-1",
            instrument_id="CRYPTO:BTC/USD:COINBASE",
            symbol="BTC/USD",
            asset_class="crypto",
        )
        assert store.remove_watchlist_item(
            account_id="user-1", instrument_id="CRYPTO:BTC/USD:COINBASE"
        ) is True
        assert store.get_watchlist_item(
            account_id="user-1", instrument_id="CRYPTO:BTC/USD:COINBASE"
        ) is None
        assert store.remove_watchlist_item(
            account_id="user-1", instrument_id="CRYPTO:BTC/USD:COINBASE"
        ) is False

    def test_persistence_across_restarts(self, tmp_path):
        """Data survives store reconstruction (restart)."""
        db_path = str(tmp_path / "watchlists.db")
        store1 = WatchlistStore(db_path=db_path)
        store1.add_watchlist_item(
            account_id="user-1",
            instrument_id="CRYPTO:BTC/USD:COINBASE",
            symbol="BTC/USD",
            asset_class="crypto",
            added_at="2024-01-01T10:00:00Z",
        )
        # New store instance reading same DB
        store2 = WatchlistStore(db_path=db_path)
        item = store2.get_watchlist_item(
            account_id="user-1", instrument_id="CRYPTO:BTC/USD:COINBASE"
        )
        assert item is not None
        assert item["symbol"] == "BTC/USD"

    def test_duplicate_addition_idempotent(self, tmp_path):
        """Duplicate additions do not create duplicate records."""
        store = _make_store(tmp_path)
        store.add_watchlist_item(
            account_id="user-1",
            instrument_id="CRYPTO:BTC/USD:COINBASE",
            symbol="BTC/USD",
            asset_class="crypto",
            added_at="2024-01-01T10:00:00Z",
        )
        store.add_watchlist_item(
            account_id="user-1",
            instrument_id="CRYPTO:BTC/USD:COINBASE",
            symbol="BTC/USD",
            asset_class="crypto",
            added_at="2024-01-01T11:00:00Z",
        )
        items = store.list_watchlist(account_id="user-1")
        assert len(items) == 1
        assert items[0]["instrument_id"] == "CRYPTO:BTC/USD:COINBASE"

    def test_multi_user_isolation(self, tmp_path):
        """Separate accounts cannot see each other's watchlists."""
        store = _make_store(tmp_path)
        store.add_watchlist_item(
            account_id="user-1",
            instrument_id="CRYPTO:BTC/USD:COINBASE",
            symbol="BTC/USD",
            asset_class="crypto",
        )
        store.add_watchlist_item(
            account_id="user-2",
            instrument_id="CRYPTO:ETH/USD:COINBASE",
            symbol="ETH/USD",
            asset_class="crypto",
        )
        user1 = store.list_watchlist(account_id="user-1")
        user2 = store.list_watchlist(account_id="user-2")
        assert len(user1) == 1
        assert user1[0]["symbol"] == "BTC/USD"
        assert len(user2) == 1
        assert user2[0]["symbol"] == "ETH/USD"
        # Cross-account get returns None
        assert store.get_watchlist_item(
            account_id="user-1", instrument_id="CRYPTO:ETH/USD:COINBASE"
        ) is None

    def test_list_accounts(self, tmp_path):
        """list_accounts returns all accounts with watchlist items."""
        store = _make_store(tmp_path)
        store.add_watchlist_item(
            account_id="user-1",
            instrument_id="CRYPTO:BTC/USD:COINBASE",
            symbol="BTC/USD",
            asset_class="crypto",
        )
        store.add_watchlist_item(
            account_id="user-2",
            instrument_id="CRYPTO:ETH/USD:COINBASE",
            symbol="ETH/USD",
            asset_class="crypto",
        )
        accounts = store.list_accounts()
        assert "user-1" in accounts
        assert "user-2" in accounts
        assert len(accounts) == 2

    def test_watchlist_count(self, tmp_path):
        """watchlist_count returns the count for an account."""
        store = _make_store(tmp_path)
        store.add_watchlist_item(
            account_id="user-1",
            instrument_id="CRYPTO:BTC/USD:COINBASE",
            symbol="BTC/USD",
            asset_class="crypto",
        )
        store.add_watchlist_item(
            account_id="user-1",
            instrument_id="CRYPTO:ETH/USD:COINBASE",
            symbol="ETH/USD",
            asset_class="crypto",
        )
        assert store.watchlist_count(account_id="user-1") == 2
        assert store.watchlist_count(account_id="user-2") == 0

    def test_integrity_check(self, tmp_path):
        """integrity_check passes on a healthy database."""
        store = _make_store(tmp_path)
        assert store.integrity_check() == []

    def test_empty_watchlist(self, tmp_path):
        """Empty watchlist returns empty list."""
        store = _make_store(tmp_path)
        assert store.list_watchlist(account_id="user-1") == []
        assert store.watchlist_count(account_id="user-1") == 0

    def test_schema_version_persists(self, tmp_path):
        """Schema version is recorded in the database."""
        store = _make_store(tmp_path)
        with store.read_conn() as conn:
            row = conn.execute(
                "SELECT version FROM schema_version"
            ).fetchone()
        assert row is not None
        assert int(row["version"]) == 1
