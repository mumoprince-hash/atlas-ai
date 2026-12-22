"""M4.6 Market Observatory backend tests.

Tests the new market observability API endpoints:
- Instrument discovery (GET /market/instruments)
- Market overview (GET /market/overview)
- Historical candles (GET /market/candles)
- Watchlist management (GET/POST/DELETE /market/watchlist)
- WebSocket market streaming (WS /ws/market)
- Data quality integration (GET /data-quality-summary)
"""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from atlas.application.api import app, app_state
from atlas.market_data.models import (
    AssetClass,
    Candle,
    DataProvenance,
    DataQualityFlag,
    InstrumentId,
    InstrumentStatus,
)


def _make_instrument(
    canonical_id: str = "CRYPTO:BTC/USD:COINBASE",
    symbol: str = "BTC/USD",
    provider_id: str = "BTC-USD",
) -> InstrumentId:
    return InstrumentId(
        canonical_id=canonical_id,
        symbol=symbol,
        asset_class=AssetClass.CRYPTO,
        base_currency="BTC",
        quote_currency="USD",
        exchange="coinbase_exchange",
        venue="coinbase_exchange",
        provider_ids={"coinbase": provider_id},
        status=InstrumentStatus.ACTIVE,
        description="Bitcoin / US Dollar",
    )


def _make_candle(
    instrument_id: str = "CRYPTO:BTC/USD:COINBASE",
    timeframe: str = "1h",
    open_time: datetime | None = None,
    open_price: Decimal = Decimal(50000),
    high: Decimal = Decimal(51000),
    low: Decimal = Decimal(49000),
    close: Decimal = Decimal(50500),
    volume: Decimal = Decimal("1.0"),
) -> Candle:
    if open_time is None:
        open_time = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
    return Candle(
        instrument_id=instrument_id,
        timeframe=timeframe,
        open_time=open_time,
        close_time=open_time + timedelta(minutes=59),
        open=open_price,
        high=high,
        low=low,
        close=close,
        volume=volume,
        provenance=DataProvenance(
            source="coinbase",
            provider_generated_at=open_time,
            received_at=open_time,
            validated_at=open_time,
            validation_passed=True,
            quality_flags=(DataQualityFlag.OK,),
            notes=(),
            source_transition=None,
        ),
        is_complete=True,
    )


class TestMarketInstruments:
    """Test GET /market/instruments endpoint."""

    def test_list_instruments(self):
        """Instrument discovery covers every asset class in the registry."""
        from atlas.markets.registry import INSTRUMENTS

        client = TestClient(app)
        with patch.object(
            app_state.coinbase_adapter, "list_instruments"
        ) as mock_list:
            mock_list.return_value = [
                _make_instrument(),
                _make_instrument(
                    symbol="ETH/USD",
                    canonical_id="CRYPTO:ETH/USD:COINBASE",
                    provider_id="ETH-USD",
                ),
            ]
            response = client.get("/market/instruments")
            assert response.status_code == 200
            data = response.json()
            # Registry is authoritative; Coinbase rows already in it are deduped.
            assert data["total"] == len(INSTRUMENTS)
            assert "coinbase" in data["provider"]
            assert "yahoo" in data["provider"]
            by_symbol = {row["symbol"]: row for row in data["instruments"]}
            assert {"BTC/USD", "EUR/USD", "AAPL", "SPY", "SPX", "XAU/USD", "WTI"} <= set(by_symbol)
            assert by_symbol["AAPL"]["asset_class"] == "stocks"

    def test_list_instruments_provider_error(self):
        """Coinbase discovery failure still returns the registry catalog."""
        client = TestClient(app)
        with patch.object(
            app_state.coinbase_adapter, "list_instruments"
        ) as mock_list:
            mock_list.side_effect = Exception("Provider unavailable")
            response = client.get("/market/instruments")
            assert response.status_code == 200
            data = response.json()
            assert data["total"] > 0
            assert data["provider"] != "coinbase"


class TestMarketOverview:
    """Test GET /market/overview endpoint."""

    def test_market_overview_returns_data(self):
        """Market overview returns real quote data."""
        client = TestClient(app)
        inst = _make_instrument()
        quote = MagicMock()
        quote.last = Decimal(50500)
        quote.bid = Decimal(50490)
        quote.ask = Decimal(50510)
        quote.receive_timestamp = datetime(2024, 1, 1, 10, 30, tzinfo=UTC)
        quote.provenance.quality_flags = (DataQualityFlag.OK,)

        with patch.object(
            app_state.coinbase_adapter, "get_instrument", return_value=inst
        ), patch.object(
            app_state.coinbase_adapter, "get_latest_quote", return_value=quote
        ):
            response = client.get("/market/overview?instrument_id=CRYPTO:BTC/USD:COINBASE")
            assert response.status_code == 200
            data = response.json()
            assert data["overview"]["instrument_id"] == "CRYPTO:BTC/USD:COINBASE"
            assert data["overview"]["symbol"] == "BTC/USD"
            assert data["overview"]["last_price"] == "50500"
            assert data["overview"]["source"] == "coinbase"
            assert data["overview"]["data_freshness"] in ("live", "stale", "unavailable")

    def test_market_overview_instrument_not_found(self):
        """Unknown instrument returns 404."""
        client = TestClient(app)
        with patch.object(
            app_state.coinbase_adapter, "get_instrument", return_value=None
        ):
            response = client.get("/market/overview?instrument_id=CRYPTO:UNKNOWN:COINBASE")
            assert response.status_code == 404

    def test_market_overview_unavailable_fields_are_none(self):
        """Missing quote fields are None, never zero."""
        client = TestClient(app)
        inst = _make_instrument()
        quote = MagicMock()
        quote.last = None
        quote.bid = None
        quote.ask = None
        quote.receive_timestamp = None
        quote.provenance.quality_flags = ()

        with patch.object(
            app_state.coinbase_adapter, "get_instrument", return_value=inst
        ), patch.object(
            app_state.coinbase_adapter, "get_latest_quote", return_value=quote
        ):
            response = client.get("/market/overview?instrument_id=CRYPTO:BTC/USD:COINBASE")
            assert response.status_code == 200
            data = response.json()
            assert data["overview"]["last_price"] is None
            assert data["overview"]["bid"] is None
            assert data["overview"]["ask"] is None
            assert data["overview"]["data_freshness"] == "unavailable"


class TestMarketCandles:
    """Test GET /market/candles endpoint."""

    def test_market_candles_returns_data(self):
        """Historical candles endpoint returns validated candles."""
        client = TestClient(app)
        inst = _make_instrument()
        candles = [
            _make_candle(open_time=datetime(2024, 1, 1, 10, i, tzinfo=UTC), open_price=Decimal(50000) + Decimal(i * 100))
            for i in range(5)
        ]

        with patch.object(
            app_state.coinbase_adapter, "get_instrument", return_value=inst
        ), patch.object(
            app_state.coinbase_adapter, "capabilities"
        ) as mock_caps, patch.object(
            app_state.coinbase_adapter, "get_historical_candles", return_value=candles
        ):
            mock_caps.return_value.supported_timeframes = ("1m", "5m", "15m", "1h", "6h", "1d")
            response = client.get(
                "/market/candles?instrument_id=CRYPTO:BTC/USD:COINBASE&timeframe=1h&limit=100"
            )
            assert response.status_code == 200
            data = response.json()
            assert data["instrument_id"] == "CRYPTO:BTC/USD:COINBASE"
            assert data["timeframe"] == "1h"
            assert data["total"] == 5
            assert len(data["candles"]) == 5
            assert data["candles"][0]["open"] == "50000"
            assert data["candles"][0]["source"] == "coinbase"

    def test_market_candles_unsupported_timeframe(self):
        """Unsupported timeframe returns 400."""
        client = TestClient(app)
        inst = _make_instrument()
        with patch.object(
            app_state.coinbase_adapter, "get_instrument", return_value=inst
        ), patch.object(
            app_state.coinbase_adapter, "capabilities"
        ) as mock_caps:
            mock_caps.return_value.supported_timeframes = ("1h",)
            response = client.get(
                "/market/candles?instrument_id=CRYPTO:BTC/USD:COINBASE&timeframe=1w"
            )
            assert response.status_code == 400

    def test_market_candles_invalid_date_range(self):
        """End before start returns 400."""
        client = TestClient(app)
        inst = _make_instrument()
        with patch.object(
            app_state.coinbase_adapter, "get_instrument", return_value=inst
        ), patch.object(
            app_state.coinbase_adapter, "capabilities"
        ) as mock_caps:
            mock_caps.return_value.supported_timeframes = ("1h",)
            response = client.get(
                "/market/candles?instrument_id=CRYPTO:BTC/USD:COINBASE&timeframe=1h"
                "&start=2024-01-02T00:00:00Z&end=2024-01-01T00:00:00Z"
            )
            assert response.status_code == 400


class TestMultiAssetMarketEndpoints:
    """Non-crypto asset classes are routed to their own provider."""

    def test_overview_uses_catalog_snapshot(self):
        client = TestClient(app)
        snapshot = {
            "instrument_id": "AAPL",
            "symbol": "AAPL",
            "last_price": "190.5",
            "bid": None,
            "ask": None,
            "change_24h": "1.2",
            "change_24h_pct": "0.63",
            "high_24h": "191.0",
            "low_24h": "188.9",
            "volume_24h": "5.0e7",
            "source": "yahoo",
            "last_update": "2024-01-02T00:00:00+00:00",
            "data_freshness": "delayed",
            "quality_flags": [],
        }
        with patch("atlas.markets.catalog.snapshot", return_value=snapshot):
            response = client.get("/market/overview?instrument_id=AAPL")
        assert response.status_code == 200
        data = response.json()["overview"]
        assert data["instrument_id"] == "AAPL"
        assert data["source"] == "yahoo"
        assert data["bid"] is None
        assert data["data_freshness"] == "delayed"

    def test_candles_routed_to_provider(self):
        from atlas.models import Candle

        client = TestClient(app)
        candles = [
            Candle(
                symbol="AAPL",
                timeframe="1d",
                timestamp=datetime(2024, 1, 1, tzinfo=UTC),
                open=185.0,
                high=190.0,
                low=184.0,
                close=189.0,
                volume=1_000_000.0,
                source="yahoo",
                asset_class="stocks",
            )
        ]
        with patch("atlas.markets.catalog.fetch_candles", return_value=candles):
            response = client.get("/market/candles?instrument_id=AAPL&timeframe=1d&limit=10")
        assert response.status_code == 200
        data = response.json()
        assert data["instrument_id"] == "AAPL"
        assert data["total"] == 1
        assert data["candles"][0]["source"] == "yahoo"
        assert data["candles"][0]["close"] == "189"

    def test_candles_rejects_timeframe_provider_cannot_serve(self):
        client = TestClient(app)
        response = client.get("/market/candles?instrument_id=AAPL&timeframe=6h")
        assert response.status_code == 400


class TestMarketWatchlist:
    """Test watchlist endpoints."""

    def setup_method(self):
        """Clear the watchlist store before each test for isolation."""
        app_state.watchlist_store.clear_all()

    def test_watchlist_crud(self):
        """Add, list, remove watchlist items scoped to account_id."""
        client = TestClient(app)
        account_id = "user-1"
        instrument_id = "CRYPTO:TEST:COINBASE"

        inst = _make_instrument(canonical_id=instrument_id, symbol="TEST/USD", provider_id="TEST-USD")
        with patch.object(
            app_state.coinbase_adapter, "get_instrument", return_value=inst
        ):
            # Add
            response = client.post(
                "/market/watchlist",
                json={
                    "account_id": account_id,
                    "instrument_id": instrument_id,
                    "symbol": "TEST/USD",
                    "asset_class": "crypto",
                    "added_at": "2024-01-01T10:00:00Z",
                },
            )
            assert response.status_code == 200
            data = response.json()
            assert data["total"] == 1
            assert data["watchlist"][0]["symbol"] == "TEST/USD"
            assert data["watchlist"][0]["account_id"] == account_id

            # List
            response = client.get(f"/market/watchlist?account_id={account_id}")
            assert response.status_code == 200
            assert response.json()["total"] == 1

            # Remove
            response = client.delete(f"/market/watchlist/{instrument_id}?account_id={account_id}")
            assert response.status_code == 200
            assert response.json()["total"] == 0

    def test_watchlist_add_unknown_instrument(self):
        """Adding unknown instrument returns 404."""
        client = TestClient(app)
        account_id = "user-1"
        with patch.object(
            app_state.coinbase_adapter, "get_instrument", return_value=None
        ):
            response = client.post(
                "/market/watchlist",
                json={
                    "account_id": account_id,
                    "instrument_id": "CRYPTO:UNKNOWN:COINBASE",
                    "symbol": "UNK/USD",
                    "asset_class": "crypto",
                    "added_at": "2024-01-01T10:00:00Z",
                },
            )
            assert response.status_code == 404

    def test_watchlist_add_missing_account_id(self):
        """Missing account_id returns 422 (validation error)."""
        client = TestClient(app)
        response = client.post(
            "/market/watchlist",
            json={
                "instrument_id": "CRYPTO:BTC/USD:COINBASE",
                "symbol": "BTC/USD",
                "asset_class": "crypto",
            },
        )
        assert response.status_code == 422

    def test_watchlist_list_missing_account_id(self):
        """Missing account_id on list returns 422 (validation error)."""
        client = TestClient(app)
        response = client.get("/market/watchlist")
        assert response.status_code == 422

    def test_watchlist_remove_missing_account_id(self):
        """Missing account_id on remove returns 405 (method not allowed due to missing query param)."""
        client = TestClient(app)
        response = client.delete("/market/watchlist/CRYPTO:BTC/USD:COINBASE")
        assert response.status_code == 405

    def test_watchlist_remove_nonexistent(self):
        """Removing nonexistent item returns 404."""
        client = TestClient(app)
        account_id = "user-1"
        # Use a simple instrument_id without colons for URL path safety
        response = client.delete(
            f"/market/watchlist/NONEXISTENT_INSTRUMENT?account_id={account_id}"
        )
        assert response.status_code == 404

    def test_watchlist_multi_user_isolation(self):
        """Separate accounts cannot see each other's items."""
        client = TestClient(app)
        account_1 = "user-1"
        account_2 = "user-2"
        inst_1 = _make_instrument(canonical_id="CRYPTO:BTC/USD:COINBASE", symbol="BTC/USD", provider_id="BTC-USD")
        inst_2 = _make_instrument(canonical_id="CRYPTO:ETH/USD:COINBASE", symbol="ETH/USD", provider_id="ETH-USD")

        with patch.object(
            app_state.coinbase_adapter, "get_instrument", side_effect=[inst_1, inst_2]
        ):
            # User 1 adds BTC
            client.post(
                "/market/watchlist",
                json={
                    "account_id": account_1,
                    "instrument_id": "CRYPTO:BTC/USD:COINBASE",
                    "symbol": "BTC/USD",
                    "asset_class": "crypto",
                    "added_at": "2024-01-01T10:00:00Z",
                },
            )
            # User 2 adds ETH
            client.post(
                "/market/watchlist",
                json={
                    "account_id": account_2,
                    "instrument_id": "CRYPTO:ETH/USD:COINBASE",
                    "symbol": "ETH/USD",
                    "asset_class": "crypto",
                    "added_at": "2024-01-01T10:00:00Z",
                },
            )

            # User 1 sees only BTC
            resp = client.get(f"/market/watchlist?account_id={account_1}")
            assert resp.status_code == 200
            assert resp.json()["total"] == 1
            assert resp.json()["watchlist"][0]["symbol"] == "BTC/USD"

            # User 2 sees only ETH
            resp = client.get(f"/market/watchlist?account_id={account_2}")
            assert resp.status_code == 200
            assert resp.json()["total"] == 1
            assert resp.json()["watchlist"][0]["symbol"] == "ETH/USD"


class TestMarketWebSocket:
    """Test WebSocket market streaming."""

    def test_market_websocket_connection(self):
        """WebSocket connection accepts and sends ack."""
        client = TestClient(app)
        with client.websocket_connect("/ws/market") as websocket:
            data = websocket.receive_json()
            assert data["type"] == "connection"
            assert data["data"]["status"] == "connected"

    def test_market_websocket_subscribe(self):
        """Subscribe to instrument ticker."""
        client = TestClient(app)
        inst = _make_instrument()
        with patch.object(
            app_state.coinbase_adapter, "get_instrument", return_value=inst
        ), client.websocket_connect("/ws/market") as websocket:
            websocket.receive_json()  # connection ack
            websocket.send_json(
                {
                    "action": "subscribe",
                    "instrument_id": "CRYPTO:BTC/USD:COINBASE",
                    "channel": "ticker",
                }
            )
            data = websocket.receive_json()
            assert data["type"] == "ack"
            assert data["data"]["status"] == "subscribed"

    def test_market_websocket_unknown_instrument(self):
        """Subscribing to unknown instrument returns error."""
        client = TestClient(app)
        with patch.object(
            app_state.coinbase_adapter, "get_instrument", return_value=None
        ), client.websocket_connect("/ws/market") as websocket:
            websocket.receive_json()  # connection ack
            websocket.send_json(
                {
                    "action": "subscribe",
                    "instrument_id": "CRYPTO:UNKNOWN:COINBASE",
                    "channel": "ticker",
                }
            )
            data = websocket.receive_json()
            assert data["type"] == "error"

    def test_market_websocket_invalid_action(self):
        """Unknown action returns error."""
        client = TestClient(app)
        with client.websocket_connect("/ws/market") as websocket:
            websocket.receive_json()  # connection ack
            websocket.send_json({"action": "invalid_action"})
            data = websocket.receive_json()
            assert data["type"] == "error"

    def test_market_websocket_duplicate_subscription(self):
        """Duplicate subscription is ignored."""
        client = TestClient(app)
        inst = _make_instrument()
        with patch.object(
            app_state.coinbase_adapter, "get_instrument", return_value=inst
        ), client.websocket_connect("/ws/market") as websocket:
            websocket.receive_json()  # connection ack
            # Subscribe twice
            websocket.send_json(
                {
                    "action": "subscribe",
                    "instrument_id": "CRYPTO:BTC/USD:COINBASE",
                    "channel": "ticker",
                }
            )
            websocket.receive_json()  # first ack
            websocket.send_json(
                {
                    "action": "subscribe",
                    "instrument_id": "CRYPTO:BTC/USD:COINBASE",
                    "channel": "ticker",
                }
            )
            data = websocket.receive_json()  # second ack (duplicate ignored)
            assert data["type"] == "ack"

    def test_market_websocket_unsubscribe(self):
        """Unsubscribe removes instrument."""
        client = TestClient(app)
        inst = _make_instrument()
        with patch.object(
            app_state.coinbase_adapter, "get_instrument", return_value=inst
        ), client.websocket_connect("/ws/market") as websocket:
            websocket.receive_json()  # connection ack
            websocket.send_json(
                {
                    "action": "subscribe",
                    "instrument_id": "CRYPTO:BTC/USD:COINBASE",
                    "channel": "ticker",
                }
            )
            websocket.receive_json()  # subscribe ack
            websocket.send_json(
                {"action": "unsubscribe", "instrument_id": "CRYPTO:BTC/USD:COINBASE"}
            )
            data = websocket.receive_json()
            assert data["type"] == "ack"
            assert data["data"]["status"] == "unsubscribed"


class _MockWebSocket:
    def __init__(self):
        self.messages = []
        self.closed = False

    async def send_text(self, message: str):
        self.messages.append(message)

    async def accept(self):
        pass

    async def close(self):
        self.closed = True


class TestWebSocketStreaming:
    """Test WebSocket streaming broadcast logic directly.

    Tests that market_manager.broadcast_to_instrument correctly
    delivers messages only to subscribed clients, that duplicate
    subscriptions are handled correctly, and that disconnect cleanup
    works properly.
    """

    @pytest.fixture
    def market_manager_fixture(self):
        """Fresh market manager for each test."""
        from atlas.application.api import market_manager
        market_manager.active_connections.clear()
        market_manager.instrument_subscribers.clear()
        market_manager.connection_subscriptions.clear()
        return market_manager

    @pytest.fixture
    def mock_websocket(self):
        """Create a mock WebSocket with a message queue."""
        class MockWebSocket:
            def __init__(self):
                self.messages = []
                self.closed = False

            async def send_text(self, message: str):
                self.messages.append(message)

            async def accept(self):
                pass

            async def close(self):
                self.closed = True

        return MockWebSocket()

    def test_broadcast_to_instrument_delivers_to_subscriber(
        self, market_manager_fixture, mock_websocket
    ):
        """Subscribed client receives broadcast messages."""
        import asyncio
        engine = market_manager_fixture
        asyncio.run(engine.connect(mock_websocket))
        engine.subscribe(mock_websocket, "BTC/USD")

        message = {
            "type": "ticker",
            "instrument_id": "BTC/USD",
            "data": {"last": "50500", "provider": "coinbase"},
        }

        asyncio.run(
            market_manager_fixture.broadcast_to_instrument(
                "BTC/USD", message
            )
        )

        assert len(mock_websocket.messages) == 1
        received = json.loads(mock_websocket.messages[0])
        assert received["type"] == "ticker"
        assert received["instrument_id"] == "BTC/USD"

    def test_unsubscribed_client_not_notified(
        self, market_manager_fixture
    ):
        """Client not subscribed to an instrument does not receive its messages."""
        engine = market_manager_fixture
        ws1 = _MockWebSocket()
        ws2 = _MockWebSocket()

        asyncio.run(engine.connect(ws1))
        asyncio.run(engine.connect(ws2))
        engine.subscribe(ws1, "BTC/USD")
        # ws2 is NOT subscribed to BTC/USD

        message = {"type": "ticker", "instrument_id": "BTC/USD", "data": {}}

        asyncio.run(
            market_manager_fixture.broadcast_to_instrument(
                "BTC/USD", message
            )
        )

        assert len(ws1.messages) == 1  # ws1 got the message
        assert len(ws2.messages) == 0  # ws2 did NOT get it

    def test_duplicate_subscription_not_double_counted(
        self, market_manager_fixture
    ):
        """Subscribing twice to same instrument sends message once."""
        engine = market_manager_fixture
        ws = _MockWebSocket()

        asyncio.run(engine.connect(ws))
        engine.subscribe(ws, "CRYPTO:BTC/USD:COINBASE")
        engine.subscribe(ws, "CRYPTO:BTC/USD:COINBASE")  # duplicate

        assert len(engine.connection_subscriptions[ws]) == 1
        assert len(engine.instrument_subscribers["CRYPTO:BTC/USD:COINBASE"]) == 1

    def test_disconnect_cleans_up_subscriptions(
        self, market_manager_fixture
    ):
        """Disconnect removes all subscriptions for that connection."""
        engine = market_manager_fixture
        ws1 = _MockWebSocket()
        ws2 = _MockWebSocket()

        asyncio.run(engine.connect(ws1))
        asyncio.run(engine.connect(ws2))
        engine.subscribe(ws1, "CRYPTO:BTC/USD:COINBASE")
        engine.subscribe(ws2, "CRYPTO:BTC/USD:COINBASE")
        engine.subscribe(ws1, "CRYPTO:ETH/USD:COINBASE")

        engine.disconnect(ws1)

        # ws1 unsubscribed from everything
        assert "CRYPTO:BTC/USD:COINBASE" not in engine.connection_subscriptions.get(
            ws1, set()
        )
        assert ws1 not in engine.instrument_subscribers.get(
            "CRYPTO:BTC/USD:COINBASE", set()
        )
        assert ws1 not in engine.instrument_subscribers.get(
            "CRYPTO:ETH/USD:COINBASE", set()
        )

        # ws2 still subscribed
        assert ws2 in engine.instrument_subscribers.get(
            "CRYPTO:BTC/USD:COINBASE", set()
        )
class TestDataQualityIntegration:
    """Test M4.5 data quality integration for Market Observatory."""

    def test_data_quality_endpoint(self):
        """Data quality summary returns provider health info."""
        client = TestClient(app)
        response = client.get("/data-quality-summary?instrument_id=BTC/USD&timeframe=1h")
        assert response.status_code == 200
        data = response.json()
        assert "overall_status" in data
        assert "provider" in data
        assert "provider_availability" in data
        assert "unresolved_gap_count" in data
        assert "invalid_candle_count" in data

    def test_provider_health_endpoint(self):
        """Provider health endpoint returns status without credentials."""
        client = TestClient(app)
        response = client.get("/provider-health")
        assert response.status_code == 200
        data = response.json()
        assert "overall_status" in data
        assert "provider_availability" in data
        # No credentials exposed
        assert "api_key" not in str(data).lower()
        assert "secret" not in str(data).lower()
        assert "private_key" not in str(data).lower()
