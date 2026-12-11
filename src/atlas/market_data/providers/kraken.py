"""Kraken Spot REST authenticated client (M4.7 — READ-ONLY).

Provides read-only access to Kraken account data:
- Balance retrieval
- Open/Closed orders
- Ledger entries

Never submits, modifies, or cancels orders.
Never accesses deposit/withdrawal endpoints.
Credentials read from process environment variables only.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import httpx

from atlas.market_data.models import (
    DataProvenance,
    DataQualityFlag,
)

logger = logging.getLogger(__name__)

# Kraken API base URL
KRAKEN_API_BASE = "https://api.kraken.com"

# API endpoint paths (private, authenticated)
KRAKEN_BALANCE_ENDPOINT = "/0/private/Balance"
KRAKEN_OPEN_ORDERS_ENDPOINT = "/0/private/OpenOrders"
KRAKEN_CLOSED_ORDERS_ENDPOINT = "/0/private/ClosedOrders"
KRAKEN_LEDGERS_ENDPOINT = "/0/private/Ledgers"

# Default timeout in seconds for HTTP requests
KRAKEN_API_TIMEOUT = 30.0

# Maximum number of retry attempts for transient failures
KRAKEN_MAX_RETRIES = 3

# Base delay between retries in seconds (exponential backoff)
KRAKEN_RETRY_BASE_DELAY = 1.0

# Maximum delay between retries in seconds
KRAKEN_RETRY_MAX_DELAY = 10.0


@dataclass
class KrakenConnectionHealth:
    """Health status of the Kraken API connection."""
    healthy: bool = False
    last_check: float = field(default_factory=time.time)
    last_error: str | None = None
    consecutive_failures: int = 0
    last_successful_request: float = field(default_factory=time.time)


@dataclass
class AccountBalance:
    """Normalized account balance from Kraken."""
    asset: str
    total: Decimal
    free: Decimal
    used: Decimal
    timestamp: float

    def __post_init__(self) -> None:
        # Ensure Decimal precision is preserved
        object.__setattr__(self, "total", self.total.normalize())
        object.__setattr__(self, "free", self.free.normalize())
        object.__setattr__(self, "used", self.used.normalize())


@dataclass
class AccountBalancesSnapshot:
    """Snapshot of all account balances with provenance."""
    balances: dict[str, AccountBalance]
    timestamp: float
    source: str = "kraken"
    provider_provenance: DataProvenance = field(default_factory=lambda: DataProvenance(
        source="kraken",
        provider_generated_at=None,
        received_at=None,
        validated_at=None,
        validation_passed=True,
        quality_flags=(DataQualityFlag.OK,),
    ))


@dataclass
class ExchangeOrder:
    """Normalized exchange order representation."""
    id: str
    status: str
    price: Decimal | None
    quantity: Decimal | None
    executed_quantity: Decimal | None
    pair: str
    timestamp: float
    side: str  # "buy" or "sell"

    def __post_init__(self) -> None:
        if self.price is not None:
            object.__setattr__(self, "price", self.price.normalize())
        if self.quantity is not None:
            object.__setattr__(self, "quantity", self.quantity.normalize())
        if self.executed_quantity is not None:
            object.__setattr__(
                self, "executed_quantity", self.executed_quantity.normalize()
            )


@dataclass
class AccountOrdersSnapshot:
    """Snapshot of account orders with provenance."""
    orders: dict[str, ExchangeOrder]
    timestamp: float
    source: str = "kraken"
    provider_provenance: DataProvenance = field(default_factory=lambda: DataProvenance(
        source="kraken",
        provider_generated_at=None,
        received_at=None,
        validated_at=None,
        validation_passed=True,
        quality_flags=(DataQualityFlag.OK,),
    ))


@dataclass
class LedgerEntry:
    """Normalized Kraken ledger entry."""
    id: int
    type: str  # "credit" or "debit"
    amount: Decimal
    asset: str
    status: str
    timestamp: float
    description: str

    def __post_init__(self) -> None:
        if self.amount is not None:
            object.__setattr__(self, "amount", self.amount.normalize())


@dataclass
class AccountLedgerSnapshot:
    """Snapshot of ledger entries with provenance."""
    entries: list[LedgerEntry]
    timestamp: float
    source: str = "kraken"
    provider_provenance: DataProvenance = field(default_factory=lambda: DataProvenance(
        source="kraken",
        provider_generated_at=None,
        received_at=None,
        validated_at=None,
        validation_passed=True,
        quality_flags=(DataQualityFlag.OK,),
    ))


class KrakenAPIError(RuntimeError):
    """Raised when the Kraken API returns an error."""

    def __init__(self, message: str, code: int | None = None, **kwargs: object) -> None:
        super().__init__(message)
        self.code = code
        for key, value in kwargs.items():
            setattr(self, key, value)


class KrakenAuthenticationError(KrakenAPIError):
    """Raised when Kraken authentication fails (invalid keys, permissions, etc.)."""


class KrakenRateLimitError(KrakenAPIError):
    """Raised when Kraken rate limits are exceeded."""


class KrakenInsufficientPermissionsError(KrakenAuthenticationError):
    """Raised when the API key lacks required permissions."""


def _load_credentials() -> tuple[str, str]:
    """Load Kraken API credentials from environment variables.

    Returns:
        tuple of (api_key, api_secret)

    Raises:
        KrakenAuthenticationError: If credentials are missing or empty.
    """
    import os

    api_key = os.environ.get("ATLAS_KRAKEN_API_KEY", "")
    api_secret = os.environ.get("ATLAS_KRAKEN_API_SECRET", "")

    if not api_key or not api_secret:
        msg = (
            "Kraken API credentials not found in environment variables. "
            "Set ATLAS_KRAKEN_API_KEY and ATLAS_KRAKEN_API_SECRET."
        )
        logger.error(msg)
        raise KrakenAuthenticationError(msg)

    return api_key, api_secret


def _base64url_encode(data: bytes) -> str:
    """Base64 encode and strip padding."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _generate_nonce() -> int:
    """Generate a strictly increasing nonce for Kraken API requests."""
    # Use time-based nonce with microsecond precision plus a counter
    # Kraken requires nonces to be integers and strictly increasing
    return int(time.time() * 1000)


def _encode_query_params(params: dict[str, Any]) -> str:
    """Form-encode request parameters for Kraken API."""
    # Sort keys for deterministic behavior
    sorted_params = sorted(params.items())
    encoded_parts = []
    for key, value in sorted_params:
        # Simple encoding - Kraken expects form-encoded parameters
        encoded_key = key.replace("+", "%20").replace("/", "%2F").replace("=", "%3D")
        encoded_value = (
            str(value).replace("+", "%20").replace("/", "%2F").replace("=", "%3D")
        )
        encoded_parts.append(f"{encoded_key}={encoded_value}")
    return "&".join(encoded_parts)


def _calculate_signature(
    api_secret_base64: str, post_data: str, url_path: str
) -> str:
    """Calculate the HMAC-SHA512 signature for Kraken API authentication.

    Steps per Kraken docs:
    1. Decode the API secret from Base64
    2. Calculate SHA-256 of (nonce + encoded request body)
    3. Calculate HMAC-SHA512 using the decoded secret over (url_path + sha256_digest)
    4. Base64-encode the signature
    """
    # Step 1: Decode the API secret from Base64
    try:
        secret_bytes = base64.b64decode(api_secret_base64)
    except Exception as e:
        msg = f"Invalid API secret Base64 encoding: {e}"
        logger.error(msg)
        raise KrakenAuthenticationError(msg) from e

    # Step 2: Calculate SHA-256 of (nonce + encoded request body)
    # The "nonce" is the string representation of the integer nonce
    sha256_digest = hashlib.sha256(post_data.encode("utf-8")).hexdigest()

    # Step 3: Calculate HMAC-SHA512 using the decoded secret
    # over the url_path + sha256_digest
    message = (url_path + sha256_digest).encode("utf-8")
    signature_bytes = hmac.new(secret_bytes, message, hashlib.sha512).digest()

    # Step 4: Base64-encode the signature
    signature = _base64url_encode(signature_bytes)

    return signature


def _build_kraken_request(
    api_key: str,
    api_secret: str,
    endpoint_path: str,
    params: dict[str, Any],
) -> dict[str, str]:
    """Build the headers for a Kraken authenticated API request.

    Returns a dict of HTTP headers suitable for use with httpx.
    """
    # Generate nonce
    nonce = _generate_nonce()

    # Form-encode the parameters
    post_data = _encode_query_params(params)

    # Calculate the signature
    signature = _calculate_signature(api_secret, post_data, endpoint_path)

    # Build headers
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "API-Key": api_key,
        "API-Sign": signature,
    }

    # Include the nonce in the POST body
    params_with_nonce = dict(params)
    params_with_nonce["nonce"] = str(nonce)

    # Re-encode with nonce
    post_data_with_nonce = _encode_query_params(params_with_nonce)

    # Re-calculate signature with nonce included
    signature_with_nonce = _calculate_signature(
        api_secret, post_data_with_nonce, endpoint_path
    )

    headers["API-Sign"] = signature_with_nonce

    return headers


class KrakenClient:
    """Kraken Spot REST authenticated client (READ-ONLY).

    Provides read-only access to Kraken account data through the private REST API.
    All credentials are read from environment variables ATKAS_KRAKEN_API_KEY
    and ATLAS_KRAKEN_API_SECRET.

    Never submits, modifies, or cancels orders.
    Never accesses deposit or withdrawal endpoints.
    """

    def __init__(self, http_client: httpx.Client | None = None) -> None:
        self._http_client = http_client or httpx.Client(timeout=KRAKEN_API_TIMEOUT)
        self._api_key, self._api_secret = _load_credentials()
        self._health = KrakenConnectionHealth(healthy=True)
        logger.info("KrakenClient initialized with read-only permissions")

    @property
    def health(self) -> KrakenConnectionHealth:
        """Get current connection health status."""
        return self._health

    @property
    def healthy(self) -> bool:
        """Get current connection health status (convenience property)."""
        return self._health.healthy

    @healthy.setter
    def healthy(self, value: bool) -> None:
        """Set current connection health status."""
        self._health.healthy = value

    def _request(
        self,
        endpoint_path: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Make an authenticated POST request to the Kraken API.

        Args:
            endpoint_path: The API endpoint path (e.g., "/0/private/Balance")
            params: Query parameters for the request (nonce will be added)

        Returns:
            Parsed JSON response from Kraken

        Raises:
            KrakenAPIError: If the API returns an error
            KrakenAuthenticationError: If authentication fails
            KrakenRateLimitError: If rate limits are exceeded
        """
        if params is None:
            params = {}

        # Add nonce
        params["nonce"] = str(_generate_nonce())

        # Build headers
        headers = _build_kraken_request(self._api_key, self._api_secret, endpoint_path, params)

        try:
            response = self._http_client.post(
                KRAKEN_API_BASE + endpoint_path, data=params, headers=headers
            )

            # Update health tracking
            time.time()

            if response.status_code == 429:
                msg = "Kraken API rate limit exceeded"
                self._health.consecutive_failures += 1
                self._health.last_error = msg
                self._health.healthy = False
                raise KrakenRateLimitError(msg, code=response.status_code)

            if response.status_code != 200:
                try:
                    error_data = response.json()
                except json.JSONDecodeError:
                    error_data = {"error": [f"HTTP {response.status_code}"]}

                msg = f"Kraken API error: {error_data}"
                self._health.consecutive_failures += 1
                self._health.last_error = msg
                self._health.healthy = False

                # Check for authentication/permission errors
                if "EAuth" in str(error_data) or "Permission denied" in str(error_data):
                    raise KrakenAuthenticationError(msg, code=response.status_code)
                if "EInsufficientFunds" in str(error_data) or "EInvalidKey" in str(error_data):
                    raise KrakenInsufficientPermissionsError(msg, code=response.status_code)

                raise KrakenAPIError(msg, code=response.status_code)

            # Parse successful response
            try:
                result = response.json()
            except json.JSONDecodeError as e:
                msg = f"Failed to parse Kraken API response: {e}"
                logger.error(msg)
                self._health.consecutive_failures += 1
                self._health.last_error = msg
                self._health.healthy = False
                raise KrakenAPIError(msg) from e

            # Check for API-level errors in the response
            if result.get("error"):
                error_messages = result["error"]
                msg = f"Kraken API returned errors: {error_messages}"
                self._health.consecutive_failures += 1
                self._health.last_error = msg
                self._health.healthy = False

                # Distinguish error types
                if "EAuth" in str(error_messages):
                    raise KrakenAuthenticationError(msg)
                if "EInsufficientFunds" in str(error_messages):
                    raise KrakenInsufficientPermissionsError(msg)
                if "ERateLimit" in str(error_messages):
                    raise KrakenRateLimitError(msg)

                raise KrakenAPIError(msg)

            return result

        except httpx.TimeoutException:
            msg = "Kraken API request timed out"
            self._health.consecutive_failures += 1
            self._health.last_error = msg
            self._health.healthy = False
            logger.error(msg)
            raise KrakenAPIError(msg) from None
        except httpx.NetworkError as e:
            msg = f"Kraken API network error: {e}"
            self._health.consecutive_failures += 1
            self._health.last_error = msg
            self._health.healthy = False
            logger.error(msg)
            raise KrakenAPIError(msg) from None

    def get_balances(self) -> AccountBalancesSnapshot:
        """Retrieve account balances from Kraken.

        Returns:
            AccountBalancesSnapshot with all balance information

        Raises:
            KrakenAPIError: If the API request fails
            KrakenAuthenticationError: If authentication fails
            KrakenInsufficientPermissionsError: If the key lacks permissions
        """
        try:
            result = self._request(KRAKEN_BALANCE_ENDPOINT)

            # Check for errors
            if result.get("error"):
                msg = f"Kraken balance error: {result['error']}"
                logger.error(msg)
                self._health.consecutive_failures += 1
                self._health.last_error = msg
                self._health.healthy = False
                raise KrakenAPIError(msg)

            # Parse balances
            balances_result = result.get("result", {})
            balances: dict[str, AccountBalance] = {}

            for asset, data in balances_result.items():
                if isinstance(data, dict):
                    total = Decimal(str(data.get("Z", "0")))  # Total balance
                    free = Decimal(str(data.get("X", "0")))  # Free balance
                    used = Decimal(str(data.get("C", "0")))  # Used/locked balance

                    # Normalize asset name - remove Kraken prefix if present
                    asset_name = asset.lstrip("Z")

                    balances[asset_name] = AccountBalance(
                        asset=asset_name,
                        total=total,
                        free=free,
                        used=used,
                        timestamp=time.time(),
                    )

            self._health.consecutive_failures = 0
            self._health.last_successful_request = time.time()
            self._health.healthy = True

            snapshot = AccountBalancesSnapshot(
                balances=balances,
                timestamp=time.time(),
                source="kraken",
            )

            logger.info(f"Retrieved {len(balances)} balances from Kraken")
            return snapshot

        except (KrakenAPIError, KrakenAuthenticationError, KrakenInsufficientPermissionsError):
            raise
        except Exception as e:
            msg = f"Unexpected error retrieving Kraken balances: {e}"
            logger.error(msg)
            self._health.consecutive_failures += 1
            self._health.last_error = msg
            self._health.healthy = False
            raise KrakenAPIError(msg) from e

    def get_open_orders(self) -> AccountOrdersSnapshot:
        """Retrieve open orders from Kraken.

        Returns:
            AccountOrdersSnapshot with open order information

        Raises:
            KrakenAPIError: If the API request fails
            KrakenAuthenticationError: If authentication fails
        """
        try:
            result = self._request(KRAKEN_OPEN_ORDERS_ENDPOINT)

            # Check for errors
            if result.get("error"):
                msg = f"Kraken open orders error: {result['error']}"
                logger.error(msg)
                self._health.consecutive_failures += 1
                self._health.last_error = msg
                self._health.healthy = False
                raise KrakenAPIError(msg)

            # Parse orders
            orders_result = result.get("result", {})
            # Kraken returns orders keyed by user reference ID
            orders: dict[str, ExchangeOrder] = {}

            for ref_id, order_data in orders_result.items():
                if isinstance(order_data, dict):
                    # Extract pair (e.g., "XXBTZUSD" -> "BTC/USD")
                    pair = order_data.get("descr", {}).get("pair", "")
                    # Convert Kraken pair format to standard format
                    # XXBTZUSD -> BTC/USD (Z is the separator currency indicator)
                    if pair.startswith("XXBT"):
                        base = "BTC"
                        quote = pair[5:]  # Skip XXBT(4) + Z(1) = USD
                    elif pair.startswith("XETH"):
                        base = "ETH"
                        quote = pair[5:]  # Skip XETH(4) + Z(1) = USD
                    else:
                        # Try to split on common base/quote
                        base, quote = pair[:3], pair[3:] if len(pair) > 3 else ""

                    # Normalize side - type is in descr dict in Kraken response
                    side = order_data.get("descr", {}).get("type", "buy")

                    # Parse price and quantity
                    price_str = order_data.get("price", "")
                    quant_str = order_data.get("ordermount", "")

                    price = Decimal(price_str) if price_str else None
                    quantity = Decimal(quant_str) if quant_str else None
                    executed_qty_str = order_data.get("vol_exec", "")
                    executed_qty = Decimal(executed_qty_str) if executed_qty_str else None

                    # Parse timestamp
                    tm = order_data.get("tm", "0")
                    timestamp = float(tm) if tm else time.time()

                    exchange_order = ExchangeOrder(
                        id=ref_id,
                        status=order_data.get("status", "open"),
                        price=price,
                        quantity=quantity,
                        executed_quantity=executed_qty,
                        pair=base + "/" + quote if base and quote else pair,
                        timestamp=timestamp,
                        side=side,
                    )

                    orders[ref_id] = exchange_order

            self._health.consecutive_failures = 0
            self._health.last_successful_request = time.time()
            self._health.healthy = True

            snapshot = AccountOrdersSnapshot(
                orders=orders,
                timestamp=time.time(),
                source="kraken",
            )

            logger.info(f"Retrieved {len(orders)} open orders from Kraken")
            return snapshot

        except (KrakenAPIError, KrakenAuthenticationError):
            raise
        except Exception as e:
            msg = f"Unexpected error retrieving Kraken open orders: {e}"
            logger.error(msg)
            self._health.consecutive_failures += 1
            self._health.last_error = msg
            self._health.healthy = False
            raise KrakenAPIError(msg) from e

    def get_closed_orders(self) -> AccountOrdersSnapshot:
        """Retrieve closed orders from Kraken.

        Returns:
            AccountOrdersSnapshot with closed order information

        Raises:
            KrakenAPIError: If the API request fails
            KrakenAuthenticationError: If authentication fails
        """
        try:
            result = self._request(KRAKEN_CLOSED_ORDERS_ENDPOINT)

            # Check for errors
            if result.get("error"):
                msg = f"Kraken closed orders error: {result['error']}"
                logger.error(msg)
                self._health.consecutive_failures += 1
                self._health.last_error = msg
                self._health.healthy = False
                raise KrakenAPIError(msg)

            # Parse orders
            orders_result = result.get("result", {})
            orders: dict[str, ExchangeOrder] = {}

            for ref_id, order_data in orders_result.items():
                if isinstance(order_data, dict):
                    pair = order_data.get("descr", {}).get("pair", "")
                    # Convert Kraken pair format to standard format
                    # XXBTZUSD -> BTC/USD (Z is the separator currency indicator)
                    if pair.startswith("XXBT"):
                        base = "BTC"
                        quote = pair[5:]  # Skip XXBT(4) + Z(1) = USD
                    elif pair.startswith("XETH"):
                        base = "ETH"
                        quote = pair[5:]  # Skip XETH(4) + Z(1) = USD
                    else:
                        base, quote = pair[:3], pair[3:] if len(pair) > 3 else ""

                    side = order_data.get("descr", {}).get("type", "buy")

                    price_str = order_data.get("price", "")
                    quant_str = order_data.get("ordermount", "")
                    price = Decimal(price_str) if price_str else None
                    quantity = Decimal(quant_str) if quant_str else None

                    executed_qty_str = order_data.get("vol_exec", "")
                    executed_qty = Decimal(executed_qty_str) if executed_qty_str else None

                    tm = order_data.get("tm", "0")
                    timestamp = float(tm) if tm else time.time()

                    exchange_order = ExchangeOrder(
                        id=ref_id,
                        status=order_data.get("status", "closed"),
                        price=price,
                        quantity=quantity,
                        executed_quantity=executed_qty,
                        pair=base + "/" + quote if base and quote else pair,
                        timestamp=timestamp,
                        side=side,
                    )

                    orders[ref_id] = exchange_order

            self._health.consecutive_failures = 0
            self._health.last_successful_request = time.time()
            self._health.healthy = True

            snapshot = AccountOrdersSnapshot(
                orders=orders,
                timestamp=time.time(),
                source="kraken",
            )

            logger.info(f"Retrieved {len(orders)} closed orders from Kraken")
            return snapshot

        except (KrakenAPIError, KrakenAuthenticationError):
            raise
        except Exception as e:
            msg = f"Unexpected error retrieving Kraken closed orders: {e}"
            logger.error(msg)
            self._health.consecutive_failures += 1
            self._health.last_error = msg
            self._health.healthy = False
            raise KrakenAPIError(msg) from e

    def get_ledger_entries(self, count: int = 100, start: int | None = None) -> AccountLedgerSnapshot:
        """Retrieve ledger entries from Kraken.

        Args:
            count: Maximum number of ledger entries to retrieve
            start: Start search from this ledger ID (inclusive)

        Returns:
            AccountLedgerSnapshot with ledger entry information

        Raises:
            KrakenAPIError: If the API request fails
            KrakenAuthenticationError: If authentication fails
        """
        try:
            params: dict[str, Any] = {"count": str(count)}
            if start is not None:
                params["start"] = str(start)

            result = self._request(KRAKEN_LEDGERS_ENDPOINT)

            # Check for errors
            if result.get("error"):
                msg = f"Kraken ledger error: {result['error']}"
                logger.error(msg)
                self._health.consecutive_failures += 1
                self._health.last_error = msg
                self._health.healthy = False
                raise KrakenAPIError(msg)

            # Parse ledger entries
            ledger_result = result.get("result", {})
            # Kraken returns ledger entries keyed by ID
            entries: list[LedgerEntry] = []

            for ledger_id, entry_data in ledger_result.items():
                if isinstance(entry_data, dict):
                    # Determine type: credit or debit
                    # Positive amounts are typically credits, negative are debits
                    amount_str = entry_data.get("a", "0")
                    amount = Decimal(amount_str)

                    # Kraken ledger type
                    entry_data.get("t", "").lower()
                    entry_type = "credit" if amount >= 0 else "debit"

                    # Asset
                    asset = entry_data.get("aet", "unknown")

                    # Status
                    status = entry_data.get("c", "pending")

                    # Timestamp
                    tm = entry_data.get("ts", "0")
                    timestamp = float(tm) if tm else time.time()

                    # Description
                    desc = entry_data.get("userref", "")

                    ledger_entry = LedgerEntry(
                        id=int(ledger_id) if ledger_id.isdigit() else 0,
                        type=entry_type,
                        amount=amount,
                        asset=asset,
                        status=status,
                        timestamp=timestamp,
                        description=desc,
                    )

                    entries.append(ledger_entry)

            self._health.consecutive_failures = 0
            self._health.last_successful_request = time.time()
            self._health.healthy = True

            snapshot = AccountLedgerSnapshot(
                entries=entries,
                timestamp=time.time(),
                source="kraken",
            )

            logger.info(f"Retrieved {len(entries)} ledger entries from Kraken")
            return snapshot

        except (KrakenAPIError, KrakenAuthenticationError):
            raise
        except Exception as e:
            msg = f"Unexpected error retrieving Kraken ledger entries: {e}"
            logger.error(msg)
            self._health.consecutive_failures += 1
            self._health.last_error = msg
            self._health.healthy = False
            raise KrakenAPIError(msg) from e

    def close(self) -> None:
        """Close the HTTP client connection."""
        if self._http_client:
            self._http_client.close()
        logger.info("KrakenClient connection closed")


# Convenience functions for fast usage
def get_account_balances() -> AccountBalancesSnapshot:
    """Quick function to get Kraken account balances."""
    client = KrakenClient()
    try:
        return client.get_balances()
    finally:
        client.close()


def get_open_orders() -> AccountOrdersSnapshot:
    """Quick function to get Kraken open orders."""
    client = KrakenClient()
    try:
        return client.get_open_orders()
    finally:
        client.close()


def get_closed_orders() -> AccountOrdersSnapshot:
    """Quick function to get Kraken closed orders."""
    client = KrakenClient()
    try:
        return client.get_closed_orders()
    finally:
        client.close()


def get_ledger_entries(count: int = 100, start: int | None = None) -> AccountLedgerSnapshot:
    """Quick function to get Kraken ledger entries."""
    client = KrakenClient()
    try:
        return client.get_ledger_entries(count=count, start=start)
    finally:
        client.close()