"""Instrument registry: the assets ATLAS is allowed to observe.

Each instrument records the provider that will serve it and the provider's
own symbol. ATLAS code always refers to the canonical ``id``; adapters deal
with the provider-specific ``source_symbol``.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import AtlasError


@dataclass(frozen=True)
class Instrument:
    id: str
    source: str
    source_symbol: str
    asset_class: str
    description: str = ""


INSTRUMENTS: tuple[Instrument, ...] = (
    # Forex (served by Frankfurter.app ECB reference rates)
    Instrument("EUR/USD", "frankfurter", "EUR/USD", "forex", "Euro / US dollar"),
    Instrument("GBP/USD", "frankfurter", "GBP/USD", "forex", "British pound / US dollar"),
    Instrument("USD/JPY", "frankfurter", "USD/JPY", "forex", "US dollar / Japanese yen"),
    Instrument("USD/CHF", "frankfurter", "USD/CHF", "forex", "US dollar / Swiss franc"),
    Instrument("AUD/USD", "frankfurter", "AUD/USD", "forex", "Australian dollar / US dollar"),
    Instrument("USD/CAD", "frankfurter", "USD/CAD", "forex", "US dollar / Canadian dollar"),
    Instrument("NZD/USD", "frankfurter", "NZD/USD", "forex", "New Zealand dollar / US dollar"),
    # Precious metals
    Instrument("XAU/USD", "yahoo", "GC=F", "metals", "Gold futures (spot XAU proxy)"),
    Instrument("XAG/USD", "yahoo", "SI=F", "metals", "Silver futures (spot XAG proxy)"),
    # Cryptocurrencies
    Instrument("BTC/USD", "coinbase", "BTC-USD", "crypto", "Bitcoin / US dollar"),
    Instrument("ETH/USD", "coinbase", "ETH-USD", "crypto", "Ether / US dollar"),
    Instrument("BTC/USDT", "kraken", "XBTUSD", "crypto", "Bitcoin / Tether"),
    # Stocks and ETFs
    Instrument("AAPL", "yahoo", "AAPL", "stocks", "Apple Inc."),
    Instrument("SPY", "yahoo", "SPY", "etf", "SPDR S&P 500 ETF"),
    Instrument("QQQ", "yahoo", "QQQ", "etf", "Invesco QQQ Trust"),
    # Commodities
    Instrument("WTI", "yahoo", "CL=F", "commodities", "WTI crude oil futures"),
    Instrument("NATGAS", "yahoo", "NG=F", "commodities", "Natural gas futures"),
    # Indices and futures
    Instrument("SPX", "yahoo", "^GSPC", "indices", "S&P 500 index"),
    Instrument("NDX", "yahoo", "^NDX", "indices", "Nasdaq-100 index"),
)

_BY_ID = {instrument.id.lower(): instrument for instrument in INSTRUMENTS}


def _compact(value: str) -> str:
    return value.lower().replace("/", "").replace("-", "").replace("^", "")


def resolve(identifier: str) -> Instrument:
    """Resolve a canonical id, source symbol or compact alias to an instrument."""
    key = identifier.strip()
    if not key:
        raise AtlasError("Instrument identifier must not be empty")

    direct = _BY_ID.get(key.lower())
    if direct is not None:
        return direct

    compact = _compact(key)
    for instrument in INSTRUMENTS:
        if compact in {_compact(instrument.id), _compact(instrument.source_symbol)}:
            return instrument

    known = ", ".join(instrument.id for instrument in INSTRUMENTS)
    raise AtlasError(f"Unknown instrument {identifier!r}. Known instruments: {known}")


def by_asset_class() -> dict[str, list[Instrument]]:
    grouped: dict[str, list[Instrument]] = {}
    for instrument in INSTRUMENTS:
        grouped.setdefault(instrument.asset_class, []).append(instrument)
    return grouped
