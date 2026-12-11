import pytest

from atlas.errors import AtlasError
from atlas.markets import default_adapters
from atlas.markets.registry import INSTRUMENTS, by_asset_class, resolve


def test_resolve_canonical_id():
    assert resolve("EUR/USD").source_symbol == "EURUSD=X"
    assert resolve("BTC/USD").source_symbol == "BTC-USD"


def test_resolve_is_case_insensitive_and_accepts_aliases():
    assert resolve("eur/usd").id == "EUR/USD"
    assert resolve("BTC-USD").id == "BTC/USD"
    assert resolve("xbtusd").id == "BTC/USDT"
    assert resolve("^GSPC").id == "SPX"


def test_unknown_instrument_raises():
    with pytest.raises(AtlasError):
        resolve("DOGE/XYZ")


def test_all_registry_sources_have_adapters():
    adapters = default_adapters()
    assert {instrument.source for instrument in INSTRUMENTS} <= set(adapters)


def test_registry_ids_are_unique_and_cover_asset_classes():
    ids = [instrument.id for instrument in INSTRUMENTS]
    assert len(ids) == len(set(ids))
    assert {
        "forex",
        "metals",
        "crypto",
        "stocks",
        "etf",
        "commodities",
        "indices",
    } <= set(by_asset_class())
