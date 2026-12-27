"""Live-trading routing gate tests (Kraken scaffold, inert by default)."""

from __future__ import annotations

from atlas.broker.routing import decide_order_routing


def test_default_routes_to_paper(monkeypatch) -> None:
    monkeypatch.delenv("ATLAS_LIVE_ENABLED", raising=False)
    monkeypatch.delenv("ATLAS_LIVE_BROKER", raising=False)
    d = decide_order_routing()
    assert d.route == "paper"
    assert d.live_enabled is False


def test_live_enabled_but_broker_not_kraken_still_paper(monkeypatch) -> None:
    monkeypatch.setenv("ATLAS_LIVE_ENABLED", "1")
    monkeypatch.setenv("ATLAS_LIVE_BROKER", "coinbase")
    d = decide_order_routing()
    assert d.route == "paper"


def test_both_flags_set_routes_to_kraken(monkeypatch) -> None:
    monkeypatch.setenv("ATLAS_LIVE_ENABLED", "1")
    monkeypatch.setenv("ATLAS_LIVE_BROKER", "kraken")
    d = decide_order_routing()
    assert d.route == "kraken"
    assert d.live_enabled is True


def test_override_routes_to_kraken(monkeypatch) -> None:
    monkeypatch.delenv("ATLAS_LIVE_ENABLED", raising=False)
    d = decide_order_routing(live_broker_override="kraken")
    # override alone is not enough without the live flag
    assert d.route == "paper"
