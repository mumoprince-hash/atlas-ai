"""Broker reconciliation (Task 19, AC-15).

Reconciliation surfaces discrepancies (with both sides' values) and never
silently overwrites ATLAS records with broker state.
"""
from __future__ import annotations

from atlas.broker import reconcile_positions
from atlas.broker.models import BrokerPosition


def test_reconcile_matched_is_ok():
    atlas = [BrokerPosition("BTC", 0.5, entry_price=50000.0)]
    broker = [BrokerPosition("BTC", 0.5, entry_price=50000.0)]
    report = reconcile_positions(atlas, broker)
    assert report.ok is True
    assert report.matched == ["BTC"]
    assert report.discrepancies == []


def test_reconcile_quantity_mismatch_surfaces_both_values():
    atlas = [BrokerPosition("BTC", 0.5, entry_price=50000.0)]
    broker = [BrokerPosition("BTC", 0.6, entry_price=50000.0)]
    report = reconcile_positions(atlas, broker)
    assert report.ok is False
    quantity_disc = next(d for d in report.discrepancies if d.field == "quantity")
    assert quantity_disc.symbol == "BTC"
    assert quantity_disc.atlas_value == 0.5
    assert quantity_disc.broker_value == 0.6


def test_reconcile_entry_price_mismatch():
    atlas = [BrokerPosition("BTC", 0.5, entry_price=50000.0)]
    broker = [BrokerPosition("BTC", 0.5, entry_price=51000.0)]
    report = reconcile_positions(atlas, broker)
    assert report.ok is False
    assert any(d.field == "entry_price" for d in report.discrepancies)


def test_reconcile_atlas_only_position_is_reported():
    atlas = [BrokerPosition("ETH", 1.0)]
    broker: list[BrokerPosition] = []
    report = reconcile_positions(atlas, broker)
    assert report.ok is False
    assert "ETH" in report.atlas_only
    assert any(d.symbol == "ETH" and d.broker_value == "absent" for d in report.discrepancies)


def test_reconcile_broker_only_position_is_reported():
    atlas: list[BrokerPosition] = []
    broker = [BrokerPosition("SOL", 10.0)]
    report = reconcile_positions(atlas, broker)
    assert report.ok is False
    assert "SOL" in report.broker_only
    assert any(d.symbol == "SOL" and d.atlas_value == "absent" for d in report.discrepancies)


def test_reconcile_keys_are_case_insensitive():
    atlas = [BrokerPosition("btc", 0.5)]
    broker = [BrokerPosition("BTC", 0.5)]
    assert reconcile_positions(atlas, broker).ok is True


def test_reconcile_report_carries_counts():
    atlas = [BrokerPosition("BTC", 0.5)]
    broker = [BrokerPosition("BTC", 0.5)]
    report = reconcile_positions(atlas, broker)
    assert report.details["atlas_count"] == 1
    assert report.details["broker_count"] == 1
    assert report.details["common_count"] == 1
