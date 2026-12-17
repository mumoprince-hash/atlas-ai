"""Broker reconciliation (Task 19 / AC-15).

Compares ATLAS-side records against broker-side records and **surfaces**
discrepancies rather than silently overwriting anything. Each discrepancy
carries both sides' values so an operator can resolve it deliberately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from .models import BrokerPosition


@dataclass(frozen=True)
class Discrepancy:
    symbol: str
    field: str
    atlas_value: object
    broker_value: object
    message: str


@dataclass(frozen=True)
class ReconciliationReport:
    ok: bool
    checked_at: str
    matched: list[str]
    discrepancies: list[Discrepancy]
    atlas_only: list[str]
    broker_only: list[str]
    details: dict = field(default_factory=dict)


def _key(p: BrokerPosition) -> str:
    return str(p.symbol).upper()


def reconcile_positions(
    atlas_positions: list[BrokerPosition],
    broker_positions: list[BrokerPosition],
    *,
    quantity_tolerance: float = 1e-9,
) -> ReconciliationReport:
    """Reconcile two position sets by symbol; report mismatches, never overwrite."""
    atlas_map = {_key(p): p for p in atlas_positions}
    broker_map = {_key(p): p for p in broker_positions}

    matched: list[str] = []
    discrepancies: list[Discrepancy] = []

    common = set(atlas_map) & set(broker_map)
    for key in sorted(common):
        ap = atlas_map[key]
        bp = broker_map[key]
        had_issue = False
        if abs(ap.quantity - bp.quantity) > quantity_tolerance:
            discrepancies.append(
                Discrepancy(
                    symbol=key,
                    field="quantity",
                    atlas_value=ap.quantity,
                    broker_value=bp.quantity,
                    message=f"quantity mismatch: atlas={ap.quantity} broker={bp.quantity}",
                )
            )
            had_issue = True
        ap_entry, bp_entry = ap.entry_price, bp.entry_price
        if (ap_entry is None) != (bp_entry is None) or (
            ap_entry is not None
            and bp_entry is not None
            and abs(ap_entry - bp_entry) > quantity_tolerance
        ):
            discrepancies.append(
                Discrepancy(
                    symbol=key,
                    field="entry_price",
                    atlas_value=ap_entry,
                    broker_value=bp_entry,
                    message=f"entry_price mismatch: atlas={ap_entry} broker={bp_entry}",
                )
            )
            had_issue = True
        if not had_issue:
            matched.append(key)

    atlas_only = sorted(set(atlas_map) - set(broker_map))
    broker_only = sorted(set(broker_map) - set(atlas_map))
    for sym in atlas_only:
        discrepancies.append(
            Discrepancy(
                symbol=sym,
                field="position",
                atlas_value="present",
                broker_value="absent",
                message="position present in ATLAS but absent at broker",
            )
        )
    for sym in broker_only:
        discrepancies.append(
            Discrepancy(
                symbol=sym,
                field="position",
                atlas_value="absent",
                broker_value="present",
                message="position present at broker but absent in ATLAS",
            )
        )

    return ReconciliationReport(
        ok=len(discrepancies) == 0,
        checked_at=datetime.now(UTC).isoformat(),
        matched=matched,
        discrepancies=discrepancies,
        atlas_only=atlas_only,
        broker_only=broker_only,
        details={
            "atlas_count": len(atlas_map),
            "broker_count": len(broker_map),
            "common_count": len(common),
        },
    )
