"""Local CSV time-series store for normalized candles.

Deliberately simple and dependency-free for the starter: one CSV per
instrument/timeframe, merged and de-duplicated on every append. This is
enough to build and validate intelligence engines before a real time-series
database is introduced.
"""

from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path

from ..models import Candle

CSV_FIELDS = (
    "symbol",
    "timeframe",
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "source",
    "asset_class",
)


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    return cleaned or "symbol"


class CandleStore:
    def __init__(self, root: str | Path = "data") -> None:
        self.root = Path(root)

    def path_for(
        self, symbol: str, timeframe: str, asset_class: str = "unknown"
    ) -> Path:
        return (
            self.root
            / "processed"
            / safe_name(asset_class)
            / f"{safe_name(symbol)}_{safe_name(timeframe)}.csv"
        )

    def append(
        self, candles: list[Candle], asset_class: str = "unknown"
    ) -> tuple[Path, int, int]:
        """Merge candles into storage.

        Returns ``(path, added, total)`` where ``added`` counts timestamps that
        were not already stored. Incoming rows win on timestamp collisions.
        """
        if not candles:
            raise ValueError("Cannot store an empty candle batch")
        symbol = candles[0].symbol
        timeframe = candles[0].timeframe
        path = self.path_for(symbol, timeframe, asset_class)

        existing = self._read_path(path)
        before = len(existing)
        merged: dict[datetime, Candle] = {c.timestamp: c for c in existing}
        for candle in candles:
            merged[candle.timestamp] = candle
        ordered = [merged[stamp] for stamp in sorted(merged)]

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for candle in ordered:
                writer.writerow(
                    {
                        "symbol": candle.symbol,
                        "timeframe": candle.timeframe,
                        "timestamp": candle.timestamp.isoformat(),
                        "open": repr(candle.open),
                        "high": repr(candle.high),
                        "low": repr(candle.low),
                        "close": repr(candle.close),
                        "volume": repr(candle.volume),
                        "source": candle.source,
                        "asset_class": candle.asset_class,
                    }
                )

        return path, max(0, len(ordered) - before), len(ordered)

    def read(
        self, symbol: str, timeframe: str, asset_class: str = "unknown"
    ) -> list[Candle]:
        return self._read_path(self.path_for(symbol, timeframe, asset_class))

    @staticmethod
    def _read_path(path: Path) -> list[Candle]:
        if not path.exists():
            return []
        candles: list[Candle] = []
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    candle = Candle(
                        symbol=row.get("symbol") or "unknown",
                        timeframe=row.get("timeframe") or "unknown",
                        timestamp=datetime.fromisoformat(row["timestamp"]),
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row["volume"]),
                        source=row.get("source") or "unknown",
                        asset_class=row.get("asset_class") or "unknown",
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                candles.append(candle)
        candles.sort(key=lambda candle: candle.timestamp)
        return candles
