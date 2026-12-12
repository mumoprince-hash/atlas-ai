"""End-to-end market-data ingestion service.

fetch -> normalize -> validate -> persist

This is the single entry point intelligence engines should use to obtain
market observations. It never places orders.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from ..errors import AtlasError
from ..markets.base import MarketAdapter
from ..markets.registry import Instrument, resolve
from ..models import Candle
from .storage import CandleStore
from .validate import QualityReport, assess


@dataclass(frozen=True)
class IngestionResult:
    instrument: Instrument
    timeframe: str
    candles: tuple[Candle, ...]
    report: QualityReport | None
    stored_path: Path | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.report is not None and self.report.usable


class MarketDataService:
    def __init__(
        self,
        adapters: dict[str, MarketAdapter],
        store: CandleStore | None = None,
    ) -> None:
        self.adapters = dict(adapters)
        self.store = store or CandleStore()

    def fetch(
        self,
        identifier: str,
        *,
        timeframe: str = "1d",
        bars: int = 200,
        persist: bool = True,
    ) -> IngestionResult:
        instrument = resolve(identifier)
        adapter = self.adapters.get(instrument.source)
        if adapter is None:
            raise AtlasError(
                f"No adapter registered for provider {instrument.source!r} "
                f"(instrument {instrument.id})"
            )

        raw = adapter.fetch(instrument.source_symbol, timeframe, bars)
        stamped = []
        for candle in raw:
            # Providers return market_data.models.Candle (instrument_id,
            # open_time, Decimal values); test adapters return atlas.models.Candle
            # (symbol, timestamp, floats). Normalize both to atlas.models.Candle
            # so the orchestrator's validation and downstream consumers see one
            # consistent shape.
            if hasattr(candle, "open_time") and not hasattr(candle, "timestamp"):
                stamped.append(
                    Candle(
                        symbol=instrument.id,
                        timeframe=candle.timeframe,
                        timestamp=candle.open_time,
                        open=float(candle.open),
                        high=float(candle.high),
                        low=float(candle.low),
                        close=float(candle.close),
                        volume=float(candle.volume),
                        source=instrument.source,
                        asset_class=str(instrument.asset_class),
                    )
                )
            else:
                stamped.append(
                    replace(candle, symbol=instrument.id, asset_class=instrument.asset_class)  # type: ignore[arg-type]
                )
        cleaned, report = assess(stamped, timeframe)

        stored_path: Path | None = None
        if persist and cleaned:
            stored_path, _, _ = self.store.append(cleaned, instrument.asset_class)

        return IngestionResult(
            instrument=instrument,
            timeframe=timeframe,
            candles=tuple(cleaned),
            report=report,
            stored_path=stored_path,
        )

    def monitor(
        self,
        identifiers: list[str],
        *,
        timeframe: str = "1d",
        bars: int = 60,
        persist: bool = True,
    ) -> list[IngestionResult]:
        results: list[IngestionResult] = []
        for identifier in identifiers:
            try:
                results.append(
                    self.fetch(
                        identifier,
                        timeframe=timeframe,
                        bars=bars,
                        persist=persist,
                    )
                )
            except (AtlasError, ValueError, OSError) as exc:
                instrument = _safe_resolve(identifier)
                results.append(
                    IngestionResult(
                        instrument=instrument,
                        timeframe=timeframe,
                        candles=(),
                        report=None,
                        error=str(exc),
                    )
                )
        return results


def _safe_resolve(identifier: str) -> Instrument:
    try:
        return resolve(identifier)
    except AtlasError:
        return Instrument(identifier, "unknown", identifier, "unknown")
