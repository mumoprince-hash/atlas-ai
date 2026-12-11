"""Timeframe registry for market data (extensible, canonical).

Candle identity is defined as: instrument_id + timeframe + open_time.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import AtlasError


@dataclass(frozen=True)
class Timeframe:
    code: str
    seconds: int
    label: str

    def __post_init__(self) -> None:
        if not self.code or not self.code.strip():
            raise ValueError("timeframe code must not be empty")
        if self.seconds <= 0:
            raise ValueError("timeframe seconds must be > 0")


_DEFAULTS: tuple[Timeframe, ...] = (
    Timeframe("1m", 60, "1 minute"),
    Timeframe("5m", 5 * 60, "5 minutes"),
    Timeframe("15m", 15 * 60, "15 minutes"),
    Timeframe("30m", 30 * 60, "30 minutes"),
    Timeframe("1h", 60 * 60, "1 hour"),
    Timeframe("4h", 4 * 60 * 60, "4 hours"),
    Timeframe("1d", 24 * 60 * 60, "1 day"),
    Timeframe("1w", 7 * 24 * 60 * 60, "1 week"),
)


class TimeframeRegistry:
    def __init__(self, initial: tuple[Timeframe, ...] = _DEFAULTS) -> None:
        self._items: dict[str, Timeframe] = {}
        for tf in initial:
            self.register(tf)

    def register(self, tf: Timeframe) -> None:
        existing = self._items.get(tf.code)
        if existing is not None and existing != tf:
            raise ValueError(f"timeframe {tf.code!r} already registered with different definition")
        self._items[tf.code] = tf

    def get(self, code: str) -> Timeframe:
        try:
            return self._items[code]
        except KeyError as exc:
            supported = ", ".join(sorted(self._items))
            raise AtlasError(f"Unknown timeframe {code!r}. Supported: {supported}") from exc

    def supports(self, code: str) -> bool:
        return code in self._items

    def list(self) -> tuple[Timeframe, ...]:
        return tuple(sorted(self._items.values(), key=lambda t: t.seconds))

    def seconds(self, code: str) -> int:
        return self.get(code).seconds


DEFAULT_TIMEFRAME_REGISTRY = TimeframeRegistry()


def candle_identity(instrument_id: str, timeframe: str, open_time: object) -> tuple[str, str, object]:
    """Canonical candle identity: instrument + timeframe + opening timestamp."""
    return (instrument_id, timeframe, open_time)
