"""Strategy interface for ATLAS walk-forward research.

All strategy implementations must adhere to this interface.  Strategies
produce structured :class:`~atlas.intelligence.base.Prediction` objects only —
they never place orders or interact with the broker.

The ``decide`` method receives a *strictly chronological* slice of candles
that are guaranteed to be available at the decision timestamp (no look-ahead).
"""

from __future__ import annotations

from atlas.intelligence.base import Prediction

from ..models import Candle


def _check_prediction(result) -> None:
    """Validate that a strategy returns a valid Prediction or None."""
    if result is not None and not isinstance(result, Prediction):
        raise TypeError(
            f"strategy decide() must return Prediction | None, got {type(result)}"
        )


# ---------------------------------------------------------------------------
# Common interface
# ---------------------------------------------------------------------------

class StrategyInterface:
    """Mixin that defines the ``decide`` contract for all ATLAS strategies.

    Consumers (walk-forward validator, backtester, CLI) should treat any
    strategy object as a callable ``decide(candles) -> Prediction | None``.
    """

    def decide(self, candles: list[Candle]) -> Prediction | None:
        """Return a :class:`~atlas.intelligence.base.Prediction` based on
        the given candle slice, or ``None`` if insufficient data or no
        actionable signal.

        The candle list is guaranteed to be:
        - In ascending chronological order
        - Complete up to the last element (no future information)
        - Free of look-ahead (only bars ``<=`` the decision bar are used)

        Strategies should return ``None`` rather than an ill-defined prediction
        when they cannot form a opinion.
        """
        raise NotImplementedError("subclasses must implement decide")


# ---------------------------------------------------------------------------
# Helper: safe prediction return
# ---------------------------------------------------------------------------

def safe_prediction(
    *,
    symbol: str,
    timeframe: str,
    direction: int,
    probability: float,
    confidence: float,
    rationale: str,
    engine: str = "strategy",
    horizon_bars: int = 1,
    regime: str = "unknown",
    diagnostics: dict[str, float] | None = None,
) -> Prediction:
    """Return a validated :class:`~atlas.intelligence.base.Prediction`.

    Convenience factory that ensures post-condition constraints are met.
    """
    from ..intelligence.base import Prediction as _Prediction
    from ..intelligence.base import utc_now

    p = _Prediction(
        symbol=symbol,
        timeframe=timeframe,
        engine=engine,
        direction=direction,
        probability=probability,
        confidence=confidence,
        horizon_bars=horizon_bars,
        rationale=rationale,
        as_of=utc_now(),
        regime=regime,
        diagnostics=diagnostics or {},
    )
    return p


# ---------------------------------------------------------------------------
# Register the interface so ``isinstance`` checks work
# ---------------------------------------------------------------------------

# (Deliberately light — we just document the contract; Python duck-typing
#  is preferred over rigid ABC overhead for a research prototype.)
