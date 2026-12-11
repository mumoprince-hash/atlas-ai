"""Domain exceptions for ATLAS."""


class AtlasError(Exception):
    """Base class for all ATLAS errors."""


class MarketDataError(AtlasError):
    """Raised when market data cannot be retrieved or parsed."""
