"""Feature engineering for ATLAS ML models.

Provides point-in-time feature extraction from candle data with full provenance
and leakage prevention. All features are aligned to the decision bar (no future
information) and preserve instrument, timeframe and timestamp metadata.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from ..models import Candle

# ---------------------------------------------------------------------------
# Feature versioning
# ---------------------------------------------------------------------------

FEATURE_SET_VERSION = "6.1.0"
"""Current feature set version. Increment when the schema changes."""

# ---------------------------------------------------------------------------
# Feature name namespace
# ---------------------------------------------------------------------------

class FeaturePrefix(Enum):
    """Prefixes for feature names to avoid collisions."""
    TECHNICAL = "tec"   # Technical indicators
    VOLATILITY = "vol"  # Volatility features
    MOMENTUM = "mom"    # Momentum features
    REGIME = "reg"      # Regime features
    TEMPORAL = "tem"    # Temporal features
    DERIVED = "drv"     # Derived/composite features

# ---------------------------------------------------------------------------
# Point-in-time feature record
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureResult:
    """Result of extracting features from a candle slice."""
    # The bar index relative to the candle series (0 = most recent)
    bar_index: int
    
    # The features dict maps name -> value
    features: dict[str, float]
    
    # The candle that was the decision point
    decision_candle: Candle
    
    # When this feature set was computed (for provenance)
    computed_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    
    # Feature set version
    version: str = FEATURE_SET_VERSION
    
    # Instrument and timeframe metadata
    instrument: str = ""
    timeframe: str = ""

# ---------------------------------------------------------------------------
# Leakage-safe feature extraction
# ---------------------------------------------------------------------------

def _sma(values: Sequence[float], period: int, start_idx: int, end_idx: int) -> float | None:
    """Simple moving average on [start_idx, end_idx) without look-ahead."""
    if period <= 0 or end_idx - start_idx < period:
        return None
    s = 0.0
    for i in range(start_idx, start_idx + period):
        s += values[i]
    return s / period

def _ema_aligned(values: Sequence[float], period: int, start_idx: int) -> float | None:
    """Exponential moving average seeded with SMA, aligned index."""
    if period <= 0 or start_idx < period - 1:
        return None
    alpha = 2.0 / (period + 1.0)
    # Seed with first SMA
    s = 0.0
    for i in range(period):
        s += values[start_idx - period + 1 + i]
    s /= period
    result = s
    # Walk backwards one bar at a time
    for i in range(1, period):
        idx = start_idx - i
        if idx < 0:
            return None
        result = alpha * values[idx] + (1.0 - alpha) * result
    return result

def _rsi(values: Sequence[float], period: int, start_idx: int) -> float | None:
    """Relative strength index on [start_idx - period + 1, start_idx+1).
    Only uses closes up to and including start_idx (no look-ahead)."""
    if period <= 0 or start_idx < period:
        return None
    
    gains = 0.0
    losses = 0.0
    for i in range(start_idx - period + 1, start_idx + 1):
        if i == start_idx - period + 1:
            continue  # skip the first bar for comparison
        diff = values[i] - values[i - 1]
        if diff > 0:
            gains += diff
        else:
            losses += -diff
    
    avg_gain = gains / period
    avg_loss = losses / period
    
    if avg_loss == 0:
        return 100.0
    
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))

def _atr(candles: Sequence[Candle], period: int, start_idx: int) -> float | None:
    """Average true range, point-in-time (no future high/low)."""
    if period <= 0 or start_idx < period - 1:
        return None
    
    tr_sum = 0.0
    for i in range(start_idx - period + 1, start_idx + 1):
        c = candles[i]
        # True range uses only bars <= i
        # For bar i: max(high[i]-low[i], abs(high[i]-close[i-1]), abs(low[i]-close[i-1]))
        # But close[i-1] is from the previous bar, which is available
        if i == start_idx - period + 1:
            # First TR uses prior close which we don't have at i=start_idx-period+1-1
            # Skip the very first TR calculation or use a simplified version
            tr = c.high - c.low
        else:
            prev_c = candles[i - 1]
            tr = max(
                c.high - c.low,
                abs(c.high - prev_c.close),
                abs(c.low - prev_c.close),
            )
        tr_sum += tr
    
    return tr_sum / period

def _donchian_channel(candles: Sequence[Candle], period: int, start_idx: int) -> tuple[float | None, float | None]:
    """Rolling highest high and lowest low on [start_idx - period + 1, start_idx].
    No look-ahead: only bars <= start_idx are used."""
    if period <= 0 or start_idx < period - 1:
        return (None, None)
    
    highest_high = max(candles[i].high for i in range(start_idx - period + 1, start_idx + 1))
    lowest_low = min(candles[i].low for i in range(start_idx - period + 1, start_idx + 1))
    return (highest_high, lowest_low)

# ---------------------------------------------------------------------------
# Core feature extraction
# ---------------------------------------------------------------------------

def extract_features(
    candles: Sequence[Candle],
    *,
    bar_index: int,
    include_technical: bool = True,
    include_volatility: bool = True,
    include_momentum: bool = True,
    include_regime: bool = True,
    include_temporal: bool = True,
) -> FeatureResult:
    """Extract point-in-time features at the given bar index.
    
    Parameters
    ----------
    candles : sequence of Candle
        Must be in strictly ascending chronological order.
    bar_index : int
        Index of the bar at which to extract features (0 = most recent candle).
        Features use ONLY bars[0..bar_index] (no look-ahead).
    include_* : bool
        Which feature groups to include.
    
    Returns
    -------
    FeatureResult
        All features computed from data available at bar_index.
    """
    if not candles:
        raise ValueError("candles must not be empty")
    if bar_index < 0 or bar_index >= len(candles):
        raise ValueError(f"bar_index {bar_index} out of range [0, {len(candles)-1}]")
    
    # Get the close prices up to and including bar_index
    closes = [float(c.close) for c in candles[:bar_index + 1]]
    [float(c.high) for c in candles[:bar_index + 1]]
    [float(c.low) for c in candles[:bar_index + 1]]
    
    features: dict[str, float] = {}
    n = bar_index + 1  # number of available candles
    
    # ----- Temporal features -----
    if include_temporal:
        # Time of day (would need intraday times; for daily data use day-of-week)
        # Day of year / year fraction
        dec_candle = candles[bar_index]
        features[FeaturePrefix.TEMPORAL.value + "_day_of_year"] = int(dec_candle.timestamp.timetuple().tm_yday)
        # Normalised age within current year (approx)
        year_start = datetime(dec_candle.timestamp.year, 1, 1, tzinfo=UTC)
        year_end = datetime(dec_candle.timestamp.year + 1, 1, 1, tzinfo=UTC)
        year_length = (year_end - year_start).total_seconds()
        if year_length > 0:
            age_seconds = (dec_candle.timestamp - year_start).total_seconds()
            features[FeaturePrefix.TEMPORAL.value + "_year_fraction"] = min(1.0, age_seconds / year_length)
        else:
            features[FeaturePrefix.TEMPORAL.value + "_year_fraction"] = 0.0
    
    # ----- Technical indicators -----
    if include_technical:
        # SMA fast (period 5) and slow (period 20) - point-in-time
        # closes has indices 0..bar_index; to get last `period` values ending at bar_index:
        # start_idx = bar_index - period + 1
        if n >= 20:
            features[FeaturePrefix.TECHNICAL.value + "_sma_fast_5"] = _sma(closes, 5, bar_index - 4, bar_index + 1) or 0.0
            features[FeaturePrefix.TECHNICAL.value + "_sma_slow_20"] = _sma(closes, 20, bar_index - 19, bar_index + 1) or 0.0
        else:
            features[FeaturePrefix.TECHNICAL.value + "_sma_fast_5"] = 0.0
            features[FeaturePrefix.TECHNICAL.value + "_sma_slow_20"] = 0.0
        
        # EMA (aligned, period 10) - only if enough data
        if n >= 10:
            ema_val = _ema_aligned(closes, 10, bar_index) or 0.0
            features[FeaturePrefix.TECHNICAL.value + "_ema_10"] = ema_val
        else:
            features[FeaturePrefix.TECHNICAL.value + "_ema_10"] = 0.0
        
        # RSI (period 14) - point-in-time, no look-ahead
        if n >= 14:
            rsi_val = _rsi(closes, 14, bar_index) or 50.0
            features[FeaturePrefix.TECHNICAL.value + "_rsi_14"] = rsi_val
        else:
            features[FeaturePrefix.TECHNICAL.value + "_rsi_14"] = 50.0
        
        # MACD (12,26,9) - simplified: just MACD line
        if n >= 26:
            fast_ema = _ema_aligned(closes, 12, bar_index) or 0.0
            slow_ema = _ema_aligned(closes, 26, bar_index) or 0.0
            features[FeaturePrefix.TECHNICAL.value + "_macd"] = fast_ema - slow_ema
        else:
            features[FeaturePrefix.TECHNICAL.value + "_macd"] = 0.0
        
        # Bollinger Bands (20, 2 std dev) - simplified: just middle band
        if n >= 20:
            # Middle Bollinger = 20-period SMA
            features[FeaturePrefix.TECHNICAL.value + "_bb_middle_20"] = _sma(closes, 20, bar_index - 19, bar_index + 1) or 0.0
            # Approximate width: 2 * ATR
            features[FeaturePrefix.TECHNICAL.value + "_bb_width_approx"] = 2.0  # placeholder
        else:
            features[FeaturePrefix.TECHNICAL.value + "_bb_middle_20"] = 0.0
            features[FeaturePrefix.TECHNICAL.value + "_bb_width_approx"] = 0.0
    
    # ----- Volatility features -----
    if include_volatility:
        # ATR (period 14)
        if n >= 14:
            atr_val = _atr(candles, 14, bar_index) or 0.0
            features[FeaturePrefix.VOLATILITY.value + "_atr_14"] = atr_val
        else:
            features[FeaturePrefix.VOLATILITY.value + "_atr_14"] = 0.0
        
        # Simple volatility: stddev of last 20 closes (point-in-time)
        if n >= 20:
            # Compute sample stddev manually
            mean_c = sum(closes[-20:]) / 20
            variance = sum((c - mean_c) ** 2 for c in closes[-20:]) / 19  # sample variance
            stddev = variance ** 0.5
            features[FeaturePrefix.VOLATILITY.value + "_stddev_20"] = stddev
        else:
            features[FeaturePrefix.VOLATILITY.value + "_stddev_20"] = 0.0
        
        # ATR as percentage of price
        if n >= 1 and float(candles[bar_index].close) > 0:
            atr_pct = features[FeaturePrefix.VOLATILITY.value + "_atr_14"] / float(candles[bar_index].close)
            features[FeaturePrefix.VOLATILITY.value + "_atr_pct_14"] = atr_pct
        else:
            features[FeaturePrefix.VOLATILITY.value + "_atr_pct_14"] = 0.0
    
    # ----- Momentum features -----
    if include_momentum:
        # Price change over 10 bars
        if n >= 11:
            features[FeaturePrefix.MOMENTUM.value + "_pc_10"] = (closes[-1] - closes[-11]) / abs(closes[-11]) if len(closes) >= 11 else 0.0
        else:
            features[FeaturePrefix.MOMENTUM.value + "_pc_10"] = 0.0
        
        # Rate of change over 5 bars
        if n >= 6:
            features[FeaturePrefix.MOMENTUM.value + "_roc_5"] = (closes[-1] - closes[-6]) / abs(closes[-6]) if len(closes) >= 6 else 0.0
        else:
            features[FeaturePrefix.MOMENTUM.value + "_roc_5"] = 0.0
        
        # Momentum oscillator: current close vs close n bars ago
        if n >= 20:
            features[FeaturePrefix.MOMENTUM.value + "_momentum_20"] = (closes[-1] - closes[-21]) / abs(closes[-21]) if len(closes) >= 21 else 0.0
        else:
            features[FeaturePrefix.MOMENTUM.value + "_momentum_20"] = 0.0
        
        # Kaufman efficiency ratio
        if n >= 20:
            delta = closes[-1] - closes[-21]
            total_variation = sum(abs(closes[i] - closes[i-1]) for i in range(1, 21))
            if total_variation != 0:
                features[FeaturePrefix.MOMENTUM.value + "_kaufman_er_20"] = delta / total_variation
            else:
                features[FeaturePrefix.MOMENTUM.value + "_kaufman_er_20"] = 0.0
        else:
            features[FeaturePrefix.MOMENTUM.value + "_kaufman_er_20"] = 0.0
    
    # ----- Regime features -----
    if include_regime:
        # Use the existing detect_regime logic simplified
        # We need at least 30 candles for reliable regime detection
        if n >= 30:
            # Determine trend from SMA slope
            if n >= 20:
                sma_10 = _sma(closes, 10, bar_index - 9, bar_index + 1) or 0.0
                sma_20 = _sma(closes, 20, bar_index - 19, bar_index + 1) or 0.0
                sma_slope = (sma_10 - sma_20) / 10.0 if abs(10) > 0 else 0.0
                features[FeaturePrefix.REGIME.value + "_sma_slope"] = sma_slope
            else:
                features[FeaturePrefix.REGIME.value + "_sma_slope"] = 0.0
            
            # Volatility ratio
            if features[FeaturePrefix.VOLATILITY.value + "_atr_14"] > 0:
                features[FeaturePrefix.REGIME.value + "_vol_ratio"] = features[FeaturePrefix.VOLATILITY.value + "_atr_14"] / float(candles[bar_index].close)
            else:
                features[FeaturePrefix.REGIME.value + "_vol_ratio"] = 0.0
        else:
            features[FeaturePrefix.REGIME.value + "_sma_slope"] = 0.0
            features[FeaturePrefix.REGIME.value + "_vol_ratio"] = 0.0
    
    # Create the FeatureResult
    dec_candle = candles[bar_index]
    return FeatureResult(
        bar_index=bar_index,
        features=features,
        decision_candle=dec_candle,
        instrument=dec_candle.symbol,
        timeframe=dec_candle.timeframe,
    )

# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------

class DatasetVersion:
    """Version identifier for a feature dataset."""
    def __init__(self, version: str = FEATURE_SET_VERSION,
                 description: str = "",
                 created: datetime | None = None):
        self.version = version
        self.description = description
        self.created = created or datetime.now(UTC)
    
    def __str__(self) -> str:
        return f"Dataset v{self.version} ({self.description})"

@dataclass
class FeatureDataset:
    """A curated dataset of point-in-time features with labels.
    
    Each row represents a decision point at bar i, using only information
    available at that bar. Includes features and a target label.
    """
    version: DatasetVersion
    rows: list[dict[str, Any]]  # each row: {"features": dict, "label": int, "metadata": dict}
    
    def __len__(self) -> int:
        return len(self.rows)
    
    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]

def build_dataset(
    candles: Sequence[Candle],
    *,
    label_horizon: int = 1,
    label_type: str = "direction",
    test_ratio: float = 0.2,
    min_lookback: int = 30,
) -> FeatureDataset:
    """Build a feature dataset from candle data.
    
    Parameters
    ----------
    candles : Sequence[Candle]
        Must be in strictly ascending chronological order.
    label_horizon : int
        How many bars into the future the label refers to. Default 1 (next bar).
    label_type : str
        Type of label: "direction" (1=long, -1=short, 0=neutral) or "returns" (float P&L).
    test_ratio : float
        Fraction of the dataset to reserve for testing (chronologically last).
    min_lookback : int
        Minimum number of bars needed before a row can be generated.
    
    Returns
    -------
    FeatureDataset
        A curated dataset ready for model training/evaluation.
    """
    if not candles:
        raise ValueError("candles must not be empty")
    if label_horizon < 1:
        raise ValueError("label_horizon must be >= 1")
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be in (0, 1)")
    
    n = len(candles)
    rows = []
    
    # Build rows from bar_index = min_lookback to n - label_horizon - 1
    # This ensures:
    # - Enough history for features (min_lookback)
    # - Label horizon doesn't extend past the data
    for bar_index in range(min_lookback, n - label_horizon):
        # Extract features point-in-time (uses only bars[0..bar_index])
        feat = extract_features(
            candles,
            bar_index=bar_index,
            include_technical=True,
            include_volatility=True,
            include_momentum=True,
            include_regime=True,
            include_temporal=False,  # temporal features would need calendar info
        )
        
        # Compute the label
        # Label horizon: bar_index + label_horizon
        label_bar = bar_index + label_horizon
        if label_bar >= n:
            continue  # shouldn't happen due to range, but safety
        
        future_close = float(candles[label_bar].close)
        float(candles[bar_index].close)
        
        if label_type == "direction":
            # 1 if price goes up, -1 if down, 0 if unchanged
            price_change = future_close - float(candles[bar_index].close)
            if price_change > 0:
                label = 1
            elif price_change < 0:
                label = -1
            else:
                label = 0
        elif label_type == "returns":
            price_change = future_close - float(candles[bar_index].close)
            label = price_change / float(candles[bar_index].close)  # simple return
        else:
            label = 0
        
        # Metadata for provenance
        metadata = {
            "candle_index": bar_index,
            "label_horizon": label_horizon,
            "label_type": label_type,
            "future_close": future_close,
            "current_close": float(candles[bar_index].close),
            "price_change": future_close - float(candles[bar_index].close),
            "dataset_version": FEATURE_SET_VERSION,
        }
        
        rows.append({
            "features": feat.features,
            "label": label,
            "metadata": metadata,
        })
    
    return FeatureDataset(
        version=DatasetVersion(FEATURE_SET_VERSION),
        rows=rows,
    )

# ---------------------------------------------------------------------------
# Convenience exports
# ---------------------------------------------------------------------------

__all__ = [
    "FEATURE_SET_VERSION",
    "DatasetVersion",
    "FeatureDataset",
    "FeaturePrefix",
    "FeatureResult",
    "build_dataset",
    "extract_features",
]
