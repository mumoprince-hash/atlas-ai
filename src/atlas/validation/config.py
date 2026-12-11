"""M6.14 Validation Configuration.

Defines configurable validation sessions with instruments, timeframes,
cycle limits, duration settings, and persistent record management.
All configuration values are plain Python types; no synthetic substitutes
are created. Validation cycles route through real ATLAS services.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ASSET_CLASSES = ["forex", "crypto", "metals", "etf", "indices"]


@dataclass
class InstrumentConfig:
    """Configuration for a single validation instrument."""

    symbol: str
    timeframe: str = "1h"
    asset_class: str = "forex"
    initial_capital: float = 10000.0
    max_cycles: int = 100


@dataclass
class ValidationConfig:
    """Configuration for a validation session.

    All values map directly to real ATLAS service parameters. No synthetic
    implementations are substituted for MarketDataService, IntelligenceOrchestrator,
    RiskGate, PaperExecutionEngine, LedgerService, or OrchestrationStore.
    """

    # Session identity
    session_id: str
    name: str = "validation_session"
    description: str = ""

    # Instrument configuration
    instruments: list[InstrumentConfig] = field(default_factory=list)
    asset_classes: list[str] = field(default_factory=list)

    # Cycle configuration
    max_cycles: int = 100
    max_session_duration_seconds: int = 3600  # 1 hour default
    cycle_timeout_seconds: int = 30

    # Timeframe configuration
    timeframes: list[str] = field(default_factory=lambda: ["1h"])

    # Prediction configuration
    prediction_horizon: int = 1  # bars ahead (matches OrchestratorService default)
    include_abstention: bool = True

    # Risk configuration
    risk_gate_mode: str = "paper"  # "paper" or "live"
    max_consecutive_failures: int = 5

    # Failure injection
    enable_failure_injection: bool = False
    failure_points: list[str] = field(default_factory=list)

    # Persistence
    persist_records: bool = True
    record_dir: Path | None = None

    # Regime detection
    enable_regime_detection: bool = True
    regime_thresholds: dict[str, float] = field(default_factory=dict)

    # Output
    generate_reports: bool = True
    report_dir: Path | None = None

    def is_valid(self) -> bool:
        """Validate config fields."""
        if not self.session_id:
            return False
        if self.max_cycles <= 0:
            return False
        if self.max_session_duration_seconds <= 0:
            return False
        if self.cycle_timeout_seconds <= 0:
            return False
        if self.prediction_horizon <= 0:
            return False
        return self.max_consecutive_failures > 0

    def to_dict(self) -> dict[str, object]:
        """Convert config to serializable dict."""
        return {
            "session_id": self.session_id,
            "name": self.name,
            "description": self.description,
            "instruments": [
                {
                    "symbol": inst.symbol,
                    "timeframe": inst.timeframe,
                    "asset_class": inst.asset_class,
                    "initial_capital": inst.initial_capital,
                    "max_cycles": inst.max_cycles,
                }
                for inst in self.instruments
            ],
            "asset_classes": self.asset_classes,
            "max_cycles": self.max_cycles,
            "max_session_duration_seconds": self.max_session_duration_seconds,
            "cycle_timeout_seconds": self.cycle_timeout_seconds,
            "timeframes": self.timeframes,
            "prediction_horizon": self.prediction_horizon,
            "include_abstention": self.include_abstention,
            "risk_gate_mode": self.risk_gate_mode,
            "max_consecutive_failures": self.max_consecutive_failures,
            "enable_failure_injection": self.enable_failure_injection,
            "failure_points": self.failure_points,
            "persist_records": self.persist_records,
            "record_dir": str(self.record_dir) if self.record_dir else None,
            "enable_regime_detection": self.enable_regime_detection,
            "regime_thresholds": self.regime_thresholds,
            "generate_reports": self.generate_reports,
            "report_dir": str(self.report_dir) if self.report_dir else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ValidationConfig:
        """Create config from dict."""
        instruments = []
        for inst in data.get("instruments", []):
            instruments.append(
                InstrumentConfig(
                    symbol=str(inst.get("symbol", "")),
                    timeframe=str(inst.get("timeframe", "1h")),
                    asset_class=str(inst.get("asset_class", "forex")),
                    initial_capital=float(inst.get("initial_capital", 10000.0)),
                    max_cycles=int(inst.get("max_cycles", 100)),
                )
            )

        config = cls(
            session_id=str(data.get("session_id", "")),
            name=str(data.get("name", "validation_session")),
            description=str(data.get("description", "")),
            max_cycles=int(data.get("max_cycles", 100)),
            max_session_duration_seconds=int(data.get("max_session_duration_seconds", 3600)),
            cycle_timeout_seconds=int(data.get("cycle_timeout_seconds", 30)),
            timeframes=list(data.get("timeframes", ["1h"])),
            prediction_horizon=int(data.get("prediction_horizon", 1)),
            include_abstention=bool(data.get("include_abstention", True)),
            risk_gate_mode=str(data.get("risk_gate_mode", "paper")),
            max_consecutive_failures=int(data.get("max_consecutive_failures", 5)),
            enable_failure_injection=bool(data.get("enable_failure_injection", False)),
            failure_points=list(data.get("failure_points", [])),
            persist_records=bool(data.get("persist_records", True)),
            enable_regime_detection=bool(data.get("enable_regime_detection", True)),
            generate_reports=bool(data.get("generate_reports", True)),
        )
        config.instruments = instruments
        config.asset_classes = list(data.get("asset_classes", []))

        record_dir_str = data.get("record_dir")
        if record_dir_str:
            config.record_dir = Path(str(record_dir_str))

        report_dir_str = data.get("report_dir")
        if report_dir_str:
            config.report_dir = Path(str(report_dir_str))

        return config


def validate_config(config: ValidationConfig) -> bool:
    """Validate a ValidationConfig instance."""
    return config.is_valid()


def default_config(session_id: str) -> ValidationConfig:
    """Create a default validation config."""
    return ValidationConfig(session_id=session_id, name=f"Validation {session_id}")
