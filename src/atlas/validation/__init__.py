"""M6.14 Extended Paper-Trading Validation Framework.

Provides comprehensive validation capabilities for ATLAS paper-trading operations.
Supports multi-instrument, multi-regime, failure injection, and performance monitoring.

Paper trading only. No live execution pathway.

All validation cycles are orchestrated through the existing ATLAS OrchestratorService
which routes through MarketDataService -> IntelligenceOrchestrator -> RiskGate ->
PaperExecutionIntegrationService -> PaperExecutionEngine, with LedgerService for
prediction/outcome persistence and OrchestrationStore for cycle tracking.
"""

from __future__ import annotations

from atlas.validation.config import ValidationConfig
from atlas.validation.models import CycleResult, ValidationResult
from atlas.validation.reports import ValidationReport
from atlas.validation.runner import ValidationRunner
from atlas.validation.session import ValidationSession

__all__ = [
    "CycleResult",
    "ValidationConfig",
    "ValidationReport",
    "ValidationResult",
    "ValidationRunner",
    "ValidationSession",
]
