"""M6.15 Analytics Package.

Provides portfolio-level risk analytics, execution analytics,
cross-cutting attribution, evidence persistence, and unified
analytics integration for ATLAS paper trading.

Paper trading only.  No live execution pathway.
"""

from __future__ import annotations

from atlas.analytics.attribution import (
    CrossCuttingAttribution,
    CrossCuttingAttributionReport,
    ModelAttribution,
    RegimeAttribution,
    attribute_by_model,
    attribute_by_regime,
    attribute_by_strategy,
    generate_attribution_report,
)
from atlas.analytics.evidence import (
    EvidenceArtifact,
    generate_evidence_report,
    list_evidence_artifacts,
    load_evidence_artifact,
    save_evidence_artifact,
    verify_evidence_artifact_integrity,
)
from atlas.analytics.unified import (
    UnifiedAnalyticsEngine,
    UnifiedCrossCuttingAttribution,
    UnifiedPerformanceSnapshot,
)
from atlas.execution.analytics import (
    ExecutionAnalyticsReport,
    FillQualityStats,
    OrderExecutionStats,
    aggregate_fill_quality,
    aggregate_order_stats,
    calculate_round_trip_cost,
    generate_execution_analytics_report,
)
from atlas.risk.portfolio import (
    ConcentrationCheck,
    CorrelationMatrix,
    PortfolioRiskMetrics,
    PortfolioRiskReport,
    calculate_correlation,
    calculate_max_drawdown,
    calculate_var,
    check_concentration,
    generate_portfolio_risk_report,
)

__all__ = [
    "ConcentrationCheck",
    "CorrelationMatrix",
    "CrossCuttingAttribution",
    "CrossCuttingAttributionReport",
    "EvidenceArtifact",
    "ExecutionAnalyticsReport",
    "FillQualityStats",
    "ModelAttribution",
    "OrderExecutionStats",
    "PortfolioRiskMetrics",
    "PortfolioRiskReport",
    "RegimeAttribution",
    "UnifiedAnalyticsEngine",
    "UnifiedCrossCuttingAttribution",
    "UnifiedPerformanceSnapshot",
    "aggregate_fill_quality",
    "aggregate_order_stats",
    "attribute_by_model",
    "attribute_by_regime",
    "attribute_by_strategy",
    "calculate_correlation",
    "calculate_max_drawdown",
    "calculate_round_trip_cost",
    "calculate_var",
    "check_concentration",
    "generate_attribution_report",
    "generate_evidence_report",
    "generate_execution_analytics_report",
    "generate_portfolio_risk_report",
    "list_evidence_artifacts",
    "load_evidence_artifact",
    "save_evidence_artifact",
    "verify_evidence_artifact_integrity",
]
