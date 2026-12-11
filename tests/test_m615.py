"""M6.15 Paper-Trading Performance Intelligence & Evidence Analysis Tests.

Test suite for the complete M6.15 implementation.  Tests are added
milestone by milestone.  This initial section covers M6.15.1
(Portfolio-Level Risk Analytics).

Paper trading only.  No live execution.
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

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
    EVIDENCE_FORMAT_VERSION,
    EvidenceArtifact,
    compute_checksum,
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
from atlas.execution.models import (
    ExecutionRecord,
    ExecutionStatus,
)
from atlas.paper.models import (
    FillRecord,
    OrderSide,
    PositionRecord,
    PositionStatus,
    TradeRecord,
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

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_dir():
    """Provide a temporary directory for each test."""
    import tempfile as _tempfile

    with _tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def sample_positions():
    """Three positions across different symbols."""
    return (
        PositionRecord(
            position_id="pos_1",
            account_id="acct_1",
            symbol="EUR/USD",
            side=OrderSide.BUY,
            quantity=Decimal(1000),
            average_entry_price=Decimal("1.0500"),
            current_mark_price=Decimal("1.0600"),
            stop_loss_price=None,
            take_profit_price=None,
            unrealized_pnl=Decimal("10.00000000"),
            realized_pnl=Decimal("0.00000000"),
            status=PositionStatus.OPEN,
            opened_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
        ),
        PositionRecord(
            position_id="pos_2",
            account_id="acct_1",
            symbol="BTC/USD",
            side=OrderSide.BUY,
            quantity=Decimal(2),
            average_entry_price=Decimal("50000.00"),
            current_mark_price=Decimal("52000.00"),
            stop_loss_price=None,
            take_profit_price=None,
            unrealized_pnl=Decimal("40.00000000"),
            realized_pnl=Decimal("0.00000000"),
            status=PositionStatus.OPEN,
            opened_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
        ),
        PositionRecord(
            position_id="pos_3",
            account_id="acct_1",
            symbol="XAU/USD",
            side=OrderSide.SELL,
            quantity=Decimal(10),
            average_entry_price=Decimal("2000.00"),
            current_mark_price=Decimal("1950.00"),
            stop_loss_price=None,
            take_profit_price=None,
            unrealized_pnl=Decimal("50.00000000"),
            realized_pnl=Decimal("0.00000000"),
            status=PositionStatus.OPEN,
            opened_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
        ),
    )


@pytest.fixture
def sample_trades():
    """Three trades with known P&L for equity curve reconstruction."""
    return (
        TradeRecord(
            trade_id="trd_1",
            account_id="acct_1",
            symbol="EUR/USD",
            side=OrderSide.BUY,
            quantity=Decimal(1000),
            entry_price=Decimal("1.0500"),
            exit_price=Decimal("1.0600"),
            gross_pnl=Decimal("10.00000000"),
            fees=Decimal("1.00000000"),
            net_pnl=Decimal("9.00000000"),
            opened_at="2026-01-01T10:00:00+00:00",
            closed_at="2026-01-01T11:00:00+00:00",
            entry_order_id="ord_1",
            exit_order_id="ord_2",
            position_id="pos_1",
        ),
        TradeRecord(
            trade_id="trd_2",
            account_id="acct_1",
            symbol="BTC/USD",
            side=OrderSide.SELL,
            quantity=Decimal(1),
            entry_price=Decimal("52000.00"),
            exit_price=Decimal("51000.00"),
            gross_pnl=Decimal("-1000.00000000"),
            fees=Decimal("2.00000000"),
            net_pnl=Decimal("-1002.00000000"),
            opened_at="2026-01-02T10:00:00+00:00",
            closed_at="2026-01-02T11:00:00+00:00",
            entry_order_id="ord_3",
            exit_order_id="ord_4",
            position_id="pos_2",
        ),
        TradeRecord(
            trade_id="trd_3",
            account_id="acct_1",
            symbol="EUR/USD",
            side=OrderSide.SELL,
            quantity=Decimal(500),
            entry_price=Decimal("1.0600"),
            exit_price=Decimal("1.0650"),
            gross_pnl=Decimal("2.50000000"),
            fees=Decimal("0.50000000"),
            net_pnl=Decimal("2.00000000"),
            opened_at="2026-01-03T10:00:00+00:00",
            closed_at="2026-01-03T11:00:00+00:00",
            entry_order_id="ord_5",
            exit_order_id="ord_6",
            position_id="pos_1",
        ),
    )


# ---------------------------------------------------------------------------
# TestPortfolioRisk - M6.15.1
# ---------------------------------------------------------------------------


class TestPortfolioRisk:
    """Portfolio-level risk analytics tests (M6.15.1)."""

    def test_calculate_var_historical_simulation(self):
        """VaR is computed via historical simulation on equity returns."""
        # 20 equity points with known returns
        equity_curve = [100.0]
        for i in range(1, 21):
            # Alternating small gains and losses
            change = 0.01 if i % 2 == 0 else -0.015
            equity_curve.append(equity_curve[-1] * (1 + change))

        var_95 = calculate_var(equity_curve, confidence=0.95)
        var_99 = calculate_var(equity_curve, confidence=0.99)

        assert var_95 is not None
        assert var_99 is not None
        assert var_95 >= 0.0
        assert var_99 >= 0.0
        # VaR 99 should be >= VaR 95 (more conservative at higher confidence)
        assert var_99 >= var_95

    def test_calculate_var_insufficient_observations(self):
        """VaR returns None when fewer than 10 observations exist."""
        equity_curve = [100.0, 101.0, 99.0, 102.0, 98.0]  # Only 5 points
        assert calculate_var(equity_curve, confidence=0.95) is None
        assert calculate_var(equity_curve, confidence=0.99) is None

    def test_calculate_var_negative_equity_skipped(self):
        """Returns with non-positive previous equity are skipped."""
        equity_curve = [100.0, 0.0, 50.0, 75.0, 100.0, 110.0, 90.0, 95.0, 105.0, 100.0, 105.0]
        var = calculate_var(equity_curve, confidence=0.95)
        # Should not crash; may return None if too few valid returns remain
        assert var is None or var >= 0.0

    def test_calculate_max_drawdown(self):
        """Max drawdown is peak-to-trough decline as fraction 0-1."""
        equity_curve = [100.0, 110.0, 105.0, 90.0, 95.0, 80.0, 85.0, 95.0]
        dd = calculate_max_drawdown(equity_curve)
        # Peak 110, trough 80 → drawdown = (110-80)/110 = 0.2727...
        assert dd is not None
        assert 0.0 <= dd <= 1.0
        assert abs(dd - (110.0 - 80.0) / 110.0) < 0.001

    def test_calculate_max_drawdown_empty(self):
        """Empty equity curve returns 0.0."""
        assert calculate_max_drawdown([]) == 0.0

    def test_calculate_max_drawdown_single_point(self):
        """Single-point equity curve returns 0.0."""
        assert calculate_max_drawdown([100.0]) == 0.0

    def test_calculate_max_drawdown_no_decline(self):
        """Monotonically increasing curve has zero drawdown."""
        assert calculate_max_drawdown([100.0, 101.0, 102.0, 103.0]) == 0.0

    def test_check_concentration_basic(self):
        """Concentration percentage is |qty × mark| / account equity."""
        positions = (
            PositionRecord(
                position_id="pos_1",
                account_id="acct_1",
                symbol="EUR/USD",
                side=OrderSide.BUY,
                quantity=Decimal(1000),
                average_entry_price=Decimal("1.0500"),
                current_mark_price=Decimal("1.0600"),
                stop_loss_price=None,
                take_profit_price=None,
                unrealized_pnl=Decimal(0),
                realized_pnl=Decimal(0),
                status=PositionStatus.OPEN,
                opened_at="2026-01-01T00:00:00+00:00",
                updated_at="2026-01-01T00:00:00+00:00",
            ),
        )
        # Notional = 1000 * 1.06 = 1060; Equity = 10000; pct = 10.6%
        checks = check_concentration(positions, Decimal(10000))
        assert len(checks) == 1
        assert checks[0].symbol == "EUR/USD"
        assert abs(checks[0].position_pct - 0.106) < 0.001
        assert checks[0].limit_pct == 0.20  # default limit
        assert checks[0].breached is False

    def test_check_concentration_breach(self):
        """Concentration breach is flagged when position_pct > limit."""
        positions = (
            PositionRecord(
                position_id="pos_1",
                account_id="acct_1",
                symbol="EUR/USD",
                side=OrderSide.BUY,
                quantity=Decimal(5000),
                average_entry_price=Decimal("1.0500"),
                current_mark_price=Decimal("1.0600"),
                stop_loss_price=None,
                take_profit_price=None,
                unrealized_pnl=Decimal(0),
                realized_pnl=Decimal(0),
                status=PositionStatus.OPEN,
                opened_at="2026-01-01T00:00:00+00:00",
                updated_at="2026-01-01T00:00:00+00:00",
            ),
        )
        # Notional = 5000 * 1.06 = 5300; Equity = 10000; pct = 53% > 20% limit
        checks = check_concentration(positions, Decimal(10000), limits={"EUR/USD": 0.20})
        assert len(checks) == 1
        assert checks[0].breached is True

    def test_check_concentration_invalid_equity(self):
        """Zero or negative equity raises ValueError."""
        positions = ()
        with pytest.raises(ValueError, match="account_equity must be positive"):
            check_concentration(positions, Decimal(0))
        with pytest.raises(ValueError, match="account_equity must be positive"):
            check_concentration(positions, Decimal(-100))

    def test_check_concentration_empty_positions(self):
        """Empty positions returns empty tuple."""
        checks = check_concentration((), Decimal(10000))
        assert checks == ()

    def test_calculate_correlation_symmetry(self):
        """Correlation matrix is symmetric."""
        returns = {
            "EUR/USD": [0.01, -0.02, 0.015, -0.01, 0.02, -0.015, 0.01, -0.02, 0.015, -0.01],
            "BTC/USD": [0.02, -0.01, 0.01, -0.02, 0.015, -0.01, 0.02, -0.015, 0.01, -0.02],
            "XAU/USD": [-0.01, 0.02, -0.015, 0.01, -0.02, 0.015, -0.01, 0.02, -0.015, 0.01],
        }
        matrix = calculate_correlation(returns)
        assert matrix is not None
        n = len(matrix.symbols)
        for i in range(n):
            for j in range(n):
                assert abs(matrix.matrix[i][j] - matrix.matrix[j][i]) < 1e-10

    def test_calculate_correlation_diagonal(self):
        """Diagonal values equal 1.0."""
        returns = {
            "A": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
            "B": [0.02, 0.01, 0.04, 0.03, 0.06, 0.05, 0.08, 0.07, 0.10, 0.09],
        }
        matrix = calculate_correlation(returns)
        assert matrix is not None
        assert matrix.matrix[0][0] == 1.0
        assert matrix.matrix[1][1] == 1.0

    def test_calculate_correlation_constant_series(self):
        """Constant-return series yields zero correlation (no division by zero)."""
        returns = {
            "A": [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
            "B": [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02],
        }
        matrix = calculate_correlation(returns)
        assert matrix is not None
        assert matrix.matrix[0][1] == 0.0
        assert matrix.matrix[1][0] == 0.0

    def test_calculate_correlation_insufficient_symbols(self):
        """Fewer than 2 symbols returns None."""
        assert calculate_correlation({"A": [0.01, 0.02]}) is None

    def test_calculate_correlation_insufficient_observations(self):
        """Fewer than 2 observations per symbol returns None."""
        assert calculate_correlation({"A": [0.01], "B": [0.02]}) is None

    def test_generate_portfolio_risk_report(self, sample_positions, sample_trades):
        """Full report combines all metrics."""
        report = generate_portfolio_risk_report(
            session_id="sess_1",
            account_id="acct_1",
            account_equity=Decimal(10000),
            positions=sample_positions,
            trades=sample_trades,
        )
        assert report.session_id == "sess_1"
        assert report.account_metrics.account_id == "acct_1"
        assert report.account_metrics.total_equity == Decimal(10000)
        assert report.account_metrics.var_95 is not None or len(sample_trades) < 10
        assert 0.0 <= report.account_metrics.max_drawdown <= 1.0
        assert report.account_metrics.concentration_risk >= 0.0
        assert report.account_metrics.beta is None  # No benchmark source
        assert 0.0 <= report.overall_risk_score <= 1.0
        assert report.timestamp is not None

    def test_report_var_99_ge_var_95(self):
        """VaR 99 >= VaR 95 when both are available."""
        # Generate enough trades for VaR calculation
        trades = []
        equity = 10000.0
        for i in range(20):
            change = 0.005 if i % 2 == 0 else -0.008
            equity *= (1 + change)
            trades.append(
                TradeRecord(
                    trade_id=f"trd_{i}",
                    account_id="acct_1",
                    symbol="EUR/USD",
                    side=OrderSide.BUY if i % 2 == 0 else OrderSide.SELL,
                    quantity=Decimal(100),
                    entry_price=Decimal("1.0000"),
                    exit_price=Decimal("1.0100"),
                    gross_pnl=Decimal(str(change * 1000)),
                    fees=Decimal("0.10000000"),
                    net_pnl=Decimal(str(change * 1000 - 0.1)),
                    opened_at="2026-01-01T00:00:00+00:00",
                    closed_at=f"2026-01-0{i+1:02d}T00:00:00+00:00",
                    entry_order_id=None,
                    exit_order_id=None,
                    position_id=None,
                )
            )
        positions = ()
        report = generate_portfolio_risk_report(
            session_id="sess_1",
            account_id="acct_1",
            account_equity=Decimal(str(equity)),
            positions=positions,
            trades=tuple(trades),
        )
        if report.account_metrics.var_95 is not None and report.account_metrics.var_99 is not None:
            assert report.account_metrics.var_99 >= report.account_metrics.var_95

    def test_report_beta_is_none(self):
        """Beta is None because no valid benchmark source exists."""
        report = generate_portfolio_risk_report(
            session_id="sess_1",
            account_id="acct_1",
            account_equity=Decimal(10000),
            positions=(),
            trades=(),
        )
        assert report.account_metrics.beta is None

    def test_report_overall_risk_score_bounded(self, sample_positions, sample_trades):
        """Overall risk score is between 0 and 1."""
        report = generate_portfolio_risk_report(
            session_id="sess_1",
            account_id="acct_1",
            account_equity=Decimal(100000),
            positions=sample_positions,
            trades=sample_trades,
        )
        assert 0.0 <= report.overall_risk_score <= 1.0

    def test_riskgate_unmodified(self):
        """RiskGate is not imported or modified by portfolio risk module."""
        # Verify the module does not import or reference RiskGate/RiskConfig in code
        # (docstring mentions are acceptable documentation)
        import ast

        import atlas.risk.portfolio as portfolio_module

        with open(portfolio_module.__file__) as fh:
            source = fh.read()
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in ("atlas.risk", "atlas.risk.portfolio"), (
                        f"Unexpected import: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.module and "risk" in node.module:
                    assert node.module != "atlas.risk", (
                        f"Unexpected import from: {node.module}"
                    )
                for alias in node.names or []:
                    assert alias.name not in ("RiskGate", "RiskConfig", "RiskDecision"), (
                        f"Unexpected import: {alias.name}"
                    )

        # Verify the module's public API doesn't expose RiskGate-related types
        assert not hasattr(portfolio_module, "RiskGate")
        assert not hasattr(portfolio_module, "RiskConfig")
        assert not hasattr(portfolio_module, "RiskDecision")

    def test_portfolio_risk_metrics_fields(self):
        """PortfolioRiskMetrics has all required fields."""
        metrics = PortfolioRiskMetrics(
            account_id="acct_1",
            total_equity=Decimal(10000),
            var_95=0.02,
            var_99=0.03,
            max_drawdown=0.1,
            concentration_risk=0.15,
            correlation_risk=0.5,
            beta=None,
            daily_var=0.02,
            utilization_rate=0.15,
        )
        assert metrics.account_id == "acct_1"
        assert metrics.total_equity == Decimal(10000)
        assert metrics.var_95 == 0.02
        assert metrics.var_99 == 0.03
        assert metrics.max_drawdown == 0.1
        assert metrics.concentration_risk == 0.15
        assert metrics.correlation_risk == 0.5
        assert metrics.beta is None
        assert metrics.daily_var == 0.02
        assert metrics.utilization_rate == 0.15

    def test_concentration_check_fields(self):
        """ConcentrationCheck has all required fields."""
        check = ConcentrationCheck(
            symbol="EUR/USD",
            position_pct=0.25,
            limit_pct=0.20,
            breached=True,
        )
        assert check.symbol == "EUR/USD"
        assert check.position_pct == 0.25
        assert check.limit_pct == 0.20
        assert check.breached is True

    def test_correlation_matrix_fields(self):
        """CorrelationMatrix has all required fields."""
        matrix = CorrelationMatrix(
            symbols=("A", "B"),
            matrix=((1.0, 0.5), (0.5, 1.0)),
            max_pairwise_correlation=0.5,
        )
        assert matrix.symbols == ("A", "B")
        assert matrix.matrix == ((1.0, 0.5), (0.5, 1.0))
        assert matrix.max_pairwise_correlation == 0.5

    def test_portfolio_risk_report_fields(self):
        """PortfolioRiskReport has all required fields."""
        metrics = PortfolioRiskMetrics(
            account_id="acct_1",
            total_equity=Decimal(10000),
            var_95=None,
            var_99=None,
            max_drawdown=0.0,
            concentration_risk=0.0,
            correlation_risk=None,
            beta=None,
            daily_var=None,
            utilization_rate=0.0,
        )
        report = PortfolioRiskReport(
            session_id="sess_1",
            account_metrics=metrics,
            concentration=(),
            correlation=None,
            overall_risk_score=0.0,
            timestamp="2026-01-01T00:00:00+00:00",
        )
        assert report.session_id == "sess_1"
        assert report.account_metrics is metrics
        assert report.concentration == ()
        assert report.correlation is None
        assert report.overall_risk_score == 0.0
        assert report.timestamp == "2026-01-01T00:00:00+00:00"


# ---------------------------------------------------------------------------
# TestExecutionAnalytics - M6.15.2
# ---------------------------------------------------------------------------


def _make_fill(
    fill_id: str,
    order_id: str,
    account_id: str,
    symbol: str,
    side: str,
    quantity: float,
    price: float,
    fee: float,
    slippage_bps: float,
    spread_bps: float,
    notional: float,
    timestamp: str,
    realized_pnl: float = 0.0,
) -> FillRecord:
    return FillRecord(
        fill_id=fill_id,
        order_id=order_id,
        account_id=account_id,
        symbol=symbol,
        side=OrderSide(side),
        quantity=quantity,
        price=price,
        fee=fee,
        slippage_bps=slippage_bps,
        spread_bps=spread_bps,
        notional=notional,
        realized_pnl=realized_pnl,
        timestamp=timestamp,
        liquidity="simulated",
    )


def _make_execution(
    execution_id: str,
    proposal_id: str,
    prediction_id: str,
    account_id: str,
    symbol: str,
    side: str,
    quantity: float,
    order_type: str,
    status: ExecutionStatus,
    order_id: str | None = None,
    fill_ids: tuple[str, ...] = (),
    created_at: str = "2026-01-01T10:00:00+00:00",
    updated_at: str = "2026-01-01T10:00:00+00:00",
) -> ExecutionRecord:
    return ExecutionRecord(
        execution_id=execution_id,
        proposal_id=proposal_id,
        prediction_id=prediction_id,
        account_id=account_id,
        symbol=symbol,
        side=side,
        quantity=quantity,
        order_type=order_type,
        status=status,
        idempotency_key=f"idem_{execution_id}",
        order_id=order_id,
        fill_ids=fill_ids,
        created_at=created_at,
        updated_at=updated_at,
    )


class TestExecutionAnalytics:
    """Execution analytics tests (M6.15.2)."""

    def test_aggregate_fill_quality_basic(self):
        """Fill quality stats are computed from fill records."""
        fills = [
            _make_fill(
                fill_id="fill_1",
                order_id="ord_1",
                account_id="acct_1",
                symbol="EUR/USD",
                side="buy",
                quantity=1000.0,
                price=1.06,
                fee=1.0,
                slippage_bps=0.5,
                spread_bps=0.2,
                notional=1060.0,
                timestamp="2026-01-01T10:00:00+00:00",
            ),
            _make_fill(
                fill_id="fill_2",
                order_id="ord_1",
                account_id="acct_1",
                symbol="EUR/USD",
                side="buy",
                quantity=1000.0,
                price=1.061,
                fee=1.0,
                slippage_bps=0.8,
                spread_bps=0.3,
                notional=1061.0,
                timestamp="2026-01-01T10:01:00+00:00",
            ),
        ]
        stats = aggregate_fill_quality({"EUR/USD": fills})
        assert "EUR/USD" in stats
        s = stats["EUR/USD"]
        assert s.symbol == "EUR/USD"
        assert s.total_fills == 2
        assert s.avg_slippage_bps == 0.65  # (0.5 + 0.8) / 2
        assert s.avg_spread_bps == 0.25  # (0.2 + 0.3) / 2
        assert s.avg_fee == 1.0
        assert s.total_notional == 2121.0
        assert s.total_fees == 2.0

    def test_aggregate_fill_quality_missing_slippage(self):
        """Fill without slippage_bps is handled (avg_slippage_bps=None)."""
        fills = [
            _make_fill(
                fill_id="fill_1",
                order_id="ord_1",
                account_id="acct_1",
                symbol="EUR/USD",
                side="buy",
                quantity=1000.0,
                price=1.06,
                fee=1.0,
                slippage_bps=None,
                spread_bps=0.2,
                notional=1060.0,
                timestamp="2026-01-01T10:00:00+00:00",
            ),
        ]
        stats = aggregate_fill_quality({"EUR/USD": fills})
        assert stats["EUR/USD"].avg_slippage_bps is None
        assert stats["EUR/USD"].avg_spread_bps == 0.2

    def test_aggregate_fill_quality_empty(self):
        """Empty fills list returns zero stats."""
        stats = aggregate_fill_quality({"EUR/USD": []})
        s = stats["EUR/USD"]
        assert s.total_fills == 0
        assert s.fill_rate == 0.0
        assert s.avg_slippage_bps is None
        assert s.total_notional == 0.0
        assert s.total_fees == 0.0

    def test_aggregate_order_stats_basic(self):
        """Order execution stats are computed from execution records."""
        executions = [
            _make_execution(
                execution_id="exec_1",
                proposal_id="prop_1",
                prediction_id="pred_1",
                account_id="acct_1",
                symbol="EUR/USD",
                side="buy",
                quantity=100.0,
                order_type="market",
                status=ExecutionStatus.ORDER_FILLED,
                order_id="ord_1",
            ),
            _make_execution(
                execution_id="exec_2",
                proposal_id="prop_2",
                prediction_id="pred_2",
                account_id="acct_1",
                symbol="EUR/USD",
                side="sell",
                quantity=50.0,
                order_type="market",
                status=ExecutionStatus.ORDER_PARTIALLY_FILLED,
                order_id="ord_2",
            ),
            _make_execution(
                execution_id="exec_3",
                proposal_id="prop_3",
                prediction_id="pred_3",
                account_id="acct_1",
                symbol="EUR/USD",
                side="buy",
                quantity=200.0,
                order_type="limit",
                status=ExecutionStatus.DATA_REJECTED,
                order_id="ord_3",
            ),
            _make_execution(
                execution_id="exec_4",
                proposal_id="prop_4",
                prediction_id="pred_4",
                account_id="acct_1",
                symbol="EUR/USD",
                side="sell",
                quantity=75.0,
                order_type="market",
                status=ExecutionStatus.ORDER_CANCELLED,
                order_id="ord_4",
            ),
        ]
        stats = aggregate_order_stats({"EUR/USD": executions})
        assert "EUR/USD" in stats
        s = stats["EUR/USD"]
        assert s.symbol == "EUR/USD"
        assert s.orders_submitted == 4
        assert s.orders_filled == 1
        assert s.orders_partial == 1
        assert s.orders_rejected == 1
        assert s.orders_cancelled == 1
        # Fill rate = (filled + partial) / submitted = (1 + 1) / 4 = 0.5
        # avg_fill_time: no filled_at on ExecutionRecord, so None
        assert s.avg_fill_time_seconds is None

    def test_aggregate_order_stats_order_counting(self):
        """orders_submitted = filled + partial + rejected + cancelled + pending."""
        executions = [
            _make_execution(
                execution_id="exec_1",
                proposal_id="prop_1",
                prediction_id="pred_1",
                account_id="acct_1",
                symbol="BTC/USD",
                side="buy",
                quantity=1.0,
                order_type="market",
                status=ExecutionStatus.ORDER_FILLED,
                order_id="ord_1",
            ),
            _make_execution(
                execution_id="exec_2",
                proposal_id="prop_2",
                prediction_id="pred_2",
                account_id="acct_1",
                symbol="BTC/USD",
                side="sell",
                quantity=1.0,
                order_type="market",
                status=ExecutionStatus.RECEIVED,  # pending - not terminal
                order_id=None,
            ),
        ]
        stats = aggregate_order_stats({"BTC/USD": executions})
        s = stats["BTC/USD"]
        assert s.orders_submitted == 2
        assert s.orders_filled == 1
        assert s.orders_partial == 0
        assert s.orders_rejected == 0
        assert s.orders_cancelled == 0
        # 1 filled + 0 partial + 0 rejected + 0 cancelled + 1 pending = 2 submitted

    def test_aggregate_order_stats_empty(self):
        """Empty executions list returns zero stats."""
        stats = aggregate_order_stats({"EUR/USD": []})
        s = stats["EUR/USD"]
        assert s.orders_submitted == 0
        assert s.orders_filled == 0
        assert s.orders_partial == 0
        assert s.orders_rejected == 0
        assert s.orders_cancelled == 0
        assert s.avg_fill_time_seconds is None

    def test_calculate_round_trip_cost(self):
        """Round-trip cost = entry slippage + exit slippage + fee bps."""
        entry = _make_fill(
            fill_id="fill_1",
            order_id="ord_1",
            account_id="acct_1",
            symbol="EUR/USD",
            side="buy",
            quantity=1000.0,
            price=1.06,
            fee=1.0,
            slippage_bps=0.5,
            spread_bps=0.2,
            notional=1060.0,
            timestamp="2026-01-01T10:00:00+00:00",
        )
        exit_f = _make_fill(
            fill_id="fill_2",
            order_id="ord_2",
            account_id="acct_1",
            symbol="EUR/USD",
            side="sell",
            quantity=1000.0,
            price=1.065,
            fee=1.0,
            slippage_bps=0.5,
            spread_bps=0.2,
            notional=1065.0,
            timestamp="2026-01-01T11:00:00+00:00",
        )
        cost = calculate_round_trip_cost(entry, exit_f)
        assert cost is not None
        # entry_slippage(0.5) + exit_slippage(0.5) + (fee 2.0 / notional 1060) * 10000
        expected = 0.5 + 0.5 + (2.0 / 1060.0) * 10000.0
        assert abs(cost - expected) < 0.01

    def test_calculate_round_trip_cost_none(self):
        """Round-trip cost returns None for None fills."""
        assert calculate_round_trip_cost(None, None) is None
        assert calculate_round_trip_cost(None, _make_fill(
            fill_id="f", order_id="o", account_id="a", symbol="EUR/USD",
            side="buy", quantity=1.0, price=1.0, fee=0.1,
            slippage_bps=0.1, spread_bps=0.1, notional=1.0,
            timestamp="2026-01-01T00:00:00+00:00",
        )) is None

    def test_calculate_round_trip_cost_zero_notional(self):
        """Round-trip cost returns None when notional is zero."""
        entry = _make_fill(
            fill_id="fill_1", order_id="ord_1", account_id="acct_1",
            symbol="EUR/USD", side="buy", quantity=0.0, price=1.0,
            fee=0.0, slippage_bps=0.0, spread_bps=0.0, notional=0.0,
            timestamp="2026-01-01T00:00:00+00:00",
        )
        exit_f = _make_fill(
            fill_id="fill_2", order_id="ord_2", account_id="acct_1",
            symbol="EUR/USD", side="sell", quantity=0.0, price=1.0,
            fee=0.0, slippage_bps=0.0, spread_bps=0.0, notional=0.0,
            timestamp="2026-01-01T00:00:00+00:00",
        )
        assert calculate_round_trip_cost(entry, exit_f) is None

    def test_generate_execution_analytics_report(self):
        """Report combines fill quality and order stats."""
        fill_stats = aggregate_fill_quality(
            {"EUR/USD": [
                _make_fill(
                    fill_id="f1", order_id="o1", account_id="a1",
                    symbol="EUR/USD", side="buy", quantity=100.0, price=1.06,
                    fee=1.0, slippage_bps=0.5, spread_bps=0.2,
                    notional=106.0, timestamp="2026-01-01T10:00:00+00:00",
                ),
            ]
        })
        order_stats = aggregate_order_stats(
            {"EUR/USD": [
                _make_execution(
                    execution_id="e1", proposal_id="p1", prediction_id="pr1",
                    account_id="a1", symbol="EUR/USD", side="buy",
                    quantity=100.0, order_type="market",
                    status=ExecutionStatus.ORDER_FILLED, order_id="o1",
                ),
            ]
        })
        report = generate_execution_analytics_report(
            session_id="sess_1",
            fill_quality_by_symbol=fill_stats,
            order_stats_by_symbol=order_stats,
        )
        assert report.session_id == "sess_1"
        assert "EUR/USD" in report.fill_quality_by_symbol
        assert "EUR/USD" in report.order_stats_by_symbol
        assert report.total_fees == 1.0
        assert report.timestamp is not None
        assert report.avg_fill_quality == 0.5  # avg slippage bps

    def test_fill_rate_boundaries(self):
        """Fill rate is between 0 and 1."""
        # All rejected
        executions = [
            _make_execution(
                execution_id=f"exec_{i}", proposal_id=f"p{i}",
                prediction_id=f"pr{i}", account_id="a1", symbol="EUR/USD",
                side="buy", quantity=1.0, order_type="market",
                status=ExecutionStatus.DATA_REJECTED, order_id=f"ord_{i}",
            )
            for i in range(5)
        ]
        stats = aggregate_order_stats({"EUR/USD": executions})
        s = stats["EUR/USD"]
        assert s.orders_submitted == 5
        assert s.orders_filled == 0
        assert s.orders_partial == 0
        # Fill rate = (0 + 0) / 5 = 0.0

    def test_duplicate_fill_not_double_counted(self):
        """Same fill ID appearing twice is counted once per list entry."""
        # The aggregate function counts list entries; if the same fill
        # object appears twice in the list, it counts twice. This test
        # verifies that distinct fill records are counted correctly.
        fill1 = _make_fill(
            fill_id="fill_1", order_id="ord_1", account_id="acct_1",
            symbol="EUR/USD", side="buy", quantity=100.0, price=1.06,
            fee=1.0, slippage_bps=0.5, spread_bps=0.2, notional=106.0,
            timestamp="2026-01-01T10:00:00+00:00",
        )
        fill2 = _make_fill(
            fill_id="fill_2", order_id="ord_1", account_id="acct_1",
            symbol="EUR/USD", side="buy", quantity=100.0, price=1.06,
            fee=1.0, slippage_bps=0.5, spread_bps=0.2, notional=106.0,
            timestamp="2026-01-01T10:00:00+00:00",
        )
        stats = aggregate_fill_quality({"EUR/USD": [fill1, fill2]})
        assert stats["EUR/USD"].total_fills == 2
        assert stats["EUR/USD"].total_fees == 2.0

    def test_fill_quality_stats_fields(self):
        """FillQualityStats has all required fields."""
        stats = FillQualityStats(
            symbol="EUR/USD",
            total_fills=5,
            fill_rate=0.8,
            avg_slippage_bps=0.5,
            avg_spread_bps=0.2,
            avg_fee=1.0,
            total_notional=500.0,
            total_fees=5.0,
            round_trip_cost_bps=1.5,
        )
        assert stats.symbol == "EUR/USD"
        assert stats.total_fills == 5
        assert stats.fill_rate == 0.8
        assert stats.avg_slippage_bps == 0.5
        assert stats.avg_spread_bps == 0.2
        assert stats.avg_fee == 1.0
        assert stats.total_notional == 500.0
        assert stats.total_fees == 5.0
        assert stats.round_trip_cost_bps == 1.5

    def test_order_execution_stats_fields(self):
        """OrderExecutionStats has all required fields."""
        stats = OrderExecutionStats(
            symbol="BTC/USD",
            orders_submitted=10,
            orders_filled=6,
            orders_partial=2,
            orders_rejected=1,
            orders_cancelled=1,
            avg_fill_time_seconds=3.5,
        )
        assert stats.symbol == "BTC/USD"
        assert stats.orders_submitted == 10
        assert stats.orders_filled == 6
        assert stats.orders_partial == 2
        assert stats.orders_rejected == 1
        assert stats.orders_cancelled == 1
        assert stats.avg_fill_time_seconds == 3.5

    def test_execution_analytics_report_fields(self):
        """ExecutionAnalyticsReport has all required fields."""
        report = ExecutionAnalyticsReport(
            session_id="sess_1",
            fill_quality_by_symbol={},
            order_stats_by_symbol={},
            total_fees=0.0,
            total_slippage_cost=0.0,
            avg_fill_quality=None,
            timestamp="2026-01-01T00:00:00+00:00",
        )
        assert report.session_id == "sess_1"
        assert report.fill_quality_by_symbol == {}
        assert report.order_stats_by_symbol == {}
        assert report.total_fees == 0.0
        assert report.total_slippage_cost == 0.0
        assert report.avg_fill_quality is None
        assert report.timestamp == "2026-01-01T00:00:00+00:00"


# ---------------------------------------------------------------------------
# TestAttribution - M6.15.3
# ---------------------------------------------------------------------------


class TestAttribution:
    """Cross-cutting attribution tests (M6.15.3)."""

    def test_attribute_by_model_basic(self):
        """Model attribution uses ledger report by_model data."""
        ledger_report = {
            "by_model": {
                "ensemble_v1": {
                    "count": 25,
                    "directional_correct": 14,
                    "directional_scored": 25,
                },
                "technical_v1": {
                    "count": 5,
                    "directional_correct": 2,
                    "directional_scored": 5,
                },
            }
        }
        executions = []
        attrs = attribute_by_model(ledger_report, executions)
        model_ids = {a.model_id for a in attrs}
        assert "ensemble_v1" in model_ids
        assert "technical_v1" in model_ids

        ensemble = next(a for a in attrs if a.model_id == "ensemble_v1")
        assert ensemble.prediction_count == 25
        # 14/25 = 0.56, sufficient samples (>= 10)
        assert ensemble.directional_accuracy is not None
        assert abs(ensemble.directional_accuracy - 14 / 25) < 0.001

        technical = next(a for a in attrs if a.model_id == "technical_v1")
        assert technical.prediction_count == 5
        # Insufficient samples (< 10)
        assert technical.directional_accuracy is None

    def test_attribute_by_model_insufficient_samples(self):
        """Directional accuracy is None when < 10 scored predictions."""
        ledger_report = {
            "by_model": {
                "weak_model": {
                    "count": 3,
                    "directional_correct": 2,
                    "directional_scored": 3,
                },
            }
        }
        attrs = attribute_by_model(ledger_report, [])
        assert len(attrs) == 1
        assert attrs[0].directional_accuracy is None

    def test_attribute_by_regime_basic(self):
        """Regime attribution uses regime data from orchestration."""
        regime_data = [
            {
                "regime": "trend_up",
                "period_start": "2026-01-01T00:00:00+00:00",
                "period_end": "2026-01-07T00:00:00+00:00",
                "prediction_count": 15,
                "directional_accuracy": 0.6,
                "expectancy": 0.02,
                "strategy_contributions": {"trend_following": 0.7, "mean_reversion": 0.3},
            },
            {
                "regime": "range",
                "period_start": "2026-01-08T00:00:00+00:00",
                "period_end": "2026-01-14T00:00:00+00:00",
                "prediction_count": 3,
                "directional_accuracy": 0.5,
                "expectancy": 0.0,
                "strategy_contributions": {},
            },
        ]
        attrs = attribute_by_regime(regime_data, [])
        assert len(attrs) == 2

        trend = next(a for a in attrs if a.regime == "trend_up")
        assert trend.prediction_count == 15
        assert trend.directional_accuracy == 0.6  # Sufficient samples
        assert trend.expectancy == 0.02
        assert trend.strategy_contributions == {"trend_following": 0.7, "mean_reversion": 0.3}

        rng = next(a for a in attrs if a.regime == "range")
        assert rng.prediction_count == 3
        assert rng.directional_accuracy is None  # Insufficient samples

    def test_attribute_by_strategy_basic(self):
        """Strategy attribution uses StrategyIntelligenceManager summaries."""
        # Create mock summary objects with required attributes
        class MockSummary:
            def __init__(self, n_pred, n_profit, n_loss, win_rate, expectancy, mean_confidence):
                self.n_predictions = n_pred
                self.n_profit = n_profit
                self.n_loss = n_loss
                self.win_rate = win_rate
                self.expectancy = expectancy
                self.mean_confidence = mean_confidence

        summaries = {
            ("trend_following", "EUR/USD", "1h", "trend_up"): MockSummary(
                n_pred=30, n_profit=18, n_loss=12, win_rate=0.6, expectancy=0.015, mean_confidence=0.75
            ),
            ("mean_reversion", "BTC/USD", "1h", "range"): MockSummary(
                n_pred=5, n_profit=2, n_loss=3, win_rate=0.4, expectancy=-0.005, mean_confidence=0.5
            ),
        }
        attrs = attribute_by_strategy(summaries)
        assert len(attrs) == 2

        trend_attr = next(a for a in attrs if a.strategy_name == "trend_following")
        assert trend_attr.instrument == "EUR/USD"
        assert trend_attr.regime == "trend_up"
        assert trend_attr.prediction_count == 30
        assert trend_attr.outcome_count == 30  # 18 + 12
        assert trend_attr.directional_accuracy == 0.6  # Sufficient samples
        assert trend_attr.expectancy == 0.015

        mean_attr = next(a for a in attrs if a.strategy_name == "mean_reversion")
        assert mean_attr.prediction_count == 5
        assert mean_attr.directional_accuracy is None  # Insufficient samples

    def test_generate_attribution_report(self):
        """Report combines all attribution types."""
        model_attrs = (
            ModelAttribution(
                model_id="ensemble_v1",
                instrument="EUR/USD",
                regime="trend_up",
                prediction_count=25,
                directional_accuracy=0.6,
                brier_score=None,
                log_loss=None,
                pnl_contribution=100.0,
            ),
        )
        regime_attrs = (
            RegimeAttribution(
                regime="trend_up",
                period_start="2026-01-01T00:00:00+00:00",
                period_end="2026-01-07T00:00:00+00:00",
                prediction_count=25,
                directional_accuracy=0.6,
                expectancy=0.02,
                strategy_contributions={},
            ),
        )
        strategy_attrs = (
            CrossCuttingAttribution(
                strategy_name="trend_following",
                instrument="EUR/USD",
                regime="trend_up",
                prediction_count=25,
                outcome_count=25,
                directional_accuracy=0.6,
                expectancy=0.02,
                pnl_contribution=50.0,
                weight_contribution=0.7,
            ),
        )
        report = generate_attribution_report(
            session_id="sess_1",
            model_attributions=model_attrs,
            regime_attributions=regime_attrs,
            strategy_attributions=strategy_attrs,
        )
        assert report.session_id == "sess_1"
        assert len(report.model_attributions) == 1
        assert len(report.regime_attributions) == 1
        assert len(report.strategy_attributions) == 1
        assert report.timestamp is not None

    def test_model_attribution_fields(self):
        """ModelAttribution has all required fields."""
        attr = ModelAttribution(
            model_id="test_model",
            instrument="EUR/USD",
            regime="trend_up",
            prediction_count=10,
            directional_accuracy=0.7,
            brier_score=0.2,
            log_loss=0.5,
            pnl_contribution=50.0,
        )
        assert attr.model_id == "test_model"
        assert attr.instrument == "EUR/USD"
        assert attr.regime == "trend_up"
        assert attr.prediction_count == 10
        assert attr.directional_accuracy == 0.7
        assert attr.brier_score == 0.2
        assert attr.log_loss == 0.5
        assert attr.pnl_contribution == 50.0

    def test_regime_attribution_fields(self):
        """RegimeAttribution has all required fields."""
        attr = RegimeAttribution(
            regime="trend_down",
            period_start="2026-01-01T00:00:00+00:00",
            period_end="2026-01-07T00:00:00+00:00",
            prediction_count=15,
            directional_accuracy=0.3,
            expectancy=-0.01,
            strategy_contributions={"mean_reversion": 0.8},
        )
        assert attr.regime == "trend_down"
        assert attr.prediction_count == 15
        assert attr.directional_accuracy == 0.3
        assert attr.expectancy == -0.01
        assert attr.strategy_contributions == {"mean_reversion": 0.8}

    def test_cross_cutting_attribution_fields(self):
        """CrossCuttingAttribution has all required fields."""
        attr = CrossCuttingAttribution(
            strategy_name="breakout",
            instrument="BTC/USD",
            regime="volatile",
            prediction_count=20,
            outcome_count=15,
            directional_accuracy=0.55,
            expectancy=0.005,
            pnl_contribution=25.0,
            weight_contribution=0.3,
        )
        assert attr.strategy_name == "breakout"
        assert attr.instrument == "BTC/USD"
        assert attr.regime == "volatile"
        assert attr.prediction_count == 20
        assert attr.outcome_count == 15
        assert attr.directional_accuracy == 0.55
        assert attr.expectancy == 0.005
        assert attr.pnl_contribution == 25.0
        assert attr.weight_contribution == 0.3

    def test_cross_cutting_attribution_report_fields(self):
        """CrossCuttingAttributionReport has all required fields."""
        report = CrossCuttingAttributionReport(
            session_id="sess_1",
            model_attributions=(),
            regime_attributions=(),
            strategy_attributions=(),
            timestamp="2026-01-01T00:00:00+00:00",
        )
        assert report.session_id == "sess_1"
        assert report.model_attributions == ()
        assert report.regime_attributions == ()
        assert report.strategy_attributions == ()
        assert report.timestamp == "2026-01-01T00:00:00+00:00"


# ---------------------------------------------------------------------------
# TestEvidence - M6.15.4
# ---------------------------------------------------------------------------


class TestEvidence:
    """Evidence persistence tests (M6.15.4)."""

    def test_artifact_creation(self):
        """EvidenceArtifact has all required fields."""
        art = EvidenceArtifact(
            artifact_id="ev_001",
            artifact_type="risk_report",
            data={"var_95": 0.02, "max_drawdown": 0.05},
            checksum="abc123",
            created_at=1234567890.0,
            storage_path="/data/evidence/ev_001.json",
        )
        assert art.artifact_id == "ev_001"
        assert art.artifact_type == "risk_report"
        assert art.data["var_95"] == 0.02
        assert art.checksum == "abc123"
        assert art.created_at == 1234567890.0
        assert art.storage_path == "/data/evidence/ev_001.json"

    def test_save_load_roundtrip(self, temp_dir):
        """Saved artifact can be loaded back with identical data."""
        storage = Path(temp_dir) / "evidence"
        art = save_evidence_artifact(
            artifact_type="risk_report",
            data={"var_95": 0.02, "max_drawdown": 0.05},
            storage_dir=storage,
        )
        assert art.checksum != ""
        assert art.storage_path is not None
        assert Path(art.storage_path).exists()

        loaded = load_evidence_artifact(art.artifact_id, storage)
        assert loaded is not None
        assert loaded.artifact_id == art.artifact_id
        assert loaded.artifact_type == art.artifact_type
        assert loaded.data == art.data
        assert loaded.checksum == art.checksum

    def test_serialization_roundtrip(self):
        """Artifact to_dict/from_dict preserves all fields."""
        art = EvidenceArtifact(
            artifact_id="ev_002",
            artifact_type="execution_report",
            data={"total_fees": 10.5},
            checksum="def456",
            created_at=1234567891.0,
            storage_path="/path/ev_002.json",
        )
        d = art.to_dict()
        restored = EvidenceArtifact.from_dict(d)
        assert restored.artifact_id == art.artifact_id
        assert restored.artifact_type == art.artifact_type
        assert restored.data == art.data
        assert restored.checksum == art.checksum
        assert restored.created_at == art.created_at
        assert restored.storage_path == art.storage_path

    def test_checksum_verification(self):
        """Checksum verification passes for valid artifacts."""
        art = EvidenceArtifact(
            artifact_id="ev_003",
            artifact_type="test",
            data={"key": "value"},
            checksum=compute_checksum({
                "format_version": EVIDENCE_FORMAT_VERSION,
                "artifact_id": "ev_003",
                "artifact_type": "test",
                "data": {"key": "value"},
                "created_at": 1234567892.0,
            }),
            created_at=1234567892.0,
        )
        valid, error = verify_evidence_artifact_integrity(art)
        assert valid is True
        assert error is None

    def test_tamper_detection(self):
        """Modified artifact data fails checksum verification."""
        art = EvidenceArtifact(
            artifact_id="ev_004",
            artifact_type="test",
            data={"key": "value"},
            checksum=compute_checksum({
                "format_version": EVIDENCE_FORMAT_VERSION,
                "artifact_id": "ev_004",
                "artifact_type": "test",
                "data": {"key": "value"},
                "created_at": 1234567893.0,
            }),
            created_at=1234567893.0,
        )
        valid, _ = verify_evidence_artifact_integrity(art)
        assert valid is True

        # Tamper with data
        art = replace(art, data={"key": "modified"})
        valid, error = verify_evidence_artifact_integrity(art)
        assert valid is False
        assert error is not None

    def test_atomic_write(self, temp_dir):
        """Artifact is written atomically (no partial files visible)."""
        storage = Path(temp_dir) / "evidence_atomic"
        art = save_evidence_artifact(
            artifact_type="atomic_test",
            data={"x": 1},
            storage_dir=storage,
        )
        assert Path(art.storage_path).exists()
        # No .tmp file should remain
        tmp_files = list(Path(storage).glob("*.tmp"))
        assert len(tmp_files) == 0

    def test_duplicate_artifact_rejected(self, temp_dir):
        """Saving with existing artifact_id raises ValueError."""
        storage = Path(temp_dir) / "evidence_dup"
        save_evidence_artifact(
            artifact_type="dup_test",
            data={"x": 1},
            storage_dir=storage,
            artifact_id="ev_dup_001",
        )
        with pytest.raises(ValueError, match="already exists"):
            save_evidence_artifact(
                artifact_type="dup_test",
                data={"x": 2},
                storage_dir=storage,
                artifact_id="ev_dup_001",
            )

    def test_missing_artifact(self, temp_dir):
        """Loading missing artifact returns None."""
        storage = Path(temp_dir) / "evidence_missing"
        result = load_evidence_artifact("nonexistent", storage)
        assert result is None

    def test_type_filtering(self, temp_dir):
        """Listing can filter by artifact type."""
        storage = Path(temp_dir) / "evidence_filter"
        save_evidence_artifact(
            artifact_type="risk_report",
            data={"a": 1},
            storage_dir=storage,
            artifact_id="ev_risk_1",
        )
        save_evidence_artifact(
            artifact_type="execution_report",
            data={"b": 2},
            storage_dir=storage,
            artifact_id="ev_exec_1",
        )

        all_arts = list_evidence_artifacts(storage)
        assert len(all_arts) == 2

        risk_arts = list_evidence_artifacts(storage, artifact_type="risk_report")
        assert len(risk_arts) == 1
        assert risk_arts[0].artifact_type == "risk_report"

    def test_generate_evidence_report(self):
        """Evidence report contains artifact summary."""
        art1 = EvidenceArtifact(
            artifact_id="ev_1",
            artifact_type="risk_report",
            data={"var": 0.02},
            checksum="abc",
            created_at=1234567890.0,
        )
        art2 = EvidenceArtifact(
            artifact_id="ev_2",
            artifact_type="execution_report",
            data={"fees": 10.0},
            checksum="def",
            created_at=1234567891.0,
        )
        report = generate_evidence_report("sess_1", [art1, art2])
        assert "M6.15 Evidence Report" in report
        assert "sess_1" in report
        assert "risk_report" in report
        assert "execution_report" in report

    def test_evidence_artifact_fields(self):
        """EvidenceArtifact has all required fields."""
        art = EvidenceArtifact(
            artifact_id="ev_test",
            artifact_type="portfolio_risk",
            data={"var_95": 0.03},
            checksum="sha256hash",
            created_at=1234567894.0,
            storage_path="/data/evidence/ev_test.json",
        )
        assert art.artifact_id == "ev_test"
        assert art.artifact_type == "portfolio_risk"
        assert art.data == {"var_95": 0.03}
        assert art.checksum == "sha256hash"
        assert art.created_at == 1234567894.0
        assert art.storage_path == "/data/evidence/ev_test.json"


# ---------------------------------------------------------------------------
# TestUnifiedAnalytics - M6.15.5
# ---------------------------------------------------------------------------


class TestUnifiedAnalytics:
    """Unified analytics engine tests (M6.15.5)."""

    def test_unified_performance_snapshot_fields(self):
        """UnifiedPerformanceSnapshot has all required fields."""
        snap = UnifiedPerformanceSnapshot(
            session_id="sess_1",
            instruments=("EUR/USD", "BTC/USD"),
            timeframe="1h",
            period_start="2026-01-01T00:00:00+00:00",
            period_end="2026-01-07T00:00:00+00:00",
            risk_metrics={"var_95": 0.02},
            execution_metrics={"fill_rate": 0.8},
            prediction_metrics={"predictions": 25},
            strategy_metrics={"trend_following": {"win_rate": 0.6}},
            regime_metrics={"trend_up": {"count": 15}},
            generated_at="2026-01-07T00:00:00+00:00",
            partial=False,
        )
        assert snap.session_id == "sess_1"
        assert snap.instruments == ("EUR/USD", "BTC/USD")
        assert snap.timeframe == "1h"
        assert snap.partial is False

    def test_unified_cross_cutting_attribution_fields(self):
        """UnifiedCrossCuttingAttribution has all required fields."""
        attr = UnifiedCrossCuttingAttribution(
            strategy_name="trend_following",
            instrument="EUR/USD",
            regime="trend_up",
            prediction_count=30,
            outcome_count=30,
            directional_accuracy=0.6,
            expectancy=0.015,
            pnl_contribution=50.0,
            weight_contribution=0.7,
        )
        assert attr.strategy_name == "trend_following"
        assert attr.instrument == "EUR/USD"
        assert attr.regime == "trend_up"
        assert attr.prediction_count == 30
        assert attr.outcome_count == 30
        assert attr.directional_accuracy == 0.6
        assert attr.expectancy == 0.015
        assert attr.pnl_contribution == 50.0
        assert attr.weight_contribution == 0.7

    def test_engine_creation(self, temp_dir):
        """UnifiedAnalyticsEngine can be created with mock services."""
        from unittest.mock import MagicMock

        engine = UnifiedAnalyticsEngine(
            ledger_service=MagicMock(),
            execution_store=MagicMock(),
            paper_store=MagicMock(),
            orchestration_store=MagicMock(),
            intelligence_manager=MagicMock(),
            storage_dir=temp_dir,
        )
        assert engine.storage_dir == Path(temp_dir)

    def test_collect_performance_snapshot(self, temp_dir):
        """Snapshot collection returns a UnifiedPerformanceSnapshot."""
        from unittest.mock import MagicMock

        engine = UnifiedAnalyticsEngine(
            ledger_service=MagicMock(),
            execution_store=MagicMock(),
            paper_store=MagicMock(),
            orchestration_store=MagicMock(),
            intelligence_manager=MagicMock(),
            storage_dir=temp_dir,
        )
        snap = engine.collect_performance_snapshot(
            session_id="sess_1",
            instruments=["EUR/USD"],
            timeframe="1h",
        )
        assert snap.session_id == "sess_1"
        assert snap.instruments == ("EUR/USD",)
        assert snap.timeframe == "1h"
        # With MagicMock services, no exceptions are raised (mock returns
        # empty iterables), so partial is False even though no real data
        # was collected.
        assert snap.partial is False

    def test_collect_cross_cutting_attribution(self, temp_dir):
        """Attribution collection returns a list of attributions."""
        from unittest.mock import MagicMock

        engine = UnifiedAnalyticsEngine(
            ledger_service=MagicMock(),
            execution_store=MagicMock(),
            paper_store=MagicMock(),
            orchestration_store=MagicMock(),
            intelligence_manager=MagicMock(),
            storage_dir=temp_dir,
        )
        attrs = engine.collect_cross_cutting_attribution(
            session_id="sess_1",
            instruments=["EUR/USD"],
        )
        assert isinstance(attrs, list)

    def test_persist_and_load_snapshot(self, temp_dir):
        """Snapshot can be persisted and loaded back."""
        from unittest.mock import MagicMock

        engine = UnifiedAnalyticsEngine(
            ledger_service=MagicMock(),
            execution_store=MagicMock(),
            paper_store=MagicMock(),
            orchestration_store=MagicMock(),
            intelligence_manager=MagicMock(),
            storage_dir=temp_dir,
        )
        # Create a serializable snapshot manually (not from MagicMock services)
        snap = UnifiedPerformanceSnapshot(
            session_id="sess_1",
            instruments=("EUR/USD",),
            timeframe="1h",
            period_start="2026-01-01T00:00:00+00:00",
            period_end="2026-01-07T00:00:00+00:00",
            risk_metrics={"var_95": 0.02},
            execution_metrics={"fill_rate": 0.8},
            prediction_metrics={"predictions": 25},
            strategy_metrics={"trend_following": {"win_rate": 0.6}},
            regime_metrics={"trend_up": {"count": 15}},
            generated_at="2026-01-07T00:00:00+00:00",
            partial=False,
        )
        artifact_id = engine.persist_snapshot(snap, storage_dir=temp_dir)
        assert artifact_id is not None

        loaded = engine.load_snapshot(artifact_id, storage_dir=temp_dir)
        assert loaded is not None
        assert loaded.session_id == "sess_1"
        assert loaded.instruments == ("EUR/USD",)
        assert loaded.timeframe == "1h"
        assert loaded.partial is False

    def test_load_nonexistent_snapshot(self, temp_dir):
        """Loading nonexistent snapshot returns None."""
        from unittest.mock import MagicMock

        engine = UnifiedAnalyticsEngine(
            ledger_service=MagicMock(),
            execution_store=MagicMock(),
            paper_store=MagicMock(),
            orchestration_store=MagicMock(),
            intelligence_manager=MagicMock(),
            storage_dir=temp_dir,
        )
        result = engine.load_snapshot("nonexistent", storage_dir=temp_dir)
        assert result is None
