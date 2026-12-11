from datetime import UTC, datetime

from atlas.models import Side, TradeProposal
from atlas.risk import RiskConfig, RiskGate


def make_proposal(quantity=0.5):
    return TradeProposal("DEMO", Side.BUY, 100, 99, quantity, "test", datetime.now(UTC))


def test_risk_gate_approves_small_paper_trade():
    result = RiskGate(RiskConfig()).evaluate(make_proposal(), 100, mode="paper")
    assert result.approved


def test_risk_gate_rejects_oversized_trade():
    result = RiskGate(RiskConfig()).evaluate(make_proposal(2), 100, mode="paper")
    assert not result.approved


def test_live_mode_is_rejected():
    result = RiskGate(RiskConfig()).evaluate(make_proposal(), 100, mode="live")
    assert not result.approved
