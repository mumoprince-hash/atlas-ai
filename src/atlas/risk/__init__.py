from dataclasses import dataclass

from atlas.models import TradeProposal


@dataclass(frozen=True)
class RiskConfig:
    starting_equity: float = 100.0
    max_risk_per_trade_pct: float = 0.005
    max_daily_loss_pct: float = 0.02
    min_stop_distance: float = 0.000001


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    reason: str
    max_allowed_loss: float


class RiskGate:
    # Independent risk gate; authoritative over every order path (paper + sandbox).
    def __init__(self, config: RiskConfig):
        self.config = config

    def evaluate(
        self,
        proposal: TradeProposal,
        current_equity: float,
        realized_daily_pnl: float = 0.0,
        mode: str = "paper",
    ) -> RiskDecision:
        max_loss = max(0.0, current_equity * self.config.max_risk_per_trade_pct)
        # Only paper and sandbox/testnet are permitted this round. "live" and any
        # other mode are rejected (reason string kept stable for callers/tests).
        if mode not in ("paper", "sandbox"):
            return RiskDecision(
                False, "This starter only permits paper trading.", max_loss
            )
        if current_equity <= 0:
            return RiskDecision(False, "Equity must be positive.", max_loss)
        if realized_daily_pnl <= -(current_equity * self.config.max_daily_loss_pct):
            return RiskDecision(
                False, "Daily loss limit reached; trading halted.", max_loss
            )
        if proposal.entry_price <= 0 or proposal.quantity <= 0:
            return RiskDecision(
                False, "Entry price and quantity must be positive.", max_loss
            )
        if proposal.risk_per_unit < self.config.min_stop_distance:
            return RiskDecision(
                False, "Stop distance is invalid or too small.", max_loss
            )
        proposed_loss = proposal.risk_per_unit * proposal.quantity
        if proposed_loss > max_loss:
            return RiskDecision(
                False, "Proposed loss exceeds per-trade limit.", max_loss
            )
        if mode == "sandbox":
            return RiskDecision(True, "Approved for sandbox broker.", max_loss)
        return RiskDecision(True, "Approved for simulation only.", max_loss)
