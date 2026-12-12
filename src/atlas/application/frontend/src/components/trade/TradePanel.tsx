// ATLAS Trade Planning Panel — paper/demo order planning via RiskGate.
// No live execution; submitted through /executions (paper engine + RiskGate).
"use client";
import { useCallback, useState } from "react";
import { Panel, PanelHeader, Badge, Input } from "../../components/ui";
import { Play, TrendingUp, TrendingDown, ShieldCheck, RefreshCw } from "lucide-react";
import { api } from "../../services/api";
import type { ExecutionResponse, OrderProposalRequest } from "../../types";

type Side = "buy" | "sell";

export interface TradePanelProps {
  symbol: string;
  currentPrice: number | null;
}

export function TradePanel({ symbol, currentPrice }: TradePanelProps) {
  const [side, setSide] = useState<Side>("buy");
  const [quantity, setQuantity] = useState("");
  const [orderType, setOrderType] = useState<"market" | "limit">("market");
  const [limitPrice, setLimitPrice] = useState("");
  const [stopLoss, setStopLoss] = useState("");
  const [takeProfit, setTakeProfit] = useState("");
  const [accountId, setAccountId] = useState("default");
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<ExecutionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const price = currentPrice ?? 0;
  const qty = parseFloat(quantity);
  const sl = parseFloat(stopLoss);
  const tp = parseFloat(takeProfit);
  const lp = parseFloat(limitPrice);

  const riskPerUnit = side === "buy" ? price - sl : sl - price;
  const rewardPerUnit = side === "buy" ? tp - price : price - tp;
  const totalRisk = qty > 0 && riskPerUnit > 0 ? qty * riskPerUnit : 0;
  const totalReward = qty > 0 && rewardPerUnit > 0 ? qty * rewardPerUnit : 0;
  const rr = totalRisk > 0 ? totalReward / totalRisk : 0;
  const validSl = sl > 0 && ((side === "buy" && sl < price) || (side === "sell" && sl > price));
  const validTp = tp > 0 && ((side === "buy" && tp > price) || (side === "sell" && tp < price));

  const handleSubmit = useCallback(async () => {
    setSubmitting(true);
    setError(null);
    setResult(null);
    try {
      const payload: OrderProposalRequest = {
        account_id: accountId,
        symbol,
        side,
        quantity: qty,
        order_type: orderType,
        reference_price: price,
        stop_loss_price: sl,
        ...(tp > 0 ? { take_profit_price: tp } : {}),
        ...(orderType === "limit" && lp > 0 ? { limit_price: lp } : {}),
        rationale: "trade_panel_paper_submission",
      };
      const res = await api.submitOrder(payload);
      setResult(res);
    } catch (e: any) {
      setError(e?.response?.data?.detail || e?.message || "Order submission failed");
    } finally {
      setSubmitting(false);
    }
  }, [symbol, side, qty, orderType, limitPrice, sl, tp, price, accountId]);

  if (!symbol) {
    return (
      <Panel className="p-4">
        <PanelHeader><h3 className="text-base font-semibold text-foreground">Trade Plan</h3></PanelHeader>
        <div className="text-xs text-muted-foreground">Select an instrument in the chart to plan a trade.</div>
      </Panel>
    );
  }

  return (
    <Panel className="p-4 space-y-4">
      <PanelHeader>
        <div className="flex items-center justify-between">
          <h3 className="text-base font-semibold text-foreground">Trade Plan (Paper)</h3>
          <Badge variant="outline">No live execution</Badge>
        </div>
        <p className="mt-1 text-xs text-muted-foreground">
          {symbol} · ref <span className="mono">{price.toFixed(4)}</span> · submits via RiskGate
        </p>
      </PanelHeader>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        <div className="flex items-center gap-2">
          <button onClick={() => setSide("buy")} className={`flex-1 py-2 rounded-lg text-xs font-semibold transition ${side === "buy" ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40" : "bg-white/[0.02] border-white/[0.06] text-slate-300 border"}`}>
            <TrendingUp size={14} className="mr-1" /> BUY
          </button>
          <button onClick={() => setSide("sell")} className={`flex-1 py-2 rounded-lg text-xs font-semibold transition ${side === "sell" ? "bg-red-500/20 text-red-300 border-red-500/40" : "bg-white/[0.02] border-white/[0.06] text-slate-300 border"}`}>
            <TrendingDown size={14} className="mr-1" /> SELL
          </button>
        </div>
        <div className="flex items-center gap-2">
          <label className="text-[10px] text-muted-foreground">Account</label>
          <Input
            value={accountId}
            onChange={(e) => setAccountId(e.target.value)}
            placeholder="default"
            className="h-8 text-xs"
          />
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        <div>
          <label className="text-[10px] text-muted-foreground block mb-1">Quantity</label>
          <Input
            type="number"
            value={quantity}
            onChange={(e) => setQuantity(e.target.value)}
            placeholder="0.01"
            className="h-8 text-xs"
          />
        </div>
        <div>
          <label className="text-[10px] text-muted-foreground block mb-1">Order type</label>
          <select
            value={orderType}
            onChange={(e) => setOrderType(e.target.value as "market" | "limit")}
            className="h-8 rounded-lg border border-white/[0.08] bg-[#0f1623] px-2 text-xs text-foreground outline-none"
          >
            <option value="market">Market</option>
            <option value="limit">Limit</option>
          </select>
        </div>
        {orderType === "limit" && (
          <div>
            <label className="text-[10px] text-muted-foreground block mb-1">Limit price</label>
            <Input type="number" value={limitPrice} onChange={(e) => setLimitPrice(e.target.value)} className="h-8 text-xs" />
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        <div>
          <label className="text-[10px] text-muted-foreground block mb-1">Stop-loss price</label>
          <Input type="number" value={stopLoss} onChange={(e) => setStopLoss(e.target.value)} className="h-8 text-xs" />
          <div className={`text-[10px] ${validSl ? "text-emerald-400" : "text-red-400"}`}>
            {side === "buy" ? sl < price ? "Below entry ✓" : "Must be below entry" : sl > price ? "Above entry ✓" : "Must be above entry"}
          </div>
        </div>
        <div>
          <label className="text-[10px] text-muted-foreground block mb-1">Take-profit price</label>
          <Input type="number" value={takeProfit} onChange={(e) => setTakeProfit(e.target.value)} className="h-8 text-xs" />
          <div className={`text-[10px] ${validTp ? "text-emerald-400" : "text-red-400"}`}>
            {side === "buy" ? tp > price ? "Above entry ✓" : "Must be above entry" : tp < price ? "Below entry ✓" : "Must be below entry"}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-xs">
        <div className="p-2 rounded-lg border border-white/[0.06] bg-white/[0.02]">
          <div className="text-[10px] text-muted-foreground">Risk (total)</div>
          <div className="text-red-400 font-mono text-sm">{totalRisk > 0 ? totalRisk.toFixed(2) : "—"}</div>
        </div>
        <div className="p-2 rounded-lg border border-white/[0.06] bg-white/[0.02]">
          <div className="text-[10px] text-muted-foreground">Reward (total)</div>
          <div className="text-emerald-400 font-mono text-sm">{totalReward > 0 ? totalReward.toFixed(2) : "—"}</div>
        </div>
        <div className="p-2 rounded-lg border border-white/[0.06] bg-white/[0.02]">
          <div className="text-[10px] text-muted-foreground">Risk : Reward</div>
          <div className={`font-mono text-sm ${rr > 1 ? "text-emerald-400" : rr > 0 ? "text-amber-400" : "text-slate-400"}`}>
            {rr > 0 ? rr.toFixed(2) : "—"}:1
          </div>
        </div>
      </div>

      <div className="pt-2">
        <button
          onClick={handleSubmit}
          disabled={submitting || qty <= 0 || price <= 0 || !validSl || !validTp || (orderType === "limit" && !lp)}
          className={`w-full py-2.5 rounded-lg text-xs font-semibold disabled:opacity-50 transition ${qty > 0 && price > 0 && validSl && validTp ? "bg-primary text-primary-foreground hover:bg-primary/90" : "bg-white/[0.03] border border-white/[0.08] text-slate-400"}`}
        >
          {submitting ? <RefreshCw size={16} className="mr-2 animate-spin" /> : <Play size={16} className="mr-2" />}
          Submit paper order
        </button>
        {error && <div className="mt-1 rounded bg-red-500/[0.1] border border-red-500/30 px-2 py-1 text-[10px] text-red-300">{error}</div>}
      </div>

      {result && (
        <div className="mt-2 p-2 rounded-lg border border-white/[0.08] bg-white/[0.02]">
          <div className="flex items-center gap-2 mb-1">
            <ShieldCheck size={14} className={result.risk_approved ? "text-emerald-400" : "text-red-400"} />
            <span className="text-[10px] font-semibold">{result.status}</span>
            <span className="ml-auto text-[10px] text-muted-foreground">{result.execution_id}</span>
          </div>
          {result.order_id && <div className="text-[10px] text-muted-foreground">Order: <span className="mono">{result.order_id}</span></div>}
          {result.risk_reason && <div className="text-[10px] text-muted-foreground">Risk: {result.risk_reason}</div>}
          {result.rejection_reason && <div className="text-[10px] text-red-400">Rejected: {result.rejection_reason}</div>}
        </div>
      )}
    </Panel>
  );
}
