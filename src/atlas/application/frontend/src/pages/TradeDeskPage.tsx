// ATLAS Application - Trade Desk Page
// Paper-trade order entry + order management (submit / track / cancel via RiskGate).
import { Panel, PanelHeader, EmptyState, Input, Label, Button, PageHeader, Badge, Alert } from "../components/ui";
import { api } from "../services/api";
import type { ExecutionResponse } from "../types";
import { useCallback, useEffect, useState } from "react";
import { ArrowRight, ShieldCheck, Trash2, RefreshCw, Clock, Calculator, Server, Wallet } from "lucide-react";
import { cn } from "../lib/utils";

type Execution = {
  execution_id: string;
  proposal_id: string;
  symbol: string;
  side: string;
  status: string;
  order_id: string | null;
  risk_approved: boolean | null;
  risk_reason: string | null;
  created_at: string;
};

const OPEN_STATUSES = new Set(["RECEIVED", "APPROVED", "ORDER_ACCEPTED", "ORDER_PARTIALLY_FILLED", "RECONCILIATION_REQUIRED"]);

export function TradeDeskPage() {
  const [accountId, setAccountId] = useState("default");
  const [symbol, setSymbol] = useState("");
  const [side, setSide] = useState("buy");
  const [quantity, setQuantity] = useState("");
  const [referencePrice, setReferencePrice] = useState("");
  const [stopLossPrice, setStopLossPrice] = useState("");
  const [takeProfitPrice, setTakeProfitPrice] = useState("");
  const [limitPrice, setLimitPrice] = useState("");
  const [rationale, setRationale] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<ExecutionResponse | null>(null);
  const [error, setError] = useState("");
  const [priceLoading, setPriceLoading] = useState(false);

  // Order management state
  const [executions, setExecutions] = useState<Execution[]>([]);
  const [ordersLoading, setOrdersLoading] = useState(false);
  const [canceling, setCanceling] = useState<Set<string>>(new Set());

  // Elite parity G4: Paper vs. Sandbox broker routing.
  const [route, setRoute] = useState<"paper" | "sandbox">("paper");
  const [brokerStatus, setBrokerStatus] = useState<{
    paper_trading: string;
    sandbox_broker: string;
    brokers: Array<{ name: string; available: boolean; reason: string | null; base_url: string | null }>;
  } | null>(null);
  const [positions, setPositions] = useState<Array<Record<string, any>>>([]);
  const [sandboxResult, setSandboxResult] = useState<Record<string, any> | null>(null);

  const fetchLivePrice = useCallback(async () => {
    if (!symbol.trim()) return;
    setPriceLoading(true);
    try {
      const inst = await api.listInstruments();
      const match = inst.instruments.find(
        (i) => i.symbol.toLowerCase() === symbol.trim().toLowerCase() || i.canonical_id.toLowerCase() === symbol.trim().toLowerCase()
      );
      if (!match) throw new Error("Symbol not found in market instruments");
      const ov = await api.getMarketOverview(match.canonical_id);
      setReferencePrice(String(ov.overview.last_price));
      if (!accountId) setAccountId("default");
    } catch (e: any) {
      setError(e?.message || "Could not fetch live price");
    } finally {
      setPriceLoading(false);
    }
  }, [symbol, accountId]);

  const loadExecutions = useCallback(async () => {
    if (!accountId.trim()) return;
    setOrdersLoading(true);
    try {
      const res = await api.listExecutions(accountId);
      setExecutions((res || []) as Execution[]);
    } catch {
      // Keep existing list on transient error
    } finally {
      setOrdersLoading(false);
    }
  }, [accountId]);

  const loadBrokerStatus = useCallback(async () => {
    try {
      setBrokerStatus(await api.getBrokerStatus());
    } catch {
      // Keep null if endpoint is unavailable.
    }
  }, []);

  const loadPositions = useCallback(async () => {
    if (!accountId.trim()) return;
    try {
      const res: any = await api.listPositions(accountId);
      setPositions((res?.positions ?? []) as Array<Record<string, any>>);
    } catch {
      // Keep existing on transient error.
    }
  }, [accountId]);

  useEffect(() => {
    void loadExecutions();
  }, [accountId, loadExecutions]);

  useEffect(() => {
    void loadBrokerStatus();
    void loadPositions();
  }, [accountId, loadBrokerStatus, loadPositions]);

  // Auto-refresh order list every 10s so fills/cancels are reflected.
  useEffect(() => {
    const id = setInterval(() => void loadExecutions(), 10_000);
    return () => clearInterval(id);
  }, [loadExecutions]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError("");
    setResult(null);
    setSandboxResult(null);
    try {
      if (route === "paper") {
        const res = await api.submitOrder({
          account_id: accountId,
          symbol,
          side: side as "buy" | "sell",
          quantity: parseFloat(quantity),
          reference_price: parseFloat(referencePrice),
          stop_loss_price: parseFloat(stopLossPrice),
          take_profit_price: takeProfitPrice ? parseFloat(takeProfitPrice) : undefined,
          limit_price: limitPrice ? parseFloat(limitPrice) : undefined,
          rationale,
        });
        setResult(res);
        await loadExecutions();
        await loadPositions();
      } else {
        // Sandbox broker: routed through RiskGate (mode="sandbox") on the
        // backend; broker.place_order is only called if the gate approves.
        const entry = referencePrice ? parseFloat(referencePrice) : undefined;
        const stop = stopLossPrice
          ? parseFloat(stopLossPrice)
          : entry !== undefined
          ? entry * 0.999
          : undefined;
        const res = await api.submitBrokerOrder({
          account_id: accountId,
          symbol,
          side,
          quantity: parseFloat(quantity),
          entry_price: entry,
          limit_price: limitPrice ? parseFloat(limitPrice) : undefined,
          stop_loss_price: stop,
          reference_price: entry,
        });
        setSandboxResult(res);
        if (!res.submitted) setError(res.reason || "Order was not submitted to the broker.");
        await loadBrokerStatus();
        await loadPositions();
      }
    } catch (err: any) {
      setError(err.message || "Order submission failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async (executionId: string) => {
    setCanceling((prev) => new Set([...prev, executionId]));
    try {
      await api.cancelOrder(executionId);
      await loadExecutions();
      // Clear any stale result referencing this execution
      if (result?.execution_id === executionId) setResult(null);
    } catch (err: any) {
      setError(err.message || "Cancel failed.");
    } finally {
      setCanceling((prev) => {
        const n = new Set(prev);
        n.delete(executionId);
        return n;
      });
    }
  };

  const statusColor = (status: string) => {
    const s = status.toLowerCase();
    if (s.includes("reject") || s.includes("failed")) return "destructive";
    if (s.includes("fill")) return "success";
    if (s.includes("approv")) return "default";
    if (s.includes("cancel")) return "outline";
    return "default";
  };

  const isOpen = (status: string) => OPEN_STATUSES.has(status.toUpperCase());

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Execution"
        title="Trade Desk"
        description="Prepare, submit, and manage paper-trade orders. All orders pass through RiskGate before execution."
      />

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Order Entry */}
        <Panel className="xl:col-span-7">
          <PanelHeader>
            <div>
              <h3 className="text-base font-semibold text-foreground">Order Entry</h3>
              <p className="mt-1 text-sm text-muted-foreground">
                {route === "paper"
                  ? "Paper simulation — fills, fees and slippage modeled locally."
                  : "Sandbox broker — order is risk-gated then routed to a configured sandbox adapter."}
              </p>
            </div>
            <div className="inline-flex rounded-lg border border-white/[0.08] bg-[#0f1623] p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setRoute("paper")}
                className={`rounded-md px-2.5 py-1 transition ${route === "paper" ? "bg-electric-blue/20 text-electric-blue" : "text-muted-foreground hover:text-foreground"}`}
              >
                Paper
              </button>
              <button
                type="button"
                onClick={() => setRoute("sandbox")}
                className={`rounded-md px-2.5 py-1 transition ${route === "sandbox" ? "bg-electric-blue/20 text-electric-blue" : "text-muted-foreground hover:text-foreground"}`}
              >
                Sandbox
              </button>
            </div>
          </PanelHeader>
          <form onSubmit={handleSubmit} className="space-y-4">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div><Label>Account ID</Label><Input placeholder="e.g. default" value={accountId} onChange={(e) => setAccountId(e.target.value)} /></div>
              <div><Label>Symbol</Label><Input placeholder="e.g. EUR/USD" value={symbol} onChange={(e) => setSymbol(e.target.value)} /></div>
            </div>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              <div>
                <Label>Side</Label>
                <select value={side} onChange={(e) => setSide(e.target.value)} className="flex h-10 w-full rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 py-2 text-sm text-foreground outline-none focus:border-electric-blue/40">
                  <option value="buy">Buy</option>
                  <option value="sell">Sell</option>
                </select>
              </div>
              <div><Label>Quantity</Label><Input type="number" placeholder="100" value={quantity} onChange={(e) => setQuantity(e.target.value)} /></div>
              <div>
                <div className="flex items-center justify-between gap-2">
                  <Label>Reference Price</Label>
                  <button type="button" onClick={() => void fetchLivePrice()} className="text-[11px] text-electric-blue hover:underline disabled:opacity-50" disabled={priceLoading || !symbol.trim()}>
                    {priceLoading ? "Fetching..." : "Use live price"}
                  </button>
                </div>
                <Input type="number" step="any" placeholder="Live market price" value={referencePrice} onChange={(e) => setReferencePrice(e.target.value)} />
              </div>
            </div>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              <div><Label>Stop Loss</Label><Input type="number" step="any" placeholder="99.00" value={stopLossPrice} onChange={(e) => setStopLossPrice(e.target.value)} /></div>
              <div><Label>Take Profit (optional)</Label><Input type="number" step="any" placeholder="102.00" value={takeProfitPrice} onChange={(e) => setTakeProfitPrice(e.target.value)} /></div>
              <div><Label>Limit Price (optional)</Label><Input type="number" step="any" placeholder="Optional" value={limitPrice} onChange={(e) => setLimitPrice(e.target.value)} /></div>
            </div>
            <div><Label>Rationale</Label><Input placeholder="Reason for this trade..." value={rationale} onChange={(e) => setRationale(e.target.value)} /></div>

            <div className="flex items-center justify-between gap-4 border-t border-white/[0.06] pt-4">
              <div className="flex items-center gap-2 text-xs text-muted-foreground"><ShieldCheck size={14} className="text-electric-blue" /> RiskGate review required before execution.</div>
              <Button type="submit" disabled={submitting || !accountId || !symbol || !quantity || !referencePrice || !stopLossPrice}>
                {submitting ? "Submitting..." : <><ArrowRight size={15} /> Submit Order</>}
              </Button>
            </div>
            {route === "sandbox" && brokerStatus && (
              <div className="flex flex-wrap items-center gap-2 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-xs">
                <Server size={13} className="text-electric-blue" />
                <span className="text-muted-foreground">Sandbox:</span>
                <Badge variant={brokerStatus.sandbox_broker === "available" ? "success" : "outline"}>{brokerStatus.sandbox_broker}</Badge>
                <span className="text-muted-foreground">{brokerStatus.brokers.length} adapter(s) configured</span>
              </div>
            )}
            {sandboxResult && (
              <div className="space-y-1 rounded-lg border border-white/[0.06] bg-white/[0.02] p-3 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-foreground">Sandbox submission</span>
                  <Badge variant={sandboxResult.submitted ? "success" : "destructive"}>{sandboxResult.submitted ? "submitted" : "not submitted"}</Badge>
                </div>
                <div className="text-muted-foreground">Reason: {sandboxResult.reason || "—"}</div>
                <div className="text-muted-foreground">
                  RiskGate: {sandboxResult.risk_approved ? "approved" : "blocked"}
                  {sandboxResult.risk_reason ? ` (${sandboxResult.risk_reason})` : ""}
                </div>
                {sandboxResult.order && (
                  <div className="text-muted-foreground">
                    Broker order id: <span className="mono">{sandboxResult.order.id}</span> · {String(sandboxResult.order.broker ?? "")}
                  </div>
                )}
              </div>
            )}
          </form>
        </Panel>

        {/* Order Management */}
        <Panel className="xl:col-span-5">
          <PanelHeader>
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-base font-semibold text-foreground">Order Management</h3>
                <p className="mt-1 text-sm text-muted-foreground">Track and cancel open paper orders.</p>
              </div>
              <div className="flex items-center gap-1">
                <button
                  onClick={() => void loadExecutions()}
                  disabled={ordersLoading}
                  className="h-8 rounded-lg border border-white/[0.08] bg-[#0f1623] px-2 text-[10px] text-foreground disabled:opacity-50"
                >
                  <RefreshCw size={12} className={ordersLoading ? "animate-spin" : ""} />
                </button>
              </div>
            </div>
          </PanelHeader>
          {error && <Alert variant="destructive" title="Error" description={error} />}
          {!error && executions.length === 0 && (
            <EmptyState title="No orders" description="Submit an order above to see it tracked here." />
          )}
          {!error && executions.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-left text-[10px] text-muted-foreground border-b border-white/[0.06]">
                    <th className="pb-2">ID</th>
                    <th className="pb-2">Symbol</th>
                    <th className="pb-2">Side</th>
                    <th className="pb-2">Status</th>
                    <th className="pb-2 text-right">Order ID</th>
                    <th className="pb-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody>
                  {executions.map((e) => (
                    <tr
                      key={e.execution_id}
                      className="border-b border-white/[0.04] hover:bg-white/[0.02] group"
                    >
                      <td className="py-2.5 text-xs mono text-slate-300">{e.execution_id.slice(0, 12)}…</td>
                      <td className="py-2.5 text-xs text-foreground">{e.symbol}</td>
                      <td className="py-2.5 text-xs">
                        <span className={`font-medium ${e.side === "buy" ? "text-emerald-400" : "text-red-400"}`}>
                          {e.side.toUpperCase()}
                        </span>
                      </td>
                      <td className="py-2.5 text-xs">
                        <Badge variant={statusColor(e.status)}>{e.status}</Badge>
                      </td>
                      <td className="py-2.5 text-xs mono text-right text-slate-400">{e.order_id ? e.order_id.slice(0, 12) + "…" : "—"}</td>
                      <td className="py-2.5 text-right">
                        {isOpen(e.status) ? (
                          <button
                            onClick={() => handleCancel(e.execution_id)}
                            disabled={canceling.has(e.execution_id)}
                            className="inline-flex h-7 items-center gap-1 rounded-lg border border-red-500/30 px-2 text-[10px] text-red-300 disabled:opacity-50 hover:bg-red-500/[0.1]"
                          >
                            {canceling.has(e.execution_id) ? <Trash2 size={10} className="animate-spin" /> : <Trash2 size={10} />}
                            Cancel
                          </button>
                        ) : (
                          <span className="text-[10px] text-slate-500">—</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>

      {/* Elite parity G4: Broker routing + open positions */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <Panel>
          <PanelHeader>
            <div className="flex items-center gap-2"><Server size={16} /><h3 className="text-base font-semibold text-foreground">Broker routing</h3></div>
            <button onClick={() => void loadBrokerStatus()} className="text-[10px] text-electric-blue hover:underline">refresh</button>
          </PanelHeader>
          {!brokerStatus ? (
            <EmptyState title="No broker status" description="Broker status endpoint is unavailable." />
          ) : (
            <div className="space-y-2">
              <div className="flex items-center gap-2 text-xs">
                <Badge variant={brokerStatus.paper_trading === "available" ? "success" : "outline"}>paper: {brokerStatus.paper_trading}</Badge>
                <Badge variant={brokerStatus.sandbox_broker === "available" ? "success" : "outline"}>sandbox: {brokerStatus.sandbox_broker}</Badge>
              </div>
              {brokerStatus.brokers.length === 0 ? (
                <p className="text-xs text-muted-foreground">No sandbox broker adapters configured. Set the ATLAS_KRAKEN_* / ATLAS_COINBASE_* env contract to enable.</p>
              ) : (
                <ul className="space-y-1.5">
                  {brokerStatus.brokers.map((b) => (
                    <li key={b.name} className="flex items-center justify-between rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-xs">
                      <div className="flex items-center gap-2">
                        <span className={`h-1.5 w-1.5 rounded-full ${b.available ? "bg-emerald-400" : "bg-slate-500"}`} />
                        <span className="font-medium text-foreground">{b.name}</span>
                      </div>
                      <span className="text-muted-foreground">{b.available ? b.base_url : b.reason || "unconfigured"}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </Panel>

        <Panel>
          <PanelHeader>
            <div className="flex items-center gap-2"><Wallet size={16} /><h3 className="text-base font-semibold text-foreground">Open positions</h3></div>
            <button onClick={() => void loadPositions()} className="text-[10px] text-electric-blue hover:underline">refresh</button>
          </PanelHeader>
          {positions.length === 0 ? (
            <EmptyState title="No open positions" description={`Account "${accountId}" has no open positions.`} />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-white/[0.06] text-left text-[10px] uppercase tracking-[0.08em] text-muted-foreground">
                    <th className="pb-2">Symbol</th><th className="pb-2">Side</th><th className="pb-2 text-right">Qty</th>
                    <th className="pb-2 text-right">Entry</th><th className="pb-2 text-right">Mark</th><th className="pb-2 text-right">uPnL</th>
                  </tr>
                </thead>
                <tbody>
                  {positions.map((p, i) => (
                    <tr key={String(p.position_id ?? p.symbol ?? i)} className="border-b border-white/[0.04]">
                      <td className="py-2 text-xs font-medium text-foreground">{p.symbol ?? "—"}</td>
                      <td className="py-2 text-xs"><span className={p.side === "sell" ? "text-red-400" : "text-emerald-400"}>{String(p.side ?? "—").toUpperCase()}</span></td>
                      <td className="py-2 text-right mono text-slate-300">{p.quantity ?? "—"}</td>
                      <td className="py-2 text-right mono text-slate-300">{p.entry_price ?? "—"}</td>
                      <td className="py-2 text-right mono text-slate-300">{p.mark_price ?? "—"}</td>
                      <td className={`py-2 text-right mono ${(p.unrealized_pnl ?? 0) >= 0 ? "text-emerald-400" : "text-red-400"}`}>{p.unrealized_pnl ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>

      {/* Position Sizing Calculator */}
      <PositionSizeCalculator />

      {/* Last submission result */}
      {result && (
        <Panel className="mt-4 p-4 rounded-lg border border-white/[0.06] bg-white/[0.02]">
          <PanelHeader>
            <div className="flex items-center gap-2"><Clock size={14} /><h3 className="text-base font-semibold text-foreground">Last Submission Result</h3></div>
          </PanelHeader>
          <div className="space-y-2">
            <ResultRow label="Execution ID" value={<span className="mono text-xs text-slate-300">{result.execution_id}</span>} />
            <ResultRow label="Status" value={<Badge variant={statusColor(result.status)}>{result.status}</Badge>} />
            <ResultRow label="Order ID" value={<span className="mono text-xs text-slate-300">{result.order_id || "N/A"}</span>} />
            <ResultRow label="Risk Approved" value={<span className={cn("text-sm font-medium", result.risk_approved ? "text-emerald-300" : "text-red-300")}>{String(result.risk_approved)}</span>} />
            {result.risk_reason && <ResultRow label="Risk Reason" value={<span className="text-sm text-slate-300">{result.risk_reason}</span>} />}
            {result.rejection_reason && <ResultRow label="Rejection Reason" value={<span className="text-sm text-red-300">{result.rejection_reason}</span>} />}
          </div>
        </Panel>
      )}
    </div>
  );
}

/* ===== Position Sizing Calculator ===== */
function PositionSizeCalculator() {
  const [equity, setEquity] = useState("10000");
  const [riskPct, setRiskPct] = useState("1");
  const [entryPrice, setEntryPrice] = useState("");
  const [stopLoss, setStopLoss] = useState("");
  const [takeProfit, setTakeProfit] = useState("");

  const equityNum = parseFloat(equity) || 0;
  const riskPctNum = parseFloat(riskPct) || 0;
  const entryNum = parseFloat(entryPrice) || 0;
  const stopNum = parseFloat(stopLoss) || 0;
  const tpNum = parseFloat(takeProfit) || 0;

  const riskAmount = equityNum * (riskPctNum / 100);
  const priceDiff = Math.abs(entryNum - stopNum);
  const quantity = priceDiff > 0 ? riskAmount / priceDiff : 0;
  const totalCost = quantity * entryNum;
  const rr = tpNum > 0 && entryNum > 0 && stopNum > 0
    ? Math.abs(tpNum - entryNum) / Math.abs(entryNum - stopNum)
    : 0;

  const side = entryNum > 0 && stopNum > 0 && entryNum > stopNum ? "buy" : entryNum > 0 && stopNum > 0 && entryNum < stopNum ? "sell" : "";

  return (
    <Panel className="p-0">
      <PanelHeader>
        <div className="flex items-center gap-2">
          <Calculator size={16} />
          <h3 className="text-base font-semibold text-foreground">Position Size Calculator</h3>
        </div>
        <p className="mt-1 text-xs text-muted-foreground">Calculate how much to buy based on account risk and stop-loss.</p>
      </PanelHeader>
      <div className="p-4 space-y-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <Label>Account Equity</Label>
          <Input type="number" step="any" value={equity} onChange={(e) => setEquity(e.target.value)} placeholder="10000" />
        </div>
        <div>
          <Label>Risk % of Equity</Label>
          <Input type="number" step="0.1" value={riskPct} onChange={(e) => setRiskPct(e.target.value)} placeholder="1" />
        </div>
        <div className="col-span-2 sm:col-span-1">
          <Label>Entry Price</Label>
          <Input type="number" step="any" value={entryPrice} onChange={(e) => setEntryPrice(e.target.value)} placeholder="e.g. 50000" />
        </div>
        <div className="col-span-2 sm:col-span-1">
          <Label>Stop Loss Price</Label>
          <Input type="number" step="any" value={stopLoss} onChange={(e) => setStopLoss(e.target.value)} placeholder="e.g. 49000" />
        </div>
        <div className="col-span-2 sm:col-span-1">
          <Label>Take Profit (optional)</Label>
          <Input type="number" step="any" value={takeProfit} onChange={(e) => setTakeProfit(e.target.value)} placeholder="e.g. 52000" />
        </div>
      </div>
      <div className="p-4 rounded-lg border border-white/[0.06] bg-white/[0.02]">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-muted-foreground uppercase tracking-[0.14em]">Position Size</span>
          <span className="text-sm font-mono text-emerald-400">{quantity.toFixed(4)}</span>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-2">
            <div className="text-[10px] text-muted-foreground">Risk Amount</div>
            <div className="text-red-400 font-mono text-sm">-{riskAmount.toFixed(2)}</div>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-2">
            <div className="text-[10px] text-muted-foreground">Total Cost</div>
            <div className="font-mono text-sm">{totalCost.toFixed(2)}</div>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-2">
            <div className="text-[10px] text-muted-foreground">Risk / Reward</div>
            <div className={cn("font-mono text-sm", rr > 1 ? "text-emerald-400" : rr > 0 ? "text-amber-400" : "text-slate-400")}>
              {rr > 0 ? rr.toFixed(2) : "—"}:1
            </div>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-2">
            <div className="text-[10px] text-muted-foreground">Side</div>
            <div className={`font-mono text-sm ${side === "buy" ? "text-emerald-400" : side === "sell" ? "text-red-400" : "text-slate-400"}`}>
              {side.toUpperCase() || "—"}
            </div>
          </div>
        </div>
        {quantity > 0 && entryNum > 0 && stopNum > 0 && (
          <div className="mt-3 p-3 rounded-lg border border-white/[0.06] bg-white/[0.02]">
            <div className="text-xs text-muted-foreground">Plan: Buy {quantity.toFixed(4)} units at {entryNum.toFixed(2)}, stop at {stopNum.toFixed(2)}. Risking {riskAmount.toFixed(2)} ({riskPctNum}% of {equityNum.toFixed(2)} equity).</div>
          </div>
        )}
      </div>
    </Panel>
  );
}

function ResultRow({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-4 border-b border-white/[0.05] py-2.5 last:border-0">
      <span className="text-sm text-muted-foreground">{label}</span>
      <div className="text-right">{value}</div>
    </div>
  );
}
