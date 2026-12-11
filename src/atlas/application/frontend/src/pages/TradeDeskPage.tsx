// ATLAS Application - Trade Desk Page
import { Panel, PanelHeader, EmptyState, Input, Label, Button, PageHeader, Badge, Alert } from "../components/ui";
import { api } from "../services/api";
import { useState } from "react";
import { ArrowRight, ShieldCheck } from "lucide-react";
import { cn } from "../lib/utils";

export function TradeDeskPage() {
  const [accountId, setAccountId] = useState("");
  const [symbol, setSymbol] = useState("");
  const [side, setSide] = useState("buy");
  const [quantity, setQuantity] = useState("");
  const [referencePrice, setReferencePrice] = useState("");
  const [stopLossPrice, setStopLossPrice] = useState("");
  const [takeProfitPrice, setTakeProfitPrice] = useState("");
  const [limitPrice, setLimitPrice] = useState("");
  const [rationale, setRationale] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState("");
  const [priceLoading, setPriceLoading] = useState(false);

  const fetchLivePrice = async () => {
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
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError("");
    setResult(null);
    try {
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
    } catch (err: any) {
      setError(err.message || "Order submission failed.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Execution" title="Trade Desk" description="Prepare and submit paper-trade proposals. All orders pass through RiskGate before execution." />

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <Panel className="xl:col-span-7">
          <PanelHeader>
            <div>
              <h3 className="text-base font-semibold text-foreground">Order Entry</h3>
              <p className="mt-1 text-sm text-muted-foreground">Paper trading only. No live broker connectivity.</p>
            </div>
            <Badge variant="info">Paper mode</Badge>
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
          </form>
        </Panel>

        <Panel className="xl:col-span-5">
          <PanelHeader>
            <div>
              <h3 className="text-base font-semibold text-foreground">Order Result</h3>
              <p className="mt-1 text-sm text-muted-foreground">Execution response from the paper trading backend.</p>
            </div>
          </PanelHeader>
          {error && <Alert variant="destructive" title="Submission failed" description={error} />}
          {!error && !result && <EmptyState title="No order submitted" description="Complete the order form and submit to place a paper trade." />}
          {result && (
            <div className="space-y-3">
              <ResultRow label="Execution ID" value={<span className="mono text-xs text-slate-300">{result.execution_id}</span>} />
              <ResultRow label="Status" value={<Badge variant={String(result.status).toLowerCase().includes("reject") ? "destructive" : String(result.status).toLowerCase().includes("fill") || String(result.status).toLowerCase().includes("approv") ? "success" : "default"}>{result.status}</Badge>} />
              <ResultRow label="Order ID" value={<span className="mono text-xs text-slate-300">{result.order_id || "N/A"}</span>} />
              <ResultRow label="Risk Approved" value={<span className={cn("text-sm font-medium", result.risk_approved ? "text-emerald-300" : "text-red-300")}>{String(result.risk_approved)}</span>} />
              {result.risk_reason && <ResultRow label="Risk Reason" value={<span className="text-sm text-slate-300">{result.risk_reason}</span>} />}
              {result.rejection_reason && <ResultRow label="Rejection Reason" value={<span className="text-sm text-red-300">{result.rejection_reason}</span>} />}
            </div>
          )}
        </Panel>
      </div>
    </div>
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
