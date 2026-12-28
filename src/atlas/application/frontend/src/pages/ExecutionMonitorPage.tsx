// ATLAS Application - Execution Monitor Page
// Real execution history from the paper engine and Whop + RiskGate decisions.
import { Panel, PanelHeader, EmptyState, PageHeader, StatCard, Badge, Input, Label, Alert } from "../components/ui";
import { api, newIdempotencyKey } from "../services/api";
import type { WhopTrade } from "../services/api";
import { Activity, CheckCircle2, Clock, RefreshCw, Trash2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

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

const WHOP_OPEN = new Set(["pending", "processing", "in_review"]);

export function ExecutionMonitorPage() {
  const [accountId, setAccountId] = useState("default");
  const [venue, setVenue] = useState<"paper" | "whop">("paper");
  const [executions, setExecutions] = useState<Execution[]>([]);
  const [whopTrades, setWhopTrades] = useState<WhopTrade[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [canceling, setCanceling] = useState<Set<string>>(new Set());

  const statusColor = (status: string) => {
    const s = status.toLowerCase();
    if (s.includes("reject") || s.includes("failed")) return "destructive";
    if (s.includes("fill") || s.includes("completed")) return "success";
    if (s.includes("approv") || s.includes("pending") || s.includes("processing")) return "warning";
    if (s.includes("cancel")) return "outline";
    return "default";
  };

  const loadExecutions = useCallback(async () => {
    if (venue === "whop") {
      setLoading(true);
      try {
        const res = await api.getWhopBrokerOrders({ first: 100 });
        setWhopTrades(res.data || []);
      } catch (e: any) {
        setError(e?.message || "Unable to load Whop executions.");
      } finally {
        setLoading(false);
      }
      return;
    }
    if (!accountId.trim()) return;
    setLoading(true);
    try {
      const res = await api.listExecutions(accountId);
      setExecutions((res || []) as Execution[]);
    } catch {
      // keep existing
    } finally {
      setLoading(false);
    }
  }, [accountId, venue]);

  useEffect(() => {
    void loadExecutions();
  }, [loadExecutions]);

  // Auto-refresh every 10s
  useEffect(() => {
    const id = setInterval(() => void loadExecutions(), 10_000);
    return () => clearInterval(id);
  }, [loadExecutions]);

  const handleWhopCancel = async (tradeId: string) => {
    setCanceling((prev) => new Set([...prev, tradeId]));
    setError("");
    try {
      await api.cancelWhopBrokerOrder(tradeId, newIdempotencyKey("whop_cancel"));
      await loadExecutions();
    } catch (e: any) {
      setError(e?.message || "Whop cancel failed.");
    } finally {
      setCanceling((prev) => {
        const n = new Set(prev);
        n.delete(tradeId);
        return n;
      });
    }
  };

  const totalOrders = venue === "whop" ? whopTrades.length : executions.length;
  const totalFills = venue === "whop"
    ? whopTrades.filter((t) => t.status === "completed").length
    : executions.filter((e) => e.status.toLowerCase().includes("fill")).length;
  const cancelled = venue === "whop"
    ? whopTrades.filter((t) => t.status === "cancelled").length
    : executions.filter((e) => e.status.toLowerCase().includes("cancel")).length;
  const rejected = venue === "whop"
    ? whopTrades.filter((t) => t.status === "failed").length
    : executions.filter((e) => e.status.toLowerCase().includes("reject") || e.status.toLowerCase().includes("failed")).length;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Execution"
        title="Execution Monitor"
        description="Track orders, fills, and execution quality across paper and live Whop venues."
      />

      <div className="flex flex-wrap items-center gap-3">
        <div className="inline-flex rounded-lg border border-white/[0.08] bg-[#0f1623] p-0.5 text-[11px]">
          {(["paper", "whop"] as const).map((v) => (
            <button
              key={v}
              onClick={() => { setError(""); setVenue(v); }}
              className={`rounded-md px-3 py-1 capitalize transition ${venue === v ? "bg-electric-blue/20 text-electric-blue" : "text-muted-foreground hover:text-foreground"}`}
            >
              {v}
            </button>
          ))}
        </div>
        {venue === "paper" && (
          <>
            <Label>Account</Label>
            <Input value={accountId} onChange={(e) => setAccountId(e.target.value)} className="w-40" />
          </>
        )}
      </div>

      {error && <Alert variant="destructive" title="Error" description={error} />}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard title="Total Orders" value={String(totalOrders)} subtitle="Submitted orders" icon={<Activity size={18} />} />
        <StatCard title="Total Fills" value={String(totalFills)} subtitle="Completed fills" icon={<CheckCircle2 size={18} />} />
        <StatCard title="Cancelled" value={String(cancelled)} subtitle="Cancelled orders" icon={<Clock size={18} />} />
        <StatCard title="Rejected" value={String(rejected)} subtitle="RiskGate / submission rejections" icon={<Trash2 size={18} />} />
      </div>

      <Panel>
        <PanelHeader>
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-foreground">Execution History</h3>
              <p className="mt-1 text-sm text-muted-foreground">
                {venue === "whop" ? "Live Whop trade lifecycle (orders, deposits, withdrawals and cancellations)." : "Order lifecycle and fill outcomes."}
              </p>
            </div>
            <button
              onClick={() => void loadExecutions()}
              disabled={loading}
              className="h-8 rounded-lg border border-white/[0.08] bg-[#0f1623] px-2 text-[10px] text-foreground disabled:opacity-50"
            >
              <RefreshCw size={12} className={loading ? "animate-spin" : ""} />
            </button>
          </div>
        </PanelHeader>
        {loading && totalOrders === 0 && (
          <div className="p-4 flex items-center justify-center text-xs text-muted-foreground">Loading…</div>
        )}
        {!loading && totalOrders === 0 && (
          <EmptyState
            title="No executions"
            description={venue === "whop" ? "Submit an order in the Whop tab of Trade Desk to track it here." : "Submit a paper order through the Trade Desk to see execution history here."}
          />
        )}
        {venue === "whop" ? (
          !loading && whopTrades.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-left text-[10px] text-muted-foreground border-b border-white/[0.06]">
                    <th className="pb-2">Time</th>
                    <th className="pb-2">Type</th>
                    <th className="pb-2">Market</th>
                    <th className="pb-2">Side</th>
                    <th className="pb-2">Status</th>
                    <th className="pb-2 text-right">Notional / Size</th>
                    <th className="pb-2 text-right">Trade ID</th>
                    <th className="pb-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody>
                  {whopTrades.map((t) => (
                    <tr key={t.id} className="border-b border-white/[0.04] hover:bg-white/[0.02]">
                      <td className="py-2.5 text-xs mono text-slate-300">{t.created_at ? new Date(t.created_at).toLocaleString() : "—"}</td>
                      <td className="py-2.5 text-xs text-foreground">{t.type}</td>
                      <td className="py-2.5 text-xs text-foreground">{t.market || "—"}</td>
                      <td className="py-2.5 text-xs">
                        <span className={`font-medium ${t.side === "buy" ? "text-emerald-400" : "text-red-400"}`}>
                          {String(t.side || "—").toUpperCase()}
                        </span>
                      </td>
                      <td className="py-2.5 text-xs"><Badge variant={statusColor(t.status)}>{t.status}</Badge></td>
                      <td className="py-2.5 text-xs mono text-right text-slate-400">{t.notional || t.size || t.amount || "—"}</td>
                      <td className="py-2.5 text-xs mono text-right text-slate-400">{t.id.slice(0, 12)}…</td>
                      <td className="py-2.5 text-right">
                        {WHOP_OPEN.has(t.status) && t.type === "order" ? (
                          <button
                            onClick={() => void handleWhopCancel(t.id)}
                            disabled={canceling.has(t.id)}
                            className="inline-flex h-7 items-center gap-1 rounded-lg border border-red-500/30 px-2 text-[10px] text-red-300 disabled:opacity-50 hover:bg-red-500/[0.1]"
                          >
                            <Trash2 size={10} /> Cancel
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
          )
        ) : (
          !loading && executions.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-left text-[10px] text-muted-foreground border-b border-white/[0.06]">
                    <th className="pb-2">Time</th>
                    <th className="pb-2">Symbol</th>
                    <th className="pb-2">Side</th>
                    <th className="pb-2">Status</th>
                    <th className="pb-2 text-right">Order ID</th>
                    <th className="pb-2 text-right">Risk</th>
                  </tr>
                </thead>
                <tbody>
                  {executions
                    .slice()
                    .sort((a, b) => (b.created_at || "").localeCompare(a.created_at || ""))
                    .map((e) => (
                      <tr key={e.execution_id} className="border-b border-white/[0.04] hover:bg-white/[0.02]">
                        <td className="py-2.5 text-xs mono text-slate-300">{new Date(e.created_at).toLocaleTimeString()}</td>
                        <td className="py-2.5 text-xs text-foreground">{e.symbol}</td>
                        <td className="py-2.5 text-xs">
                          <span className={`font-medium ${e.side === "buy" ? "text-emerald-400" : "text-red-400"}`}>
                            {e.side.toUpperCase()}
                          </span>
                        </td>
                        <td className="py-2.5 text-xs"><Badge variant={statusColor(e.status)}>{e.status}</Badge></td>
                        <td className="py-2.5 text-xs mono text-right text-slate-400">{e.order_id ? e.order_id.slice(0, 12) + "…" : "—"}</td>
                        <td className="py-2.5 text-right text-xs">
                          {e.risk_approved === true ? (
                            <span className="text-emerald-400">Approved</span>
                          ) : e.risk_approved === false ? (
                            <span className="text-red-400">Rejected</span>
                          ) : (
                            <span className="text-slate-500">—</span>
                          )}
                          {e.risk_reason && <div className="text-[10px] text-slate-400">{e.risk_reason}</div>}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          )
        )}
      </Panel>
    </div>
  );
}
