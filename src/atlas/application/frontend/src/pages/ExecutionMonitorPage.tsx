// ATLAS Application - Execution Monitor Page
// Real execution history from the paper engine + RiskGate decisions.
import { Panel, PanelHeader, EmptyState, PageHeader, StatCard, Badge, Input, Label } from "../components/ui";
import { api } from "../services/api";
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

export function ExecutionMonitorPage() {
  const [accountId, setAccountId] = useState("default");
  const [executions, setExecutions] = useState<Execution[]>([]);
  const [loading, setLoading] = useState(false);

  const statusColor = (status: string) => {
    const s = status.toLowerCase();
    if (s.includes("reject") || s.includes("failed")) return "destructive";
    if (s.includes("fill")) return "success";
    if (s.includes("approv")) return "default";
    if (s.includes("cancel")) return "outline";
    return "default";
  };

  const loadExecutions = useCallback(async () => {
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
  }, [accountId]);

  useEffect(() => {
    void loadExecutions();
  }, [accountId, loadExecutions]);

  // Auto-refresh every 10s
  useEffect(() => {
    const id = setInterval(() => void loadExecutions(), 10_000);
    return () => clearInterval(id);
  }, [loadExecutions]);

  const totalOrders = executions.length;
  const totalFills = executions.filter((e) => e.status.toLowerCase().includes("fill")).length;
  const cancelled = executions.filter((e) => e.status.toLowerCase().includes("cancel")).length;
  const rejected = executions.filter((e) => e.status.toLowerCase().includes("reject") || e.status.toLowerCase().includes("failed")).length;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Execution"
        title="Execution Monitor"
        description="Track orders, fills, slippage, fees, and execution quality across paper-trading activity."
      />

      <div className="flex items-center gap-3">
        <Label>Account</Label>
        <Input value={accountId} onChange={(e) => setAccountId(e.target.value)} className="w-40" />
      </div>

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
              <p className="mt-1 text-sm text-muted-foreground">Order lifecycle and fill outcomes.</p>
            </div>
            <button
              onClick={() => void loadExecutions()}
              disabled={loading}
              className="h-8 rounded-lg border border-white/[0.08] bg-[#0f1623] px-2 text-[10px] text-foreground disabled:opacity-50"
            >
              <RefreshCwIcon size={12} className={loading ? "animate-spin" : ""} />
            </button>
          </div>
        </PanelHeader>
        {loading && executions.length === 0 && (
          <div className="p-4 flex items-center justify-center text-xs text-muted-foreground">Loading…</div>
        )}
        {!loading && executions.length === 0 && (
          <EmptyState title="No executions" description="Submit a paper order through the Trade Desk to see execution history here." />
        )}
        {!loading && executions.length > 0 && (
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
                    <tr
                      key={e.execution_id}
                      className="border-b border-white/[0.04] hover:bg-white/[0.02]"
                    >
                      <td className="py-2.5 text-xs mono text-slate-300">
                        {new Date(e.created_at).toLocaleTimeString()}
                      </td>
                      <td className="py-2.5 text-xs text-foreground">{e.symbol}</td>
                      <td className="py-2.5 text-xs">
                        <span className={`font-medium ${e.side === "buy" ? "text-emerald-400" : "text-red-400"}`}>
                          {e.side.toUpperCase()}
                        </span>
                      </td>
                      <td className="py-2.5 text-xs">
                        <Badge variant={statusColor(e.status)}>{e.status}</Badge>
                      </td>
                      <td className="py-2.5 text-xs mono text-right text-slate-400">
                        {e.order_id ? e.order_id.slice(0, 12) + "…" : "—"}
                      </td>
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
        )}
      </Panel>
    </div>
  );
}

function RefreshCwIcon({ size, className }: { size: number; className?: string }) {
  return <RefreshCw size={size} className={className} />;
}
