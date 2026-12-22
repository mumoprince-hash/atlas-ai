// ATLAS Application - Command Center Page
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../services/api";
import { useAppState } from "../store";
import { Panel, PanelHeader, StatCard, EmptyState, Alert, Badge, Button, StatusPill, Skeleton } from "../components/ui";
import { formatCurrency, formatPercent, formatTimestamp, getPnlColor, cn } from "../lib/utils";
import {
  Activity, ArrowUpRight, Landmark, Shield, TrendingDown, Wallet, BarChart3, Clock,
  Server, Database, Radio, FileCheck2, RefreshCw, Play, LineChart,
} from "lucide-react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Cell,
} from "recharts";
import type { AccountSummary, PositionSummary, RiskReportResponse, EvidenceListItem, MarketOverview as MarketOverviewType } from "../types";

export function CommandCenterPage() {
  const { connection, health, isLoading, refreshHealth, apiReachable, error } = useAppState();
  const navigate = useNavigate();
  const [accounts, setAccounts] = useState<AccountSummary[]>([]);
  const [positions, setPositions] = useState<PositionSummary[]>([]);
  const [executions, setExecutions] = useState<any[]>([]);
  const [riskReport, setRiskReport] = useState<RiskReportResponse | null>(null);
  const [evidence, setEvidence] = useState<EvidenceListItem[]>([]);
  const [marketTickers, setMarketTickers] = useState<MarketOverviewType[]>([]);
  const [loadingData, setLoadingData] = useState(true);

  useEffect(() => { void loadData(); void loadMarketTickers(); }, []);

  async function loadMarketTickers() {
    try {
      const inst = await api.listInstruments();
      const wanted = ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD"];
      const picks = wanted
        .map((s) => inst.instruments.find((i) => i.symbol === s))
        .filter(Boolean)
        .slice(0, 4) as { canonical_id: string; symbol: string }[];
      const fallback = picks.length > 0 ? picks : inst.instruments.slice(0, 4);
      const overviews = await Promise.all(
        fallback.map((i) => api.getMarketOverview(i.canonical_id).then((r) => r.overview).catch(() => null))
      );
      setMarketTickers(overviews.filter(Boolean) as MarketOverviewType[]);
    } catch {
      setMarketTickers([]);
    }
  }

  async function loadData() {
    setLoadingData(true);
    try {
      const accs = await api.listAccounts();
      setAccounts(accs);
      // The demo account is the one every other page trades against, so the
      // operational panels follow it instead of whichever account happens to be
      // first in the list.
      const primary = accs.find((a) => a.account_id === "demo") ?? accs.find((a) => a.status === "ACTIVE") ?? accs[0];
      if (primary) {
        const [pos, execs, risk, ev] = await Promise.all([
          api.listPositions(primary.account_id).catch(() => [] as PositionSummary[]),
          api.listExecutions(primary.account_id).catch(() => null),
          api.getRiskReport(primary.account_id).catch(() => null),
          api.listEvidence().catch(() => [] as EvidenceListItem[]),
        ]);
        setPositions(pos);
        setExecutions(Array.isArray(execs) ? execs : []);
        setRiskReport(risk);
        setEvidence(ev);
      } else {
        setPositions([]);
        setExecutions([]);
        setRiskReport(null);
        const ev = await api.listEvidence().catch(() => [] as EvidenceListItem[]);
        setEvidence(ev);
      }
    } catch {
      // Backend unavailable: clear operational data to avoid stale/misleading figures.
      setAccounts([]);
      setPositions([]);
      setExecutions([]);
      setRiskReport(null);
      setEvidence([]);
    } finally {
      setLoadingData(false);
    }
  }

  const totals = useMemo(() => {
    const totalEquity = accounts.reduce((s, a) => s + a.total_equity, 0);
    const available = accounts.reduce((s, a) => s + a.available_balance, 0);
    const realized = accounts.reduce((s, a) => s + a.realized_pnl, 0);
    const unrealized = accounts.reduce((s, a) => s + a.unrealized_pnl, 0);
    return { totalEquity, available, realized, unrealized };
  }, [accounts]);

  const dataUnavailable = !apiReachable && !isLoading;

  // Label the positions panel with the account it is actually showing, so the
  // dashboard cannot claim "0 open" while a different account holds positions.
  const primaryAccountId = (
    accounts.find((a) => a.account_id === "demo") ??
    accounts.find((a) => a.status === "ACTIVE") ??
    accounts[0]
  )?.account_id;

  const riskBars = useMemo(() => {
    if (!riskReport) return [];
    const items = [
      { name: "VaR 95", value: riskReport.var_95 != null ? Math.abs(riskReport.var_95) * 100 : null, color: "#2dd4ff" },
      { name: "VaR 99", value: riskReport.var_99 != null ? Math.abs(riskReport.var_99) * 100 : null, color: "#60a5fa" },
      { name: "Drawdown", value: riskReport.max_drawdown != null ? Math.abs(riskReport.max_drawdown) * 100 : null, color: "#fbbf24" },
      { name: "Concentration", value: riskReport.concentration_risk != null ? Math.abs(riskReport.concentration_risk) * 100 : null, color: "#f87171" },
    ];
    return items.filter((i) => i.value != null) as { name: string; value: number; color: string }[];
  }, [riskReport]);

  const services = health?.services ?? {};
  const serviceEntries = Object.entries(services);
  const hasDegraded = serviceEntries.some(([, v]) => String(v).toLowerCase() !== "ok" && String(v).toLowerCase() !== "healthy");

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-5 xl:flex-row xl:items-end xl:justify-between">
        <div className="space-y-2">
          <div className="inline-flex items-center gap-2 rounded-full border border-electric-blue/20 bg-electric-blue/[0.06] px-3 py-1 text-[11px] font-medium tracking-wide text-electric-blue">
            <span className="h-1.5 w-1.5 rounded-full bg-electric-blue pulse-soft" />
            ATLAS OPERATIONS
          </div>
          <div>
            <h1 className="text-3xl font-semibold tracking-tight text-foreground">Command Center</h1>
            <p className="mt-1.5 max-w-2xl text-sm text-muted-foreground">
              Central operational view of paper-trading performance, risk posture, execution activity, and system integrity.
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <div className="hidden rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-xs text-muted-foreground md:block">
            <span className="text-muted-foreground/70">Environment</span>{" "}
            <span className="font-medium text-slate-200">Paper Trading</span>
          </div>
          <Button variant="secondary" onClick={() => { void refreshHealth(); void loadData(); }} disabled={isLoading || loadingData}>
            <RefreshCw size={15} className={cn((isLoading || loadingData) && "animate-spin")} />
            Refresh
          </Button>
          <Button onClick={() => navigate("/trade")}>
            <Play size={15} />
            Open Trade Desk
          </Button>
        </div>
      </div>

      {!apiReachable && !isLoading && (
        <Alert variant="destructive" title="Backend API unavailable" description={error || "ATLAS cannot reach the local API. Start the backend server to restore live operational data."} />
      )}
      {apiReachable && !connection.connected && (
        <Alert variant="default" title="Live updates offline" description="HTTP API is reachable, but the WebSocket connection is not active. Data will refresh by polling; real-time push updates may be delayed." />
      )}
      {health && hasDegraded && (
        <Alert variant="destructive" title="System degraded" description="One or more backend services reported a non-healthy status. Review Infrastructure for details." />
      )}

      {marketTickers.length > 0 && (
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          {marketTickers.map((t) => {
            const change = Number(t.change_24h_pct ?? 0);
            const positive = change >= 0;
            return (
              <button
                key={t.instrument_id}
                onClick={() => navigate("/market")}
                className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-4 text-left transition hover:bg-white/[0.04]"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold tracking-wide text-muted-foreground">{t.symbol}</span>
                  <span className={cn("text-[11px] font-medium", positive ? "text-emerald-300" : "text-red-300")}>
                    {positive ? "+" : ""}{change.toFixed(2)}%
                  </span>
                </div>
                <div className="mt-2 text-lg font-semibold mono text-foreground">
                  ${Number(t.last_price).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                </div>
                <div className="mt-1 text-[11px] text-muted-foreground">Live • Coinbase</div>
              </button>
            );
          })}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-6">
        <StatCard title="Total Equity" value={dataUnavailable ? "—" : formatCurrency(totals.totalEquity)} subtitle={dataUnavailable ? "Backend unavailable" : "Across paper accounts"} icon={<Landmark size={18} />} className="xl:col-span-2" />
        <StatCard title="Available Balance" value={dataUnavailable ? "—" : formatCurrency(totals.available)} subtitle="Deployable cash" icon={<Wallet size={18} />} />
        <StatCard title="Realized P&L" value={dataUnavailable ? "—" : `${totals.realized >= 0 ? "+" : ""}${formatCurrency(totals.realized)}`} subtitle="Closed performance" icon={<ArrowUpRight size={18} />} />
        <StatCard title="Unrealized P&L" value={dataUnavailable ? "—" : `${totals.unrealized >= 0 ? "+" : ""}${formatCurrency(totals.unrealized)}`} subtitle="Open exposure" icon={<Activity size={18} />} />
        <StatCard title="Max Drawdown" value={riskReport ? formatPercent(Math.abs(riskReport.max_drawdown)) : "—"} subtitle="Peak-to-trough" icon={<TrendingDown size={18} />} />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <Panel className="xl:col-span-8">
          <PanelHeader>
            <div>
              <div className="flex items-center gap-2">
                <LineChart size={16} className="text-electric-blue" />
                <h3 className="text-base font-semibold text-foreground">Portfolio Performance</h3>
              </div>
              <p className="mt-1 text-sm text-muted-foreground">Equity curve and portfolio value over time.</p>
            </div>
            <Badge variant="outline">No historical series</Badge>
          </PanelHeader>
          <div className="flex h-[320px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
            <EmptyState
              icon={<BarChart3 size={22} />}
              title="No equity history available"
              description="A historical equity series is not exposed by the current backend. This chart will render real portfolio history when a time-series endpoint is available."
            />
          </div>
        </Panel>

        <Panel className="xl:col-span-4">
          <PanelHeader>
            <div>
              <div className="flex items-center gap-2">
                <Shield size={16} className="text-electric-blue" />
                <h3 className="text-base font-semibold text-foreground">Risk Overview</h3>
              </div>
              <p className="mt-1 text-sm text-muted-foreground">Portfolio risk metrics from the latest report.</p>
            </div>
            {riskReport && <Badge variant="success">Live report</Badge>}
          </PanelHeader>

          {!riskReport ? (
            <EmptyState title="No risk report" description="Risk metrics will appear once an account risk report is available from the backend." />
          ) : (
            <div className="space-y-5">
              <div className="grid grid-cols-2 gap-3">
                <RiskMetric label="VaR 95%" value={riskReport.var_95 != null ? formatPercent(Math.abs(riskReport.var_95)) : "N/A"} />
                <RiskMetric label="VaR 99%" value={riskReport.var_99 != null ? formatPercent(Math.abs(riskReport.var_99)) : "N/A"} />
                <RiskMetric label="Max Drawdown" value={formatPercent(Math.abs(riskReport.max_drawdown))} />
                <RiskMetric label="Concentration" value={riskReport.concentration_risk != null ? formatPercent(Math.abs(riskReport.concentration_risk)) : "N/A"} />
                <RiskMetric label="Correlation" value={riskReport.correlation_risk != null ? formatPercent(Math.abs(riskReport.correlation_risk)) : "N/A"} />
                <RiskMetric label="Risk Score" value={`${Math.round((riskReport.overall_risk_score || 0) * 100)}/100`} />
              </div>

              {riskBars.length > 0 && (
                <div className="h-[180px] pt-2">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={riskBars} margin={{ top: 5, right: 5, left: -20, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} />
                      <XAxis dataKey="name" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} tickFormatter={(v) => `${v}%`} />
                      <Tooltip
                        cursor={{ fill: "rgba(255,255,255,0.03)" }}
                        contentStyle={{ background: "#121a28", border: "1px solid rgba(148,163,184,0.15)", borderRadius: 10, color: "#eef4fb" }}
                        formatter={(value) => [`${Number(value ?? 0).toFixed(2)}%`, "Exposure"]}
                      />
                      <Bar dataKey="value" radius={[6, 6, 0, 0]} barSize={28}>
                        {riskBars.map((entry, index) => <Cell key={index} fill={entry.color} />)}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}

              <div>
                <div className="mb-2 flex items-center justify-between text-xs">
                  <span className="text-muted-foreground">Overall risk score</span>
                  <span className="mono text-foreground">{Math.round((riskReport.overall_risk_score || 0) * 100)}%</span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]">
                  <div
                    className={cn("h-full rounded-full transition-all", (riskReport.overall_risk_score || 0) > 0.7 ? "bg-red-400" : (riskReport.overall_risk_score || 0) > 0.4 ? "bg-amber-400" : "bg-emerald-400")}
                    style={{ width: `${Math.min((riskReport.overall_risk_score || 0) * 100, 100)}%` }}
                  />
                </div>
              </div>
            </div>
          )}
        </Panel>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <Panel className="xl:col-span-7">
          <PanelHeader>
            <div>
              <div className="flex items-center gap-2">
                <Landmark size={16} className="text-electric-blue" />
                <h3 className="text-base font-semibold text-foreground">Paper Accounts</h3>
              </div>
              <p className="mt-1 text-sm text-muted-foreground">Account balances and performance across the paper-trading environment.</p>
            </div>
            <Badge variant="info">{accounts.length} account{accounts.length === 1 ? "" : "s"}</Badge>
          </PanelHeader>
          {loadingData ? (
            <div className="space-y-3">{[...Array(3)].map((_, i) => <Skeleton key={i} className="h-12 w-full" />)}</div>
          ) : accounts.length === 0 ? (
            <EmptyState title="No paper accounts found" description="Create or seed a paper account to begin monitoring portfolio activity." />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr>
                    <th className="px-4 py-3 text-left">Account</th>
                    <th className="px-4 py-3 text-left">Status</th>
                    <th className="px-4 py-3 text-right">Equity</th>
                    <th className="px-4 py-3 text-right">Available</th>
                    <th className="px-4 py-3 text-right">Realized P&L</th>
                    <th className="px-4 py-3 text-right">Unrealized P&L</th>
                  </tr>
                </thead>
                <tbody>
                  {accounts.map((a) => (
                    <tr key={a.account_id} className="border-b border-white/[0.05] hover:bg-white/[0.02]">
                      <td className="px-4 py-3.5">
                        <div className="font-medium text-foreground">{a.name || a.account_id}</div>
                        <div className="text-xs text-muted-foreground mono">{a.account_id}</div>
                      </td>
                      <td className="px-4 py-3.5"><StatusPill status={a.status} /></td>
                      <td className="px-4 py-3.5 text-right mono text-foreground">{formatCurrency(a.total_equity)}</td>
                      <td className="px-4 py-3.5 text-right mono text-slate-300">{formatCurrency(a.available_balance)}</td>
                      <td className={cn("px-4 py-3.5 text-right mono", getPnlColor(a.realized_pnl))}>{a.realized_pnl >= 0 ? "+" : ""}{formatCurrency(a.realized_pnl)}</td>
                      <td className={cn("px-4 py-3.5 text-right mono", getPnlColor(a.unrealized_pnl))}>{a.unrealized_pnl >= 0 ? "+" : ""}{formatCurrency(a.unrealized_pnl)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>

        <Panel className="xl:col-span-5">
          <PanelHeader>
            <div>
              <div className="flex items-center gap-2">
                <Server size={16} className="text-electric-blue" />
                <h3 className="text-base font-semibold text-foreground">System Health</h3>
              </div>
              <p className="mt-1 text-sm text-muted-foreground">Live backend and service status.</p>
            </div>
            <StatusPill status={health?.status ?? (connection.connected ? "unknown" : "offline")} />
          </PanelHeader>
          <div className="space-y-3">
            <HealthRow icon={<Radio size={14} />} name="Backend API" status={connection.connected ? "ok" : "offline"} detail={health?.version ? `v${health.version}` : "No heartbeat"} />
            <HealthRow icon={<Database size={14} />} name="Ledger / Storage" status={services["ledger"] ?? services["database"] ?? "unknown"} detail="Core persistence" />
            <HealthRow icon={<Shield size={14} />} name="RiskGate" status={services["risk_gate"] ?? services["risk"] ?? "active"} detail="Paper mode enforcement" />
            <HealthRow icon={<Activity size={14} />} name="Execution Service" status={services["execution"] ?? "unknown"} detail="Paper execution path" />
            {serviceEntries.filter(([k]) => !["ledger", "database", "risk_gate", "risk", "execution"].includes(k)).slice(0, 4).map(([name, status]) => (
              <HealthRow key={name} icon={<Server size={14} />} name={name} status={String(status)} detail="Service" />
            ))}
            {serviceEntries.length === 0 && !health && (
              <div className="text-sm text-muted-foreground">No service details reported by the backend.</div>
            )}
          </div>
        </Panel>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <Panel className="xl:col-span-7">
          <PanelHeader>
            <div>
              <div className="flex items-center gap-2">
                <Clock size={16} className="text-electric-blue" />
                <h3 className="text-base font-semibold text-foreground">Recent Execution Activity</h3>
              </div>
              <p className="mt-1 text-sm text-muted-foreground">Latest order/execution records for the primary account.</p>
            </div>
            <Button variant="ghost" size="sm" onClick={() => navigate("/execution")}>View all <ArrowUpRight size={14} /></Button>
          </PanelHeader>
          {executions.length === 0 ? (
            <EmptyState title="No executions recorded" description="Submit a paper order from the Trade Desk to see execution activity here." action={<Button variant="secondary" size="sm" onClick={() => navigate("/trade")}>Open Trade Desk</Button>} />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr>
                    <th className="px-4 py-3 text-left">Execution</th>
                    <th className="px-4 py-3 text-left">Symbol</th>
                    <th className="px-4 py-3 text-left">Side</th>
                    <th className="px-4 py-3 text-left">Status</th>
                    <th className="px-4 py-3 text-left">Risk</th>
                    <th className="px-4 py-3 text-left">Created</th>
                  </tr>
                </thead>
                <tbody>
                  {executions.slice(0, 8).map((ex: any) => (
                    <tr key={ex.execution_id} className="border-b border-white/[0.05] hover:bg-white/[0.02]">
                      <td className="px-4 py-3.5 mono text-xs text-muted-foreground">{String(ex.execution_id).slice(0, 12)}…</td>
                      <td className="px-4 py-3.5 font-medium text-foreground">{ex.symbol || "—"}</td>
                      <td className="px-4 py-3.5"><span className={cn("text-xs font-medium uppercase", ex.side === "buy" ? "text-emerald-300" : ex.side === "sell" ? "text-red-300" : "text-muted-foreground")}>{ex.side || "—"}</span></td>
                      <td className="px-4 py-3.5"><StatusPill status={ex.status || "unknown"} /></td>
                      <td className="px-4 py-3.5 text-xs text-muted-foreground">{ex.risk_approved == null ? "—" : ex.risk_approved ? <span className="text-emerald-300">Approved</span> : <span className="text-red-300">Rejected</span>}</td>
                      <td className="px-4 py-3.5 text-xs text-muted-foreground">{ex.created_at ? formatTimestamp(ex.created_at) : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>

        <Panel className="xl:col-span-5">
          <PanelHeader>
            <div>
              <div className="flex items-center gap-2">
                <FileCheck2 size={16} className="text-electric-blue" />
                <h3 className="text-base font-semibold text-foreground">Evidence & Positions</h3>
              </div>
              <p className="mt-1 text-sm text-muted-foreground">Latest evidence artifacts and open position snapshot.</p>
            </div>
          </PanelHeader>

          <div className="space-y-5">
            <div>
              <div className="mb-3 flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-[0.12em] text-muted-foreground">Open Positions</span>
                <span className="text-xs text-muted-foreground">
                  {positions.length} open{primaryAccountId ? ` · ${primaryAccountId}` : ""}
                </span>
              </div>
              {positions.length === 0 ? (
                <div className="rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01] px-4 py-6 text-center text-sm text-muted-foreground">No open positions.</div>
              ) : (
                <div className="space-y-2">
                  {positions.slice(0, 4).map((p) => (
                    <div key={p.position_id} className="flex items-center justify-between rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-2.5">
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-medium text-foreground">{p.symbol}</span>
                          <span className={cn("text-[10px] font-semibold uppercase tracking-wide", p.side === "buy" ? "text-emerald-300" : "text-red-300")}>{p.side}</span>
                        </div>
                        <div className="text-xs text-muted-foreground">Qty {p.quantity} @ {formatCurrency(p.average_entry_price)}</div>
                      </div>
                      <div className={cn("mono text-sm font-medium", getPnlColor(p.unrealized_pnl))}>
                        {p.unrealized_pnl >= 0 ? "+" : ""}{formatCurrency(p.unrealized_pnl)}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="border-t border-white/[0.06] pt-4">
              <div className="mb-3 flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-[0.12em] text-muted-foreground">Latest Evidence</span>
                <button onClick={() => navigate("/reports")} className="text-xs text-electric-blue hover:underline">Reports</button>
              </div>
              {evidence.length === 0 ? (
                <div className="text-sm text-muted-foreground">No evidence artifacts recorded yet.</div>
              ) : (
                <div className="space-y-2">
                  {evidence.slice(0, 4).map((e) => (
                    <div key={e.artifact_id} className="flex items-center justify-between gap-3 rounded-lg px-1 py-1.5">
                      <div className="min-w-0">
                        <div className="truncate text-sm text-slate-200">{e.artifact_type}</div>
                        <div className="truncate mono text-[11px] text-muted-foreground">{e.artifact_id}</div>
                      </div>
                      <div className="shrink-0 text-[11px] text-muted-foreground">{new Date(e.created_at * 1000).toLocaleDateString()}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </Panel>
      </div>
    </div>
  );
}

function RiskMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-3">
      <div className="text-[10px] font-semibold uppercase tracking-[0.12em] text-muted-foreground">{label}</div>
      <div className="mt-1.5 mono text-lg font-semibold text-foreground">{value}</div>
    </div>
  );
}

function HealthRow({ icon, name, status, detail }: { icon: React.ReactNode; name: string; status: string; detail: string }) {
  const s = status.toLowerCase();
  const tone = (s === "ok" || s === "healthy" || s === "active" || s === "connected" || s === "closed")
    ? { dot: "bg-emerald-400", text: "text-emerald-300", label: status }
    : (s === "unknown" || s === "n/a")
      ? { dot: "bg-slate-500", text: "text-slate-300", label: status }
      : { dot: "bg-red-400", text: "text-red-300", label: status };
  return (
    <div className="flex items-center justify-between gap-4 rounded-xl border border-white/[0.05] bg-white/[0.015] px-3 py-3">
      <div className="flex items-center gap-3">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-white/[0.03] text-muted-foreground">{icon}</div>
        <div>
          <div className="text-sm font-medium text-slate-200">{name}</div>
          <div className="text-[11px] text-muted-foreground">{detail}</div>
        </div>
      </div>
      <div className={cn("flex items-center gap-2 text-xs font-medium", tone.text)}>
        <span className={cn("h-1.5 w-1.5 rounded-full", tone.dot)} />
        <span className="uppercase tracking-wide">{tone.label}</span>
      </div>
    </div>
  );
}
