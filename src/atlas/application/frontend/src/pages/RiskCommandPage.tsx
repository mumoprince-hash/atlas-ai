// ATLAS Application - Risk Command Center Page
import { useState } from "react";
import { Panel, PanelHeader, StatCard, PageHeader, Button, Input, Label, Badge, Alert } from "../components/ui";
import { api } from "../services/api";
import { formatCurrency, formatPercent, cn } from "../lib/utils";
import { Shield, AlertTriangle, Gauge, Activity } from "lucide-react";
import type { RiskReportResponse } from "../types";

export function RiskCommandPage() {
  const [accountId, setAccountId] = useState("");
  const [riskReport, setRiskReport] = useState<RiskReportResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadRiskReport = async (id: string) => {
    if (!id.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const report = await api.getRiskReport(id.trim());
      setRiskReport(report);
    } catch (e: any) {
      setRiskReport(null);
      setError(e?.message || "Failed to load risk report.");
    } finally {
      setLoading(false);
    }
  };

  const score = riskReport ? Math.round((riskReport.overall_risk_score || 0) * 100) : null;

  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Risk" title="Risk Command Center" description="Assess portfolio risk, drawdown, and exposure. RiskGate remains independent and authoritative for all trade decisions." />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard title="Overall Risk Score" value={score != null ? `${score}` : "--"} subtitle="0 low · 100 high" icon={<Gauge size={18} />} />
        <StatCard title="VaR 95%" value={riskReport?.var_95 != null ? formatPercent(Math.abs(riskReport.var_95)) : "--"} subtitle="95% confidence" icon={<Activity size={18} />} />
        <StatCard title="VaR 99%" value={riskReport?.var_99 != null ? formatPercent(Math.abs(riskReport.var_99)) : "--"} subtitle="99% confidence" icon={<Activity size={18} />} />
        <StatCard title="Max Drawdown" value={riskReport?.max_drawdown != null ? formatPercent(Math.abs(riskReport.max_drawdown)) : "--"} subtitle="Peak-to-trough decline" icon={<AlertTriangle size={18} />} />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <Panel className="xl:col-span-7">
          <PanelHeader>
            <div>
              <div className="flex items-center gap-2"><Shield size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">Account Risk Assessment</h3></div>
              <p className="mt-1 text-sm text-muted-foreground">Load a real risk report for a paper account.</p>
            </div>
          </PanelHeader>

          <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <div className="flex-1">
              <Label>Account ID</Label>
              <Input placeholder="Enter account ID..." value={accountId} onChange={(e) => setAccountId(e.target.value)} />
            </div>
            <Button onClick={() => loadRiskReport(accountId)} disabled={!accountId.trim() || loading}>
              {loading ? "Analyzing..." : "Analyze Risk"}
            </Button>
          </div>

          {error && <div className="mt-4"><Alert variant="destructive" title="Unable to load report" description={error} /></div>}

          {riskReport && (
            <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-2">
              <MetricRow label="Account" value={riskReport.account_id} mono />
              <MetricRow label="Total Equity" value={formatCurrency(riskReport.total_equity)} mono />
              <MetricRow label="VaR 95%" value={riskReport.var_95 != null ? formatPercent(Math.abs(riskReport.var_95)) : "N/A"} mono />
              <MetricRow label="VaR 99%" value={riskReport.var_99 != null ? formatPercent(Math.abs(riskReport.var_99)) : "N/A"} mono />
              <MetricRow label="Max Drawdown" value={formatPercent(Math.abs(riskReport.max_drawdown))} mono />
              <MetricRow label="Concentration Risk" value={riskReport.concentration_risk != null ? formatPercent(Math.abs(riskReport.concentration_risk)) : "N/A"} mono />
              <MetricRow label="Correlation Risk" value={riskReport.correlation_risk != null ? formatPercent(Math.abs(riskReport.correlation_risk)) : "N/A"} mono />
              <MetricRow label="Timestamp" value={new Date(riskReport.timestamp).toLocaleString()} />
            </div>
          )}

          {riskReport && (
            <div className="mt-6">
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="text-muted-foreground">Overall risk score</span>
                <span className="mono text-foreground">{score}%</span>
              </div>
              <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]">
                <div className={cn("h-full rounded-full", (riskReport.overall_risk_score || 0) > 0.7 ? "bg-red-400" : (riskReport.overall_risk_score || 0) > 0.4 ? "bg-amber-400" : "bg-emerald-400")} style={{ width: `${Math.min((riskReport.overall_risk_score || 0) * 100, 100)}%` }} />
              </div>
            </div>
          )}
        </Panel>

        <Panel className="xl:col-span-5">
          <PanelHeader>
            <div>
              <h3 className="text-base font-semibold text-foreground">RiskGate Status</h3>
              <p className="mt-1 text-sm text-muted-foreground">Execution authority and safety posture.</p>
            </div>
            <Badge variant="success">Active</Badge>
          </PanelHeader>
          <div className="space-y-3">
            <StatusLine label="RiskGate Mode" value={<span className="mono text-emerald-300">PAPER</span>} />
            <StatusLine label="Decision Authority" value={<span className="text-slate-200">Independent / Authoritative</span>} />
            <StatusLine label="Live Execution" value={<Badge variant="destructive">Rejected</Badge>} />
            <StatusLine label="Model Promotion" value={<span className="text-slate-200">Manual only</span>} />
            <StatusLine label="Risk-Limit Changes" value={<span className="text-slate-200">Manual only</span>} />
          </div>
          <div className="mt-5 rounded-xl border border-white/[0.06] bg-white/[0.02] p-4 text-sm text-muted-foreground">
            Every trade proposal must pass RiskGate evaluation before execution. Analytics are read-only and do not alter risk policy.
          </div>
        </Panel>
      </div>
    </div>
  );
}

function MetricRow({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-4 py-3">
      <div className="text-[11px] uppercase tracking-[0.12em] text-muted-foreground">{label}</div>
      <div className={cn("mt-1.5 text-sm text-foreground", mono && "mono")}>{value}</div>
    </div>
  );
}
function StatusLine({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-4 border-b border-white/[0.05] py-2.5 last:border-0">
      <span className="text-sm text-muted-foreground">{label}</span>
      <div className="text-sm font-medium">{value}</div>
    </div>
  );
}
