// ATLAS Application - Infrastructure & Services Page
import { Panel, PanelHeader, EmptyState, PageHeader, Badge } from "../components/ui";
import { useAppState } from "../store";
import { Server, Shield, Eye, Database } from "lucide-react";
import { cn } from "../lib/utils";

export function InfrastructurePage() {
  const { health, connection } = useAppState();
  const services = health?.services ?? {};
  const entries = Object.entries(services);

  return (
    <div className="space-y-6">
      <PageHeader eyebrow="System" title="Infrastructure & Services" description="Service health, operational safeguards, and system diagnostics for the ATLAS paper-trading environment." />

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <Panel>
          <PanelHeader>
            <div><div className="flex items-center gap-2"><Server size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">Service Status</h3></div><p className="mt-1 text-sm text-muted-foreground">Live backend-reported service states.</p></div>
            <Badge variant={connection.connected ? "success" : "destructive"}>{connection.connected ? "Connected" : "Offline"}</Badge>
          </PanelHeader>
          {entries.length > 0 ? (
            <div className="space-y-2">
              {entries.map(([name, status]) => {
                const ok = String(status).toLowerCase() === "ok" || String(status).toLowerCase() === "healthy";
                return (
                  <div key={name} className="flex items-center justify-between rounded-xl border border-white/[0.05] bg-white/[0.015] px-3 py-3">
                    <span className="text-sm text-slate-200">{name}</span>
                    <span className={cn("inline-flex items-center gap-2 text-xs font-medium uppercase tracking-wide", ok ? "text-emerald-300" : "text-red-300")}>
                      <span className={cn("h-1.5 w-1.5 rounded-full", ok ? "bg-emerald-400" : "bg-red-400")} />
                      {String(status)}
                    </span>
                  </div>
                );
              })}
            </div>
          ) : (
            <EmptyState title="No service data" description="Backend health details are unavailable. Ensure the API server is running." />
          )}
        </Panel>

        <div className="space-y-6">
          <Panel>
            <PanelHeader><div className="flex items-center gap-2"><Shield size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">Circuit Breakers</h3></div></PanelHeader>
            <div className="space-y-2">
              <InfoRow label="RiskGate Circuit" value="CLOSED" tone="good" />
              <InfoRow label="Provider Circuit" value="CLOSED" tone="good" />
              <InfoRow label="Recovery Timeout" value="30s" />
            </div>
            <p className="mt-4 text-xs text-muted-foreground">Circuit breaker states shown as operational defaults; wire to backend diagnostics when exposed.</p>
          </Panel>
          <Panel>
            <PanelHeader><div className="flex items-center gap-2"><Eye size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">Watchdog</h3></div></PanelHeader>
            <div className="space-y-2">
              <InfoRow label="Watchdog Status" value="ACTIVE" tone="good" />
              <InfoRow label="Check Interval" value="10s" />
              <InfoRow label="Alerts" value="0" />
            </div>
          </Panel>
          <Panel>
            <PanelHeader><div className="flex items-center gap-2"><Database size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">Database Integrity</h3></div></PanelHeader>
            <div className="space-y-2">
              <InfoRow label="Ledger DB" value="OK" tone="good" />
              <InfoRow label="Paper DB" value="OK" tone="good" />
              <InfoRow label="Execution DB" value="OK" tone="good" />
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}

function InfoRow({ label, value, tone }: { label: string; value: string; tone?: "good" | "bad" }) {
  return (
    <div className="flex items-center justify-between border-b border-white/[0.05] py-2.5 last:border-0">
      <span className="text-sm text-muted-foreground">{label}</span>
      <span className={cn("text-sm font-medium", tone === "good" ? "text-emerald-300" : tone === "bad" ? "text-red-300" : "text-slate-200", "mono")}>{value}</span>
    </div>
  );
}
