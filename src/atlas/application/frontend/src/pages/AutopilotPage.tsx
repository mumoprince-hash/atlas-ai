// ATLAS Autopilot — the always-on autonomous demo-trading bot.
// Shows the live engine status, the cycle log, per-symbol performance the
// bot learns from, and lets the operator start/stop/trigger a cycle.
import { useCallback, useEffect, useState } from "react";
import {
  Alert, Badge, Button, EmptyState, PageHeader, Panel, PanelHeader, Skeleton,
} from "../components/ui";
import { api } from "../services/api";
import type {
  AutopilotCycle, AutopilotDecision, AutopilotStatus, AutopilotSymbolPerformance,
} from "../services/api";
import { cn } from "../lib/utils";
import { Bot, RefreshCw, ShieldCheck, ShieldAlert, Play, Square, Zap } from "lucide-react";

function fmtMoney(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `$${value.toLocaleString(undefined, { maximumFractionDigits: digits })}`;
}

export function AutopilotPage() {
  const [status, setStatus] = useState<AutopilotStatus | null>(null);
  const [history, setHistory] = useState<{ cycles: AutopilotCycle[]; decisions: AutopilotDecision[] } | null>(null);
  const [perf, setPerf] = useState<{ account_id: string; symbols: AutopilotSymbolPerformance[] } | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");

  const load = useCallback(async () => {
    setError("");
    try {
      const [s, h, p] = await Promise.all([
        api.getAutopilotStatus(),
        api.getAutopilotHistory(80),
        api.getAutopilotPerformance(),
      ]);
      setStatus(s);
      setHistory(h);
      setPerf(p);
    } catch (e: any) {
      setError(e?.message || "Could not load autopilot state");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const act = async (kind: "start" | "stop" | "cycle") => {
    setBusy(kind);
    setError("");
    try {
      if (kind === "start") await api.startAutopilot();
      else if (kind === "stop") await api.stopAutopilot();
      else await api.runAutopilotCycle();
      await load();
    } catch (e: any) {
      setError(e?.message || "Action failed");
    } finally {
      setBusy("");
    }
  };

  const cycles = history?.cycles ?? [];
  const decisions = history?.decisions ?? [];
  const symbols = perf?.symbols ?? [];
  void cycles;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Autonomous trading"
        title="Autopilot"
        description="ATLAS runs by itself: it scans every market on a timer, opens demo trades only when a live read clears the conviction threshold and RiskGate, and learns from every closed trade. It keeps running while you are offline."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant={status?.running ? "secondary" : "primary"}
              size="md"
              onClick={() => void act(status?.running ? "stop" : "start")}
              disabled={busy !== ""}
            >
              {status?.running ? <Square size={15} /> : <Play size={15} />}
              {status?.running ? "Stop" : "Start"}
            </Button>
            <Button variant="secondary" size="md" onClick={() => void act("cycle")} disabled={busy !== ""}>
              <Zap size={15} /> Run cycle now
            </Button>
            <Button variant="secondary" size="md" onClick={() => void load()} disabled={loading}>
              <RefreshCw size={15} className={loading ? "animate-spin" : ""} /> Refresh
            </Button>
          </div>
        }
      />

      {error && <Alert variant="destructive" title="Autopilot" description={error} />}

      {/* Status strip */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <StatusTile
          label="Engine"
          value={status?.running ? "Running" : "Stopped"}
          hint={status?.last_cycle ? `last cycle ${status.last_cycle}` : "no cycle yet"}
          tone={status?.running ? "up" : "down"}
        />
        <StatusTile
          label="Cycles"
          value={status ? `${status.cycles_ok}/${status.cycles_run}` : "—"}
          hint={status?.cycles_failed ? `${status.cycles_failed} failed` : "all cycles ok"}
        />
        <StatusTile
          label="Kill-switch"
          value={status?.kill_active ? "TRIPPED" : "Armed"}
          hint={status ? `daily drawdown ${(status.daily_drawdown_pct * 100).toFixed(1)}%` : "—"}
          tone={status?.kill_active ? "down" : "up"}
        />
        <StatusTile
          label="Demo equity peak"
          value={fmtMoney(status?.session_peak_equity)}
          hint={status ? `interval ${status.interval_seconds / 60}m · conviction ${(status.min_confidence * 100).toFixed(0)}%` : "—"}
        />
      </div>

      {status?.kill_active && (
        <Alert
          variant="destructive"
          title="Daily drawdown kill-switch tripped"
          description="The autopilot has halted new entries until equity recovers. This is the safety cap working as designed."
        />
      )}

      {/* Safety caps */}
      <Panel>
        <PanelHeader>
          <div className="flex items-center gap-2">
            <ShieldCheck size={16} className="text-electric-blue" />
            <h3 className="text-base font-semibold text-foreground">RiskGuard caps</h3>
          </div>
        </PanelHeader>
        {status ? (
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Cap label="Conviction threshold" value={`${(status.min_confidence * 100).toFixed(0)}%`} />
            <Cap label="Per-instrument cap" value={`${status.per_instrument_cap} open`} />
            <Cap label="Max concurrent" value={`${status.max_concurrent_positions}`} />
            <Cap label="Risk / trade" value={`${(status.risk_pct * 100).toFixed(2)}%`} />
          </div>
        ) : (
          <Skeleton className="h-20" />
        )}
      </Panel>

      {/* Performance / learning */}
      <Panel>
        <PanelHeader>
          <div className="flex items-center gap-2">
            <ShieldAlert size={16} className="text-amber-300" />
            <h3 className="text-base font-semibold text-foreground">Learned performance (per symbol)</h3>
          </div>
          <span className="text-[11px] text-muted-foreground">
            symbols with {5}+ closed trades and negative expectancy are deprioritized
          </span>
        </PanelHeader>
        {symbols.length === 0 ? (
          <EmptyState
            title="No closed bot trades yet"
            description="Once the bot closes trades, this table shows its measured win rate and expectancy per symbol — and which instruments it has learned to avoid."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-white/[0.06] text-left text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
                  <th className="py-2 pr-4">Symbol</th>
                  <th className="py-2 pr-4">Trades</th>
                  <th className="py-2 pr-4">Win rate</th>
                  <th className="py-2 pr-4">Expectancy</th>
                  <th className="py-2 pr-4">Equity Δ</th>
                  <th className="py-2 pr-4">Status</th>
                </tr>
              </thead>
              <tbody>
                {symbols.map((s) => (
                  <tr key={s.symbol} className="border-b border-white/[0.04]">
                    <td className="py-2 pr-4 font-medium text-foreground">{s.symbol}</td>
                    <td className="py-2 pr-4 text-muted-foreground">{s.sample_size}</td>
                    <td className="py-2 pr-4 text-muted-foreground">{(s.win_rate * 100).toFixed(0)}%</td>
                    <td className={cn("mono py-2 pr-4", s.expectancy >= 0 ? "text-emerald-300" : "text-red-300")}>
                      {s.expectancy >= 0 ? "+" : ""}{s.expectancy.toFixed(2)}
                    </td>
                    <td className={cn("mono py-2 pr-4", s.equity_delta >= 0 ? "text-emerald-300" : "text-red-300")}>
                      {fmtMoney(s.equity_delta)}
                    </td>
                    <td className="py-2 pr-4">
                      <Badge variant={s.deprioritized ? "destructive" : "success"}>
                        {s.deprioritized ? "avoiding" : "trading"}
                      </Badge>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {/* Cycle log */}
      <Panel>
        <PanelHeader>
          <div className="flex items-center gap-2">
            <Bot size={16} className="text-electric-blue" />
            <h3 className="text-base font-semibold text-foreground">Recent cycle decisions</h3>
          </div>
        </PanelHeader>
        {decisions.length === 0 ? (
          <EmptyState title="No decisions logged yet" description="The next cycle will record every read, open, block and skip here." />
        ) : (
          <div className="max-h-[420px] overflow-y-auto">
            <table className="w-full text-sm">
              <thead className="sticky top-0 bg-[#0a0f19]">
                <tr className="border-b border-white/[0.06] text-left text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
                  <th className="py-2 pr-4">When</th>
                  <th className="py-2 pr-4">Symbol</th>
                  <th className="py-2 pr-4">Action</th>
                  <th className="py-2 pr-4">Conf.</th>
                  <th className="py-2 pr-4">RiskGate</th>
                  <th className="py-2 pr-4">Note</th>
                </tr>
              </thead>
              <tbody>
                {decisions.map((d) => (
                  <tr key={d.id} className="border-b border-white/[0.04]">
                    <td className="py-2 pr-4 text-muted-foreground">{new Date(d.ts).toLocaleTimeString()}</td>
                    <td className="py-2 pr-4 font-medium text-foreground">{d.symbol}</td>
                    <td className="py-2 pr-4">
                      <Badge
                        variant={
                          d.action === "open" ? "success" : d.action === "block" ? "destructive" : "outline"
                        }
                      >
                        {d.action}
                      </Badge>
                    </td>
                    <td className="mono py-2 pr-4 text-muted-foreground">
                      {d.confidence != null ? (d.confidence * 100).toFixed(0) + "%" : "—"}
                    </td>
                    <td className="py-2 pr-4">
                      <Badge variant={d.risk_approved ? "success" : "outline"}>
                        {d.risk_approved ? "approved" : "—"}
                      </Badge>
                    </td>
                    <td className="py-2 pr-4 text-muted-foreground">{d.note || d.risk_reason || ""}</td>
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

function StatusTile({ label, value, hint, tone }: { label: string; value: string; hint?: string; tone?: "up" | "down" }) {
  return (
    <div className="surface p-4">
      <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">{label}</div>
      <div className={cn("mono mt-2 text-lg font-semibold text-foreground", tone === "up" && "text-emerald-300", tone === "down" && "text-red-300")}>
        {value}
      </div>
      {hint && <div className="mt-1 truncate text-[11px] text-muted-foreground">{hint}</div>}
    </div>
  );
}

function Cap({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2">
      <div className="text-[9px] uppercase tracking-[0.12em] text-muted-foreground">{label}</div>
      <div className="mono mt-0.5 text-sm font-medium text-foreground">{value}</div>
    </div>
  );
}
