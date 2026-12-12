// ATLAS Opportunity Scanner — real BUY / SELL / WAIT opportunities.
// Built only from recorded ledger predictions (real model outputs). No synthetic signals.
import { useCallback, useEffect, useState } from "react";
import { PageHeader, Panel, PanelHeader, Badge } from "../components/ui";
import { RefreshCw, Play, ShieldAlert } from "lucide-react";
import { api } from "../services/api";

type Opportunity = {
  instrument: string;
  asset_class: string;
  direction: number;
  label: string;
  confidence: number | null;
  horizon_bars: number;
  model_family: string;
  model_id: string;
  status: string;
  decision_timestamp: string;
  fresh: boolean;
  age_seconds: number;
  prediction_id: string | null;
};

const DIR_LABEL: Record<string, string> = { "1": "BUY", "-1": "SELL", "0": "WAIT" };
const DIR_COLOR: Record<string, string> = {
  "1": "text-emerald-400",
  "-1": "text-red-400",
  "0": "text-slate-400",
};
const DIR_BADGE: Record<string, string> = {
  "1": "bg-emerald-500/[0.10] text-emerald-300 border-emerald-500/30",
  "-1": "bg-red-500/[0.10] text-red-300 border-red-500/30",
  "0": "bg-slate-500/[0.10] text-slate-300 border-slate-500/30",
};

export function OpportunityScannerPage() {
  const [opportunities, setOpportunities] = useState<Opportunity[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [running, setRunning] = useState<Set<string>>(new Set());
  const [scanStatus, setScanStatus] = useState<{ instrument: string; status: string } | null>(null);
  const [autoRefresh, setAutoRefresh] = useState(false);
  const REFRESH_INTERVAL_MS = 30_000;

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [oppRes, profRes] = await Promise.all([api.getOpportunities(), api.getTraderProfile()]);
      let opportunities = (oppRes.opportunities || []) as Opportunity[];
      // Personalize: show only the user's followed instruments when they've
      // selected any; otherwise show everything.
      if (profRes.instruments && profRes.instruments.length > 0) {
        const followed = new Set(profRes.instruments);
        opportunities = opportunities.filter((o) => followed.has(o.instrument));
      }
      setOpportunities(opportunities);
    } catch (e: any) {
      setError(e?.message || "Unable to load opportunities");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void load(); }, [load]);

  // Continuous scanner refresh: re-poll opportunities on a timer so predictions
  // published by the always-on scheduler appear without the user refreshing.
  useEffect(() => {
    if (!autoRefresh) return;
    const id = setInterval(() => void load(), REFRESH_INTERVAL_MS);
    return () => clearInterval(id);
  }, [autoRefresh, load]);

  const ensureSession = async (): Promise<string> => {
    if (sessionId) return sessionId;
    const s = await api.startSession({
      account_id: "default",
      symbols: [],
      timeframe: "1d",
      bars: 200,
    });
    setSessionId(s.session_id);
    return s.session_id;
  };

  const runCycleFor = async (instrument: string) => {
    setRunning((prev) => new Set([...prev, instrument]));
    setScanStatus({ instrument, status: "Running cycle…" });
    try {
      const sid = await ensureSession();
      const cycle = await api.runCycle(sid, instrument);
      setScanStatus({ instrument, status: cycle.status });
      await load();
    } catch (e: any) {
      setScanStatus({ instrument, status: "failed" });
      setError(e?.message || `Cycle failed for ${instrument}`);
    } finally {
      setRunning((prev) => { const n = new Set(prev); n.delete(instrument); return n; });
    }
  };

  const scanAll = async () => {
    const staleOrMissing = opportunities.filter((o) => !o.fresh);
    if (staleOrMissing.length === 0) {
      setError("All opportunities already have fresh predictions.");
      return;
    }
    setScanStatus({ instrument: "", status: `Scanning ${staleOrMissing.length} instrument(s)…` });
    for (const o of staleOrMissing) {
      await runCycleFor(o.instrument);
    }
    setScanStatus(null);
  };

  const directionKey = (d: number) => (d === 1 ? "1" : d === -1 ? "-1" : "0");
  const freshnessText = (o: Opportunity) => {
    if (!o.fresh) {
      const hours = Math.max(0, Math.floor(o.age_seconds / 3600));
      return `Stale (~${hours}h old) — reassess`;
    }
    const mins = Math.max(0, Math.floor(o.age_seconds / 60));
    return `Fresh (~${mins}m ago)`;
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Intelligence"
        title="Opportunity Scanner"
        description="Real BUY / SELL / WAIT opportunities ranked by recorded model predictions. Signals are decision support, not trade instructions."
        actions={
          <div className="flex items-center gap-2">
            <Badge variant={opportunities.length ? "success" : "outline"}>
              {opportunities.length} opportunity(ies)
            </Badge>
            <label className="flex items-center gap-1 cursor-pointer" title="Auto-refresh scanner every 30s">
              <input
                type="checkbox"
                checked={autoRefresh}
                onChange={(e) => setAutoRefresh(e.target.checked)}
                className="h-4 w-4 rounded border-white/[0.20] bg-[#0f1623] text-electric-blue focus:ring-0 accent-electric-blue"
              />
              <span className={`text-[10px] ${autoRefresh ? "text-electric-blue" : "text-muted-foreground"}`}>
                {autoRefresh ? "Live" : "Auto-refresh off"}
              </span>
            </label>
            <button
              onClick={load}
              disabled={loading}
              className="inline-flex h-9 items-center gap-1 rounded-lg border border-white/[0.08] bg-[#0f1623] px-2 text-xs text-foreground disabled:opacity-50"
            >
              <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
            </button>
          </div>
        }
      />

      {error && (
        <div className="rounded-lg border border-red-500/30 bg-red-500/[0.10] px-3 py-2 text-sm text-red-200">
          {error}
        </div>
      )}

      {loading && (
        <div className="flex h-[300px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
          <div className="flex flex-col items-center gap-3">
            <RefreshCw size={24} className="text-electric-blue animate-spin" />
            <p className="text-sm text-muted-foreground">Loading opportunities…</p>
          </div>
        </div>
      )}

      {!loading && opportunities.length === 0 && (
        <Panel className="p-6">
          <PanelHeader><h3 className="text-base font-semibold text-foreground">No opportunities yet</h3></PanelHeader>
          <div className="text-sm text-muted-foreground">
            No real predictions recorded yet. Use AI Intelligence → “Run analysis cycle” to generate real predictions, then they’ll appear here ranked by direction and confidence. The always-on scheduler (if enabled) publishes predictions automatically.
          </div>
        </Panel>
      )}

      {!loading && opportunities.length > 0 && (
        <Panel className="p-0">
          <PanelHeader>
            <div className="flex items-center justify-between">
              <h3 className="text-base font-semibold text-foreground">Ranked opportunities</h3>
              <button
                onClick={scanAll}
                disabled={running.size > 0}
                className="inline-flex h-9 items-center gap-1 rounded-lg border border-white/[0.08] bg-[#0f1623] px-2 py-1.5 text-xs text-foreground disabled:opacity-50"
              >
                <Play size={14} className={running.size > 0 ? "animate-spin" : ""} />
                Scan for new signals
              </button>
            </div>
            <p className="mt-1 text-xs text-muted-foreground">
              Ranked real predictions only — stale signals are flagged for reassessment. No synthetic opportunities.
            </p>
          </PanelHeader>
          <div className="divide-y divide-white/[0.06]">
            {opportunities.map((o) => {
              const key = directionKey(o.direction);
              const isRunning = running.has(o.instrument);
              const stale = !o.fresh;
              return (
                <div
                  key={o.prediction_id || o.instrument}
                  className={`p-4 flex items-center justify-between gap-3 hover:bg-white/[0.02] ${stale ? "bg-red-500/[0.03]" : ""}`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-medium text-foreground truncate">{o.instrument}</span>
                      <span className="text-[10px] text-muted-foreground">{o.asset_class}</span>
                      <span className={`ml-auto inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${DIR_BADGE[key]}`}>
                        {DIR_LABEL[key]}
                      </span>
                    </div>
                    <div className="mt-1 text-xs">
                      <span className={stale ? "text-red-400" : "text-muted-foreground"}>
                        {stale ? "⚠ " : ""}{freshnessText(o)}
                      </span>
                      <span className="text-muted-foreground">· {o.horizon_bars} bar horizon · {o.model_family}/{o.model_id} · {o.status}</span>
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className={`text-xs font-mono font-semibold ${DIR_COLOR[key]}`}>
                      {o.confidence != null ? `${(o.confidence * 100).toFixed(0)}%` : "—"}
                    </span>
                    <button
                      onClick={() => runCycleFor(o.instrument)}
                      disabled={isRunning}
                      className={`h-8 rounded-lg px-2 text-[10px] font-semibold transition ${isRunning ? "opacity-50" : "bg-white/[0.03] border border-white/[0.08] text-slate-300 hover:bg-white/[0.05] hover:text-foreground"}`}
                    >
                      {isRunning ? <Play size={12} className="animate-spin" /> : "Run cycle"}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
          <div className="border-t border-white/[0.06] p-3">
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <ShieldAlert size={14} />
              <span>Stale signals (older than 24h) are ranked lower and flagged for reassessment. Auto-refresh re-polls every 30s so new predictions from the always-on scheduler appear here.</span>
            </div>
          </div>
        </Panel>
      )}
      {scanStatus && (
        <div className="rounded-lg border border-amber-500/30 bg-amber-500/[0.10] px-3 py-2 text-xs text-amber-200">
          {scanStatus.instrument ? `${scanStatus.instrument}: ${scanStatus.status}` : scanStatus.status}
        </div>
      )}
    </div>
  );
}
