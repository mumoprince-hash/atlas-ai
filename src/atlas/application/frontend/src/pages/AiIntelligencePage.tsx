// ATLAS Application - AI Intelligence Page
import { useEffect, useState } from "react";
import { Panel, PanelHeader, EmptyState, PageHeader, StatCard, Badge } from "../components/ui";
import { BrainCircuit, Target, Gauge, GitBranch, Play, Loader2 } from "lucide-react";
import { api } from "../services/api";

type Prediction = {
  prediction_id: string;
  instrument: string;
  asset_class: string;
  timeframe: string;
  direction: number | null;
  prediction_type: string;
  predicted_probability: number | null;
  predicted_confidence: number | null;
  predicted_value: number | null;
  model_family: string;
  model_id: string;
  model_version: string;
  decision_timestamp: string;
  prediction_timestamp: string;
  horizon_bars: number;
  status: string;
  data_source: string;
};

const DEFAULT_SYMBOLS = ["BTC/USD", "ETH/USD", "SOL/USD"];

export function AiIntelligencePage() {
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [symbol, setSymbol] = useState("BTC/USD");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [lastCycle, setLastCycle] = useState<any>(null);

  const loadPredictions = async () => {
    try {
      setLoading(true);
      const res = await api.getPredictions(50);
      setPredictions((res.predictions || []) as Prediction[]);
      setError(null);
    } catch (e: any) {
      setError(e?.message || "Unable to load predictions");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadPredictions();
  }, []);

  const handleRunCycle = async () => {
    setRunning(true);
    setRunError(null);
    try {
      let sid = sessionId;
      if (!sid) {
        const session = await api.startSession({
          account_id: "default",
          symbols: [symbol],
          timeframe: "1h",
          bars: 200,
          max_cycles: 100,
        });
        sid = session.session_id;
        setSessionId(sid);
      }
      const cycle = await api.runCycle(sid, symbol);
      setLastCycle(cycle);
      await loadPredictions();
    } catch (e: any) {
      setRunError(e?.message || "Failed to run analysis cycle");
    } finally {
      setRunning(false);
    }
  };

  const modelCount = new Set(predictions.map((p) => `${p.model_family}:${p.model_id}`)).size;
  const latest = predictions[0];

  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Intelligence" title="AI Intelligence" description="Real model predictions recorded by ATLAS. Run an analysis cycle to generate a real prediction for a selected instrument." />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard title="Active Models" value={String(modelCount || 0)} subtitle={modelCount ? "Models with recorded predictions" : "No model registry data"} icon={<BrainCircuit size={18} />} />
        <StatCard title="Predictions" value={String(predictions.length)} subtitle="Recorded predictions" icon={<Target size={18} />} />
        <StatCard title="Calibration" value={latest?.predicted_confidence != null ? `${(latest.predicted_confidence * 100).toFixed(1)}%` : "--"} subtitle="Latest prediction confidence" icon={<Gauge size={18} />} />
        <StatCard title="Attribution" value={latest?.model_family || "--"} subtitle={latest ? "Latest model family" : "Model/strategy contribution"} icon={<GitBranch size={18} />} />
      </div>

      <Panel>
        <PanelHeader>
          <div>
            <h3 className="text-base font-semibold text-foreground">Run Analysis Cycle</h3>
            <p className="mt-1 text-sm text-muted-foreground">Runs a real ATLAS session cycle (market data → prediction → risk-checked decision record). No synthetic predictions.</p>
          </div>
        </PanelHeader>
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
          <label className="block">
            <span className="mb-1 block text-xs font-medium uppercase tracking-wider text-muted-foreground">Instrument</span>
            <select
              value={symbol}
              onChange={(e) => setSymbol(e.target.value)}
              className="h-10 rounded-lg border border-border/60 bg-background px-3 text-sm text-foreground"
            >
              {DEFAULT_SYMBOLS.map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </label>
          <button
            onClick={handleRunCycle}
            disabled={running}
            className="inline-flex h-10 items-center gap-2 rounded-lg bg-primary px-4 text-sm font-medium text-primary-foreground disabled:opacity-60"
          >
            {running ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />}
            {running ? "Running cycle..." : "Run analysis cycle"}
          </button>
          {sessionId && <span className="text-xs text-muted-foreground">Session: <span className="mono">{sessionId.slice(0, 8)}…</span></span>}
        </div>
        {runError && <div className="mt-3 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-sm text-red-200">{runError}</div>}
        {lastCycle && (
          <div className="mt-3 rounded-lg border border-white/[0.08] bg-white/[0.02] px-3 py-2 text-sm text-slate-200">
            <div className="flex flex-wrap gap-x-4 gap-y-1">
              <span>Status: <span className="font-medium">{lastCycle.status}</span></span>
              <span>Symbol: <span className="mono">{lastCycle.symbol}</span></span>
              <span>Prediction: <span className="mono">{lastCycle.prediction_id || "none"}</span></span>
              {lastCycle.reason && <span className="text-muted-foreground">Reason: {lastCycle.reason}</span>}
            </div>
          </div>
        )}
      </Panel>

      <Panel>
        <PanelHeader>
          <div>
            <h3 className="text-base font-semibold text-foreground">Prediction Records</h3>
            <p className="mt-1 text-sm text-muted-foreground">Real predictions from the ATLAS ledger (no synthetic data).</p>
          </div>
          <Badge variant={predictions.length ? "success" : "outline"}>{predictions.length ? "Live records" : "No data"}</Badge>
        </PanelHeader>

        {loading ? (
          <div className="text-sm text-muted-foreground">Loading predictions...</div>
        ) : error ? (
          <EmptyState title="Unable to load predictions" description={error} />
        ) : predictions.length === 0 ? (
          <EmptyState title="No prediction data yet" description="No predictions have been recorded yet. Use “Run analysis cycle” above to generate a real model prediction." />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead>
                <tr>
                  <th className="px-4 py-3 text-left">Time</th>
                  <th className="px-4 py-3 text-left">Instrument</th>
                  <th className="px-4 py-3 text-left">Type</th>
                  <th className="px-4 py-3 text-left">Direction</th>
                  <th className="px-4 py-3 text-left">Confidence</th>
                  <th className="px-4 py-3 text-left">Model</th>
                  <th className="px-4 py-3 text-left">Status</th>
                </tr>
              </thead>
              <tbody>
                {predictions.map((p) => (
                  <tr key={p.prediction_id} className="border-b border-white/[0.05] hover:bg-white/[0.02]">
                    <td className="px-4 py-3 text-xs text-muted-foreground">{new Date(p.decision_timestamp).toLocaleString()}</td>
                    <td className="px-4 py-3 text-sm text-foreground">{p.instrument} <span className="text-xs text-muted-foreground">{p.timeframe}</span></td>
                    <td className="px-4 py-3 text-xs text-slate-300">{p.prediction_type}</td>
                    <td className="px-4 py-3 text-xs">
                      <span className={p.direction === 1 ? "text-emerald-300" : p.direction === -1 ? "text-red-300" : "text-slate-300"}>
                        {p.direction === 1 ? "Long" : p.direction === -1 ? "Short" : "Neutral"}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-xs mono text-slate-300">{p.predicted_confidence != null ? `${(p.predicted_confidence * 100).toFixed(1)}%` : p.predicted_probability != null ? `${(p.predicted_probability * 100).toFixed(1)}%` : "—"}</td>
                    <td className="px-4 py-3 text-xs text-muted-foreground">{p.model_family} / {p.model_id}</td>
                    <td className="px-4 py-3 text-xs"><Badge variant={p.status === "MATURED" ? "success" : "default"}>{p.status}</Badge></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <div className="rounded-xl border border-amber-500/20 bg-amber-500/[0.05] px-4 py-3 text-sm text-amber-200/90">
        Predictions and model outputs are decision-support signals, not guaranteed trade instructions. RiskGate remains the final execution authority.
      </div>
    </div>
  );
}
