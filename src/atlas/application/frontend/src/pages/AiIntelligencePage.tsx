// ATLAS Application - AI Intelligence Page
import { useEffect, useState } from "react";
import { Panel, PanelHeader, EmptyState, PageHeader, StatCard, Badge } from "../components/ui";
import { BrainCircuit, Target, Gauge, GitBranch } from "lucide-react";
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

export function AiIntelligencePage() {
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        setLoading(true);
        const res = await api.getPredictions(50);
        setPredictions((res.predictions || []) as Prediction[]);
      } catch (e: any) {
        setError(e?.message || "Unable to load predictions");
      } finally {
        setLoading(false);
      }
    })();
  }, []);

  const modelCount = new Set(predictions.map((p) => `${p.model_family}:${p.model_id}`)).size;
  const latest = predictions[0];

  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Intelligence" title="AI Intelligence" description="Real model predictions recorded by ATLAS. Outputs are decision-support signals and must be reviewed alongside risk controls." />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard title="Active Models" value={String(modelCount || 0)} subtitle={modelCount ? "Models with recorded predictions" : "No model registry data"} icon={<BrainCircuit size={18} />} />
        <StatCard title="Predictions" value={String(predictions.length)} subtitle="Recorded predictions" icon={<Target size={18} />} />
        <StatCard title="Calibration" value={latest?.predicted_confidence != null ? `${(latest.predicted_confidence * 100).toFixed(1)}%` : "--"} subtitle="Latest prediction confidence" icon={<Gauge size={18} />} />
        <StatCard title="Attribution" value={latest?.model_family || "--"} subtitle={latest ? "Latest model family" : "Model/strategy contribution"} icon={<GitBranch size={18} />} />
      </div>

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
          <EmptyState title="No prediction data yet" description="No predictions have been recorded yet. Run a session/cycle to generate real model predictions and they will appear here." />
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
