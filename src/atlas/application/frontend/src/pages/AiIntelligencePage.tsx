// ATLAS Application - AI Intelligence Page
import { Panel, PanelHeader, EmptyState, PageHeader, StatCard, Badge } from "../components/ui";
import { BrainCircuit, Target, Gauge, GitBranch } from "lucide-react";

export function AiIntelligencePage() {
  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Intelligence" title="AI Intelligence" description="Model predictions, calibration, and attribution. Outputs are analytical signals and must be reviewed alongside risk controls." />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard title="Active Models" value="--" subtitle="No model registry data" icon={<BrainCircuit size={18} />} />
        <StatCard title="Predictions" value="--" subtitle="Recorded predictions" icon={<Target size={18} />} />
        <StatCard title="Calibration" value="--" subtitle="Requires matured outcomes" icon={<Gauge size={18} />} />
        <StatCard title="Attribution" value="--" subtitle="Model/strategy contribution" icon={<GitBranch size={18} />} />
      </div>
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
        <Panel>
          <PanelHeader><div><h3 className="text-base font-semibold text-foreground">Model Performance</h3><p className="mt-1 text-sm text-muted-foreground">Prediction quality over time.</p></div><Badge variant="outline">No data</Badge></PanelHeader>
          <EmptyState title="No prediction data" description="Run a validation session to generate model predictions and performance metrics." />
        </Panel>
        <Panel>
          <PanelHeader><div><h3 className="text-base font-semibold text-foreground">Calibration</h3><p className="mt-1 text-sm text-muted-foreground">Confidence vs. realized outcomes.</p></div><Badge variant="outline">No data</Badge></PanelHeader>
          <EmptyState title="No calibration data" description="Calibration metrics require matured predictions with outcomes." />
        </Panel>
        <Panel>
          <PanelHeader><div><h3 className="text-base font-semibold text-foreground">Attribution</h3><p className="mt-1 text-sm text-muted-foreground">Contribution by model and regime.</p></div><Badge variant="outline">No data</Badge></PanelHeader>
          <EmptyState title="No attribution data" description="Attribution becomes available when validation results are persisted." />
        </Panel>
      </div>
      <div className="rounded-xl border border-amber-500/20 bg-amber-500/[0.05] px-4 py-3 text-sm text-amber-200/90">
        Predictions and model outputs are decision-support signals, not guaranteed trade instructions. RiskGate remains the final execution authority.
      </div>
    </div>
  );
}
