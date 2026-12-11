// ATLAS Application - Research Laboratory Page
import { Panel, PanelHeader, EmptyState, StatCard, PageHeader, Button } from "../components/ui";
import { FlaskConical, TestTubes, Percent, Sigma } from "lucide-react";

export function ResearchLabPage() {
  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Research" title="Research Laboratory" description="Backtesting, experiments, and strategy evaluation. Research outputs are separate from live/paper execution authority." />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard title="Backtests Run" value="0" subtitle="Total executions" icon={<FlaskConical size={18} />} />
        <StatCard title="Strategies Evaluated" value="0" subtitle="Unique strategies" icon={<TestTubes size={18} />} />
        <StatCard title="Win Rate" value="--" subtitle="Average across backtests" icon={<Percent size={18} />} />
        <StatCard title="Avg Expectancy" value="--" subtitle="Per-trade expectancy" icon={<Sigma size={18} />} />
      </div>
      <Panel>
        <PanelHeader>
          <div><h3 className="text-base font-semibold text-foreground">Recent Experiments</h3><p className="mt-1 text-sm text-muted-foreground">Backtests and strategy evaluations.</p></div>
          <Button variant="secondary" size="sm" disabled>New Backtest</Button>
        </PanelHeader>
        <EmptyState title="No experiments" description="No backtests or research experiments have been recorded yet." />
      </Panel>
    </div>
  );
}
