// ATLAS Application - Execution Monitor Page
import { Panel, PanelHeader, EmptyState, PageHeader, StatCard } from "../components/ui";
import { Activity, CheckCircle2, Gauge, Receipt } from "lucide-react";

export function ExecutionMonitorPage() {
  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Execution" title="Execution Monitor" description="Track orders, fills, slippage, fees, and execution quality across paper-trading activity." />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard title="Total Orders" value="0" subtitle="Submitted orders" icon={<Activity size={18} />} />
        <StatCard title="Total Fills" value="0" subtitle="Completed fills" icon={<CheckCircle2 size={18} />} />
        <StatCard title="Avg Slippage" value="--" subtitle="Basis points" icon={<Gauge size={18} />} />
        <StatCard title="Total Fees" value="0.00" subtitle="Execution costs" icon={<Receipt size={18} />} />
      </div>
      <Panel>
        <PanelHeader><div><h3 className="text-base font-semibold text-foreground">Execution History</h3><p className="mt-1 text-sm text-muted-foreground">Order lifecycle and fill outcomes.</p></div></PanelHeader>
        <EmptyState title="No executions" description="Submit a paper order through the Trade Desk to see execution history here." />
      </Panel>
    </div>
  );
}
