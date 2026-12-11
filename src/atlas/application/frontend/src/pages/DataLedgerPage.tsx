// ATLAS Application - Data & Ledger Page
import { Panel, PanelHeader, EmptyState, PageHeader, StatCard } from "../components/ui";
import { Database, FileClock, Clock3, Link2 } from "lucide-react";

export function DataLedgerPage() {
  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Data" title="Data & Ledger" description="Predictions, matured outcomes, accounting records, and historical ledger data." />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard title="Total Predictions" value="0" subtitle="Recorded predictions" icon={<Database size={18} />} />
        <StatCard title="Matured Outcomes" value="0" subtitle="Resolved outcomes" icon={<FileClock size={18} />} />
        <StatCard title="Pending Outcomes" value="0" subtitle="Awaiting maturity" icon={<Clock3 size={18} />} />
        <StatCard title="Ledger Links" value="0" subtitle="Accounting links" icon={<Link2 size={18} />} />
      </div>
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <Panel>
          <PanelHeader><div><h3 className="text-base font-semibold text-foreground">Recent Predictions</h3><p className="mt-1 text-sm text-muted-foreground">Latest model prediction records.</p></div></PanelHeader>
          <EmptyState title="No predictions" description="No predictions have been recorded yet. Start a validation session to generate predictions." />
        </Panel>
        <Panel>
          <PanelHeader><div><h3 className="text-base font-semibold text-foreground">Matured Outcomes</h3><p className="mt-1 text-sm text-muted-foreground">Resolved outcomes from prior predictions.</p></div></PanelHeader>
          <EmptyState title="No outcomes" description="No outcomes have matured yet. Outcomes require sufficient historical data." />
        </Panel>
      </div>
    </div>
  );
}
