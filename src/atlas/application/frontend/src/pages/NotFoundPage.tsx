// ATLAS Application - Not Found Page
import { Panel, PanelHeader, PageHeader, Button } from "../components/ui";
import { useNavigate } from "react-router-dom";

export function NotFoundPage() {
  const navigate = useNavigate();
  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Navigation" title="Page Not Found" description="The requested page does not exist in the ATLAS workspace." />
      <Panel className="max-w-2xl">
        <PanelHeader><h3 className="text-base font-semibold text-foreground">Available Sections</h3></PanelHeader>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {[["Command Center", "/"], ["Market Observatory", "/market"], ["AI Intelligence", "/ai"], ["Portfolio & Positions", "/portfolio"], ["Risk Command Center", "/risk"], ["Trade Desk", "/trade"]].map(([label, path]) => (
            <button key={path} onClick={() => navigate(path)} className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-4 py-3 text-left text-sm text-slate-200 hover:bg-white/[0.05]">
              {label}
            </button>
          ))}
        </div>
        <div className="mt-5">
          <Button variant="secondary" onClick={() => navigate("/")}>Go to Command Center</Button>
        </div>
      </Panel>
    </div>
  );
}
