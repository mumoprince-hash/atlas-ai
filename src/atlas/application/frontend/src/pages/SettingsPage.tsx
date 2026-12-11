// ATLAS Application - Settings Page
import { Panel, PanelHeader, Input, Label, PageHeader, Badge } from "../components/ui";
import { Shield, Palette, Server } from "lucide-react";

export function SettingsPage() {
  return (
    <div className="space-y-6">
      <PageHeader eyebrow="System" title="Settings" description="Application preferences, environment configuration, and safety policy visibility." />

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <Panel>
          <PanelHeader><div className="flex items-center gap-2"><Palette size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">Appearance</h3></div></PanelHeader>
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-4">
              <div><p className="text-sm font-medium text-foreground">Theme</p><p className="text-xs text-muted-foreground">Institutional dark theme</p></div>
              <select className="h-10 rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 text-sm text-foreground outline-none"><option>Dark (Default)</option></select>
            </div>
            <div className="flex items-center justify-between gap-4">
              <div><p className="text-sm font-medium text-foreground">Information Density</p><p className="text-xs text-muted-foreground">Layout spacing and table density</p></div>
              <select className="h-10 rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 text-sm text-foreground outline-none"><option>Balanced</option><option>Dense</option></select>
            </div>
          </div>
        </Panel>

        <Panel>
          <PanelHeader><div className="flex items-center gap-2"><Server size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">API Configuration</h3></div></PanelHeader>
          <div className="space-y-4">
            <div>
              <Label>Backend API URL</Label>
              <Input defaultValue="http://127.0.0.1:8000" readOnly />
              <p className="mt-2 text-xs text-muted-foreground">Configured at build/runtime via <span className="mono">VITE_API_BASE</span>.</p>
            </div>
            <div className="flex items-center justify-between rounded-xl border border-white/[0.06] bg-white/[0.02] px-4 py-3">
              <div><p className="text-sm font-medium text-foreground">WebSocket</p><p className="text-xs text-muted-foreground">Real-time health updates</p></div>
              <Badge variant="success">Enabled</Badge>
            </div>
          </div>
        </Panel>
      </div>

      <Panel>
        <PanelHeader><div className="flex items-center gap-2"><Shield size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">Safety & Permissions</h3></div><Badge variant="success">Enforced</Badge></PanelHeader>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {[
            "Paper trading only",
            "No live broker connectivity",
            "RiskGate independent and authoritative",
            "No automatic model promotion",
            "No automatic risk-limit modification",
            "Analytics are read-only",
          ].map((item) => (
            <div key={item} className="flex items-center gap-3 rounded-xl border border-white/[0.05] bg-white/[0.02] px-4 py-3 text-sm text-slate-200">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              {item}
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
}
