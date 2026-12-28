// ATLAS Application - Settings Page
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Panel, PanelHeader, Input, Label, PageHeader, Badge, Alert } from "../components/ui";
import { api } from "../services/api";
import type { WhopBrokerAccount } from "../services/api";
import { Shield, Palette, Server, Wallet, ExternalLink } from "lucide-react";

export function SettingsPage() {
  const [whop, setWhop] = useState<WhopBrokerAccount | null>(null);

  useEffect(() => {
    let active = true;
    api.getWhopBrokerAccount()
      .then((res) => { if (active) setWhop(res); })
      .catch(() => { if (active) setWhop(null); });
    return () => { active = false; };
  }, []);

  return (
    <div className="space-y-6">
      <PageHeader eyebrow="System" title="Settings" description="Application preferences, Whop broker configuration, and safety policy visibility." />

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
        <PanelHeader>
          <div className="flex items-center gap-2"><Wallet size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">Whop Trading Integration</h3></div>
          <Badge variant={whop?.configured ? "success" : "outline"}>
            {whop?.configured ? `${whop.environment} · ${whop.has_account ? "subaccount ready" : "no subaccount"}` : "WHOP_API_KEY not set"}
          </Badge>
        </PanelHeader>
        <div className="space-y-4 text-sm text-foreground">
          <p className="text-muted-foreground">
            Whop powers the account, funding, market discovery, live execution, and position feeds inside ATLAS. The API key stays on the server; the browser never sees it. Every live order still goes through RiskGate and carries an Idempotency-Key.
          </p>
          {whop?.configured ? (
            <>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                  <div className="text-[10px] uppercase tracking-[0.12em] text-muted-foreground">Environment</div>
                  <div className="mt-1 mono text-sm">{whop.environment}</div>
                </div>
                <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                  <div className="text-[10px] uppercase tracking-[0.12em] text-muted-foreground">API version date</div>
                  <div className="mt-1 mono text-sm">{whop.api_version_date}</div>
                </div>
                <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                  <div className="text-[10px] uppercase tracking-[0.12em] text-muted-foreground">Your subaccount</div>
                  <div className="mt-1 mono text-sm">{whop.account_id || "Not created yet"}</div>
                </div>
              </div>
              <Alert
                title="Set your trading fees"
                description="Set my fees in my Whop dashboard on the Subaccounts page, under Fees."
              />
              <div className="flex flex-wrap items-center gap-3">
                <Link to="/portfolio" className="inline-flex items-center gap-1 text-xs text-electric-blue hover:underline">
                  Manage funding & equity in Portfolio <ExternalLink size={11} />
                </Link>
                <Link to="/trade" className="inline-flex items-center gap-1 text-xs text-electric-blue hover:underline">
                  Open Trade Desk <ExternalLink size={11} />
                </Link>
              </div>
            </>
          ) : (
            <Alert
              title="Connect your Whop key"
              description="Add WHOP_API_KEY to the server .env (use WHOP_ENVIRONMENT=sandbox for testing), then restart ATLAS. Sandbox keys come from sandbox.whop.com/dashboard/developer; production keys from whop.com/dashboard/developer."
            />
          )}
        </div>
      </Panel>

      <Panel>
        <PanelHeader><div className="flex items-center gap-2"><Shield size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">Safety & Permissions</h3></div><Badge variant="success">Enforced</Badge></PanelHeader>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {[
            "Paper trading simulation available alongside live Whop venue",
            "Server-side WHOP_API_KEY (never exposed to the browser)",
            "RiskGate independent and authoritative for every venue",
            "Idempotency-Key on every Whop order and cancellation",
            "No automatic model promotion",
            "No automatic risk-limit modification",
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
