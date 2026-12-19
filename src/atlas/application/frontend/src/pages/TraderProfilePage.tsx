// ATLAS Trader Profile / Personalization (M4.8 foundation).
// The profile personalizes Home, Observatory, Scanner and AI Intelligence.
// Preferences never override RiskGate or execution rules.
import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { PageHeader, Panel, PanelHeader, Badge, Select, Label } from "../components/ui";
import {
  Save, Target, Activity, LayoutGrid, Filter, BrainCircuit, Calendar, Bell, FlaskConical,
  Briefcase, Shield, Server, Database, FileText, Settings, MonitorCheck,
} from "lucide-react";
import { api } from "../services/api";

// Secondary workspace tools live here instead of the sidebar.
const TOOLS = [
  { label: "Market Screener", hint: "Filter the whole tape", path: "/screener", icon: Filter },
  { label: "AI Intelligence", hint: "Model predictions", path: "/ai", icon: BrainCircuit },
  { label: "Opportunity Scanner", hint: "Ranked setups", path: "/opportunities", icon: Target },
  { label: "Economic Calendar", hint: "Scheduled events", path: "/calendar", icon: Calendar },
  { label: "Alerts", hint: "Price triggers", path: "/alerts", icon: Bell },
  { label: "Research Laboratory", hint: "Experiments", path: "/research", icon: FlaskConical },
  { label: "Portfolio & Positions", hint: "Exposure", path: "/portfolio", icon: Briefcase },
  { label: "Risk Command", hint: "Limits & gates", path: "/risk", icon: Shield },
  { label: "Execution Monitor", hint: "Order lifecycle", path: "/execution", icon: MonitorCheck },
  { label: "Infrastructure", hint: "Services health", path: "/infrastructure", icon: Server },
  { label: "Data & Ledger", hint: "Predictions & outcomes", path: "/data", icon: Database },
  { label: "Reports & Evidence", hint: "Audit trail", path: "/reports", icon: FileText },
  { label: "Settings", hint: "Workspace config", path: "/settings", icon: Settings },
];

type Profile = {
  user_id: string;
  primary_market: string;
  markets: string[];
  instruments: string[];
  trading_style: string;
  timeframes: string[];
  sessions: string[];
  notifications: boolean;
  created_at: string;
  updated_at: string;
};

const MARKETS = [
  { id: "forex", label: "Forex", description: "Currency pairs & sessions" },
  { id: "crypto", label: "Crypto", description: "Digital assets" },
  { id: "stocks", label: "Stocks", description: "Equities & ETFs" },
  { id: "commodities", label: "Commodities", description: "Oil, gold, gas" },
  { id: "indices", label: "Indices", description: "S&P, Nasdaq, FTSE" },
] as const;

const INSTRUMENTS_BY_MARKET: Record<string, { id: string; label: string }[]> = {
  forex: [
    { id: "EUR/USD", label: "EUR/USD" },
    { id: "GBP/USD", label: "GBP/USD" },
    { id: "USD/JPY", label: "USD/JPY" },
    { id: "USD/CHF", label: "USD/CHF" },
    { id: "AUD/USD", label: "AUD/USD" },
    { id: "USD/CAD", label: "USD/CAD" },
    { id: "NZD/USD", label: "NZD/USD" },
  ],
  crypto: [
    { id: "BTC/USD", label: "BTC/USD" },
    { id: "ETH/USD", label: "ETH/USD" },
    { id: "SOL/USD", label: "SOL/USD" },
  ],
  stocks: [
    { id: "AAPL", label: "AAPL" },
    { id: "SPY", label: "SPY" },
    { id: "QQQ", label: "QQQ" },
  ],
  commodities: [
    { id: "WTI", label: "WTI Crude" },
    { id: "NATGAS", label: "Natural Gas" },
    { id: "XAU/USD", label: "Gold (XAU/USD)" },
  ],
  indices: [
    { id: "SPX", label: "S&P 500" },
    { id: "NDX", label: "Nasdaq-100" },
  ],
};

const STYLES = [
  { id: "scalping", label: "Scalping (seconds–minutes)" },
  { id: "day_trading", label: "Day trading (intraday)" },
  { id: "swing_trading", label: "Swing trading (days–weeks)" },
  { id: "investing", label: "Investing (weeks–months)" },
] as const;

const TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"];
const SESSIONS = [
  { id: "sydney", label: "Sydney" },
  { id: "tokyo", label: "Tokyo" },
  { id: "london", label: "London" },
  { id: "new_york", label: "New York" },
];

export function TraderProfilePage() {
  const [profile, setProfile] = useState<Profile | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [saveStatus, setSaveStatus] = useState<string | null>(null);

  const [draft, setDraft] = useState<{
    primary_market: string;
    markets: string[];
    instruments: string[];
    trading_style: string;
    timeframes: string[];
    sessions: string[];
    notifications: boolean;
  } | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.getTraderProfile();
      setProfile(res);
      setDraft({
        primary_market: res.primary_market,
        markets: [...res.markets],
        instruments: [...res.instruments],
        trading_style: res.trading_style,
        timeframes: [...res.timeframes],
        sessions: [...res.sessions],
        notifications: res.notifications,
      });
    } catch (e: any) {
      setSaveStatus(e?.message || "Unable to load profile");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void load(); }, [load]);

  const toggle = (arr: string[], value: string) =>
    arr.includes(value) ? arr.filter((v) => v !== value) : [...arr, value];

  const handleSave = async () => {
    if (!draft) return;
    setSaving(true);
    setSaveStatus(null);
    try {
      const res = await api.updateTraderProfile({
        primary_market: draft.primary_market,
        markets: draft.markets,
        instruments: draft.instruments,
        trading_style: draft.trading_style,
        timeframes: draft.timeframes,
        sessions: draft.sessions,
        notifications: draft.notifications,
      });
      setProfile(res);
      setDraft({
        primary_market: res.primary_market,
        markets: [...res.markets],
        instruments: [...res.instruments],
        trading_style: res.trading_style,
        timeframes: [...res.timeframes],
        sessions: [...res.sessions],
        notifications: res.notifications,
      });
      setSaveStatus("Saved");
      setTimeout(() => setSaveStatus(null), 2000);
    } catch (e: any) {
      setSaveStatus(e?.message || "Failed to save profile");
    } finally {
      setSaving(false);
    }
  };

  const marketInstruments = MARKETS.flatMap((m) =>
    (draft?.markets.includes(m.id) ? INSTRUMENTS_BY_MARKET[m.id] : []).map((i) => ({ ...i, market: m.id }))
  );
  const selectedInstruments = new Set(draft?.instruments ?? []);

  if (loading) {
    return (
      <div className="flex h-[400px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
        <div className="text-sm text-muted-foreground">Loading profile…</div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Trader Profile"
        title="Your Trading Identity"
        description="Choose the markets, instruments and style ATLAS personalizes for you. Forex-first by default; change anytime. Preferences never override RiskGate."
      />

      {profile && (
        <div className="flex items-center gap-3 text-xs text-muted-foreground">
          <Badge variant="outline">User: {profile.user_id}</Badge>
          <Badge variant={profile.notifications ? "success" : "outline"}>
            {profile.notifications ? "Notifications on" : "Notifications off"}
          </Badge>
          <span className="text-muted-foreground">Updated {new Date(profile.updated_at).toLocaleString()}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Panel className="p-0">
          <PanelHeader>
            <div className="flex items-center gap-2"><Target size={16} /><h3 className="text-base font-semibold text-foreground">Markets & Instruments</h3></div>
          </PanelHeader>
          <div className="p-4 space-y-4">
            <div className="space-y-2">
              <Label className="text-xs font-semibold uppercase tracking-[0.14em] text-muted-foreground">Primary market</Label>
              <Select
                value={draft?.primary_market ?? ""}
                onChange={(e) => {
                  const m = e.target.value;
                  setDraft((d) => (!d ? null : { ...d, primary_market: m }));
                  // Auto-add primary market to markets if missing
                  setDraft((d) => {
                    if (!d) return null;
                    const markets = d.markets.includes(m) ? d.markets : [...d.markets, m];
                    const inst = INSTRUMENTS_BY_MARKET[m]?.map((i) => i.id);
                    const instruments = inst ? [...new Set([...d.instruments, ...inst])] : d.instruments;
                    return { ...d, markets, instruments };
                  });
                }}
              >
                {MARKETS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </Select>
            </div>

            <div className="space-y-2">
              <Label className="text-xs font-semibold uppercase tracking-[0.14em] text-muted-foreground">Markets to follow</Label>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-1">
                {MARKETS.map((m) => {
                  const active = (draft?.markets ?? []).includes(m.id);
                  return (
                    <button
                      key={m.id}
                      onClick={() =>
                        setDraft((d) =>
                          !d ? null : { ...d, markets: toggle(d.markets, m.id) }
                        )
                      }
                      className={`flex flex-col items-center gap-1 px-2 py-2 rounded-lg border text-xs transition ${active ? "bg-primary/10 border-primary text-foreground" : "bg-white/[0.02] border-white/[0.06] text-slate-300 hover:bg-white/[0.05]"}`}
                    >
                      <span className="text-[10px] font-semibold">{m.label}</span>
                      <span className="text-[9px] text-muted-foreground">{m.description}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-2">
              <Label className="text-xs font-semibold uppercase tracking-[0.14em] text-muted-foreground">Instruments</Label>
              <p className="text-[10px] text-muted-foreground">Only markets you follow appear below.</p>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-1">
                {marketInstruments.map((i) => {
                  const active = selectedInstruments.has(i.id);
                  return (
                    <button
                      key={i.id}
                      onClick={() =>
                        setDraft((d) =>
                          !d ? null : { ...d, instruments: toggle(d.instruments, i.id) }
                        )
                      }
                      className={`px-2 py-1.5 rounded-lg border text-xs transition ${active ? "bg-emerald-500/[0.10] border-emerald-500/40 text-emerald-300" : "bg-white/[0.02] border-white/[0.06] text-slate-300 hover:bg-white/[0.05]"}`}
                    >
                      {i.label}
                    </button>
                  );
                })}
                {marketInstruments.length === 0 && (
                  <span className="col-span-full text-[10px] text-muted-foreground">Select at least one market.</span>
                )}
              </div>
            </div>
          </div>
        </Panel>

        <Panel className="p-0">
          <PanelHeader>
            <div className="flex items-center gap-2"><Activity size={16} /><h3 className="text-base font-semibold text-foreground">Style & Sessions</h3></div>
          </PanelHeader>
          <div className="p-4 space-y-4">
            <div className="space-y-2">
              <Label className="text-xs font-semibold uppercase tracking-[0.14em] text-muted-foreground">Trading style</Label>
              <Select
                value={draft?.trading_style ?? ""}
                onChange={(e) => setDraft((d) => (!d ? null : { ...d, trading_style: e.target.value }))}
              >
                {STYLES.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
              </Select>
            </div>

            <div className="space-y-2">
              <Label className="text-xs font-semibold uppercase tracking-[0.14em] text-muted-foreground">Timeframes</Label>
              <div className="grid grid-cols-3 sm:grid-cols-6 gap-1">
                {TIMEFRAMES.map((tf) => {
                  const active = (draft?.timeframes ?? []).includes(tf);
                  return (
                    <button
                      key={tf}
                      onClick={() =>
                        setDraft((d) => (!d ? null : { ...d, timeframes: toggle(d.timeframes, tf) }))
                      }
                      className={`px-2 py-1.5 rounded-lg border text-[10px] transition ${active ? "bg-primary/10 border-primary text-foreground" : "bg-white/[0.02] border-white/[0.06] text-slate-300 hover:bg-white/[0.05]"}`}
                    >
                      {tf}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-2">
              <Label className="text-xs font-semibold uppercase tracking-[0.14em] text-muted-foreground">Preferred sessions</Label>
              <div className="grid grid-cols-2 gap-1">
                {SESSIONS.map((s) => {
                  const active = (draft?.sessions ?? []).includes(s.id);
                  return (
                    <button
                      key={s.id}
                      onClick={() =>
                        setDraft((d) => (!d ? null : { ...d, sessions: toggle(d.sessions, s.id) }))
                      }
                      className={`px-2 py-1.5 rounded-lg border text-[10px] transition ${active ? "bg-primary/10 border-primary text-foreground" : "bg-white/[0.02] border-white/[0.06] text-slate-300 hover:bg-white/[0.05]"}`}
                    >
                      {s.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-2">
              <Label className="text-xs font-semibold uppercase tracking-[0.14em] text-muted-foreground">Notifications</Label>
              <div className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={draft?.notifications ?? true}
                  onChange={(e) =>
                    setDraft((d) => (!d ? null : { ...d, notifications: e.target.checked }))
                  }
                  className="h-4 w-4 rounded border-white/[0.20] bg-[#0f1623] text-electric-blue focus:ring-0 accent-electric-blue"
                />
                <span className="text-xs text-slate-300">
                  Receive opportunity & signal updates
                </span>
              </div>
            </div>
          </div>
        </Panel>
      </div>

      <Panel className="p-0">
        <PanelHeader>
          <div className="flex items-center gap-2">
            <LayoutGrid size={16} />
            <h3 className="text-base font-semibold text-foreground">Workspace tools</h3>
          </div>
          <span className="text-[11px] text-muted-foreground">Moved out of the sidebar</span>
        </PanelHeader>
        <div className="grid grid-cols-2 gap-2 p-4 sm:grid-cols-3 lg:grid-cols-4">
          {TOOLS.map((tool) => {
            const Icon = tool.icon;
            return (
              <Link
                key={tool.path}
                to={tool.path}
                className="group flex items-start gap-2.5 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-2.5 transition hover:border-electric-blue/30 hover:bg-white/[0.04]"
              >
                <Icon size={16} className="mt-0.5 shrink-0 text-electric-blue/80" />
                <span className="min-w-0">
                  <span className="block truncate text-xs font-medium text-foreground">{tool.label}</span>
                  <span className="block truncate text-[10px] text-muted-foreground">{tool.hint}</span>
                </span>
              </Link>
            );
          })}
        </div>
      </Panel>

      <div className="pt-2">
        <button
          onClick={handleSave}
          disabled={saving || !draft}
          className="inline-flex h-10 items-center gap-2 rounded-lg bg-primary px-4 text-sm font-medium text-primary-foreground disabled:opacity-50"
        >
          <Save size={16} className={saving ? "animate-spin" : ""} />
          {saving ? "Saving…" : "Save profile"}
        </button>
        {saveStatus && (
          <div className={`mt-2 rounded bg-emerald-500/[0.10] border border-emerald-500/30 px-3 py-2 text-[11px] text-emerald-300`}>
            {saveStatus}
          </div>
        )}
      </div>
    </div>
  );
}
