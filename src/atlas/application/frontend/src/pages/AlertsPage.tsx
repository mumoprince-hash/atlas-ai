// ATLAS Application - Price Alerts Page (M4.7)
// Price alerts notify you when a market price crosses your trigger level.
// Real data only - alerts are checked against live market data from providers.
import { useCallback, useEffect, useRef, useState } from "react";
import { PageHeader, Panel, PanelHeader, Input, Select, Label, Alert } from "../components/ui";
import { api } from "../services/api";
import { Trash2, RefreshCw } from "lucide-react";

type Alert = {
  alert_id: string;
  owner_id: string;
  instrument_id: string;
  symbol: string;
  asset_class: string;
  direction: "above" | "below";
  trigger_price: number;
  triggered: boolean;
  triggered_at: string | null;
  auto_trade: boolean;
  account_id: string | null;
  risk_pct: number | null;
  created_at: string;
  updated_at: string;
};

const DIRECTION_LABEL: Record<string, string> = { above: "Above", below: "Below" };
const DIRECTION_COLOR: Record<string, string> = { above: "text-emerald-400", below: "text-red-400" };

export function AlertsPage() {
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const [newAlert, setNewAlert] = useState({
    instrument_id: "",
    symbol: "",
    asset_class: "crypto",
    direction: "above" as "above" | "below",
    trigger_price: "",
    auto_trade: false,
    account_id: "demo",
  });
  const [creating, setCreating] = useState(false);
  const [deleting, setDeleting] = useState<Set<string>>(new Set());
  const [sweeping, setSweeping] = useState(false);
  const [sweepResult, setSweepResult] = useState<{
    checked: number;
    triggered: number;
    executed: number;
    results: Array<{ alert_id: string; symbol: string; status: string; reason?: string | null }>;
  } | null>(null);
  const intervalRef = useRef<number | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.listAlerts();
      setAlerts((res || []) as Alert[]);
    } catch (e: any) {
      setError(e?.message || "Unable to load alerts.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
    // Auto-check alerts every 30 seconds
    intervalRef.current = window.setInterval(() => {
      void checkAlerts();
    }, 30_000);
    return () => {
      if (intervalRef.current !== null) window.clearInterval(intervalRef.current);
    };
  }, [load]);

  const checkAlerts = async () => {
    setChecking(true);
    try {
      const res = await api.checkAlerts();
      const newlyTriggered = (res || []) as Alert[];
      setAlerts((prev) => {
        const updated = [...prev];
        for (const nt of newlyTriggered) {
          const idx = updated.findIndex((a) => a.alert_id === nt.alert_id);
          if (idx >= 0) updated[idx] = nt;
          else updated.push(nt);
        }
        return updated;
      });
    } catch (e: any) {
      setError(e?.message || "Failed to check alerts.");
    } finally {
      setChecking(false);
    }
  };

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    setCreating(true);
    setError(null);
    try {
      const res = await api.createAlert({
        instrument_id: newAlert.instrument_id,
        symbol: newAlert.symbol,
        asset_class: newAlert.asset_class,
        direction: newAlert.direction,
        trigger_price: parseFloat(newAlert.trigger_price),
        auto_trade: newAlert.auto_trade,
        account_id: newAlert.auto_trade ? newAlert.account_id : undefined,
      });
      setAlerts((prev) => [res as Alert, ...prev]);
      setNewAlert({
        instrument_id: "",
        symbol: "",
        asset_class: "crypto",
        direction: "above",
        trigger_price: "",
        auto_trade: false,
        account_id: "demo",
      });
    } catch (e: any) {
      setError(e?.message || "Failed to create alert.");
    } finally {
      setCreating(false);
    }
  };

  const handleDelete = async (alertId: string) => {
    setDeleting((prev) => new Set([...prev, alertId]));
    try {
      await api.deleteAlert(alertId);
      setAlerts((prev) => prev.filter((a) => a.alert_id !== alertId));
    } catch (e: any) {
      setError(e?.message || "Failed to delete alert.");
    } finally {
      setDeleting((prev) => {
        const n = new Set(prev);
        n.delete(alertId);
        return n;
      });
    }
  };

  const activeAlerts = alerts.filter((a) => !a.triggered);
  const triggeredAlerts = alerts.filter((a) => a.triggered);

  const toggleAutoTrade = async (alert: Alert) => {
    try {
      const res = await api.setAlertAutoTrade(alert.alert_id, {
        enabled: !alert.auto_trade,
        account_id: alert.account_id ?? "demo",
        risk_pct: alert.risk_pct ?? undefined,
      });
      setAlerts((prev) =>
        prev.map((a) =>
          a.alert_id === alert.alert_id
            ? { ...a, auto_trade: res.auto_trade, account_id: res.account_id, risk_pct: res.risk_pct }
            : a
        )
      );
    } catch (e: any) {
      setError(e?.message || "Could not change auto-trade on this alert.");
    }
  };

  const sweep = async () => {
    setSweeping(true);
    setError(null);
    try {
      const res = await api.sweepAlerts({ account_id: "demo" });
      setSweepResult(res);
      await load();
    } catch (e: any) {
      setError(e?.message || "Alert sweep failed.");
    } finally {
      setSweeping(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Alerts"
        title="Price Alerts"
        description="Get notified when a market price crosses your trigger level. Alerts are checked automatically every 30 seconds; an alert with auto-trade on also opens a demo trade, but only after the live read and RiskGate both approve it."
        actions={
          <div className="flex items-center gap-2">
            <button
              onClick={() => void sweep()}
              disabled={sweeping}
              className="inline-flex h-9 items-center gap-1 rounded-lg border border-electric-blue/40 bg-electric-blue/[0.10] px-2 text-[10px] text-foreground disabled:opacity-50"
              title="Check every alert against live closes and execute auto-trade alerts"
            >
              <RefreshCw size={14} className={sweeping ? "animate-spin" : ""} />
              Sweep &amp; execute
            </button>
            <button
              onClick={() => void checkAlerts()}
              disabled={checking}
              className="inline-flex h-9 items-center gap-1 rounded-lg border border-white/[0.08] bg-[#0f1623] px-2 text-[10px] text-foreground disabled:opacity-50"
            >
              <RefreshCw size={14} className={checking ? "animate-spin" : ""} />
              Check now
            </button>
          </div>
        }
      />

      {sweepResult && (
        <Panel className="p-4">
          <div className="flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
            <span className="text-sm font-semibold text-foreground">Sweep result</span>
            <span>{sweepResult.checked} checked</span>
            <span>{sweepResult.triggered} triggered</span>
            <span>{sweepResult.executed} executed</span>
          </div>
          {sweepResult.results.filter((r) => r.status !== "watching").length > 0 && (
            <ul className="mt-2 space-y-1">
              {sweepResult.results
                .filter((r) => r.status !== "watching")
                .map((r) => (
                  <li key={r.alert_id} className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
                    <span className="font-medium text-foreground">{r.symbol}</span>
                    <span className="uppercase tracking-wide">{r.status.replace(/_/g, " ")}</span>
                    {r.reason && <span>— {r.reason}</span>}
                  </li>
                ))}
            </ul>
          )}
        </Panel>
      )}

      {error && <div className="rounded-lg border border-red-500/30 bg-red-500/[0.10] px-3 py-2 text-sm text-red-200">{error}</div>}

      {loading && (
        <div className="flex h-[300px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
          <p className="text-sm text-muted-foreground">Loading alerts…</p>
        </div>
      )}

      {!loading && alerts.length === 0 && (
        <Panel className="p-6">
          <PanelHeader><h3 className="text-base font-semibold text-foreground">No alerts</h3></PanelHeader>
          <div className="text-sm text-muted-foreground">
            No price alerts configured. Create an alert below to be notified when a market price reaches your trigger level.
          </div>
        </Panel>
      )}

      {!loading && alerts.length > 0 && (
        <>
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            {/* Active alerts */}
            <Panel className="xl:col-span-7 p-0">
              <PanelHeader>
                <div className="flex items-center justify-between">
                  <div>
                    <h3 className="text-base font-semibold text-foreground">Active Alerts</h3>
                    <p className="mt-1 text-sm text-muted-foreground">
                      {activeAlerts.length} active <span className="text-xs text-muted-foreground">(checking every 30s)</span>
                    </p>
                  </div>
                </div>
              </PanelHeader>
              <div className="divide-y divide-white/[0.06]">
                {activeAlerts.length === 0 ? (
                  <div className="p-6 text-center text-xs text-muted-foreground">
                    No active alerts. All alerts have been triggered or deleted.
                  </div>
                ) : (
                  activeAlerts.map((a) => (
                    <div key={a.alert_id} className="p-4 flex items-center justify-between gap-3 hover:bg-white/[0.02]">
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-medium text-foreground truncate">{a.symbol}</span>
                          <span className="text-[10px] text-muted-foreground">{a.asset_class}</span>
                          <span className={`ml-auto inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${DIRECTION_COLOR[a.direction]}`}>
                            {DIRECTION_LABEL[a.direction]}
                          </span>
                        </div>
                        <div className="mt-1 text-xs">
                          <span className="text-muted-foreground">Trigger at </span>
                          <span className="font-mono text-slate-200">{a.trigger_price}</span>
                          <span className="ml-2 text-[10px] text-muted-foreground">Created {new Date(a.created_at).toLocaleDateString()}</span>
                          {a.auto_trade && (
                            <span className="ml-2 inline-flex items-center rounded-full border border-electric-blue/40 px-2 py-0.5 text-[10px] font-semibold text-electric-blue">
                              auto-trade → {a.account_id ?? "demo"}
                            </span>
                          )}
                        </div>
                      </div>
                      <div className="flex items-end gap-2">
                        <button
                          onClick={() => void toggleAutoTrade(a)}
                          className={`h-8 rounded-lg border px-2 text-[10px] ${
                            a.auto_trade
                              ? "border-electric-blue/40 bg-electric-blue/[0.10] text-electric-blue"
                              : "border-white/[0.08] text-muted-foreground hover:bg-white/[0.04]"
                          }`}
                          title="When this alert fires, open a demo trade that must still pass the live read and RiskGate"
                        >
                          {a.auto_trade ? "Auto-trade on" : "Auto-trade off"}
                        </button>
                        <button
                          onClick={() => handleDelete(a.alert_id)}
                          disabled={deleting.has(a.alert_id)}
                          className="h-8 rounded-lg border border-red-500/30 px-2 text-[10px] text-red-300 disabled:opacity-50 hover:bg-red-500/[0.1]"
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                    </div>
                  ))
                )}
              </div>
            </Panel>

            {/* Triggered alerts */}
            <Panel className="xl:col-span-5 p-0">
              <PanelHeader>
                <div className="flex items-center justify-between">
                  <div>
                    <h3 className="text-base font-semibold text-foreground">Triggered Alerts</h3>
                    <p className="mt-1 text-sm text-muted-foreground">{triggeredAlerts.length} fired</p>
                  </div>
                </div>
              </PanelHeader>
              {triggeredAlerts.length === 0 ? (
                <div className="p-6 text-center text-xs text-muted-foreground">
                  No triggered alerts yet. When a price crosses your trigger level, it will appear here.
                </div>
              ) : (
                <div className="divide-y divide-white/[0.06]">
                  {triggeredAlerts.map((a) => (
                    <div key={a.alert_id} className="p-4 flex items-center justify-between gap-3 hover:bg-white/[0.02]">
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-medium text-foreground truncate">{a.symbol}</span>
                          <span className="text-[10px] font-bold text-emerald-400">{DIRECTION_LABEL[a.direction]}</span>
                          <span className="text-[10px] text-slate-500">Triggered</span>
                        </div>
                        <div className="mt-1 text-xs">
                          <span className="text-muted-foreground">Triggered at </span>
                          <span className="font-mono text-emerald-400">{a.trigger_price}</span>
                          <span className="ml-2 text-[10px] text-muted-foreground">{a.triggered_at ? new Date(a.triggered_at).toLocaleDateString() : "—"}</span>
                        </div>
                      </div>
                      <div className="flex items-end gap-2">
                        <button
                          onClick={() => handleDelete(a.alert_id)}
                          disabled={deleting.has(a.alert_id)}
                          className="h-8 rounded-lg border border-red-500/30 px-2 text-[10px] text-red-300 disabled:opacity-50 hover:bg-red-500/[0.1]"
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </Panel>
          </div>
        </>
      )}

      {/* Create alert form */}
      <Panel className="p-0">
        <PanelHeader>
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-foreground">Create Alert</h3>
              <p className="mt-1 text-sm text-muted-foreground">Set a price level to be notified when the market reaches it.</p>
            </div>
          </div>
        </PanelHeader>
        <form onSubmit={handleCreate} className="p-4 space-y-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div className="col-span-2 sm:col-span-1">
            <Label>Instrument (canonical ID)</Label>
            <Input
              value={newAlert.instrument_id}
              onChange={(e) => setNewAlert({ ...newAlert, instrument_id: e.target.value })}
              placeholder="e.g. CRYPTO:BTC/USD:COINBASE"
            />
          </div>
          <div className="col-span-2 sm:col-span-1">
            <Label>Symbol</Label>
            <Input
              value={newAlert.symbol}
              onChange={(e) => setNewAlert({ ...newAlert, symbol: e.target.value })}
              placeholder="e.g. BTC/USD"
            />
          </div>
          <div className="col-span-2 sm:col-span-1">
            <Label>Asset Class</Label>
            <Select
              value={newAlert.asset_class}
              onChange={(e) => setNewAlert({ ...newAlert, asset_class: e.target.value as "crypto" | "forex" | "stocks" | "commodities" | "indices" })}
              className="flex h-10 w-full rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 py-2 text-sm text-foreground outline-none"
            >
              <option value="forex">Forex</option>
              <option value="crypto">Crypto</option>
              <option value="stocks">Stocks</option>
              <option value="commodities">Commodities</option>
              <option value="indices">Indices</option>
            </Select>
          </div>
          <div className="col-span-2 sm:col-span-1">
            <Label>Direction</Label>
            <Select
              value={newAlert.direction}
              onChange={(e) => setNewAlert({ ...newAlert, direction: e.target.value as "above" | "below" })}
              className="flex h-10 w-full rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 py-2 text-sm text-foreground outline-none"
            >
              <option value="above">Above (≥ trigger price)</option>
              <option value="below">Below (≤ trigger price)</option>
            </Select>
          </div>
          <div className="col-span-2 sm:col-span-1">
            <Label>Trigger Price</Label>
            <Input
              type="number"
              step="any"
              value={newAlert.trigger_price}
              onChange={(e) => setNewAlert({ ...newAlert, trigger_price: e.target.value })}
              placeholder="e.g. 50000"
            />
          </div>
          <div className="col-span-2 sm:col-span-1">
            <Label>On trigger</Label>
            <label className="flex h-10 items-center gap-2 rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 text-xs text-foreground">
              <input
                type="checkbox"
                checked={newAlert.auto_trade}
                onChange={(e) => setNewAlert({ ...newAlert, auto_trade: e.target.checked })}
              />
              Place a demo trade (needs the live read + RiskGate)
            </label>
          </div>
          {newAlert.auto_trade && (
            <div className="col-span-2 sm:col-span-1">
              <Label>Demo account</Label>
              <Input
                value={newAlert.account_id}
                onChange={(e) => setNewAlert({ ...newAlert, account_id: e.target.value })}
                placeholder="demo"
              />
            </div>
          )}
          <div className="col-span-2">
            <button
              type="submit"
              disabled={creating || !newAlert.instrument_id || !newAlert.symbol || !newAlert.trigger_price}
              className="w-full py-2 rounded-lg bg-primary px-3 text-sm font-medium text-primary-foreground disabled:opacity-50"
            >
              {creating ? "Creating…" : "Create Alert"}
            </button>
          </div>
        </form>
      </Panel>
    </div>
  );
}
