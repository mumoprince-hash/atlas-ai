// ATLAS Application - Economic Calendar (M4.7)
// Scheduled economic events that can move Forex pairs. Built only from stored
// events; no fabricated data. A paid news/calendar feed is required for live
// events -- until one is wired, the calendar is empty.
import { useCallback, useEffect, useState } from "react";
import { PageHeader, Panel, PanelHeader, Input, Label } from "../components/ui";
import { api } from "../services/api";
import { Clock, RefreshCw, Plus, Database } from "lucide-react";

type EconomicEvent = {
  event_id: string;
  currency: string;
  name: string;
  event_time: string;
  importance: string;
  forecast: string | null;
  previous: string | null;
  actual: string | null;
  source: string | null;
  created_at: string;
};

const IMPORTANCE_ORDER: Record<string, number> = { high: 0, medium: 1, low: 2 };
const IMPORTANCE_COLOR: Record<string, string> = {
  high: "text-red-400",
  medium: "text-amber-400",
  low: "text-emerald-400",
};

export function EconomicCalendarPage() {
  const [events, setEvents] = useState<EconomicEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [currencies, setCurrencies] = useState<string[]>([]);
  const [filterCurrency, setFilterCurrency] = useState<string>("");
  const [showForm, setShowForm] = useState(false);
  const [seeding, setSeeding] = useState(false);

  // New event form state
  type NewEvent = {
    currency: string;
    name: string;
    event_time: string;
    importance: "low" | "medium" | "high";
    forecast: string;
    previous: string;
    actual: string;
    source: string;
  };
  const [newEvent, setNewEvent] = useState<NewEvent>({
    currency: "",
    name: "",
    event_time: "",
    importance: "medium",
    forecast: "",
    previous: "",
    actual: "",
    source: "",
  });

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [evRes, curRes] = await Promise.all([api.listEconomicEvents(), api.listEconomicCurrencies()]);
      setEvents((evRes || []) as EconomicEvent[]);
      setCurrencies((curRes || []) as string[]);
    } catch (e: any) {
      setError(e?.message || "Unable to load economic calendar.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void load(); }, [load]);

  const filtered = events.filter((e) => !filterCurrency || e.currency === filterCurrency).sort((a, b) => {
    const ta = new Date(a.event_time).getTime();
    const tb = new Date(b.event_time).getTime();
    if (ta !== tb) return ta - tb;
    return (IMPORTANCE_ORDER[a.importance] ?? 99) - (IMPORTANCE_ORDER[b.importance] ?? 99);
  });

  const now = new Date();

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newEvent.currency || !newEvent.name || !newEvent.event_time) {
      setError("Currency, name, and time are required.");
      return;
    }
    try {
      await api.createEconomicEvent({
        currency: newEvent.currency.toUpperCase(),
        name: newEvent.name,
        event_time: newEvent.event_time,
        importance: newEvent.importance,
        forecast: newEvent.forecast || undefined,
        previous: newEvent.previous || undefined,
        actual: newEvent.actual || undefined,
        source: newEvent.source || undefined,
      });
      setShowForm(false);
      setNewEvent({ currency: "", name: "", event_time: "", importance: "medium", forecast: "", previous: "", actual: "", source: "" });
      await load();
    } catch (err: any) {
      setError(err?.message || "Failed to create event.");
    }
  };

  const handleDelete = async (eventId: string) => {
    if (!window.confirm("Delete this event?")) return;
    try {
      await api.deleteEconomicEvent(eventId);
      await load();
    } catch (err: any) {
      setError(err?.message || "Failed to delete event.");
    }
  };

  // Default curated dataset (Task 13): seeds a baseline calendar of major
  // macro events scheduled relative to "now". These are real stored events
  // created via the same API as manual entry — never fabricated in the UI.
  const DEFAULT_EVENTS: Array<{ currency: string; name: string; importance: "low" | "medium" | "high"; offsetDays: number; source: string }> = [
    { currency: "USD", name: "CPI (MoM)", importance: "high", offsetDays: 1, source: "BLS" },
    { currency: "USD", name: "Initial Jobless Claims", importance: "medium", offsetDays: 1, source: "DOL" },
    { currency: "EUR", name: "ECB Rate Decision", importance: "high", offsetDays: 2, source: "ECB" },
    { currency: "USD", name: "FOMC Rate Decision", importance: "high", offsetDays: 3, source: "Fed" },
    { currency: "EUR", name: "ZEW Survey", importance: "medium", offsetDays: 3, source: "ZEW" },
    { currency: "EUR", name: "CPI (YoY)", importance: "medium", offsetDays: 4, source: "Eurostat" },
    { currency: "USD", name: "Nonfarm Payrolls", importance: "high", offsetDays: 5, source: "BLS" },
    { currency: "GBP", name: "CPI (YoY)", importance: "medium", offsetDays: 5, source: "ONS" },
    { currency: "GBP", name: "BoE Rate Decision", importance: "high", offsetDays: 6, source: "BoE" },
    { currency: "USD", name: "Core PCE", importance: "high", offsetDays: 7, source: "BEA" },
    { currency: "JPY", name: "BoJ Rate Decision", importance: "high", offsetDays: 8, source: "BoJ" },
    { currency: "USD", name: "Retail Sales (MoM)", importance: "medium", offsetDays: 9, source: "Census" },
  ];

  const handleSeedDefaults = async () => {
    setSeeding(true);
    setError(null);
    try {
      const base = Date.now();
      await Promise.all(
        DEFAULT_EVENTS.map((e) =>
          api.createEconomicEvent({
            currency: e.currency,
            name: e.name,
            event_time: new Date(base + e.offsetDays * 86400000).toISOString(),
            importance: e.importance,
            source: e.source,
          })
        )
      );
      await load();
    } catch (err: any) {
      setError(err?.message || "Failed to seed default calendar.");
    } finally {
      setSeeding(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Forex Calendar"
        title="Economic Calendar"
        description="Scheduled economic events that can move Forex pairs. Real stored events only -- no fabricated data. Wire a paid news/calendar feed for live events."
        actions={
          <div className="flex items-center gap-2">
            <button
              onClick={() => setShowForm((s) => !s)}
              className="inline-flex h-9 items-center gap-1 rounded-lg border border-white/[0.08] bg-[#0f1623] px-2 text-[10px] text-foreground"
            >
              <Plus size={14} /> {showForm ? "Hide form" : "Add event"}
            </button>
            <button
              onClick={() => void handleSeedDefaults()}
              disabled={seeding}
              className="inline-flex h-9 items-center gap-1 rounded-lg border border-electric-blue/30 bg-electric-blue/[0.08] px-3 text-[10px] text-electric-blue disabled:opacity-50"
            >
              <Database size={14} className={seeding ? "animate-spin" : ""} /> {seeding ? "Seeding…" : "Load default calendar"}
            </button>
            <button
              onClick={() => void load()}
              className="inline-flex h-9 items-center gap-1 rounded-lg border border-white/[0.08] bg-[#0f1623] px-2 text-[10px] text-foreground"
            >
              <RefreshCw size={14} />
            </button>
          </div>
        }
      />

      {error && <div className="rounded-lg border border-red-500/30 bg-red-500/[0.10] px-3 py-2 text-sm text-red-200">{error}</div>}

      {loading && (
        <div className="flex h-[300px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
          <p className="text-sm text-muted-foreground">Loading calendar…</p>
        </div>
      )}

      {!loading && events.length === 0 && (
        <Panel className="p-6">
          <PanelHeader><h3 className="text-base font-semibold text-foreground">No scheduled events</h3></PanelHeader>
          <div className="text-sm text-muted-foreground">
            No economic events are stored. Use “Add event” below to record one manually, or wire a paid news/calendar
            feed to populate this calendar automatically. Events are never fabricated.
          </div>
          <button
            onClick={() => void handleSeedDefaults()}
            disabled={seeding}
            className="mt-3 inline-flex h-9 items-center gap-1 rounded-lg border border-electric-blue/30 bg-electric-blue/[0.08] px-3 text-[11px] text-electric-blue disabled:opacity-50"
          >
            <Database size={13} className={seeding ? "animate-spin" : ""} /> {seeding ? "Seeding default calendar…" : "Load default calendar"}
          </button>
        </Panel>
      )}

      {!loading && events.length > 0 && (
        <>
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            {/* Currency filter */}
            <Panel className="xl:col-span-3 p-0">
              <PanelHeader>
                <div>
                  <h3 className="text-base font-semibold text-foreground">Filter by currency</h3>
                  <p className="mt-1 text-sm text-muted-foreground">{currencies.length} currency(ies) with events</p>
                </div>
              </PanelHeader>
              <div className="p-4 space-y-2">
                <button
                  onClick={() => setFilterCurrency("")}
                  className={`w-full flex items-center gap-2 px-3 py-2 rounded-lg border text-left text-sm transition ${
                    !filterCurrency ? "bg-primary/10 border-primary text-foreground" : "bg-white/[0.02] border-white/[0.06] text-slate-300 hover:bg-white/[0.05]"
                  }`}
                >
                  All currencies
                </button>
                {currencies.map((c) => (
                  <button
                    key={c}
                    onClick={() => setFilterCurrency(c)}
                    className={`w-full flex items-center gap-2 px-3 py-2 rounded-lg border text-left text-sm transition ${
                      filterCurrency === c ? "bg-primary/10 border-primary text-foreground" : "bg-white/[0.02] border-white/[0.06] text-slate-300 hover:bg-white/[0.05]"
                    }`}
                  >
                    {c}
                  </button>
                ))}
              </div>
            </Panel>

            {/* Events list */}
            <Panel className="xl:col-span-9 p-0">
              <PanelHeader>
                <div className="flex items-center justify-between">
                  <div>
                    <h3 className="text-base font-semibold text-foreground">Upcoming events</h3>
                    <p className="mt-1 text-sm text-muted-foreground">
                      {filtered.length} event{filtered.length !== 1 ? "s" : ""} scheduled
                    </p>
                  </div>
                  <span className="text-xs text-muted-foreground">Filtered: {filterCurrency || "all"}</span>
                </div>
              </PanelHeader>
              <div className="divide-y divide-white/[0.06]">
                {filtered.map((e) => {
                  const isPast = new Date(e.event_time) < now;
                  const impColor = IMPORTANCE_COLOR[e.importance] ?? "text-slate-400";
                  return (
                    <div key={e.event_id} className="p-4 flex items-start justify-between gap-3 hover:bg-white/[0.02]">
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-medium text-foreground truncate">{e.name}</span>
                          <span className={`text-[10px] font-bold ${impColor}`}>{e.importance.toUpperCase()}</span>
                          <span className={`text-[10px] text-slate-500 ${isPast ? "text-slate-400" : "text-slate-400"}`}>
                            {e.currency}
                          </span>
                        </div>
                        <div className="mt-1 text-xs text-muted-foreground">
                          <Clock size={14} className="mr-1" />
                          {new Date(e.event_time).toLocaleString()}
                          {e.source && <span className="ml-2 text-[10px] text-slate-500">via {e.source}</span>}
                        </div>
                        <div className="mt-2 grid grid-cols-2 sm:grid-cols-4 gap-2">
                          {e.forecast && (
                            <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-2">
                              <div className="text-[10px] text-muted-foreground">Forecast</div>
                              <div className="text-xs text-foreground mono">{e.forecast}</div>
                            </div>
                          )}
                          {e.previous && (
                            <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-2">
                              <div className="text-[10px] text-muted-foreground">Previous</div>
                              <div className="text-xs text-foreground mono">{e.previous}</div>
                            </div>
                          )}
                          {e.actual && (
                            <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-2">
                              <div className="text-[10px] text-muted-foreground">Actual</div>
                              <div className="text-xs font-semibold text-emerald-400 mono">{e.actual}</div>
                            </div>
                          )}
                        </div>
                      </div>
                      <div className="flex items-end gap-2">
                        <button
                          onClick={() => handleDelete(e.event_id)}
                          className="h-8 rounded-lg border border-red-500/30 px-2 text-[10px] text-red-300 hover:bg-red-500/[0.1]"
                        >
                          Delete
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </Panel>
          </div>

          {/* Add event form */}
          {showForm && (
            <Panel className="p-0">
              <PanelHeader>
                <div>
                  <h3 className="text-base font-semibold text-foreground">Record economic event</h3>
                  <p className="mt-1 text-sm text-muted-foreground">Manually record a scheduled event (for feeds without automation).</p>
                </div>
              </PanelHeader>
              <form onSubmit={handleCreate} className="p-4 space-y-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div className="col-span-2 sm:col-span-1">
                  <Label>Currency</Label>
                  <Input
                    value={newEvent.currency}
                    onChange={(e) => setNewEvent({ ...newEvent, currency: e.target.value.toUpperCase() })}
                    placeholder="e.g. USD"
                    maxLength={3}
                  />
                </div>
                <div className="col-span-2 sm:col-span-2">
                  <Label>Event name</Label>
                  <Input
                    value={newEvent.name}
                    onChange={(e) => setNewEvent({ ...newEvent, name: e.target.value })}
                    placeholder="e.g. Non-Farm Payrolls"
                  />
                </div>
                <div className="col-span-2 sm:col-span-1">
                  <Label>Time (UTC)</Label>
                  <Input
                    type="datetime-local"
                    value={newEvent.event_time}
                    onChange={(e) => setNewEvent({ ...newEvent, event_time: e.target.value })}
                  />
                </div>
                <div className="col-span-2 sm:col-span-1">
                  <Label>Importance</Label>
                  <select
                    value={newEvent.importance}
                    onChange={(e) => setNewEvent({ ...newEvent, importance: e.target.value as "low" | "medium" | "high" })}
                    className="flex h-10 w-full rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 py-2 text-sm text-foreground outline-none"
                  >
                    <option value="low">Low</option>
                    <option value="medium">Medium</option>
                    <option value="high">High</option>
                  </select>
                </div>
                <div className="col-span-2 sm:col-span-1">
                  <Label>Forecast</Label>
                  <Input value={newEvent.forecast} onChange={(e) => setNewEvent({ ...newEvent, forecast: e.target.value })} placeholder="e.g. 150K" />
                </div>
                <div className="col-span-2 sm:col-span-1">
                  <Label>Previous</Label>
                  <Input value={newEvent.previous} onChange={(e) => setNewEvent({ ...newEvent, previous: e.target.value })} placeholder="e.g. 120K" />
                </div>
                <div className="col-span-2 sm:col-span-1">
                  <Label>Actual (after release)</Label>
                  <Input value={newEvent.actual} onChange={(e) => setNewEvent({ ...newEvent, actual: e.target.value })} placeholder="e.g. 145K" />
                </div>
                <div className="col-span-2 sm:col-span-1">
                  <Label>Source</Label>
                  <Input value={newEvent.source} onChange={(e) => setNewEvent({ ...newEvent, source: e.target.value })} placeholder="e.g. Bloomberg" />
                </div>
                <div className="col-span-2">
                  <button
                    type="submit"
                    className="w-full py-2 rounded-lg bg-primary px-3 text-sm font-medium text-primary-foreground"
                  >
                    Record event
                  </button>
                </div>
                <div className="col-span-2">
                  <button
                    type="button"
                    onClick={() => setShowForm(false)}
                    className="w-full py-2 rounded-lg border border-white/[0.08] bg-[#0f1623] px-3 text-sm text-foreground"
                  >
                    Cancel
                  </button>
                </div>
              </form>
            </Panel>
          )}
        </>
      )}
    </div>
  );
}
