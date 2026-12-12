// ATLAS Application - Trade Journal (M4.8)
// Record your trades with reasoning, emotions, ratings. Build your edge by
// reviewing what worked and what didn't. Real records only - no synthetic data.
import { useCallback, useEffect, useState } from "react";
import { PageHeader, Panel, PanelHeader, Badge, Button, Input, Select, Label, Alert, EmptyState } from "../components/ui";
import { api } from "../services/api";
import { Trash2 } from "lucide-react";
import { cn } from "../lib/utils";

type JournalEntry = {
  entry_id: string;
  owner_id: string;
  instrument_id: string;
  symbol: string;
  side: "buy" | "sell";
  entry_price: number;
  exit_price: number | null;
  quantity: number;
  pnl: number | null;
  entry_time: string;
  exit_time: string | null;
  emotion: string | null;
  rating: number | null;
  notes: string | null;
  tags: string | null;
  created_at: string;
  updated_at: string;
};

const EMOTIONS = ["fearful", "anxious", "neutral", "confident", "greedy"] as const;

export function TradeJournalPage() {
  const [entries, setEntries] = useState<JournalEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  const [editing, setEditing] = useState<string | null>(null);
  const [newEntry, setNewEntry] = useState({
    instrument_id: "",
    symbol: "",
    side: "buy" as "buy" | "sell",
    entry_price: "",
    quantity: "",
    entry_time: "",
    exit_price: "",
    exit_time: "",
    emotion: "",
    rating: "",
    notes: "",
    tags: "",
  });

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.listJournalEntries();
      setEntries((res || []) as JournalEntry[]);
    } catch (e: any) {
      setError(e?.message || "Unable to load journal entries.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    setCreating(true);
    setError(null);
    try {
      const res = await api.createJournalEntry({
        instrument_id: newEntry.instrument_id,
        symbol: newEntry.symbol,
        side: newEntry.side,
        entry_price: parseFloat(newEntry.entry_price),
        quantity: parseFloat(newEntry.quantity),
        entry_time: newEntry.entry_time,
        exit_price: newEntry.exit_price ? parseFloat(newEntry.exit_price) : undefined,
        exit_time: newEntry.exit_time || undefined,
        emotion: newEntry.emotion || undefined,
        rating: newEntry.rating ? parseInt(newEntry.rating, 10) : undefined,
        notes: newEntry.notes || undefined,
        tags: newEntry.tags || undefined,
      });
      setEntries((res) => [res as JournalEntry, ...prev]);
      setNewEntry({
        instrument_id: "",
        symbol: "",
        side: "buy",
        entry_price: "",
        quantity: "",
        entry_time: "",
        exit_price: "",
        exit_time: "",
        emotion: "",
        rating: "",
        notes: "",
        tags: "",
      });
    } catch (e: any) {
      setError(e?.message || "Failed to create journal entry.");
    } finally {
      setCreating(false);
    }
  };

  const handleUpdate = async (entryId: string) => {
    const entry = entries.find((e) => e.entry_id === entryId);
    if (!entry) return;
    setCreating(true);
    setError(null);
    try {
      const res = await api.updateJournalEntry(entryId, {
        instrument_id: newEntry.instrument_id || entry.instrument_id,
        symbol: newEntry.symbol || entry.symbol,
        side: (newEntry.side as "buy" | "sell") || entry.side,
        entry_price: newEntry.entry_price ? parseFloat(newEntry.entry_price) : entry.entry_price,
        quantity: newEntry.quantity ? parseFloat(newEntry.quantity) : entry.quantity,
        entry_time: newEntry.entry_time || entry.entry_time,
        exit_price: newEntry.exit_price ? parseFloat(newEntry.exit_price) : entry.exit_price,
        exit_time: newEntry.exit_time || entry.exit_time,
        emotion: newEntry.emotion ? newEntry.emotion : (entry.emotion == null ? undefined : entry.emotion),
        rating: newEntry.rating ? parseInt(newEntry.rating, 10) : (entry.rating != null ? entry.rating : undefined),
        notes: newEntry.notes || entry.notes || undefined,
        tags: newEntry.tags || entry.tags || undefined,
      });
      setEntries((prev) => prev.map((e) => (e.entry_id === entryId ? (res as JournalEntry) : e)));
      setEditing(null);
      setNewEntry({
        instrument_id: "",
        symbol: "",
        side: "buy",
        entry_price: "",
        quantity: "",
        entry_time: "",
        exit_price: "",
        exit_time: "",
        emotion: "",
        rating: "",
        notes: "",
        tags: "",
      });
    } catch (e: any) {
      setError(e?.message || "Failed to update entry.");
    } finally {
      setCreating(false);
    }
  };

  const handleDelete = async (entryId: string) => {
    if (!window.confirm("Delete this journal entry?")) return;
    try {
      await api.deleteJournalEntry(entryId);
      setEntries((prev) => prev.filter((e) => e.entry_id !== entryId));
    } catch (e: any) {
      setError(e?.message || "Failed to delete entry.");
    }
  };

  const pnlColor = (pnl: number | null) => {
    if (pnl === null) return "text-slate-400";
    return pnl > 0 ? "text-emerald-400" : pnl < 0 ? "text-red-400" : "text-slate-400";
  };

  const ratingStars = (rating: number | null) => {
    if (!rating) return "—";
    return "★".repeat(rating) + "☆".repeat(5 - rating);
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Trade Journal"
        title="Trade Journal"
        description="Record your trades with reasoning, emotions, and ratings. Review what worked and what didn't to build your edge."
        actions={
          <button
            onClick={() => setEditing(null)}
            className="inline-flex h-9 items-center gap-1 rounded-lg border border-white/[0.08] bg-[#0f1623] px-2 text-[10px] text-foreground"
          >
            New Entry
          </button>
        }
      />

      {error && (
        <div className="rounded-lg border border-red-500/30 bg-red-500/[0.10] px-3 py-2 text-sm text-red-200">
          {error}
        </div>
      )}

      {loading && (
        <div className="flex h-[300px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
          <p className="text-sm text-muted-foreground">Loading journal entries…</p>
        </div>
      )}

      {!loading && entries.length === 0 && (
        <Panel className="p-6">
          <PanelHeader><h3 className="text-base font-semibold text-foreground">No journal entries</h3></PanelHeader>
          <div className="text-sm text-muted-foreground">
            No trade journal entries yet. Create your first entry below to start tracking your trades.
          </div>
        </Panel>
      )}

      {!loading && entries.length > 0 && (
        <div className="divide-y divide-white/[0.06]">
          {entries.map((e) => (
            <div key={e.entry_id} className="p-4 rounded-lg border border-white/[0.06] bg-white/[0.02] hover:bg-white/[0.03]">
              <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
                <div className="flex-1 flex items-center gap-2">
                  <span className="text-sm font-medium text-foreground truncate">{e.symbol}</span>
                  <span className={`text-[10px] font-semibold uppercase tracking-wider ${e.side === "buy" ? "text-emerald-400" : "text-red-400"}`}>
                    {e.side.toUpperCase()}
                  </span>
                  <span className={`text-[10px] ${pnlColor(e.pnl)}`}>
                    {e.pnl !== null ? `${e.pnl >= 0 ? "+" : ""}${e.pnl.toFixed(2)}` : "—"}
                  </span>
                </div>
                <div className="flex items-end gap-2">
                  <button
                    onClick={() => setEditing(e.entry_id)}
                    className="h-8 rounded-lg border border-white/[0.08] px-2 text-[10px] text-slate-300 hover:bg-white/[0.05]"
                  >
                    Edit
                  </button>
                  <button
                    onClick={() => handleDelete(e.entry_id)}
                    className="h-8 rounded-lg border border-red-500/30 px-2 text-[10px] text-red-300 hover:bg-red-500/[0.1]"
                  >
                    Delete
                  </button>
                </div>
              </div>
              <div className="text-xs text-slate-300 mb-2">
                <span className="mono">{e.entry_price}</span> @{" "}
                <span className="text-muted-foreground">{new Date(e.entry_time).toLocaleString()}</span>
                {e.exit_price && (
                  <>
                    <span className="mx-1">→</span>
                    <span className={pnlColor(e.pnl)} className="mono">{e.exit_price}</span>
                    <span className="text-muted-foreground mx-1">@</span>
                    <span className="text-muted-foreground">{e.exit_time ? new Date(e.exit_time).toLocaleString() : "—"}</span>
                  </>
                )}
                {e.quantity && (
                  <span className="ml-2 text-muted-foreground">Qty: {e.quantity}</span>
                )}
              </div>
              {e.emotion || e.rating || e.notes || e.tags && (
                <div className="space-y-1 text-xs text-slate-300">
                  {e.emotion && <span>Emotion: <span className="text-slate-200">{e.emotion}</span></span>}
                  {e.rating && <span>Rating: <span className="text-slate-200">{ratingStars(e.rating)}</span></span>}
                  {e.tags && <span>Tags: <span className="text-slate-200">{e.tags}</span></span>}
                  {e.notes && (
                    <div className="mt-1 rounded-lg border border-white/[0.06] bg-white/[0.05] p-2">
                      <div className="text-[10px] text-muted-foreground">Notes:</div>
                      <div className="text-sm text-slate-200 mt-0.5">{e.notes}</div>
                    </div>
                  )}
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      {/* Create / Edit Entry Form */}
      {creating && (
        <Panel className="p-0">
          <PanelHeader>
            <div>
              <h3 className="text-base font-semibold text-foreground">
                {editing ? "Edit Trade Entry" : "Create Trade Entry"}
              </h3>
              <p className="mt-1 text-sm text-muted-foreground">
                Record your trade reasoning, emotions, and outcome.
              </p>
            </div>
            <button
              onClick={() => setEditing(null)}
              className="text-[10px] text-slate-300 hover:text-foreground"
            >
              Cancel
            </button>
          </PanelHeader>
          <form onSubmit={editing ? (e) => { e.preventDefault(); handleUpdate(e.entry_id); } : handleCreate} className="p-4 space-y-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="col-span-2 sm:col-span-1">
              <Label>Instrument (canonical ID)</Label>
              <Input
                value={newEntry.instrument_id}
                onChange={(e) => setNewEntry({ ...newEntry, instrument_id: e.target.value.toUpperCase() })}
                placeholder="e.g. CRYPTO:BTC/USD:COINBASE"
              />
            </div>
            <div className="col-span-2 sm:col-span-1">
              <Label>Symbol</Label>
              <Input
                value={newEntry.symbol}
                onChange={(e) => setNewEntry({ ...newEntry, symbol: e.target.value })}
                placeholder="e.g. BTC/USD"
              />
            </div>
            <div className="col-span-2 sm:col-span-1">
              <Label>Side</Label>
              <Select
                value={newEntry.side}
                onChange={(e) => setNewEntry({ ...newEntry, side: e.target.value as "buy" | "sell" })}
                className="flex h-10 w-full rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 py-2 text-sm text-foreground outline-none"
              >
                <option value="buy">Buy</option>
                <option value="sell">Sell</option>
              </Select>
            </div>
            <div className="col-span-2 sm:col-span-1">
              <Label>Entry Price</Label>
              <Input
                type="number"
                step="any"
                value={newEntry.entry_price}
                onChange={(e) => setNewEntry({ ...newEntry, entry_price: e.target.value })}
                placeholder="e.g. 50000"
              />
            </div>
            <div className="col-span-2 sm:col-span-1">
              <Label>Quantity</Label>
              <Input
                type="number"
                step="any"
                value={newEntry.quantity}
                onChange={(e) => setNewEntry({ ...newEntry, quantity: e.target.value })}
                placeholder="e.g. 0.1"
              />
            </div>
            <div className="col-span-2 sm:col-span-1">
              <Label>Entry Time (UTC)</Label>
              <Input
                type="datetime-local"
                value={newEntry.entry_time}
                onChange={(e) => setNewEntry({ ...newEntry, entry_time: e.target.value })}
              />
            </div>
            <div className="col-span-2 sm:col-span-1">
              <Label>Exit Price (optional)</Label>
              <Input
                type="number"
                step="any"
                value={newEntry.exit_price}
                onChange={(e) => setNewEntry({ ...newEntry, exit_price: e.target.value })}
                placeholder="e.g. 52000"
              />
            </div>
            <div className="col-span-2 sm:col-span-1">
              <Label>Exit Time (UTC, optional)</Label>
              <Input
                type="datetime-local"
                value={newEntry.exit_time}
                onChange={(e) => setNewEntry({ ...newEntry, exit_time: e.target.value })}
              />
            </div>
            <div className="col-span-2 sm:col-span-1">
              <Label>Emotion</Label>
              <Select
                value={newEntry.emotion}
                onChange={(e) => setNewEntry({ ...newEntry, emotion: e.target.value as string })}
                className="flex h-10 w-full rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 py-2 text-sm text-foreground outline-none"
              >
                <option value="">None</option>
                {EMOTIONS.map((e) => (
                  <option key={e} value={e}>
                    {e.charAt(0).toUpperCase() + e.slice(1)}
                  </option>
                ))}
              </Select>
            </div>
            <div className="col-span-2 sm:col-span-1">
              <Label>Rating (1-5)</Label>
              <Select
                value={newEntry.rating}
                onChange={(e) => setNewEntry({ ...newEntry, rating: e.target.value })}
                className="flex h-10 w-full rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 py-2 text-sm text-foreground outline-none"
              >
                <option value="">None</option>
                {[1, 2, 3, 4, 5].map((r) => (
                  <option key={r} value={r.toString()}>
                    {r} ★
                  </option>
                ))}
              </Select>
            </div>
            <div className="col-span-2">
              <Label>Notes</Label>
              <textarea
                value={newEntry.notes}
                onChange={(e) => setNewEntry({ ...newEntry, notes: e.target.value })}
                rows={3}
                className="w-full rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 py-2 text-sm text-foreground outline-none"
                placeholder="Reasoning, setup, market conditions..."
              />
            </div>
            <div className="col-span-2">
              <Label>Tags (comma-separated)</Label>
              <Input
                value={newEntry.tags}
                onChange={(e) => setNewEntry({ ...newEntry, tags: e.target.value })}
                placeholder="e.g. breakout, momentum"
              />
            </div>
            <div className="col-span-2">
              <button
                type="submit"
                disabled={creating}
                className="w-full py-2 rounded-lg bg-primary px-3 text-sm font-medium text-primary-foreground disabled:opacity-50"
              >
                {creating ? "Saving…" : editing ? "Update Entry" : "Create Entry"}
              </button>
            </div>
            <div className="col-span-2">
              <button
                type="button"
                onClick={() => setEditing(null)}
                className="w-full py-2 rounded-lg border border-white/[0.08] bg-[#0f1623] px-3 text-sm text-foreground"
              >
                Cancel
              </button>
            </div>
          </form>
        </Panel>
      )}
    </div>
  );
}
