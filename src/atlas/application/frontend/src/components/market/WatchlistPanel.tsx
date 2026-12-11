// ATLAS Market Observatory - Watchlist Component
import { useCallback, useEffect, useState } from "react";
import { useAppState } from "../../store";
import { api } from "../../services/api";
import type { MarketWatchlistItem } from "../../types";
import { Panel, PanelHeader, Button, Input, Badge, EmptyState, StatusPill } from "../ui";
import { Search, Plus, Trash2, Activity, ShieldAlert } from "lucide-react";

export function WatchlistPanel() {
  const [watchlist, setWatchlist] = useState<MarketWatchlistItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [newSymbol, setNewSymbol] = useState("");

  const fetchWatchlist = useCallback(async () => {
    try {
      setLoading(true);
      const res = await api.getMarketWatchlist();
      setWatchlist(res.watchlist);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load watchlist");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchWatchlist();
  }, [fetchWatchlist]);

  const handleAdd = async (e: React.FormEvent) => {
    e.preventDefault();
    const symbol = newSymbol.trim().toUpperCase();
    if (!symbol) return;

    // Try to find the canonical instrument ID
    try {
      const instRes = await api.listInstruments();
      const inst = instRes.instruments.find((i) => i.symbol === symbol || i.canonical_id === symbol);
      if (!inst) {
        setError(`Instrument "${symbol}" not found in provider registry`);
        return;
      }

      await api.addToWatchlist({
        instrument_id: inst.canonical_id,
        symbol: inst.symbol,
        asset_class: inst.asset_class,
        added_at: new Date().toISOString(),
      });
      setNewSymbol("");
      setError(null);
      await fetchWatchlist();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add to watchlist");
    }
  };

  const handleRemove = async (instrumentId: string) => {
    try {
      await api.removeFromWatchlist(instrumentId);
      await fetchWatchlist();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to remove from watchlist");
    }
  };

  if (loading) {
    return (
      <Panel className="p-6">
        <PanelHeader>
          <div className="flex items-center gap-2">
            <Activity size={16} className="text-electric-blue" />
            <h3 className="text-base font-semibold text-foreground">Watchlist</h3>
          </div>
        </PanelHeader>
        <div className="flex h-[200px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
          <div className="h-4 w-4 rounded-full bg-white/[0.03] animate-pulse" />
        </div>
      </Panel>
    );
  }

  return (
    <Panel className="p-6">
      <PanelHeader>
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Activity size={16} className="text-electric-blue" />
            <h3 className="text-base font-semibold text-foreground">Watchlist</h3>
          </div>
          <Badge>{watchlist.length}</Badge>
        </div>
        <p className="mt-1 text-sm text-muted-foreground">Track instruments of interest.</p>
      </PanelHeader>

      {error && (
        <div className="mt-4 p-3 rounded-xl border border-red-500/20 bg-red-500/[0.04]">
          <div className="flex items-start gap-3">
            <ShieldAlert size={14} className="mt-0.5 text-red-300 shrink-0" />
            <div className="text-sm text-red-200">{error}</div>
          </div>
        </div>
      )}

      <div className="mt-5 relative">
        <Search size={15} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" />
        <Input
          placeholder="Add instrument (e.g. BTC/USD)"
          value={newSymbol}
          onChange={(e) => setNewSymbol(e.target.value)}
          onKeyPress={handleAdd}
        />
        <Button
          onClick={handleAdd}
          className="absolute right-3 top-1/2 -translate-y-1/2 h-8 px-3 text-xs"
          size="sm"
        >
          <Plus size={14} className="mr-1" />
          Add
        </Button>
      </div>

      {watchlist.length === 0 ? (
        <EmptyState
          icon={<Plus size={22} />}
          title="No instruments in watchlist"
          description="Add instruments to track their price and chart."
        />
      ) : (
        <div className="mt-4 space-y-2">
          {watchlist.map((item) => (
            <div
              key={item.instrument_id}
              className="flex items-center justify-between gap-3 px-3 py-2 rounded-lg border border-white/[0.06] bg-white/[0.02] hover:bg-white/[0.05] transition-colors cursor-pointer"
              onClick={() => {
                window.dispatchEvent(new CustomEvent("select-instrument", { detail: item.instrument_id }));
              }}
            >
              <div className="flex items-center gap-3 min-w-0">
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-white/[0.05] text-slate-300">
                  <Activity size={14} />
                </div>
                <div className="min-w-0">
                  <div className="text-sm font-medium text-foreground truncate">{item.symbol}</div>
                  <div className="text-[10px] text-muted-foreground truncate">{item.instrument_id}</div>
                </div>
              </div>
              <Button
                variant="destructive"
                size="sm"
                aria-label={`Remove ${item.symbol}`}
                onClick={(e) => {
                  e.stopPropagation();
                  handleRemove(item.instrument_id);
                }}
              >
                <Trash2 size={14} />
              </Button>
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
}

export function DataQualityPanel({ instrumentId }: { instrumentId: string }) {
  const [quality, setQuality] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  const fetchQuality = useCallback(async () => {
    try {
      setLoading(true);
      const res = await api.getDataQuality(instrumentId, "1h");
      setQuality(res);
    } catch (err) {
      // Data quality is non-fatal; show empty state
      setQuality(null);
    } finally {
      setLoading(false);
    }
  }, [instrumentId]);

  useEffect(() => {
    fetchQuality();
  }, [fetchQuality, instrumentId]);

  if (loading) {
    return (
      <Panel className="p-6">
        <PanelHeader>
          <div className="flex items-center gap-2">
            <ShieldAlert size={16} className="text-electric-blue" />
            <h3 className="text-base font-semibold text-foreground">Data Quality</h3>
          </div>
        </PanelHeader>
        <div className="flex h-[200px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
          <div className="h-4 w-4 rounded-full bg-white/[0.03] animate-pulse" />
        </div>
      </Panel>
    );
  }

  if (!quality) {
    return (
      <Panel className="p-6">
        <PanelHeader>
          <div className="flex items-center gap-2">
            <ShieldAlert size={16} className="text-slate-400" />
            <h3 className="text-base font-semibold text-foreground">Data Quality</h3>
          </div>
        </PanelHeader>
        <EmptyState
          icon={<ShieldAlert size={22} />}
          title="No quality data"
          description="Data quality information will appear here when available."
        />
      </Panel>
    );
  }

  const statusVariant =
    quality.overall_status === "HEALTHY" ? "success" : quality.overall_status === "STALE" || quality.overall_status === "INCOMPLETE" ? "warning" : "destructive";

  return (
    <Panel className="p-6">
      <PanelHeader>
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <ShieldAlert size={16} className="text-electric-blue" />
            <h3 className="text-base font-semibold text-foreground">Data Quality</h3>
          </div>
          <Badge variant={statusVariant}>{quality.overall_status}</Badge>
        </div>
        <p className="mt-1 text-sm text-muted-foreground">
          {quality.provider} • {quality.provider_availability}
        </p>
      </PanelHeader>

      <div className="mt-6 grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="surface p-4">
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">Missing Candles</p>
          <div className="mt-2 mono text-lg font-semibold text-foreground">{quality.missing_candle_count}</div>
        </div>
        <div className="surface p-4">
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">Unresolved Gaps</p>
          <div className="mt-2 mono text-lg font-semibold text-foreground">{quality.unresolved_gap_count}</div>
        </div>
        <div className="surface p-4">
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">Invalid Candles</p>
          <div className="mt-2 mono text-lg font-semibold text-foreground">{quality.invalid_candle_count}</div>
        </div>
        <div className="surface p-4">
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">Freshness</p>
          <div className="mt-2 mono text-lg font-semibold text-foreground">
            {quality.data_freshness || "unknown"}
          </div>
        </div>
      </div>

      {quality.diagnostic_reason && (
        <div className="mt-4 p-3 rounded-xl border border-white/[0.06] bg-white/[0.02]">
          <p className="text-xs font-medium text-foreground">Diagnostics</p>
          <p className="mt-1 text-sm text-muted-foreground">{quality.diagnostic_reason}</p>
        </div>
      )}
    </Panel>
  );
}