// ATLAS Elite parity - Cross-market Screener (Task 3).
// Wires GET /elite/screener with composable technical filters and renders the
// ranked matches returned by the backend (sorted by change_pct desc).
import { useCallback, useEffect, useState } from "react";
import { PageHeader, Panel, PanelHeader, Input, Label, Button, Badge, EmptyState, Alert } from "../components/ui";
import { api } from "../services/api";
import { Filter, RefreshCw, TrendingUp } from "lucide-react";

type Match = {
  symbol: string;
  asset_class: string;
  last_price: number;
  change_pct: number | null;
  rsi: number | null;
  conditions: string[];
};

type Filters = {
  asset_class: string;
  min_price: string;
  max_price: string;
  min_change_pct: string;
  max_change_pct: string;
  rsi_above: string;
  rsi_below: string;
  sma_cross_period: string;
  above_n_high: string;
  below_n_low: string;
  limit: string;
};

const EMPTY: Filters = {
  asset_class: "",
  min_price: "",
  max_price: "",
  min_change_pct: "",
  max_change_pct: "",
  rsi_above: "",
  rsi_below: "",
  sma_cross_period: "",
  above_n_high: "",
  below_n_low: "",
  limit: "50",
};

const ASSET_CLASSES = ["", "forex", "crypto", "stocks", "commodities", "indices"];

function buildParams(f: Filters): Record<string, string | number | undefined> {
  const num = (v: string) => (v === "" ? undefined : Number(v));
  return {
    asset_class: f.asset_class || undefined,
    min_price: num(f.min_price),
    max_price: num(f.max_price),
    min_change_pct: num(f.min_change_pct),
    max_change_pct: num(f.max_change_pct),
    rsi_above: num(f.rsi_above),
    rsi_below: num(f.rsi_below),
    sma_cross_period: num(f.sma_cross_period),
    above_n_high: num(f.above_n_high),
    below_n_low: num(f.below_n_low),
    limit: num(f.limit) ?? 50,
  };
}

export function ScreenerPage() {
  const [filters, setFilters] = useState<Filters>(EMPTY);
  const [matches, setMatches] = useState<Match[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = useCallback(async (f: Filters) => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getScreener(buildParams(f));
      setMatches((res.matches || []) as Match[]);
    } catch (e: any) {
      setError(e?.message || "Screener failed.");
      setMatches([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void run(EMPTY);
  }, [run]);

  const update = (key: keyof Filters) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setFilters((p) => ({ ...p, [key]: e.target.value }));

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Elite parity · G3 breadth"
        title="Market Screener"
        description="Cross-market technical scan across the instrument registry. Results are ranked by percentage change and never fabricated."
        actions={
          <Button variant="secondary" size="sm" onClick={() => void run(filters)} disabled={loading}>
            <RefreshCw size={14} className={loading ? "animate-spin" : ""} /> Run screen
          </Button>
        }
      />

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Filters */}
        <Panel className="xl:col-span-4">
          <PanelHeader>
            <div className="flex items-center gap-2">
              <Filter size={16} />
              <h3 className="text-base font-semibold text-foreground">Filters</h3>
            </div>
          </PanelHeader>
          <div className="grid grid-cols-2 gap-4">
            <div className="col-span-2">
              <Label>Asset class</Label>
              <select value={filters.asset_class} onChange={update("asset_class")} className="flex h-10 w-full rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 py-2 text-sm text-foreground outline-none focus:border-electric-blue/40">
                {ASSET_CLASSES.map((c) => (
                  <option key={c || "all"} value={c}>{c || "All classes"}</option>
                ))}
              </select>
            </div>
            <div><Label>Min price</Label><Input type="number" step="any" value={filters.min_price} onChange={update("min_price")} placeholder="0" /></div>
            <div><Label>Max price</Label><Input type="number" step="any" value={filters.max_price} onChange={update("max_price")} placeholder="∞" /></div>
            <div><Label>Min change %</Label><Input type="number" step="any" value={filters.min_change_pct} onChange={update("min_change_pct")} placeholder="-" /></div>
            <div><Label>Max change %</Label><Input type="number" step="any" value={filters.max_change_pct} onChange={update("max_change_pct")} placeholder="-" /></div>
            <div><Label>RSI above</Label><Input type="number" step="any" value={filters.rsi_above} onChange={update("rsi_above")} placeholder="e.g. 60" /></div>
            <div><Label>RSI below</Label><Input type="number" step="any" value={filters.rsi_below} onChange={update("rsi_below")} placeholder="e.g. 30" /></div>
            <div><Label>SMA cross (period)</Label><Input type="number" value={filters.sma_cross_period} onChange={update("sma_cross_period")} placeholder="e.g. 20" /></div>
            <div><Label>Above N-day high</Label><Input type="number" value={filters.above_n_high} onChange={update("above_n_high")} placeholder="e.g. 20" /></div>
            <div><Label>Below N-day low</Label><Input type="number" value={filters.below_n_low} onChange={update("below_n_low")} placeholder="e.g. 20" /></div>
            <div><Label>Limit</Label><Input type="number" value={filters.limit} onChange={update("limit")} placeholder="50" /></div>
          </div>
          <div className="mt-4 flex gap-2">
            <Button onClick={() => void run(filters)} disabled={loading}>
              {loading ? "Screening…" : <><Filter size={14} /> Apply filters</>}
            </Button>
            <Button variant="ghost" onClick={() => { setFilters(EMPTY); void run(EMPTY); }} disabled={loading}>Reset</Button>
          </div>
        </Panel>

        {/* Results */}
        <Panel className="xl:col-span-8">
          <PanelHeader>
            <div>
              <h3 className="text-base font-semibold text-foreground">Matches</h3>
              <p className="mt-1 text-sm text-muted-foreground">{matches.length} instrument(s) ranked by % change.</p>
            </div>
            <Badge variant="info"><TrendingUp size={11} /> {matches.length}</Badge>
          </PanelHeader>
          {error && <Alert variant="destructive" title="Screener error" description={error} />}
          {!error && matches.length === 0 && (
            <EmptyState title={loading ? "Screening…" : "No matches"} description="No instruments matched the current filters." />
          )}
          {!error && matches.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-white/[0.06] text-left text-[10px] uppercase tracking-[0.08em] text-muted-foreground">
                    <th className="pb-2">Symbol</th>
                    <th className="pb-2">Class</th>
                    <th className="pb-2 text-right">Last</th>
                    <th className="pb-2 text-right">Change %</th>
                    <th className="pb-2 text-right">RSI(14)</th>
                    <th className="pb-2">Conditions</th>
                  </tr>
                </thead>
                <tbody>
                  {matches.map((m) => (
                    <tr key={m.symbol} className="border-b border-white/[0.04] hover:bg-white/[0.02]">
                      <td className="py-2.5 font-medium text-foreground">{m.symbol}</td>
                      <td className="py-2.5 text-xs text-slate-400">{m.asset_class}</td>
                      <td className="py-2.5 text-right mono text-slate-300">{m.last_price.toFixed(4)}</td>
                      <td className={`py-2.5 text-right mono font-medium ${m.change_pct === null ? "text-slate-500" : m.change_pct >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                        {m.change_pct === null ? "—" : `${m.change_pct >= 0 ? "+" : ""}${m.change_pct.toFixed(2)}%`}
                      </td>
                      <td className="py-2.5 text-right mono text-slate-300">{m.rsi === null ? "—" : m.rsi.toFixed(1)}</td>
                      <td className="py-2.5">
                        <div className="flex flex-wrap gap-1">
                          {m.conditions.length === 0 ? (
                            <span className="text-[10px] text-slate-500">—</span>
                          ) : (
                            m.conditions.map((c) => <Badge key={c} variant="secondary">{c}</Badge>)
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}
