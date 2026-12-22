// ATLAS Backtesting Studio.
// Replays the same walk-forward model the live ideas feed uses, but exits each
// simulated trade on real stop/target barriers and sizes it with the live risk
// budget. Everything on this page is measured on history, not promised forward.
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Alert, Badge, Button, EmptyState, PageHeader, Panel, PanelHeader, Select, Skeleton,
  Table, TableBody, TableCell, TableHeader, TableHeaderCell, TableRow,
} from "../components/ui";
import { api } from "../services/api";
import type { BacktestGroup, BacktestResponse } from "../services/api";
import { cn } from "../lib/utils";
import { Activity, RefreshCw, TrendingDown, TrendingUp } from "lucide-react";

function money(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `$${value.toLocaleString(undefined, { maximumFractionDigits: 2 })}`;
}

function pct(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${value > 0 ? "+" : ""}${value.toFixed(digits)}%`;
}

export function BacktestPage() {
  const [data, setData] = useState<BacktestResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [samples, setSamples] = useState(120);

  const load = useCallback(
    async (refresh = false) => {
      setLoading(true);
      setError("");
      try {
        const res = await api.getBacktest({ samples, refresh });
        setData(res);
      } catch (e: any) {
        setError(e?.message || "Could not run the backtest");
      } finally {
        setLoading(false);
      }
    },
    [samples]
  );

  useEffect(() => {
    void load(false);
  }, [load]);

  const stats = data?.stats;
  const curve = data?.equity_curve ?? [];
  const benchmark = data?.buy_and_hold;
  const totalReturn = stats?.total_return_pct ?? null;
  const edge = data?.edge_vs_buy_and_hold_pct ?? null;
  const winRate = stats?.win_rate_pct ?? null;
  const profitFactor = stats?.profit_factor ?? null;
  const avgR = stats?.avg_r_multiple ?? null;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Backtesting studio"
        title="Walk-forward backtest"
        description="The model is refitted only on history that had already resolved before each decision, then each trade is stopped out or targeted with the same ATR barriers and risk budget the live path uses."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Select
              value={String(samples)}
              onChange={(e) => setSamples(Number(e.target.value))}
              className="w-[190px]"
            >
              <option value="60">Last 60 bars / instrument</option>
              <option value="120">Last 120 bars / instrument</option>
              <option value="240">Last 240 bars / instrument</option>
            </Select>
            <Button variant="secondary" size="md" onClick={() => void load(true)} disabled={loading}>
              <RefreshCw size={15} className={loading ? "animate-spin" : ""} /> Re-run
            </Button>
          </div>
        }
      />

      {error && <Alert variant="destructive" title="Backtest engine" description={error} />}

      {loading && !data ? (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <Skeleton key={i} className="h-24" />
          ))}
        </div>
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Tile label="Simulated trades" value={stats ? String(stats.trades) : "—"} hint={data ? `${data.window.test_points} test points` : undefined} />
            <Tile label="Win rate" value={winRate === null ? "—" : `${winRate.toFixed(1)}%`} hint={stats ? `${stats.wins}W / ${stats.losses}L` : undefined} />
            <Tile label="Strategy return" value={pct(totalReturn)} hint={stats ? `${money(stats.final_equity)} final equity` : undefined} tone={totalReturn === null ? undefined : totalReturn >= 0 ? "up" : "down"} />
            <Tile label="Max drawdown" value={data ? pct(data.max_drawdown_pct) : "—"} hint="peak to trough on the curve" tone="down" />
            <Tile label="Buy & hold" value={benchmark ? pct(benchmark.return_pct) : "—"} hint={benchmark ? `${benchmark.instruments} instruments, same window` : undefined} />
            <Tile label="Edge vs buy & hold" value={edge === null ? "—" : pct(edge)} hint="strategy minus benchmark" tone={edge === null ? undefined : edge >= 0 ? "up" : "down"} />
            <Tile label="Profit factor" value={profitFactor === null ? "—" : profitFactor.toFixed(2)} hint={stats ? `gross ${money(stats.gross_profit)} / ${money(stats.gross_loss)}` : undefined} />
            <Tile label="Avg R multiple" value={avgR === null ? "—" : avgR.toFixed(2)} hint="per-trade risk units" />
          </div>

          <Panel>
            <PanelHeader>
              <div className="flex items-center gap-2">
                <Activity size={16} className="text-electric-blue" />
                <h3 className="text-base font-semibold text-foreground">Equity curve</h3>
              </div>
              {data && (
                <span className="text-[11px] text-muted-foreground">
                  {data.model.family} · {data.model.walk_forward_folds} folds · {data.model.training_rows_last_fit} training rows
                </span>
              )}
            </PanelHeader>
            {curve.length < 2 ? (
              <EmptyState
                title="Not enough simulated trades to draw a curve"
                description="No trade cleared the probability band and the sizing floor in this window. That is a result, not a failure."
              />
            ) : (
              <EquityCurve points={curve} startEquity={data?.settings.starting_equity ?? 10_000} />
            )}
          </Panel>

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
            <Breakdown title="By asset class" keyName="asset_class" rows={data?.by_asset_class ?? []} />
            <Breakdown title="By side" keyName="side" rows={data?.by_side ?? []} />
            <Breakdown title="By exit" keyName="outcome" rows={data?.by_outcome ?? []} />
          </div>

          <Panel className="p-0">
            <PanelHeader>
              <h3 className="text-base font-semibold text-foreground">Recent simulated trades</h3>
              <span className="text-[11px] text-muted-foreground">last {data?.trades.length ?? 0} of {stats?.trades ?? 0}</span>
            </PanelHeader>
            {!data || data.trades.length === 0 ? (
              <div className="p-6">
                <EmptyState title="No trades simulated" description="Widen the window or check that the market data providers are reachable." />
              </div>
            ) : (
              <div className="overflow-x-auto">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHeaderCell>Symbol</TableHeaderCell>
                      <TableHeaderCell>Side</TableHeaderCell>
                      <TableHeaderCell>Entry</TableHeaderCell>
                      <TableHeaderCell>Exit</TableHeaderCell>
                      <TableHeaderCell>Exit type</TableHeaderCell>
                      <TableHeaderCell>P&amp;L</TableHeaderCell>
                      <TableHeaderCell>R</TableHeaderCell>
                      <TableHeaderCell>Equity</TableHeaderCell>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {[...data.trades].reverse().map((t, i) => (
                      <TableRow key={`${t.symbol}-${t.opened_at}-${i}`}>
                        <TableCell className="font-medium text-foreground">{t.symbol}</TableCell>
                        <TableCell>
                          <Badge variant={t.side === "long" ? "success" : "destructive"}>
                            {t.side === "long" ? <TrendingUp size={12} /> : <TrendingDown size={12} />}
                            {t.side.toUpperCase()}
                          </Badge>
                        </TableCell>
                        <TableCell className="mono">{t.entry}</TableCell>
                        <TableCell className="mono">{t.exit}</TableCell>
                        <TableCell>
                          <Badge variant={t.outcome === "target" ? "success" : t.outcome === "stop" ? "destructive" : "outline"}>
                            {t.outcome}
                          </Badge>
                        </TableCell>
                        <TableCell className={cn("mono", t.pnl >= 0 ? "text-emerald-300" : "text-red-300")}>
                          {money(t.pnl)}
                        </TableCell>
                        <TableCell className="mono">{t.r_multiple === null ? "—" : t.r_multiple.toFixed(2)}</TableCell>
                        <TableCell className="mono">{money(t.equity_after)}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            )}
          </Panel>

          <Panel>
            <PanelHeader>
              <h3 className="text-base font-semibold text-foreground">How to read this</h3>
              <Badge variant="outline">{data ? `${data.window.instruments ?? 0} instruments` : "—"}</Badge>
            </PanelHeader>
            <ul className="space-y-1.5 text-xs text-muted-foreground">
              {(data?.notes ?? []).map((note, i) => (
                <li key={i} className="flex gap-2">
                  <span className="mt-1 h-1 w-1 shrink-0 rounded-full bg-electric-blue" />
                  <span>{note}</span>
                </li>
              ))}
              <li className="flex gap-2">
                <span className="mt-1 h-1 w-1 shrink-0 rounded-full bg-electric-blue" />
                <span>
                  Instruments without a live provider are excluded and listed in <code>skipped</code>; nothing is
                  synthesized to fill the gap.
                </span>
              </li>
            </ul>
          </Panel>
        </>
      )}
    </div>
  );
}

function Tile({
  label, value, hint, tone,
}: {
  label: string;
  value: string;
  hint?: string;
  tone?: "up" | "down";
}) {
  return (
    <div className="surface p-4">
      <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">{label}</div>
      <div
        className={cn(
          "mono mt-2 text-lg font-semibold",
          tone === "up" ? "text-emerald-300" : tone === "down" ? "text-red-300" : "text-foreground"
        )}
      >
        {value}
      </div>
      {hint && <div className="mt-1 truncate text-[11px] text-muted-foreground">{hint}</div>}
    </div>
  );
}

function EquityCurve({
  points, startEquity,
}: {
  points: Array<{ timestamp: string; equity: number }>;
  startEquity: number;
}) {
  const { path, area, min, max } = useMemo(() => {
    const values = points.map((p) => p.equity);
    const lo = Math.min(...values, startEquity);
    const hi = Math.max(...values, startEquity);
    const span = hi - lo || 1;
    const width = 1000;
    const height = 260;
    const step = points.length > 1 ? width / (points.length - 1) : width;
    const coords = points.map((p, i) => {
      const x = i * step;
      const y = height - ((p.equity - lo) / span) * (height - 16) - 8;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    });
    return {
      path: `M ${coords.join(" L ")}`,
      area: `M 0,${height} L ${coords.join(" L ")} L ${width},${height} Z`,
      min: lo,
      max: hi,
    };
  }, [points, startEquity]);

  const last = points[points.length - 1];
  const up = last.equity >= startEquity;
  return (
    <div>
      <svg viewBox="0 0 1000 260" className="h-[260px] w-full" preserveAspectRatio="none">
        <defs>
          <linearGradient id="equityFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={up ? "#34d399" : "#f87171"} stopOpacity="0.28" />
            <stop offset="100%" stopColor={up ? "#34d399" : "#f87171"} stopOpacity="0" />
          </linearGradient>
        </defs>
        <path d={area} fill="url(#equityFill)" />
        <path d={path} fill="none" stroke={up ? "#34d399" : "#f87171"} strokeWidth="2" />
      </svg>
      <div className="mt-2 flex items-center justify-between text-[11px] text-muted-foreground">
        <span>low {money(min)}</span>
        <span>
          {new Date(points[0].timestamp).toLocaleDateString()} → {new Date(last.timestamp).toLocaleDateString()}
        </span>
        <span>high {money(max)}</span>
      </div>
    </div>
  );
}

function Breakdown({
  title, keyName, rows,
}: {
  title: string;
  keyName: "asset_class" | "side" | "outcome";
  rows: BacktestGroup[];
}) {
  return (
    <Panel className="p-0">
      <PanelHeader>
        <h3 className="text-base font-semibold text-foreground">{title}</h3>
      </PanelHeader>
      {rows.length === 0 ? (
        <div className="p-4 text-xs text-muted-foreground">No simulated trades in this window.</div>
      ) : (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHeaderCell>{keyName === "asset_class" ? "Class" : keyName}</TableHeaderCell>
              <TableHeaderCell>Trades</TableHeaderCell>
              <TableHeaderCell>Win %</TableHeaderCell>
              <TableHeaderCell>P&amp;L</TableHeaderCell>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((row) => (
              <TableRow key={`${keyName}-${row[keyName] ?? row.asset_class ?? ""}`}>
                <TableCell className="capitalize">{row[keyName] ?? row.asset_class ?? "—"}</TableCell>
                <TableCell className="mono">{row.trades}</TableCell>
                <TableCell className="mono">{row.win_rate_pct.toFixed(1)}%</TableCell>
                <TableCell className={cn("mono", row.pnl >= 0 ? "text-emerald-300" : "text-red-300")}>
                  {money(row.pnl)}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </Panel>
  );
}
