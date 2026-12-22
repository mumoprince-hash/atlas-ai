// ATLAS Track Record — the self-vet page.
// Two honest measurements:
//   1. walk-forward replay of the recommendation model over real history
//   2. the forward ledger: every recorded call graded right/wrong once its horizon matures
// Plus the demo-trading history that those calls produced.
import { useCallback, useEffect, useState } from "react";
import {
  Alert, Badge, Button, EmptyState, PageHeader, Panel, PanelHeader, Select, Skeleton,
  Table, TableBody, TableCell, TableHeader, TableHeaderCell, TableRow,
} from "../components/ui";
import { api, downloadCsv } from "../services/api";
import type {
  DemoAccount, PaperPosition, PaperTrade, PredictionRow, SelfVetResponse, TrackRecordResponse,
} from "../services/api";
import { cn } from "../lib/utils";
import { CheckCircle2, Download, RefreshCw, Target, XCircle } from "lucide-react";

function pct(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : `${value.toFixed(1)}%`;
}

export function TrackRecordPage() {
  const [selfVet, setSelfVet] = useState<SelfVetResponse | null>(null);
  const [record, setRecord] = useState<TrackRecordResponse | null>(null);
  const [accounts, setAccounts] = useState<DemoAccount[]>([]);
  const [accountId, setAccountId] = useState("demo");
  const [trades, setTrades] = useState<PaperTrade[]>([]);
  const [positions, setPositions] = useState<PaperPosition[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [busyPosition, setBusyPosition] = useState<string | null>(null);

  const load = useCallback(
    async (refresh = false) => {
      setLoading(true);
      setError("");
      try {
        // Sequential on purpose: the walk-forward scan warms the backend candle
        // cache that the ledger grading then reuses instead of refetching.
        const vet = await api.getSelfVet({ samples: 40, refresh });
        setSelfVet(vet);
        const rec = await api.getTrackRecord({ limit: 150 });
        setRecord(rec);
        const accts = await api.getDemoAccounts().catch(() => ({ count: 0, accounts: [] }));
        setAccounts(accts.accounts ?? []);
        if (accts.accounts?.length && !accts.accounts.some((a) => a.account_id === accountId)) {
          setAccountId(accts.accounts[0].account_id);
        }
      } catch (e: any) {
        setError(e?.message || "Could not load the track record");
      } finally {
        setLoading(false);
      }
    },
    [accountId]
  );

  const loadDemo = useCallback(async () => {
    try {
      const [t, p] = await Promise.all([
        api.getPaperTrades(accountId, 50),
        api.getPaperPositions(accountId),
      ]);
      setTrades(t.trades ?? []);
      setPositions(p.positions ?? []);
    } catch {
      setTrades([]);
      setPositions([]);
    }
  }, [accountId]);

  useEffect(() => {
    void load(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    void loadDemo();
  }, [loadDemo]);

  const closePosition = async (positionId: string) => {
    setBusyPosition(positionId);
    setError("");
    try {
      await api.closePaperPosition(accountId, positionId);
      await loadDemo();
      const accts = await api.getDemoAccounts().catch(() => null);
      if (accts) setAccounts(accts.accounts ?? []);
    } catch (e: any) {
      setError(e?.message || "Could not close the position");
    } finally {
      setBusyPosition(null);
    }
  };

  const demoPnl = trades.reduce((sum, t) => sum + (t.net_pnl ?? 0), 0);
  const live = record?.accuracy;
  const totals = record?.totals;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Self-vet"
        title="Track Record"
        description="Every call ATLAS makes is written down before the outcome is known, then graded against real candles. Walk-forward replay shows how the model behaves on history; the ledger shows how it behaves forward."
        actions={
          <div className="flex items-center gap-2">
            <Button
              variant="secondary"
              onClick={() => void downloadCsv("/elite/track-record/export?limit=500", "atlas-track-record.csv")}
            >
              <Download size={15} /> Export CSV
            </Button>
            <Button variant="secondary" onClick={() => void load(true)} disabled={loading}>
              <RefreshCw size={15} className={loading ? "animate-spin" : ""} /> Re-grade
            </Button>
          </div>
        }
      />

      {error && <Alert variant="destructive" title="Track record" description={error} />}

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Tile label="Walk-forward accuracy" value={pct(selfVet?.overall.accuracy_pct)} hint={selfVet ? `${selfVet.overall.correct}/${selfVet.overall.samples} calls` : "loading"} />
        <Tile label="Live ledger accuracy" value={pct(live?.accuracy_pct)} hint={live ? `${live.correct}/${live.scored} matured calls` : "no matured calls yet"} />
        <Tile label="Predictions recorded" value={totals ? String(totals.predictions) : "—"} hint={totals ? `${totals.pending} pending · ${totals.insufficient_data} ungradable` : undefined} />
        <Tile
          label={`Demo P&L (${accountId})`}
          value={`${demoPnl >= 0 ? "+" : ""}$${demoPnl.toFixed(2)}`}
          hint={`${trades.length} closed trades · ${positions.length} open`}
        />
      </div>

      {/* Walk-forward self-vet */}
      <Panel>
        <PanelHeader>
          <div className="flex items-center gap-2">
            <Target size={16} className="text-electric-blue" />
            <h3 className="text-base font-semibold text-foreground">Walk-forward self-vet</h3>
          </div>
          {selfVet && (
            <span className="text-[11px] text-muted-foreground">
              last {selfVet.window_bars} bars per instrument · {selfVet.evaluated_instruments}/{selfVet.universe_size} graded
            </span>
          )}
        </PanelHeader>
        {!selfVet ? (
          <Skeleton className="h-40" />
        ) : (
          <div className="space-y-5">
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              {selfVet.by_confidence.map((band) => (
                <div key={band.band} className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                  <div className="text-[10px] uppercase tracking-[0.12em] text-muted-foreground">{band.band}</div>
                  <div className="mono mt-1 text-lg font-semibold text-foreground">
                    {band.accuracy_pct === null ? "—" : band.band.includes("edge") ? `${band.accuracy_pct > 0 ? "+" : ""}${band.accuracy_pct.toFixed(1)} pp` : pct(band.accuracy_pct)}
                  </div>
                  <div className="mt-0.5 text-[11px] text-muted-foreground">
                    {band.samples === null ? "high band minus medium band" : `${band.correct}/${band.samples} calls · avg ${band.avg_return_pct ?? 0}%`}
                  </div>
                </div>
              ))}
            </div>

            {selfVet.confluence && (
              <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
                    Multi-timeframe confluence ({selfVet.confluence.rule})
                  </div>
                  <Badge variant={selfVet.confluence.accuracy_delta_vs_all_pct !== null && selfVet.confluence.accuracy_delta_vs_all_pct > 0 ? "success" : "warning"}>
                    {selfVet.confluence.accuracy_delta_vs_all_pct === null
                      ? "not measurable"
                      : `${selfVet.confluence.accuracy_delta_vs_all_pct > 0 ? "+" : ""}${selfVet.confluence.accuracy_delta_vs_all_pct.toFixed(1)} pp`}
                  </Badge>
                </div>
                <div className="mt-2 grid grid-cols-1 gap-2 text-xs md:grid-cols-3">
                  <div>
                    <span className="text-muted-foreground">Kept by the filter: </span>
                    <span className="mono">{pct(selfVet.confluence.kept.accuracy_pct)}</span>
                    <span className="text-muted-foreground"> ({selfVet.confluence.kept.samples} calls)</span>
                  </div>
                  <div>
                    <span className="text-muted-foreground">Filtered out: </span>
                    <span className="mono">{pct(selfVet.confluence.filtered.accuracy_pct)}</span>
                    <span className="text-muted-foreground"> ({selfVet.confluence.filtered.samples} calls)</span>
                  </div>
                  <div>
                    <span className="text-muted-foreground">Unmeasured rows: </span>
                    <span className="mono">{selfVet.confluence.unmeasured_rows}</span>
                  </div>
                </div>
                <p className="mt-2 text-[11px] text-muted-foreground">{selfVet.confluence.verdict}</p>
              </div>
            )}

            {selfVet.by_instrument.length === 0 ? (
              <EmptyState title="No history graded" description="The model stayed neutral across the window or no provider returned candles." />
            ) : (
              <Table>
                <TableHeader>
                  <tr>
                    <TableHeaderCell>Instrument</TableHeaderCell>
                    <TableHeaderCell>Class</TableHeaderCell>
                    <TableHeaderCell className="text-right">Calls</TableHeaderCell>
                    <TableHeaderCell className="text-right">Correct</TableHeaderCell>
                    <TableHeaderCell className="text-right">Accuracy</TableHeaderCell>
                    <TableHeaderCell className="text-right">Avg return</TableHeaderCell>
                    <TableHeaderCell className="text-right">Long / Short</TableHeaderCell>
                  </tr>
                </TableHeader>
                <TableBody>
                  {selfVet.by_instrument.map((row) => (
                    <TableRow key={row.symbol}>
                      <TableCell className="font-medium text-foreground">{row.symbol}</TableCell>
                      <TableCell><Badge variant="outline">{row.asset_class}</Badge></TableCell>
                      <TableCell className="text-right mono">{row.samples}</TableCell>
                      <TableCell className="text-right mono">{row.correct}</TableCell>
                      <TableCell className={cn("text-right mono", (row.accuracy_pct ?? 0) >= 50 ? "text-emerald-300" : "text-red-300")}>
                        {pct(row.accuracy_pct)}
                      </TableCell>
                      <TableCell className={cn("text-right mono", (row.avg_return_pct ?? 0) >= 0 ? "text-emerald-300" : "text-red-300")}>
                        {row.avg_return_pct === null ? "—" : `${row.avg_return_pct.toFixed(2)}%`}
                      </TableCell>
                      <TableCell className="text-right text-[11px] text-muted-foreground">
                        {row.long.correct}/{row.long.samples} · {row.short.correct}/{row.short.samples}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
            <p className="text-[11px] text-muted-foreground">
              Walk-forward samples overlap (each call is graded one horizon later), so expect autocorrelation. It measures the model's
              directional behaviour on real history — not a promise of future returns.
            </p>
          </div>
        )}
      </Panel>

      {/* Live ledger */}
      <Panel>
        <PanelHeader>
          <div className="flex items-center gap-2">
            <CheckCircle2 size={16} className="text-emerald-300" />
            <h3 className="text-base font-semibold text-foreground">Live prediction ledger</h3>
          </div>
          {record && (
            <span className="text-[11px] text-muted-foreground">
              {record.model_id} · resolved {record.resolution.matured} of {record.resolution.checked} pending
            </span>
          )}
        </PanelHeader>
        {!record ? (
          <Skeleton className="h-40" />
        ) : record.rows.length === 0 ? (
          <EmptyState
            title="No predictions recorded yet"
            description="Open Trade Ideas — every actionable read is written here before the outcome is known."
          />
        ) : (
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <Tile label="Matured" value={String(record.totals.matured)} hint={`of ${record.totals.predictions}`} />
              <Tile label="Correct" value={String(record.accuracy.correct)} hint={`${record.accuracy.wrong} wrong`} />
              <Tile label="Brier score" value={record.accuracy.brier_score === null ? "—" : record.accuracy.brier_score.toFixed(3)} hint="lower is better calibrated" />
              <Tile
                label="Confidence: right vs wrong"
                value={`${pct(record.accuracy.avg_confidence_when_correct_pct)} / ${pct(record.accuracy.avg_confidence_when_wrong_pct)}`}
                hint="does conviction track reality?"
              />
            </div>
            <Table>
              <TableHeader>
                <tr>
                  <TableHeaderCell>Called</TableHeaderCell>
                  <TableHeaderCell>Symbol</TableHeaderCell>
                  <TableHeaderCell>Side</TableHeaderCell>
                  <TableHeaderCell className="text-right">Confidence</TableHeaderCell>
                  <TableHeaderCell className="text-right">Entry</TableHeaderCell>
                  <TableHeaderCell className="text-right">Exit</TableHeaderCell>
                  <TableHeaderCell className="text-right">Return</TableHeaderCell>
                  <TableHeaderCell>Verdict</TableHeaderCell>
                </tr>
              </TableHeader>
              <TableBody>
                {record.rows.map((row) => (
                  <PredictionTableRow key={row.prediction_id} row={row} />
                ))}
              </TableBody>
            </Table>
          </div>
        )}
      </Panel>

      {/* Demo trading history */}
      <Panel>
        <PanelHeader>
          <div>
            <h3 className="text-base font-semibold text-foreground">Demo trading</h3>
            <p className="mt-1 text-xs text-muted-foreground">Paper fills from the demo engine — same RiskGate, no real money.</p>
          </div>
          <Select value={accountId} onChange={(e) => setAccountId(e.target.value)} className="w-[170px]">
            {accounts.length === 0 && <option value="demo">demo</option>}
            {accounts.map((a) => (
              <option key={a.account_id} value={a.account_id}>{a.account_id}</option>
            ))}
          </Select>
        </PanelHeader>

        {positions.length > 0 && (
          <div className="mb-5">
            <div className="mb-2 text-[10px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">Open positions</div>
            <Table>
              <TableHeader>
                <tr>
                  <TableHeaderCell>Symbol</TableHeaderCell>
                  <TableHeaderCell>Side</TableHeaderCell>
                  <TableHeaderCell className="text-right">Qty</TableHeaderCell>
                  <TableHeaderCell className="text-right">Entry</TableHeaderCell>
                  <TableHeaderCell className="text-right">Mark</TableHeaderCell>
                  <TableHeaderCell className="text-right">Stop</TableHeaderCell>
                  <TableHeaderCell className="text-right">Target</TableHeaderCell>
                  <TableHeaderCell className="text-right">uPnL</TableHeaderCell>
                  <TableHeaderCell className="text-right">Manage</TableHeaderCell>
                </tr>
              </TableHeader>
              <TableBody>
                {positions.map((p) => (
                  <TableRow key={p.position_id}>
                    <TableCell className="font-medium text-foreground">{p.symbol}</TableCell>
                    <TableCell>
                      <Badge variant={p.side === "buy" ? "success" : "destructive"}>{p.side.toUpperCase()}</Badge>
                    </TableCell>
                    <TableCell className="text-right mono">{p.quantity}</TableCell>
                    <TableCell className="text-right mono">{p.average_entry_price}</TableCell>
                    <TableCell className="text-right mono">{p.current_mark_price}</TableCell>
                    <TableCell className="text-right mono text-red-300">{p.stop_loss_price ?? "—"}</TableCell>
                    <TableCell className="text-right mono text-emerald-300">{p.take_profit_price ?? "—"}</TableCell>
                    <TableCell className={cn("text-right mono", p.unrealized_pnl >= 0 ? "text-emerald-300" : "text-red-300")}>
                      {p.unrealized_pnl.toFixed(4)}
                    </TableCell>
                    <TableCell className="text-right">
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={() => void closePosition(p.position_id)}
                        disabled={busyPosition === p.position_id}
                      >
                        {busyPosition === p.position_id ? "Closing…" : "Close"}
                      </Button>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        )}

        <div className="mb-2 text-[10px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">Closed trades</div>
        {trades.length === 0 ? (
          <EmptyState title="No closed demo trades" description="Take an idea from the Trade Ideas page to build a paper history." />
        ) : (
          <Table>
            <TableHeader>
              <tr>
                <TableHeaderCell>Closed</TableHeaderCell>
                <TableHeaderCell>Symbol</TableHeaderCell>
                <TableHeaderCell>Side</TableHeaderCell>
                <TableHeaderCell className="text-right">Qty</TableHeaderCell>
                <TableHeaderCell className="text-right">Entry</TableHeaderCell>
                <TableHeaderCell className="text-right">Exit</TableHeaderCell>
                <TableHeaderCell className="text-right">Fees</TableHeaderCell>
                <TableHeaderCell className="text-right">Net P&L</TableHeaderCell>
              </tr>
            </TableHeader>
            <TableBody>
              {trades.map((t) => (
                <TableRow key={t.trade_id}>
                  <TableCell className="text-[11px] text-muted-foreground">{new Date(t.closed_at).toLocaleString()}</TableCell>
                  <TableCell className="font-medium text-foreground">{t.symbol}</TableCell>
                  <TableCell>
                    <Badge variant={t.side === "buy" ? "success" : "destructive"}>{t.side.toUpperCase()}</Badge>
                  </TableCell>
                  <TableCell className="text-right mono">{t.quantity}</TableCell>
                  <TableCell className="text-right mono">{t.entry_price}</TableCell>
                  <TableCell className="text-right mono">{t.exit_price}</TableCell>
                  <TableCell className="text-right mono">{t.fees.toFixed(4)}</TableCell>
                  <TableCell className={cn("text-right mono", t.net_pnl >= 0 ? "text-emerald-300" : "text-red-300")}>
                    {t.net_pnl >= 0 ? "+" : ""}{t.net_pnl.toFixed(4)}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Panel>
    </div>
  );
}

function PredictionTableRow({ row }: { row: PredictionRow }) {
  const verdict =
    row.correct === true ? (
      <Badge variant="success"><CheckCircle2 size={11} /> correct</Badge>
    ) : row.correct === false ? (
      <Badge variant="destructive"><XCircle size={11} /> wrong</Badge>
    ) : (
      <Badge variant="outline">{row.status.toLowerCase().replace("_", " ")}</Badge>
    );
  return (
    <TableRow>
      <TableCell className="text-[11px] text-muted-foreground">{new Date(row.decided_at).toLocaleString()}</TableCell>
      <TableCell className="font-medium text-foreground">{row.symbol}</TableCell>
      <TableCell>
        <span className={row.side === "long" ? "text-emerald-300" : row.side === "short" ? "text-red-300" : "text-slate-400"}>
          {row.side.toUpperCase()}
        </span>
      </TableCell>
      <TableCell className="text-right mono">{row.confidence_pct.toFixed(1)}%</TableCell>
      <TableCell className="text-right mono">{row.entry_close ?? "—"}</TableCell>
      <TableCell className="text-right mono">{row.exit_close ?? "—"}</TableCell>
      <TableCell className={cn("text-right mono", (row.return_pct ?? 0) >= 0 ? "text-emerald-300" : "text-red-300")}>
        {row.return_pct === null ? "—" : `${row.return_pct > 0 ? "+" : ""}${row.return_pct.toFixed(2)}%`}
      </TableCell>
      <TableCell>{verdict}</TableCell>
    </TableRow>
  );
}

function Tile({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="surface p-4">
      <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">{label}</div>
      <div className="mono mt-2 text-lg font-semibold text-foreground">{value}</div>
      {hint && <div className="mt-1 text-[11px] text-muted-foreground">{hint}</div>}
    </div>
  );
}
