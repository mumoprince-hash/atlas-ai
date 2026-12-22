// ATLAS Trade Ideas — the pre-trade read.
// Every market with a live provider is scored before an order is allowed, and
// each idea carries its own entry/stop/target plus RiskGate-compatible sizing.
import { useCallback, useEffect, useState } from "react";
import {
  Alert, Badge, Button, EmptyState, PageHeader, Panel, PanelHeader, Select, Skeleton,
} from "../components/ui";
import { api } from "../services/api";
import type {
  DemoAccount, DemoTradeResponse, Recommendation, RecommendationsResponse,
} from "../services/api";
import { cn } from "../lib/utils";
import { AlertTriangle, ArrowRight, RefreshCw, ShieldCheck, Sparkles, TrendingDown, TrendingUp } from "lucide-react";

const MARKETS = [
  { id: "all", label: "All markets" },
  { id: "crypto", label: "Crypto (Coinbase 1h)" },
  { id: "forex", label: "Forex (ECB 1d)" },
  { id: "stocks", label: "Stocks (Yahoo 1d)" },
  { id: "etf", label: "ETFs (Yahoo 1d)" },
  { id: "indices", label: "Indices (Yahoo 1d)" },
  { id: "metals", label: "Metals (Yahoo 1d)" },
  { id: "commodities", label: "Commodities (Yahoo 1d)" },
];

function fmt(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const abs = Math.abs(value);
  const decimals = abs >= 1000 ? 2 : abs >= 1 ? Math.min(digits, 4) : 8;
  return value.toLocaleString(undefined, { maximumFractionDigits: decimals });
}

export function TradeIdeasPage() {
  const [accounts, setAccounts] = useState<DemoAccount[]>([]);
  const [accountId, setAccountId] = useState("demo");
  const [market, setMarket] = useState("all");
  const [data, setData] = useState<RecommendationsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [busySymbol, setBusySymbol] = useState<string | null>(null);
  const [result, setResult] = useState<DemoTradeResponse | null>(null);
  const [showSkipped, setShowSkipped] = useState(false);
  const [requireConfluence, setRequireConfluence] = useState(false);

  const loadAccounts = useCallback(async () => {
    try {
      const res = await api.getDemoAccounts();
      setAccounts(res.accounts ?? []);
    } catch {
      // Accounts are optional for the read; the ideas still load without one.
    }
  }, []);

  const load = useCallback(
    async (refresh = false) => {
      setLoading(true);
      setError("");
      try {
        const res = await api.getRecommendations({
          asset_class: market === "all" ? undefined : market,
          limit: 25,
          account_id: accountId,
          refresh,
          require_confluence: requireConfluence,
        });
        setData(res);
      } catch (e: any) {
        setError(e?.message || "Could not load recommendations");
      } finally {
        setLoading(false);
      }
    },
    [accountId, market, requireConfluence]
  );

  useEffect(() => {
    void loadAccounts();
  }, [loadAccounts]);

  useEffect(() => {
    void load(false);
  }, [load]);

  const createDemoAccount = async () => {
    try {
      const res = await api.createDemoAccount({ account_id: accountId, name: "Demo Trading", initial_capital: 10000 });
      if (res.account) setAccountId(res.account.account_id);
      await loadAccounts();
      await load(false);
    } catch (e: any) {
      setError(e?.message || "Could not create the demo account");
    }
  };

  const takeTrade = async (idea: Recommendation) => {
    setBusySymbol(idea.symbol);
    setResult(null);
    try {
      const res = await api.submitDemoTrade({ account_id: accountId, symbol: idea.symbol, side: idea.side });
      setResult(res);
      await loadAccounts();
    } catch (e: any) {
      setError(e?.message || "Demo trade failed");
    } finally {
      setBusySymbol(null);
    }
  };

  const ideas = data?.recommendations ?? [];
  const activeAccount = accounts.find((a) => a.account_id === accountId) ?? null;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Pre-trade read"
        title="Trade Ideas"
        description="ATLAS scores every market with a live provider before any order. Each idea ships with entry, stop, target and the exact size that respects RiskGate."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Select value={market} onChange={(e) => setMarket(e.target.value)} className="w-[190px]">
              {MARKETS.map((m) => (
                <option key={m.id} value={m.id}>{m.label}</option>
              ))}
            </Select>
            <Select value={accountId} onChange={(e) => setAccountId(e.target.value)} className="w-[170px]">
              {accounts.length === 0 && <option value="demo">demo</option>}
              {accounts.map((a) => (
                <option key={a.account_id} value={a.account_id}>
                  {a.account_id}
                </option>
              ))}
            </Select>
            <Button variant="secondary" size="md" onClick={() => void load(true)} disabled={loading}>
              <RefreshCw size={15} className={loading ? "animate-spin" : ""} /> Rescan
            </Button>
            <Button
              variant={requireConfluence ? "primary" : "secondary"}
              size="md"
              onClick={() => setRequireConfluence((v) => !v)}
              title="Only show ideas the higher timeframe confirms. Measured on the Track Record page: this filter has not improved accuracy, so it is off by default."
            >
              MTF filter {requireConfluence ? "on" : "off"}
            </Button>
          </div>
        }
      />

      {error && <Alert variant="destructive" title="Recommendation engine" description={error} />}

      {/* Summary */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <SummaryTile label="Markets scanned" value={data ? `${data.scanned}/${data.universe_size}` : "—"} hint={data?.providers.join(" · ")} />
        <SummaryTile
          label="Actionable ideas"
          value={data ? String(data.actionable_count) : "—"}
          hint={
            data
              ? data.confluence?.enforced
                ? `${data.filtered_by_confluence ?? 0} blocked by the MTF filter`
                : `${data.confluence?.measured ?? 0} higher-timeframe reads, advisory`
              : "score outside the neutral band"
          }
        />
        <SummaryTile
          label="Demo equity"
          value={activeAccount ? `$${activeAccount.total_equity.toLocaleString(undefined, { maximumFractionDigits: 2 })}` : "no account"}
          hint={activeAccount ? `risk ${(data ? data.risk_pct * 100 : 0.5).toFixed(2)}% / trade` : "create one below"}
        />
        <SummaryTile label="Predictions logged" value={data ? String(data.recorded_predictions) : "—"} hint="graded on the Track Record page" />
      </div>

      {!activeAccount && (
        <Panel className="flex items-center justify-between gap-4">
          <div>
            <div className="text-sm font-medium text-foreground">No demo account yet</div>
            <p className="mt-1 text-xs text-muted-foreground">
              Create a $10,000 paper account to place demo trades against these reads. No real money, ever.
            </p>
          </div>
          <Button onClick={() => void createDemoAccount()}>Create demo account</Button>
        </Panel>
      )}

      {/* Ideas */}
      {loading && !data ? (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Skeleton className="h-52" />
          <Skeleton className="h-52" />
        </div>
      ) : ideas.length === 0 ? (
        <Panel>
          <EmptyState
            title="No actionable setups right now"
            description="The model abstains when no market clears its threshold. That is a valid answer — forcing a trade here is how accounts bleed."
          />
        </Panel>
      ) : (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
          {ideas.map((idea) => (
            <IdeaCard
              key={idea.symbol}
              idea={idea}
              busy={busySymbol === idea.symbol}
              onTrade={() => void takeTrade(idea)}
              disabled={!activeAccount}
            />
          ))}
        </div>
      )}

      {/* Last demo trade */}
      {result && (
        <Panel>
          <PanelHeader>
            <div className="flex items-center gap-2">
              <ShieldCheck size={16} className="text-electric-blue" />
              <h3 className="text-base font-semibold text-foreground">Demo trade result — {result.pre_trade?.symbol ?? ""}</h3>
            </div>
            <Badge variant={result.executed ? "success" : "destructive"}>{result.executed ? "executed" : "not executed"}</Badge>
          </PanelHeader>
          <p className="text-sm text-muted-foreground">{result.reason}</p>
          <div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-4">
            <SummaryTile label="RiskGate" value={result.risk ? (result.risk.approved ? "approved" : "blocked") : "n/a"} hint={result.risk?.reason} />
            <SummaryTile label="Proposed loss" value={result.risk ? `$${result.risk.proposed_loss.toFixed(2)}` : "—"} hint={result.risk ? `max $${result.risk.max_allowed_loss.toFixed(2)}` : undefined} />
            <SummaryTile label="Fill" value={result.order?.average_fill_price ? fmt(result.order.average_fill_price) : "—"} hint={result.order ? `${result.order.filled_quantity} @ ${result.order.status}` : undefined} />
            <SummaryTile label="Equity after" value={result.account ? `$${result.account.total_equity.toFixed(2)}` : "—"} hint={result.account?.account_id} />
          </div>
        </Panel>
      )}

      {/* Honest coverage gaps */}
      <Panel>
        <PanelHeader>
          <div className="flex items-center gap-2">
            <AlertTriangle size={16} className="text-amber-300" />
            <h3 className="text-base font-semibold text-foreground">Markets without live data</h3>
          </div>
          <button onClick={() => setShowSkipped((v) => !v)} className="text-[11px] text-electric-blue hover:underline">
            {showSkipped ? "hide" : `show ${data?.skipped.length ?? 0}`}
          </button>
        </PanelHeader>
        <p className="text-xs text-muted-foreground">
          ATLAS will never invent a price. These instruments are excluded until a provider is wired.
        </p>
        {showSkipped && (
          <ul className="mt-3 space-y-1.5">
            {(data?.skipped ?? []).map((s) => (
              <li key={`${s.symbol}-${s.reason}`} className="flex flex-wrap items-center gap-2 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-xs">
                <span className="font-medium text-foreground">{s.symbol}</span>
                <Badge variant="outline">{s.asset_class}</Badge>
                <span className="text-muted-foreground">{s.reason}</span>
              </li>
            ))}
          </ul>
        )}
      </Panel>
    </div>
  );
}

function SummaryTile({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="surface p-4">
      <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">{label}</div>
      <div className="mono mt-2 text-lg font-semibold text-foreground">{value}</div>
      {hint && <div className="mt-1 truncate text-[11px] text-muted-foreground">{hint}</div>}
    </div>
  );
}

function IdeaCard({
  idea, busy, onTrade, disabled,
}: {
  idea: Recommendation;
  busy: boolean;
  onTrade: () => void;
  disabled: boolean;
}) {
  const long = idea.side === "long";
  const level = idea.levels;
  return (
    <Panel className="flex flex-col gap-4">
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-lg font-semibold text-foreground">{idea.symbol}</span>
            <Badge variant={long ? "success" : "destructive"}>
              {long ? <TrendingUp size={12} /> : <TrendingDown size={12} />}
              {idea.side.toUpperCase()}
            </Badge>
            <Badge variant="outline">{idea.asset_class}</Badge>
            <Badge variant="outline">{idea.timeframe}</Badge>
            {idea.confluence?.available && (
              <Badge variant={idea.confluence.passed ? "success" : "outline"}>
                {idea.confluence.timeframe} {idea.confluence.trend}
              </Badge>
            )}
          </div>
          <div className="mt-1 text-[11px] text-muted-foreground">
            {idea.provider} · {idea.candles} candles · horizon {idea.horizon_bars} bars
            {idea.change_pct !== null && ` · window ${idea.change_pct >= 0 ? "+" : ""}${idea.change_pct.toFixed(2)}%`}
          </div>
        </div>
        <div className="text-right">
          <div className="text-[10px] uppercase tracking-[0.14em] text-muted-foreground">Confidence</div>
          <div className={cn("mono text-xl font-semibold", long ? "text-emerald-300" : "text-red-300")}>
            {idea.confidence_pct.toFixed(1)}%
          </div>
        </div>
      </div>

      {level && (
        <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
          <MiniStat label="Last" value={fmt(idea.last_price)} />
          <MiniStat label="Entry" value={fmt(level.entry)} />
          <MiniStat label="Stop" value={fmt(level.stop)} tone="down" />
          <MiniStat label="Target" value={fmt(level.target)} tone="up" />
        </div>
      )}

      {idea.reasons.length > 0 && (
        <ul className="space-y-1 text-xs text-slate-300">
          {idea.reasons.slice(0, 4).map((r, i) => (
            <li key={i} className="flex gap-2">
              <Sparkles size={12} className="mt-0.5 shrink-0 text-electric-blue" />
              <span>{r}</span>
            </li>
          ))}
        </ul>
      )}

      {idea.confluence?.available && (
        <div className="flex items-start gap-2 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-[11px] text-muted-foreground">
          <Badge
            variant={
              idea.confluence.passed
                ? "success"
                : idea.confluence.enforced
                  ? "destructive"
                  : "outline"
            }
          >
            {idea.confluence.timeframe} {idea.confluence.trend}
          </Badge>
          <span>
            {idea.confluence.reason}
            {!idea.confluence.enforced && " (advisory — the filter is off)"}
          </span>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] pt-3">
        <div className="text-[11px] text-muted-foreground">
          {idea.sizing?.blocked_reason
            ? idea.sizing.blocked_reason
            : idea.sizing
              ? `size ${fmt(idea.sizing.quantity)} · risk $${idea.sizing.actual_risk.toFixed(2)} of $${idea.sizing.notional.toFixed(0)} notional${idea.sizing.capped_by_cash ? " (capped by cash)" : ""}`
              : "size unavailable"}
          {level && ` · RR ${level.rr}:1`}
        </div>
        <Button size="sm" onClick={onTrade} disabled={busy || disabled || Boolean(idea.sizing?.blocked_reason)}>
          {busy ? "Placing…" : <>Demo trade <ArrowRight size={13} /></>}
        </Button>
      </div>
    </Panel>
  );
}

function MiniStat({ label, value, tone }: { label: string; value: string; tone?: "up" | "down" }) {
  return (
    <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-2.5 py-2">
      <div className="text-[9px] uppercase tracking-[0.12em] text-muted-foreground">{label}</div>
      <div className={cn("mono mt-0.5 text-sm", tone === "up" ? "text-emerald-300" : tone === "down" ? "text-red-300" : "text-foreground")}>
        {value}
      </div>
    </div>
  );
}
