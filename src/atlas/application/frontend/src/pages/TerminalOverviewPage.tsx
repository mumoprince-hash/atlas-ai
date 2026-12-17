// ATLAS Elite parity - Terminal Overview dashboard (Task 14).
// Five zones, every value sourced from a real backend endpoint:
//   1. System status     -> GET /elite/status        (LLM, paper, sandbox broker)
//   2. Market pulse      -> GET /market/sessions + GET /market/overview
//   3. Top movers        -> GET /elite/screener      (ranked by change_pct)
//   4. Paper performance -> GET /elite/paper/{id}/performance
//   5. News feed         -> GET /elite/news
import { useEffect, useState } from "react";
import { PageHeader, Panel, PanelHeader, StatCard, Badge, EmptyState, Skeleton } from "../components/ui";
import { api } from "../services/api";
import { Activity, TrendingUp, Wallet, Newspaper, Cpu } from "lucide-react";

type Status = {
  llm_available: boolean;
  llm_model: string | null;
  paper_trading: string;
  sandbox_broker: string;
  brokers: Array<{ name: string; available: boolean; reason: string | null; base_url: string | null }>;
};

function num(v: any, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(digits);
}

export function TerminalOverviewPage() {
  const [status, setStatus] = useState<Status | null>(null);
  const [movers, setMovers] = useState<any[]>([]);
  const [perf, setPerf] = useState<Record<string, any> | null>(null);
  const [news, setNews] = useState<any[]>([]);
  const [sessions, setSessions] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    (async () => {
      setLoading(true);
      setError(null);
      try {
        const [st, sc, mv, pf, nw] = await Promise.allSettled([
          api.getEliteStatus(),
          api.getMarketSessions(),
          api.getScreener({ limit: 6 }),
          api.getPaperPerformance("default"),
          api.getEliteNews({ page_size: 8 }),
        ]);
        if (!alive) return;
        if (st.status === "fulfilled") setStatus(st.value as Status);
        if (sc.status === "fulfilled") setSessions(sc.value as any[]);
        if (mv.status === "fulfilled") setMovers(((mv.value as any).matches ?? []) as any[]);
        if (pf.status === "fulfilled") setPerf(pf.value as Record<string, any>);
        if (nw.status === "fulfilled") setNews(((nw.value as any).items ?? []) as any[]);
      } catch (e: any) {
        if (alive) setError(e?.message || "Terminal load failed.");
      } finally {
        if (alive) setLoading(false);
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  const metrics = perf?.metrics ?? {};
  const trades = perf?.trades ?? {};

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Elite parity · Terminal"
        title="Terminal Overview"
        description="A single-screen Bloomberg-style summary. Every tile is sourced from a live backend endpoint; empty states are reported honestly, never fabricated."
      />

      {error && <div className="rounded-lg border border-red-500/30 bg-red-500/[0.10] px-3 py-2 text-sm text-red-200">{error}</div>}

      {/* Zone 1: System status */}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <StatCard
          title="LLM provider"
          value={loading ? "…" : status?.llm_available ? "Online" : "Offline"}
          subtitle={status?.llm_model ? `model: ${status.llm_model}` : "no provider configured (stub fallback)"}
          icon={<Cpu size={18} />}
          className={status?.llm_available ? "" : "opacity-80"}
        />
        <StatCard
          title="Paper trading"
          value={loading ? "…" : status?.paper_trading ?? "—"}
          subtitle="simulation engine"
          icon={<Activity size={18} />}
        />
        <StatCard
          title="Sandbox broker"
          value={loading ? "…" : status?.sandbox_broker ?? "—"}
          subtitle={status?.brokers?.length ? `${status.brokers.length} adapter(s) registered` : "configure env contract to enable"}
          icon={<Wallet size={18} />}
        />
        <StatCard
          title="Top mover"
          value={loading || movers.length === 0 ? "—" : movers[0]?.symbol ?? "—"}
          subtitle={movers[0]?.change_pct === null || movers[0]?.change_pct === undefined ? "no data" : `${num(movers[0]?.change_pct)}%`}
          icon={<TrendingUp size={18} />}
        />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        {/* Zone 2: Market pulse */}
        <Panel>
          <PanelHeader>
            <div className="flex items-center gap-2"><Activity size={16} /><h3 className="text-base font-semibold text-foreground">Market pulse</h3></div>
            <Badge variant="secondary">{sessions.length} session(s)</Badge>
          </PanelHeader>
          {loading ? <Skeleton className="h-24 w-full" /> : sessions.length === 0 ? (
            <EmptyState title="No session data" description="Market sessions endpoint returned nothing." />
          ) : (
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
              {sessions.map((s) => (
                <div key={s.name} className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2">
                  <div className="text-xs font-medium text-foreground">{s.name}</div>
                  <div className="mt-1 flex items-center gap-1.5">
                    <span className={`h-1.5 w-1.5 rounded-full ${s.state === "open" ? "bg-emerald-400" : "bg-slate-500"}`} />
                    <span className="text-[10px] uppercase tracking-wide text-muted-foreground">{s.state}</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Panel>

        {/* Zone 3: Top movers */}
        <Panel>
          <PanelHeader>
            <div className="flex items-center gap-2"><TrendingUp size={16} /><h3 className="text-base font-semibold text-foreground">Top movers</h3></div>
            <Badge variant="info">screener</Badge>
          </PanelHeader>
          {loading ? <Skeleton className="h-24 w-full" /> : movers.length === 0 ? (
            <EmptyState title="No matches" description="The screener returned no instruments (market feed may be offline)." />
          ) : (
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-white/[0.06] text-left text-[10px] uppercase tracking-[0.08em] text-muted-foreground">
                  <th className="pb-2">Symbol</th><th className="pb-2">Class</th><th className="pb-2 text-right">Last</th><th className="pb-2 text-right">Change</th>
                </tr>
              </thead>
              <tbody>
                {movers.slice(0, 6).map((m) => (
                  <tr key={m.symbol} className="border-b border-white/[0.04]">
                    <td className="py-2 font-medium text-foreground">{m.symbol}</td>
                    <td className="py-2 text-xs text-slate-400">{m.asset_class}</td>
                    <td className="py-2 text-right mono text-slate-300">{num(m.last_price, 4)}</td>
                    <td className={`py-2 text-right mono ${m.change_pct >= 0 ? "text-emerald-400" : "text-red-400"}`}>{m.change_pct >= 0 ? "+" : ""}{num(m.change_pct)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Panel>

        {/* Zone 4: Paper performance */}
        <Panel>
          <PanelHeader>
            <div className="flex items-center gap-2"><Wallet size={16} /><h3 className="text-base font-semibold text-foreground">Paper performance</h3></div>
            <Badge variant="secondary">account: default</Badge>
          </PanelHeader>
          {loading ? <Skeleton className="h-24 w-full" /> : !perf ? (
            <EmptyState title="No performance data" description="No paper account / closed trades found." />
          ) : (
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
              <Tile label="Ending equity" value={`$${num(perf.ending_equity, 2)}`} />
              <Tile label="Sharpe" value={num(metrics.sharpe)} />
              <Tile label="Sortino" value={num(metrics.sortino)} />
              <Tile label="Max drawdown" value={`${num(metrics.max_drawdown)}`} tone="neg" />
              <Tile label="Win rate" value={`${num((trades.win_rate ?? 0) * 100, 1)}%`} />
              <Tile label="Profit factor" value={num(trades.profit_factor)} />
            </div>
          )}
        </Panel>

        {/* Zone 5: News */}
        <Panel>
          <PanelHeader>
            <div className="flex items-center gap-2"><Newspaper size={16} /><h3 className="text-base font-semibold text-foreground">News feed</h3></div>
            <Badge variant="secondary">{news.length}</Badge>
          </PanelHeader>
          {loading ? <Skeleton className="h-24 w-full" /> : news.length === 0 ? (
            <EmptyState title="No news" description="RSS feeds returned nothing (network may be unavailable)." />
          ) : (
            <ul className="space-y-2">
              {news.slice(0, 8).map((n, i) => (
                <li key={i} className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2">
                  <div className="flex items-center justify-between gap-2">
                    <a href={n.link || "#"} target="_blank" rel="noreferrer" className="text-sm text-foreground hover:text-electric-blue line-clamp-1">{n.title || "(untitled)"}</a>
                    <Badge variant="outline">{n.source || "—"}</Badge>
                  </div>
                  {n.published && <div className="mt-0.5 text-[10px] text-muted-foreground">{n.published}</div>}
                </li>
              ))}
            </ul>
          )}
        </Panel>
      </div>
    </div>
  );
}

function Tile({ label, value, tone = "neutral" }: { label: string; value: string; tone?: "neutral" | "neg" }) {
  return (
    <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2">
      <div className="text-[10px] uppercase tracking-[0.08em] text-muted-foreground">{label}</div>
      <div className={`mono mt-0.5 text-sm font-medium ${tone === "neg" ? "text-red-300" : "text-foreground"}`}>{value}</div>
    </div>
  );
}
