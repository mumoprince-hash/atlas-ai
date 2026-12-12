// ATLAS Application - Portfolio Page
// Real paper account balances, open positions, and aggregate P&L.
import { useEffect, useState } from "react";
import { api } from "../services/api";
import { Panel, PanelHeader, EmptyState, PageHeader, StatCard, StatusPill, Skeleton, Alert } from "../components/ui";
import { formatCurrency, getPnlColor, cn } from "../lib/utils";
import { Briefcase, Wallet, TrendingUp, PieChart } from "lucide-react";
import type { AccountSummary, PositionSummary } from "../types";

type KrakenBalance = { asset: string; total: string; free: string; used: string };
type KrakenBalancesResponse = { provider: string; timestamp: number; balances: KrakenBalance[]; count: number };

export function PortfolioPage() {
  const [accounts, setAccounts] = useState<AccountSummary[]>([]);
  const [positions, setPositions] = useState<PositionSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [kraken, setKraken] = useState<KrakenBalancesResponse | null>(null);
  const [krakenError, setKrakenError] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      setLoading(true);
      try {
        const [accs, krakenRes] = await Promise.all([
          api.listAccounts(),
          api.getKrakenBalances().catch((e: any) => {
            setKrakenError(e?.message || "Kraken unavailable");
            return null;
          }),
        ]);
        setAccounts(accs);
        if (krakenRes) setKraken(krakenRes);
        const primary = accs.find((a) => a.status === "ACTIVE") ?? accs[0];
        if (primary) {
          const pos = await api.listPositions(primary.account_id).catch(() => [] as PositionSummary[]);
          setPositions(pos);
        }
        setError(null);
      } catch (e: any) {
        setAccounts([]);
        setPositions([]);
        setError(e?.message || "Unable to load portfolio data.");
      } finally {
        setLoading(false);
      }
    })();
  }, []);

  const totals = {
    equity: accounts.reduce((s, a) => s + a.total_equity, 0),
    cash: accounts.reduce((s, a) => s + a.cash_balance, 0),
    realized: accounts.reduce((s, a) => s + a.realized_pnl, 0),
    unrealized: accounts.reduce((s, a) => s + a.unrealized_pnl, 0),
  };

  const unavailable = !!error && !loading;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Portfolio"
        title="Portfolio & Positions"
        description="Monitor paper account balances, open positions, and aggregate P&L across the trading environment."
      />
      {unavailable && (
        <Alert variant="destructive" title="Portfolio data unavailable" description={error || "Unable to load portfolio data from backend."} />
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          title="Total Equity"
          value={unavailable ? "--" : formatCurrency(totals.equity)}
          subtitle="All accounts"
          icon={<Briefcase size={18} />}
        />
        <StatCard
          title="Cash Balance"
          value={unavailable ? "--" : formatCurrency(totals.cash)}
          subtitle="Available capital"
          icon={<Wallet size={18} />}
        />
        <StatCard
          title="Realized P&L"
          value={unavailable ? "--" : `${totals.realized >= 0 ? "+" : ""}${formatCurrency(totals.realized)}`}
          subtitle="Closed trades"
          icon={<TrendingUp size={18} />}
        />
        <StatCard
          title="Unrealized P&L"
          value={unavailable ? "--" : `${totals.unrealized >= 0 ? "+" : ""}${formatCurrency(totals.unrealized)}`}
          subtitle="Open exposure"
          icon={<PieChart size={18} />}
        />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Paper Accounts panel */}
        <Panel className="xl:col-span-7">
          <PanelHeader>
            <div>
              <h3 className="text-base font-semibold text-foreground">Paper Accounts</h3>
              <p className="mt-1 text-sm text-muted-foreground">Account-level balances and status.</p>
            </div>
          </PanelHeader>
          {loading ? (
            <div className="space-y-3">{[...Array(3)].map((_, i) => <Skeleton key={i} className="h-12 w-full" />)}</div>
          ) : accounts.length === 0 ? (
            <EmptyState title="No accounts found" description="No paper trading accounts are available from the backend." />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr>
                    <th className="px-4 py-3 text-left">Account</th>
                    <th className="px-4 py-3 text-left">Status</th>
                    <th className="px-4 py-3 text-right">Equity</th>
                    <th className="px-4 py-3 text-right">Cash</th>
                    <th className="px-4 py-3 text-right">Realized P&L</th>
                    <th className="px-4 py-3 text-right">Unrealized P&L</th>
                  </tr>
                </thead>
                <tbody>
                  {accounts.map((a) => (
                    <tr key={a.account_id} className="border-b border-white/[0.05] hover:bg-white/[0.02]">
                      <td className="px-4 py-3.5">
                        <div className="font-medium text-foreground">{a.name || a.account_id}</div>
                        <div className="text-xs text-muted-foreground mono">{a.account_id}</div>
                      </td>
                      <td className="px-4 py-3.5"><StatusPill status={a.status} /></td>
                      <td className="px-4 py-3.5 text-right mono text-foreground">{formatCurrency(a.total_equity)}</td>
                      <td className="px-4 py-3.5 text-right mono text-slate-300">{formatCurrency(a.cash_balance)}</td>
                      <td className={cn("px-4 py-3.5 text-right mono", getPnlColor(a.realized_pnl))}>
                        {a.realized_pnl >= 0 ? "+" : ""}{formatCurrency(a.realized_pnl)}
                      </td>
                      <td className={cn("px-4 py-3.5 text-right mono", getPnlColor(a.unrealized_pnl))}>
                        {a.unrealized_pnl >= 0 ? "+" : ""}{formatCurrency(a.unrealized_pnl)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>

        {/* Open Positions panel */}
        <Panel className="xl:col-span-5">
          <PanelHeader>
            <div>
              <h3 className="text-base font-semibold text-foreground">Open Positions</h3>
              <p className="mt-1 text-sm text-muted-foreground">Current open positions for the primary account.</p>
            </div>
          </PanelHeader>
          {positionsContent(loading, positions)}
        </Panel>
      </div>

      {/* Kraken panel */}
      <Panel>
        <PanelHeader>
          <div>
            <h3 className="text-base font-semibold text-foreground">Kraken Account (Live)</h3>
            <p className="mt-1 text-sm text-muted-foreground">Real read-only balances from your connected Kraken account.</p>
          </div>
        </PanelHeader>
        {krakenContent(loading, krakenError, kraken)}
      </Panel>
    </div>
  );
}

function positionsContent(loading: boolean, positions: any[]) {
  if (loading) {
    return <div className="space-y-3">{[...Array(3)].map((_, i) => <Skeleton key={i} className="h-12 w-full" />)}</div>;
  }
  if (positions.length === 0) {
    return (
      <EmptyState title="No open positions" description="No positions are currently open for the selected paper account." />
    );
  }
  return (
    <div className="space-y-3">
      {positions.map((p) => (
        <div key={p.position_id} className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-4">
          <div className="flex items-start justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <span className="font-semibold text-foreground">{p.symbol}</span>
                <span className={cn("text-[10px] font-semibold uppercase tracking-wider", p.side === "buy" ? "text-emerald-300" : "text-red-300")}>
                  {p.side}
                </span>
              </div>
              <div className="mt-1 text-xs text-muted-foreground">
                Qty <span className="mono text-slate-300">{p.quantity}</span> &middot; Avg Entry{" "}
                <span className="mono text-slate-300">{formatCurrency(p.average_entry_price)}</span>
              </div>
            </div>
            <div className="text-right">
              <div className={cn("mono text-sm font-semibold", getPnlColor(p.unrealized_pnl))}>
                {p.unrealized_pnl >= 0 ? "+" : ""}{formatCurrency(p.unrealized_pnl)}
              </div>
              <div className="mt-1 text-xs text-muted-foreground">
                Mark {formatCurrency(p.current_mark_price)}
              </div>
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}

function krakenContent(loading: boolean, krakenError: string | null, kraken: any) {
  if (loading) {
    return <div className="space-y-3">{[...Array(3)].map((_, i) => <Skeleton key={i} className="h-10 w-full" />)}</div>;
  }
  if (krakenError && !kraken) {
    return <EmptyState title="Kraken data unavailable" description={krakenError} />;
  }
  if (!kraken || kraken.balances.length === 0) {
    return (
      <EmptyState title="No Kraken balances found" description="Your Kraken account returned no balances (or balances are zero)." />
    );
  }
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr>
            <th className="px-4 py-3 text-left">Asset</th>
            <th className="px-4 py-3 text-right">Total</th>
            <th className="px-4 py-3 text-right">Free</th>
            <th className="px-4 py-3 text-right">Used</th>
          </tr>
        </thead>
        <tbody>
          {kraken.balances.map((b: any) => (
            <tr key={b.asset} className="border-b border-white/[0.05]">
              <td className="px-4 py-3 text-left font-medium text-foreground">{b.asset}</td>
              <td className="px-4 py-3 text-right mono text-slate-300">{b.total}</td>
              <td className="px-4 py-3 text-right mono text-slate-300">{b.free}</td>
              <td className="px-4 py-3 text-right mono text-slate-300">{b.used}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
