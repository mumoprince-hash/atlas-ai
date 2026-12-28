// ATLAS Application - Portfolio Page
// Real paper account balances, Whop live trading equity/funding/positions, and aggregate P&L.
import { useCallback, useEffect, useState } from "react";
import { api, newIdempotencyKey, whopApi } from "../services/api";
import type { WhopBrokerAccount, WhopDepositResponse } from "../services/api";
import { useAuth } from "../contexts/AuthContext";
import { WhopOnboardingPanel } from "../components/WhopOnboardingPanel";
import { Panel, PanelHeader, EmptyState, PageHeader, StatCard, StatusPill, Skeleton, Alert, Badge, Button, Input, Label } from "../components/ui";
import { formatCurrency, getPnlColor, cn } from "../lib/utils";
import { Briefcase, Wallet, TrendingUp, PieChart, ExternalLink, RefreshCw } from "lucide-react";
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
  const { user, email, provisionWhopAccount, whopSetupError } = useAuth();

  const [whop, setWhop] = useState<WhopBrokerAccount | null>(null);
  const [whopError, setWhopError] = useState<string | null>(null);
  const [depositAmount, setDepositAmount] = useState("100");
  const [depositCurrency, setDepositCurrency] = useState<"usd" | "cad" | "mxn">("usd");
  const [depositResult, setDepositResult] = useState<WhopDepositResponse | null>(null);
  const [depositing, setDepositing] = useState(false);
  const [fundError, setFundError] = useState<string | null>(null);
  const [signupEmail, setSignupEmail] = useState("");
  const [signingUp, setSigningUp] = useState(false);
  const [signupError, setSignupError] = useState<string | null>(null);

  const loadWhop = useCallback(async () => {
    try {
      const res = await api.getWhopBrokerAccount();
      setWhop(res);
      setWhopError(null);
      return res;
    } catch (e: any) {
      setWhopError(e?.message || "Whop account unavailable");
      return null;
    }
  }, []);

  useEffect(() => {
    setSignupEmail(user?.email || "");
  }, [user?.email]);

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
          loadWhop(),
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
  }, [loadWhop]);

  const handleCreateWhopAccount = async () => {
    setSigningUp(true);
    setSignupError(null);
    try {
      const customEmail = signupEmail.trim();
      if (customEmail && customEmail !== email) {
        await whopApi.signup({ email: customEmail });
      } else {
        const { error: setupError } = await provisionWhopAccount();
        if (setupError) throw new Error(setupError);
      }
      await loadWhop();
    } catch (e: any) {
      setSignupError(e?.message || "Could not create Whop subaccount.");
    } finally {
      setSigningUp(false);
    }
  };

  const handleDeposit = async () => {
    setDepositing(true);
    setFundError(null);
    setDepositResult(null);
    try {
      const res = await api.createWhopBrokerFunding(
        { amount: parseFloat(depositAmount) || undefined, currency: depositCurrency },
        newIdempotencyKey("whop_deposit")
      );
      setDepositResult(res);
      await loadWhop();
    } catch (e: any) {
      setFundError(e?.message || "Could not create deposit link.");
    } finally {
      setDepositing(false);
    }
  };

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
        description="Monitor live Whop trading equity, funding and positions alongside paper account balances and P&L."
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

      {/* Whop live trading account: equity, deposits, real positions */}
      <Panel>
        <PanelHeader>
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-base font-semibold text-foreground">Whop Live Trading Account</h3>
              <Badge variant={whop?.configured ? "success" : "outline"}>
                {whop?.configured ? `${whop.environment} · ${whop.api_version_date}` : "API key needed"}
              </Badge>
            </div>
            <p className="mt-1 text-sm text-muted-foreground">
              Real subaccount equity, margin, deposits and positions powered by your Whop API key.
            </p>
          </div>
          <button onClick={() => void loadWhop()} className="inline-flex items-center gap-1 text-[11px] text-electric-blue hover:underline">
            <RefreshCw size={12} /> Refresh
          </button>
        </PanelHeader>

        {whopError && !whop && <Alert variant="destructive" title="Whop unavailable" description={whopError} />}
        {whop && !whop.configured && (
          <Alert
            title="Connect Whop to unlock live funding and trading"
            description="Add WHOP_API_KEY (and optional WHOP_ENVIRONMENT=sandbox) to the server .env, then restart. Your Whop subaccount, deposits, markets, and orders will appear here and in Trade Desk."
          />
        )}
        {whop?.configured && (
          <WhopOnboardingPanel
            whop={whop}
            email={email}
            setupError={whopSetupError || signupError}
            provisioning={signingUp}
            onProvision={handleCreateWhopAccount}
          />
        )}
        {whop?.configured && !whop.has_account && (
          <div className="space-y-3 rounded-xl border border-white/[0.06] bg-white/[0.02] p-4">
            <p className="text-sm text-foreground">Need a different email for Whop? Enter a deliverable address and create your subaccount.</p>
            <div className="flex flex-wrap items-end gap-3">
              <div className="min-w-[240px] flex-1">
                <Label>Account email</Label>
                <Input type="email" placeholder="trader@example.com" value={signupEmail} onChange={(e) => setSignupEmail(e.target.value)} />
              </div>
              <Button onClick={() => void handleCreateWhopAccount()} disabled={signingUp || !signupEmail.includes("@")}>
                {signingUp ? "Creating..." : "Create Whop subaccount"}
              </Button>
            </div>
            {signupError && <p className="text-xs text-red-300">{signupError}</p>}
          </div>
        )}
        {whop?.configured && whop.has_account && (
          <div className="space-y-5">
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              {[
                { label: "Account Equity", value: whop.summary?.equity },
                { label: "Withdrawable", value: whop.summary?.withdrawable },
                { label: "Margin Used", value: whop.summary?.margin_used },
                { label: "Position Notional", value: whop.summary?.position_notional },
              ].map((item) => (
                <div key={item.label} className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                  <div className="text-[10px] uppercase tracking-[0.12em] text-muted-foreground">{item.label}</div>
                  <div className="mt-1 mono text-lg font-semibold text-foreground">
                    {item.value != null ? formatCurrency(item.value) : "—"}
                  </div>
                </div>
              ))}
            </div>
            <div className="text-xs text-muted-foreground">
              Subaccount <span className="mono text-slate-300">{whop.account_id}</span>
              {whop.summary?.wallet_id ? <> · Wallet <span className="mono text-slate-300">{whop.summary.wallet_id}</span></> : null}
              {whop.summary?.trading_provider ? <> · Venue {whop.summary.trading_provider}</> : null}
            </div>

            <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-4">
              <div className="flex items-center gap-2 text-sm font-medium text-foreground"><Wallet size={15} className="text-electric-blue" /> Add funds via Whop</div>
              <p className="mt-1 text-xs text-muted-foreground">Creates a hosted Whop deposit link for this subaccount. Funds appear after the transfer completes.</p>
              <div className="mt-3 flex flex-wrap items-end gap-3">
                <div>
                  <Label>Amount</Label>
                  <Input type="number" min="10" step="any" className="w-32" value={depositAmount} onChange={(e) => setDepositAmount(e.target.value)} />
                </div>
                <div>
                  <Label>Currency</Label>
                  <select
                    value={depositCurrency}
                    onChange={(e) => setDepositCurrency(e.target.value as "usd" | "cad" | "mxn")}
                    className="flex h-10 w-32 rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 text-sm text-foreground outline-none"
                  >
                    <option value="usd">USD</option>
                    <option value="cad">CAD</option>
                    <option value="mxn">MXN</option>
                  </select>
                </div>
                <Button onClick={() => void handleDeposit()} disabled={depositing || !depositAmount}>
                  {depositing ? "Creating link..." : "Create deposit link"}
                </Button>
              </div>
              {fundError && <p className="mt-2 text-xs text-red-300">{fundError}</p>}
              {depositResult?.hosted_url && (
                <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-muted-foreground">Deposit ready:</span>
                  <a href={depositResult.hosted_url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-electric-blue hover:underline">
                    Open Whop checkout <ExternalLink size={11} />
                  </a>
                </div>
              )}
            </div>

            {(whop.summary?.positions?.length ?? 0) > 0 && (
              <div className="space-y-2">
                <div className="text-xs font-semibold uppercase tracking-[0.12em] text-muted-foreground">Whop open positions</div>
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-white/[0.06] text-left text-[10px] uppercase tracking-[0.08em] text-muted-foreground">
                        <th className="pb-2">Market</th><th className="pb-2">Side</th><th className="pb-2 text-right">Size</th>
                        <th className="pb-2 text-right">Entry</th><th className="pb-2 text-right">Value</th><th className="pb-2 text-right">uPnL</th>
                      </tr>
                    </thead>
                    <tbody>
                      {whop.summary?.positions.map((p, i) => (
                        <tr key={String(p.position_id ?? p.symbol ?? i)} className="border-b border-white/[0.04]">
                          <td className="py-2 text-xs font-medium text-foreground">{p.symbol ?? "—"}</td>
                          <td className="py-2 text-xs"><span className={p.side === "short" || p.side === "sell" ? "text-red-400" : "text-emerald-400"}>{String(p.side ?? "—").toUpperCase()}</span></td>
                          <td className="py-2 text-right mono text-slate-300">{p.quantity ?? "—"}</td>
                          <td className="py-2 text-right mono text-slate-300">{p.entry_price ?? "—"}</td>
                          <td className="py-2 text-right mono text-slate-300">{p.position_value ?? "—"}</td>
                          <td className={cn("py-2 text-right mono", getPnlColor(p.unrealized_pnl ?? 0))}>
                            {p.unrealized_pnl != null ? `${p.unrealized_pnl >= 0 ? "+" : ""}${formatCurrency(p.unrealized_pnl)}` : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </Panel>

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
