// ATLAS Market Observatory - Market Overview Component
import { useEffect, useState } from "react";
import { api } from "../../services/api";
import type { MarketOverview, MarketCandle } from "../../types";
import { Panel, PanelHeader, StatCard, Badge, Alert, EmptyState } from "../ui";
import { RefreshCw, Clock, TrendingUp, TrendingDown, DollarSign, Activity, ShieldAlert } from "lucide-react";

export function MarketOverview({ instrumentId }: { instrumentId: string }) {
  const [overview, setOverview] = useState<MarketOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        setLoading(true);
        setError(null);
        const res = await api.getMarketOverview(instrumentId);
        if (!cancelled) setOverview(res.overview);
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : "Failed to load market overview");
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [instrumentId]);

  if (loading) {
    return (
      <Panel className="p-6">
        <PanelHeader>
          <div className="flex items-center gap-2">
            <DollarSign size={16} className="text-electric-blue" />
            <h3 className="text-base font-semibold text-foreground">Market Overview</h3>
          </div>
          <p className="mt-1 text-sm text-muted-foreground">Real-time price and 24h statistics.</p>
        </PanelHeader>
        <div className="flex h-[200px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
          <div className="flex flex-col items-center gap-3">
            <div data-testid="loading-pulse" className="h-4 w-4 rounded-full bg-white/[0.03] animate-pulse" />
            <div className="h-4 w-24 rounded-full bg-white/[0.03] animate-pulse" />
            <div className="h-4 w-48 rounded-full bg-white/[0.03] animate-pulse" />
          </div>
        </div>
      </Panel>
    );
  }

  if (error || !overview) {
    return (
      <Panel className="p-6">
        <PanelHeader>
          <div className="flex items-center gap-2">
            <ShieldAlert size={16} className="text-red-300" />
            <h3 className="text-base font-semibold text-foreground">Market Overview</h3>
          </div>
        </PanelHeader>
        <Alert variant="destructive" title="Unable to load market data" description={error || "Unknown error"} />
        <button
          onClick={() => window.dispatchEvent(new Event("refresh-market"))}
          className="mt-4 inline-flex items-center gap-2 rounded-xl border border-white/[0.08] bg-white/[0.02] px-3 py-2 text-sm text-foreground transition hover:bg-white/[0.05]"
        >
          <RefreshCw size={14} className="mr-2" />
          Retry
        </button>
      </Panel>
    );
  }

  const isPositive = overview.change_24h_pct ? parseFloat(overview.change_24h_pct) >= 0 : false;
  // "delayed" is the honest state for daily providers (equities, FX, metals):
  // the candle is real, it just is not a streaming tick.
  const freshnessVariant =
    overview.data_freshness === "live"
      ? "success"
      : overview.data_freshness === "stale" || overview.data_freshness === "delayed"
        ? "warning"
        : "destructive";

  return (
    <Panel className="p-6">
      <PanelHeader>
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <DollarSign size={16} className="text-electric-blue" />
            <h3 className="text-base font-semibold text-foreground">Market Overview</h3>
          </div>
          <Badge variant={freshnessVariant}>{overview.data_freshness.toUpperCase()}</Badge>
        </div>
        <p className="mt-1 text-sm text-muted-foreground">
          {overview.instrument_id} • {overview.source} • {overview.last_update || "no data"}
        </p>
      </PanelHeader>

      <div className="mt-6 grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard
          title="Last Price"
          value={overview.last_price ?? "—"}
          subtitle="USD"
          icon={<Activity size={20} className="text-electric-blue" />}
        />
        <StatCard
          title="24h Change"
          value={overview.change_24h_pct ? `${parseFloat(overview.change_24h_pct).toFixed(2)}%` : "—"}
          subtitle={overview.change_24h ? `${isPositive ? "+" : ""}${parseFloat(overview.change_24h).toFixed(2)}` : "—"}
          trend={{
            label: "24h",
            value: Math.abs(parseFloat(overview.change_24h_pct || "0")),
            positive: isPositive,
          }}
          icon={isPositive ? <TrendingUp size={20} className="text-emerald-400" /> : <TrendingDown size={20} className="text-red-400" />}
        />
        <StatCard
          title="24h High"
          value={overview.high_24h ?? "—"}
          subtitle="USD"
          icon={<TrendingUp size={16} className="text-slate-400" />}
        />
        <StatCard
          title="24h Low"
          value={overview.low_24h ?? "—"}
          subtitle="USD"
          icon={<TrendingDown size={16} className="text-slate-400" />}
        />
        <StatCard
          title="24h Volume"
          value={overview.volume_24h ?? "—"}
          subtitle="Base units"
          icon={<DollarSign size={20} className="text-slate-400" />}
        />
        <StatCard
          title="Bid / Ask"
          value={`${overview.bid ?? "—"} / ${overview.ask ?? "—"}`}
          subtitle="USD"
          icon={<ShieldAlert size={20} className="text-slate-400" />}
        />
      </div>

      {overview.data_freshness !== "live" && (
        <div className="mt-4 p-3 rounded-xl border border-amber-500/20 bg-amber-500/[0.04]">
          <div className="flex items-start gap-3">
            <Clock size={14} className="mt-0.5 text-amber-400 shrink-0" />
            <div>
              <p className="text-sm font-medium text-foreground">Data freshness: {overview.data_freshness}</p>
              <p className="text-xs text-muted-foreground">Last update: {overview.last_update || "unknown"}</p>
            </div>
          </div>
        </div>
      )}
    </Panel>
  );
}

export function CandlestickChart({ candles }: { candles: MarketCandle[] }) {
  if (!candles || candles.length === 0) {
    return (
      <div className="flex h-[360px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
        <EmptyState icon={<Activity size={22} />} title="No chart data" description="No historical candles available for this instrument and timeframe." />
      </div>
    );
  }

  // Calculate price range for Y axis
  const prices = candles.flatMap((c) => [parseFloat(c.high), parseFloat(c.low)]);
  const maxPrice = Math.max(...prices);
  const minPrice = Math.min(...prices);
  const priceRange = maxPrice - minPrice || 1;

  // Calculate volume range
  const volumes = candles.map((c) => parseFloat(c.volume));
  const maxVolume = Math.max(...volumes) || 1;

  const width = 600;
  const height = 280;
  const padding = 40;
  const chartWidth = width - padding * 2;
  const chartHeight = height - padding * 2;

  const xScale = (i: number) => padding + (i / Math.max(candles.length - 1, 1)) * chartWidth;
  const yScale = (price: number) => height - padding - ((price - minPrice) / priceRange) * chartHeight;
  const vYScale = (vol: number) => height - padding - (vol / maxVolume) * (chartHeight * 0.3);

  return (
    <Panel className="p-6">
      <PanelHeader>
        <div className="flex items-center gap-2">
          <Activity size={16} className="text-electric-blue" />
          <h3 className="text-base font-semibold text-foreground">Price Chart</h3>
        </div>
        <p className="mt-1 text-sm text-muted-foreground">OHLCV candlestick chart with volume.</p>
      </PanelHeader>

      <div className="mt-4 flex h-[320px] items-end gap-1">
        {/* Price chart (candles) */}
        <svg width={width} height={height} className="w-full h-full">
          <defs>
            <linearGradient id="grad-up" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#10b981" stopOpacity="0.6" />
              <stop offset="100%" stopColor="#10b981" stopOpacity="0.2" />
            </linearGradient>
            <linearGradient id="grad-down" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#ef4444" stopOpacity="0.6" />
              <stop offset="100%" stopColor="#ef4444" stopOpacity="0.2" />
            </linearGradient>
          </defs>

          {/* Price axis labels */}
          <text x={10} y={yScale(maxPrice)} fill="#94a3b8" fontSize={10}>
            {maxPrice.toFixed(2)}
          </text>
          <text x={10} y={yScale((maxPrice + minPrice) / 2)} fill="#94a3b8" fontSize={10}>
            {((maxPrice + minPrice) / 2).toFixed(2)}
          </text>
          <text x={10} y={yScale(minPrice)} fill="#94a3b8" fontSize={10}>
            {minPrice.toFixed(2)}
          </text>

          {/* Candles */}
          {candles.map((c, i) => {
            const open = parseFloat(c.open);
            const high = parseFloat(c.high);
            const low = parseFloat(c.low);
            const close = parseFloat(c.close);
            const isUp = close >= open;
            const x = xScale(i);
            const w = Math.max(6, chartWidth / candles.length * 0.6);

            // Wick (high-low line)
            (
              <line
                key={`wick-${i}`}
                x1={x}
                y1={yScale(high)}
                x2={x}
                y2={yScale(low)}
                stroke={isUp ? "#10b981" : "#ef4444"}
                strokeWidth={1}
              />
            );

            // Body (open-close rect)
            const bodyTop = yScale(Math.max(open, close));
            const bodyBottom = yScale(Math.min(open, close));
            const bodyHeight = Math.max(1, bodyBottom - bodyTop);

            return (
              <rect
                key={`body-${i}`}
                x={x - w / 2}
                y={bodyTop}
                width={w}
                height={bodyHeight}
                fill={isUp ? "url(#grad-up)" : "url(#grad-down)"}
                stroke={isUp ? "#10b981" : "#ef4444"}
                strokeWidth={1}
              />
            );
          })}
        </svg>

        {/* Volume bars */}
        <svg width={width} height={80}>
          {candles.map((c, i) => {
            const vol = parseFloat(c.volume);
            const x = xScale(i);
            const w = Math.max(6, chartWidth / candles.length * 0.6);
            const barHeight = vYScale(vol);
            return (
              <rect
                key={`vol-${i}`}
                x={x - w / 2}
                y={height - padding - barHeight}
                width={w}
                height={barHeight}
                fill="rgba(45, 212, 255, 0.3)"
              />
            );
          })}
        </svg>
      </div>
    </Panel>
  );
}