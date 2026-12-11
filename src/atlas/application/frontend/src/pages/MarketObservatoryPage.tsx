// ATLAS Application - Market Observatory Page (M4.6)
// Real market data from Coinbase public provider via backend API
import { useCallback, useEffect, useRef, useState } from "react";
import { PageHeader, Panel, PanelHeader } from "../components/ui";
import { Search, CandlestickChart as CandleIcon, ListFilter, Activity, Shield, Wifi, WifiOff, Clock } from "lucide-react";
import { useAppState } from "../../store";
import { api } from "../../services/api";
import { wsService } from "../../services/websocket";
import type { InstrumentSummary, MarketCandle, TickerUpdate } from "../../types";
import { MarketOverview } from "../components/market/MarketOverview";
import { WatchlistPanel, DataQualityPanel } from "../components/market/WatchlistPanel";

const SUPPORTED_TIMEFRAMES = ["1m", "5m", "15m", "1h", "6h", "1d"] as const;

export function MarketObservatoryPage() {
  const [instruments, setInstruments] = useState<InstrumentSummary[]>([]);
  const [selectedInstrument, setSelectedInstrument] = useState<string | null>(null);
  const [timeframe, setTimeframe] = useState("1h");
  const [candles, setCandles] = useState<MarketCandle[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [ticker, setTicker] = useState<Record<string, any>>({});
  const [wsConnected, setWsConnected] = useState(false);
  const [lastUpdate, setLastUpdate] = useState<string | null>(null);

  const { apiReachable, connection } = useAppState();
  const tickerRef = useRef(ticker);
  tickerRef.current = ticker;

  // Load instruments on mount
  useEffect(() => {
    (async () => {
      try {
        setLoading(true);
        const res = await api.listInstruments();
        setInstruments(res.instruments);
        // Select first instrument (prefer BTC/USD)
        const btc = res.instruments.find((i) => i.symbol === "BTC/USD");
        const first = btc || res.instruments[0];
        if (first) {
          setSelectedInstrument(first.canonical_id);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load instruments");
      } finally {
        setLoading(false);
      }
    })();
  }, []);

  // Connect to market WebSocket on mount
  useEffect(() => {
    wsService.connectMarket();
    setWsConnected(wsService.isMarketConnected());

    const unsubscribe = wsService.onMarketConnectionChange((connected) => {
      setWsConnected(connected);
    });

    const unsubscribeMessages = wsService.onMarketMessage((data: any) => {
      if (data.type === "ticker" && data.instrument_id) {
        setTicker((prev) => ({ ...prev, [data.instrument_id]: data.data }));
        setLastUpdate(new Date().toISOString());
      }
    });

    return () => {
      unsubscribe();
      unsubscribeMessages();
    };
  }, []);

  // Subscribe to selected instrument on market WS
  useEffect(() => {
    if (wsService.isMarketConnected() && selectedInstrument) {
      wsService.subscribeMarket(selectedInstrument, "ticker");
    }
  }, [selectedInstrument, wsService.isMarketConnected()]);

  // Fetch candles for selected instrument
  const fetchCandles = useCallback(async () => {
    if (!selectedInstrument) return;
    try {
      setLoading(true);
      const now = new Date();
      const start = new Date(now.getTime() - 7 * 24 * 60 * 60 * 1000).toISOString();
      const res = await api.getMarketCandles(selectedInstrument, timeframe, start, now.toISOString(), 200);
      setCandles(res.candles);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load candles");
    } finally {
      setLoading(false);
    }
  }, [selectedInstrument, timeframe]);

  useEffect(() => {
    fetchCandles();
  }, [fetchCandles]);

  // Fetch data quality for selected instrument
  const fetchQuality = useCallback(async () => {
    if (!selectedInstrument) return;
    try {
      const res = await api.getDataQuality(selectedInstrument, timeframe);
      setQuality(res);
    } catch (err) {
      // Non-fatal
      setQuality(null);
    }
  }, [selectedInstrument, timeframe]);

  useEffect(() => {
    fetchQuality();
  }, [fetchQuality]);

  const livePrice = selectedInstrument ? tickerRef.current[selectedInstrument] : null;

  const handleInstrumentSelect = (e: React.ChangeEvent<HTMLSelectElement>) => {
    const id = e.target.value;
    if (id) {
      setSelectedInstrument(id);
      setError(null);
    }
  };

  if (loading && !instruments.length) {
    return (
      <div className="space-y-6">
        <PageHeader eyebrow="Markets" title="Market Observatory" description="Real-time market intelligence from Coinbase public data." />
        <div className="flex h-[400px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
          <div className="h-6 w-6 rounded-full bg-white/[0.03] animate-pulse" />
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="space-y-6">
        <PageHeader eyebrow="Markets" title="Market Observatory" description="Real-time market intelligence from Coinbase public data." />
        <Panel className="p-6">
          <PanelHeader>
            <h3 className="text-base font-semibold text-foreground">Error</h3>
          </PanelHeader>
          <div className="flex items-start gap-3 p-3 rounded-xl border border-red-500/20 bg-red-500/[0.04]">
            <Shield size={14} className="mt-0.5 text-red-300 shrink-0" />
            <div className="text-sm text-red-200">{error}</div>
          </div>
        </Panel>
      </div>
    );
  }

  const selectedInst = instruments.find((i) => i.canonical_id === selectedInstrument);

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Markets"
        title="Market Observatory"
        description="Real-time market data from Coinbase public REST and WebSocket."
        actions={
          <div className="flex items-center gap-2">
            <span className={cn(
              "inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium",
              wsConnected
                ? "border-emerald-500/20 bg-emerald-500/[0.06] text-emerald-300"
                : "border-red-500/20 bg-red-500/[0.06] text-red-300"
            )}>
              <span className={cn("h-1.5 w-1.5 rounded-full", wsConnected ? "bg-emerald-400" : "bg-red-400")} />
              {wsConnected ? "WS Live" : "WS Offline"}
            </span>
            {lastUpdate && (
              <div className="hidden items-center gap-1 text-xs text-muted-foreground 2xl:flex">
                <Clock size={13} />
                <span className="mono">{lastUpdate}</span>
              </div>
            )}
          </div>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Market Overview + Chart (left, spans 8) */}
        <Panel className="lg:col-span-8 p-0">
          <PanelHeader>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <CandleIcon size={16} className="text-electric-blue" />
                <h3 className="text-base font-semibold text-foreground">Price Chart</h3>
              </div>
              <selectTimeframe
                value={timeframe}
                onChange={setTimeframe}
              />
              <Badge variant={selectedInst?.status === "ACTIVE" ? "success" : "default"}>
                {selectedInst?.status || "unknown"}
              </Badge>
            </div>
            <p className="mt-1 text-sm text-muted-foreground">
              {selectedInst?.symbol || "Select instrument"} • {selectedInst?.provider_ids.coinbase || "—"}
            </p>
          </PanelHeader>

          {selectedInstrument ? (
            <div className="p-6">
              <MarketOverview instrumentId={selectedInstrument} />
              <ChartPanel candles={candles} instrumentId={selectedInstrument} />
            </div>
          ) : (
            <div className="p-6 flex h-[500px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
              <div className="flex flex-col items-center gap-3">
                <CandleIcon size={32} className="text-muted-foreground/40" />
                <p className="text-sm text-muted-foreground">Select an instrument from the list to view its chart.</p>
              </div>
            </div>
          )}
        </Panel>

        {/* Right panel: Instrument selector + Watchlist + Data Quality */}
        <Panel className="lg:col-span-4 p-0">
          <div className="space-y-6 p-6">
            {/* Instrument Discovery */}
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold uppercase tracking-[0.14em] text-muted-foreground">Instrument Discovery</h3>
                <Badge>{instruments.length}</Badge>
              </div>
              <div className="relative">
                <Search size={15} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" />
                <select
                  value={selectedInstrument || ""}
                  onChange={handleInstrumentSelect}
                  className="flex h-10 w-full rounded-xl border border-white/[0.08] bg-[#0f1623] pl-9 pr-3 text-sm text-foreground outline-none transition focus:border-electric-blue/40"
                >
                  <option value="">Select instrument...</option>
                  {instruments.map((inst) => (
                    <option key={inst.canonical_id} value={inst.canonical_id}>
                      {inst.symbol} ({inst.provider_ids.coinbase || inst.canonical_id})
                    </option>
                  ))}
                </select>
              </div>
              {selectedInst && (
                <div className="mt-3 p-3 rounded-lg border border-white/[0.06] bg-white/[0.02]">
                  <div className="text-xs font-medium text-foreground">{selectedInst.symbol}</div>
                  <div className="text-[10px] text-muted-foreground">{selectedInst.canonical_id}</div>
                  <div className="mt-2 flex items-center gap-2">
                    <Badge variant="success">{selectedInst.status}</Badge>
                    <span className="text-[10px] text-muted-foreground">{selectedInst.exchange}</span>
                  </div>
                </div>
              )}
            </div>

            {/* Watchlist */}
            <WatchlistPanel />

            {/* Data Quality */}
            <DataQualityPanel instrumentId={selectedInstrument || ""} />
          </div>
        </Panel>
      </div>
    </div>
  );
}

function cn(...classes: (string | boolean | undefined | null)[]): string {
  return classes.filter(Boolean).join(" ");
}

function selectTimeframe({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return (
    <select
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className="flex h-9 w-32 rounded-xl border border-white/[0.08] bg-[#0f1623] px-2 py-1.5 text-xs text-foreground outline-none transition focus:border-electric-blue/40"
    >
      {SUPPORTED_TIMEFRAMES.map((tf) => (
        <option key={tf} value={tf}>
          {tf}
        </option>
      ))}
    </select>
  );
}

function ChartPanel({ candles, instrumentId }: { candles: MarketCandle[]; instrumentId: string }) {
  if (!candles || candles.length === 0) {
    return (
      <div className="mt-4 flex h-[240px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
        <div className="flex flex-col items-center gap-3">
          <Activity size={22} className="text-muted-foreground/40" />
          <p className="text-sm text-muted-foreground">No chart data available for this instrument and timeframe.</p>
        </div>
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
  const height = 240;
  const padding = 35;
  const chartWidth = width - padding * 2;
  const chartHeight = height - padding * 2;

  const xScale = (i: number) => padding + (i / Math.max(candles.length - 1, 1)) * chartWidth;
  const yScale = (price: number) => height - padding - ((price - minPrice) / priceRange) * chartHeight;
  const vYScale = (vol: number) => height - padding - (vol / maxVolume) * (chartHeight * 0.3);

  return (
    <div className="mt-4">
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

          // Wick
          const wickEl = (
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

          // Body
          const bodyTop = yScale(Math.max(open, close));
          const bodyBottom = yScale(Math.min(open, close));
          const bodyHeight = Math.max(1, bodyBottom - bodyTop);

          return (
            <g key={`candle-${i}`}>
              {wickEl}
              <rect
                x={x - w / 2}
                y={bodyTop}
                width={w}
                height={bodyHeight}
                fill={isUp ? "url(#grad-up)" : "url(#grad-down)"}
                stroke={isUp ? "#10b981" : "#ef4444"}
                strokeWidth={1}
              />
            </g>
          );
        })}
      </svg>
      <div className="mt-2 flex justify-between text-[10px] text-muted-foreground">
        <span>{new Date(candles[0].open_time).toLocaleDateString()}</span>
        <span>{new Date(candles[candles.length - 1].open_time).toLocaleDateString()}</span>
      </div>
    </div>
  );
}