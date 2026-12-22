// ATLAS Application - Market Observatory Page (M4.6+)
// Real market data from Coinbase public provider via backend API
import { useCallback, useEffect, useMemo, useState } from "react";
import { PageHeader, Panel, PanelHeader, Badge } from "../components/ui";
import { Search, CandlestickChart as CandleIcon, Clock, Shield, TrendingUp, TrendingDown, Minus } from "lucide-react";
import { api } from "../services/api";
import { wsService } from "../services/websocket";
import type { InstrumentSummary, MarketCandle } from "../types";
import { MarketOverview } from "../components/market/MarketOverview";
import { WatchlistPanel, DataQualityPanel } from "../components/market/WatchlistPanel";
import { InteractiveChart } from "../components/InteractiveChart";
import { CompareChart, type CompareSeries } from "../components/CompareChart";
import { normalizePercent } from "../lib/indicators";
import { TradePanel } from "../components/trade/TradePanel";

const COMPARE_PALETTE = ["#3b82f6", "#f59e0b", "#10b981", "#ef4444", "#a855f7", "#06b6d4", "#eab308", "#ec4899"];

const SUPPORTED_TIMEFRAMES = ["1m", "5m", "15m", "1h", "6h", "1d"] as const;

// Each provider publishes a different set of intervals. Offering 6h on a daily
// feed just produces a 400, so the picker follows the instrument's provider.
const TIMEFRAMES_BY_PROVIDER: Record<string, string[]> = {
  coinbase: ["1m", "5m", "15m", "1h", "6h", "1d"],
  yahoo: ["5m", "15m", "1h", "1d", "1w"],
  frankfurter: ["1d"],
};

const MARKET_CLASSES: { id: string; label: string }[] = [
  { id: "all", label: "All markets" },
  { id: "forex", label: "Forex" },
  { id: "crypto", label: "Crypto" },
  { id: "stocks", label: "Stocks" },
  { id: "etf", label: "ETFs" },
  { id: "indices", label: "Indices" },
  { id: "metals", label: "Metals" },
  { id: "commodities", label: "Commodities" },
];

const providerKeyFor = (inst?: InstrumentSummary | null): string => {
  const exchange = (inst?.exchange || "").toLowerCase();
  if (exchange.startsWith("coinbase")) return "coinbase";
  if (exchange in TIMEFRAMES_BY_PROVIDER) return exchange;
  return "";
};

type Prediction = {
  prediction_id: string;
  instrument: string;
  direction: number | null;
  predicted_confidence: number | null;
  predicted_probability: number | null;
  decision_timestamp: string;
  horizon_bars: number;
  model_family: string;
  model_id: string;
  status: string;
};

export function MarketObservatoryPage() {
  const [instruments, setInstruments] = useState<InstrumentSummary[]>([]);
  const [selectedInstrument, setSelectedInstrument] = useState<string | null>(null);
  const [timeframe, setTimeframe] = useState("1h");
  const [candles, setCandles] = useState<MarketCandle[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [lastUpdate, setLastUpdate] = useState<string | null>(null);
  const [assetClass, setAssetClass] = useState<string>("all");
  const [indicators, setIndicators] = useState<string[]>([]);
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [compareSymbols, setCompareSymbols] = useState<string[]>([]);
  const [compareSeries, setCompareSeries] = useState<CompareSeries[]>([]);
  const [compareLoading, setCompareLoading] = useState(false);

  // 13-indicator registry, kept in sync with backend atlas.intelligence.elite_indicators.
  const INDICATORS = [
    { id: "sma", label: "SMA", kind: "overlay" as const },
    { id: "ema", label: "EMA", kind: "overlay" as const },
    { id: "bollinger", label: "Bollinger", kind: "overlay" as const },
    { id: "donchian", label: "Donchian", kind: "overlay" as const },
    { id: "ichimoku", label: "Ichimoku", kind: "overlay" as const },
    { id: "vwap", label: "VWAP", kind: "overlay" as const },
    { id: "rsi", label: "RSI", kind: "pane" as const },
    { id: "macd", label: "MACD", kind: "pane" as const },
    { id: "atr", label: "ATR", kind: "pane" as const },
    { id: "stochastic", label: "Stoch", kind: "pane" as const },
    { id: "adx", label: "ADX", kind: "pane" as const },
    { id: "obv", label: "OBV", kind: "pane" as const },
    { id: "williams_r", label: "Williams %R", kind: "pane" as const },
  ];

  const toggleIndicator = (id: string) => {
    setIndicators((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const toggleCompare = (id: string) => {
    setCompareSymbols((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 8) return prev;
      return [...prev, id];
    });
  };

  const filteredInstruments = useMemo(
    () =>
      instruments.filter(
        (inst) => assetClass === "all" || inst.asset_class?.toLowerCase() === assetClass
      ),
    [instruments, assetClass]
  );

  // Compare overlay is cross-asset by nature: fall back to the full catalog when
  // the active class filter matches nothing.
  const compareCandidates = filteredInstruments.length > 0 ? filteredInstruments : instruments;

  // Load instruments on mount
  useEffect(() => {
    (async () => {
      try {
        setLoading(true);
        const res = await api.listInstruments();
        setInstruments(res.instruments);
        const first =
          res.instruments.find((i) => assetClass === "all" || i.asset_class?.toLowerCase() === assetClass) ??
          res.instruments[0];
        if (first) setSelectedInstrument(first.canonical_id);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load instruments");
      } finally {
        setLoading(false);
      }
    })();
  }, []);

  // Load the trader profile to personalize defaults (market class + instruments).
  useEffect(() => {
    (async () => {
      try {
        const res = await api.getTraderProfile();
        // Do NOT default the market-class filter from the profile: the instrument
        // catalog may not cover that class (e.g. a "forex" default against a
        // crypto-only catalog), which would hide every instrument on the page.
        // Default selected instrument to the user's first followed instrument
        // that exists in the catalog.
        const firstFollowed = res.instruments.find((sym) =>
          instruments.some((inst) => inst.symbol === sym || inst.canonical_id === sym)
        );
        if (firstFollowed) {
          const inst = instruments.find((i) => i.symbol === firstFollowed || i.canonical_id === firstFollowed);
          if (inst) setSelectedInstrument(inst.canonical_id);
        }
      } catch {
        // Profile is optional; defaults remain "all".
      }
    })();
  }, [instruments]);

  // Load real predictions (ledger-backed) for signal context
  useEffect(() => {
    (async () => {
      try {
        const res = await api.getPredictions(100);
        setPredictions(res.predictions || []);
      } catch {
        // No fake fallback
      }
    })();
  }, []);

  // Connect to market WebSocket on mount
  useEffect(() => {
    wsService.connectMarket();
    setWsConnected(wsService.isMarketConnected());
    const unsubscribe = wsService.onMarketConnectionChange((connected) => setWsConnected(connected));
    const unsubscribeMessages = wsService.onMarketMessage((data: any) => {
      if (data.type === "ticker" && data.instrument_id) {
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
    if (wsConnected && selectedInstrument) {
      wsService.subscribeMarket(selectedInstrument, "ticker");
    }
  }, [selectedInstrument, wsConnected]);

  // Fetch candles for selected instrument
  const fetchCandles = useCallback(async () => {
    if (!selectedInstrument) return;
    try {
      setLoading(true);
      const now = new Date();
      const start = new Date(now.getTime() - 7 * 24 * 60 * 60 * 1000).toISOString();
      const res = await api.getMarketCandles(selectedInstrument, timeframe, start, now.toISOString(), 300);
      setCandles(res.candles);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load candles");
    } finally {
      setLoading(false);
    }
  }, [selectedInstrument, timeframe]);

  useEffect(() => { void fetchCandles(); }, [fetchCandles]);

  // Build the multi-symbol compare overlay (normalized % change, anchored at 0).
  useEffect(() => {
    if (compareSymbols.length === 0) {
      setCompareSeries([]);
      return;
    }
    let cancelled = false;
    (async () => {
      setCompareLoading(true);
      const now = new Date();
      const start = new Date(now.getTime() - 7 * 24 * 60 * 60 * 1000).toISOString();
      const built = await Promise.all(
        compareSymbols.map(async (id, idx): Promise<CompareSeries | null> => {
          try {
            const res = await api.getMarketCandles(id, timeframe, start, now.toISOString(), 300);
            const raw = res.candles
              .map((c) => ({
                time: Math.floor(new Date(c.open_time).getTime() / 1000),
                close: parseFloat(c.close),
              }))
              .filter((d) => Number.isFinite(d.time) && Number.isFinite(d.close));
            const normalized = normalizePercent(raw.map((d) => d.close));
            const inst = instruments.find((i) => i.canonical_id === id);
            return {
              label: inst?.symbol || id,
              color: COMPARE_PALETTE[idx % COMPARE_PALETTE.length],
              data: raw
                .map((d, i) => ({ time: d.time, value: normalized[i] }))
                .filter((d) => Number.isFinite(d.value)),
            };
          } catch {
            return null;
          }
        })
      );
      if (!cancelled) {
        setCompareSeries(built.filter((s): s is CompareSeries => s !== null));
        setCompareLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [compareSymbols, timeframe, instruments]);

  // Fetch data quality for selected instrument
  const fetchQuality = useCallback(async () => {
    if (!selectedInstrument) return;
    try {
      await api.getDataQuality(selectedInstrument, timeframe);
    } catch {
      // No fake fallback
    }
  }, [selectedInstrument, timeframe]);

  useEffect(() => { void fetchQuality(); }, [fetchQuality]);

  const handleInstrumentSelect = (e: React.ChangeEvent<HTMLSelectElement>) => {
    const id = e.target.value;
    if (id) {
      setSelectedInstrument(id);
      setError(null);
    }
  };

  const selectedInst = instruments.find((i) => i.canonical_id === selectedInstrument);

  const availableTimeframes = useMemo(() => {
    const key = providerKeyFor(selectedInst);
    return TIMEFRAMES_BY_PROVIDER[key] ?? [...SUPPORTED_TIMEFRAMES];
  }, [selectedInst]);

  // Switching from a crypto 6h chart to a daily equity must not keep an
  // interval the new provider cannot serve.
  useEffect(() => {
    if (!availableTimeframes.includes(timeframe)) {
      setTimeframe(availableTimeframes.includes("1d") ? "1d" : availableTimeframes[0]);
    }
  }, [availableTimeframes, timeframe]);

  const latestPredictionForInstrument = useMemo(() => {
    if (!selectedInst || predictions.length === 0) return null;
    const sym = selectedInst.symbol.toUpperCase();
    return (
      predictions.find(
        (p) => p.instrument.toUpperCase() === sym || p.instrument.toUpperCase() === selectedInst.canonical_id.toUpperCase()
      ) || null
    );
  }, [predictions, selectedInst]);

  const currentPrice = useMemo(() => {
    if (!candles || candles.length === 0) return null;
    return parseFloat(candles[candles.length - 1].close);
  }, [candles]);

  if (loading && !instruments.length) {
    return (
      <div className="space-y-6">
        <PageHeader eyebrow="Markets" title="Market Observatory" description="Interactive trading workspace. Real market data (no simulated prices)." />
        <div className="flex h-[400px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
          <div className="h-6 w-6 rounded-full bg-white/[0.03] animate-pulse" />
        </div>
      </div>
    );
  }

  if (error && !instruments.length) {
    return (
      <div className="space-y-6">
        <PageHeader eyebrow="Markets" title="Market Observatory" description="Interactive trading workspace. Real market data (no simulated prices)." />
        <Panel className="p-6">
          <PanelHeader><h3 className="text-base font-semibold text-foreground">Error</h3></PanelHeader>
          <div className="flex items-start gap-3 p-3 rounded-xl border border-red-500/20 bg-red-500/[0.04]">
            <Shield size={14} className="mt-0.5 text-red-300 shrink-0" />
            <div className="text-sm text-red-200">{error}</div>
          </div>
        </Panel>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Markets"
        title="Market Observatory"
        description="Interactive trading workspace. Drag to pan, scroll to zoom, crosshair to inspect candles. Real market data only."
        actions={
          <div className="flex items-center gap-2">
            <span className={cn(
              "inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium",
              wsConnected ? "border-emerald-500/20 bg-emerald-500/[0.06] text-emerald-300" : "border-red-500/20 bg-red-500/[0.06] text-red-300"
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
            <select
              value={assetClass}
              onChange={(e) => {
                setAssetClass(e.target.value);
                setSelectedInstrument(null);
              }}
              className="ml-2 h-9 rounded-xl border border-white/[0.08] bg-[#0f1623] px-2 py-1.5 text-xs text-foreground outline-none transition focus:border-electric-blue/40"
            >
              {MARKET_CLASSES.map((mc) => (
                <option key={mc.id} value={mc.id}>
                  {mc.label}
                </option>
              ))}
            </select>
          </div>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <Panel className="lg:col-span-8 p-0">
          <PanelHeader>
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <CandleIcon size={16} className="text-electric-blue" />
                <h3 className="text-base font-semibold text-foreground">Price Chart</h3>
                <span className="text-xs text-muted-foreground">interactive: pan · zoom · crosshair</span>
              </div>
              <div className="flex items-center gap-2">
                <select
                  value={timeframe}
                  onChange={(e) => setTimeframe(e.target.value)}
                  className="flex h-9 w-32 rounded-xl border border-white/[0.08] bg-[#0f1623] px-2 py-1.5 text-xs text-foreground outline-none transition focus:border-electric-blue/40"
                >
                  {availableTimeframes.map((tf) => (<option key={tf} value={tf}>{tf}</option>))}
                </select>
                <Badge variant={selectedInst?.status === "ACTIVE" ? "success" : "default"}>{selectedInst?.status || "unknown"}</Badge>
              </div>
            </div>
            <p className="mt-1 text-sm text-muted-foreground">
              {selectedInst?.symbol || "Select instrument"} · {selectedInst?.exchange || "—"} · real OHLCV candles
            </p>
          </PanelHeader>

          {selectedInstrument ? (
            <div className="p-6">
              <MarketOverview instrumentId={selectedInstrument} />
              <InteractiveChart
                candles={candles}
                symbol={selectedInst?.symbol || ""}
                indicators={indicators}
                onToggleIndicator={toggleIndicator}
                INDICATORS={INDICATORS}
              />
              {error && <div className="mt-3 text-xs text-red-300">{error}</div>}
            </div>
          ) : (
            <div className="p-6 flex h-[500px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
              <div className="flex flex-col items-center gap-3">
                <CandleIcon size={32} className="text-muted-foreground/40" />
                <p className="text-sm text-muted-foreground">Select an instrument to view its chart.</p>
              </div>
            </div>
          )}
        </Panel>

        <Panel className="lg:col-span-4 p-0">
          <div className="space-y-6 p-6">
            <SignalPanel prediction={latestPredictionForInstrument} symbol={selectedInst?.symbol || null} />
            <TradePanel symbol={selectedInst?.symbol || ""} currentPrice={currentPrice} />

            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold uppercase tracking-[0.14em] text-muted-foreground">Instrument Discovery</h3>
                <Badge>{filteredInstruments.length}</Badge>
              </div>
              <div className="relative">
                <Search size={15} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" />
                <select
                  value={selectedInstrument || ""}
                  onChange={handleInstrumentSelect}
                  className="flex h-10 w-full rounded-xl border border-white/[0.08] bg-[#0f1623] pl-9 pr-3 text-sm text-foreground outline-none transition focus:border-electric-blue/40"
                >
                  <option value="">Select instrument...</option>
                  {filteredInstruments.slice(0, 80).map((inst) => (
                    <option key={inst.canonical_id} value={inst.canonical_id}>
                      {inst.symbol} · {inst.asset_class} · {inst.exchange}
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

            <WatchlistPanel />
            <DataQualityPanel instrumentId={selectedInstrument || ""} />
          </div>
        </Panel>
      </div>

      <Panel className="p-0">
        <PanelHeader>
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <TrendingUp size={16} className="text-electric-blue" />
              <h3 className="text-base font-semibold text-foreground">Compare overlay</h3>
              <span className="text-xs text-muted-foreground">normalized % change · up to 8 symbols</span>
            </div>
            {compareLoading && <Badge>loading…</Badge>}
          </div>
        </PanelHeader>
        <div className="space-y-4 p-6">
          <div className="flex flex-wrap gap-2">
            {compareCandidates.slice(0, 24).map((inst) => {
              const idx = compareSymbols.indexOf(inst.canonical_id);
              const active = idx >= 0;
              return (
                <button
                  key={inst.canonical_id}
                  onClick={() => toggleCompare(inst.canonical_id)}
                  className={`rounded-lg border px-2 py-1 text-xs ${
                    active
                      ? "bg-white/[0.12] text-foreground"
                      : "border-white/[0.06] bg-white/[0.02] text-slate-300 hover:bg-white/[0.05]"
                  }`}
                  style={active ? { borderColor: COMPARE_PALETTE[idx % COMPARE_PALETTE.length] } : undefined}
                >
                  {inst.symbol}
                </button>
              );
            })}
          </div>
          {compareSeries.length > 0 ? (
            <>
              <CompareChart series={compareSeries} height={300} />
              <div className="flex flex-wrap gap-3 text-xs text-slate-300">
                {compareSeries.map((s) => (
                  <span key={s.label} className="inline-flex items-center gap-1.5">
                    <span className="h-2 w-2 rounded-full" style={{ background: s.color }} />
                    {s.label}
                  </span>
                ))}
              </div>
            </>
          ) : (
            <div className="flex h-[220px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
              <p className="text-sm text-muted-foreground">Select 2+ symbols to compare their normalized performance.</p>
            </div>
          )}
        </div>
      </Panel>
    </div>
  );
}

function cn(...classes: (string | boolean | undefined | null)[]): string {
  return classes.filter(Boolean).join(" ");
}

function SignalPanel({ prediction, symbol }: { prediction: Prediction | null; symbol: string | null }) {
  const direction = prediction?.direction;
  const label = direction === 1 ? "BUY / BULLISH" : direction === -1 ? "SELL / BEARISH" : direction === 0 ? "WAIT / NEUTRAL" : "NO SIGNAL";
  const color = direction === 1 ? "text-emerald-300" : direction === -1 ? "text-red-300" : "text-slate-200";
  const Icon = direction === 1 ? TrendingUp : direction === -1 ? TrendingDown : Minus;
  const conf = prediction?.predicted_confidence ?? prediction?.predicted_probability;

  return (
    <div className="space-y-3 rounded-xl border border-white/[0.08] bg-white/[0.02] p-4">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold uppercase tracking-[0.14em] text-muted-foreground">Pre-Trade Signal (Real)</h3>
        <Badge variant={direction === 1 ? "success" : direction === -1 ? "destructive" : "outline"}>
          {prediction ? "Ledger-backed" : "No data"}
        </Badge>
      </div>
      <div className="flex items-center gap-2">
        <Icon size={18} className={color} />
        <div className={`text-lg font-semibold ${color}`}>{label}</div>
      </div>
      <div className="text-xs text-muted-foreground">{symbol ? `Instrument: ${symbol}` : "Select an instrument"}</div>
      {prediction ? (
        <div className="space-y-1 text-xs text-slate-300">
          <div>Confidence: <span className="mono">{conf != null ? `${(conf * 100).toFixed(1)}%` : "—"}</span> <span className="text-muted-foreground">(model output, not a guarantee)</span></div>
          <div>Horizon: <span className="mono">{prediction.horizon_bars}</span> bar(s)</div>
          <div>Model: <span className="text-muted-foreground">{prediction.model_family} / {prediction.model_id}</span></div>
          <div>Time: <span className="text-muted-foreground">{new Date(prediction.decision_timestamp).toLocaleString()}</span></div>
          <div>Status: <span className="text-muted-foreground">{prediction.status}</span></div>
        </div>
      ) : (
        <div className="text-xs text-muted-foreground">
          No real prediction recorded for this instrument yet. Use AI Intelligence → “Run analysis cycle” to generate a real prediction. (No simulated signals.)
        </div>
      )}
      <div className="rounded-lg border border-amber-500/20 bg-amber-500/[0.05] px-2 py-1.5 text-[11px] text-amber-200/90">
        Decision support only. Not financial advice. Verify entry/risk before any trade.
      </div>
    </div>
  );
}
