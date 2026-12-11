// ATLAS Application - Market Observatory Page (M4.6+)
// Real market data from Coinbase public provider via backend API
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createChart, CandlestickSeries, HistogramSeries, ColorType, CrosshairMode } from "lightweight-charts";
import type { IChartApi, ISeriesApi, UTCTimestamp } from "lightweight-charts";
import { PageHeader, Panel, PanelHeader, Badge } from "../components/ui";
import { Search, CandlestickChart as CandleIcon, Clock, Shield, TrendingUp, TrendingDown, Minus } from "lucide-react";
import { api } from "../services/api";
import { wsService } from "../services/websocket";
import type { InstrumentSummary, MarketCandle, MarketDataQuality } from "../types";
import { MarketOverview } from "../components/market/MarketOverview";
import { WatchlistPanel, DataQualityPanel } from "../components/market/WatchlistPanel";

const SUPPORTED_TIMEFRAMES = ["1m", "5m", "15m", "1h", "6h", "1d"] as const;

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
  const [, setTicker] = useState<Record<string, any>>({});
  const [wsConnected, setWsConnected] = useState(false);
  const [lastUpdate, setLastUpdate] = useState<string | null>(null);
  const [, setQuality] = useState<MarketDataQuality | null>(null);
  const [predictions, setPredictions] = useState<Prediction[]>([]);

  // Load instruments on mount
  useEffect(() => {
    (async () => {
      try {
        setLoading(true);
        const res = await api.listInstruments();
        setInstruments(res.instruments);
        const btc = res.instruments.find((i) => i.symbol === "BTC/USD");
        const first = btc || res.instruments[0];
        if (first) setSelectedInstrument(first.canonical_id);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load instruments");
      } finally {
        setLoading(false);
      }
    })();
  }, []);

  // Load real predictions (ledger-backed) for signal context
  useEffect(() => {
    (async () => {
      try {
        const res = await api.getPredictions(100);
        setPredictions((res.predictions || []) as Prediction[]);
      } catch {
        // No fake fallback
      }
    })();
  }, [selectedInstrument]);

  // Connect to market WebSocket on mount
  useEffect(() => {
    wsService.connectMarket();
    setWsConnected(wsService.isMarketConnected());
    const unsubscribe = wsService.onMarketConnectionChange((connected) => setWsConnected(connected));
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

  // Fetch data quality for selected instrument
  const fetchQuality = useCallback(async () => {
    if (!selectedInstrument) return;
    try {
      const res = await api.getDataQuality(selectedInstrument, timeframe);
      setQuality(res);
    } catch {
      setQuality(null);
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

  const latestPredictionForInstrument = useMemo(() => {
    if (!selectedInst) return null;
    // Match by symbol or instrument id; predictions are real ledger records
    const sym = selectedInst.symbol.toUpperCase();
    return predictions.find((p) => p.instrument.toUpperCase() === sym || p.instrument.toUpperCase() === selectedInst.canonical_id.toUpperCase()) || null;
  }, [predictions, selectedInst]);

  if (loading && !instruments.length) {
    return (
      <div className="space-y-6">
        <PageHeader eyebrow="Markets" title="Market Observatory" description="Real-time market intelligence and pre-trade analysis workspace." />
        <div className="flex h-[400px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
          <div className="h-6 w-6 rounded-full bg-white/[0.03] animate-pulse" />
        </div>
      </div>
    );
  }

  if (error && !instruments.length) {
    return (
      <div className="space-y-6">
        <PageHeader eyebrow="Markets" title="Market Observatory" description="Real-time market intelligence and pre-trade analysis workspace." />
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
        description="Interactive trading workspace. Real market data (no simulated prices). Use charts + real predictions before any trade decision."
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
                <span className="text-xs text-muted-foreground">(interactive: drag to pan, scroll to zoom, crosshair to inspect candles)</span>
              </div>
              <div className="flex items-center gap-2">
                <select
                  value={timeframe}
                  onChange={(e) => setTimeframe(e.target.value)}
                  className="flex h-9 w-32 rounded-xl border border-white/[0.08] bg-[#0f1623] px-2 py-1.5 text-xs text-foreground outline-none transition focus:border-electric-blue/40"
                >
                  {SUPPORTED_TIMEFRAMES.map((tf) => (<option key={tf} value={tf}>{tf}</option>))}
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
              <InteractiveCandleChart candles={candles} symbol={selectedInst?.symbol || ""} />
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
                      {inst.symbol} ({inst.provider_ids?.coinbase || inst.canonical_id})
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
        <Badge variant={direction === 1 ? "success" : direction === -1 ? "danger" : "outline"}>{prediction ? "Ledger-backed" : "No data"}</Badge>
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

function InteractiveCandleChart({ candles, symbol }: { candles: MarketCandle[]; symbol: string }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volumeSeriesRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const [legend, setLegend] = useState<{ time?: string; open?: number; high?: number; low?: number; close?: number; volume?: number } | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const el = containerRef.current;
    const chart = createChart(el, {
      autoSize: true,
      height: 420,
      layout: {
        background: { type: ColorType.Solid, color: "transparent" },
        textColor: "#94a3b8",
      },
      grid: {
        vertLines: { color: "rgba(255,255,255,0.04)" },
        horzLines: { color: "rgba(255,255,255,0.04)" },
      },
      rightPriceScale: { borderColor: "rgba(255,255,255,0.08)" },
      timeScale: { borderColor: "rgba(255,255,255,0.08)", timeVisible: true, secondsVisible: false },
      crosshair: { mode: CrosshairMode.Normal },
      handleScroll: { mouseWheel: true, pressedMouseMove: true },
      handleScale: { mouseWheel: true, pinch: true, axisPressedMouseMove: true },
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#10b981",
      downColor: "#ef4444",
      borderUpColor: "#10b981",
      borderDownColor: "#ef4444",
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    });
    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: "volume" },
      priceScaleId: "",
    });
    volumeSeries.priceScale().applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } });

    chart.subscribeCrosshairMove((param) => {
      if (!param.time || !param.seriesData) {
        setLegend(null);
        return;
      }
      const c = param.seriesData.get(candleSeries) as any;
      const v = param.seriesData.get(volumeSeries) as any;
      if (!c) { setLegend(null); return; }
      const t = param.time as any;
      const timeLabel = typeof t === "string" ? t : new Date((t as number) * 1000).toLocaleString();
      setLegend({ time: timeLabel, open: c.open, high: c.high, low: c.low, close: c.close, volume: v?.value });
    });

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    volumeSeriesRef.current = volumeSeries;

    const ro = new ResizeObserver(() => {
      chart.applyOptions({ width: el.clientWidth });
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
      candleSeriesRef.current = null;
      volumeSeriesRef.current = null;
    };
  }, []);

  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    const volumeSeries = volumeSeriesRef.current;
    const chart = chartRef.current;
    if (!candleSeries || !volumeSeries || !chart) return;

    const sorted = [...candles].sort((a, b) => new Date(a.open_time).getTime() - new Date(b.open_time).getTime());
    const seen = new Set<number>();
    const candleData: any[] = [];
    const volumeData: any[] = [];
    for (const c of sorted) {
      const t = Math.floor(new Date(c.open_time).getTime() / 1000) as UTCTimestamp;
      if (seen.has(t as number)) continue;
      seen.add(t as number);
      const open = parseFloat(c.open);
      const high = parseFloat(c.high);
      const low = parseFloat(c.low);
      const close = parseFloat(c.close);
      const volume = parseFloat(c.volume);
      if ([open, high, low, close, volume].some((n) => Number.isNaN(n))) continue;
      candleData.push({ time: t, open, high, low, close });
      volumeData.push({ time: t, value: volume, color: close >= open ? "rgba(16,185,129,0.35)" : "rgba(239,68,68,0.35)" });
    }
    candleSeries.setData(candleData);
    volumeSeries.setData(volumeData);
    chart.timeScale().fitContent();
  }, [candles]);

  if (!candles || candles.length === 0) {
    return (
      <div className="mt-4 flex h-[420px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
        <p className="text-sm text-muted-foreground">No chart data available for this instrument/timeframe.</p>
      </div>
    );
  }

  const last = candles[candles.length - 1];
  return (
    <div className="mt-4">
      <div className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-300">
        <span className="font-medium text-foreground">{symbol}</span>
        {legend ? (
          <>
            <span className="text-muted-foreground">{legend.time}</span>
            <span>O <span className="mono">{legend.open?.toFixed(4)}</span></span>
            <span>H <span className="mono">{legend.high?.toFixed(4)}</span></span>
            <span>L <span className="mono">{legend.low?.toFixed(4)}</span></span>
            <span>C <span className="mono">{legend.close?.toFixed(4)}</span></span>
            <span>V <span className="mono">{legend.volume?.toFixed(2)}</span></span>
          </>
        ) : last ? (
          <>
            <span className="text-muted-foreground">Latest candle</span>
            <span>O <span className="mono">{parseFloat(last.open).toFixed(4)}</span></span>
            <span>H <span className="mono">{parseFloat(last.high).toFixed(4)}</span></span>
            <span>L <span className="mono">{parseFloat(last.low).toFixed(4)}</span></span>
            <span>C <span className="mono">{parseFloat(last.close).toFixed(4)}</span></span>
            <span>V <span className="mono">{parseFloat(last.volume).toFixed(2)}</span></span>
          </>
        ) : null}
      </div>
      <div ref={containerRef} className="w-full rounded-xl border border-white/[0.06] bg-[#0b1220]" style={{ height: 420 }} />
      <div className="mt-2 flex justify-between text-[10px] text-muted-foreground">
        <span>{new Date(candles[0].open_time).toLocaleString()}</span>
        <span>{new Date(candles[candles.length - 1].open_time).toLocaleString()}</span>
      </div>
    </div>
  );
}
