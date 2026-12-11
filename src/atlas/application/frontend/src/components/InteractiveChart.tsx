// ATLAS interactive trading chart (real data only).
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  createChart,
  CandlestickSeries,
  HistogramSeries,
  LineSeries,
  ColorType,
  CrosshairMode,
} from "lightweight-charts";
import type { IChartApi, ISeriesApi, UTCTimestamp } from "lightweight-charts";
import { sma, ema, rsi, macd, bollingerBands } from "../lib/indicators";

type CandleLike = { open_time: string; open: string; high: string; low: string; close: string; volume: string };

type IndicatorSpec = { id: string; label: string; kind: "overlay" | "pane" };

export interface InteractiveChartProps {
  candles: CandleLike[];
  symbol: string;
  indicators: string[];
  onToggleIndicator: (id: string) => void;
  INDICATORS: IndicatorSpec[];
}

export function InteractiveChart({ candles, symbol, indicators, onToggleIndicator, INDICATORS }: InteractiveChartProps) {
  const mainRef = useRef<HTMLDivElement | null>(null);
  const rsiRef = useRef<HTMLDivElement | null>(null);
  const macdRef = useRef<HTMLDivElement | null>(null);
  const mainChartRef = useRef<IChartApi | null>(null);
  const rsiChartRef = useRef<IChartApi | null>(null);
  const macdChartRef = useRef<IChartApi | null>(null);
  const candleRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volumeRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const overlaysRef = useRef<{ id: string; series: ISeriesApi<"Line"> }[]>([]);
  const [legend, setLegend] = useState<{ t?: string; o?: number; h?: number; l?: number; c?: number; v?: number } | null>(null);

  const sorted = useMemo(() => {
    return candles
      .map((c) => ({
        time: Math.floor(new Date(c.open_time).getTime() / 1000) as UTCTimestamp,
        open: parseFloat(c.open),
        high: parseFloat(c.high),
        low: parseFloat(c.low),
        close: parseFloat(c.close),
        volume: parseFloat(c.volume),
      }))
      .filter((c) => [c.open, c.high, c.low, c.close, c.volume].every((v) => !Number.isNaN(v)))
      .sort((a, b) => (a.time as number) - (b.time as number));
  }, [candles]);

  const closes = useMemo(() => sorted.map((c) => c.close), [sorted]);
  const sma20 = useMemo(() => sma(closes, 20), [closes]);
  const ema50 = useMemo(() => ema(closes, 50), [closes]);
  const bb = useMemo(() => bollingerBands(closes, 20, 2), [closes]);
  const rsi14 = useMemo(() => rsi(closes, 14), [closes]);
  const md = useMemo(() => macd(closes), [closes]);

  const buildOverlay = useCallback((id: string): { time: UTCTimestamp; value: number }[] => {
    const arr =
      id === "sma20" ? sma20 :
      id === "ema50" ? ema50 :
      id === "bb20.upper" ? bb.upper :
      id === "bb20.middle" ? bb.middle :
      id === "bb20.lower" ? bb.lower :
      [];
    return sorted.map((c, i) => ({ time: c.time, value: arr[i] ?? NaN })).filter((d) => !Number.isNaN(d.value));
  }, [sorted, sma20, ema50, bb]);

  // Main chart
  useEffect(() => {
    if (!mainRef.current) return;
    const el = mainRef.current;
    const chart = createChart(el, {
      autoSize: true,
      height: 360,
      layout: { background: { type: ColorType.Solid, color: "transparent" }, textColor: "#94a3b8" },
      grid: { vertLines: { color: "rgba(255,255,255,0.04)" }, horzLines: { color: "rgba(255,255,255,0.04)" } },
      rightPriceScale: { borderColor: "rgba(255,255,255,0.08)" },
      timeScale: { borderColor: "rgba(255,255,255,0.08)", timeVisible: true, secondsVisible: false },
      crosshair: { mode: CrosshairMode.Normal },
      handleScroll: { mouseWheel: true, pressedMouseMove: true },
      handleScale: { mouseWheel: true, pinch: true, axisPressedMouseMove: true },
    });
    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#10b981", downColor: "#ef4444", borderUpColor: "#10b981", borderDownColor: "#ef4444", wickUpColor: "#10b981", wickDownColor: "#ef4444",
    });
    const volumeSeries = chart.addSeries(HistogramSeries, { priceFormat: { type: "volume" }, priceScaleId: "" });
    volumeSeries.priceScale().applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } });

    chart.subscribeCrosshairMove((param) => {
      if (!param.time || !param.seriesData) { setLegend(null); return; }
      const c = param.seriesData.get(candleSeries) as any;
      if (!c) { setLegend(null); return; }
      const t = param.time as any;
      setLegend({ t: typeof t === "string" ? t : new Date((t as number) * 1000).toLocaleString(), o: c.open, h: c.high, l: c.low, c: c.close });
    });

    mainChartRef.current = chart;
    candleRef.current = candleSeries;
    volumeRef.current = volumeSeries;

    const ro = new ResizeObserver(() => chart.applyOptions({ width: el.clientWidth }));
    ro.observe(el);
    return () => { ro.disconnect(); chart.remove(); mainChartRef.current = null; candleRef.current = null; volumeRef.current = null; };
  }, []);

  useEffect(() => {
    const chart = mainChartRef.current;
    const candleSeries = candleRef.current;
    const volumeSeries = volumeRef.current;
    if (!chart || !candleSeries || !volumeSeries) return;
    const candleData = sorted.map((c) => ({ time: c.time, open: c.open, high: c.high, low: c.low, close: c.close }));
    const volumeData = sorted.map((c) => ({ time: c.time, value: c.volume, color: c.close >= c.open ? "rgba(16,185,129,0.35)" : "rgba(239,68,68,0.35)" }));
    candleSeries.setData(candleData);
    volumeSeries.setData(volumeData);
    chart.timeScale().fitContent();

    // overlays
    overlaysRef.current.forEach((o) => o.series.setData([]));
    overlaysRef.current = [];
    for (const id of indicators) {
      if (id === "rsi14" || id === "macd") continue; // pane indicators
      const ids = id === "bb20" ? ["bb20.upper", "bb20.middle", "bb20.lower"] : [id];
      const colors: Record<string, string> = { sma20: "#3b82f6", ema50: "#a855f7", "bb20.upper": "#94a3b8", "bb20.middle": "#6366f1", "bb20.lower": "#94a3b8" };
      for (const sub of ids) {
        const series = chart.addSeries(LineSeries, { color: colors[sub] || "#94a3b8", lineWidth: 1 });
        series.setData(buildOverlay(sub));
        overlaysRef.current.push({ id: sub, series });
      }
    }
  }, [sorted, indicators, buildOverlay]);

  // RSI pane
  useEffect(() => {
    if (!rsiRef.current || !indicators.includes("rsi14")) return;
    const el = rsiRef.current;
    const chart = createChart(el, {
      autoSize: true, height: 120,
      layout: { background: { type: ColorType.Solid, color: "transparent" }, textColor: "#94a3b8", fontSize: 11 },
      grid: { vertLines: { color: "rgba(255,255,255,0.04)" }, horzLines: { color: "rgba(255,255,255,0.04)" } },
      rightPriceScale: { borderColor: "rgba(255,255,255,0.08)" },
      timeScale: { borderColor: "rgba(255,255,255,0.08)", visible: false },
      crosshair: { mode: CrosshairMode.Normal },
      handleScroll: { pressedMouseMove: false, mouseWheel: false }, handleScale: { mouseWheel: false, axisPressedMouseMove: false, pinch: false },
    });
    const series = chart.addSeries(HistogramSeries, { color: "#3b82f6" });
    series.setData(rsi14.map((v, i) => ({ time: sorted[i].time, value: v })));
    chart.timeScale().fitContent();
    rsiChartRef.current = chart;
    return () => { chart.remove(); rsiChartRef.current = null; };
  }, [sorted, rsi14, indicators]);

  // MACD pane
  useEffect(() => {
    if (!macdRef.current || !indicators.includes("macd")) return;
    const el = macdRef.current;
    const chart = createChart(el, {
      autoSize: true, height: 120,
      layout: { background: { type: ColorType.Solid, color: "transparent" }, textColor: "#94a3b8", fontSize: 11 },
      grid: { vertLines: { color: "rgba(255,255,255,0.04)" }, horzLines: { color: "rgba(255,255,255,0.04)" } },
      rightPriceScale: { borderColor: "rgba(255,255,255,0.08)" },
      timeScale: { borderColor: "rgba(255,255,255,0.08)", visible: false },
      crosshair: { mode: CrosshairMode.Normal },
      handleScroll: { pressedMouseMove: false, mouseWheel: false }, handleScale: { mouseWheel: false, axisPressedMouseMove: false, pinch: false },
    });
    const hist = chart.addSeries(HistogramSeries, { priceScaleId: "" });
    const macdLine = chart.addSeries(LineSeries, { color: "#3b82f6", lineWidth: 1 });
    const sigLine = chart.addSeries(LineSeries, { color: "#ef4444", lineWidth: 1 });
    const hData = sorted.map((c, i) => ({ time: c.time, value: md.histogram[i] ?? NaN, color: (md.histogram[i] ?? 0) >= 0 ? "rgba(59,130,246,0.5)" : "rgba(239,68,68,0.5)" }));
    hist.setData(hData.filter((d) => !Number.isNaN(d.value)));
    macdLine.setData(md.macdLine.map((v, i) => ({ time: sorted[i].time, value: v })).filter((d) => !Number.isNaN(d.value)));
    sigLine.setData(md.signalLine.map((v, i) => ({ time: sorted[i].time, value: v })).filter((d) => !Number.isNaN(d.value)));
    chart.timeScale().fitContent();
    macdChartRef.current = chart;
    return () => { chart.remove(); macdChartRef.current = null; };
  }, [sorted, md, indicators]);

  if (sorted.length === 0) {
    return (
      <div className="mt-4 flex h-[360px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
        <p className="text-sm text-muted-foreground">No chart data available for this instrument/timeframe.</p>
      </div>
    );
  }

  const last = sorted[sorted.length - 1];
  return (
    <>
      <div className="mt-4 space-y-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-foreground">{symbol}</span>
          {INDICATORS.map((ind) => {
            const active = indicators.includes(ind.id);
            return (
              <button
                key={ind.id}
                onClick={() => onToggleIndicator(ind.id)}
                className={`rounded-lg border px-2 py-1 text-xs ${active ? "bg-primary text-primary-foreground border-primary" : "bg-white/[0.02] border-white/[0.06] text-slate-300 hover:bg-white/[0.05]"}`}
              >
                {ind.label}
              </button>
            );
          })}
        </div>
        <div className="flex items-center gap-x-3 gap-y-1 text-xs text-slate-300 mb-1">
          {legend ? (
            <>
              <span className="text-muted-foreground">{legend.t}</span>
              <span>O <span className="mono">{legend.o?.toFixed(4)}</span></span>
              <span>H <span className="mono">{legend.h?.toFixed(4)}</span></span>
              <span>L <span className="mono">{legend.l?.toFixed(4)}</span></span>
              <span>C <span className="mono">{legend.c?.toFixed(4)}</span></span>
            </>
          ) : (
            <>
              <span className="text-muted-foreground">Latest</span>
              <span>C <span className="mono">{last.close.toFixed(4)}</span></span>
            </>
          )}
        </div>
        <div ref={mainRef} className="w-full rounded-xl border border-white/[0.06] bg-[#0b1220]" style={{ height: 360 }} />
        {indicators.includes("rsi14") && (
          <>
            <div className="text-[10px] text-muted-foreground mb-1">RSI 14</div>
            <div ref={rsiRef} className="w-full rounded-xl border border-white/[0.06] bg-[#0b1220]" style={{ height: 120 }} />
          </>
        )}
        {indicators.includes("macd") && (
          <>
            <div className="text-[10px] text-muted-foreground mb-1">MACD</div>
            <div ref={macdRef} className="w-full rounded-xl border border-white/[0.06] bg-[#0b1220]" style={{ height: 120 }} />
          </>
        )}
        <div className="mt-1 flex justify-between text-[10px] text-muted-foreground">
          <span>{new Date(sorted[0].time * 1000).toLocaleString()}</span>
          <span>{new Date(last.time * 1000).toLocaleString()}</span>
        </div>
      </div>
    </>
  );
}
