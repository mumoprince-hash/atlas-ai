// ATLAS interactive trading chart (real data only) + user drawing tools.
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
import {
  sma,
  ema,
  rsi,
  macd,
  bollingerBands,
  atr,
  donchian,
  stochastic,
  adx,
  ichimoku,
  obv,
  vwap,
  williamsR,
  type IndicatorCandle,
} from "../lib/indicators";
import { api } from "../services/api";

type CandleLike = { open_time: string; open: string; high: string; low: string; close: string; volume: string };

type IndicatorSpec = { id: string; label: string; kind: "overlay" | "pane" };

type DrawingPoint = { t: number; p: number }; // unix seconds, price

type XY = { x: number; y: number };

type Drawing = {
  id: string;
  type: "trendline" | "horizontal" | "rectangle" | "fibonacci";
  points: DrawingPoint[];
  color: string;
  createdAt: string;
};

type DrawingMode = "none" | "trendline" | "horizontal" | "rectangle" | "fibonacci" | "drag" | "delete";

export interface InteractiveChartProps {
  candles: CandleLike[];
  symbol: string;
  indicators: string[];
  onToggleIndicator: (id: string) => void;
  INDICATORS: IndicatorSpec[];
}

export function InteractiveChart({ candles, symbol, indicators, onToggleIndicator, INDICATORS }: InteractiveChartProps) {
  const mainRef = useRef<HTMLDivElement | null>(null);
  const panesRef = useRef<HTMLDivElement | null>(null);
  const paneChartsRef = useRef<IChartApi[]>([]);
  const mainChartRef = useRef<IChartApi | null>(null);
  const candleRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volumeRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const overlaysRef = useRef<{ id: string; series: ISeriesApi<"Line"> }[]>([]);
  const [legend, setLegend] = useState<{ t?: string; o?: number; h?: number; l?: number; c?: number; v?: number } | null>(null);

  // ---- drawing state ----
  const [drawings, setDrawings] = useState<Drawing[]>([]);
  const [mode, setMode] = useState<DrawingMode>("drag");
  const [drawingColor, setDrawingColor] = useState<string>("#3b82f6");
  const [activeDrawing, setActiveDrawing] = useState<Drawing | null>(null);
  const [dragTarget, setDragTarget] = useState<{ drawingId: string; pointIndex: number } | null>(null);
  const dragStartRef = useRef<{ x: number; y: number } | null>(null);

  type BackendDrawing = {
    drawing_id: string;
    instrument_id: string;
    type: string;
    points: { t: number; p: number }[];
    color: string;
    created_at: string;
    updated_at: string;
  };

  const fromBackend = (d: BackendDrawing): Drawing => ({
    id: d.drawing_id,
    type: d.type as Drawing["type"],
    points: d.points,
    color: d.color,
    createdAt: d.created_at,
  });

  // Load drawings for this instrument from the backend on mount.
  useEffect(() => {
    (async () => {
      try {
        const res = await api.listDrawings(symbol);
        setDrawings((res || []).map(fromBackend));
      } catch {
        // No drawings yet or backend unavailable; start empty.
      }
    })();
  }, [symbol]);

  // Persist drawings to the backend whenever they change.
  // Only upsert drawings that already have a server-assigned ID (not client-generated
  // IDs starting with "draw_"). New drawings are created immediately in handleSvgMouseDown.
  useEffect(() => {
    (async () => {
      try {
        for (const d of drawings) {
          if (d.id.startsWith("draw_")) continue; // client-generated, will be created via POST in handleSvgMouseDown
          await api.upsertDrawing(symbol, d.id, d.type, d.points, d.color);
        }
      } catch {
        // ignore transient backend errors
      }
    })();
  }, [symbol, drawings]);



  // ---- sorted candle data ----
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

  // ---- chart setup ----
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

  // Feed candle + volume data into the series whenever the data changes.
  useEffect(() => {
    const candleSeries = candleRef.current;
    const volumeSeries = volumeRef.current;
    if (!candleSeries || !volumeSeries) return;
    if (sorted.length === 0) {
      candleSeries.setData([]);
      volumeSeries.setData([]);
      return;
    }
    candleSeries.setData(
      sorted.map((c) => ({ time: c.time, open: c.open, high: c.high, low: c.low, close: c.close }))
    );
    volumeSeries.setData(
      sorted.map((c) => ({
        time: c.time,
        value: c.volume,
        color: c.close >= c.open ? "rgba(16,185,129,0.35)" : "rgba(239,68,68,0.35)",
      }))
    );
    mainChartRef.current?.timeScale().fitContent();
  }, [sorted]);

  // ---- indicators (13-indicator registry, mirrored from backend) ----
  const indCandles: IndicatorCandle[] = useMemo(
    () => sorted.map((c) => ({ high: c.high, low: c.low, close: c.close, volume: c.volume })),
    [sorted]
  );
  const closes = useMemo(() => sorted.map((c) => c.close), [sorted]);

  const ind = useMemo(() => {
    return {
      sma: sma(closes, 20),
      ema: ema(closes, 20),
      bollinger: bollingerBands(closes, 20, 2),
      rsi: rsi(closes, 14),
      macd: macd(closes),
      atr: atr(indCandles, 14),
      donchian: donchian(indCandles, 20),
      stochastic: stochastic(indCandles, 14, 3),
      adx: adx(indCandles, 14),
      ichimoku: ichimoku(indCandles),
      obv: obv(indCandles),
      vwap: vwap(indCandles),
      williams_r: williamsR(indCandles, 14),
    };
  }, [closes, indCandles]);

  type OverlayLine = { subId: string; values: number[]; color: string };
  const overlayLines = useMemo((): Record<string, OverlayLine[]> => {
    return {
      sma: [{ subId: "sma", values: ind.sma, color: "#3b82f6" }],
      ema: [{ subId: "ema", values: ind.ema, color: "#a855f7" }],
      bollinger: [
        { subId: "bb.upper", values: ind.bollinger.upper, color: "#94a3b8" },
        { subId: "bb.middle", values: ind.bollinger.middle, color: "#6366f1" },
        { subId: "bb.lower", values: ind.bollinger.lower, color: "#94a3b8" },
      ],
      donchian: [
        { subId: "dc.upper", values: ind.donchian.upper, color: "#f59e0b" },
        { subId: "dc.middle", values: ind.donchian.middle, color: "#fbbf24" },
        { subId: "dc.lower", values: ind.donchian.lower, color: "#f59e0b" },
      ],
      ichimoku: [
        { subId: "ic.tenkan", values: ind.ichimoku.tenkan, color: "#ef4444" },
        { subId: "ic.kijun", values: ind.ichimoku.kijun, color: "#3b82f6" },
        { subId: "ic.senkou_a", values: ind.ichimoku.senkou_a, color: "#22c55e" },
        { subId: "ic.senkou_b", values: ind.ichimoku.senkou_b, color: "#a855f7" },
        { subId: "ic.chikou", values: ind.ichimoku.chikou, color: "#64748b" },
      ],
      vwap: [{ subId: "vwap", values: ind.vwap, color: "#f59e0b" }],
    };
  }, [ind]);

  const buildOverlay = useCallback(
    (values: number[]): { time: UTCTimestamp; value: number }[] =>
      sorted
        .map((c, i) => ({ time: c.time, value: values[i] ?? NaN }))
        .filter((d) => !Number.isNaN(d.value)),
    [sorted]
  );

  // Render overlay indicators on the main chart.
  useEffect(() => {
    const chart = mainChartRef.current;
    if (!chart || !candleRef.current) return;
    overlaysRef.current.forEach((o) => { try { chart.removeSeries(o.series); } catch { } });
    overlaysRef.current = [];
    const overlayIds = new Set(INDICATORS.filter((i) => i.kind === "overlay").map((i) => i.id));
    for (const id of indicators) {
      if (!overlayIds.has(id)) continue;
      const lines = overlayLines[id] || [];
      for (const line of lines) {
        const series = chart.addSeries(LineSeries, { color: line.color, lineWidth: 1 });
        series.setData(buildOverlay(line.values));
        overlaysRef.current.push({ id: line.subId, series });
      }
    }
  }, [sorted, indicators, INDICATORS, overlayLines, buildOverlay]);

  // Render a separate pane chart for each active pane indicator.
  useEffect(() => {
    const container = panesRef.current;
    if (!container) return;
    // dispose previous pane charts
    paneChartsRef.current.forEach((ch) => { try { ch.remove(); } catch { } });
    paneChartsRef.current = [];
    while (container.firstChild) container.removeChild(container.firstChild);

    const activePanes = INDICATORS.filter((i) => i.kind === "pane" && indicators.includes(i.id));
    if (activePanes.length === 0) return;

    const baseOpts = {
      autoSize: true,
      height: 110,
      layout: { background: { type: ColorType.Solid, color: "transparent" }, textColor: "#94a3b8", fontSize: 10 } as const,
      grid: { vertLines: { color: "rgba(255,255,255,0.04)" }, horzLines: { color: "rgba(255,255,255,0.04)" } },
      rightPriceScale: { borderColor: "rgba(255,255,255,0.08)" },
      timeScale: { borderColor: "rgba(255,255,255,0.08)", visible: false },
      crosshair: { mode: CrosshairMode.Normal },
      handleScroll: { pressedMouseMove: false, mouseWheel: false },
      handleScale: { mouseWheel: false, axisPressedMouseMove: false, pinch: false },
    };
    const toData = (values: number[]) =>
      sorted
        .map((c, i) => ({ time: c.time, value: values[i] ?? NaN }))
        .filter((d) => !Number.isNaN(d.value));

    for (const spec of activePanes) {
      const wrap = document.createElement("div");
      wrap.style.height = "110px";
      wrap.style.position = "relative";
      const label = document.createElement("div");
      label.textContent = spec.label;
      label.style.cssText =
        "position:absolute;top:2px;left:6px;font-size:10px;color:#94a3b8;z-index:2;pointer-events:none;font-weight:600;";
      wrap.appendChild(label);
      container.appendChild(wrap);
      const chart = createChart(wrap, baseOpts);
      paneChartsRef.current.push(chart);
      const plotLine = (values: number[], color: string, width: 1 | 2 | 3 | 4 = 1) => {
        const s = chart.addSeries(LineSeries, { color, lineWidth: width });
        s.setData(toData(values));
      };
      const plotHist = (values: number[], color: string) => {
        const s = chart.addSeries(HistogramSeries, { color });
        s.setData(toData(values));
      };
      switch (spec.id) {
        case "rsi":
          plotHist(ind.rsi, "rgba(59,130,246,0.55)");
          plotLine(ind.rsi, "#3b82f6");
          break;
        case "macd":
          plotHist(ind.macd.histogram, "rgba(148,163,184,0.5)");
          plotLine(ind.macd.macdLine, "#3b82f6");
          plotLine(ind.macd.signalLine, "#ef4444");
          break;
        case "atr":
          plotLine(ind.atr, "#f59e0b");
          break;
        case "stochastic":
          plotLine(ind.stochastic.k, "#3b82f6");
          plotLine(ind.stochastic.d, "#ef4444");
          break;
        case "adx":
          plotLine(ind.adx.adx, "#a855f7");
          plotLine(ind.adx.plus_di, "#22c55e");
          plotLine(ind.adx.minus_di, "#ef4444");
          break;
        case "obv":
          plotLine(ind.obv, "#3b82f6");
          break;
        case "williams_r":
          plotLine(ind.williams_r, "#ef4444");
          break;
      }
      chart.timeScale().fitContent();
    }
  }, [sorted, indicators, INDICATORS, ind]);

  // ---- drawing coordinate helpers ----
  const tToX = useCallback((t: number): number | null => {
    const chart = mainChartRef.current;
    if (!chart) return null;
    try { return (chart as any).timeScale().timeToCoordinate(t); } catch { return null; }
  }, []);

  const pToY = useCallback((p: number): number | null => {
    const chart = mainChartRef.current;
    if (!chart) return null;
    try { return (chart as any).priceScale("right").priceToCoordinate(p); } catch { return null; }
  }, []);

  const xToT = useCallback((x: number): number | null => {
    const chart = mainChartRef.current;
    if (!chart) return null;
    try {
      const res = (chart as any).timeScale().coordinateToTime(x);
      if (!res) return null;
      const ts = (res as any).timestamp ?? (res as any).businessDay;
      if (ts === undefined) return null;
      return Number(ts);
    } catch { return null; }
  }, []);

  const yToP = useCallback((y: number): number | null => {
    const chart = mainChartRef.current;
    if (!chart) return null;
    try { return (chart as any).priceScale("right").coordinateToPrice(y); } catch { return null; }
  }, []);

  const pointToXY = useCallback((p: DrawingPoint): XY | null => {
    const x = tToX(p.t);
    const y = pToY(p.p);
    if (x === null || y === null) return null;
    return { x, y };
  }, [tToX, pToY]);

  // ---- drawing interaction ----
  const svgRef = useRef<SVGSVGElement | null>(null);

  const svgPointFromEvent = useCallback((e: React.MouseEvent, svg: SVGSVGElement): { x: number; y: number } | null => {
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const ctm = svg.getScreenCTM();
    if (!ctm) return null;
    const svgP = pt.matrixTransform(ctm.inverse());
    return { x: svgP.x, y: svgP.y };
  }, []);

  const handleSvgMouseDown = useCallback(async (e: React.MouseEvent<SVGSVGElement>) => {
    if (mode === "drag") return;
    const svg = svgRef.current;
    if (!svg) return;
    const sp = svgPointFromEvent(e, svg);
    if (!sp) return;
    const t = xToT(sp.x);
    const p = yToP(sp.y);
    if (t === null || p === null) return;

    if (mode === "delete") {
      const toDelete = drawings.filter((d) =>
        d.points.some((pp) => Math.abs(pp.t - t) < 60 && Math.abs(pp.p - p) < 8)
      );
      for (const d of toDelete) {
        try {
          await api.deleteDrawing(d.id);
        } catch {
          // ignore backend errors
        }
      }
      setDrawings((prev) => prev.filter((d) => !toDelete.includes(d)));
      setMode("drag");
      return;
    }

    if (mode === "horizontal") {
      try {
        const res = await api.upsertDrawing(symbol, null, "horizontal", [{ t, p }], drawingColor);
        const d: Drawing = { id: res.drawing_id, type: "horizontal", points: [{ t, p }], color: drawingColor, createdAt: res.created_at };
        setDrawings((prev) => [...prev, d]);
      } catch {
        // ignore backend errors
      }
      setMode("drag");
      return;
    }

    if (!activeDrawing) {
      const id = `draw_${Date.now()}`;
      const d: Drawing = { id, type: mode as Drawing["type"], points: [{ t, p }], color: drawingColor, createdAt: new Date().toISOString() };
      setActiveDrawing(d);
    } else {
      try {
        const res = await api.upsertDrawing(symbol, null, activeDrawing.type, [...activeDrawing.points, { t, p }], activeDrawing.color);
        const newDrawing: Drawing = { id: res.drawing_id, type: activeDrawing.type, points: [...activeDrawing.points, { t, p }], color: activeDrawing.color, createdAt: res.created_at };
        setDrawings((prev) => [...prev, newDrawing]);
      } catch {
        // ignore backend errors
      }
      setActiveDrawing(null);
      setMode("drag");
    }
  }, [mode, drawingColor, activeDrawing, xToT, yToP, svgPointFromEvent]);

  const handleSvgMouseMove = useCallback((e: React.MouseEvent<SVGSVGElement>) => {
    if (mode !== "drag" || !dragTarget || !dragStartRef.current) return;
    const svg = svgRef.current;
    if (!svg) return;
    const sp = svgPointFromEvent(e, svg);
    if (!sp) return;
    const dx = sp.x - dragStartRef.current.x;
    const dy = sp.y - dragStartRef.current.y;
    const chart = mainChartRef.current;
    if (!chart) return;
    const nx = dragStartRef.current.x + dx;
    const ny = dragStartRef.current.y + dy;
    const nt = xToT(nx);
    const np = yToP(ny);
    if (nt === null || np === null) return;
    setDrawings((prev) => prev.map((d) => {
      if (d.id !== dragTarget.drawingId) return d;
      const np2 = { ...d };
      np2.points = np2.points.map((pp, i) => (i === dragTarget.pointIndex ? { t: nt, p: np } : pp));
      return np2;
    }));
  }, [mode, dragTarget, xToT, yToP, svgPointFromEvent]);

  const handleSvgMouseUp = useCallback(() => {
    setDragTarget(null);
    dragStartRef.current = null;
  }, []);

  const startDrag = useCallback((drawingId: string, pointIndex: number, e: React.MouseEvent<SVGGElement>) => {
    e.stopPropagation();
    const svg = svgRef.current;
    if (!svg) return;
    const sp = svgPointFromEvent(e, svg);
    if (!sp) return;
    const d = drawings.find((x) => x.id === drawingId);
    if (!d) return;
    const pp = d.points[pointIndex];
    const xy = pointToXY(pp);
    if (!xy) return;
    dragStartRef.current = { x: xy.x, y: xy.y };
    setDragTarget({ drawingId, pointIndex });
  }, [drawings, pointToXY, svgPointFromEvent]);

  const clearDrawings = useCallback(async () => {
    try {
      await api.clearDrawings(symbol);
    } catch {
      // ignore backend errors; local state still clears
    }
    setDrawings([]);
    setActiveDrawing(null);
    setMode("drag");
  }, [symbol]);

  // ---- render helpers ----
  const fibLevels = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1];
  const drawingPts = useMemo(() => drawings.map((d) => ({ ...d, pts: d.points.map((pp) => pointToXY(pp)).filter((xy): xy is XY => xy !== null) })), [drawings, pointToXY]);

  // NOTE: the chart container must always be mounted so the chart-creation
  // effect can attach to it. Empty data is shown as an overlay instead of
  // replacing the container (doing so previously left the chart blank).
  const last = sorted.length > 0 ? sorted[sorted.length - 1] : null;
  const chartContainerStyle: React.CSSProperties = { height: 360, position: "relative", width: "100%", borderRadius: 8, border: "1px solid rgba(255,255,255,0.06)", background: "#0b1220", overflow: "hidden" };

  return (
    <>
      <div className="mt-4 space-y-2">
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
          <div className="h-6 w-px bg-white/[0.1] self-center" />
          <div className="flex items-center gap-1 text-xs text-muted-foreground">
            <span>Draw:</span>
            {["none", "trendline", "horizontal", "rectangle", "fibonacci"].map((m) => {
              const active = mode === m;
              const label = m === "none" ? "Pan" : m.charAt(0).toUpperCase() + m.slice(1);
              return (
                <button
                  key={m}
                  onClick={() => {
                    setMode(m as DrawingMode);
                    setActiveDrawing(null);
                  }}
                  className={`rounded border border-white/[0.08] px-2 py-1 text-[10px] ${active ? "bg-white/[0.15] text-foreground border-white" : "bg-white/[0.02] text-slate-300 hover:bg-white/[0.05]"}`}
                >
                  {label}
                </button>
              );
            })}
            <div className="h-5 w-px bg-white/[0.1] self-center" />
            <label className="text-[10px] text-slate-300 flex items-center gap-1 cursor-pointer" title="Color">
              <input
                type="color"
                value={drawingColor}
                onChange={(e) => setDrawingColor(e.target.value)}
                className="h-4 w-4 cursor-pointer border-0 bg-transparent p-0"
              />
            </label>
            <button onClick={clearDrawings} className="rounded border border-red-500/30 px-2 py-1 text-[10px] text-red-300 hover:bg-red-500/[0.1]">Clear</button>
          </div>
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
          ) : last ? (
            <>
              <span className="text-muted-foreground">Latest</span>
              <span>C <span className="mono">{last.close.toFixed(4)}</span></span>
            </>
          ) : (
            <span className="text-muted-foreground">Awaiting chart data…</span>
          )}
        </div>
        <div ref={mainRef} style={chartContainerStyle}>
          <svg
            ref={svgRef}
            className={`absolute inset-0 w-full h-full ${mode === "drag" ? "pointer-events-none" : "pointer-events-auto"}`}
            onMouseDown={handleSvgMouseDown}
            onMouseMove={handleSvgMouseMove}
            onMouseUp={handleSvgMouseUp}
          >
            <defs>
              <marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="3.5" orient="auto">
                <polygon points="0,0 7,3.5 0,7" fill="#94a3b8" />
              </marker>
            </defs>
            {drawingPts.map((d, di) => {
              const { pts } = d;
              return (
                <g key={d.id} onMouseDown={(e) => startDrag(d.id, di, e as unknown as React.MouseEvent<SVGGElement>)}>
                  {d.type === "trendline" && pts.length >= 2 && (
                    <line x1={pts[0].x} y1={pts[0].y} x2={pts[1].x} y2={pts[1].y} stroke={d.color} strokeWidth={2} strokeDasharray="6,4" marker-end="url(#arr)" />
                  )}
                  {d.type === "horizontal" && pts.length >= 1 && (
                    <line x1={0} y1={pts[0].y} x2={"100%"} y2={pts[0].y} stroke={d.color} strokeWidth={1.5} />
                  )}
                  {d.type === "rectangle" && pts.length >= 2 && (
                    <rect x={Math.min(pts[0].x, pts[1].x)} y={Math.min(pts[0].y, pts[1].y)} width={Math.abs(pts[1].x - pts[0].x)} height={Math.abs(pts[1].y - pts[0].y)} fill="none" stroke={d.color} strokeWidth={1.5} />
                  )}
                  {d.type === "fibonacci" && pts.length >= 2 && (
                    <>
                      {fibLevels.map((lv, i) => {
                        const y = pts[0].y + (pts[1].y - pts[0].y) * lv;
                        return (
                          <line key={i} x1={pts[0].x} y1={y} x2={pts[1].x} y2={y} stroke={d.color} strokeWidth={1} strokeDasharray="3,3" opacity={0.7} />
                        );
                      })}
                    </>
                  )}
                  {pts.map((xy, i) => (
                    <circle key={i} cx={xy.x} cy={xy.y} r={4} fill={d.color} stroke="#ffffff" strokeWidth={1.5} style={{ cursor: "pointer" }} />
                  ))}
                </g>
              );
            })}
          </svg>
          {sorted.length === 0 && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <p className="text-sm text-muted-foreground">No chart data available for this instrument/timeframe.</p>
            </div>
          )}
        </div>
        <div ref={panesRef} className="mt-2 space-y-2" />
        {sorted.length > 0 && last && (
          <div className="mt-1 flex justify-between text-[10px] text-muted-foreground">
            <span>{new Date(sorted[0].time * 1000).toLocaleString()}</span>
            <span>{new Date(last.time * 1000).toLocaleString()}</span>
          </div>
        )}
      </div>
    </>
  );
}
