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
import { sma, ema, rsi, macd, bollingerBands } from "../lib/indicators";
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
  const rsiRef = useRef<HTMLDivElement | null>(null);
  const macdRef = useRef<HTMLDivElement | null>(null);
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

  // ---- indicators ----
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

  useEffect(() => {
    const chart = mainChartRef.current;
    if (!chart || !candleRef.current) return;
    overlaysRef.current.forEach((o) => { try { chart.removeSeries(o.series); } catch { } });
    overlaysRef.current = [];
    for (const id of indicators) {
      if (id === "rsi14" || id === "macd") continue;
      const ids = id === "bb20" ? ["bb20.upper", "bb20.middle", "bb20.lower"] : [id];
      const colors: Record<string, string> = { sma20: "#3b82f6", ema50: "#a855f7", "bb20.upper": "#94a3b8", "bb20.middle": "#6366f1", "bb20.lower": "#94a3b8" };
      for (const sub of ids) {
        const series = chart.addSeries(LineSeries, { color: colors[sub] || "#94a3b8", lineWidth: 1 });
        series.setData(buildOverlay(sub));
        overlaysRef.current.push({ id: sub, series });
      }
    }
  }, [sorted, indicators, buildOverlay]);

  // ---- RSI pane ----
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
    return () => { try { chart.remove(); } catch { } };
  }, [sorted, rsi14, indicators]);

  // ---- MACD pane ----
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
    return () => { try { chart.remove(); } catch { } };
  }, [sorted, md, indicators]);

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

  if (sorted.length === 0) {
    return (
      <div className="mt-4 flex h-[360px] items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-white/[0.01]">
        <p className="text-sm text-muted-foreground">No chart data available for this instrument/timeframe.</p>
      </div>
    );
  }

  const last = sorted[sorted.length - 1];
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
          ) : (
            <>
              <span className="text-muted-foreground">Latest</span>
              <span>C <span className="mono">{last.close.toFixed(4)}</span></span>
            </>
          )}
        </div>
        <div style={chartContainerStyle}>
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
        </div>
        <div className="mt-1 flex justify-between text-[10px] text-muted-foreground">
          <span>{new Date(sorted[0].time * 1000).toLocaleString()}</span>
          <span>{new Date(last.time * 1000).toLocaleString()}</span>
        </div>
      </div>
    </>
  );
}
