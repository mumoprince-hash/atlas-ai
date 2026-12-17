// Multi-symbol compare overlay: plots normalized %-change series on a common
// axis anchored at 0 (Task 2). Each series is percentage-normalized by the
// caller (lib/indicators.normalizePercent) so instruments with wildly
// different price scales share one chart.
import { useEffect, useRef } from "react";
import {
  createChart,
  LineSeries,
  ColorType,
  CrosshairMode,
  type IChartApi,
  type UTCTimestamp,
} from "lightweight-charts";

export type CompareDatum = { time: number; value: number };
export type CompareSeries = { label: string; color: string; data: CompareDatum[] };

export function CompareChart({
  series,
  height = 300,
}: {
  series: CompareSeries[];
  height?: number;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const chart = createChart(el, {
      autoSize: true,
      height,
      layout: { background: { type: ColorType.Solid, color: "transparent" }, textColor: "#94a3b8" },
      grid: { vertLines: { color: "rgba(255,255,255,0.04)" }, horzLines: { color: "rgba(255,255,255,0.04)" } },
      rightPriceScale: { borderColor: "rgba(255,255,255,0.08)" },
      timeScale: { borderColor: "rgba(255,255,255,0.08)", timeVisible: true, secondsVisible: false },
      crosshair: { mode: CrosshairMode.Normal },
    });
    chartRef.current = chart;

    // 0% baseline spanning the union of all series timestamps.
    const allTimes = series.flatMap((s) => s.data.map((d) => d.time));
    if (allTimes.length > 0) {
      const min = Math.min(...allTimes) as UTCTimestamp;
      const max = Math.max(...allTimes) as UTCTimestamp;
      const zero = chart.addSeries(LineSeries, {
        color: "rgba(148,163,184,0.45)",
        lineWidth: 1,
        lineStyle: 2,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      zero.setData([
        { time: min, value: 0 },
        { time: max, value: 0 },
      ]);
    }

    for (const s of series) {
      const ls = chart.addSeries(LineSeries, { color: s.color, lineWidth: 2, priceLineVisible: false });
      ls.setData(s.data.map((d) => ({ time: d.time as UTCTimestamp, value: d.value })));
    }
    chart.timeScale().fitContent();

    const ro = new ResizeObserver(() => chart.applyOptions({ width: el.clientWidth }));
    ro.observe(el);
    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
    };
  }, [series, height]);

  return <div ref={ref} style={{ height, width: "100%" }} />;
}
