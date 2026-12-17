// Real indicator calculations from candle data. No synthetic data.
export type CandleInput = { time: number; open: number; high: number; low: number; close: number };

export function sma(values: number[], period: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < values.length; i++) {
    if (i < period - 1) { out.push(NaN); continue; }
    let sum = 0;
    for (let j = i - period + 1; j <= i; j++) sum += values[j];
    out.push(sum / period);
  }
  return out;
}

export function ema(values: number[], period: number): number[] {
  const out: number[] = [];
  const k = 2 / (period + 1);
  let prev: number | null = null;
  for (let i = 0; i < values.length; i++) {
    if (prev === null) {
      prev = values[i];
    } else {
      prev = values[i] * k + prev * (1 - k);
    }
    out.push(prev);
  }
  return out;
}

export function rsi(values: number[], period: number): number[] {
  const out: number[] = [];
  const gains: number[] = [];
  const losses: number[] = [];
  for (let i = 0; i < values.length; i++) {
    if (i === 0) { out.push(NaN); gains.push(0); losses.push(0); continue; }
    const change = values[i] - values[i - 1];
    gains.push(change > 0 ? change : 0);
    losses.push(change < 0 ? -change : 0);
    if (i < period) { out.push(NaN); continue; }
    const avgGain = gains.slice(i - period + 1, i + 1).reduce((a, b) => a + b, 0) / period;
    const avgLoss = losses.slice(i - period + 1, i + 1).reduce((a, b) => a + b, 0) / period;
    if (avgLoss === 0) { out.push(100); continue; }
    const rs = avgGain / avgLoss;
    out.push(100 - 100 / (1 + rs));
  }
  return out;
}

export function macd(values: number[]) {
  const ema12 = ema(values, 12);
  const ema26 = ema(values, 26);
  const macdLine = values.map((_, i) => (isNaN(ema12[i]) || isNaN(ema26[i]) ? NaN : ema12[i] - ema26[i]));
  const signalLine = ema(macdLine.filter((v) => !isNaN(v)), 9);
  // align signal line to macd length
  const aligned: number[] = [];
  let sigIdx = 0;
  for (let i = 0; i < macdLine.length; i++) {
    if (isNaN(macdLine[i])) { aligned.push(NaN); continue; }
    aligned.push(signalLine[sigIdx] ?? NaN);
    sigIdx++;
  }
  const histogram = macdLine.map((v, i) => (isNaN(v) || isNaN(aligned[i]) ? NaN : v - aligned[i]));
  return { macdLine, signalLine: aligned, histogram };
}

export function bollingerBands(values: number[], period: number, stdDev = 2) {
  const smaVals = sma(values, period);
  const upper: number[] = [];
  const lower: number[] = [];
  for (let i = 0; i < values.length; i++) {
    if (isNaN(smaVals[i])) { upper.push(NaN); lower.push(NaN); continue; }
    const slice = values.slice(Math.max(0, i - period + 1), i + 1);
    const mean = smaVals[i];
    const variance = slice.reduce((a, v) => a + (v - mean) ** 2, 0) / slice.length;
    const sd = Math.sqrt(variance);
    upper.push(mean + stdDev * sd);
    lower.push(mean - stdDev * sd);
  }
  return { upper, middle: smaVals, lower };
}

// ---------------------------------------------------------------------------
// Extended indicators (mirror backend atlas.intelligence.elite_indicators).
// All functions return length-aligned number[] with NaN warm-up.
// ---------------------------------------------------------------------------
export type IndicatorCandle = { high: number; low: number; close: number; volume: number };

function rollingHighest(values: number[], end: number, period: number): number {
  const start = Math.max(0, end - period + 1);
  let m = values[start];
  for (let i = start + 1; i <= end; i++) if (values[i] > m) m = values[i];
  return m;
}

function rollingLowest(values: number[], end: number, period: number): number {
  const start = Math.max(0, end - period + 1);
  let m = values[start];
  for (let i = start + 1; i <= end; i++) if (values[i] < m) m = values[i];
  return m;
}

/** Wilder's smoothing (running mean with prior carry-over), NaN warm-up. */
function wilderSmooth(values: number[], period: number): number[] {
  const n = values.length;
  const out = new Array<number>(n).fill(NaN);
  if (n < period || period <= 0) return out;
  let acc = 0;
  for (let i = 0; i < period; i++) acc += values[i];
  out[period - 1] = acc;
  for (let i = period; i < n; i++) {
    acc = acc - acc / period + values[i];
    out[i] = acc;
  }
  return out;
}

/** SMA over a series that may have leading NaN warm-up (skips NaN entries). */
function rollingMeanSeries(values: number[], period: number): number[] {
  const n = values.length;
  const out = new Array<number>(n).fill(NaN);
  const window: number[] = [];
  for (let i = 0; i < n; i++) {
    if (Number.isNaN(values[i])) continue;
    window.push(values[i]);
    if (window.length > period) window.shift();
    if (window.length === period) out[i] = window.reduce((a, b) => a + b, 0) / period;
  }
  return out;
}

export function atr(candles: IndicatorCandle[], period = 14): number[] {
  const n = candles.length;
  const tr = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    const c = candles[i];
    if (i === 0) {
      tr[i] = c.high - c.low;
    } else {
      const p = candles[i - 1];
      tr[i] = Math.max(c.high - c.low, Math.abs(c.high - p.close), Math.abs(c.low - p.close));
    }
  }
  return wilderSmooth(tr, period);
}

export function donchian(
  candles: IndicatorCandle[],
  period = 20
): { upper: number[]; middle: number[]; lower: number[] } {
  const n = candles.length;
  const highs = candles.map((c) => c.high);
  const lows = candles.map((c) => c.low);
  const upper = new Array<number>(n).fill(NaN);
  const lower = new Array<number>(n).fill(NaN);
  const middle = new Array<number>(n).fill(NaN);
  for (let i = period - 1; i < n; i++) {
    upper[i] = rollingHighest(highs, i, period);
    lower[i] = rollingLowest(lows, i, period);
    middle[i] = (upper[i] + lower[i]) / 2;
  }
  return { upper, middle, lower };
}

export function stochastic(
  candles: IndicatorCandle[],
  period = 14,
  smooth = 3
): { k: number[]; d: number[] } {
  const n = candles.length;
  const highs = candles.map((c) => c.high);
  const lows = candles.map((c) => c.low);
  const closes = candles.map((c) => c.close);
  const k = new Array<number>(n).fill(NaN);
  for (let i = period - 1; i < n; i++) {
    const hh = rollingHighest(highs, i, period);
    const ll = rollingLowest(lows, i, period);
    k[i] = hh === ll ? 50 : (100 * (closes[i] - ll)) / (hh - ll);
  }
  return { k, d: rollingMeanSeries(k, smooth) };
}

export function williamsR(candles: IndicatorCandle[], period = 14): number[] {
  const n = candles.length;
  const highs = candles.map((c) => c.high);
  const lows = candles.map((c) => c.low);
  const closes = candles.map((c) => c.close);
  const out = new Array<number>(n).fill(NaN);
  for (let i = period - 1; i < n; i++) {
    const hh = rollingHighest(highs, i, period);
    const ll = rollingLowest(lows, i, period);
    out[i] = hh === ll ? -50 : (-100 * (hh - closes[i])) / (hh - ll);
  }
  return out;
}

export function obv(candles: IndicatorCandle[]): number[] {
  const n = candles.length;
  const closes = candles.map((c) => c.close);
  const out = new Array<number>(n).fill(NaN);
  let running = 0;
  for (let i = 0; i < n; i++) {
    if (i === 0) running += candles[i].volume;
    else if (closes[i] > closes[i - 1]) running += candles[i].volume;
    else if (closes[i] < closes[i - 1]) running -= candles[i].volume;
    out[i] = running;
  }
  return out;
}

export function vwap(candles: IndicatorCandle[]): number[] {
  const n = candles.length;
  const out = new Array<number>(n).fill(NaN);
  let cumPV = 0;
  let cumV = 0;
  for (let i = 0; i < n; i++) {
    const c = candles[i];
    const typical = (c.high + c.low + c.close) / 3;
    cumPV += typical * c.volume;
    cumV += c.volume;
    if (cumV > 0) out[i] = cumPV / cumV;
  }
  return out;
}

export function adx(
  candles: IndicatorCandle[],
  period = 14
): { adx: number[]; plus_di: number[]; minus_di: number[] } {
  const n = candles.length;
  const plusDi = new Array<number>(n).fill(NaN);
  const minusDi = new Array<number>(n).fill(NaN);
  const adxOut = new Array<number>(n).fill(NaN);
  if (n < 2) return { adx: adxOut, plus_di: plusDi, minus_di: minusDi };
  const highs = candles.map((c) => c.high);
  const lows = candles.map((c) => c.low);
  const closes = candles.map((c) => c.close);
  const tr = new Array<number>(n).fill(0);
  const plusDm = new Array<number>(n).fill(0);
  const minusDm = new Array<number>(n).fill(0);
  tr[0] = highs[0] - lows[0];
  for (let i = 1; i < n; i++) {
    const up = highs[i] - highs[i - 1];
    const down = lows[i - 1] - lows[i];
    plusDm[i] = up > down && up > 0 ? up : 0;
    minusDm[i] = down > up && down > 0 ? down : 0;
    tr[i] = Math.max(
      highs[i] - lows[i],
      Math.abs(highs[i] - closes[i - 1]),
      Math.abs(lows[i] - closes[i - 1])
    );
  }
  const trS = wilderSmooth(tr, period);
  const plusS = wilderSmooth(plusDm, period);
  const minusS = wilderSmooth(minusDm, period);
  const dx: number[] = [];
  const diIdx: number[] = [];
  for (let i = 0; i < n; i++) {
    if (Number.isNaN(trS[i]) || Number.isNaN(plusS[i]) || Number.isNaN(minusS[i]) || trS[i] === 0) continue;
    const pdi = (100 * plusS[i]) / trS[i];
    const mdi = (100 * minusS[i]) / trS[i];
    plusDi[i] = pdi;
    minusDi[i] = mdi;
    diIdx.push(i);
    const denom = pdi + mdi;
    dx.push(denom === 0 ? 0 : (100 * Math.abs(pdi - mdi)) / denom);
  }
  if (dx.length > 0) {
    const adxSmooth = wilderSmooth(dx, period);
    for (let j = 0; j < diIdx.length; j++) {
      if (j < adxSmooth.length && !Number.isNaN(adxSmooth[j])) adxOut[diIdx[j]] = adxSmooth[j];
    }
  }
  return { adx: adxOut, plus_di: plusDi, minus_di: minusDi };
}

export function ichimoku(
  candles: IndicatorCandle[],
  tenkan = 9,
  kijun = 26,
  senkouB = 52
): { tenkan: number[]; kijun: number[]; senkou_a: number[]; senkou_b: number[]; chikou: number[] } {
  const n = candles.length;
  const highs = candles.map((c) => c.high);
  const lows = candles.map((c) => c.low);
  const closes = candles.map((c) => c.close);
  const tenkanS = new Array<number>(n).fill(NaN);
  const kijunS = new Array<number>(n).fill(NaN);
  const senkouA = new Array<number>(n).fill(NaN);
  const senkouBS = new Array<number>(n).fill(NaN);
  const chikou = new Array<number>(n).fill(NaN);
  const mid = (i: number, period: number): number => {
    if (i < period - 1) return NaN;
    return (rollingHighest(highs, i, period) + rollingLowest(lows, i, period)) / 2;
  };
  for (let i = 0; i < n; i++) {
    tenkanS[i] = mid(i, tenkan);
    kijunS[i] = mid(i, kijun);
    if (i >= kijun && !Number.isNaN(tenkanS[i - kijun]) && !Number.isNaN(kijunS[i - kijun])) {
      senkouA[i] = (tenkanS[i - kijun] + kijunS[i - kijun]) / 2;
    }
    const j = i - kijun;
    if (j >= senkouB - 1) {
      senkouBS[i] = (rollingHighest(highs, j, senkouB) + rollingLowest(lows, j, senkouB)) / 2;
    }
    if (i + kijun < n) chikou[i] = closes[i + kijun];
  }
  return { tenkan: tenkanS, kijun: kijunS, senkou_a: senkouA, senkou_b: senkouBS, chikou };
}

/**
 * Normalize a price series to percentage change from the first valid bar.
 * Used by the multi-symbol compare overlay so instruments with wildly
 * different price scales can be plotted on a common axis anchored at 0%.
 */
export function normalizePercent(values: number[]): number[] {
  const out = new Array<number>(values.length).fill(NaN);
  let base: number | null = null;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v === null || v === undefined || Number.isNaN(v)) continue;
    if (base === null) {
      base = v;
      out[i] = 0;
    } else if (base !== 0) {
      out[i] = ((v - base) / base) * 100;
    }
  }
  return out;
}
