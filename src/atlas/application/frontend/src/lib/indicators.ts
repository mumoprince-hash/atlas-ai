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
