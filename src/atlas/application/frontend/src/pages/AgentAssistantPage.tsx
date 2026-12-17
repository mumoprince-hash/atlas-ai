// ATLAS Elite parity - Strategy Agent Assistant (Task 10).
// Consumes POST /elite/agent/stream over SSE and renders the stage-by-stage
// progress plus the final structured decision. LLM rationale is best-effort
// (stub fallback when no provider is configured); the approval decision is
// always driven by the numeric backtest gates, never by the LLM.
import { useCallback, useRef, useState } from "react";
import { PageHeader, Panel, PanelHeader, Input, Label, Button, Badge, Alert, EmptyState } from "../components/ui";
import { api, streamAgent } from "../services/api";
import { BrainCircuit, Loader2, CheckCircle2, XCircle, Sparkles } from "lucide-react";

type StageEvent = { stage: string; message?: string; timestamp?: string };
type AgentResult = Record<string, any>;

const STAGE_ORDER = [
  "loading_data",
  "computing_indicators",
  "backtesting",
  "evaluating_gates",
  "llm_rationale",
  "done",
];

function fmt(v: any, digits = 3): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (Number.isNaN(n)) return String(v);
  return n.toFixed(digits);
}

export function AgentAssistantPage() {
  const [symbol, setSymbol] = useState("EUR/USD");
  const [fast, setFast] = useState("20");
  const [slow, setSlow] = useState("50");
  const [running, setRunning] = useState(false);
  const [events, setEvents] = useState<StageEvent[]>([]);
  const [result, setResult] = useState<AgentResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const cancelRef = useRef(false);

  const run = useCallback(async () => {
    setRunning(true);
    cancelRef.current = false;
    setEvents([]);
    setResult(null);
    setError(null);
    try {
      // Pull real candles for the symbol to feed the agent's backtest.
      let candles: Array<{ open: number; high: number; low: number; close: number; volume: number }> = [];
      try {
        const res = await api.getMarketCandles(symbol, "1h", undefined, undefined, 200);
        candles = (res.candles || [])
          .map((c) => ({
            open: parseFloat(c.open),
            high: parseFloat(c.high),
            low: parseFloat(c.low),
            close: parseFloat(c.close),
            volume: parseFloat(c.volume) || 0,
          }))
          .filter((c) => [c.open, c.high, c.low, c.close].every((v) => !Number.isNaN(v)));
      } catch {
        // Candle fetch is best-effort; the agent will run on an empty window
        // and honestly report degenerate metrics rather than fabricating data.
      }

      for await (const evt of streamAgent({ symbol, candles, fast: Number(fast) || 20, slow: Number(slow) || 50 })) {
        if (cancelRef.current) break;
        const stage = String(evt.stage ?? "");
        if (stage === "heartbeat") continue;
        if (stage === "result") {
          setResult((evt.data as AgentResult) ?? null);
        } else if (stage === "error") {
          setError(String(evt.message ?? "Agent error"));
        } else {
          setEvents((prev) => [...prev, evt as StageEvent]);
        }
      }
    } catch (e: any) {
      setError(e?.message || "Stream failed. Is the backend running?");
    } finally {
      setRunning(false);
    }
  }, [symbol, fast, slow]);

  const currentStage = events.length ? events[events.length - 1].stage : null;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Elite parity · G2 AI agent"
        title="Strategy Agent"
        description="Streams a stage-by-stage strategy analysis. The go/no-go decision is driven by numeric backtest gates; the LLM only contributes rationale when a provider is configured."
        actions={
          <Button onClick={() => void run()} disabled={running || !symbol.trim()}>
            {running ? <><Loader2 size={15} className="animate-spin" /> Analyzing…</> : <><Sparkles size={15} /> Analyze (stream)</>}
          </Button>
        }
      />

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Config */}
        <Panel className="xl:col-span-4">
          <PanelHeader>
            <div className="flex items-center gap-2"><BrainCircuit size={16} /><h3 className="text-base font-semibold text-foreground">Analysis inputs</h3></div>
          </PanelHeader>
          <div className="space-y-4">
            <div><Label>Symbol</Label><Input value={symbol} onChange={(e) => setSymbol(e.target.value)} placeholder="EUR/USD" disabled={running} /></div>
            <div className="grid grid-cols-2 gap-4">
              <div><Label>Fast MA</Label><Input type="number" value={fast} onChange={(e) => setFast(e.target.value)} disabled={running} /></div>
              <div><Label>Slow MA</Label><Input type="number" value={slow} onChange={(e) => setSlow(e.target.value)} disabled={running} /></div>
            </div>
            <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-3 text-xs text-muted-foreground">
              Candles are fetched live from the market-data service. If the feed is unavailable the agent runs on an empty window and reports degenerate metrics honestly.
            </div>
          </div>
        </Panel>

        {/* Stage stream */}
        <Panel className="xl:col-span-8">
          <PanelHeader>
            <div>
              <h3 className="text-base font-semibold text-foreground">Pipeline</h3>
              <p className="mt-1 text-sm text-muted-foreground">{running ? `Running: ${currentStage ?? "starting"}` : events.length ? "Complete" : "Idle"}</p>
            </div>
            {running && <Badge variant="info"><Loader2 size={11} className="animate-spin" /> streaming</Badge>}
          </PanelHeader>
          <div className="space-y-2">
            {STAGE_ORDER.map((s, i) => {
              const idx = events.findIndex((e) => e.stage === s);
              const done = idx >= 0;
              const active = running && !done && (i === 0 || events.some((e) => STAGE_ORDER.indexOf(e.stage) < i));
              return (
                <div key={s} className={`flex items-center gap-3 rounded-lg border px-3 py-2 ${done ? "border-emerald-500/20 bg-emerald-500/[0.04]" : active ? "border-electric-blue/30 bg-electric-blue/[0.05]" : "border-white/[0.06] bg-white/[0.01] opacity-60"}`}>
                  {done ? <CheckCircle2 size={14} className="text-emerald-400" /> : active ? <Loader2 size={14} className="animate-spin text-electric-blue" /> : <div className="h-3.5 w-3.5 rounded-full border border-white/15" />}
                  <span className="text-xs font-medium text-foreground">{s}</span>
                  {done && events[idx]?.message && <span className="text-xs text-muted-foreground">{events[idx].message}</span>}
                </div>
              );
            })}
          </div>
        </Panel>
      </div>

      {error && <Alert variant="destructive" title="Analysis failed" description={error} />}

      {/* Result */}
      {result && <AgentResultView result={result} />}
      {!running && !result && events.length === 0 && !error && (
        <EmptyState title="No analysis yet" description="Enter a symbol and click Analyze to stream the agent's decision." />
      )}
    </div>
  );
}

function AgentResultView({ result }: { result: AgentResult }) {
  const decision = result.decision ?? {};
  const approved = Boolean(decision.approved);
  const gates: any[] = Array.isArray(result.gates) ? result.gates : [];
  const metrics: Record<string, any> = result.metrics ?? {};
  const llmUsed = Boolean(result.llm_used);

  const metricRows: Array<[string, any]> = [
    ["Sharpe", metrics.sharpe],
    ["Sortino", metrics.sortino],
    ["Max drawdown", metrics.max_drawdown],
    ["Calmar", metrics.calmar],
    ["Volatility", metrics.volatility],
    ["Win rate", metrics.win_rate],
    ["Profit factor", metrics.profit_factor],
    ["Expectancy", metrics.expectancy],
    ["Trades", metrics.trades],
  ];

  return (
    <Panel>
      <PanelHeader>
        <div className="flex items-center gap-3">
          <h3 className="text-base font-semibold text-foreground">Decision · {String(result.symbol ?? "")}</h3>
          <Badge variant={approved ? "success" : "destructive"}>
            {approved ? <><CheckCircle2 size={11} /> APPROVED</> : <><XCircle size={11} /> REJECTED</>}
          </Badge>
          {decision.reason && <span className="text-xs text-muted-foreground">{String(decision.reason)}</span>}
        </div>
        <Badge variant={llmUsed ? "info" : "secondary"}>{llmUsed ? "LLM rationale used" : "LLM unavailable (stub)"}</Badge>
      </PanelHeader>

      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        <div>
          <h4 className="mb-2 text-xs font-semibold uppercase tracking-[0.12em] text-muted-foreground">Gates</h4>
          {gates.length === 0 ? (
            <p className="text-xs text-muted-foreground">No gate details returned.</p>
          ) : (
            <ul className="space-y-1.5">
              {gates.map((g, i) => (
                <li key={i} className="flex items-center justify-between rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2">
                  <span className="text-xs text-foreground">{String(g.name ?? g.gate ?? `gate_${i}`)}</span>
                  <div className="flex items-center gap-2">
                    {g.reason && <span className="text-[10px] text-muted-foreground">{String(g.reason)}</span>}
                    <Badge variant={g.passed ? "success" : "destructive"}>{g.passed ? "pass" : "fail"}</Badge>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
        <div>
          <h4 className="mb-2 text-xs font-semibold uppercase tracking-[0.12em] text-muted-foreground">Metrics</h4>
          <div className="grid grid-cols-2 gap-2">
            {metricRows.map(([label, v]) => (
              <div key={label} className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2">
                <div className="text-[10px] uppercase tracking-[0.08em] text-muted-foreground">{label}</div>
                <div className="mono mt-0.5 text-sm text-foreground">{fmt(v)}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </Panel>
  );
}
