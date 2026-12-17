// ATLAS Application API Service Layer
// Communicates with the FastAPI backend at http://127.0.0.1:8000

import { supabase } from "../lib/supabase";
import type {
  HealthResponse,
  SessionResponse,
  CycleResponse,
  AccountSummary,
  PositionSummary,
  RiskReportResponse,
  ExecutionResponse,
  OrderProposalRequest,
  EvidenceListItem,
  EvidenceVerifyResponse,
  UnifiedSnapshot,
  InstrumentsResponse,
  MarketCandlesResponse,
  MarketOverviewResponse,
  MarketWatchlistItem,
  MarketWatchlistResponse,
  MarketDataQuality,
} from "../types";

function defaultApiBase(): string {
  if (import.meta.env.VITE_API_BASE) return import.meta.env.VITE_API_BASE as string;
  if (typeof window !== "undefined" && window.location?.port === "5173") {
    return "http://127.0.0.1:8000";
  }
  if (typeof window !== "undefined" && window.location?.origin) {
    return window.location.origin;
  }
  return "http://127.0.0.1:8000";
}

const API_BASE = defaultApiBase();

async function getAuthHeaders(): Promise<Record<string, string>> {
  try {
    const { data } = await supabase.auth.getSession();
    const token = data.session?.access_token;
    if (token) {
      return { Authorization: `Bearer ${token}` };
    }
  } catch {
    // If auth isn't configured or session lookup fails, fall back to unauthenticated requests.
  }
  return {};
}

async function apiRequest<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const url = `${API_BASE}${path}`;
  const authHeaders = await getAuthHeaders();
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...authHeaders,
      ...options.headers,
    },
    ...options,
  });

  if (!response.ok) {
    const errorText = await response.text().catch(() => "");
    throw new Error(
      `API error ${response.status}: ${errorText || response.statusText}`
    );
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return response.json();
}

export const api = {
  // Health
  getHealth: () => apiRequest<HealthResponse>("/health"),
  getDbHealth: (dbName: string) =>
    apiRequest<Record<string, unknown>>(`/health/db/${dbName}`),

  // Sessions
  startSession: (data: {
    account_id: string;
    symbols: string[];
    timeframe?: string;
    bars?: number;
    max_cycles?: number;
    risk_per_trade_pct?: number;
    max_daily_loss_pct?: number;
  }) => apiRequest<SessionResponse>("/sessions", {
    method: "POST",
    body: JSON.stringify(data),
  }),
  listCycles: (sessionId: string) =>
    apiRequest<CycleResponse[]>(`/sessions/${sessionId}/cycles`),
  runCycle: (sessionId: string, symbol: string) =>
    apiRequest<CycleResponse>(`/sessions/${encodeURIComponent(sessionId)}/cycles?symbol=${encodeURIComponent(symbol)}`, {
      method: "POST",
    }),
  stopSession: (sessionId: string) =>
    apiRequest<{ session_id: string; status: string }>(
      `/sessions/${sessionId}/stop`,
      { method: "POST" }
    ),

  // Accounts
  listAccounts: () => apiRequest<AccountSummary[]>("/accounts"),
  listPositions: (accountId: string) =>
    apiRequest<PositionSummary[]>(`/accounts/${accountId}/positions`),

  // Orders / Executions
  submitOrder: (data: OrderProposalRequest) =>
    apiRequest<ExecutionResponse>("/executions", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  listExecutions: (accountId: string) =>
    apiRequest<
      Array<{
        execution_id: string;
        proposal_id: string;
        symbol: string;
        side: string;
        status: string;
        order_id: string | null;
        risk_approved: boolean | null;
        risk_reason: string | null;
        created_at: string;
      }>
    >(`/executions/${accountId}`),

  cancelOrder: (executionId: string) =>
    apiRequest<ExecutionResponse>(
      `/executions/${encodeURIComponent(executionId)}/cancel`,
      { method: "POST" }
    ),

  // Charts / drawings
  listDrawings: (instrumentId: string) =>
    apiRequest<Array<{
      drawing_id: string;
      instrument_id: string;
      type: string;
      points: { t: number; p: number }[];
      color: string;
      created_at: string;
      updated_at: string;
    }>>(`/charts/drawings?instrument_id=${encodeURIComponent(instrumentId)}`),

  upsertDrawing: (
    instrumentId: string,
    drawingId: string | null,
    type: string,
    points: { t: number; p: number }[],
    color: string
  ) =>
    drawingId
      ? apiRequest<{
          drawing_id: string;
          instrument_id: string;
          type: string;
          points: { t: number; p: number }[];
          color: string;
          created_at: string;
          updated_at: string;
        }>(`/charts/drawings/${encodeURIComponent(drawingId)}`, {
          method: "PUT",
          body: JSON.stringify({ type, points, color }),
        })
      : apiRequest<{
          drawing_id: string;
          instrument_id: string;
          type: string;
          points: { t: number; p: number }[];
          color: string;
          created_at: string;
          updated_at: string;
        }>("/charts/drawings", {
          method: "POST",
          body: JSON.stringify({ instrument_id: instrumentId, type, points, color }),
        }),

  deleteDrawing: (drawingId: string) =>
    apiRequest<{ deleted: boolean; drawing_id: string }>(
      `/charts/drawings/${encodeURIComponent(drawingId)}`,
      { method: "DELETE" }
    ),

  clearDrawings: (instrumentId: string) =>
    apiRequest<{ deleted: number; instrument_id: string }>(
      `/charts/drawings?instrument_id=${encodeURIComponent(instrumentId)}`,
      { method: "DELETE" }
    ),

  // Economic calendar
  listEconomicEvents: (params?: {
    currency?: string;
    start?: string;
    end?: string;
    importance?: string;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params?.currency) qs.set("currency", params.currency);
    if (params?.start) qs.set("start", params.start);
    if (params?.end) qs.set("end", params.end);
    if (params?.importance) qs.set("importance", params.importance);
    if (params?.limit !== undefined) qs.set("limit", String(params.limit));
    const q = qs.toString();
    return apiRequest<Array<{
      event_id: string;
      currency: string;
      name: string;
      event_time: string;
      importance: string;
      forecast: string | null;
      previous: string | null;
      actual: string | null;
      source: string | null;
      created_at: string;
    }>>(`/economic-calendar/events${q ? "?" + q : ""}`);
  },
  createEconomicEvent: (payload: {
    currency: string;
    name: string;
    event_time: string;
    importance?: string;
    forecast?: string;
    previous?: string;
    actual?: string;
    source?: string;
  }) =>
    apiRequest<{
      event_id: string;
      currency: string;
      name: string;
      event_time: string;
      importance: string;
      forecast: string | null;
      previous: string | null;
      actual: string | null;
      source: string | null;
      created_at: string;
    }>("/economic-calendar/events", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateEconomicEvent: (eventId: string, payload: {
    currency?: string;
    name?: string;
    event_time?: string;
    importance?: string;
    forecast?: string;
    previous?: string;
    actual?: string;
    source?: string;
  }) =>
    apiRequest<{
      event_id: string;
      currency: string;
      name: string;
      event_time: string;
      importance: string;
      forecast: string | null;
      previous: string | null;
      actual: string | null;
      source: string | null;
      created_at: string;
    }>(`/economic-calendar/events/${encodeURIComponent(eventId)}`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  deleteEconomicEvent: (eventId: string) =>
    apiRequest<{ deleted: boolean; event_id: string }>(
      `/economic-calendar/events/${encodeURIComponent(eventId)}`,
      { method: "DELETE" }
    ),
  listEconomicCurrencies: () =>
    apiRequest<Array<string>>("/economic-calendar/currencies"),

  // Price alerts
  listAlerts: (params?: {
    instrument_id?: string;
    triggered?: boolean;
  }) => {
    const qs = new URLSearchParams();
    if (params?.instrument_id) qs.set("instrument_id", params.instrument_id);
    if (params?.triggered !== undefined) qs.set("triggered", String(params.triggered));
    const q = qs.toString();
    return apiRequest<Array<{
      alert_id: string;
      owner_id: string;
      instrument_id: string;
      symbol: string;
      asset_class: string;
      direction: string;
      trigger_price: number;
      triggered: boolean;
      triggered_at: string | null;
      created_at: string;
      updated_at: string;
    }>>(`/alerts${q ? "?" + q : ""}`);
  },
  createAlert: (payload: {
    instrument_id: string;
    symbol: string;
    asset_class: string;
    direction: "above" | "below";
    trigger_price: number;
  }) =>
    apiRequest<{
      alert_id: string;
      owner_id: string;
      instrument_id: string;
      symbol: string;
      asset_class: string;
      direction: string;
      trigger_price: number;
      triggered: boolean;
      triggered_at: string | null;
      created_at: string;
      updated_at: string;
    }>("/alerts", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateAlert: (alertId: string, payload: {
    direction?: "above" | "below";
    trigger_price?: number;
  }) =>
    apiRequest<{
      alert_id: string;
      owner_id: string;
      instrument_id: string;
      symbol: string;
      asset_class: string;
      direction: string;
      trigger_price: number;
      triggered: boolean;
      triggered_at: string | null;
      created_at: string;
      updated_at: string;
    }>(`/alerts/${encodeURIComponent(alertId)}`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  deleteAlert: (alertId: string) =>
    apiRequest<{ deleted: boolean; alert_id: string }>(
      `/alerts/${encodeURIComponent(alertId)}`,
      { method: "DELETE" }
    ),
  checkAlerts: () =>
    apiRequest<Array<{
      alert_id: string;
      owner_id: string;
      instrument_id: string;
      symbol: string;
      asset_class: string;
      direction: string;
      trigger_price: number;
      triggered: boolean;
      triggered_at: string | null;
      created_at: string;
      updated_at: string;
    }>>("/alerts/check"),

  // Risk
  getRiskReport: (accountId: string) =>
    apiRequest<RiskReportResponse>(`/risk/${accountId}/report`),

  // Analytics
  getSnapshot: (sessionId: string) =>
    apiRequest<UnifiedSnapshot>(
      `/analytics/session/${sessionId}/snapshot`
    ),
  listEvidence: (artifactType?: string) => {
    const params = artifactType ? `?artifact_type=${artifactType}` : "";
    return apiRequest<EvidenceListItem[]>(`/analytics/evidence${params}`);
  },
  verifyEvidence: (artifactId: string) =>
    apiRequest<EvidenceVerifyResponse>(
      `/analytics/evidence/${artifactId}/verify`
    ),

  // M4.6 Market Observatory
  listInstruments: () => apiRequest<InstrumentsResponse>("/market/instruments"),
  getMarketOverview: (instrumentId: string = "BTC/USD") =>
    apiRequest<MarketOverviewResponse>(
      `/market/overview?instrument_id=${encodeURIComponent(instrumentId)}`
    ),
  getMarketCandles: (
    instrumentId: string,
    timeframe: string = "1h",
    start?: string,
    end?: string,
    limit: number = 100
  ) => {
    const params = new URLSearchParams({
      instrument_id: instrumentId,
      timeframe,
      limit: String(limit),
    });
    if (start) params.set("start", start);
    if (end) params.set("end", end);
    return apiRequest<MarketCandlesResponse>(`/market/candles?${params}`);
  },
  getMarketWatchlist: (accountId = "default") =>
    apiRequest<MarketWatchlistResponse>(`/market/watchlist?account_id=${encodeURIComponent(accountId)}`),
  addToWatchlist: (item: MarketWatchlistItem & { account_id?: string }) =>
    apiRequest<MarketWatchlistResponse>("/market/watchlist", {
      method: "POST",
      body: JSON.stringify({ account_id: "default", ...item }),
    }),
  removeFromWatchlist: (instrumentId: string, accountId = "default") =>
    apiRequest<MarketWatchlistResponse>(
      `/market/watchlist/${encodeURIComponent(instrumentId)}?account_id=${encodeURIComponent(accountId)}`,
      { method: "DELETE" }
    ),

  // M4.5 Data Quality (for Market Observatory panel)
  getDataQuality: (instrumentId?: string, timeframe?: string) => {
    const params = new URLSearchParams();
    if (instrumentId) params.set("instrument_id", instrumentId);
    if (timeframe) params.set("timeframe", timeframe);
    return apiRequest<MarketDataQuality>(
      `/data-quality-summary?${params.toString()}`
    );
  },

  getKrakenBalances: () =>
    apiRequest<{
      provider: string;
      timestamp: number;
      balances: { asset: string; total: string; free: string; used: string }[];
      count: number;
    }>("/market/kraken/balances"),

  getPredictions: (limit = 20) =>
    apiRequest<{ predictions: any[]; count: number }>(`/intelligence/predictions?limit=${limit}`),

  getOpportunities: () =>
    apiRequest<{
      opportunities: any[];
      count: number;
      freshness_window_seconds: number;
      generated_at: string;
    }>("/intelligence/opportunities"),

  getTraderProfile: () =>
    apiRequest<{
      user_id: string;
      primary_market: string;
      markets: string[];
      instruments: string[];
      trading_style: string;
      timeframes: string[];
      sessions: string[];
      notifications: boolean;
      created_at: string;
      updated_at: string;
    }>("/trader/profile"),

  updateTraderProfile: (payload: {
    primary_market?: string;
    markets?: string[];
    instruments?: string[];
    trading_style?: string;
    timeframes?: string[];
    sessions?: string[];
    notifications?: boolean;
  }) =>
    apiRequest<{
      user_id: string;
      primary_market: string;
      markets: string[];
      instruments: string[];
      trading_style: string;
      timeframes: string[];
      sessions: string[];
      notifications: boolean;
      created_at: string;
      updated_at: string;
    }>("/trader/profile", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),

  // Trade Journal
  listJournalEntries: (params?: {
    instrument_id?: string;
    side?: string;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params?.instrument_id) qs.set("instrument_id", params.instrument_id);
    if (params?.side) qs.set("side", params.side);
    if (params?.limit !== undefined) qs.set("limit", String(params.limit));
    const q = qs.toString();
    return apiRequest<Array<{
      entry_id: string;
      owner_id: string;
      instrument_id: string;
      symbol: string;
      side: string;
      entry_price: number;
      exit_price: number | null;
      quantity: number;
      pnl: number | null;
      entry_time: string;
      exit_time: string | null;
      emotion: string | null;
      rating: number | null;
      notes: string | null;
      tags: string | null;
      created_at: string;
      updated_at: string;
    }>>(`/journal${q ? "?" + q : ""}`);
  },
  createJournalEntry: (payload: {
    instrument_id: string;
    symbol: string;
    side: "buy" | "sell";
    entry_price: number;
    quantity: number;
    entry_time: string;
    exit_price?: number;
    exit_time?: string;
    emotion?: string;
    rating?: number;
    notes?: string;
    tags?: string;
  }) =>
    apiRequest<{
      entry_id: string;
      owner_id: string;
      instrument_id: string;
      symbol: string;
      side: string;
      entry_price: number;
      exit_price: number | null;
      quantity: number;
      pnl: number | null;
      entry_time: string;
      exit_time: string | null;
      emotion: string | null;
      rating: number | null;
      notes: string | null;
      tags: string | null;
      created_at: string;
      updated_at: string;
    }>("/journal", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateJournalEntry: (entryId: string, payload: {
    instrument_id?: string;
    symbol?: string;
    side?: "buy" | "sell";
    entry_price?: number;
    quantity?: number;
    entry_time?: string;
    exit_price?: number;
    exit_time?: string;
    emotion?: string;
    rating?: number;
    notes?: string;
    tags?: string;
  }) =>
    apiRequest<{
      entry_id: string;
      owner_id: string;
      instrument_id: string;
      symbol: string;
      side: string;
      entry_price: number;
      exit_price: number | null;
      quantity: number;
      pnl: number | null;
      entry_time: string;
      exit_time: string | null;
      emotion: string | null;
      rating: number | null;
      notes: string | null;
      tags: string | null;
      created_at: string;
      updated_at: string;
    }>(`/journal/${encodeURIComponent(entryId)}`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  deleteJournalEntry: (entryId: string) =>
    apiRequest<{ deleted: boolean; entry_id: string }>(
      `/journal/${encodeURIComponent(entryId)}`,
      { method: "DELETE" }
    ),

  getMarketSessions: () =>
    apiRequest<Array<{
      name: string;
      timezone: string;
      state: string;
      open_utc: string | null;
      close_utc: string | null;
    }>>("/market/sessions"),

  // ----------------------------------------------------------------------
  // Elite parity (G1 charting / G2 agent / G3 breadth / G4 sandbox broker)
  // ----------------------------------------------------------------------
  getEliteStatus: () =>
    apiRequest<{
      llm_available: boolean;
      llm_model: string | null;
      paper_trading: string;
      sandbox_broker: string;
      broker_status: string;
      brokers: Array<{ name: string; available: boolean; reason: string | null; base_url: string | null }>;
    }>("/elite/status"),

  listEliteIndicators: () =>
    apiRequest<{
      count: number;
      indicators: Array<{ name: string; kind: string; default_params: Record<string, unknown> }>;
    }>("/elite/indicators"),

  getScreener: (filters?: Record<string, string | number | boolean | undefined>) => {
    const qs = new URLSearchParams();
    if (filters) {
      for (const [k, v] of Object.entries(filters)) {
        if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
      }
    }
    const q = qs.toString();
    return apiRequest<{ count: number; matches: Array<Record<string, unknown>> }>(`/elite/screener${q ? "?" + q : ""}`);
  },

  getEliteNews: (params?: { page?: number; page_size?: number; feed?: string }) => {
    const qs = new URLSearchParams();
    if (params?.page) qs.set("page", String(params.page));
    if (params?.page_size) qs.set("page_size", String(params.page_size));
    if (params?.feed) qs.set("feed", params.feed);
    const q = qs.toString();
    return apiRequest<{ items: Array<Record<string, unknown>>; page: number; page_size: number; total: number }>(`/elite/news${q ? "?" + q : ""}`);
  },

  getPaperPerformance: (accountId: string) =>
    apiRequest<Record<string, unknown>>(`/elite/paper/${encodeURIComponent(accountId)}/performance`),

  agentAnalyze: (payload: {
    symbol: string;
    candles?: Array<{ open: number; high: number; low: number; close: number; volume?: number }>;
    fast?: number;
    slow?: number;
  }) =>
    apiRequest<Record<string, unknown>>("/elite/agent/analyze", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getBrokerStatus: () =>
    apiRequest<{
      paper_trading: string;
      sandbox_broker: string;
      brokers: Array<{ name: string; available: boolean; reason: string | null; base_url: string | null }>;
    }>("/elite/broker/status"),

  submitBrokerOrder: (payload: {
    account_id: string;
    broker?: string;
    symbol: string;
    side: string;
    order_type?: string;
    quantity: number;
    entry_price?: number;
    limit_price?: number;
    stop_loss_price?: number;
    reference_price?: number;
    client_order_id?: string;
  }) =>
    apiRequest<{
      submitted: boolean;
      reason: string;
      risk_approved: boolean;
      max_allowed_loss: number;
      broker: string | null;
      risk_reason: string | null;
      order: {
        id: string; symbol: string; side: string; order_type: string; quantity: number;
        filled_quantity: number; status: string; limit_price: number | null;
        stop_price: number | null; created_at: string;
      } | null;
    }>("/elite/broker/orders", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};

/**
 * Stream the strategy-agent analysis over SSE (POST /elite/agent/stream).
 * Yields parsed event payloads: { stage, message, timestamp } for stage
 * events, { stage: "result", data } for the final result, and
 * { stage: "heartbeat" } keep-alives.
 */
export async function* streamAgent(
  payload: {
    symbol: string;
    candles?: Array<{ open: number; high: number; low: number; close: number; volume?: number }>;
    fast?: number;
    slow?: number;
  }
): AsyncGenerator<Record<string, unknown>, void, unknown> {
  const authHeaders = await getAuthHeaders();
  const response = await fetch(`${API_BASE}/elite/agent/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders },
    body: JSON.stringify(payload),
  });
  if (!response.ok || !response.body) {
    const text = await response.text().catch(() => "");
    throw new Error(`SSE error ${response.status}: ${text || response.statusText}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      const line = part.split("\n").find((l) => l.startsWith("data: "));
      if (!line) continue;
      try {
        yield JSON.parse(line.slice(6));
      } catch {
        // ignore malformed frames
      }
    }
  }
}
