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

// Stable owner key for auth-disabled mode. AuthContext pins this to the
// signed-in user's ID so every registered user gets their own Whop subaccount.
const WHOP_OWNER_STORAGE_KEY = "atlas_whop_owner";
const USER_EMAIL_STORAGE_KEY = "atlas_user_email";
const USER_TITLE_STORAGE_KEY = "atlas_user_title";

export function whopOwnerKey(): string {
  try {
    const stored = window.localStorage.getItem(WHOP_OWNER_STORAGE_KEY);
    if (stored) return stored;
    const generated =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `atlas_${Date.now()}_${Math.random().toString(36).slice(2)}`;
    window.localStorage.setItem(WHOP_OWNER_STORAGE_KEY, generated);
    return generated;
  } catch {
    return "atlas_local_owner";
  }
}

export function setWhopOwnerKey(key: string): void {
  try {
    window.localStorage.setItem(WHOP_OWNER_STORAGE_KEY, key);
  } catch {
    // Ignore storage errors (private browsing, etc.)
  }
}

/** Remember the signed-in user's email/title so Whop provisioning can use it. */
export function rememberUserEmail(email?: string | null, title?: string | null): void {
  try {
    if (email) window.localStorage.setItem(USER_EMAIL_STORAGE_KEY, email.trim().toLowerCase());
    else window.localStorage.removeItem(USER_EMAIL_STORAGE_KEY);
    if (title) window.localStorage.setItem(USER_TITLE_STORAGE_KEY, title.trim().slice(0, 120));
    else window.localStorage.removeItem(USER_TITLE_STORAGE_KEY);
  } catch {
    // Ignore storage errors (private browsing, etc.)
  }
}

export function getUserEmail(): string | null {
  try {
    return window.localStorage.getItem(USER_EMAIL_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function getUserTitle(): string | null {
  try {
    return window.localStorage.getItem(USER_TITLE_STORAGE_KEY);
  } catch {
    return null;
  }
}

async function getAuthHeaders(): Promise<Record<string, string>> {
  const headers: Record<string, string> = { "X-Whop-Owner": whopOwnerKey() };
  const email = getUserEmail();
  const title = getUserTitle();
  if (email) headers["X-Whop-Email"] = email;
  if (title) headers["X-Whop-Title"] = title;
  try {
    const { data } = await supabase.auth.getSession();
    const token = data.session?.access_token;
    if (token) headers.Authorization = `Bearer ${token}`;
  } catch {
    // If auth isn't configured or session lookup fails, owner/email headers suffice.
  }
  return headers;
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

/**
 * Download a CSV export endpoint through the browser (auth headers included).
 * Used by the track record and idea-sheet exports.
 */
export async function downloadCsv(path: string, filename: string): Promise<void> {
  const authHeaders = await getAuthHeaders();
  const response = await fetch(`${API_BASE}${path}`, { headers: authHeaders });
  if (!response.ok) {
    const text = await response.text().catch(() => "");
    throw new Error(`Export failed ${response.status}: ${text || response.statusText}`);
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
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
      auto_trade: boolean;
      account_id: string | null;
      risk_pct: number | null;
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
    auto_trade?: boolean;
    account_id?: string;
    risk_pct?: number;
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

  // Alerts -> demo execution
  setAlertAutoTrade: (
    alertId: string,
    payload: { enabled: boolean; account_id?: string; risk_pct?: number }
  ) =>
    apiRequest<{
      alert_id: string;
      symbol: string;
      auto_trade: boolean;
      account_id: string | null;
      risk_pct: number | null;
      triggered: boolean;
    }>(`/alerts/${encodeURIComponent(alertId)}/auto-trade`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  sweepAlerts: (params?: { account_id?: string; risk_pct?: number; refresh?: boolean }) => {
    const qs = new URLSearchParams();
    if (params?.account_id) qs.set("account_id", params.account_id);
    if (params?.risk_pct !== undefined) qs.set("risk_pct", String(params.risk_pct));
    if (params?.refresh) qs.set("refresh", "true");
    const q = qs.toString();
    return apiRequest<{
      checked: number;
      triggered: number;
      executed: number;
      results: Array<{
        alert_id: string;
        symbol: string;
        status: string;
        direction?: string;
        trigger_price?: number;
        price?: number;
        auto_trade?: boolean;
        reason?: string | null;
        risk?: { approved: boolean; reason: string; proposed_loss: number; max_allowed_loss: number } | null;
        order?: DemoOrder | null;
      }>;
      skipped: SkippedInstrument[];
    }>(`/alerts/sweep${q ? "?" + q : ""}`, { method: "POST" });
  },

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
      whop_broker?: string;
      whop_environment?: "sandbox" | "production" | null;
      brokers: Array<{ name: string; available: boolean; reason: string | null; base_url: string | null }>;
    }>("/elite/broker/status"),

  getWhopBrokerAccount: () =>
    apiRequest<WhopBrokerAccount>("/elite/broker/account"),

  getWhopBrokerOrders: (params: { status?: string; first?: number } = {}) => {
    const qs = new URLSearchParams();
    if (params.status) qs.set("status", params.status);
    if (params.first !== undefined) qs.set("first", String(params.first));
    return apiRequest<{ venue: string; has_account: boolean; account_id: string | null; count: number; data: WhopTrade[] }>(
      `/elite/broker/orders${qs.toString() ? `?${qs.toString()}` : ""}`
    );
  },

  cancelWhopBrokerOrder: (tradeId: string, idempotencyKey: string) =>
    apiRequest<{ trade: WhopTrade; idempotency_key: string }>(
      `/elite/broker/orders/${encodeURIComponent(tradeId)}/cancel`,
      { method: "POST", body: "{}", headers: { "Idempotency-Key": idempotencyKey } }
    ),

  createWhopBrokerFunding: (payload: { amount?: number; currency?: "usd" | "cad" | "mxn" }, idempotencyKey: string) =>
    apiRequest<WhopDepositResponse>("/elite/broker/funding", {
      method: "POST",
      body: JSON.stringify(payload),
      headers: { "Idempotency-Key": idempotencyKey },
    }),

  submitBrokerOrder: (payload: {
    account_id: string;
    broker?: string;
    venue?: string;
    symbol: string;
    market?: string;
    side: string;
    order_type?: string;
    quantity: number;
    entry_price?: number;
    limit_price?: number;
    stop_loss_price?: number;
    reference_price?: number;
    client_order_id?: string;
    // Whop venue fields
    instrument_type?: "perpetual" | "spot";
    size?: string | number;
    notional?: string | number;
    leverage?: number;
    reduce_only?: boolean;
    trigger_price?: string | number;
    slippage_bps?: number;
    idempotency_key?: string;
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
        filled_quantity?: number; status: string; limit_price: number | null;
        stop_price: number | null; created_at: string;
      } | null;
      trade?: WhopTrade | null;
      idempotency_key?: string;
      account_id?: string | null;
    }>("/elite/broker/orders", {
      method: "POST",
      body: JSON.stringify(payload),
      headers: payload.idempotency_key ? { "Idempotency-Key": payload.idempotency_key } : {},
    }),

  aiWhopTrade: (payload: {
    confirm: boolean;
    market?: string;
    side?: "buy" | "sell";
    notional?: number;
    leverage?: number;
    min_confidence?: number;
    idempotency_key?: string;
  }) =>
    apiRequest<{
      submitted: boolean;
      reason: string;
      risk_approved: boolean;
      max_allowed_loss: number;
      broker: string | null;
      risk_reason: string | null;
      order: Record<string, unknown> | null;
      trade?: WhopTrade | null;
      idempotency_key?: string;
      account_id?: string | null;
      decision: {
        symbol?: string;
        side?: string;
        confidence?: number;
        entry?: number;
        stop?: number;
        target?: number;
        notional?: number;
        leverage?: number;
        reasons?: string[];
        model?: string;
        generated_at?: string;
        live?: boolean;
        min_confidence?: number;
      } | null;
    }>("/elite/broker/ai-order", {
      method: "POST",
      body: JSON.stringify(payload),
      headers: payload.idempotency_key ? { "Idempotency-Key": payload.idempotency_key } : {},
    }),

  // ----------------------------------------------------------------------
  // Pre-trade recommendations, self-vet, demo trading
  // ----------------------------------------------------------------------
  getRecommendations: (params?: {
    asset_class?: string;
    limit?: number;
    account_id?: string;
    refresh?: boolean;
    include_no_trade?: boolean;
    record?: boolean;
    require_confluence?: boolean;
  }) => {
    const qs = new URLSearchParams();
    if (params?.asset_class) qs.set("asset_class", params.asset_class);
    if (params?.limit !== undefined) qs.set("limit", String(params.limit));
    if (params?.account_id) qs.set("account_id", params.account_id);
    if (params?.refresh) qs.set("refresh", "true");
    if (params?.include_no_trade) qs.set("include_no_trade", "true");
    if (params?.record === false) qs.set("record", "false");
    if (params?.require_confluence) qs.set("require_confluence", "true");
    const q = qs.toString();
    return apiRequest<RecommendationsResponse>(`/elite/recommendations${q ? "?" + q : ""}`);
  },

  getSelfVet: (params?: { samples?: number; refresh?: boolean }) => {
    const qs = new URLSearchParams();
    if (params?.samples !== undefined) qs.set("samples", String(params.samples));
    if (params?.refresh) qs.set("refresh", "true");
    const q = qs.toString();
    return apiRequest<SelfVetResponse>(`/elite/self-vet${q ? "?" + q : ""}`);
  },

  getTrackRecord: (params?: { limit?: number; resolve_pending?: boolean }) => {
    const qs = new URLSearchParams();
    if (params?.limit !== undefined) qs.set("limit", String(params.limit));
    if (params?.resolve_pending === false) qs.set("resolve_pending", "false");
    const q = qs.toString();
    return apiRequest<TrackRecordResponse>(`/elite/track-record${q ? "?" + q : ""}`);
  },

  getBacktest: (params?: {
    samples?: number;
    account_id?: string;
    risk_pct?: number;
    refresh?: boolean;
  }) => {
    const qs = new URLSearchParams();
    if (params?.samples !== undefined) qs.set("samples", String(params.samples));
    if (params?.account_id) qs.set("account_id", params.account_id);
    if (params?.risk_pct !== undefined) qs.set("risk_pct", String(params.risk_pct));
    if (params?.refresh) qs.set("refresh", "true");
    const q = qs.toString();
    return apiRequest<BacktestResponse>(`/elite/backtest${q ? "?" + q : ""}`);
  },

  getNotificationStatus: () =>
    apiRequest<NotificationStatusResponse>("/elite/notifications/status"),

  testNotification: (payload?: { subject?: string; message?: string }) =>
    apiRequest<NotificationDelivery>("/elite/notifications/test", {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }),

  notifyIdeas: (params?: { min_confidence?: number; limit?: number; refresh?: boolean }) => {
    const qs = new URLSearchParams();
    if (params?.min_confidence !== undefined) qs.set("min_confidence", String(params.min_confidence));
    if (params?.limit !== undefined) qs.set("limit", String(params.limit));
    if (params?.refresh) qs.set("refresh", "true");
    const q = qs.toString();
    return apiRequest<NotificationDelivery & { items: number; scanned: number; actionable_count: number }>(
      `/elite/notifications/ideas${q ? "?" + q : ""}`,
      { method: "POST" }
    );
  },

  getDemoAccounts: () =>
    apiRequest<{ count: number; accounts: DemoAccount[] }>("/elite/demo/account"),

  createDemoAccount: (payload: { account_id: string; name?: string; initial_capital?: number }) =>
    apiRequest<{ created: boolean; reason: string | null; account: DemoAccount | null }>(
      "/elite/demo/account",
      { method: "POST", body: JSON.stringify(payload) }
    ),

  submitDemoTrade: (payload: {
    account_id: string;
    symbol: string;
    side?: string;
    quantity?: number;
    risk_pct?: number;
  }) =>
    apiRequest<DemoTradeResponse>("/elite/demo/trade", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getPaperTrades: (accountId: string, limit = 100) =>
    apiRequest<{ account_id: string; count: number; trades: PaperTrade[] }>(
      `/elite/paper/${encodeURIComponent(accountId)}/trades?limit=${limit}`
    ),

  getPaperPositions: (accountId: string) =>
    apiRequest<{ account_id: string; count: number; positions: PaperPosition[] }>(
      `/elite/paper/${encodeURIComponent(accountId)}/positions`
    ),

  closePaperPosition: (accountId: string, positionId: string) =>
    apiRequest<{
      closed: boolean;
      reason: string;
      position_id: string;
      symbol: string;
      side: string;
      quantity: number;
      reference_price: number;
      order: DemoOrder | null;
      account: DemoAccount | null;
    }>(
      `/elite/paper/${encodeURIComponent(accountId)}/positions/${encodeURIComponent(positionId)}/close`,
      { method: "POST" }
    ),

  // ----------------------------------------------------------------------
  // Autopilot: always-on autonomous demo-trading bot
  // ----------------------------------------------------------------------
  getAutopilotStatus: () => apiRequest<AutopilotStatus>("/autopilot/status"),
  startAutopilot: () =>
    apiRequest<AutopilotStatus & { started?: boolean; reason?: string }>("/autopilot/start", { method: "POST" }),
  stopAutopilot: () => apiRequest<AutopilotStatus>("/autopilot/stop", { method: "POST" }),
  runAutopilotCycle: () =>
    apiRequest<{ cycle_id: string; status: string; opened: number; blocked: number; open_positions: number; kill_active: boolean; equity: number }>(
      "/autopilot/cycle",
      { method: "POST" }
    ),
  getAutopilotHistory: (limit = 200) =>
    apiRequest<{ cycles: AutopilotCycle[]; decisions: AutopilotDecision[] }>(`/autopilot/history?limit=${limit}`),
  getAutopilotPerformance: () =>
    apiRequest<{ account_id: string; symbols: AutopilotSymbolPerformance[] }>("/autopilot/performance"),
};

/* ------------------------------------------------------------------ */
/* Pre-trade recommendation / self-vet / demo trading types           */
/* ------------------------------------------------------------------ */
export type PriceLevels = {
  entry: number;
  stop: number;
  target: number;
  risk_per_unit: number;
  reward_per_unit: number;
  rr: number;
};

export type RecommendationSizing = {
  risk_amount: number;
  quantity: number;
  notional: number;
  actual_risk: number;
  capped_by_cash: boolean;
  blocked_reason?: string | null;
};

export type ConfluenceBlock = {
  available: boolean;
  timeframe: string | null;
  trend: "up" | "down" | "flat" | null;
  agrees: boolean | null;
  passed: boolean;
  enforced?: boolean;
  bars: number;
  source: string | null;
  slope_pct?: number | null;
  reason: string;
};

export type Recommendation = {
  symbol: string;
  asset_class: string;
  timeframe: string;
  provider: string;
  side: "long" | "short" | "no_trade";
  signal_side?: "long" | "short" | "no_trade";
  actionable: boolean;
  blocked_by_confluence?: boolean;
  confluence?: ConfluenceBlock | null;
  score: number;
  confidence: number;
  confidence_pct: number;
  last_price: number;
  atr: number | null;
  change_pct: number | null;
  reasons: string[];
  components: Record<string, number>;
  levels: PriceLevels | null;
  sizing: RecommendationSizing | null;
  horizon_bars: number;
  decision_candle_timestamp: string;
  decision_bar_index: number;
  candles: number;
  data_source: string;
};

export type SkippedInstrument = {
  symbol: string;
  asset_class: string;
  provider: string;
  reason: string;
};

export type RecommendationsResponse = {
  generated_at: string;
  live: boolean;
  universe_size: number;
  scanned: number;
  count: number;
  actionable_count: number;
  filtered_by_confluence?: number;
  confluence?: { enabled: boolean; enforced?: boolean; rule: string; measured: number; blocked: number };
  providers: string[];
  equity: number;
  risk_pct: number;
  recommendations: Recommendation[];
  skipped: SkippedInstrument[];
  no_trade: Array<{ symbol: string; score: number; reason: string }>;
  recorded_predictions: number;
  account_id: string;
};

export type SelfVetBand = {
  band: string;
  samples: number | null;
  correct: number | null;
  accuracy_pct: number | null;
  avg_return_pct: number | null;
};

export type SelfVetInstrument = {
  symbol: string;
  asset_class: string;
  samples: number;
  correct: number;
  accuracy_pct: number | null;
  avg_return_pct: number | null;
  long: { samples: number; correct: number };
  short: { samples: number; correct: number };
};

export type SelfVetResponse = {
  generated_at: string;
  window_bars: number;
  universe_size: number;
  evaluated_instruments: number;
  overall: {
    samples: number;
    correct: number;
    wrong: number;
    accuracy_pct: number | null;
    avg_return_pct: number | null;
  };
  confluence?: {
    rule: string;
    measured_rows: number;
    unmeasured_rows: number;
    kept: SelfVetBand;
    filtered: SelfVetBand;
    accuracy_delta_vs_all_pct: number | null;
    kept_vs_filtered_pct: number | null;
    verdict: string;
  };
  by_side?: SelfVetBand[];
  by_confidence: SelfVetBand[];
  by_instrument: SelfVetInstrument[];
  skipped: SkippedInstrument[];
};

/* Backtesting studio */
export type BacktestTrade = {
  symbol: string;
  asset_class: string;
  side: "long" | "short";
  opened_at: string;
  closed_at: string;
  entry: number;
  exit: number;
  stop: number;
  target: number;
  quantity: number;
  outcome: "stop" | "target" | "horizon";
  pnl: number;
  return_pct: number;
  r_multiple: number | null;
  equity_after: number;
};

export type BacktestGroup = {
  asset_class?: string;
  side?: string;
  outcome?: string;
  trades: number;
  wins: number;
  win_rate_pct: number;
  pnl: number;
  avg_return_pct: number;
};

export type BacktestResponse = {
  generated_at: string;
  live: boolean;
  window: {
    samples_per_symbol: number;
    test_points: number;
    start?: string;
    end?: string;
    instruments?: number;
  };
  settings: {
    starting_equity: number;
    risk_pct: number;
    stop_atr_multiple: number;
    target_r_multiple: number;
    refit_stride: number;
    max_train_rows: number;
    long_probability: number;
    short_probability: number;
  };
  model: {
    family: string;
    walk_forward_folds: number;
    neutral_skips?: number;
    training_rows_last_fit: number;
    per_class_models?: string[];
    coefficients?: Record<string, number> | null;
  };
  stats: {
    trades: number;
    wins: number;
    losses: number;
    win_rate_pct: number | null;
    final_equity: number;
    total_return_pct: number;
    avg_trade_pct: number | null;
    avg_win_pct: number | null;
    avg_loss_pct: number | null;
    profit_factor: number | null;
    expectancy_pct: number | null;
    avg_r_multiple: number | null;
    gross_profit: number;
    gross_loss: number;
  };
  max_drawdown_pct: number;
  buy_and_hold: {
    instruments: number;
    return_pct: number | null;
    by_asset_class: Array<{ asset_class: string; instruments: number; return_pct: number }>;
  };
  edge_vs_buy_and_hold_pct?: number | null;
  equity_curve: Array<{ timestamp: string; equity: number }>;
  trades: BacktestTrade[];
  by_asset_class: BacktestGroup[];
  by_side: BacktestGroup[];
  by_outcome: BacktestGroup[];
  skipped: SkippedInstrument[];
  notes: string[];
};

/* Notifications */
export type NotificationChannel = {
  channel: string;
  configured: boolean;
  detail: string;
};

export type NotificationStatusResponse = {
  generated_at: string;
  configured_channels: string[];
  configured_count: number;
  channels: NotificationChannel[];
  note: string;
  last_sent: Record<string, string>;
};

export type NotificationDelivery = {
  event: string;
  attempted: string[];
  delivered: string[];
  failed: Array<{ channel: string; reason: string }>;
  configured_count: number;
  detail: string | null;
  items?: number;
  skipped?: number;
  reason?: string;
};

export type PredictionRow = {
  prediction_id: string;
  symbol: string;
  asset_class: string;
  timeframe: string;
  side: string;
  confidence_pct: number;
  decided_at: string;
  horizon_bars: number;
  entry_close: number | null;
  exit_close: number | null;
  return_pct: number | null;
  status: string;
  correct: boolean | null;
  data_source: string;
  reasons: string[];
};

export type TrackRecordStats = {
  scored: number;
  correct: number;
  wrong: number;
  accuracy_pct: number | null;
  avg_return_pct: number | null;
  avg_confidence_pct: number | null;
  avg_confidence_when_correct_pct: number | null;
  avg_confidence_when_wrong_pct: number | null;
  brier_score: number | null;
};

export type TrackRecordResponse = {
  model_id: string;
  generated_at: string;
  resolution: { checked: number; matured: number; failed: Array<Record<string, unknown>>; instruments: number };
  totals: {
    predictions: number;
    matured: number;
    pending: number;
    insufficient_data: number;
    invalid: number;
    unresolved: number;
  };
  accuracy: TrackRecordStats;
  by_instrument: Array<{ symbol: string } & TrackRecordStats>;
  rows: PredictionRow[];
};

export type DemoAccount = {
  account_id: string;
  name: string;
  status: string;
  cash_balance: number;
  available_balance: number;
  total_equity: number;
  realized_pnl: number;
  unrealized_pnl: number;
  demo?: boolean;
};

export type DemoOrder = {
  order_id: string;
  symbol: string;
  side: string;
  order_type: string;
  quantity: number;
  filled_quantity: number;
  status: string;
  average_fill_price: number | null;
  stop_loss_price: number | null;
  take_profit_price: number | null;
  fee_total: number;
  reject_reason: string | null;
  created_at: string;
};

export type DemoTradeResponse = {
  executed: boolean;
  reason: string;
  pre_trade: Recommendation | null;
  risk: {
    approved: boolean;
    reason: string;
    max_allowed_loss: number;
    proposed_loss: number;
    equity: number;
    risk_pct: number;
  } | null;
  order: DemoOrder | null;
  account?: DemoAccount | null;
};

export type PaperTrade = {
  trade_id: string;
  symbol: string;
  side: string;
  quantity: number;
  entry_price: number;
  exit_price: number;
  gross_pnl: number;
  fees: number;
  net_pnl: number;
  opened_at: string;
  closed_at: string;
  note: string | null;
};

export type PaperPosition = {
  position_id: string;
  symbol: string;
  side: string;
  quantity: number;
  average_entry_price: number;
  current_mark_price: number;
  unrealized_pnl: number;
  stop_loss_price: number | null;
  take_profit_price: number | null;
  opened_at: string;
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

/* ------------------------------------------------------------------ */
/* Autopilot types                                                     */
/* ------------------------------------------------------------------ */
export type AutopilotStatus = {
  running: boolean;
  enabled: boolean;
  account_id: string;
  interval_seconds: number;
  min_confidence: number;
  per_instrument_cap: number;
  max_concurrent_positions: number;
  risk_pct: number;
  daily_drawdown_pct: number;
  kill_active: boolean;
  session_peak_equity: number | null;
  cycles_run: number;
  cycles_ok: number;
  cycles_failed: number;
  last_cycle: string | null;
  last_error: string | null;
};

export type AutopilotCycle = {
  cycle_id: string;
  started_at: string;
  finished_at: string | null;
  status: string;
  note: string | null;
};

export type AutopilotDecision = {
  id: number;
  cycle_id: string;
  ts: string;
  symbol: string;
  asset_class: string | null;
  action: string;
  side: string | null;
  confidence: number | null;
  entry: number | null;
  stop: number | null;
  target: number | null;
  quantity: number | null;
  risk_approved: number;
  risk_reason: string | null;
  order_id: string | null;
  filled: number;
  adaptive_bias: number;
  note: string | null;
};

export type AutopilotSymbolPerformance = {
  symbol: string;
  sample_size: number;
  win_rate: number;
  expectancy: number;
  equity_delta: number;
  deprioritized: boolean;
};

/* ------------------------------------------------------------------ */
/* Whop trading API (server-side Whop credentials only)                 */
/* ------------------------------------------------------------------ */
export type WhopMoney = {
  amount: string;
  currency: string;
  decimals?: number;
  display_decimals?: number;
};

export type WhopMarket = {
  id: string;
  instrument_type: "perpetual" | "spot";
  max_leverage: number | null;
  size_decimals: number;
  price: WhopMoney | null;
  change_24h_percentage: number | null;
  logo_url: string | null;
  volume_24h: WhopMoney | null;
};

export type WhopTrade = {
  id: string;
  account_id: string | null;
  type: "order" | "close" | "deposit" | "withdraw";
  status: "pending" | "processing" | "in_review" | "completed" | "cancelled" | "canceled" | "failed";
  status_detail?: string | null;
  step?: string | null;
  instrument_type?: "perpetual" | "spot" | null;
  market?: string | null;
  side?: "buy" | "sell" | null;
  order_type?: string | null;
  size?: string | null;
  notional?: string | null;
  price?: string | null;
  leverage?: number | null;
  average_price?: string | null;
  amount?: string | null;
  error?: string | null;
  funds_location?: string | null;
  created_at: string;
  completed_at?: string | null;
};

export type WhopPageInfo = {
  has_next_page?: boolean;
  has_previous_page?: boolean;
  start_cursor?: string | null;
  end_cursor?: string | null;
};

export type WhopDepositResponse = {
  account_id?: string | null;
  amount?: string | null;
  hosted_url?: string | null;
  methods?: Record<string, any>;
};

export type WhopConfig = {
  environment: "sandbox" | "production";
  api_version_date: string;
  api_base_url: string;
  platform_account_id: string;
  api_key_configured: boolean;
};

export type WhopSignupResponse = {
  owner_key: string;
  external_id: string;
  account: Record<string, any>;
  summary?: WhopAccountSummary;
  created: boolean;
};

export type WhopAccountSummary = {
  account_id?: string | null;
  email?: string | null;
  title?: string | null;
  equity: number | null;
  wallet_balance?: number | null;
  withdrawable: number | null;
  margin_used: number | null;
  position_notional: number | null;
  depositable: number | null;
  positions: Array<{
    position_id?: string | null;
    symbol?: string | null;
    side?: string | null;
    quantity?: string | null;
    entry_price?: number | null;
    position_value?: number | null;
    unrealized_pnl?: number | null;
  }>;
  spot_holdings: any[];
  trading_provider?: string | null;
  wallet_id?: string | null;
  capabilities?: Record<string, string>;
  required_actions?: Array<{ action?: string; status?: string; title?: string; cta?: string }>;
};

export type WhopReadiness = {
  has_account: boolean;
  equity: number;
  funded: boolean;
  verification_required: boolean;
  verification_url: string | null;
  ready_to_trade: boolean;
  steps: Array<{ key: string; label: string; done: boolean; cta?: string | null }>;
};

export type WhopBrokerAccount = {
  venue: "whop";
  configured: boolean;
  environment: "sandbox" | "production";
  api_version_date: string;
  api_base_url: string;
  platform_account_id: string;
  has_account: boolean;
  account_id?: string | null;
  summary?: WhopAccountSummary | null;
  fees?: Record<string, any> | null;
  readiness?: WhopReadiness | null;
  provision_error?: string | null;
};

export function newIdempotencyKey(prefix = "atlas"): string {
  const rand =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `${Date.now()}_${Math.random().toString(36).slice(2)}`;
  return `${prefix}_${rand}`;
}

async function whopRequest<T>(
  path: string,
  options: RequestInit = {},
  idempotencyKey?: string
): Promise<T> {
  const authHeaders = await getAuthHeaders();
  const owner = whopOwnerKey();
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...authHeaders,
    ...(owner ? { "X-Whop-Owner": owner } : {}),
    ...(idempotencyKey ? { "Idempotency-Key": idempotencyKey } : {}),
    ...(options.headers as Record<string, string> | undefined),
  };
  const response = await fetch(`${API_BASE}/whop${path}`, { ...options, headers });
  if (!response.ok) {
    const text = await response.text().catch(() => "");
    let message = `Whop request failed ${response.status}`;
    try {
      const parsed = JSON.parse(text);
      const detail = parsed?.detail;
      if (typeof detail === "string") message = detail;
      else if (Array.isArray(detail)) message = detail.map((d: any) => d?.msg || "invalid input").join("; ");
    } catch {
      if (text) message = text.slice(0, 400);
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export const whopApi = {
  getConfig: () => whopRequest<WhopConfig>("/config"),
  signup: (body: { email?: string; title?: string } = {}) =>
    whopRequest<WhopSignupResponse>("/signup", { method: "POST", body: JSON.stringify(body) }),
  getAccount: () => whopRequest<{ owner_key: string; account_id: string; account: Record<string, any>; summary?: WhopAccountSummary }>("/account"),
  getFees: () => whopRequest<Record<string, any>>("/account/fees"),
  createDeposit: (body: { amount?: number; currency?: "usd" | "cad" | "mxn" }, idempotencyKey?: string) =>
    whopRequest<WhopDepositResponse>("/deposits", { method: "POST", body: JSON.stringify(body) }, idempotencyKey),
  listMarkets: (params: {
    instrument_type?: "perpetual" | "spot";
    first?: number;
    after?: string;
    q?: string;
  } = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    });
    return whopRequest<{ data: WhopMarket[]; page_info?: WhopPageInfo }>(
      `/markets${qs.toString() ? `?${qs.toString()}` : ""}`
    );
  },
  createTrade: (body: Record<string, any>, idempotencyKey?: string) =>
    whopRequest<{ trade: WhopTrade; idempotency_key: string }>(
      "/trades",
      { method: "POST", body: JSON.stringify(body) },
      idempotencyKey
    ),
  listTrades: (params: { status?: string; first?: number; after?: string } = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    });
    return whopRequest<{ data: WhopTrade[]; page_info?: WhopPageInfo }>(
      `/trades${qs.toString() ? `?${qs.toString()}` : ""}`
    );
  },
  getTrade: (tradeId: string) => whopRequest<WhopTrade>(`/trades/${encodeURIComponent(tradeId)}`),
  cancelTrade: (tradeId: string, idempotencyKey?: string) =>
    whopRequest<{ trade: WhopTrade; idempotency_key: string }>(
      `/trades/${encodeURIComponent(tradeId)}/cancel`,
      { method: "POST", body: "{}" },
      idempotencyKey
    ),
};
