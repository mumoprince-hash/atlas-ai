// ATLAS Application TypeScript Types
// All types mirror the backend API response shapes

export interface HealthResponse {
  status: string;
  version: string;
  services: Record<string, string>;
  timestamp: string;
}

export interface SessionResponse {
  session_id: string;
  account_id: string;
  status: string;
  created_at: string;
}

export interface CycleResponse {
  cycle_id: string;
  session_id: string;
  symbol: string;
  status: string;
  reason: string | null;
  prediction_id: string | null;
  execution_id: string | null;
  order_id: string | null;
}

export interface AccountSummary {
  account_id: string;
  name: string;
  status: string;
  total_equity: number;
  cash_balance: number;
  available_balance: number;
  realized_pnl: number;
  unrealized_pnl: number;
}

export interface PositionSummary {
  position_id: string;
  symbol: string;
  side: string;
  quantity: number;
  average_entry_price: number;
  current_mark_price: number;
  unrealized_pnl: number;
  status: string;
}

export interface RiskReportResponse {
  session_id: string;
  account_id: string;
  total_equity: number;
  var_95: number | null;
  var_99: number | null;
  max_drawdown: number;
  concentration_risk: number;
  correlation_risk: number | null;
  overall_risk_score: number;
  timestamp: string;
}

export interface ExecutionResponse {
  execution_id: string;
  proposal_id: string;
  status: string;
  order_id: string | null;
  risk_approved: boolean | null;
  risk_reason: string | null;
  rejection_reason: string | null;
}

export interface OrderProposalRequest {
  account_id: string;
  symbol: string;
  side: "buy" | "sell";
  quantity: number;
  order_type?: "market" | "limit";
  reference_price: number;
  stop_loss_price: number;
  take_profit_price?: number;
  limit_price?: number;
  prediction_id?: string | null;
  rationale?: string;
}

export interface EvidenceListItem {
  artifact_id: string;
  artifact_type: string;
  created_at: number;
  storage_path: string;
}

export interface EvidenceVerifyResponse {
  valid: boolean;
  error: string | null;
}

export interface UnifiedSnapshot {
  session_id: string;
  instruments: string[];
  timeframe: string;
  period_start: string;
  period_end: string;
  risk_metrics: Record<string, unknown>;
  execution_metrics: Record<string, unknown>;
  prediction_metrics: Record<string, unknown>;
  strategy_metrics: Record<string, unknown>;
  regime_metrics: Record<string, unknown>;
  generated_at: string;
  partial: boolean;
}

export interface ConnectionState {
  connected: boolean;
  lastConnected: string | null;
  reconnectAttempts: number;
}

// M4.6 Market Observatory types

export interface InstrumentSummary {
  canonical_id: string;
  symbol: string;
  asset_class: string;
  base_currency: string | null;
  quote_currency: string | null;
  exchange: string | null;
  venue: string | null;
  status: string;
  description: string;
  provider_ids: Record<string, string>;
}

export interface InstrumentsResponse {
  instruments: InstrumentSummary[];
  provider: string;
  total: number;
}

export interface MarketCandle {
  open_time: string;
  close_time: string;
  open: string;
  high: string;
  low: string;
  close: string;
  volume: string;
  is_complete: boolean;
  source: string;
}

export interface MarketCandlesResponse {
  instrument_id: string;
  timeframe: string;
  candles: MarketCandle[];
  total: number;
}

export interface MarketOverview {
  instrument_id: string;
  symbol: string;
  last_price: string | null;
  bid: string | null;
  ask: string | null;
  change_24h: string | null;
  change_24h_pct: string | null;
  high_24h: string | null;
  low_24h: string | null;
  volume_24h: string | null;
  source: string;
  last_update: string | null;
  data_freshness: string;
  quality_flags: string[];
}

export interface MarketOverviewResponse {
  overview: MarketOverview;
}

export interface MarketWatchlistItem {
  account_id?: string;
  instrument_id: string;
  symbol: string;
  asset_class: string;
  added_at: string;
}

export interface MarketWatchlistResponse {
  watchlist: MarketWatchlistItem[];
  total: number;
}

export interface MarketDataQuality {
  provider: string;
  provider_availability: string;
  overall_status: string;
  data_freshness: string | null;
  missing_candle_count: number;
  unresolved_gap_count: number;
  invalid_candle_count: number;
  latest_candle: string | null;
  diagnostic_reason: string | null;
  assessment_timestamp: string | null;
}

export interface TickerUpdate {
  type: string;
  instrument_id: string | null;
  data: Record<string, unknown>;
}

export interface WatchlistState {
  items: MarketWatchlistItem[];
  add: (item: MarketWatchlistItem) => void;
  remove: (instrumentId: string) => void;
  contains: (instrumentId: string) => boolean;
}
