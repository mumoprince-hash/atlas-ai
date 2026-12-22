// ATLAS Application WebSocket Service
// Manages real-time connection to the backend for live updates



function defaultWsBase(): string {
  if (import.meta.env.VITE_WS_BASE) return import.meta.env.VITE_WS_BASE as string;
  // Mirror the HTTP API base: in dev the page is served from 5173 and the API
  // lives on 8000, so a same-origin socket would point at the dev server and
  // never connect. Keep both transports on the same host.
  if (import.meta.env.VITE_API_BASE) {
    return (import.meta.env.VITE_API_BASE as string).replace(/^http/, "ws");
  }
  if (typeof window !== "undefined" && window.location?.port === "5173") {
    return "ws://127.0.0.1:8000";
  }
  if (typeof window !== "undefined" && window.location?.host) {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}`;
  }
  return "ws://127.0.0.1:8000";
}

const WS_BASE = defaultWsBase();
const MARKET_WS_BASE = `${WS_BASE}/ws/market`;

type MessageHandler = (data: unknown) => void;
type ConnectionHandler = (connected: boolean) => void;

interface MarketSubscription {
  instrumentId: string;
  channel: string;
}

export class WebSocketService {
  private ws: WebSocket | null = null;
  private marketWs: WebSocket | null = null;
  private url: string;
  private marketUrl: string;
  private reconnectAttempts = 0;
  private maxReconnectAttempts = 10;
  private reconnectDelay = 1000;
  private messageHandlers = new Set<MessageHandler>();
  private connectionHandlers = new Set<ConnectionHandler>();
  private heartbeatInterval: number | null = null;
  private manualDisconnect = false;
  private marketMessageHandlers = new Set<MessageHandler>();
  private marketConnectionHandlers = new Set<ConnectionHandler>();
  private marketSubscriptions = new Map<string, MarketSubscription>();
  private marketReconnectAttempts = 0;
  private marketManualDisconnect = false;

  constructor() {
    this.url = `${WS_BASE}/ws`;
    this.marketUrl = MARKET_WS_BASE;
  }

  // System WebSocket (health, general)
  connect(): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      return;
    }

    this.manualDisconnect = false;

    try {
      this.ws = new WebSocket(this.url);

      this.ws.onopen = () => {
        this.reconnectAttempts = 0;
        this.reconnectDelay = 1000;
        this.connectionHandlers.forEach((h) => h(true));
        this.startHeartbeat();
      };

      this.ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          this.messageHandlers.forEach((h) => h(data));
        } catch {
          // Ignore malformed messages
        }
      };

      this.ws.onclose = () => {
        this.ws = null;
        this.stopHeartbeat();
        this.connectionHandlers.forEach((h) => h(false));

        if (!this.manualDisconnect && this.reconnectAttempts < this.maxReconnectAttempts) {
          this.reconnectAttempts++;
          setTimeout(() => this.connect(), this.reconnectDelay);
          this.reconnectDelay = Math.min(this.reconnectDelay * 1.5, 30000);
        }
      };

      this.ws.onerror = () => {
        // Errors typically lead to onclose, so we handle cleanup there
      };
    } catch {
      this.connectionHandlers.forEach((h) => h(false));
    }
  }

  disconnect(): void {
    this.manualDisconnect = true;
    this.stopHeartbeat();
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.connectionHandlers.forEach((h) => h(false));
  }

  send(message: unknown): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(message));
    }
  }

  onMessage(handler: MessageHandler): () => void {
    this.messageHandlers.add(handler);
    return () => this.messageHandlers.delete(handler);
  }

  onConnectionChange(handler: ConnectionHandler): () => void {
    this.connectionHandlers.add(handler);
    return () => this.connectionHandlers.delete(handler);
  }

  isConnected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }

  private startHeartbeat(): void {
    this.stopHeartbeat();
    this.heartbeatInterval = window.setInterval(() => {
      if (this.ws?.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ type: "ping" }));
      }
    }, 30000);
  }

  private stopHeartbeat(): void {
    if (this.heartbeatInterval !== null) {
      clearInterval(this.heartbeatInterval);
      this.heartbeatInterval = null;
    }
  }

  // Market WebSocket (live ticker data)
  connectMarket(): void {
    if (this.marketWs?.readyState === WebSocket.OPEN) {
      return;
    }

    this.marketManualDisconnect = false;

    try {
      this.marketWs = new WebSocket(this.marketUrl);

      this.marketWs.onopen = () => {
        this.marketReconnectAttempts = 0;
        this.reconnectDelay = 1000;
        this.marketConnectionHandlers.forEach((h) => h(true));
        // Re-subscribe to all instruments on reconnect
        this.marketSubscriptions.forEach((sub) => {
          this.subscribeMarket(sub.instrumentId, sub.channel);
        });
      };

      this.marketWs.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          this.marketMessageHandlers.forEach((h) => h(data));
        } catch {
          // Ignore malformed messages
        }
      };

      this.marketWs.onclose = () => {
        this.marketWs = null;

        this.marketConnectionHandlers.forEach((h) => h(false));

        if (!this.marketManualDisconnect && this.marketReconnectAttempts < this.maxReconnectAttempts) {
          this.marketReconnectAttempts++;
          setTimeout(() => this.connectMarket(), this.reconnectDelay);
          this.reconnectDelay = Math.min(this.reconnectDelay * 1.5, 30000);
        }
      };

      this.marketWs.onerror = () => {
        // Errors typically lead to onclose
      };
    } catch {
      this.marketConnectionHandlers.forEach((h) => h(false));
    }
  }

  disconnectMarket(): void {
    this.marketManualDisconnect = true;
    if (this.marketWs) {
      this.marketWs.close();
      this.marketWs = null;
    }
    this.marketConnectionHandlers.forEach((h) => h(false));
    this.marketSubscriptions.clear();
  }

  sendMarket(message: unknown): void {
    if (this.marketWs?.readyState === WebSocket.OPEN) {
      this.marketWs.send(JSON.stringify(message));
    }
  }

  onMarketMessage(handler: MessageHandler): () => void {
    this.marketMessageHandlers.add(handler);
    return () => this.marketMessageHandlers.delete(handler);
  }

  onMarketConnectionChange(handler: ConnectionHandler): () => void {
    this.marketConnectionHandlers.add(handler);
    return () => this.marketConnectionHandlers.delete(handler);
  }

  isMarketConnected(): boolean {
    return this.marketWs?.readyState === WebSocket.OPEN;
  }

  subscribeMarket(instrumentId: string, channel: string = "ticker"): void {
    const key = `${instrumentId}:${channel}`;
    if (this.marketSubscriptions.has(key)) {
      return; // already subscribed
    }
    this.marketSubscriptions.set(key, { instrumentId, channel });
    this.sendMarket({ action: "subscribe", instrument_id: instrumentId, channel });
  }

  unsubscribeMarket(instrumentId: string, channel: string = "ticker"): void {
    const key = `${instrumentId}:${channel}`;
    this.marketSubscriptions.delete(key);
    this.sendMarket({ action: "unsubscribe", instrument_id: instrumentId, channel });
  }

  getMarketSubscriptions(): MarketSubscription[] {
    return Array.from(this.marketSubscriptions.values());
  }
}

export const wsService = new WebSocketService();
