// ATLAS Application State Context
// Manages connection state, health data, and global application state

import { createContext, useContext, useEffect, useState, useCallback } from "react";
import { wsService } from "./services/websocket";
import { api } from "./services/api";
import type { HealthResponse, ConnectionState } from "./types";

interface AppStateContextType {
  connection: ConnectionState;
  health: HealthResponse | null;
  isLoading: boolean;
  error: string | null;
  apiReachable: boolean;
  reconnect: () => void;
  refreshHealth: () => Promise<void>;
}

const AppStateContext = createContext<AppStateContextType | undefined>(
  undefined
);

export function AppStateProvider({ children }: { children: React.ReactNode }) {
  const [connection, setConnection] = useState<ConnectionState>({
    connected: false,
    lastConnected: null,
    reconnectAttempts: 0,
  });
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [apiReachable, setApiReachable] = useState(false);

  const refreshHealth = useCallback(async () => {
    try {
      setIsLoading(true);
      const h = await api.getHealth();
      setHealth(h);
      setApiReachable(true);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to connect to backend");
      setHealth(null);
      setApiReachable(false);
    } finally {
      setIsLoading(false);
    }
  }, []);

  const reconnect = useCallback(() => {
    wsService.connect();
  }, []);

  useEffect(() => {
    // Initial connection
    wsService.connect();
    refreshHealth();

    // Health polling every 10 seconds
    const healthInterval = setInterval(refreshHealth, 10000);

    // WebSocket message handler
    const unsubscribeMessages = wsService.onMessage((data: any) => {
      if (data.type === "health") {
        setHealth(data.data as HealthResponse);
      }
    });

    // WebSocket connection change handler
    const unsubscribeConnection = wsService.onConnectionChange((connected) => {
      setConnection((prev) => ({
        connected,
        lastConnected: connected ? new Date().toISOString() : prev.lastConnected,
        reconnectAttempts: connected ? 0 : prev.reconnectAttempts + 1,
      }));
    });

    return () => {
      clearInterval(healthInterval);
      unsubscribeMessages();
      unsubscribeConnection();
      wsService.disconnect();
    };
  }, [refreshHealth]);

  return (
    <AppStateContext.Provider value={{
      connection,
      health,
      isLoading,
      error,
      apiReachable,
      reconnect,
      refreshHealth,
    }}>
      {children}
    </AppStateContext.Provider>
  );
}

export function useAppState() {
  const context = useContext(AppStateContext);
  if (!context) {
    throw new Error("useAppState must be used within an AppStateProvider");
  }
  return context;
}
