// ATLAS Application Main App Component
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { Sidebar } from "./components/Sidebar";
import { Header } from "./components/Header";
import { ProtectedRoute } from "./components/ProtectedRoute";
import { AppStateProvider } from "./store";
import { AuthProvider } from "./contexts/AuthContext";
import { CommandCenterPage } from "./pages/CommandCenterPage";
import { AutopilotPage } from "./pages/AutopilotPage";
import { MarketObservatoryPage } from "./pages/MarketObservatoryPage";
import { AiIntelligencePage } from "./pages/AiIntelligencePage";
import { OpportunityScannerPage } from "./pages/OpportunityScannerPage";
import { TraderProfilePage } from "./pages/TraderProfilePage";
import { EconomicCalendarPage } from "./pages/EconomicCalendarPage";
import { AlertsPage } from "./pages/AlertsPage";
import { ResearchLabPage } from "./pages/ResearchLabPage";
import { PortfolioPage } from "./pages/PortfolioPage";
import { RiskCommandPage } from "./pages/RiskCommandPage";
import { TradeDeskPage } from "./pages/TradeDeskPage";
import { ScreenerPage } from "./pages/ScreenerPage";
import { AgentAssistantPage } from "./pages/AgentAssistantPage";
import { TerminalOverviewPage } from "./pages/TerminalOverviewPage";
import { TradeIdeasPage } from "./pages/TradeIdeasPage";
import { BacktestPage } from "./pages/BacktestPage";
import { TrackRecordPage } from "./pages/TrackRecordPage";
import { ExecutionMonitorPage } from "./pages/ExecutionMonitorPage";
import { InfrastructurePage } from "./pages/InfrastructurePage";
import { DataLedgerPage } from "./pages/DataLedgerPage";
import { ReportsEvidencePage } from "./pages/ReportsEvidencePage";
import { SettingsPage } from "./pages/SettingsPage";
import { NotFoundPage } from "./pages/NotFoundPage";
import { LoginPage } from "./pages/LoginPage";
import { SignUpPage } from "./pages/SignUpPage";

function AppShell() {
  return (
    <ProtectedRoute>
      <AppStateProvider>
        <div className="min-h-screen bg-navy-900 text-foreground">
          <div className="flex min-h-screen">
            <Sidebar />
            <div className="flex min-w-0 flex-1 flex-col">
              <Header />
              <main className="flex-1 overflow-y-auto px-4 py-6 md:px-6 xl:px-8">
                <div className="mx-auto w-full max-w-[1680px] fade-up">
                  <Routes>
                    <Route path="/" element={<CommandCenterPage />} />
                    <Route path="/autopilot" element={<AutopilotPage />} />
                    <Route path="/market" element={<MarketObservatoryPage />} />
                    <Route path="/ai" element={<AiIntelligencePage />} />
                    <Route path="/opportunities" element={<OpportunityScannerPage />} />
                    <Route path="/profile" element={<TraderProfilePage />} />
                    <Route path="/calendar" element={<EconomicCalendarPage />} />
                    <Route path="/alerts" element={<AlertsPage />} />
                    <Route path="/research" element={<ResearchLabPage />} />
                    <Route path="/portfolio" element={<PortfolioPage />} />
                    <Route path="/risk" element={<RiskCommandPage />} />
                    <Route path="/trade" element={<TradeDeskPage />} />
                    <Route path="/whop" element={<Navigate to="/trade" replace />} />
                    <Route path="/ideas" element={<TradeIdeasPage />} />
                    <Route path="/backtest" element={<BacktestPage />} />
                    <Route path="/track-record" element={<TrackRecordPage />} />
                    <Route path="/screener" element={<ScreenerPage />} />
                    <Route path="/agent" element={<AgentAssistantPage />} />
                    <Route path="/terminal" element={<TerminalOverviewPage />} />
                    <Route path="/execution" element={<ExecutionMonitorPage />} />
                    <Route path="/infrastructure" element={<InfrastructurePage />} />
                    <Route path="/data" element={<DataLedgerPage />} />
                    <Route path="/reports" element={<ReportsEvidencePage />} />
                    <Route path="/settings" element={<SettingsPage />} />
                    <Route path="*" element={<NotFoundPage />} />
                  </Routes>
                </div>
              </main>
            </div>
          </div>
        </div>
      </AppStateProvider>
    </ProtectedRoute>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route path="/signup" element={<SignUpPage />} />
          <Route path="/*" element={<AppShell />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  );
}
