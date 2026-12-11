// ATLAS Application Header / Top Bar
import { useEffect, useMemo, useState } from "react";
import { useLocation, NavLink } from "react-router-dom";
import { Bell, RefreshCw, Search, Shield, Menu, X, Wifi, WifiOff, Clock, Sun, Moon, LogOut } from "lucide-react";
import { useAppState } from "../store";
import { useAuth } from "../contexts/AuthContext";
import { cn } from "../lib/utils";

const ROUTE_TITLES: Record<string, { title: string; section: string }> = {
  "/": { title: "Command Center", section: "Operations" },
  "/market": { title: "Market Observatory", section: "Markets" },
  "/ai": { title: "AI Intelligence", section: "Intelligence" },
  "/research": { title: "Research Laboratory", section: "Research" },
  "/portfolio": { title: "Portfolio & Positions", section: "Portfolio" },
  "/risk": { title: "Risk Command Center", section: "Risk" },
  "/trade": { title: "Trade Desk", section: "Execution" },
  "/execution": { title: "Execution Monitor", section: "Execution" },
  "/infrastructure": { title: "Infrastructure & Services", section: "System" },
  "/data": { title: "Data & Ledger", section: "Data" },
  "/reports": { title: "Reports & Evidence", section: "Analytics" },
  "/settings": { title: "Settings", section: "System" },
};

const MOBILE_NAV = [
  { label: "Command Center", path: "/" },
  { label: "Market Observatory", path: "/market" },
  { label: "AI Intelligence", path: "/ai" },
  { label: "Research Laboratory", path: "/research" },
  { label: "Portfolio & Positions", path: "/portfolio" },
  { label: "Risk Command Center", path: "/risk" },
  { label: "Trade Desk", path: "/trade" },
  { label: "Execution Monitor", path: "/execution" },
  { label: "Infrastructure & Services", path: "/infrastructure" },
  { label: "Data & Ledger", path: "/data" },
  { label: "Reports & Evidence", path: "/reports" },
  { label: "Settings", path: "/settings" },
];

export function Header() {
  const { connection, health, refreshHealth, isLoading, apiReachable } = useAppState();
  const { user, signOut } = useAuth();
  const location = useLocation();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [theme, setTheme] = useState<"dark" | "light">(() => (localStorage.getItem("atlas-theme") as "light" | "dark") || "dark");

  const displayName =
    (user?.user_metadata?.full_name as string | undefined)?.trim() ||
    user?.email?.split("@")[0] ||
    "Operator";
  const displayEmail = user?.email ?? "Local session";
  const initials = displayName
    .split(" ")
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase() ?? "")
    .join("") || "OP";

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("atlas-theme", theme);
  }, [theme]);

  const meta = ROUTE_TITLES[location.pathname] ?? { title: "ATLAS", section: "Workspace" };
  const lastUpdate = useMemo(() => {
    if (!health?.timestamp) return null;
    const d = new Date(health.timestamp);
    return Number.isNaN(d.getTime()) ? null : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }, [health?.timestamp]);

  return (
    <>
      <header className="sticky top-0 z-40 border-b border-white/[0.06] bg-[#0b101a]/80 backdrop-blur-xl">
        <div className="flex h-16 items-center justify-between gap-4 px-4 md:px-6 xl:px-8">
          <div className="flex min-w-0 items-center gap-4">
            <button
              className="inline-flex rounded-lg p-2 text-muted-foreground hover:bg-white/[0.04] hover:text-foreground md:hidden"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={20} />
            </button>
            <div className="min-w-0">
              <div className="flex items-center gap-2 text-[11px] uppercase tracking-[0.16em] text-muted-foreground">
                <span>{meta.section}</span>
                <span className="text-muted-foreground/40">/</span>
                <span className="text-slate-300">{meta.title}</span>
              </div>
              <div className="truncate text-sm font-medium text-foreground md:text-[15px]">{meta.title}</div>
            </div>
          </div>

          <div className="hidden flex-1 items-center justify-center px-6 lg:flex">
            <div className="relative w-full max-w-md">
              <Search size={15} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" />
              <input
                type="search"
                placeholder="Search instruments, accounts, reports..."
                className="h-9 w-full rounded-xl border border-white/[0.07] bg-white/[0.03] pl-9 pr-3 text-sm text-foreground placeholder:text-muted-foreground/70 outline-none transition focus:border-electric-blue/40 focus:bg-white/[0.05]"
              />
            </div>
          </div>

          <div className="flex items-center gap-2 md:gap-3">
            <div className="hidden items-center gap-2 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-1.5 text-xs text-muted-foreground xl:flex">
              <Shield size={14} className="text-electric-blue" />
              <span className="font-medium text-slate-300">Paper Mode</span>
              <span className="h-1 w-1 rounded-full bg-muted-foreground/40" />
              <span>RiskGate Active</span>
            </div>

            <div className={cn(
              "hidden items-center gap-2 rounded-xl border px-3 py-1.5 text-xs font-medium sm:flex",
              apiReachable
                ? "border-emerald-500/20 bg-emerald-500/[0.06] text-emerald-300"
                : "border-red-500/20 bg-red-500/[0.06] text-red-300"
            )}>
              {apiReachable ? <Wifi size={14} /> : <WifiOff size={14} />}
              <span>{apiReachable ? "API Connected" : "API Offline"}</span>
            </div>

            <div className={cn(
              "hidden items-center gap-2 rounded-xl border px-3 py-1.5 text-xs font-medium lg:flex",
              connection.connected
                ? "border-white/[0.08] bg-white/[0.02] text-slate-300"
                : "border-amber-500/20 bg-amber-500/[0.06] text-amber-300"
            )}>
              <span className={cn("h-1.5 w-1.5 rounded-full", connection.connected ? "bg-emerald-400" : "bg-amber-400")} />
              <span>{connection.connected ? "WS Live" : "WS Offline"}</span>
            </div>

            {lastUpdate && (
              <div className="hidden items-center gap-1.5 text-xs text-muted-foreground 2xl:flex">
                <Clock size={13} />
                <span className="mono">{lastUpdate}</span>
              </div>
            )}

            <button
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              className="inline-flex h-9 w-9 items-center justify-center rounded-xl border border-white/[0.06] bg-white/[0.02] text-muted-foreground transition hover:bg-white/[0.05] hover:text-foreground"
              title={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              aria-label="Toggle theme"
            >
              {theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}
            </button>

            <button
              onClick={() => void refreshHealth()}
              className="inline-flex h-9 w-9 items-center justify-center rounded-xl border border-white/[0.06] bg-white/[0.02] text-muted-foreground transition hover:bg-white/[0.05] hover:text-foreground"
              title="Refresh system status"
              aria-label="Refresh system status"
            >
              <RefreshCw size={16} className={cn(isLoading && "animate-spin")} />
            </button>

            <button
              className="relative inline-flex h-9 w-9 items-center justify-center rounded-xl border border-white/[0.06] bg-white/[0.02] text-muted-foreground transition hover:bg-white/[0.05] hover:text-foreground"
              title="Notifications"
              aria-label="Notifications"
            >
              <Bell size={16} />
              <span className="absolute right-2 top-2 h-1.5 w-1.5 rounded-full bg-electric-blue" />
            </button>

            <div className="hidden h-9 items-center gap-2 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 md:flex" title={displayEmail}>
              <div className="flex h-6 w-6 items-center justify-center rounded-full bg-gradient-to-br from-electric-blue/70 to-blue-600 text-[10px] font-semibold text-white">{initials}</div>
              <span className="max-w-[140px] truncate text-sm text-slate-200">{displayName}</span>
            </div>

            <button
              onClick={() => void signOut()}
              className="inline-flex h-9 items-center justify-center gap-2 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 text-sm text-muted-foreground transition hover:bg-white/[0.05] hover:text-foreground"
              title="Sign out"
              aria-label="Sign out"
            >
              <LogOut size={15} />
              <span className="hidden xl:inline">Sign out</span>
            </button>
          </div>
        </div>
      </header>

      {/* Mobile nav */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 md:hidden">
          <div className="absolute inset-0 bg-black/60 backdrop-blur-sm" onClick={() => setMobileOpen(false)} />
          <div className="absolute inset-y-0 left-0 w-[300px] border-r border-white/[0.08] bg-[#0a0f19] p-4">
            <div className="mb-6 flex items-center justify-between">
              <div className="flex items-center gap-3">
                <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-electric-blue/90 to-blue-600 text-navy-950 font-bold">A</div>
                <span className="text-sm font-semibold tracking-[0.18em]">ATLAS</span>
              </div>
              <button onClick={() => setMobileOpen(false)} className="rounded-lg p-2 text-muted-foreground hover:bg-white/[0.05]"><X size={18} /></button>
            </div>
            <nav className="space-y-1">
              {MOBILE_NAV.map((item) => (
                <NavLink
                  key={item.path}
                  to={item.path}
                  end={item.path === "/"}
                  onClick={() => setMobileOpen(false)}
                  className={({ isActive }) => cn(
                    "block rounded-xl px-3 py-2.5 text-sm font-medium",
                    isActive ? "bg-electric-blue/[0.10] text-foreground" : "text-muted-foreground hover:bg-white/[0.04] hover:text-foreground"
                  )}
                >
                  {item.label}
                </NavLink>
              ))}
            </nav>
            <div className="mt-6 border-t border-white/[0.08] pt-4">
              <div className="mb-3 px-1">
                <div className="text-sm font-medium text-foreground">{displayName}</div>
                <div className="text-xs text-muted-foreground truncate">{displayEmail}</div>
              </div>
              <button
                onClick={() => { void signOut(); setMobileOpen(false); }}
                className="flex w-full items-center gap-2 rounded-xl px-3 py-2.5 text-sm font-medium text-muted-foreground hover:bg-white/[0.04] hover:text-foreground"
              >
                <LogOut size={16} />
                <span>Sign out</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
