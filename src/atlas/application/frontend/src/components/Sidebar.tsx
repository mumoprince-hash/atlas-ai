// ATLAS Application Sidebar Navigation
import { useState } from "react";
import { NavLink } from "react-router-dom";
import {
  LayoutDashboard, LineChart, BrainCircuit, Target, User, Calendar, Bell, BookOpen, FlaskConical, Briefcase,
  Shield, ArrowLeftRight, Activity, Server, Database, FileText, Settings,
  PanelLeftClose, PanelLeftOpen, Radio, Terminal, Filter, Bot,
} from "lucide-react";
import { cn } from "../lib/utils";
import { useAppState } from "../store";

const NAV_ITEMS = [
  { label: "Command Center", icon: LayoutDashboard, path: "/" },
  { label: "Terminal Overview", icon: Terminal, path: "/terminal" },
  { label: "Market Observatory", icon: LineChart, path: "/market" },
  { label: "Market Screener", icon: Filter, path: "/screener" },
  { label: "AI Intelligence", icon: BrainCircuit, path: "/ai" },
  { label: "Strategy Agent", icon: Bot, path: "/agent" },
  { label: "Opportunity Scanner", icon: Target, path: "/opportunities" },
  { label: "Trader Profile", icon: User, path: "/profile" },
  { label: "Economic Calendar", icon: Calendar, path: "/calendar" },
  { label: "Alerts", icon: Bell, path: "/alerts" },
  { label: "Trade Journal", icon: BookOpen, path: "/journal" },
  { label: "Research Laboratory", icon: FlaskConical, path: "/research" },
  { label: "Portfolio & Positions", icon: Briefcase, path: "/portfolio" },
  { label: "Risk Command Center", icon: Shield, path: "/risk" },
  { label: "Trade Desk", icon: ArrowLeftRight, path: "/trade" },
  { label: "Execution Monitor", icon: Activity, path: "/execution" },
  { label: "Infrastructure & Services", icon: Server, path: "/infrastructure" },
  { label: "Data & Ledger", icon: Database, path: "/data" },
  { label: "Reports & Evidence", icon: FileText, path: "/reports" },
  { label: "Settings", icon: Settings, path: "/settings" },
];

export function Sidebar() {
  const [collapsed, setCollapsed] = useState(false);
  const { connection, apiReachable } = useAppState();

  return (
    <aside
      className={cn(
        "sticky top-0 hidden h-screen shrink-0 border-r border-white/[0.06] bg-[#0a0f19]/95 backdrop-blur md:flex md:flex-col",
        collapsed ? "w-[76px]" : "w-[272px]"
      )}
    >
      <div className="flex h-16 items-center justify-between border-b border-white/[0.06] px-4">
        <div className="flex items-center gap-3 overflow-hidden">
          <div className="relative flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-electric-blue/90 to-blue-600 text-navy-950 shadow-glow">
            <span className="text-sm font-bold tracking-tight">A</span>
            <span className="absolute inset-0 rounded-xl ring-1 ring-white/20" />
          </div>
          {!collapsed && (
            <div className="min-w-0">
              <div className="text-sm font-semibold tracking-[0.18em] text-foreground">ATLAS</div>
              <div className="text-[10px] uppercase tracking-[0.2em] text-muted-foreground">Trading Intelligence</div>
            </div>
          )}
        </div>
        <button
          onClick={() => setCollapsed((v) => !v)}
          className="rounded-lg p-2 text-muted-foreground transition-colors hover:bg-white/[0.04] hover:text-foreground"
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {collapsed ? <PanelLeftOpen size={18} /> : <PanelLeftClose size={18} />}
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-3 py-4">
        <div className={cn("mb-2 px-3 text-[10px] font-semibold uppercase tracking-[0.18em] text-muted-foreground/70", collapsed && "text-center px-0")}>
          {collapsed ? "NAV" : "Workspace"}
        </div>
        <ul className="space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <li key={item.path}>
                <NavLink
                  to={item.path}
                  end={item.path === "/"}
                  className={({ isActive }) =>
                    cn(
                      "group flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-all duration-150",
                      isActive
                        ? "bg-electric-blue/[0.10] text-foreground ring-1 ring-electric-blue/20"
                        : "text-muted-foreground hover:bg-white/[0.04] hover:text-foreground"
                    )
                  }
                  title={collapsed ? item.label : undefined}
                >
                  {({ isActive }) => (
                    <>
                      <Icon
                        size={18}
                        className={cn(
                          "shrink-0 transition-colors",
                          isActive ? "text-electric-blue" : "text-muted-foreground group-hover:text-foreground"
                        )}
                      />
                      {!collapsed && <span className="truncate">{item.label}</span>}
                      {!collapsed && isActive && <span className="ml-auto h-1.5 w-1.5 rounded-full bg-electric-blue" />}
                    </>
                  )}
                </NavLink>
              </li>
            );
          })}
        </ul>
      </nav>

      <div className="border-t border-white/[0.06] p-3">
        <div className={cn("rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-3", collapsed && "px-2")}>
          <div className={cn("flex items-center gap-3", collapsed && "justify-center")}>
            <div className="relative flex h-8 w-8 items-center justify-center rounded-lg bg-navy-800 text-muted-foreground">
              <Radio size={15} />
              <span className={cn("absolute -right-0.5 -top-0.5 h-2.5 w-2.5 rounded-full border-2 border-[#0a0f19]", apiReachable ? "bg-emerald-400" : "bg-red-400")} />
            </div>
            {!collapsed && (
              <div className="min-w-0">
                <div className="text-xs font-medium text-foreground">{apiReachable ? "Backend connected" : "Backend offline"}</div>
                <div className="text-[11px] text-muted-foreground">{connection.connected ? "Live WS updates active" : "Paper trading environment"}</div>
              </div>
            )}
          </div>
        </div>
      </div>
    </aside>
  );
}
