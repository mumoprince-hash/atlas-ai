// ATLAS Application User Account Dropdown
import { useState } from "react";
import { NavLink } from "react-router-dom";
import { Calendar, LogOut, Settings, User } from "lucide-react";
import { cn } from "../lib/utils";

export function UserAccount({
  initials,
  displayName,
  displayEmail,
  onSignOut,
}: {
  initials: string;
  displayName: string;
  displayEmail: string;
  onSignOut: () => void;
}) {
  const [open, setOpen] = useState(false);

  return (
    <div className="relative inline-flex items-center">
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex h-9 items-center gap-2 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 text-sm text-muted-foreground transition hover:bg-white/[0.05] hover:text-foreground"
        title="Account menu"
        aria-label="Account menu"
        aria-haspopup="menu"
        aria-expanded={open}
      >
        <div className="flex h-6 w-6 items-center justify-center rounded-full bg-gradient-to-br from-electric-blue/70 to-blue-600 text-[10px] font-semibold text-white">{initials}</div>
        <div className="hidden sm:flex flex-col items-start">
          <span className="max-w-[140px] truncate text-sm text-slate-200">{displayName}</span>
          <span className="text-[10px] text-muted-foreground truncate">{displayEmail}</span>
        </div>
        <span className="hidden sm:inline-block w-1 h-1 rounded-full border border-current" />
      </button>

      <div
        className={cn(
          "absolute right-0 mt-2 w-56 rounded-xl border border-white/[0.08] bg-white/[0.04] p-2 shadow-xl backdrop-blur-md",
          open ? "opacity-100 scale-100" : "opacity-0 scale-95 pointer-events-none",
          "transition-all duration-200"
        )}
        role="menu"
      >
        <NavLink
          to="/profile"
          onClick={() => setOpen(false)}
          className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm text-slate-300 hover:bg-white/[0.05] hover:text-foreground transition"
        >
          <User size={14} />
          <span>Trader Profile</span>
        </NavLink>
        <NavLink
          to="/calendar"
          onClick={() => setOpen(false)}
          className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm text-slate-300 hover:bg-white/[0.05] hover:text-foreground transition"
        >
          <Calendar size={14} />
          <span>Economic Calendar</span>
        </NavLink>
        <NavLink
          to="/settings"
          onClick={() => setOpen(false)}
          className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm text-slate-300 hover:bg-white/[0.05] hover:text-foreground transition"
        >
          <Settings size={14} />
          <span>Settings</span>
        </NavLink>
        <div className="border-t border-white/[0.05] my-1" />
        <button
          onClick={() => { void onSignOut(); setOpen(false); }}
          className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm text-red-300 hover:bg-red-500/[0.08] hover:text-red-300 transition"
        >
          <LogOut size={14} />
          <span>Sign out</span>
        </button>
      </div>
    </div>
  );
}
