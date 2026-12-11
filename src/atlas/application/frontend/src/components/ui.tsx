// ATLAS Application UI Components
import * as React from "react";
import { cn } from "../lib/utils";
import { AlertTriangle, CheckCircle2, Info, Inbox, XCircle } from "lucide-react";

/* ------------------------------------------------------------------ */
/* Surface primitives                                                 */
/* ------------------------------------------------------------------ */
export function Card({ className, children, ...props }: { className?: string; children?: React.ReactNode; [key: string]: any }) {
  return <div className={cn("surface p-5 md:p-6", className)} {...props}>{children}</div>;
}
export function CardHeader({ className, children, ...props }: { className?: string; children?: React.ReactNode; [key: string]: any }) {
  return <div className={cn("mb-5 flex items-start justify-between gap-4", className)} {...props}>{children}</div>;
}
export function CardTitle({ className, ...props }: React.ComponentProps<"h3">) {
  return <h3 className={cn("text-base font-semibold tracking-tight text-foreground", className)} {...props} />;
}
export function CardContent({ className, children, ...props }: { className?: string; children?: React.ReactNode; [key: string]: any }) {
  return <div className={cn("", className)} {...props}>{children}</div>;
}

export function Panel({ className, children, ...props }: { className?: string; children?: React.ReactNode; [key: string]: any }) {
  return <div className={cn("surface p-5 md:p-6", className)} {...props}>{children}</div>;
}
export function PanelHeader({ className, children, ...props }: { className?: string; children?: React.ReactNode; [key: string]: any }) {
  return (
    <div className={cn("mb-5 flex items-start justify-between gap-4 border-b border-white/[0.06] pb-4", className)} {...props}>
      {children}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Page / Section headers                                             */
/* ------------------------------------------------------------------ */
export function PageHeader({
  eyebrow, title, description, actions, className,
}: { eyebrow?: string; title: string; description?: string; actions?: React.ReactNode; className?: string }) {
  return (
    <div className={cn("flex flex-col gap-4 md:flex-row md:items-end md:justify-between", className)}>
      <div className="space-y-1.5">
        {eyebrow && <div className="text-[11px] font-semibold uppercase tracking-[0.18em] text-electric-blue/90">{eyebrow}</div>}
        <h1 className="text-2xl font-semibold tracking-tight text-foreground md:text-3xl">{title}</h1>
        {description && <p className="max-w-3xl text-sm text-muted-foreground">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-3">{actions}</div>}
    </div>
  );
}

export function SectionHeader({
  title, subtitle, children, className, ...props
}: { title: string; subtitle?: string; children?: React.ReactNode; className?: string }) {
  return (
    <div className={cn("flex flex-col gap-3 md:flex-row md:items-end md:justify-between", className)} {...props}>
      <div>
        <h2 className="text-lg font-semibold tracking-tight text-foreground">{title}</h2>
        {subtitle && <p className="mt-1 text-sm text-muted-foreground">{subtitle}</p>}
      </div>
      {children && <div className="flex items-center gap-2">{children}</div>}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Buttons                                                            */
/* ------------------------------------------------------------------ */
export function Button({
  className, variant = "primary", size = "md", disabled, type = "button", ...props
}: {
  variant?: "primary" | "secondary" | "destructive" | "outline" | "ghost";
  size?: "sm" | "md" | "lg";
} & React.ComponentProps<"button">) {
  const variants = {
    primary: "bg-electric-blue text-navy-950 hover:bg-[#5fe3ff] shadow-[0_0_0_1px_rgba(45,212,255,0.2)]",
    secondary: "bg-white/[0.04] text-foreground border border-white/[0.08] hover:bg-white/[0.07] hover:border-white/[0.14]",
    destructive: "bg-red-500/10 text-red-300 border border-red-500/20 hover:bg-red-500/15",
    outline: "border border-white/[0.10] text-foreground hover:bg-white/[0.04]",
    ghost: "bg-transparent hover:bg-white/[0.04] text-muted-foreground hover:text-foreground",
  };
  const sizes = { sm: "h-8 px-3 text-xs", md: "h-10 px-4 text-sm", lg: "h-11 px-5 text-sm" };
  return (
    <button
      type={type}
      className={cn(
        "inline-flex items-center justify-center gap-2 rounded-xl font-medium transition-all duration-150 disabled:pointer-events-none disabled:opacity-50",
        variants[variant], sizes[size], className
      )}
      disabled={disabled}
      {...props}
    />
  );
}

/* ------------------------------------------------------------------ */
/* Badges / status                                                    */
/* ------------------------------------------------------------------ */
const badgeVariants: Record<string, string> = {
  default: "bg-white/[0.04] text-slate-300 border border-white/[0.08]",
  secondary: "bg-white/[0.06] text-slate-200 border border-white/[0.10]",
  destructive: "bg-red-500/10 text-red-300 border border-red-500/20",
  outline: "text-muted-foreground border border-white/[0.10]",
  success: "bg-emerald-500/10 text-emerald-300 border border-emerald-500/20",
  warning: "bg-amber-500/10 text-amber-300 border border-amber-500/20",
  info: "bg-electric-blue/10 text-electric-blue border border-electric-blue/20",
};

export function Badge({ className, variant = "default", ...props }: React.ComponentProps<"span"> & { variant?: keyof typeof badgeVariants }) {
  return <span className={cn("inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium tracking-wide", badgeVariants[variant], className)} {...props} />;
}

export function StatusPill({ status }: { status: string }) {
  const upper = status.toUpperCase();
  const variant =
    upper.includes("ACTIVE") || upper.includes("FILLED") || upper.includes("OK") || upper.includes("APPROVED") || upper.includes("COMPLETED") || upper.includes("CLOSED")
      ? "success"
      : upper.includes("REJECT") || upper.includes("FAIL") || upper.includes("ERROR") || upper.includes("OFFLINE")
        ? "destructive"
        : upper.includes("PEND") || upper.includes("WARN") || upper.includes("DEGRADED")
          ? "warning"
          : "default";
  return <Badge variant={variant as any}>{status}</Badge>;
}

export function ConnectionStatus({ connected }: { connected: boolean }) {
  return (
    <div className={cn("inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium",
      connected ? "border-emerald-500/20 bg-emerald-500/[0.06] text-emerald-300" : "border-red-500/20 bg-red-500/[0.06] text-red-300")}>
      <span className={cn("h-1.5 w-1.5 rounded-full", connected ? "bg-emerald-400" : "bg-red-400")} />
      {connected ? "Connected" : "Disconnected"}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Metric card                                                        */
/* ------------------------------------------------------------------ */
export function StatCard({
  title, value, subtitle, trend, icon, className,
}: {
  title: string;
  value: string | number;
  subtitle?: string;
  trend?: { label: string; value: number; positive: boolean };
  icon?: React.ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("surface surface-hover p-5", className)}>
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">{title}</p>
          <div className="mt-3 flex items-baseline gap-2">
            <div className="mono text-2xl font-semibold tracking-tight text-foreground md:text-[28px]">{value}</div>
          </div>
          {subtitle && <p className="mt-1.5 text-xs text-muted-foreground">{subtitle}</p>}
        </div>
        {icon && <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-white/[0.03] text-electric-blue ring-1 ring-white/[0.06]">{icon}</div>}
      </div>
      {trend && (
        <div className="mt-4 flex items-center gap-2 border-t border-white/[0.06] pt-3">
          <span className={cn("text-xs font-medium", trend.positive ? "text-emerald-300" : "text-red-300")}>
            {trend.positive ? "▲" : "▼"} {trend.value}
          </span>
          <span className="text-xs text-muted-foreground">{trend.label}</span>
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Inputs                                                             */
/* ------------------------------------------------------------------ */
export function Input({ className, ...props }: React.ComponentProps<"input">) {
  return (
    <input
      className={cn(
        "flex h-10 w-full rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground/70 outline-none transition focus:border-electric-blue/40 focus:ring-1 focus:ring-electric-blue/20",
        className
      )}
      {...props}
    />
  );
}
export function Select({ className, ...props }: React.ComponentProps<"select">) {
  return (
    <select
      className={cn(
        "flex h-10 w-full rounded-xl border border-white/[0.08] bg-[#0f1623] px-3 py-2 text-sm text-foreground outline-none transition focus:border-electric-blue/40 focus:ring-1 focus:ring-electric-blue/20",
        className
      )}
      {...props}
    />
  );
}
export function Label({ className, ...props }: React.ComponentProps<"label">) {
  return <label className={cn("mb-1.5 block text-xs font-medium uppercase tracking-[0.08em] text-muted-foreground", className)} {...props} />;
}

/* ------------------------------------------------------------------ */
/* Table                                                              */
/* ------------------------------------------------------------------ */
export function Table({ className, children, ...props }: { className?: string; children?: React.ReactNode; [key: string]: any }) {
  return <div className="table-wrap"><table className={cn("w-full", className)} {...props}>{children}</table></div>;
}
export function TableHeader({ children, ...props }: React.ComponentProps<"thead">) { return <thead {...props}>{children}</thead>; }
export function TableHeaderCell({ className, ...props }: React.ComponentProps<"th">) { return <th className={cn("px-4 py-3 text-left text-[11px] font-semibold uppercase tracking-[0.08em] text-muted-foreground", className)} {...props} />; }
export function TableBody({ children, ...props }: React.ComponentProps<"tbody">) { return <tbody {...props}>{children}</tbody>; }
export function TableRow({ children, className, ...props }: React.ComponentProps<"tr"> & { className?: string }) { return <tr className={cn("transition-colors hover:bg-white/[0.02]", className)} {...props}>{children}</tr>; }
export function TableCell({ className, ...props }: React.ComponentProps<"td">) { return <td className={cn("px-4 py-3.5 text-sm text-slate-300", className)} {...props} />; }

/* ------------------------------------------------------------------ */
/* Feedback                                                           */
/* ------------------------------------------------------------------ */
export function EmptyState({ title, description, action, icon }: { title: string; description?: string; action?: React.ReactNode; icon?: React.ReactNode; }) {
  return (
    <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
      <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-white/[0.03] text-muted-foreground ring-1 ring-white/[0.06]">
        {icon ?? <Inbox size={22} />}
      </div>
      <h3 className="text-base font-medium text-foreground">{title}</h3>
      {description && <p className="mt-2 max-w-md text-sm text-muted-foreground">{description}</p>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function Alert({ variant = "default", title, description, className }: { variant?: "default" | "destructive" | "success"; title?: string; description?: string; className?: string; }) {
  const styles: Record<string, string> = {
    default: "border-white/[0.08] bg-white/[0.03] text-slate-200",
    destructive: "border-red-500/20 bg-red-500/[0.06] text-red-200",
    success: "border-emerald-500/20 bg-emerald-500/[0.06] text-emerald-200",
  };
  const Icon = variant === "destructive" ? XCircle : variant === "success" ? CheckCircle2 : Info;
  const iconColor = variant === "destructive" ? "text-red-400" : variant === "success" ? "text-emerald-400" : "text-electric-blue";
  return (
    <div className={cn("flex gap-3 rounded-xl border px-4 py-3", styles[variant], className)}>
      <Icon size={18} className={cn("mt-0.5 shrink-0", iconColor)} />
      <div>
        {title && <div className="text-sm font-medium text-foreground">{title}</div>}
        {description && <div className="mt-0.5 text-sm text-muted-foreground">{description}</div>}
      </div>
    </div>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cn("skeleton", className)} />;
}

/* ------------------------------------------------------------------ */
/* Instrument session result (kept for compatibility)                 */
/* ------------------------------------------------------------------ */
export function InstrumentSessionResult({
  symbol, cycles_completed, outcomes_matured, orders_submitted, orders_filled, orders_rejected, daily_pnl, failure_events,
}: {
  symbol: string; cycles_completed: number; outcomes_matured: number; orders_submitted: number; orders_filled: number; orders_rejected: number; daily_pnl: number; failure_events: string[];
}) {
  return (
    <Panel className="p-4">
      <div className="flex items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <span className="text-sm font-semibold text-foreground">{symbol}</span>
          <Badge variant="secondary">{cycles_completed} cycles</Badge>
        </div>
        <StatusPill status={orders_filled > 0 ? "Active" : orders_rejected > 0 ? "Rejected" : "Idle"} />
      </div>
      <div className="mt-4 grid grid-cols-2 gap-4">
        <MetricMini label="Orders Submitted" value={orders_submitted} />
        <MetricMini label="Orders Filled" value={orders_filled} tone={orders_filled > 0 ? "positive" : "neutral"} />
        <MetricMini label="Outcomes Matured" value={outcomes_matured} />
        <MetricMini label="Daily P&L" value={`${daily_pnl >= 0 ? "+" : ""}${daily_pnl.toFixed(2)}`} tone={daily_pnl >= 0 ? "positive" : "negative"} />
      </div>
      {failure_events.length > 0 && (
        <div className="mt-4 rounded-lg border border-red-500/15 bg-red-500/[0.04] p-3">
          <div className="mb-2 flex items-center gap-2 text-xs font-medium text-red-300"><AlertTriangle size={13} /> Failure events</div>
          <ul className="space-y-1 text-xs text-red-200/80">
            {failure_events.slice(0, 5).map((e, i) => <li key={i}>- {e}</li>)}
            {failure_events.length > 5 && <li className="text-muted-foreground">...and {failure_events.length - 5} more</li>}
          </ul>
        </div>
      )}
    </Panel>
  );
}

function MetricMini({ label, value, tone = "neutral" }: { label: string; value: React.ReactNode; tone?: "positive" | "negative" | "neutral" }) {
  const color = tone === "positive" ? "text-emerald-300" : tone === "negative" ? "text-red-300" : "text-foreground";
  return (
    <div>
      <p className="text-[11px] uppercase tracking-[0.08em] text-muted-foreground">{label}</p>
      <p className={cn("mt-1 mono text-sm font-medium", color)}>{value}</p>
    </div>
  );
}
