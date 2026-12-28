// In-app Whop onboarding: subaccount provisioning, verification and funding
// steps derived from live Whop account readiness, with direct CTAs.
import { Alert, Badge, Button } from "./ui";
import { cn } from "../lib/utils";
import { CheckCircle2, Circle, ExternalLink, ShieldAlert, Wallet } from "lucide-react";
import { Link } from "react-router-dom";
import type { WhopBrokerAccount } from "../services/api";

type Props = {
  whop: WhopBrokerAccount | null;
  email: string | null;
  setupError?: string | null;
  provisioning?: boolean;
  onProvision: () => Promise<void>;
  compact?: boolean;
};

export function WhopOnboardingPanel({
  whop,
  email,
  setupError,
  provisioning = false,
  onProvision,
  compact = false,
}: Props) {
  if (!whop?.configured) return null;

  const readiness = whop.readiness;
  const provisionError = setupError || whop.provision_error || null;
  const verifyAction = whop.summary?.required_actions?.find(
    (a) => a.action === "verify_identity" && a.status === "required"
  );
  const verifyUrl = readiness?.verification_url || verifyAction?.cta || null;
  const showChecklist = Boolean(whop.has_account && readiness);

  return (
    <div className={cn("space-y-3", compact ? "rounded-xl border border-white/[0.06] bg-white/[0.02] p-3" : "rounded-xl border border-white/[0.06] bg-white/[0.02] p-4")}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-medium text-foreground">
          <ShieldAlert size={15} className="text-electric-blue" />
          <span>Whop trading setup</span>
          {readiness?.ready_to_trade && <Badge variant="success">Ready to trade</Badge>}
          {readiness && !readiness.ready_to_trade && <Badge variant="warning">Action needed</Badge>}
        </div>
        {whop.account_id && (
          <span className="mono text-[11px] text-muted-foreground">{whop.account_id}</span>
        )}
      </div>

      {!whop.has_account && (
        <div className="space-y-2">
          <p className="text-xs text-muted-foreground">
            Create your dedicated Whop trading subaccount to deposit funds and place live orders from ATLAS.
            {email ? <> Using <span className="text-foreground">{email}</span>.</> : null}
          </p>
          <Button size="sm" disabled={provisioning} onClick={() => void onProvision()}>
            {provisioning ? "Creating account..." : "Create my Whop trading account"}
          </Button>
        </div>
      )}

      {provisionError && (
        <Alert
          variant="destructive"
          title="Whop subaccount setup needs attention"
          description={provisionError}
        />
      )}

      {readiness?.verification_required && (
        <Alert
          variant="destructive"
          title="Verify your identity on Whop to unlock live trading"
          description="Whop requires identity verification on your trading subaccount before live orders are allowed. Complete it on Whop, then return here."
        />
      )}

      {showChecklist && (
        <ul className="space-y-1.5">
          {readiness!.steps.map((step) => (
            <li key={step.key} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/[0.04] bg-white/[0.02] px-3 py-2 text-xs">
              <div className="flex items-center gap-2">
                {step.done ? (
                  <CheckCircle2 size={14} className="text-emerald-400" />
                ) : (
                  <Circle size={14} className="text-slate-500" />
                )}
                <span className={cn(step.done ? "text-slate-300" : "text-foreground")}>{step.label}</span>
              </div>
              {!step.done && step.key === "verify" && step.cta && (
                <a href={step.cta} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-electric-blue hover:underline">
                  Verify identity on Whop <ExternalLink size={11} />
                </a>
              )}
              {!step.done && step.key === "fund" && (
                <Link to="/portfolio" className="inline-flex items-center gap-1 text-electric-blue hover:underline">
                  <Wallet size={11} /> Fund account
                </Link>
              )}
              {step.key === "trade" && (
                <Badge variant={readiness!.ready_to_trade ? "success" : "outline"}>
                  {readiness!.ready_to_trade ? "Available now" : "After setup"}
                </Badge>
              )}
            </li>
          ))}
        </ul>
      )}

      {verifyUrl && readiness?.verification_required && (
        <a
          href={verifyUrl}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1.5 rounded-xl bg-electric-blue px-3 py-2 text-xs font-semibold text-navy-950 hover:bg-[#5fe3ff]"
        >
          Verify identity on Whop <ExternalLink size={12} />
        </a>
      )}
    </div>
  );
}
