// ATLAS Application - Reports & Evidence Page
import { useEffect, useState } from "react";
import { Panel, PanelHeader, EmptyState, PageHeader, Badge, Button } from "../components/ui";
import { api } from "../services/api";
import { FileText, Camera, ShieldCheck, CheckCircle2, XCircle } from "lucide-react";
import type { EvidenceListItem } from "../types";

export function ReportsEvidencePage() {
  const [evidence, setEvidence] = useState<EvidenceListItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [verifyResult, setVerifyResult] = useState<Record<string, { valid: boolean; error: string | null }>>({});

  useEffect(() => {
    (async () => {
      setLoading(true);
      try {
        const ev = await api.listEvidence().catch(() => [] as EvidenceListItem[]);
        setEvidence(ev);
      } finally { setLoading(false); }
    })();
  }, []);

  const verify = async (id: string) => {
    try {
      const res = await api.verifyEvidence(id);
      setVerifyResult((prev) => ({ ...prev, [id]: res }));
    } catch (e: any) {
      setVerifyResult((prev) => ({ ...prev, [id]: { valid: false, error: e?.message || "Verification failed" } }));
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Analytics" title="Reports & Evidence" description="Validation reports, performance snapshots, and integrity-verified evidence artifacts from M6.14/M6.15 analytics." />

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
        <Panel>
          <PanelHeader><div className="flex items-center gap-2"><FileText size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">Validation Reports</h3></div><Badge variant="outline">M6.14</Badge></PanelHeader>
          <EmptyState title="No reports" description="Run a validation session to generate M6.14 validation reports." />
        </Panel>
        <Panel>
          <PanelHeader><div className="flex items-center gap-2"><Camera size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">Performance Snapshots</h3></div><Badge variant="outline">M6.15</Badge></PanelHeader>
          <EmptyState title="No snapshots" description="Unified performance snapshots will appear when generated from real session data." />
        </Panel>
        <Panel>
          <PanelHeader><div className="flex items-center gap-2"><ShieldCheck size={16} className="text-electric-blue" /><h3 className="text-base font-semibold text-foreground">Evidence Artifacts</h3></div><Badge variant="info">{evidence.length}</Badge></PanelHeader>
          {loading ? <div className="text-sm text-muted-foreground">Loading evidence...</div>
            : evidence.length === 0 ? <EmptyState title="No evidence" description="No integrity-verified evidence artifacts exist yet." />
            : (
              <div className="space-y-3">
                {evidence.slice(0, 8).map((e) => {
                  const v = verifyResult[e.artifact_id];
                  return (
                    <div key={e.artifact_id} className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                      <div className="flex items-start justify-between gap-3">
                        <div className="min-w-0">
                          <div className="text-sm font-medium text-foreground">{e.artifact_type}</div>
                          <div className="mt-0.5 truncate mono text-[11px] text-muted-foreground">{e.artifact_id}</div>
                          <div className="mt-1 text-[11px] text-muted-foreground">{new Date(e.created_at * 1000).toLocaleString()}</div>
                        </div>
                        <Button variant="ghost" size="sm" onClick={() => verify(e.artifact_id)}>Verify</Button>
                      </div>
                      {v && (
                        <div className={`mt-2 flex items-center gap-2 text-xs ${v.valid ? "text-emerald-300" : "text-red-300"}`}>
                          {v.valid ? <CheckCircle2 size={13} /> : <XCircle size={13} />}
                          <span>{v.valid ? "Integrity verified" : (v.error || "Verification failed")}</span>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
        </Panel>
      </div>

      <Panel>
        <PanelHeader><div><h3 className="text-base font-semibold text-foreground">About M6.15 Analytics</h3><p className="mt-1 text-sm text-muted-foreground">Read-only analytics derived from real persisted records.</p></div></PanelHeader>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3 text-sm text-muted-foreground">
          {[
            "Portfolio-level risk analytics (VaR, drawdown, concentration)",
            "Aggregated execution analytics (fill quality, slippage, fees)",
            "Cross-cutting attribution (model, regime, strategy)",
            "Evidence persistence with SHA-256 checksums",
            "Unified performance snapshots",
            "No synthetic performance evidence; no auto-promotion or risk changes",
          ].map((item) => (
            <div key={item} className="rounded-xl border border-white/[0.05] bg-white/[0.02] px-4 py-3">{item}</div>
          ))}
        </div>
      </Panel>
    </div>
  );
}
