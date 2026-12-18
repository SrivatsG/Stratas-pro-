import { type Match } from "@/lib/api";
import { STAGE_LABEL, STATUS_LABEL } from "@/lib/format";

export const ACTIVE_STATUSES = new Set(["queued", "processing"]);

/** Processing state of a match: queued / stage and percent while running / completed / partial / failed / retrying. */
export default function StatusChip({ match }: { match: Pick<Match, "status" | "status_detail" | "run"> }) {
  const st = STATUS_LABEL[match.status] ?? { label: match.status, cls: "" };
  const run = match.run;
  if (run && ACTIVE_STATUSES.has(match.status)) {
    const label = run.retrying ? "Retrying" : match.status === "queued" ? "Queued" : `${STAGE_LABEL[run.stage ?? ""] ?? "Processing"} · ${Math.round(run.progress * 100)}%`;
    return <span className="chip live" title={match.status_detail ?? undefined}><i className="dot pulse" />{label}</span>;
  }
  return <span className={`chip ${st.cls}`} title={match.status_detail ?? undefined}><i className="dot" />{st.label}</span>;
}
