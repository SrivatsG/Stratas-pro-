"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import NewMatchDialog from "@/components/NewMatchDialog";
import { useSession } from "@/components/Session";
import StatusChip, { ACTIVE_STATUSES } from "@/components/StatusChip";
import { type Match } from "@/lib/api";
import { shortDate } from "@/lib/format";
import { useLoad } from "@/lib/useLoad";

export default function Matches() {
  const { workspace, canEdit } = useSession();
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const [polling, setPolling] = useState(false);
  const { data, error, loading, reload } = useLoad<Match[]>(`/workspaces/${workspace.id}/matches`, polling ? 2500 : null);
  const matches = data ?? [];
  const anyActive = matches.some((m) => ACTIVE_STATUSES.has(m.status));
  if (anyActive !== polling) setPolling(anyActive);

  const counts = {
    total: matches.length,
    ready: matches.filter((m) => m.status === "completed" || m.status === "partial").length,
    review: matches.reduce((a, m) => a + (m.counts?.needs_review ?? 0), 0),
  };

  return (
    <div className="db-page">
      <div className="db-head">
        <div><p className="eyebrow">Match library · {workspace.name}</p><h1 className="display">Matches</h1></div>
        {canEdit && <button className="btn primary" onClick={() => setOpen(true)}>+ New match</button>}
      </div>
      <section className="kpis">
        <div><p className="eyebrow">In library</p><b className="display">{counts.total}</b></div>
        <div><p className="eyebrow">Ready to review</p><b className="display lime">{counts.ready}</b></div>
        <div><p className="eyebrow">Items needing review</p><b className="display">{counts.review}</b></div>
      </section>
      <article className="panel">
        {error && <p className="form-error" role="alert">{error} <button className="linkish" onClick={() => void reload()}>Retry</button></p>}
        {loading && !data && <p className="empty mono">Loading matches…</p>}
        {data && matches.length === 0 && (
          <div className="empty-state">
            <h2 className="display">No matches yet</h2>
            <p className="dim">Add a match and upload its video. Players are tracked automatically; you calibrate the court and tag or correct rallies and shots in the review workspace.</p>
            {canEdit && <button className="btn primary" onClick={() => setOpen(true)}>+ New match</button>}
          </div>
        )}
        {matches.length > 0 && (
          <div className="lib" role="table" aria-label="Matches">
            <div className="lib-head mono" role="row"><span>Match</span><span>Date</span><span>Score</span><span>Rallies</span><span>Status</span></div>
            {matches.map((m) => {
              const won = m.result ? m.result.us > m.result.them : null;
              return (
                <Link key={m.id} href={`/dashboard/matches/${m.id}`} className="lib-row" role="row">
                  <span className="lib-title"><b>{m.title.us} vs {m.title.them}</b><small>{m.event ?? "Untitled match"}{m.is_sample && <i className="flag sample">sample data</i>}</small></span>
                  <span className="mono">{shortDate(m.date)}</span>
                  <span className={`mono score ${won === true ? "won" : won === false ? "lost" : ""}`}>
                    {m.result ? `${m.result.us}–${m.result.them}` : "—"}{won !== null && <small>{won ? "Won" : "Lost"}</small>}
                  </span>
                  <span className="mono">{m.counts?.rallies || "—"}{!!m.counts?.needs_review && <small className="review-count">{m.counts.needs_review} to review</small>}</span>
                  <span><StatusChip match={m} /></span>
                </Link>
              );
            })}
          </div>
        )}
      </article>
      {open && <NewMatchDialog workspaceId={workspace.id} onClose={() => setOpen(false)} onCreated={(m) => { setOpen(false); router.push(`/dashboard/matches/${m.id}`); }} />}
    </div>
  );
}
