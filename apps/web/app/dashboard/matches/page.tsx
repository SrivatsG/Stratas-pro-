"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import CombineDialog from "@/components/CombineDialog";
import NewMatchDialog from "@/components/NewMatchDialog";
import { useSession } from "@/components/Session";
import StatusChip, { ACTIVE_STATUSES } from "@/components/StatusChip";
import { type Match } from "@/lib/api";
import { shortDate } from "@/lib/format";
import { useLoad } from "@/lib/useLoad";

/** The library shows a match filmed in several parts once, where its first part would be. */
function entries(matches: Match[]): { key: string; parts: Match[] }[] {
  const out = new Map<string, Match[]>();
  for (const m of matches) {
    const key = m.group?.id ?? m.id;
    out.set(key, [...(out.get(key) ?? []), m]);
  }
  return [...out].map(([key, parts]) => ({ key, parts }));
}

export default function Matches() {
  const { workspace, canEdit } = useSession();
  const router = useRouter();
  const [open, setOpen] = useState<"new" | "combine" | null>(null);
  const [polling, setPolling] = useState(false);
  const { data, error, loading, reload } = useLoad<Match[]>(`/workspaces/${workspace.id}/matches`, polling ? 2500 : null);
  const matches = data ?? [];
  const anyActive = matches.some((m) => ACTIVE_STATUSES.has(m.status));
  if (anyActive !== polling) setPolling(anyActive);

  const list = entries(matches);
  const ready = (m: Match) => m.status === "completed" || m.status === "partial";
  const alone = matches.filter((m) => !m.group);
  const counts = {
    total: list.length,
    ready: list.filter((e) => e.parts.every(ready)).length,
    review: matches.reduce((a, m) => a + (m.counts?.needs_review ?? 0), 0),
  };

  return (
    <div className="db-page">
      <div className="db-head">
        <div><p className="eyebrow">Match library · {workspace.name}</p><h1 className="display">Matches</h1></div>
        {canEdit && <div className="db-actions">
          {alone.length > 1 && <button className="btn ghost" onClick={() => setOpen("combine")}>Combine videos</button>}
          <button className="btn primary" onClick={() => setOpen("new")}>+ New match</button>
        </div>}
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
            <p className="dim">Add a match and upload its video. Mark the court once and the players are tracked automatically; you tag or correct rallies and shots in the review workspace.</p>
            {canEdit && <button className="btn primary" onClick={() => setOpen("new")}>+ New match</button>}
          </div>
        )}
        {matches.length > 0 && (
          <div className="lib" role="table" aria-label="Matches">
            <div className="lib-head mono" role="row"><span>Match</span><span>Date</span><span>Score</span><span>Rallies</span><span>Status</span></div>
            {list.map(({ key, parts }) => {
              const m = parts[0], group = m.group;
              const rallies = parts.reduce((a, p) => a + (p.counts?.rallies ?? 0), 0), review = parts.reduce((a, p) => a + (p.counts?.needs_review ?? 0), 0);
              const count = <span className="mono">{rallies || "—"}{review > 0 && <small className="review-count">{review} to review</small>}</span>;
              if (group) {
                const done = parts.filter(ready).length, failed = parts.filter((p) => p.status === "failed").length;
                return (
                  <Link key={key} href={`/dashboard/matches/group/${group.id}`} className="lib-row" role="row">
                    <span className="lib-title"><b>{group.name}</b><small>One match in {parts.length} part{parts.length === 1 ? "" : "s"}</small></span>
                    <span className="mono">{shortDate(m.date)}</span><span className="mono score">—</span>{count}
                    <span><span className={`chip ${done === parts.length ? "ivory" : parts.some((p) => ACTIVE_STATUSES.has(p.status)) ? "live" : ""}`}>
                      <i className={`dot ${done < parts.length && parts.some((p) => ACTIVE_STATUSES.has(p.status)) ? "pulse" : ""}`} />{done} of {parts.length} processed{failed > 0 && ` · ${failed} failed`}</span></span>
                  </Link>
                );
              }
              const won = m.result ? m.result.us > m.result.them : null;
              return (
                <Link key={key} href={`/dashboard/matches/${m.id}`} className="lib-row" role="row">
                  <span className="lib-title"><b>{m.title.us} vs {m.title.them}</b><small>{m.event ?? "Untitled match"}{m.is_sample && <i className="flag sample">sample data</i>}</small></span>
                  <span className="mono">{shortDate(m.date)}</span>
                  <span className={`mono score ${won === true ? "won" : won === false ? "lost" : ""}`}>
                    {m.result ? `${m.result.us}–${m.result.them}` : "—"}{won !== null && <small>{won ? "Won" : "Lost"}</small>}
                  </span>
                  {count}
                  <span><StatusChip match={m} /></span>
                </Link>
              );
            })}
          </div>
        )}
      </article>
      {open === "new" && <NewMatchDialog workspaceId={workspace.id} onClose={() => setOpen(null)} onCreated={(m) => { setOpen(null); router.push(`/dashboard/matches/${m.id}`); }} />}
      {open === "combine" && <CombineDialog workspaceId={workspace.id} matches={alone} onClose={() => setOpen(null)} onCreated={(id) => { setOpen(null); router.push(`/dashboard/matches/group/${id}`); }} />}
    </div>
  );
}
