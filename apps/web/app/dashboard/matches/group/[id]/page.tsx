"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useState } from "react";
import { useSession } from "@/components/Session";
import StatusChip, { ACTIVE_STATUSES } from "@/components/StatusChip";
import { api, type MatchGroup, type RosterPlayer } from "@/lib/api";
import { clock } from "@/lib/format";
import { useLoad } from "@/lib/useLoad";

type Person = MatchGroup["players"][number];

/** 11580000 -> "3 h 13 min" */
const length = (ms: number) => { const min = Math.round(ms / 60_000); return min < 60 ? `${min} min` : `${Math.floor(min / 60)} h ${min % 60} min`; };
/** [1, 2, 3, 7] -> "1–3, 7" */
function ranges(list: number[]): string {
  const out: [number, number][] = [];
  for (const n of [...list].sort((a, b) => a - b)) { const last = out[out.length - 1]; if (last && n === last[1] + 1) last[1] = n; else out.push([n, n]); }
  return out.map(([a, b]) => (a === b ? `${a}` : `${a}–${b}`)).join(", ");
}

/** One match filmed in several parts: everyone's totals, then the parts in order. */
export default function GroupPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const { workspace, canEdit } = useSession();
  const [polling, setPolling] = useState(false);
  const { data: group, error, setData } = useLoad<MatchGroup>(`/groups/${id}`, polling ? 4000 : null);
  const roster = useLoad<RosterPlayer[]>(`/workspaces/${workspace.id}/players`);
  const [problem, setProblem] = useState<string | null>(null);
  const [editing, setEditing] = useState<string | null>(null);      // the match's name, while it is being changed
  const active = !!group?.parts.some((p) => ACTIVE_STATUSES.has(p.status));
  if (active !== polling) setPolling(active);

  if (error) return <div className="db-page"><p className="form-error" role="alert">{error}</p><Link className="btn small" href="/dashboard/matches">Back to matches</Link></div>;
  if (!group) return <div className="db-page"><p className="empty mono">Loading match…</p></div>;

  const t = group.totals;
  const unnamed = group.players.filter((p) => !p.player_id).length;
  const running = group.parts.find((p) => p.status === "processing");
  const run = async (fn: () => Promise<MatchGroup>) => { try { setData(await fn()); setProblem(null); return true; } catch (e) { setProblem((e as Error).message); return false; } };
  const rename = async () => { if (editing?.trim() && (await run(() => api.patch<MatchGroup>(`/groups/${id}`, { name: editing.trim() })))) setEditing(null); };
  const takeApart = () => {
    if (!window.confirm("Take this match apart? Every part stays in the library as a match of its own. Nothing is deleted.")) return;
    api.del(`/groups/${id}`).then(() => router.replace("/dashboard/matches")).catch((e) => setProblem((e as Error).message));
  };

  return (
    <div className="db-page">
      <div className="db-top">
        <p className="crumb mono"><Link href="/dashboard/matches">Matches</Link> <span>/</span> <b>{group.name}</b></p>
        {canEdit && <div className="db-actions">
          <button className="btn small ghost" onClick={() => setEditing(group.name)}>Rename</button>
          <button className="btn small ghost" onClick={takeApart}>Take apart</button>
        </div>}
      </div>
      <div className="db-head group-head">
        <div><p className="eyebrow">One match in {t.parts} part{t.parts === 1 ? "" : "s"}{t.duration_ms > 0 && ` · ${length(t.duration_ms)}`}</p>
          {editing === null ? <h1 className="display">{group.name}</h1> : (
            <form className="rename" onSubmit={(e) => { e.preventDefault(); void rename(); }}>
              <input aria-label="Name of the match" value={editing} onChange={(e) => setEditing(e.target.value)} maxLength={200} autoFocus />
              <button className="btn small primary">Save</button><button type="button" className="btn small ghost" onClick={() => setEditing(null)}>Cancel</button>
            </form>
          )}
        </div>
      </div>
      {problem && <p className="form-error" role="alert">{problem} <button className="linkish" onClick={() => setProblem(null)}>dismiss</button></p>}
      {t.ready < t.parts && (
        <section className="notice processing" role="status">
          <b>{running ? `Processing part ${running.group?.position}…` : active ? "Waiting in the queue" : "Not all parts are processed"}</b>
          <div className="progress slim" role="progressbar" aria-valuemin={0} aria-valuemax={t.parts} aria-valuenow={t.ready} aria-label="Parts processed"><i style={{ width: `${((t.ready + (running?.run?.progress ?? 0)) / t.parts) * 100}%` }} /></div>
          <span className="mono small">{t.ready} of {t.parts} parts{t.failed > 0 && ` · ${t.failed} failed`}</span>
        </section>
      )}
      <section className="kpis">
        <div><p className="eyebrow">Rallies</p><b className="display">{t.rallies}</b></div>
        <div><p className="eyebrow">Shots</p><b className="display">{t.shots}</b></div>
        <div><p className="eyebrow">Items needing review</p><b className="display">{t.needs_review}</b></div>
      </section>

      <article className="panel">
        <header><p className="eyebrow">Players · whole match</p><span className="chip dim">{group.players.length} people</span></header>
        {unnamed > 0 && <p className="group-note">{unnamed === 1 ? "One player is" : `${unnamed} players are`} listed by what they wear. Type a real name once and it is filled in for every part they play in. Use the same name for the same person and their numbers add up.</p>}
        {t.without_winner > 0 && <p className="group-note">{t.without_winner} rallies have no winner recorded yet, so they are left out of won and lost.</p>}
        <div className="squad" role="table" aria-label="Players">
          <div className="squad-row head mono" role="row"><span>Player</span><span>Parts</span><span>Rallies won</span><span>Shots</span><span>Most played</span></div>
          {group.players.map((p) => <PersonRow key={p.player_id ?? p.name} person={p} canEdit={canEdit} onName={(name) => run(() => api.post<MatchGroup>(`/groups/${id}/name-player`, { current: p.name, name }))} />)}
        </div>
        <datalist id="roster-names">{roster.data?.map((p) => <option key={p.id} value={p.name} />)}</datalist>
        <p className="dim small">{group.note}{t.outdated > 0 && t.ready === t.parts && ` ${t.outdated} part${t.outdated === 1 ? " is" : "s are"} not included: open ${t.outdated === 1 ? "it" : "them"} once to bring the numbers up to date.`}</p>
      </article>

      <article className="panel">
        <header><p className="eyebrow">Parts, in order</p></header>
        <div className="lib parts" role="table" aria-label="Parts">
          <div className="lib-head mono" role="row"><span>#</span><span>Players</span><span>From the video</span><span>Court</span><span>Rallies</span><span>Status</span></div>
          {group.parts.map((m) => (
            <Link key={m.id} href={`/dashboard/matches/${m.id}`} className="lib-row" role="row">
              <span className="mono part-no">{m.group?.position}</span>
              <span className="lib-title"><b>{m.title.us} vs {m.title.them}</b><small>{m.event ?? "Untitled"}</small></span>
              <span className="mono small">{m.filename ?? "no video"}{m.clip && m.duration_ms !== null && <small className="dim"> {clock(m.clip.start_ms)}–{clock(m.clip.start_ms + m.duration_ms)}</small>}</span>
              <span className="mono small">{m.camera_unsteady ? "camera moves" : m.calibration_quality ?? "not marked"}</span>
              <span className="mono">{m.counts?.rallies || "—"}{!!m.counts?.needs_review && <small className="review-count">{m.counts.needs_review} to review</small>}</span>
              <span><StatusChip match={m} /></span>
            </Link>
          ))}
        </div>
      </article>
    </div>
  );
}

function PersonRow({ person: p, canEdit, onName }: { person: Person; canEdit: boolean; onName: (name: string) => Promise<boolean> }) {
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || busy) return;
    setBusy(true);
    await onName(name.trim());
    setBusy(false);
  };
  return (
    <div className="squad-row" role="row">
      <span className="who-cell">
        {p.player_id ? <Link href="/dashboard/players"><b>{p.name}</b></Link> : <b>{p.name}</b>}
        {!p.player_id && canEdit && (
          <form onSubmit={save}><input list="roster-names" value={name} onChange={(e) => setName(e.target.value)} placeholder="Real name" aria-label={`Real name of ${p.name}`} maxLength={200} disabled={busy} />
            {name.trim() && <button className="btn small primary" disabled={busy}>Save</button>}</form>
        )}
      </span>
      <span className="mono" title={`${p.parts.length} part${p.parts.length === 1 ? "" : "s"}`}>{ranges(p.parts)}</span>
      <span className="mono">{p.decided ? `${p.won} of ${p.decided}` : "—"}{p.win_rate !== null && <small className="dim"> {Math.round(p.win_rate)}%</small>}</span>
      <span className="mono">{p.shots || "—"}</span>
      <span className="mono small">{[...p.shot_mix].filter((s) => s.cls !== "unknown").sort((a, b) => b.count - a.count).slice(0, 3).map((s) => `${s.cls} ${s.count}`).join(" · ") || "—"}</span>
    </div>
  );
}
