"use client";

import { useState } from "react";
import { api, SHOT_CLASSES, type Match, type Rally, type ShotClass, type ShotEvent } from "@/lib/api";
import { clock } from "@/lib/format";

type Props = {
  match: Match; rally: Rally | null; canEdit: boolean; time: number;
  onSeek: (ms: number) => void; onRallies: (rallies: Rally[]) => void; onError: (message: string | null) => void;
};

const PROVENANCE: Record<string, string> = { model_candidate: "model", human_label: "tagged", coach_verified: "verified", coach_corrected: "corrected" };

/** One rally: its outcome, its boundaries and its shots, all editable. Every change is stored as a correction by the API. */
export default function RallyPanel({ match, rally, canEdit, time, onSeek, onRallies, onError }: Props) {
  const [busy, setBusy] = useState(false);
  const [newShot, setNewShot] = useState<{ cls: ShotClass; who: string }>({ cls: "dink", who: "" });
  const everyone = [...match.players.us.map((p) => ({ ...p, team: "us" })), ...match.players.them.map((p) => ({ ...p, team: "them" }))];
  const nameOf = (id: string | null) => everyone.find((p) => p.id === id);

  const run = async (call: () => Promise<{ rallies: Rally[] }>) => {
    setBusy(true);
    try { onRallies((await call()).rallies); onError(null); }
    catch (e) { onError((e as Error).message); }
    finally { setBusy(false); }
  };
  if (!rally) return <article className="panel span-5 rally-detail"><p className="empty">Select a rally in the table or on the timeline.</p></article>;

  const patchRally = (body: Record<string, unknown>) => run(() => api.patch(`/rallies/${rally.id}`, body));
  const patchEvent = (e: ShotEvent, body: Record<string, unknown>) => run(() => api.patch(`/events/${e.id}`, body));
  const moved = rally.original && (rally.original.start_ms !== rally.start_ms || rally.original.end_ms !== rally.end_ms);

  return (
    <article className="panel span-5 rally-detail" aria-busy={busy}>
      <header>
        <p className="eyebrow">Rally {rally.number} · {clock(rally.start_ms)}–{clock(rally.end_ms)}</p>
        <span className={`chip ${rally.annotation_status === "verified" ? "lime" : ""}`}>{rally.annotation_status === "verified" ? "Verified" : rally.needs_review ? "Needs review" : PROVENANCE[rally.provenance]}</span>
      </header>

      <div className="rally-edit">
        <label>Winner
          <select value={rally.winner ?? "unknown"} disabled={!canEdit || busy} onChange={(e) => void patchRally({ winner: e.target.value })}>
            <option value="us">{match.title.us}</option><option value="them">{match.title.them}</option><option value="unknown">Not recorded</option>
          </select>
        </label>
        <label>Ended by
          <select value={rally.ended_by} disabled={!canEdit || busy} onChange={(e) => void patchRally({ ended_by: e.target.value })}>
            <option value="winner">Winner</option><option value="error">Error</option><option value="unknown">Unknown</option>
          </select>
        </label>
        <label>Game
          <select value={rally.game ?? ""} disabled={!canEdit || busy} onChange={(e) => void patchRally({ game: e.target.value ? Number(e.target.value) : null })}>
            <option value="">—</option>{[1, 2, 3, 4, 5].map((g) => <option key={g} value={g}>G{g}</option>)}
          </select>
        </label>
      </div>
      {rally.winner && rally.winner_guessed && (
        <p className="winner-guess small" role="status">
          <span><b>{rally.winner === "us" ? match.title.us : match.title.them}</b> is a guess from who served next. It does not count in the stats until you confirm it.</span>
          {canEdit && <button className="btn small" disabled={busy} onClick={() => void patchRally({ winner: rally.winner })} title="Also marks this rally as verified">Confirm winner</button>}
        </p>
      )}
      {match.format === "singles" && canEdit && (
        <p className="dim small singles-tip">Singles: set the winner. Whoever wins serves next, so the server and the hitters of the next rally are filled in for you to check. For the first rally, pick who hit the serve.</p>
      )}
      {canEdit && (
        <div className="rally-actions">
          <button className="btn small ghost" disabled={busy || time >= rally.end_ms} onClick={() => void patchRally({ start_ms: Math.round(time) })} title="Move the start of this rally to the playhead">Start = playhead</button>
          <button className="btn small ghost" disabled={busy || time <= rally.start_ms} onClick={() => void patchRally({ end_ms: Math.round(time) })} title="Move the end of this rally to the playhead">End = playhead</button>
          <button className="btn small ghost" disabled={busy} onClick={() => void patchRally({ bookmarked: !rally.bookmarked })} aria-pressed={rally.bookmarked}>{rally.bookmarked ? "★ Bookmarked" : "☆ Bookmark"}</button>
          {rally.annotation_status !== "verified" && <button className="btn small" disabled={busy} onClick={() => void patchRally({ verified: true })}>Verify rally</button>}
          {rally.annotation_status === "verified" && rally.provenance === "coach_verified" && (
            <button className="btn small ghost" disabled={busy} onClick={() => void patchRally({ verified: false })} title="Undo the verification; the rally goes back to being a candidate to check">Undo verify</button>
          )}
          <button className="btn small ghost danger" disabled={busy} onClick={() => { if (window.confirm(`Remove rally ${rally.number} from the match record? Its shots stay, outside any rally.`)) void run(() => api.del(`/rallies/${rally.id}`)); }}>Remove</button>
        </div>
      )}
      {rally.tags.length > 0 && (
        <ul className="rally-tags" aria-label="Notes from the detector">
          {rally.tags.map((t) => <li key={t}>{t}</li>)}
        </ul>
      )}
      {moved && <p className="dim small orig mono">Model boundaries were {clock(rally.original!.start_ms, true)}–{clock(rally.original!.end_ms, true)}</p>}

      <ol className="seq" aria-label="Shots in this rally">
        {rally.events.map((e, i) => {
          const hitter = nameOf(e.hitter_id);
          const original = e.original?.shot_class;
          const changed = e.provenance === "coach_corrected" && original && original !== e.shot_class;
          return (
            <li key={e.id} data-prov={e.provenance} className={`${changed ? "is-corrected" : ""} ${e.annotation_status === "needs_review" ? "needs" : ""} ${Math.abs(time - e.timestamp_ms) < 400 ? "now" : ""}`}>
              <button className="mono t" onClick={() => onSeek(e.timestamp_ms - 600)} title="Play from just before this shot">{i + 1} · {clock(e.timestamp_ms, true)}</button>
              <label className="who">
                <span className="sr-only">Hitter of shot {i + 1}</span>
                <select value={e.hitter_id ?? ""} disabled={!canEdit || busy}
                  onChange={(ev) => void patchEvent(e, ev.target.value ? { actor_player_id: ev.target.value } : { clear_actor: true })}>
                  <option value="">?</option>
                  {everyone.map((p) => <option key={p.id} value={p.id}>{p.initials} · {p.team === "us" ? "us" : "opp"}</option>)}
                </select>
              </label>
              <label className="cls">
                <span className="sr-only">Class of shot {i + 1}</span>
                <select value={e.shot_class} disabled={!canEdit || busy} onChange={(ev) => void patchEvent(e, { shot_class: ev.target.value })}>
                  {SHOT_CLASSES.map((s) => <option key={s} value={s}>{s}</option>)}
                </select>
                {changed && <small className="was mono">was {original}</small>}
              </label>
              <span className={`prov mono ${changed ? "lime" : ""}`}
                title={`${e.provenance === "model_candidate" ? `Model candidate, confidence ${e.confidence.toFixed(2)} · ${e.model_version ?? ""}` : `Set by a person (${PROVENANCE[e.provenance]})`} · hitter: ${hitter ? hitter.name : "unknown"}`}>
                {e.provenance === "model_candidate" ? e.confidence.toFixed(2) : PROVENANCE[e.provenance]}
              </span>
              {canEdit && (
                <span className="row-actions">
                  {e.annotation_status !== "verified" && <button onClick={() => void patchEvent(e, { verified: true })} disabled={busy} title="Confirm this shot as shown" aria-label={`Verify shot ${i + 1}`}>✓</button>}
                  {e.shot_class !== "unknown" && e.annotation_status !== "verified" && <button onClick={() => void patchEvent(e, { cannot_determine: true })} disabled={busy} title="Cannot determine from this angle" aria-label={`Mark shot ${i + 1} as cannot determine`}>?</button>}
                  <button onClick={() => void run(() => api.del(`/events/${e.id}`))} disabled={busy} title="Not a shot: remove" aria-label={`Remove shot ${i + 1}`}>×</button>
                </span>
              )}
            </li>
          );
        })}
        {rally.events.length === 0 && <li className="none">No shots tagged in this rally yet.</li>}
      </ol>

      {canEdit && (
        <form className="add-shot" onSubmit={(e) => {
          e.preventDefault();
          void run(() => api.post(`/matches/${match.id}/events`, { timestamp_ms: Math.round(time), shot_class: newShot.cls, actor_player_id: newShot.who || null, rally_id: time >= rally.start_ms && time <= rally.end_ms ? rally.id : null }));
        }}>
          <span className="mono small">Add shot at {clock(time, true)}</span>
          <select aria-label="Hitter" value={newShot.who} onChange={(e) => setNewShot({ ...newShot, who: e.target.value })}>
            <option value="">Hitter?</option>{everyone.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <select aria-label="Shot class" value={newShot.cls} onChange={(e) => setNewShot({ ...newShot, cls: e.target.value as ShotClass })}>
            {SHOT_CLASSES.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
          <button className="btn small" disabled={busy}>Add</button>
        </form>
      )}
    </article>
  );
}
