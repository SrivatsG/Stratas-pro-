"use client";

import { useMemo, useState } from "react";
import { api, type Match, type Track } from "@/lib/api";
import { clock } from "@/lib/format";

type Person = { id: string; name: string; team: string; in_view: boolean };
type Summary = { named: number; to_check: number; unnamed: number; from_person: number; serves: number };
type Props = {
  match: Match; tracks: Track[]; playhead: number; everyone: Person[]; canEdit: boolean; busy: boolean;
  act: (fn: () => Promise<unknown>, after?: () => void) => Promise<void>; onSeek: (ms: number) => void;
};
type Filter = "all" | "check" | "unnamed";

/** Step 2 of setup: the coach names each player once; every other track is named from how they look and where they stand. */
export default function WhoIsWho({ match, tracks, playhead, everyone, canEdit, busy, act, onSeek }: Props) {
  const [summary, setSummary] = useState<Summary | null>(null);
  const [problem, setProblem] = useState<string | null>(null);   // shown next to the button that caused it
  const [filter, setFilter] = useState<Filter>("all");
  const onScreen = useMemo(() => tracks.filter((t) => t.start_ms <= playhead + 150 && t.end_ms >= playhead - 150), [tracks, playhead]);
  const byPerson = new Set(tracks.filter((t) => t.assigned_by === "person" && t.match_player_id).map((t) => t.match_player_id));
  // Only players in the picture need a name; anyone you did name was evidently there.
  const needed = everyone.filter((p) => p.in_view || byPerson.has(p.id));
  const missing = needed.filter((p) => !byPerson.has(p.id));
  const ready = needed.length > 0 && missing.length === 0;
  const names = (list: Person[]) => list.map((p) => p.name).join(", ").replace(/, ([^,]*)$/, " and $1");
  const named = tracks.filter((t) => t.match_player_id).length;
  const toCheck = tracks.filter((t) => t.needs_check).length;
  const auto = tracks.some((t) => t.assigned_by === "auto");
  const shown = tracks.filter((t) => filter === "all" || (filter === "check" ? t.needs_check : !t.match_player_id));

  const assign = (t: Track, playerId: string) => act(() => api.patch(`/tracks/${t.id}`, { match_player_id: playerId || null }));
  const nameAll = () => act(async () => {
    try {
      const r = await api.post<{ summary: Summary }>(`/matches/${match.id}/tracks/name-all`);
      setSummary(r.summary);
      setProblem(null);
    } catch (e) {
      setSummary(null);
      setProblem((e as Error).message);
    }
  });
  const clearAll = () => {
    if (!window.confirm("Remove every name on this match's tracks, including the ones you set? You then name each player once again.")) return;
    void act(() => api.post(`/matches/${match.id}/tracks/clear-names`), () => setSummary(null));
  };
  const picker = (t: Track) => (
    <select aria-label={`Player for track ${t.label}`} value={t.match_player_id ?? ""} disabled={!canEdit || busy} onChange={(e) => void assign(t, e.target.value)}>
      <option value="">Not named</option>{everyone.map((p) => <option key={p.id} value={p.id}>{p.name} ({p.team})</option>)}
    </select>
  );
  const by = (t: Track) => {
    if (!t.match_player_id) return <span className="by none" title={t.assign_reason ?? undefined}>{t.assign_reason ? "left out" : "—"}</span>;
    if (t.assigned_by === "person") return <span className="by you">you</span>;
    const pct = Math.round((t.assign_confidence ?? 0) * 100);
    return <span className={`by ${t.needs_check ? "check" : "auto"}`} title={t.assign_reason ?? undefined}>{t.needs_check ? `check · ${pct}%` : `auto · ${pct}%`}</span>;
  };

  return (
    <article className="panel span-12 who">
      <header>
        <p className="eyebrow">2 · Who is who</p>
        <span className="chip">{named} of {tracks.length} tracks named{toCheck ? ` · ${toCheck} to check` : ""}</span>
      </header>
      {tracks.length === 0 ? <p className="empty">No player tracks yet. They appear after the video has been processed.</p> : (
        <div className="who-grid">
          <section className="who-seed" aria-label="Name each player once">
            <h3>Name each player once</h3>
            <p className="dim small">
              Pause the video where {needed.length > 1 ? <>{names(needed)} are</> : <>{names(needed)} is</>} in view. Turn on the <b>Players</b> and <b>Unnamed</b> overlays to see each box&rsquo;s number,
              then say who each one is. The other tracks are then named from the colours each player wears and where they stand.
            </p>
            <div className="who-now">
              <p className="mono small dim">On screen at {clock(playhead, true)}</p>
              {onScreen.length === 0 ? <p className="small">No player is tracked at this moment. Move the video to a point in a rally.</p> : (
                <ul>
                  {onScreen.map((t) => (
                    <li key={t.id}><button className="mono linkish" onClick={() => onSeek(t.start_ms)} title="Jump to where this track starts">#{t.label}</button>{picker(t)}</li>
                  ))}
                </ul>
              )}
              {onScreen.length > 0 && onScreen.length < needed.length && (
                <p className="small dim">Only {onScreen.length} of {needed.length} players are tracked here. Name these, then find a moment with the others.</p>
              )}
            </div>
            <ul className="who-players" aria-label="Players named by you">
              {needed.map((p) => <li key={p.id} className={byPerson.has(p.id) ? "on" : ""}>{byPerson.has(p.id) ? "✓" : "○"} {p.name}</li>)}
            </ul>
            <div className="who-actions">
              <button className="btn primary small" disabled={!canEdit || busy || !ready} onClick={() => void nameAll()}
                title={ready ? undefined : "Name at least one track for every player first"}>
                {auto ? "Name the other tracks again" : "Name every other track"}
              </button>
              <button className="btn small ghost" disabled={!canEdit || busy || named === 0} onClick={clearAll}>Clear all names</button>
            </div>
            {canEdit && missing.length > 0 && (
              <p className="small who-why" role="status">To use this, first name {names(missing)}. {match.view === "one_side"
                ? "Never in the picture? Untick them under “What the camera sees”."
                : "Never in the picture? Choose “One side” under “What the camera sees” and untick them."}</p>
            )}
            {problem && <p className="form-error small" role="alert">{problem}</p>}
            {summary && (
              <p className="who-summary small" role="status">
                Named {summary.named} tracks from your {summary.from_person}. {summary.to_check ? `${summary.to_check} need a quick check. ` : ""}
                {summary.unnamed ? `${summary.unnamed} left unnamed (spectators, or too unclear). ` : ""}
                {summary.serves ? `Serve and return found in ${summary.serves} rallies.` : ""}
              </p>
            )}
            <p className="dim small">Your own names are never changed automatically. Fix any track below and the automatic names follow.</p>
          </section>

          <section className="who-all" aria-label="All tracks">
            <div className="filters" role="group" aria-label="Show tracks">
              <button aria-pressed={filter === "all"} onClick={() => setFilter("all")}>All {tracks.length}</button>
              <button aria-pressed={filter === "check"} onClick={() => setFilter("check")}>To check {toCheck}</button>
              <button aria-pressed={filter === "unnamed"} onClick={() => setFilter("unnamed")}>Not named {tracks.length - named}</button>
            </div>
            <div className="ident" role="table" aria-label="Player tracks">
              <div className="ident-head mono" role="row"><span>Track</span><span>Seen</span><span>By</span><span>Player</span></div>
              {shown.map((t) => (
                <div key={t.id} className={`ident-row${t.needs_check ? " needs-check" : ""}`} role="row">
                  <button className="mono linkish" onClick={() => onSeek(t.start_ms)} title="Jump to where this track starts; its box is labelled with this number">#{t.label}</button>
                  <span className="mono small">{clock(t.start_ms)}–{clock(t.end_ms)}</span>
                  {by(t)}
                  {picker(t)}
                </div>
              ))}
              {shown.length === 0 && <p className="empty small">Nothing here.</p>}
            </div>
          </section>
        </div>
      )}
    </article>
  );
}
