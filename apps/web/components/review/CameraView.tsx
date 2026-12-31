"use client";

import { useState } from "react";
import { api, type Match } from "@/lib/api";

type Props = { match: Match; canEdit: boolean; busy: boolean; act: (fn: () => Promise<unknown>, after?: () => void) => Promise<void> };

/** What the camera sees: the whole court or one side, which players are in the picture, and whether the camera moved. */
export default function CameraView({ match, canEdit, busy, act }: Props) {
  const [changed, setChanged] = useState(false);     // tracking still reflects the earlier choice
  const oneSide = match.view === "one_side";
  const people = [...match.players.us.map((p) => ({ ...p, team: "us" })), ...match.players.them.map((p) => ({ ...p, team: "opponents" }))];
  const inView = people.filter((p) => p.in_view);
  const off = !canEdit || busy;
  const save = (body: Record<string, unknown>, tracking = true) => void act(() => api.patch(`/matches/${match.id}`, body), () => { if (tracking) setChanged(true); });
  const toggle = (id: string, on: boolean) => save({ players_in_view: on ? [...inView.map((p) => p.id), id] : inView.filter((p) => p.id !== id).map((p) => p.id) });

  return (
    <article className="panel span-12 camview">
      <header><p className="eyebrow">What the camera sees</p><span className="chip">{oneSide ? `one side · ${inView.length} player${inView.length === 1 ? "" : "s"}` : "whole court"}</span></header>
      <div className="camview-pick" role="radiogroup" aria-label="What the camera sees">
        <label className={oneSide ? "" : "on"}><input type="radio" name="view" checked={!oneSide} disabled={off} onChange={() => save({ view: "full" })} /><span><b>Whole court</b><small>Both sides and every player.</small></span></label>
        <label className={oneSide ? "on" : ""}><input type="radio" name="view" checked={oneSide} disabled={off} onChange={() => save({ view: "one_side" })} /><span><b>One side</b><small>Mostly one half. Only the players you tick need a name.</small></span></label>
      </div>
      {oneSide && (
        <fieldset className="camview-people">
          <legend>Who is in the picture?</legend>
          {people.map((p) => (
            <label key={p.id}><input type="checkbox" checked={p.in_view} disabled={off || (p.in_view && inView.length === 1)} onChange={(e) => toggle(p.id, e.target.checked)} />{p.name} <span className="dim">({p.team})</span></label>
          ))}
          <p className="dim small">If the teams change ends during the video, tick everyone who comes into view.</p>
        </fieldset>
      )}
      {changed && match.asset && <p className="small camview-note" role="status">Saved. Use &ldquo;Process again&rdquo; below so player tracking follows this choice.</p>}
      {match.camera_moved && (
        <div className="camview-moved">
          <p><b>{match.camera_still ? "You said the camera stayed still." : "The camera moves in this video."}</b> {match.camera_still
            ? "Court positions are used as normal."
            : "Heat maps and other court positions are turned off, because the court you mark on one frame does not fit the others. Rallies, shot times and player names still work. Next time, fix the phone to a tripod or the fence."}</p>
          {canEdit && <button className="btn small ghost" disabled={busy} onClick={() => save({ camera_still: !match.camera_still })}>{match.camera_still ? "The camera did move" : "It did not move: use positions"}</button>}
        </div>
      )}
    </article>
  );
}
