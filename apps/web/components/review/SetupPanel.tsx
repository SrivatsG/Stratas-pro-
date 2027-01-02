"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import CameraView from "@/components/review/CameraView";
import CalibrationEditor from "@/components/review/CalibrationEditor";
import WhoIsWho from "@/components/review/WhoIsWho";
import { uploadVideo } from "@/components/NewMatchDialog";
import { api, type AuditRow, type Calibration, type Correction, type CourtSuggestion, type Landmark, type Match, type Run, type Track } from "@/lib/api";
import { CAMERA_LABEL, STAGE_LABEL, clock, dateTime, fileSize } from "@/lib/format";
import { useLoad } from "@/lib/useLoad";

type Props = {
  match: Match; videoUrl: string | null; playhead: number; calibration: Calibration | null; suggestion: CourtSuggestion | null; landmarks: Landmark[]; tracks: Track[];
  canEdit: boolean; isOwner: boolean; onChanged: () => void; onSeek: (ms: number) => void;
};
const STAGES = ["ingest", "quality", "calibration", "players", "ball", "rallies", "shots", "analytics"];
const ACTIONS: Record<string, string> = {
  "match.created": "Match created", "match.updated": "Details edited", "video.uploaded": "Video uploaded", "run.requested": "Processing requested",
  "run.finished": "Processing finished", "run.failed": "Processing failed", "calibration.saved": "Court calibrated", "track.assigned": "Player identity set", "tracks.named": "Tracks named from yours", "tracks.cleared": "All names cleared",
  "rally.created": "Rally added", "rally.updated": "Rally edited", "rally.deleted": "Rally removed", "event.created": "Shot added", "event.updated": "Shot edited",
  "event.deleted": "Shot removed", "insight.updated": "Insight edited", "report.exported": "Report exported", "labels.exported": "Labels exported",
  "correction.reviewed": "Correction reviewed",
};

export default function SetupPanel({ match, videoUrl, playhead, calibration, suggestion, landmarks, tracks, canEdit, isOwner, onChanged, onSeek }: Props) {
  const router = useRouter();
  const runs = useLoad<Run[]>(`/matches/${match.id}/runs`, match.status === "processing" || match.status === "queued" ? 3000 : null);
  const history = useLoad<AuditRow[]>(`/matches/${match.id}/history`);
  const corrections = useLoad<Correction[]>(`/matches/${match.id}/corrections`);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [upload, setUpload] = useState<number | null>(null);
  const [edit, setEdit] = useState({ event: match.event ?? "", date: match.date ?? "", score: match.score.map((g) => `${g.us}-${g.them}`).join(", ") });
  const run = runs.data?.[0];
  const everyone = [...match.players.us.map((p) => ({ ...p, team: "us" })), ...match.players.them.map((p) => ({ ...p, team: "opp" }))];

  const act = async (fn: () => Promise<unknown>, after?: () => void) => {
    setBusy(true);
    try { await fn(); setError(null); after?.(); onChanged(); void history.reload(true); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  };
  const saveDetails = () => {
    const games = edit.score.split(/[,;]/).map((s) => s.trim()).filter(Boolean).map((s) => s.split(/[-–:]/).map((n) => Number(n.trim())));
    if (games.some((g) => g.length !== 2 || g.some((n) => !Number.isInteger(n) || n < 0))) { setError("Write the score as games, e.g. 11-7, 8-11, 11-9"); return; }
    void act(() => api.patch(`/matches/${match.id}`, { event: edit.event.trim() || null, date: edit.date || null, score: games.map(([us, them]) => ({ us, them })) }));
  };

  return (
    <div className="db-grid setup">
      {error && <p className="form-error span-12" role="alert">{error}</p>}

      <CameraView match={match} canEdit={canEdit} busy={busy} act={act} />

      <article className="panel span-12" id="mark-court">
        <header><p className="eyebrow">1 · Court calibration{match.camera_unsteady ? " · not needed, the camera moves" : ""}</p><span className="chip">{calibration ? `${calibration.quality} · ${calibration.source}` : "not calibrated"}</span></header>
        <CalibrationEditor key={match.id} oneSide={match.view === "one_side"} matchId={match.id} videoUrl={videoUrl} playhead={playhead} calibration={calibration} suggestion={suggestion} landmarks={landmarks}
          canEdit={canEdit} onSaved={() => onChanged()} />
      </article>

      <WhoIsWho match={match} tracks={tracks} playhead={playhead} everyone={everyone} canEdit={canEdit} busy={busy} act={act} onSeek={onSeek} />

      <article className="panel span-6">
        <header><p className="eyebrow">Processing record</p>{run && <span className="chip">{run.status}{run.attempts && run.attempts > 1 ? ` · attempt ${run.attempts}` : ""}</span>}</header>
        {!match.asset && canEdit && (
          <label className="drop compact">
            <input type="file" accept="video/*,.mkv,.avi" disabled={upload !== null}
              onChange={(e) => { const f = e.target.files?.[0]; if (!f) return; setUpload(0); uploadVideo(match.id, f, setUpload).then(() => { setError(null); onChanged(); void runs.reload(); }).catch((err) => setError((err as Error).message)).finally(() => setUpload(null)); }} />
            <b>{upload !== null ? `Uploading… ${Math.round(upload * 100)}%` : "Add this match's video"}</b>
            <span className="mono dim">Rights were confirmed when the match was created</span>
          </label>
        )}
        {run ? (
          <>
            <ul className="stages">
              {STAGES.map((name) => {
                const s = run.manifest?.stages?.[name];
                return (
                  <li key={name} className={`st-${s?.status ?? "pending"}`}>
                    <i aria-hidden="true" /><b>{STAGE_LABEL[name]}</b>
                    <span>{s ? s.detail || s.status : run.stage === name ? "running…" : "waiting"}{s?.model_version && <em className="mono"> · {s.model_version}</em>}</span>
                    {s?.warnings?.map((w) => <small key={w} className="warn">{w}</small>)}
                  </li>
                );
              })}
            </ul>
            {run.error && <p className="form-error">{run.error}</p>}
            <dl className="lineage-list mono">
              <div><dt>Pipeline</dt><dd>{run.pipeline_version}</dd></div>
              <div><dt>Config</dt><dd>{run.config_hash?.slice(0, 12) ?? "—"}</dd></div>
              <div><dt>Input</dt><dd title={run.input_sha256 ?? ""}>{run.input_sha256 ? `sha256 ${run.input_sha256.slice(0, 12)}…` : "—"}</dd></div>
              <div><dt>Compute</dt><dd>{run.compute_seconds ? `${run.compute_seconds.toFixed(0)} s${run.gpu_seconds ? ` (${run.gpu_seconds.toFixed(0)} s GPU)` : ""}` : "—"}</dd></div>
              {match.asset && <div><dt>Video</dt><dd>{match.asset.width}×{match.asset.height} · {match.asset.fps} fps · {fileSize(match.asset.size_bytes)}</dd></div>}
            </dl>
            {canEdit && match.asset && !["queued", "processing"].includes(match.status) && (
              <button className="btn small" disabled={busy} onClick={() => void act(() => api.post(`/matches/${match.id}/runs`), () => void runs.reload())}>
                {match.status === "failed" ? "Retry processing" : "Process again"}
              </button>
            )}
          </>
        ) : !match.asset ? null : <p className="empty">Loading the processing record…</p>}
      </article>

      <article className="panel span-6">
        <header><p className="eyebrow">Match details</p><span className="chip dim">{CAMERA_LABEL[match.camera_profile]}</span></header>
        <div className="fields">
          <label>Event<input value={edit.event} onChange={(e) => setEdit({ ...edit, event: e.target.value })} disabled={!canEdit} maxLength={200} /></label>
          <label>Date<input type="date" value={edit.date} onChange={(e) => setEdit({ ...edit, date: e.target.value })} disabled={!canEdit} /></label>
          <label className="wide">Game scores (us-them)<input placeholder="11-7, 8-11, 11-9" value={edit.score} onChange={(e) => setEdit({ ...edit, score: e.target.value })} disabled={!canEdit} /></label>
        </div>
        {canEdit && <button className="btn small" onClick={saveDetails} disabled={busy}>Save details</button>}
        <div className="exports">
          <p className="eyebrow">Export</p>
          <Link className="btn small" href={`/dashboard/matches/${match.id}/report`}>Printable report</Link>
          <button className="btn small ghost" onClick={() => void act(() => api.download(`/matches/${match.id}/export/events.csv`, "events.csv"))}>Shots CSV</button>
          <button className="btn small ghost" onClick={() => void act(() => api.download(`/matches/${match.id}/export/rallies.csv`, "rallies.csv"))}>Rallies CSV</button>
        </div>
        {isOwner && (
          <div className="danger-zone">
            <p className="eyebrow">Delete</p>
            <p className="dim small">Deletes the {match.asset?.in_place ? "" : "video, "}tracks, rallies, shots, corrections, metrics and insights of this match. Only an audit entry remains. This cannot be undone.{match.asset?.in_place && ` The original video, ${match.asset.filename}, stays in your own folder.`}</p>
            <button className="btn small ghost danger" disabled={busy || match.status === "processing"} onClick={() => {
              if (window.prompt(`Type DELETE to permanently delete this match${match.asset?.in_place ? "" : " and its video"}.`) !== "DELETE") return;
              setBusy(true);
              api.del(`/matches/${match.id}`, { confirm: "delete" }).then(() => router.replace("/dashboard/matches")).catch((e) => { setError((e as Error).message); setBusy(false); });
            }}>{match.asset?.in_place ? "Delete match" : "Delete match and video"}</button>
          </div>
        )}
      </article>

      <article className="panel span-12">
        <header><p className="eyebrow">History</p><span className="chip dim">{history.data?.length ?? 0} entries</span></header>
        <ul className="history">
          {history.data?.slice(0, 40).map((h) => {
            const changed = h.detail.changed as Record<string, { from: unknown; to: unknown }> | undefined;
            return (
              <li key={h.id}>
                <span className="mono dim">{dateTime(h.created_at)}</span>
                <span><b>{ACTIONS[h.action] ?? h.action}</b> · {h.actor}
                  {changed && <small>{Object.entries(changed).map(([k, v]) => `${k}: ${JSON.stringify(v.from)} → ${JSON.stringify(v.to)}`).join("; ")}</small>}
                </span>
              </li>
            );
          })}
        </ul>
        <div className="corrections">
          <p className="eyebrow">Corrections · {corrections.data?.length ?? 0}</p>
          {!corrections.data?.length ? <p className="dim small">Change a shot, a rally or a player identity to record a correction. The model&rsquo;s original value is kept alongside it.</p> : (
            <ul>
              {corrections.data.slice(0, 30).map((c) => (
                <li key={c.id} className="mono"><span>{dateTime(c.created_at)}</span>{c.object_type.replace("_", " ")} · {c.field} <s>{c.original_value}</s> → <b>{c.corrected_value}</b> · {c.user_name}</li>
              ))}
            </ul>
          )}
        </div>
      </article>
    </div>
  );
}
