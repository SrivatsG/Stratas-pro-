"use client";

import { useEffect, useRef, useState } from "react";
import { api, type Asset, type Match } from "@/lib/api";
import { fileSize } from "@/lib/format";

const RIGHTS = "I confirm I have permission to upload and process this footage, and that it may be stored for analysis in this workspace. It will not be used to train shared models without separate opt-in.";

type UploadTarget = { asset: Asset; upload: { method: string; url: string; headers: Record<string, string> } };

/** Send a file for an existing match: ask for a target, upload straight to storage, then start processing. */
export async function uploadVideo(matchId: string, file: File, onProgress: (f: number) => void): Promise<void> {
  const target = await api.post<UploadTarget>(`/matches/${matchId}/upload`, { filename: file.name, content_type: file.type || null, size_bytes: file.size });
  await api.upload(target.upload, file, onProgress);
  await api.post(`/assets/${target.asset.id}/complete`);
}

export default function NewMatchDialog({ workspaceId, onClose, onCreated }: { workspaceId: string; onClose: () => void; onCreated: (match: Match) => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const [form, setForm] = useState({ event: "", date: "", us1: "", us2: "", them1: "", them2: "", format: "doubles", camera: "fixed_elevated", view: "full" });
  const [hidden, setHidden] = useState<string[]>(["them1", "them2"]);     // one-sided footage: who the camera does not see
  const [rights, setRights] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [phase, setPhase] = useState<"form" | "creating" | "uploading" | "starting">("form");
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const created = useRef<Match | null>(null);

  useEffect(() => { ref.current?.showModal(); }, []);
  const singles = form.format === "singles";
  const names = singles ? [form.us1, form.them1] : [form.us1, form.us2, form.them1, form.them2];
  const slots = (singles ? ["us1", "them1"] : ["us1", "us2", "them1", "them2"]) as ("us1" | "us2" | "them1" | "them2")[];
  const oneSide = form.view === "one_side";
  const someone = !oneSide || slots.some((k) => !hidden.includes(k));
  const ready = rights && someone && names.every((n) => n.trim().length > 0);
  const entry = (key: (typeof slots)[number]) => ({ name: form[key].trim(), in_view: !oneSide || !hidden.includes(key) });
  const busy = phase !== "form";
  const set = (key: keyof typeof form) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => setForm({ ...form, [key]: e.target.value });

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!ready || busy) return;
    setError(null);
    try {
      if (!created.current) {
        setPhase("creating");
        created.current = await api.post<Match>(`/workspaces/${workspaceId}/matches`, {
          event: form.event.trim() || null, date: form.date || null, format: form.format, camera_profile: form.camera, view: form.view,
          team_us: slots.filter((k) => k.startsWith("us")).map(entry),
          team_them: slots.filter((k) => k.startsWith("them")).map(entry),
          rights_confirmed: rights,
        });
      }
      if (file) {
        setPhase("uploading");
        await uploadVideo(created.current.id, file, setProgress);
        setPhase("starting");
      }
      onCreated(created.current);
    } catch (err) {
      setError((err as Error).message);
      setPhase("form");
    }
  };

  return (
    <dialog ref={ref} className="db-dialog" onClose={onClose} onCancel={(e) => { if (busy) e.preventDefault(); }} aria-labelledby="nm-title">
      <form onSubmit={submit}>
        <header><h2 id="nm-title" className="display">New match</h2><button type="button" className="x" onClick={() => !busy && ref.current?.close()} aria-label="Close" disabled={busy}>×</button></header>
        <label className="drop">
          <input type="file" accept="video/mp4,video/quicktime,video/x-matroska,video/webm,.mp4,.mov,.m4v,.mkv,.avi,.webm" disabled={busy}
            onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          <b>{file ? file.name : "Choose match video"}</b>
          <span className="mono dim">{file ? fileSize(file.size) : "MP4 / MOV · camera fixed in place, whole court if you can · optional, can be added later"}</span>
        </label>
        <div className="fields">
          <label>Event<input placeholder="e.g. Chennai Club Series" value={form.event} onChange={set("event")} disabled={busy} maxLength={200} /></label>
          <label>Date<input type="date" value={form.date} onChange={set("date")} disabled={busy} /></label>
          <label>Format<select value={form.format} onChange={set("format")} disabled={busy || !!created.current}>
            <option value="doubles">Doubles</option><option value="mixed_doubles">Mixed doubles</option><option value="singles">Singles</option></select></label>
          <label>Camera<select value={form.camera} onChange={set("camera")} disabled={busy}>
            <option value="fixed_elevated">Fixed elevated</option><option value="fixed_baseline">Fixed baseline</option><option value="other">Other (results less reliable)</option></select></label>
          <label className="wide">What does the camera see?<select value={form.view} onChange={set("view")} disabled={busy || !!created.current}>
            <option value="full">The whole court</option><option value="one_side">Mostly one side of the court</option></select></label>
          <label>{singles ? "Your player" : "Your team"}<input placeholder="Player name" value={form.us1} onChange={set("us1")} disabled={busy || !!created.current} required /></label>
          {!singles && <label>Partner<input placeholder="Player name" value={form.us2} onChange={set("us2")} disabled={busy || !!created.current} required /></label>}
          <label>Opponent<input placeholder="Player name" value={form.them1} onChange={set("them1")} disabled={busy || !!created.current} required /></label>
          {!singles && <label>Opponent partner<input placeholder="Player name" value={form.them2} onChange={set("them2")} disabled={busy || !!created.current} required /></label>}
        </div>
        {oneSide && (
          <fieldset className="camview-people">
            <legend>Who is in the picture?</legend>
            {slots.map((k, i) => (
              <label key={k}><input type="checkbox" checked={!hidden.includes(k)} disabled={busy || !!created.current}
                onChange={(e) => setHidden(e.target.checked ? hidden.filter((h) => h !== k) : [...hidden, k])} />{names[i].trim() || (k.startsWith("us") ? "Your team" : "Opponent") + (singles ? "" : k.endsWith("1") ? " 1" : " 2")}</label>
            ))}
            <p className="dim small">Stats cover these players only. Keep the phone still, on a tripod or the fence, or there will be no heat maps.</p>
          </fieldset>
        )}
        <label className="rights">
          <input type="checkbox" checked={rights} onChange={(e) => setRights(e.target.checked)} disabled={busy || !!created.current} />
          <span>{RIGHTS}</span>
        </label>
        {phase === "uploading" && (
          <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress * 100)} aria-label="Upload progress">
            <i style={{ width: `${progress * 100}%` }} /><span className="mono">{Math.round(progress * 100)}% uploaded</span>
          </div>
        )}
        {error && <p className="form-error" role="alert">{error}</p>}
        <footer>
          <span className="mono dim small">
            {phase === "creating" ? "Creating the match…" : phase === "uploading" ? "Keep this window open until the upload finishes" : phase === "starting" ? "Starting processing…"
              : !rights ? "Upload is blocked until rights are confirmed" : !someone ? "Tick at least one player in the picture" : !ready ? "Enter the player names" : file ? "Ready to upload and process" : "Ready — no video chosen"}
          </span>
          <button className="btn primary" disabled={!ready || busy}>{file ? "Start processing" : "Create match"}</button>
        </footer>
      </form>
    </dialog>
  );
}
