"use client";

import { useEffect, useRef, useState } from "react";
import { api, type Match, type MatchGroup } from "@/lib/api";

type Props = { workspaceId: string; matches: Match[]; onClose: () => void; onCreated: (groupId: string) => void };

/** Turn several videos of one match into one match with parts. The order they are ticked in is the order they are played in. */
export default function CombineDialog({ workspaceId, matches, onClose, onCreated }: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  const [name, setName] = useState("");
  const [chosen, setChosen] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { ref.current?.showModal(); }, []);
  const ready = name.trim().length > 0 && chosen.length > 1;

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!ready || busy) return;
    setBusy(true);
    try { onCreated((await api.post<MatchGroup>(`/workspaces/${workspaceId}/groups`, { name: name.trim(), match_ids: chosen })).id); }
    catch (err) { setError((err as Error).message); setBusy(false); }
  };

  return (
    <dialog ref={ref} className="db-dialog" onClose={onClose} aria-labelledby="cb-title">
      <form onSubmit={submit}>
        <header><h2 id="cb-title" className="display">Combine videos</h2><button type="button" className="x" onClick={() => ref.current?.close()} aria-label="Close">×</button></header>
        <p className="dim small">Use this when one match was filmed as several videos. Tick them in the order they were played. Each keeps its own court and players, and you can take them apart again.</p>
        <div className="fields one"><label>Name of the match<input value={name} onChange={(e) => setName(e.target.value)} maxLength={200} disabled={busy} placeholder="e.g. Sunday final" required /></label></div>
        <div className="combine-list">
          {matches.map((m) => {
            const at = chosen.indexOf(m.id);
            return (
              <label key={m.id}><input type="checkbox" checked={at >= 0} disabled={busy} onChange={() => setChosen(at >= 0 ? chosen.filter((c) => c !== m.id) : [...chosen, m.id])} />
                <span><b>{m.title.us} vs {m.title.them}</b><small>{m.event ?? "Untitled match"}</small></span>{at >= 0 && <i className="mono">{at + 1}</i>}</label>
            );
          })}
        </div>
        {error && <p className="form-error" role="alert">{error}</p>}
        <footer><span className="mono dim small">{chosen.length < 2 ? "Tick at least two videos" : !name.trim() ? "Give the match a name" : `${chosen.length} parts`}</span>
          <button className="btn primary" disabled={!ready || busy}>Combine</button></footer>
      </form>
    </dialog>
  );
}
