"use client";

import { useState } from "react";
import { useSession } from "@/components/Session";
import { api, type AuditRow, type Member } from "@/lib/api";
import { dateTime } from "@/lib/format";
import { useLoad } from "@/lib/useLoad";

export default function Settings() {
  const { workspace, isOwner, user, refresh } = useSession();
  const members = useLoad<Member[]>(`/workspaces/${workspace.id}/members`);
  const audit = useLoad<AuditRow[]>(`/workspaces/${workspace.id}/audit?limit=200`);
  const [name, setName] = useState(workspace.name);
  const [retention, setRetention] = useState(workspace.retention_days?.toString() ?? "");
  const [invite, setInvite] = useState({ email: "", role: "coach" });
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);

  const run = async (fn: () => Promise<unknown>, message: string) => {
    try { await fn(); setError(null); setSaved(message); await refresh(); void members.reload(true); void audit.reload(true); }
    catch (e) { setError((e as Error).message); setSaved(null); }
  };
  const saveWorkspace = () => {
    const days = retention.trim() === "" ? null : Number(retention);
    if (days !== null && (!Number.isInteger(days) || days < 1)) { setError("Retention must be a whole number of days, or empty to keep matches until deleted"); return; }
    void run(() => api.patch(`/workspaces/${workspace.id}`, days === null ? { name: name.trim(), clear_retention: true } : { name: name.trim(), retention_days: days }), "Workspace saved");
  };

  return (
    <div className="db-page">
      <div className="db-head"><div><p className="eyebrow">Access, retention and audit</p><h1 className="display">Workspace</h1></div></div>
      {error && <p className="form-error" role="alert">{error}</p>}
      {saved && <p className="form-ok" role="status">{saved}</p>}
      <div className="db-grid">
        <article className="panel span-6">
          <header><p className="eyebrow">Settings</p><span className="chip">{workspace.role}</span></header>
          <div className="fields one">
            <label>Workspace name<input value={name} onChange={(e) => setName(e.target.value)} disabled={!isOwner} maxLength={200} /></label>
            <label>Delete matches automatically after (days)
              <input inputMode="numeric" placeholder="Empty = keep until deleted by hand" value={retention} onChange={(e) => setRetention(e.target.value)} disabled={!isOwner} />
              <small className="hint">Applies to the video and everything derived from it. Runs with the scheduled purge job.</small>
            </label>
          </div>
          <label className="rights">
            <input type="checkbox" checked={workspace.training_opt_in} disabled={!isOwner}
              onChange={(e) => void run(() => api.patch(`/workspaces/${workspace.id}`, { training_opt_in: e.target.checked }), e.target.checked ? "Training use enabled" : "Training use disabled")} />
            <span>Allow verified labels from this workspace&rsquo;s footage to be exported for model training. Off by default. Nothing is used for shared models without this.</span>
          </label>
          {isOwner && <button className="btn small" onClick={saveWorkspace} disabled={!name.trim()}>Save settings</button>}
        </article>

        <article className="panel span-6">
          <header><p className="eyebrow">Members</p><span className="chip dim">{members.data?.length ?? 0}</span></header>
          <ul className="members">
            {members.data?.map((m) => (
              <li key={m.user_id}>
                <span><b>{m.name}</b><small className="mono">{m.email}</small></span>
                <span className="chip">{m.role}</span>
                {isOwner && m.role !== "owner" && m.user_id !== user.id && (
                  <button className="linkish" onClick={() => { if (window.confirm(`Remove ${m.name} from this workspace?`)) void run(() => api.del(`/workspaces/${workspace.id}/members/${m.user_id}`), "Member removed"); }}>remove</button>
                )}
              </li>
            ))}
          </ul>
          {isOwner && (
            <form className="invite" onSubmit={(e) => { e.preventDefault(); void run(() => api.post(`/workspaces/${workspace.id}/members`, invite).then(() => setInvite({ ...invite, email: "" })), "Member added"); }}>
              <input type="email" placeholder="Email of an existing account" aria-label="Email" value={invite.email} onChange={(e) => setInvite({ ...invite, email: e.target.value })} required />
              <select aria-label="Role" value={invite.role} onChange={(e) => setInvite({ ...invite, role: e.target.value })}>
                <option value="coach">Coach · can edit</option><option value="analyst">Analyst · can edit</option><option value="viewer">Viewer · read only</option>
              </select>
              <button className="btn small">Add</button>
            </form>
          )}
          <p className="dim small">Only the owner can delete matches, change these settings or manage members. Viewers cannot change anything.</p>
        </article>

        <article className="panel span-12">
          <header><p className="eyebrow">Audit trail</p><span className="chip dim">latest {audit.data?.length ?? 0}</span></header>
          <div className="lib audit" role="table" aria-label="Audit trail">
            <div className="lib-head mono" role="row"><span>When</span><span>Who</span><span>Action</span><span>Object</span><span>Detail</span></div>
            {audit.data?.map((a) => (
              <div key={a.id} className="lib-row" role="row">
                <span className="mono small">{dateTime(a.created_at)}</span>
                <span>{a.actor}</span>
                <span className="mono small">{a.action}</span>
                <span className="mono small dim">{a.object_type ?? "—"} {a.object_id?.slice(0, 8) ?? ""}</span>
                <span className="small dim detail">{Object.keys(a.detail).length ? JSON.stringify(a.detail).slice(0, 140) : ""}</span>
              </div>
            ))}
          </div>
        </article>
      </div>
    </div>
  );
}
