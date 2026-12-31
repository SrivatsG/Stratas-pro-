"use client";

import Link from "next/link";
import { useState } from "react";
import { useSession } from "@/components/Session";
import { Spark } from "@/components/charts";
import { api, type Profile, type RosterPlayer } from "@/lib/api";
import { shortDate } from "@/lib/format";
import { useLoad } from "@/lib/useLoad";

const TIERS = ["Tier 0 · Prospect", "Tier 1 · Emerging", "Tier 2 · Development", "Tier 3 · Professional", "Tier 4 · Elite"];

function PlayerCard({ player }: { player: RosterPlayer }) {
  const [kind, setKind] = useState<Profile["kind"] | null>(null);      // null: whichever they play more
  const { data: profile } = useLoad<Profile>(`/players/${player.id}/profile${kind ? `?kind=${kind}` : ""}`);
  const [open, setOpen] = useState(false);
  const trend = profile?.trend.map((t) => t.win_rate ?? 0) ?? [];
  const kitchen = profile?.zones ? Math.round(profile.zones.kitchenL + profile.zones.kitchenR) : null;
  return (
    <article className="panel person">
      <header>
        <span className="avatar lg">{player.initials}</span>
        <span className="chip">{player.tier !== null ? TIERS[player.tier] : "No tier set"}</span>
      </header>
      <h2 className="display">{player.name}</h2>
      {profile && profile.kinds.singles > 0 && (
        <div className="filters" role="group" aria-label={`${player.name}: singles or doubles`}>
          {(["doubles", "singles"] as const).filter((k) => profile.kinds[k] > 0).map((k) => (
            <button key={k} aria-pressed={profile.kind === k} onClick={() => setKind(k)}>{k === "singles" ? "Singles" : "Doubles"} {profile.kinds[k]}</button>
          ))}
        </div>
      )}
      {!profile ? <p className="empty mono small">Loading profile…</p> : profile.insufficient ? (
        <p className="insufficient mono">Insufficient evidence · {profile.matches.length} match{profile.matches.length === 1 ? "" : "es"} on record, none with enough reviewed rallies to combine</p>
      ) : (
        <>
          <div className="person-stats mono">
            <span><b>{profile.totals.rally_win_rate ?? "—"}%</b> rallies won</span>
            <span><b>{profile.included_matches}</b> match{profile.included_matches === 1 ? "" : "es"}</span>
            {trend.length > 1 && <Spark values={trend} />}
          </div>
          <dl className="person-facts">
            <div><dt>Sample</dt><dd>{profile.totals.rallies_won} of {profile.totals.rallies_decided} rallies · {profile.totals.shots} shots</dd></div>
            <div><dt>Shot mix</dt><dd>{profile.shot_mix.slice().sort((a, b) => b.count - a.count).slice(0, 4).map((s) => `${s.cls} ${s.share}%`).join(" · ") || "—"}</dd></div>
            <div><dt>Position</dt><dd>{kitchen !== null ? `${kitchen}% of located contacts from the kitchen zones (n = ${profile.totals.shots_located})` : "No located contacts"}</dd></div>
          </dl>
        </>
      )}
      {profile && profile.matches.length > 0 && (
        <>
          <button className="linkish small" onClick={() => setOpen(!open)} aria-expanded={open}>{open ? "Hide" : "Show"} matches ({profile.matches.length})</button>
          {open && (
            <ul className="person-matches">
              {profile.matches.map((m) => (
                <li key={m.match.id} className={m.included ? "" : "excluded"}>
                  <Link href={`/dashboard/matches/${m.match.id}`}>{shortDate(m.match.date)} · {m.match.title.us} vs {m.match.title.them}</Link>
                  <span className="mono small">{m.included ? `${m.rallies_won}/${m.rallies_decided} rallies` : `not combined: ${m.flags.join("; ")}`}</span>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </article>
  );
}

export default function Players() {
  const { workspace, canEdit } = useSession();
  const { data, error, reload } = useLoad<RosterPlayer[]>(`/workspaces/${workspace.id}/players`);
  const [form, setForm] = useState<{ name: string; tier: string } | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const own = data?.filter((p) => p.is_own) ?? [];

  const add = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!form) return;
    try {
      await api.post(`/workspaces/${workspace.id}/players`, { name: form.name.trim(), is_own: true, tier: form.tier === "" ? null : Number(form.tier) });
      setForm(null); setFormError(null); void reload();
    } catch (err) { setFormError((err as Error).message); }
  };

  return (
    <div className="db-page">
      <div className="db-head">
        <div><p className="eyebrow">Player development · across matches</p><h1 className="display">Players</h1></div>
        {canEdit && <button className="btn primary" onClick={() => setForm({ name: "", tier: "" })}>+ Add player</button>}
      </div>
      {form && (
        <form className="panel inline-form" onSubmit={add}>
          <div className="fields">
            <label>Name<input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} required maxLength={200} autoFocus /></label>
            <label>Tier<select value={form.tier} onChange={(e) => setForm({ ...form, tier: e.target.value })}><option value="">Not set</option>{TIERS.map((t, i) => <option key={t} value={i}>{t}</option>)}</select></label>
          </div>
          {formError && <p className="form-error" role="alert">{formError}</p>}
          <div className="row"><button className="btn small primary" disabled={!form.name.trim()}>Add</button><button type="button" className="btn small ghost" onClick={() => setForm(null)}>Cancel</button></div>
        </form>
      )}
      {error && <p className="form-error" role="alert">{error}</p>}
      {data && own.length === 0 && <p className="empty">No players yet. Players are added automatically when you create a match, or add one here.</p>}
      <section className="people">{own.map((p) => <PlayerCard key={p.id} player={p} />)}</section>
      <p className="dim small legend-line">Profiles combine only matches computed with the current metric definitions and at least 10 recorded rallies. Singles and doubles are kept apart. Every number is a count from reviewed or candidate events; nothing here is a rating.</p>
    </div>
  );
}
