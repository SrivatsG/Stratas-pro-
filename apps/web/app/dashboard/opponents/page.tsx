"use client";

import Link from "next/link";
import Info, { GlossaryProvider } from "@/components/Glossary";
import { useSession } from "@/components/Session";
import { type Opponent } from "@/lib/api";
import { useLoad } from "@/lib/useLoad";

export default function Opponents() {
  const { workspace } = useSession();
  const { data, error } = useLoad<Opponent[]>(`/workspaces/${workspace.id}/opponents`);
  return (
    <GlossaryProvider>
      <div className="db-page">
        <div className="db-head">
          <div><p className="eyebrow">Opponent scouting · across matches</p><h1 className="display">Opponents</h1></div>
        </div>
        {error && <p className="form-error" role="alert">{error}</p>}
        {data?.length === 0 && <p className="empty">No opponents yet. They appear here once matches are in the library.</p>}
        <section className="people wide">
          {data?.map((o) => (
            <article className="panel person" key={o.key}>
              <header>
                <span className="avatar lg ivory">{o.initials}</span>
                <span className={`chip ${o.insufficient ? "dim" : "lime"}`}>{o.insufficient ? "insufficient evidence" : `${o.usable_matches} matches combined`}</span>
              </header>
              <h2 className="display">{o.title}</h2>
              <div className="person-stats mono">
                <span><b>{o.record.won}–{o.record.lost}</b> head-to-head</span>
                <span><b>{o.matches}</b> match{o.matches > 1 ? "es" : ""}</span>
                <span><b>{o.rallies}</b> rallies</span>
              </div>
              {o.insufficient ? (
                <div className="tendency locked">
                  <p className="eyebrow">Tendencies</p>
                  <p>Scouting needs {o.min_matches} analysed matches against this team; {o.usable_matches} so far. No pattern is claimed from a single match.</p>
                </div>
              ) : (
                <div className="tendency">
                  <p className="eyebrow">Tendencies</p>
                  <ul className="tend-list">
                    {o.tendencies.map((t) => (
                      <li key={t.label}>
                        <span>{t.label} <Info id={t.metric_id} /></span>
                        <b className="mono">{t.value}%</b>
                        <small className="mono">{t.count} of {t.n} · ranged {t.range[0]}–{t.range[1]}% over {t.matches} matches</small>
                      </li>
                    ))}
                  </ul>
                  <p className="dim small">{o.caveat}</p>
                </div>
              )}
              <p className="small evidence-links">Evidence: {o.match_ids.map((id, i) => <Link key={id} href={`/dashboard/matches/${id}`} className="linkish">match {i + 1}</Link>)}</p>
            </article>
          ))}
        </section>
      </div>
    </GlossaryProvider>
  );
}
