"use client";

import { useCallback, useMemo, useState } from "react";
import LiveCourt, { type CourtShot } from "@/components/LiveCourt";
import InsightCard from "@/components/InsightCard";
import { HeadToHead, PointFlow, ShotMix, ZoneMap } from "@/components/charts";
import {
  SHOT_CLASSES, headToHead, insights, match, players, rallies, rallyFlow, shotDistribution, zones,
  type ShotClass,
} from "@/lib/sample-data";

const TABS = ["Overview", "Rallies", "Court", "Shots", "Insights"] as const;
type Tab = (typeof TABS)[number];
type Correction = { eventId: string; rally: number; from: ShotClass; to: ShotClass; at: string };

function Glossary({ term, children }: { term: string; children: React.ReactNode }) {
  return (
    <details className="glossary">
      <summary aria-label={`Definition: ${term}`}>i</summary>
      <div><b>{term}</b><p>{children}</p></div>
    </details>
  );
}

export default function MatchReview() {
  const [tab, setTab] = useState<Tab>("Overview");
  const [selected, setSelected] = useState(18);
  const [filter, setFilter] = useState<"All" | "Won" | "Lost" | "Review">("All");
  const [corrections, setCorrections] = useState<Correction[]>([]);
  const [live, setLive] = useState<CourtShot | null>(null);
  const onShot = useCallback((s: CourtShot) => setLive(s), []);

  const shown = useMemo(() => rallies.filter((r) =>
    filter === "All" ? true : filter === "Won" ? r.winner === "us" : filter === "Lost" ? r.winner === "them" : r.needsReview), [filter]);
  const rally = rallies.find((r) => r.id === selected) ?? rallies[0];
  const corrected = (id: string) => corrections.findLast((c) => c.eventId === id);

  const openRally = (id: number) => { setSelected(id); setTab("Rallies"); };
  const correct = (eventId: string, from: ShotClass, to: ShotClass) => {
    const original = corrections.find((c) => c.eventId === eventId)?.from ?? from;
    setCorrections((cs) => [...cs, { eventId, rally: rally.id, from: original, to, at: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) }]);
  };

  const flat = rallyFlow.flatMap((g) => g.results);

  return (
    <div className="db-page">
      <div className="db-top">
        <p className="crumb mono">Matches <span>/</span> <b>{match.title.us} vs {match.title.them}</b></p>
        <div className="db-actions">
          <span className="chip lime"><i className="dot" />Processing complete</span>
          <button className="btn small">Share</button>
          <button className="btn small primary">Export report</button>
        </div>
      </div>

      <section className="scoreboard" aria-label="Score">
        <div className="sb-team us">
          <span className="sb-badge lime">US</span>
          <div><b>{match.title.us}</b><small className="mono">{players.us.map((p) => p.name).join(" · ")}</small></div>
        </div>
        <div className="sb-center">
          <div className="sb-games" role="table" aria-label="Game scores">
            {match.games.map((g, i) => (
              <div key={i} role="row" className="sb-game">
                <small className="mono">G{i + 1}</small>
                <b className={g.us > g.them ? "win" : ""}>{g.us}</b>
                <b className={g.them > g.us ? "win" : ""}>{g.them}</b>
              </div>
            ))}
          </div>
          <p className="sb-result display">{match.result.us}<span>–</span>{match.result.them}</p>
        </div>
        <div className="sb-team them">
          <div><b>{match.title.them}</b><small className="mono">{players.them.map((p) => p.name).join(" · ")}</small></div>
          <span className="sb-badge ivory">OPP</span>
        </div>
        <p className="sb-meta mono">
          {match.event} · {match.format} · {match.date} · {match.camera} · {match.duration}
          <span className="lineage" title={Object.entries(match.lineage).map(([k, v]) => `${k}: ${v}`).join("\n")}> · lineage {match.lineage.pipeline}</span>
        </p>
      </section>

      <div className="db-tabs" role="tablist" aria-label="Match views">
        {TABS.map((t) => (
          <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? "active" : ""} onClick={() => setTab(t)}>
            {t}{t === "Rallies" && <span className="count mono">{rallies.filter((r) => r.needsReview).length}</span>}
          </button>
        ))}
      </div>

      {tab === "Overview" && (
        <div className="db-grid">
          <article className="panel video-panel">
            <header>
              <p className="eyebrow">Video review</p>
              <span className="chip dim">Simulated replay · sample</span>
            </header>
            <div className="video-box">
              <LiveCourt variant="panel" onShot={onShot} className="video-canvas" label="Simulated replay of a tracked rally" />
              <div className="video-hud mono">
                <span>RALLY {live?.rally ?? 18}</span>
                <span className="lime">{(live?.cls ?? "dink").toUpperCase()} {(live?.conf ?? 0.78).toFixed(2)}</span>
                <span>{live?.hitter ?? "MR"} · {live?.clock ?? "14:22"}</span>
              </div>
            </div>
            <div className="timeline" aria-label="Match timeline: each tick is a rally">
              {flat.map((r, i) => {
                const id = i + 1;
                const known = rallies.find((x) => x.id === id);
                return (
                  <button key={i} className={`tick ${r ? "won" : "lost"} ${known ? "has" : ""} ${selected === id ? "sel" : ""}`}
                    title={`Rally ${id} · ${r ? "won" : "lost"}${known ? " · open" : ""}`} onClick={() => known && openRally(id)} disabled={!known} />
                );
              })}
            </div>
            <div className="timeline-legend mono"><span><i className="sw lime" /> won</span><span><i className="sw hatch" /> lost</span><span className="dim">raised ticks open in the rally explorer</span></div>
          </article>

          <article className="panel">
            <header><p className="eyebrow">Match stats</p><Glossary term="Kitchen arrival">Both players of the returning team within 0.6 m of the non-volley line before the fifth shot. Denominator: return games.</Glossary></header>
            <HeadToHead rows={headToHead} us={match.title.us} them={match.title.them} />
          </article>

          <article className="panel span-12">
            <header><p className="eyebrow">Momentum · rally margin</p><Glossary term="Rally margin">Running total of rallies won minus rallies lost, in match order. Includes side-out rallies, so it is not the scoreboard.</Glossary></header>
            <PointFlow flow={rallyFlow} games={match.games} />
          </article>

          <div className="span-7"><InsightCard insight={insights[0]} onClip={openRally} /></div>
          <article className="panel span-5">
            <header><p className="eyebrow">Contact zones · rallies won</p><span className="chip">n = {zones.n.won}</span></header>
            <ZoneMap shares={zones.won} n={zones.n.won} caption="Rallies won" />
          </article>
        </div>
      )}

      {tab === "Rallies" && (
        <div className="db-grid">
          <article className="panel span-7">
            <header>
              <p className="eyebrow">Rally explorer</p>
              <div className="filters" role="group" aria-label="Filter rallies">
                {(["All", "Won", "Lost", "Review"] as const).map((f) => (
                  <button key={f} aria-pressed={filter === f} onClick={() => setFilter(f)}>{f === "Review" ? "Needs review" : f}</button>
                ))}
              </div>
            </header>
            <div className="timing" role="table" aria-label="Rallies">
              <div className="timing-head mono" role="row"><span>#</span><span>Start</span><span>Len</span><span>Tag</span><span>Shots</span><span>Result</span><span>Conf</span></div>
              {shown.map((r) => (
                <button key={r.id} role="row" className={`timing-row ${selected === r.id ? "sel" : ""}`} onClick={() => setSelected(r.id)}>
                  <span className="mono id">{r.id}</span>
                  <span className="mono">{r.start}</span>
                  <span className="mono">{r.duration}</span>
                  <span className="tag">{r.tag}{r.needsReview && <i className="flag">review</i>}</span>
                  <span className="mono">{r.shots}</span>
                  <span className={`result ${r.winner}`}>{r.winner === "us" ? "Won" : "Lost"}<small>{r.endedBy}</small></span>
                  <span className={`mono conf ${r.confidence >= 0.85 ? "hi" : r.confidence < 0.8 ? "lo" : ""}`}>{r.confidence.toFixed(2)}</span>
                </button>
              ))}
              {shown.length === 0 && <p className="empty">No rallies match this filter.</p>}
            </div>
          </article>

          <article className="panel span-5 rally-detail">
            <header>
              <p className="eyebrow">Rally {rally.id} · shot events</p>
              <span className={`chip ${rally.winner === "us" ? "lime" : ""}`}>{rally.winner === "us" ? "Won" : "Lost"} · {rally.endedBy}</span>
            </header>
            <ol className="seq">
              {rally.sequence.map((e) => {
                const c = corrected(e.id);
                const cls = c?.to ?? e.shotClass;
                return (
                  <li key={e.id} className={c ? "is-corrected" : ""}>
                    <span className="mono t">{e.t}</span>
                    <span className="mono who">{e.actor}</span>
                    <label className="cls">
                      <span className="sr-only">Shot class for {e.id}</span>
                      <select value={cls} onChange={(ev) => correct(e.id, e.shotClass, ev.target.value as ShotClass)}>
                        {SHOT_CLASSES.map((s) => <option key={s} value={s}>{s}</option>)}
                      </select>
                    </label>
                    <span className="mono conf">{e.shotClass === "unknown" ? "—" : e.confidence.toFixed(2)}</span>
                    <span className={`prov mono ${c ? "lime" : ""}`}>{c ? `was ${c.from}` : e.provenance === "coach_verified" ? "verified" : "model"}</span>
                  </li>
                );
              })}
            </ol>
            <div className="corrections">
              <p className="eyebrow">Corrections · {corrections.length}</p>
              {corrections.length === 0 ? <p className="dim small">Change a shot class to record a correction. The model’s original label is kept alongside it.</p> : (
                <ul>
                  {[...corrections].reverse().map((c, i) => (
                    <li key={i} className="mono"><span>{c.at}</span> R{c.rally} · {c.eventId.split("-")[1]} <s>{c.from}</s> → <b>{c.to}</b></li>
                  ))}
                </ul>
              )}
            </div>
          </article>
        </div>
      )}

      {tab === "Court" && (
        <div className="db-grid">
          <article className="panel span-12">
            <header><p className="eyebrow">Contact zones · our team</p><Glossary term="Contact zone">Court zone of the tracked player at each of our shot contacts, from calibrated positions. Tracks below 0.6 confidence are excluded.</Glossary></header>
            <div className="zone-pair wide">
              <ZoneMap shares={zones.won} n={zones.n.won} caption="Rallies won" />
              <ZoneMap shares={zones.lost} n={zones.n.lost} caption="Rallies lost" />
            </div>
            <p className="obs">In won rallies, 58% of contacts came from the kitchen zones versus 34% in lost rallies. Observational — formation and outcome are associated, not shown to be causal.</p>
          </article>
        </div>
      )}

      {tab === "Shots" && (
        <div className="db-grid">
          <article className="panel span-7">
            <header><p className="eyebrow">Shot mix · both teams</p><Glossary term="Shot class">Model candidate from a short clip around each contact; coach-verified labels override it. “Unknown” is used when the angle cannot support a call.</Glossary></header>
            <ShotMix data={shotDistribution} />
          </article>
          <article className="panel span-5 tiles">
            {(() => {
              const total = shotDistribution.reduce((a, d) => a + d.count, 0);
              const unknown = shotDistribution.find((d) => d.cls === "unknown")!.count;
              const low = shotDistribution.filter((d) => d.cls !== "unknown" && d.conf < 0.75).map((d) => d.cls);
              return (
                <>
                  <div className="tile"><p className="eyebrow">Shot events</p><b className="display">{total}</b></div>
                  <div className="tile"><p className="eyebrow">Unknown share</p><b className="display">{((unknown / total) * 100).toFixed(1)}<small>%</small></b><span className="dim small">{unknown} contacts not classifiable from this angle</span></div>
                  <div className="tile"><p className="eyebrow">Below 0.75 avg confidence</p><b className="tile-list">{low.join(" · ")}</b><span className="dim small">Prioritised in the review queue</span></div>
                </>
              );
            })()}
          </article>
        </div>
      )}

      {tab === "Insights" && (
        <div className="db-grid">
          {insights.map((ins) => <div className="span-6" key={ins.id}><InsightCard insight={ins} onClip={openRally} /></div>)}
          <p className="span-12 dim small">Feedback is stored separately from verified events and does not change any model.</p>
        </div>
      )}
    </div>
  );
}
