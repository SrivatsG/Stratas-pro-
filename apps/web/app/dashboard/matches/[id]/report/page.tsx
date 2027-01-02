"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { api, type Report } from "@/lib/api";
import { CAMERA_LABEL, FORMAT_LABEL, clock, dateTime, shortDate } from "@/lib/format";
import { useLoad } from "@/lib/useLoad";
import "./report.css";

const ZONES = [["kitchenL", "Kitchen L"], ["kitchenR", "Kitchen R"], ["transitionL", "Transition L"], ["transitionR", "Transition R"], ["baselineL", "Baseline L"], ["baselineR", "Baseline R"]] as const;

// Printable match report. "Print / save as PDF" uses the browser's print dialog; the export is recorded in the audit trail.
export default function ReportPage() {
  const { id } = useParams<{ id: string }>();
  const { data: report, error } = useLoad<Report>(`/matches/${id}/report`);
  const [busy, setBusy] = useState(false);
  if (error) return <div className="db-page"><p className="form-error" role="alert">{error}</p></div>;
  if (!report) return <div className="db-page"><p className="empty mono">Building report…</p></div>;

  const { match, metrics, lineage } = report;
  const v = metrics.values;
  const hidden = new Set(metrics.suppressed);
  const print = async () => {
    setBusy(true);
    try { await api.get(`/matches/${id}/report?record=true`); } catch { /* the report still prints; the audit entry is best effort */ }
    setBusy(false);
    window.print();
  };
  const bookmarked = report.rallies.filter((r) => r.bookmarked);
  const numberOf = new Map(report.rallies.map((r) => [r.id, r]));
  const fmt = (x: number | null, unit: string) => (x === null ? "—" : `${x}${unit}`);

  return (
    <div className="report-wrap">
      <div className="report-bar">
        <Link className="btn small" href={`/dashboard/matches/${id}`}>← Back to review</Link>
        <span className="dim small">Bookmark rallies in the review workspace to list them here as evidence clips.</span>
        <button className="btn small ghost" onClick={() => void api.download(`/matches/${id}/export/events.csv`, "events.csv")}>Shots CSV</button>
        <button className="btn small ghost" onClick={() => void api.download(`/matches/${id}/export/rallies.csv`, "rallies.csv")}>Rallies CSV</button>
        <button className="btn small primary" onClick={() => void print()} disabled={busy}>Print / save as PDF</button>
      </div>

      <article className="report">
        <header>
          <p className="r-eyebrow">Match report{match.is_sample ? " · SAMPLE DATA, NOT A REAL MATCH" : ""}</p>
          <h1>{match.title.us} <span>vs</span> {match.title.them}</h1>
          <p className="r-meta">{[match.event, FORMAT_LABEL[match.format], shortDate(match.date), CAMERA_LABEL[match.camera_profile]].filter(Boolean).join(" · ")}</p>
          <p className="r-meta">{match.players.us.map((p) => p.name).join(" / ")} — {match.players.them.map((p) => p.name).join(" / ")}</p>
          {match.score.length > 0 && <p className="r-score">{match.score.map((g) => `${g.us}–${g.them}`).join("   ")}</p>}
        </header>

        <section>
          <h2>Evidence behind this report</h2>
          <ul className="r-facts">
            <li><b>{v.sample.rallies}</b> rallies ({v.sample.rallies_with_winner} with a recorded winner)</li>
            <li><b>{v.sample.shots}</b> shots: {v.sample.shots_verified} verified or corrected by a person, {v.sample.shots_model} unverified model candidates</li>
            <li><b>{v.shot_distribution.all.unknown_share ?? 0}%</b> of shots could not be classified from this footage</li>
            {match.view === "one_side" && <li>One-sided footage: only {[...match.players.us, ...match.players.them].filter((p) => p.in_view).map((p) => p.name).join(", ")} were in view. Values for the other players are missing, not zero.</li>}
            {match.camera_unsteady && <li>The camera moved during the recording, so court positions were not used.</li>}
            <li>Court calibration: <b>{v.quality.calibration}</b> · players tracked: <b>{v.quality.players_tracked}</b> · shots located on court: <b>{v.sample.shots_located}</b></li>
            {v.quality.needs_review > 0 && <li><b>{v.quality.needs_review}</b> items are still waiting for review</li>}
          </ul>
        </section>

        {v.sample.rallies > 0 && (
          <section>
            <h2>Match statistics</h2>
            <table>
              <thead><tr><th>Metric</th><th>{match.title.us}</th><th>{match.title.them}</th><th>Sample</th></tr></thead>
              <tbody>
                {v.head_to_head.filter((r) => !hidden.has(r.id)).map((r) => (
                  <tr key={r.id} className={r.insufficient ? "weak" : ""}>
                    <td>{r.label}</td><td>{fmt(r.us, r.unit)}</td><td>{fmt(r.them, r.unit)}</td>
                    <td>{r.insufficient ? "insufficient evidence · " : ""}n = {r.n_us}{r.n_us !== r.n_them ? ` / ${r.n_them}` : ""}</td>
                  </tr>
                ))}
                {v.match_flow.duration_ms && <tr><td>Rally duration (median / longest)</td><td colSpan={2}>{clock(v.match_flow.duration_ms.median)} / {clock(v.match_flow.duration_ms.max)}</td><td>n = {v.sample.rallies}</td></tr>}
              </tbody>
            </table>
          </section>
        )}

        {v.shot_distribution.all.total > 0 && !hidden.has("shot_distribution") && (
          <section>
            <h2>Shot mix</h2>
            <table>
              <thead><tr><th>Shot</th><th>{match.title.us}</th><th>{match.title.them}</th><th>All</th><th>Share</th><th>Verified</th></tr></thead>
              <tbody>
                {v.shot_distribution.all.rows.map((r) => (
                  <tr key={r.cls}><td className="cap">{r.cls}</td>
                    <td>{v.shot_distribution.us.rows.find((x) => x.cls === r.cls)?.count ?? 0}</td><td>{v.shot_distribution.them.rows.find((x) => x.cls === r.cls)?.count ?? 0}</td>
                    <td>{r.count}</td><td>{r.share ?? 0}%</td><td>{r.verified}</td></tr>
                ))}
              </tbody>
            </table>
          </section>
        )}

        {!hidden.has("contact_zone") && !v.contact_zones.us.all.insufficient && (
          <section>
            <h2>Where our contacts were made</h2>
            <table>
              <thead><tr><th>Zone</th><th>All rallies</th><th>Rallies won</th><th>Rallies lost</th></tr></thead>
              <tbody>
                {ZONES.map(([key, name]) => <tr key={key}><td>{name}</td><td>{v.contact_zones.us.all.shares[key]}%</td><td>{v.contact_zones.us.won.shares[key]}%</td><td>{v.contact_zones.us.lost.shares[key]}%</td></tr>)}
                <tr className="foot"><td>Located contacts</td><td>{v.contact_zones.us.all.n_contacts}</td><td>{v.contact_zones.us.won.n_contacts}</td><td>{v.contact_zones.us.lost.n_contacts}</td></tr>
              </tbody>
            </table>
          </section>
        )}

        <section>
          <h2>Findings</h2>
          {report.insights.length === 0 && <p className="r-none">No finding met the evidence threshold for this match.</p>}
          {report.insights.map((i) => (
            <div className="r-insight" key={i.id}>
              <p className="r-claim">{i.statement}</p>
              <dl>
                <div><dt>Confidence</dt><dd>{i.confidence} · {i.sample.rallies} rallies, {i.sample.events} shots, {i.sample.matches} match</dd></div>
                <div><dt>Metric</dt><dd>{i.metric_definition}</dd></div>
                <div><dt>See rallies</dt><dd>{i.evidence.rally_ids.map((rid, k) => `#${i.evidence.rally_numbers[k]} at ${clock(numberOf.get(rid)?.start_ms ?? 0)}`).join(", ")}</dd></div>
                <div><dt>Caveats</dt><dd>{i.caveats}</dd></div>
                {i.coach_note && <div><dt>Coach note</dt><dd><em>{i.coach_note}</em></dd></div>}
              </dl>
            </div>
          ))}
        </section>

        {bookmarked.length > 0 && (
          <section>
            <h2>Selected rallies</h2>
            <table>
              <thead><tr><th>Rally</th><th>Time in video</th><th>Length</th><th>Shots</th><th>Result</th></tr></thead>
              <tbody>{bookmarked.map((r) => <tr key={r.id}><td>#{r.number}</td><td>{clock(r.start_ms)}–{clock(r.end_ms)}</td><td>{clock(r.duration_ms)}</td><td>{r.shots}</td>
                <td>{r.winner_guessed ? "Not confirmed" : r.winner === "us" ? "Won" : r.winner === "them" ? "Lost" : "—"} · {r.ended_by}</td></tr>)}</tbody>
            </table>
          </section>
        )}

        <section>
          <h2>Definitions</h2>
          <dl className="r-glossary">
            {report.glossary.map((g) => <div key={g.id}><dt>{g.name}</dt><dd>{g.definition} <span>Caveat: {g.caveats}</span></dd></div>)}
          </dl>
        </section>

        <footer>
          <p>{report.notice}</p>
          <p className="r-lineage">
            Generated {dateTime(report.generated_at)} by {report.generated_by} · {report.workspace} · {lineage.pipeline_version} · {lineage.metric_version} · schema {lineage.schema_version}
            {Object.entries(lineage.model_versions).map(([k, ver]) => ` · ${k}: ${ver}`).join("")}
            {lineage.input_sha256 && ` · video sha256 ${lineage.input_sha256.slice(0, 16)}…`}{lineage.run_id && ` · run ${lineage.run_id.slice(0, 8)}`}
          </p>
        </footer>
      </article>
    </div>
  );
}
