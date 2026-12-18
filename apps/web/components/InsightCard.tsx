"use client";

import { useState } from "react";
import { api, type Insight } from "@/lib/api";

// Insight card contract: claim, metric definition, sample, evidence clips, confidence, caveats, coach note, versions.
// Feedback goes to its own endpoint and table; it never changes events, metrics or models.
export default function InsightCard({ insight, canEdit, onClip, onChange }: {
  insight: Insight; canEdit: boolean; onClip?: (rallyId: string) => void; onChange?: (next: Insight) => void;
}) {
  const [feedback, setFeedback] = useState(insight.feedback?.rating ?? null);
  const [note, setNote] = useState(insight.coach_note ?? "");
  const [editing, setEditing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const rate = async (rating: "useful" | "not_useful") => {
    const next = feedback === rating ? null : rating;
    setFeedback(next);
    try {
      if (next) await api.post(`/insights/${insight.id}/feedback`, { rating: next });
      else await api.del(`/insights/${insight.id}/feedback`);
      setError(null);
    } catch (e) { setFeedback(feedback); setError((e as Error).message); }
  };
  const save = async (body: { coach_note?: string | null; status?: "active" | "rejected" }) => {
    try { onChange?.({ ...(await api.patch<Insight>(`/insights/${insight.id}`, body)), feedback: insight.feedback }); setEditing(false); setError(null); }
    catch (e) { setError((e as Error).message); }
  };
  const rejected = insight.status === "rejected";

  return (
    <article className={`db-insight ${rejected ? "rejected" : ""}`}>
      <header>
        <span className={`chip conf-${insight.confidence}`}><i className="dot" />{insight.confidence} confidence</span>
        <span className="mono dim">{insight.sample.matches} match{insight.sample.matches > 1 ? "es" : ""} · {insight.sample.rallies} rallies · {insight.sample.events} shots</span>
      </header>
      <p className="claim">{insight.statement}</p>
      <dl>
        <div><dt>Metric</dt><dd>{insight.metric_definition}</dd></div>
        <div><dt>Caveats</dt><dd>{insight.caveats}</dd></div>
        <div><dt>Coach</dt><dd>
          {editing ? (
            <form className="note-form" onSubmit={(e) => { e.preventDefault(); void save({ coach_note: note.trim() || null }); }}>
              <textarea value={note} onChange={(e) => setNote(e.target.value)} maxLength={2000} rows={2} aria-label="Coach note" autoFocus />
              <button className="btn small primary">Save</button>
              <button type="button" className="btn small ghost" onClick={() => { setEditing(false); setNote(insight.coach_note ?? ""); }}>Cancel</button>
            </form>
          ) : insight.coach_note ? <span className="note">“{insight.coach_note}”{canEdit && <button className="linkish" onClick={() => setEditing(true)}>edit</button>}</span>
            : canEdit ? <button className="linkish" onClick={() => setEditing(true)}>Add a note</button> : <span className="dim">No note</span>}
        </dd></div>
      </dl>
      <div className="clips" aria-label="Evidence rallies">
        {insight.evidence.rally_ids.map((id, i) => (
          <button key={id} className="clip mono" onClick={() => onClip?.(id)}>▶ Rally {insight.evidence.rally_numbers[i]}</button>
        ))}
      </div>
      {error && <p className="form-error" role="alert">{error}</p>}
      <footer>
        <span className="mono dim">{insight.generation_version}</span>
        <span className="fb" role="group" aria-label="Was this insight useful?">
          <button aria-pressed={feedback === "useful"} onClick={() => void rate("useful")}>Useful</button>
          <button aria-pressed={feedback === "not_useful"} onClick={() => void rate("not_useful")}>Not useful</button>
          {canEdit && <button onClick={() => void save({ status: rejected ? "active" : "rejected" })} title="Rejected insights are left out of reports">{rejected ? "Restore" : "Reject"}</button>}
        </span>
      </footer>
    </article>
  );
}
