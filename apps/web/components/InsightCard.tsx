"use client";

import { useState } from "react";
import type { Insight } from "@/lib/sample-data";

// Insight card contract: claim, metric, sample, clips, confidence, caveats, coach note, versions.
// Feedback is kept in its own state — never merged into ground truth.
export default function InsightCard({ insight, onClip }: { insight: Insight; onClip?: (rally: number) => void }) {
  const [feedback, setFeedback] = useState<"useful" | "not-useful" | null>(null);
  return (
    <article className="db-insight">
      <header>
        <span className={`chip conf-${insight.confidence}`}><i className="dot" />{insight.confidence} confidence</span>
        <span className="mono dim">{insight.sample.matches} match{insight.sample.matches > 1 ? "es" : ""} · {insight.sample.rallies} rallies · {insight.sample.events} events</span>
      </header>
      <p className="claim">{insight.claim}</p>
      <dl>
        <div><dt>Metric</dt><dd>{insight.metric}</dd></div>
        <div><dt>Caveats</dt><dd>{insight.caveats}</dd></div>
        {insight.coachNote && <div><dt>Coach</dt><dd className="note">“{insight.coachNote}”</dd></div>}
      </dl>
      <div className="clips">
        {insight.clips.map((c) => (
          <button key={c} className="clip mono" onClick={() => onClip?.(c)}>▶ Rally {c}</button>
        ))}
      </div>
      <footer>
        <span className="mono dim">{insight.versions}</span>
        <span className="fb" role="group" aria-label="Was this insight useful?">
          <button aria-pressed={feedback === "useful"} onClick={() => setFeedback(feedback === "useful" ? null : "useful")}>Useful</button>
          <button aria-pressed={feedback === "not-useful"} onClick={() => setFeedback(feedback === "not-useful" ? null : "not-useful")}>Not useful</button>
        </span>
      </footer>
    </article>
  );
}
