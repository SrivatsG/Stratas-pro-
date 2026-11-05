"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { matchLibrary } from "@/lib/sample-data";

const STATUS: Record<string, { label: string; cls: string }> = {
  completed: { label: "Completed", cls: "lime" },
  partial: { label: "Partial · review", cls: "ivory" },
  processing: { label: "Processing", cls: "" },
  failed: { label: "Failed · retry", cls: "fail" },
};

function NewMatch({ onClose }: { onClose: () => void }) {
  const [rights, setRights] = useState(false);
  const [file, setFile] = useState<string>("");
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { ref.current?.showModal(); }, []);
  return (
    <dialog ref={ref} className="db-dialog" onClose={onClose} aria-labelledby="nm-title">
      <form method="dialog" onSubmit={(e) => { if (!rights || !file) e.preventDefault(); }}>
        <header><h2 id="nm-title" className="display">New match</h2><button type="button" className="x" onClick={() => ref.current?.close()} aria-label="Close">×</button></header>
        <label className="drop">
          <input type="file" accept="video/*" onChange={(e) => setFile(e.target.files?.[0]?.name ?? "")} />
          <b>{file || "Choose match video"}</b>
          <span className="mono dim">MP4 / MOV · fixed elevated camera · full court visible</span>
        </label>
        <div className="fields">
          <label>Event<input placeholder="e.g. Chennai Club Series" /></label>
          <label>Date<input type="date" /></label>
          <label>Your team<input placeholder="Player / Player" /></label>
          <label>Opponents<input placeholder="Player / Player" /></label>
          <label>Format<select defaultValue="Mixed doubles"><option>Mixed doubles</option><option>Men’s doubles</option><option>Women’s doubles</option><option>Singles</option></select></label>
          <label>Camera<select defaultValue="Fixed elevated"><option>Fixed elevated</option><option>Fixed baseline</option><option>Broadcast (not yet supported)</option></select></label>
        </div>
        <label className="rights">
          <input type="checkbox" checked={rights} onChange={(e) => setRights(e.target.checked)} />
          <span>I confirm I have permission to upload and process this footage, and that it may be stored for analysis in this workspace. It will not be used to train shared models without separate opt-in.</span>
        </label>
        <footer>
          <span className="mono dim small">{rights ? "Ready when a file is chosen" : "Upload is blocked until rights are confirmed"}</span>
          <button className="btn primary" disabled={!rights || !file}>Start processing</button>
        </footer>
      </form>
    </dialog>
  );
}

export default function Matches() {
  const [open, setOpen] = useState(false);
  const counts = {
    total: matchLibrary.length,
    ready: matchLibrary.filter((m) => m.status === "completed").length,
    review: matchLibrary.reduce((a, m) => a + m.review, 0),
  };
  return (
    <div className="db-page">
      <div className="db-head">
        <div><p className="eyebrow">Match library</p><h1 className="display">Matches</h1></div>
        <button className="btn primary" onClick={() => setOpen(true)}>+ New match</button>
      </div>
      <section className="kpis">
        <div><p className="eyebrow">In library</p><b className="display">{counts.total}</b></div>
        <div><p className="eyebrow">Ready to review</p><b className="display lime">{counts.ready}</b></div>
        <div><p className="eyebrow">Events needing review</p><b className="display">{counts.review}</b></div>
      </section>
      <article className="panel">
        <div className="lib" role="table" aria-label="Matches">
          <div className="lib-head mono" role="row"><span>Match</span><span>Date</span><span>Score</span><span>Rallies</span><span>Status</span></div>
          {matchLibrary.map((m) => {
            const st = STATUS[m.status];
            const row = (
              <>
                <span className="lib-title"><b>{m.title}</b><small>{m.event}</small></span>
                <span className="mono">{m.date}</span>
                <span className={`mono score ${m.result === "Won" ? "won" : m.result === "Lost" ? "lost" : ""}`}>{m.score}{m.result && <small>{m.result}</small>}</span>
                <span className="mono">{m.rallies || "—"}</span>
                <span><span className={`chip ${st.cls}`}><i className="dot" />{st.label}</span></span>
              </>
            );
            return m.status === "completed" || m.status === "partial"
              ? <Link key={m.id} href="/dashboard" className="lib-row" role="row">{row}</Link>
              : <div key={m.id} className="lib-row disabled" role="row">{row}</div>;
          })}
        </div>
      </article>
      {open && <NewMatch onClose={() => setOpen(false)} />}
    </div>
  );
}
