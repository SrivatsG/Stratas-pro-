"use client";

import Link from "next/link";
import { useSession } from "@/components/Session";
import { type QueueItem } from "@/lib/api";
import { clock, shortDate } from "@/lib/format";
import { useLoad } from "@/lib/useLoad";

// What a person should look at first: the model's least certain output across all matches.
export default function ReviewQueue() {
  const { workspace } = useSession();
  const { data, error } = useLoad<{ items: QueueItem[]; pending_corrections: number }>(`/workspaces/${workspace.id}/review-queue?limit=100`);
  return (
    <div className="db-page">
      <div className="db-head">
        <div><p className="eyebrow">Human in the loop</p><h1 className="display">Review queue</h1></div>
      </div>
      <section className="kpis">
        <div><p className="eyebrow">Waiting for review</p><b className="display">{data?.items.length ?? "—"}</b></div>
        <div><p className="eyebrow">Shots</p><b className="display">{data?.items.filter((i) => i.kind === "shot").length ?? "—"}</b></div>
        <div><p className="eyebrow">Corrections not yet accepted into a dataset</p><b className="display">{data?.pending_corrections ?? "—"}</b></div>
      </section>
      <article className="panel">
        {error && <p className="form-error" role="alert">{error}</p>}
        {data?.items.length === 0 && <p className="empty">Nothing is waiting. Low-confidence shots, unknown classes, unknown hitters and uncertain rally boundaries show up here.</p>}
        {!!data?.items.length && (
          <div className="lib queue" role="table" aria-label="Items to review">
            <div className="lib-head mono" role="row"><span>Item</span><span>Match</span><span>At</span><span>Conf</span><span>Why</span></div>
            {data.items.map((i) => (
              <Link key={`${i.kind}-${i.id}`} href={`/dashboard/matches/${i.match_id}?t=${i.timestamp_ms}`} className="lib-row" role="row">
                <span className="lib-title"><b>{i.kind === "shot" ? `Shot · ${i.shot_class}` : "Rally boundaries"}</b></span>
                <span>{i.match ?? "Untitled match"} <small className="dim">{shortDate(i.date)}</small></span>
                <span className="mono">{clock(i.timestamp_ms)}</span>
                <span className="mono">{i.confidence.toFixed(2)}</span>
                <span><span className="chip">{i.why}</span></span>
              </Link>
            ))}
          </div>
        )}
      </article>
      <p className="dim small legend-line">Ordered by model confidence, lowest first. Corrections are stored with the original value and never retrain a model by themselves.</p>
    </div>
  );
}
