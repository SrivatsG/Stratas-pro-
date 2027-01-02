"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Info, { GlossaryProvider } from "@/components/Glossary";
import InsightCard from "@/components/InsightCard";
import { useSession } from "@/components/Session";
import StatusChip, { ACTIVE_STATUSES } from "@/components/StatusChip";
import { HeadToHead, ShotMix, ZoneMap, type H2HRow } from "@/components/charts";
import CourtMap from "@/components/review/CourtMap";
import Momentum from "@/components/review/Momentum";
import RallyPanel from "@/components/review/RallyPanel";
import SetupPanel from "@/components/review/SetupPanel";
import VideoReview, { type ReviewHandle } from "@/components/review/VideoReview";
import { api, type Asset, type Calibration, type CourtSuggestion, type Insight, type Landmark, type Match, type MatchGroup, type Metrics, type Rally, type Run, type Team, type Track } from "@/lib/api";
import { CAMERA_LABEL, FORMAT_LABEL, STAGE_LABEL, clock, shortDate, shortTag } from "@/lib/format";
import { useLoad } from "@/lib/useLoad";

const TABS = ["Overview", "Rallies", "Court", "Shots", "Insights", "Setup"] as const;
type Tab = (typeof TABS)[number];
type RallyFilter = "All" | "Won" | "Lost" | "Review" | "Bookmarked";

export default function MatchReviewPage() {
  return <GlossaryProvider><MatchReview /></GlossaryProvider>;
}

function MatchReview() {
  const { id } = useParams<{ id: string }>();
  const { canEdit, isOwner } = useSession();
  const review = useRef<ReviewHandle>(null);
  const [tab, setTab] = useState<Tab>("Overview");
  const [selected, setSelected] = useState<string | null>(null);
  const [filter, setFilter] = useState<RallyFilter>("All");
  const [team, setTeam] = useState<Team>("us");
  const [time, setTime] = useState(0);
  const [pendingStart, setPendingStart] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const matchQ = useLoad<Match>(`/matches/${id}`);
  const match = matchQ.data;
  const active = !!match && ACTIVE_STATUSES.has(match.status);
  const statusQ = useLoad<{ status: Match["status"]; status_detail: string | null; run: Run | null }>(active ? `/matches/${id}/status` : null, 2500);
  const ralliesQ = useLoad<{ rallies: Rally[] }>(`/matches/${id}/rallies`);
  const metricsQ = useLoad<Metrics>(`/matches/${id}/metrics`);
  const insightsQ = useLoad<Insight[]>(`/matches/${id}/insights`);
  const tracksQ = useLoad<Track[]>(`/matches/${id}/tracks`);
  const calQ = useLoad<{ calibration: Calibration | null; suggestion: CourtSuggestion | null; landmarks: Landmark[] }>(`/matches/${id}/calibration`);
  const videoQ = useLoad<{ url: string; asset: Asset }>(match?.asset ? `/matches/${id}/video` : null);

  const groupQ = useLoad<MatchGroup>(match?.group ? `/groups/${match.group.id}` : null);
  const parts = groupQ.data?.parts ?? [];
  const place = parts.findIndex((p) => p.id === id);

  const reloadDerived = useCallback(() => { void metricsQ.reload(true); void insightsQ.reload(true); }, [metricsQ, insightsQ]);
  const reloadAll = useCallback(() => {
    void matchQ.reload(true); void ralliesQ.reload(true); void tracksQ.reload(true); void calQ.reload(true); reloadDerived();
  }, [matchQ, ralliesQ, tracksQ, calQ, reloadDerived]);

  // While processing, the status poll drives the header; when it finishes, everything is fetched again.
  const polled = statusQ.data;
  useEffect(() => {
    if (polled && match && !ACTIVE_STATUSES.has(polled.status)) reloadAll();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [polled?.status]);
  const live: Match | null = match ? (active && polled ? { ...match, ...polled } : match) : null;

  const rallies = useMemo(() => ralliesQ.data?.rallies ?? [], [ralliesQ.data]);
  const rally = rallies.find((r) => r.id === selected) ?? null;
  const values = metricsQ.data?.values;
  const suppressed = metricsQ.data?.suppressed ?? [];
  const duration = match?.asset?.duration_ms ?? Math.max(60_000, ...rallies.map((r) => r.end_ms + 5000));

  const seek = useCallback((ms: number, play = false) => review.current?.seek(ms, play), []);
  const openRally = useCallback((rallyId: string, play = true) => {
    const target = rallies.find((r) => r.id === rallyId);
    if (!target) return;
    setSelected(rallyId);
    setTab((t) => (t === "Overview" || t === "Insights" ? "Rallies" : t));
    seek(target.start_ms, play);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, [rallies, seek]);
  // Links from the review queue carry ?t=<ms>: open that moment once the rallies are loaded.
  const jumped = useRef(false);
  useEffect(() => {
    if (jumped.current || rallies.length === 0) return;
    jumped.current = true;
    const t = Number(new URLSearchParams(window.location.search).get("t"));
    if (!Number.isFinite(t) || t <= 0) return;
    const target = rallies.find((r) => t >= r.start_ms - 500 && t <= r.end_ms + 500);
    if (target) setSelected(target.id);
    setTab("Rallies");
    const timer = window.setTimeout(() => seek(Math.max(0, t - 800)), 400);
    return () => window.clearTimeout(timer);
  }, [rallies, seek]);
  const setRallies = (next: Rally[]) => { ralliesQ.setData({ rallies: next }); reloadDerived(); void matchQ.reload(true); };

  const shown = useMemo(() => rallies.filter((r) => filter === "All" ? true : filter === "Won" ? r.winner === "us" && !r.winner_guessed : filter === "Lost" ? r.winner === "them" && !r.winner_guessed
    : filter === "Review" ? r.needs_review : r.bookmarked), [rallies, filter]);

  if (matchQ.error) return <div className="db-page"><p className="form-error" role="alert">{matchQ.error}</p><Link className="btn small" href="/dashboard/matches">Back to matches</Link></div>;
  if (!match || !live) return <div className="db-page"><p className="empty mono">Loading match…</p></div>;

  const toReview = rallies.filter((r) => r.needs_review).length;
  const h2h: H2HRow[] = (values?.head_to_head ?? []).filter((r) => !suppressed.includes(r.id)).map((r) => ({
    label: r.label, us: r.us, them: r.them, unit: r.unit, better: r.better, insufficient: r.insufficient,
    n: r.unit === "%" ? `n = ${r.n_us} / ${r.n_them} rallies` : `${Math.max(r.n_us, r.n_them)} rallies`,
    info: <span className="h2h-tools"><Info id={r.id} />{canEdit && <button className="hide-metric" title="Hide this metric for this match" aria-label={`Hide ${r.label} for this match`}
      onClick={() => void api.patch(`/matches/${id}`, { suppressed_metrics: [...suppressed, r.id] }).then(() => metricsQ.reload(true)).catch((e) => setError((e as Error).message))}>hide</button>}</span>,
  }));
  const dist = values?.shot_distribution;
  const zones = values?.contact_zones[team];
  const sample = values?.sample;
  const inView = [...match.players.us, ...match.players.them].filter((p) => p.in_view).length;
  const waiting = !active && live.run?.stages?.players?.status === "waiting";      // tracking is held back until the court is marked
  const goMark = () => { setTab("Setup"); window.setTimeout(() => document.getElementById("mark-court")?.scrollIntoView({ behavior: "smooth", block: "start" }), 80); };
  const followAnyway = () => {
    if (!window.confirm("Follow players without a marked court? People beside the court may be followed instead of the players, and court positions stay off.")) return;
    void api.post(`/matches/${id}/runs`, { without_court: true }).then(reloadAll).catch((e) => setError((e as Error).message));
  };
  const noPositions = match.camera_unsteady ? "Not available: the camera moves in this video, so court positions cannot be trusted. Details are in Setup." : null;

  const addRally = async () => {
    if (pendingStart === null) { setPendingStart(Math.round(time)); return; }
    const start = Math.min(pendingStart, Math.round(time)), end = Math.max(pendingStart, Math.round(time));
    try {
      const out = await api.post<{ rallies: Rally[]; id: string }>(`/matches/${id}/rallies`, { start_ms: start, end_ms: end });
      setRallies(out.rallies); setSelected(out.id); setTab("Rallies"); setPendingStart(null); setError(null);
    } catch (e) { setError((e as Error).message); setPendingStart(null); }
  };

  return (
    <div className="db-page">
      <div className="db-top">
        <p className="crumb mono"><Link href="/dashboard/matches">Matches</Link> <span>/</span> {match.group && <><Link href={`/dashboard/matches/group/${match.group.id}`}>{match.group.name}</Link> <span>/</span> </>}<b>{match.group ? `Part ${match.group.position}` : `${match.title.us} vs ${match.title.them}`}</b></p>
        <div className="db-actions">
          {place > 0 && <Link className="btn small ghost" href={`/dashboard/matches/${parts[place - 1].id}`} aria-label={`Previous part, ${place} of ${parts.length}`}>← Part {place}</Link>}
          {place >= 0 && place < parts.length - 1 && <Link className="btn small ghost" href={`/dashboard/matches/${parts[place + 1].id}`} aria-label={`Next part, ${place + 2} of ${parts.length}`}>Part {place + 2} →</Link>}
          {match.is_sample && <span className="chip dim">Sample data · not a real match</span>}
          <StatusChip match={live} />
          <Link className="btn small primary" href={`/dashboard/matches/${id}/report`}>Export report</Link>
        </div>
      </div>

      <section className="scoreboard" aria-label="Score">
        <div className="sb-team us"><span className="sb-badge lime">US</span><div><b>{match.title.us}</b><small className="mono">{match.players.us.map((p) => p.name).join(" · ")}</small></div></div>
        <div className="sb-center">
          {match.score.length > 0 ? (
            <>
              <div className="sb-games" role="table" aria-label="Game scores">
                {match.score.map((g, i) => (
                  <div key={i} role="row" className="sb-game"><small className="mono">G{i + 1}</small><b className={g.us > g.them ? "win" : ""}>{g.us}</b><b className={g.them > g.us ? "win" : ""}>{g.them}</b></div>
                ))}
              </div>
              <p className="sb-result display">{match.result?.us}<span>–</span>{match.result?.them}</p>
            </>
          ) : <p className="sb-noscore mono dim">Score not entered<br />add it in Setup</p>}
        </div>
        <div className="sb-team them"><div><b>{match.title.them}</b><small className="mono">{match.players.them.map((p) => p.name).join(" · ")}</small></div><span className="sb-badge ivory">OPP</span></div>
        <p className="sb-meta mono">
          {[match.event, FORMAT_LABEL[match.format], shortDate(match.date), CAMERA_LABEL[match.camera_profile], match.clip ? `${clock(match.clip.start_ms)}–${match.clip.end_ms ?? match.asset?.duration_ms ? clock(match.clip.end_ms ?? match.asset!.duration_ms!) : "end"} of the video` : match.asset?.duration_ms ? clock(match.asset.duration_ms) : null].filter(Boolean).join(" · ")}
          {live.run && <span className="lineage" title={Object.entries(live.run.model_versions).map(([k, v]) => `${k}: ${v}`).join("\n") || "no models ran"}> · lineage {live.run.pipeline_version}</span>}
          {metricsQ.data && <span> · {metricsQ.data.metric_version}</span>}
        </p>
      </section>

      {(active || live.status === "failed" || live.status === "partial" || live.status === "draft") && (
        <section className={`notice ${live.status}`} role="status">
          {active && live.run ? (
            <>
              <b>{live.run.retrying ? "Retrying after an error" : live.status === "queued" ? "Waiting in the queue" : `${STAGE_LABEL[live.run.stage ?? ""] ?? "Processing"}…`}</b>
              <div className="progress slim" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(live.run.progress * 100)} aria-label="Processing progress"><i style={{ width: `${live.run.progress * 100}%` }} /></div>
              <span className="mono small">{Math.round(live.run.progress * 100)}%</span>
              {canEdit && !match.calibration && videoQ.data && <button className="btn small" onClick={goMark}>Mark the court while you wait</button>}
            </>
          ) : live.status === "draft" ? <><b>No video yet.</b><span>Add the video in Setup, or tag rallies and shots by hand against the clock.</span></>
            : waiting ? <><b>{match.camera_unsteady ? "Did the camera stay still?" : calQ.data?.suggestion ? "We found a court. Check it to follow the players." : "Mark the court to follow the players."}</b><span>{live.status_detail}</span>
              {canEdit && <><button className="btn small primary" onClick={goMark}>{match.camera_unsteady ? "Open Setup" : calQ.data?.suggestion ? "Check the court" : "Mark the court"}</button>
                <button className="btn small ghost" onClick={followAnyway}>Follow without the court</button></>}</>
            : <><b>{live.status === "failed" ? "Processing failed." : "Partly processed."}</b><span>{live.status_detail}</span>
              {live.status === "failed" && canEdit && <button className="btn small" onClick={() => void api.post(`/matches/${id}/runs`).then(reloadAll).catch((e) => setError((e as Error).message))}>Retry</button>}</>}
        </section>
      )}

      {sample && (
        <p className="evidence mono" aria-label="Evidence behind the numbers on this page">
          <span>{sample.rallies} rallies</span><span>{sample.shots} shots · {sample.shots_verified} verified by a person</span>
          <span>{sample.shots_located} located on court</span>
          {match.view === "one_side" && <span className="warn">one side filmed · {inView} player{inView === 1 ? "" : "s"} in view</span>}
          {match.camera_unsteady ? <span className="warn">camera moves · court positions off</span> : <>
            <span className={values!.quality.calibration === "good" ? "ok" : "warn"}>calibration {values!.quality.calibration}</span>
            <span className={values!.quality.players_tracked >= inView ? "ok" : "warn"}>{values!.quality.players_tracked}/{inView} players tracked</span>
          </>}
          {toReview > 0 && <button className="linkish" onClick={() => { setTab("Rallies"); setFilter("Review"); }}>{values!.quality.needs_review} items need review</button>}
          {suppressed.length > 0 && canEdit && <button className="linkish" onClick={() => void api.patch(`/matches/${id}`, { suppressed_metrics: [] }).then(() => metricsQ.reload(true))}>{suppressed.length} metric{suppressed.length > 1 ? "s" : ""} hidden · show</button>}
        </p>
      )}
      {error && <p className="form-error" role="alert">{error} <button className="linkish" onClick={() => setError(null)}>dismiss</button></p>}

      <div className="db-tabs" role="tablist" aria-label="Match views">
        {TABS.map((t) => (
          <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? "active" : ""} onClick={() => setTab(t)}>
            {t}{t === "Rallies" && toReview > 0 && <span className="count mono">{toReview}</span>}
          </button>
        ))}
      </div>

      <div className="db-grid">
        <VideoReview ref={review} match={match} videoUrl={videoQ.data?.url ?? null} durationMs={duration} rallies={rallies} calibration={match.camera_unsteady ? null : calQ.data?.calibration ?? null}
          selectedRallyId={selected} onTime={setTime} onPickRally={(r) => setSelected(r.id)}
          footer={canEdit && (
            <div className="tagbar">
              <button className={`btn small ${pendingStart !== null ? "primary" : ""}`} onClick={() => void addRally()}>
                {pendingStart === null ? "＋ Rally starts here" : `Rally ends here (started ${clock(pendingStart, true)})`}
              </button>
              {pendingStart !== null && <button className="btn small ghost" onClick={() => setPendingStart(null)}>Cancel</button>}
              <span className="dim small">Play to the first serve, mark the start, play to the end of the rally, mark the end. Then add shots in the Rallies tab.</span>
            </div>
          )} />

        {tab === "Rallies" ? (
          <RallyPanel match={match} rally={rally} canEdit={canEdit} time={time} onSeek={(ms) => seek(ms, true)} onRallies={setRallies} onError={setError} />
        ) : tab === "Shots" && dist ? (
          <article className="panel tiles">
            <div className="tile"><p className="eyebrow">Shot events</p><b className="display">{dist.all.total}</b><span className="dim small">{dist.all.verified} verified or corrected by a person</span></div>
            <div className="tile"><div className="eyebrow">Unknown share <Info id="unknown_share" /></div><b className="display">{dist.all.unknown_share ?? "—"}<small>%</small></b><span className="dim small">{dist.all.unknown} contacts not classifiable from this footage</span></div>
            <div className="tile"><p className="eyebrow">Lowest model confidence</p>
              <b className="tile-list">{dist.all.rows.filter((r) => r.cls !== "unknown" && r.avg_confidence !== null && r.avg_confidence < 0.8).map((r) => r.cls).join(" · ") || "none below 0.80"}</b>
              <span className="dim small">These classes are prioritised in the review queue</span></div>
          </article>
        ) : (
          <article className="panel">
            <header><p className="eyebrow">Match stats</p><span className="chip dim">us · opponents</span></header>
            {values && values.sample.rallies > 0 ? <HeadToHead rows={h2h} us={match.title.us} them={match.title.them} />
              : <p className="empty">No rallies recorded yet. Stats appear as rallies and shots are detected or tagged.</p>}
          </article>
        )}

        {tab === "Overview" && values && (
          <>
            <article className="panel span-12">
              <header><p className="eyebrow">Momentum · rally margin</p><Info id="rally_margin" /></header>
              <Momentum flow={values.match_flow} score={match.score} onPick={(rid) => openRally(rid)} />
            </article>
            {insightsQ.data?.filter((i) => i.status === "active")[0] && (
              <div className="span-7"><InsightCard insight={insightsQ.data.filter((i) => i.status === "active")[0]} canEdit={canEdit} onClip={openRally}
                onChange={(n) => insightsQ.setData(insightsQ.data!.map((i) => (i.id === n.id ? n : i)))} /></div>
            )}
            <article className="panel span-5">
              <header><p className="eyebrow">Contact zones · rallies won</p><Info id="contact_zone" /></header>
              {values.contact_zones.us.won.insufficient ? <p className="empty">{noPositions ?? `Insufficient evidence: ${values.contact_zones.us.won.n_contacts} located contacts. Needs calibration, named tracks and tagged shots.`}</p>
                : <ZoneMap shares={values.contact_zones.us.won.shares} n={values.contact_zones.us.won.n_contacts} unit="contacts" caption="Our contacts in rallies won" />}
            </article>
          </>
        )}

        {tab === "Rallies" && (
          <article className="panel span-12">
            <header>
              <p className="eyebrow">Rally explorer · {rallies.length}</p>
              <div className="filters" role="group" aria-label="Filter rallies">
                {(["All", "Won", "Lost", "Review", "Bookmarked"] as const).map((f) => (
                  <button key={f} aria-pressed={filter === f} onClick={() => setFilter(f)}>{f === "Review" ? "Needs review" : f}</button>
                ))}
              </div>
            </header>
            <div className="timing" role="table" aria-label="Rallies">
              <div className="timing-head mono" role="row"><span>#</span><span>Start</span><span>Len</span><span>Shot sequence</span><span>Shots</span><span>Result</span><span>Conf</span></div>
              {shown.map((r) => (
                <button key={r.id} role="row" className={`timing-row ${selected === r.id ? "sel" : ""}`} onClick={() => { setSelected(r.id); seek(r.start_ms, true); }}>
                  <span className="mono id">{r.number}</span>
                  <span className="mono">{clock(r.start_ms)}</span>
                  <span className="mono">{clock(r.duration_ms)}</span>
                  <span className="tag seqline">{r.bookmarked && <i className="star" aria-label="bookmarked">★</i>}{r.events.slice(0, 9).map((e) => e.shot_class).join(" › ") || "no shots tagged"}{r.events.length > 9 && " …"}{r.needs_review && <i className="flag">review</i>}{r.tags.map((t) => <i key={t} className="flag" title={t}>{shortTag(t)}</i>)}</span>
                  <span className="mono">{r.events.length}</span>
                  <span className={`result ${r.winner_guessed ? "" : r.winner ?? ""}`}>{r.winner === "us" ? "Won" : r.winner === "them" ? "Lost" : "—"}{r.winner_guessed && "?"}<small>{r.winner_guessed ? "guess, not counted" : r.ended_by}</small></span>
                  <span className={`mono conf ${r.provenance !== "model_candidate" ? "hi" : r.confidence < 0.7 ? "lo" : ""}`}>{r.provenance === "model_candidate" ? r.confidence.toFixed(2) : "✓"}</span>
                </button>
              ))}
              {shown.length === 0 && <p className="empty">{rallies.length === 0 ? "No rallies yet. Use “Rally starts here” under the video to tag the first one." : "No rallies match this filter."}</p>}
            </div>
          </article>
        )}

        {tab === "Court" && values && (
          <>
            <article className="panel span-12">
              <header>
                <div className="eyebrow">Contact zones <Info id="contact_zone" /></div>
                <div className="filters" role="group" aria-label="Team">
                  <button aria-pressed={team === "us"} onClick={() => setTeam("us")}>{match.title.us}</button>
                  <button aria-pressed={team === "them"} onClick={() => setTeam("them")}>{match.title.them}</button>
                </div>
              </header>
              {!zones || zones.all.insufficient ? <p className="empty">{noPositions ?? `Insufficient evidence: ${zones?.all.n_contacts ?? 0} located contacts for this team. Zones need court calibration, named player tracks and tagged shots.`}</p> : (
                <>
                  <div className="zone-pair wide">
                    <ZoneMap shares={zones.won.shares} n={zones.won.n_contacts} unit="contacts" caption="Rallies this team won" team={team} />
                    <ZoneMap shares={zones.lost.shares} n={zones.lost.n_contacts} unit="contacts" caption="Rallies this team lost" team={team} />
                  </div>
                  <p className="obs">Left and right are from the hitter&rsquo;s own view, facing the net. Observational: where contacts happen and how rallies end are associated, not shown to be cause and effect.</p>
                </>
              )}
            </article>
            <article className="panel span-12">
              <header><div className="eyebrow">Court occupancy · during {values.occupancy.scope} <Info id="court_occupancy" /></div>
                {match.format !== "singles" && <span className="chip dim">partner spacing <Info id="partner_spacing" /> us {values.partner_spacing.us.mean_m ?? "—"} m · opp {values.partner_spacing.them.mean_m ?? "—"} m</span>}</header>
              {Object.keys(values.occupancy.players).length === 0 ? <p className="empty">{noPositions ?? "No calibrated, named player tracks yet. Calibrate the court and name the tracks in Setup."}</p> : (
                <div className="heat-grid">
                  {[...match.players.us, ...match.players.them].filter((p) => p.in_view).map((p) => {
                    const occ = values.occupancy.players[p.id];
                    return (
                      <div key={p.id}>
                        <p className="heat-name"><b>{p.name}</b><span className="mono dim">{occ ? `${occ.kitchen_share}% at the kitchen line` : "not tracked"}</span></p>
                        {occ && !occ.insufficient ? <CourtMap heat={{ grid: occ.grid, cols: values.occupancy.cols, rows: values.occupancy.rows, cell_m: values.occupancy.cell_m }} heatTeam={match.players.us.some((u) => u.id === p.id) ? "us" : "them"}
                          label={`Court occupancy of ${p.name}`} caption={`${occ.samples} position samples`} /> : <p className="empty small">Insufficient evidence</p>}
                      </div>
                    );
                  })}
                </div>
              )}
            </article>
          </>
        )}

        {tab === "Shots" && dist && (
          <>
            <article className="panel span-7">
              <header><div className="eyebrow">Shot mix <Info id="shot_distribution" /></div>
                <div className="filters" role="group" aria-label="Team">
                  <button aria-pressed={team === "us"} onClick={() => setTeam("us")}>{match.title.us}</button>
                  <button aria-pressed={team === "them"} onClick={() => setTeam("them")}>{match.title.them}</button>
                </div></header>
              {dist[team].total === 0 ? <p className="empty">No shots with a known hitter for this team yet.</p>
                : <ShotMix data={dist[team].rows.map((r) => ({ cls: r.cls, count: r.count, conf: r.avg_confidence }))} team={team} />}
            </article>
            <article className="panel span-5">
              <header><p className="eyebrow">By player</p></header>
              <div className="byplayer">
                {values!.players.map((p) => (
                  <div key={p.id}><b>{p.name}</b><span className="mono dim">{p.shots} shots</span>
                    <small className="mono">{Object.entries(p.shot_counts).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([c, n]) => `${c} ${n}`).join(" · ") || "—"}</small></div>
                ))}
              </div>
              <p className="dim small">Shots whose hitter is unknown ({(sample?.shots ?? 0) - (sample?.shots_with_hitter ?? 0)}) are counted in the match total but not for a player.</p>
            </article>
          </>
        )}

        {tab === "Insights" && (
          <>
            {insightsQ.data?.map((ins) => (
              <div className="span-6" key={ins.id}><InsightCard insight={ins} canEdit={canEdit} onClip={openRally}
                onChange={(n) => insightsQ.setData(insightsQ.data!.map((i) => (i.id === n.id ? n : i)))} /></div>
            ))}
            {insightsQ.data?.length === 0 && <p className="span-12 empty">No insight meets the evidence threshold for this match. Insights need enough rallies in both groups being compared, with recorded winners.</p>}
            <p className="span-12 dim small">Insights are written by fixed rules from counted events, never by a language model. Feedback is stored separately from verified events and does not change any model.</p>
          </>
        )}
      </div>

      {tab === "Setup" && (
        <SetupPanel match={live} videoUrl={videoQ.data?.url ?? null} playhead={time} calibration={calQ.data?.calibration ?? null} suggestion={calQ.data?.suggestion ?? null} landmarks={calQ.data?.landmarks ?? []}
          tracks={tracksQ.data ?? []} canEdit={canEdit} isOwner={isOwner} onChanged={reloadAll} onSeek={(ms) => seek(ms)} />
      )}
    </div>
  );
}
