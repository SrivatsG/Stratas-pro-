"use client";

import { useEffect, useRef, useState } from "react";
import { COURT } from "@/components/review/CourtMap";
import { api, type Calibration, type CourtSuggestion, type Landmark } from "@/lib/api";
import { clock, dateTime } from "@/lib/format";

type Fit = { notes: string[]; outliers: string[]; per_landmark: Record<string, { px: number; m: number }> };
type Props = { matchId: string; videoUrl: string | null; playhead: number; calibration: Calibration | null; suggestion: CourtSuggestion | null; landmarks: Landmark[]; canEdit: boolean; oneSide: boolean; onSaved: (c: Calibration) => void };

const QUALITY: Record<string, string> = {
  good: "Good: positions are reliable to about 15 cm.", fair: "Fair: positions are approximate. Add or fix landmarks to improve it.",
  poor: "Poor: positions are not used for metrics. Re-mark the landmarks.", none: "Not calibrated.",
};

/** Mark court landmarks on a frame of the video. Four are enough to fit; six or more give a measured quality.
 *  A landmark outside the picture is marked as such, so nobody has to guess where it would be.
 *  When the lines were found automatically they are filled in as a start, and count only once somebody saves them. */
export default function CalibrationEditor({ matchId, videoUrl, playhead, calibration: stored, suggestion, landmarks: all, canEdit, oneSide, onSaved }: Props) {
  const [own, setOwn] = useState<Calibration | null>(null);      // our own save, shown at once while the page reloads
  const calibration = own && (!stored || own.created_at > stored.created_at) ? own : stored;
  const videoRef = useRef<HTMLVideoElement>(null);
  const [points, setPoints] = useState<Record<string, [number, number]>>(calibration?.landmarks ?? {});
  // One-sided footage: only the half nearest the camera is asked for (plus anything already marked further away).
  const landmarks = all.filter((l) => !oneSide || l.name.startsWith("near_") || l.name in points);
  const numberOf = (name: string) => all.findIndex((l) => l.name === name) + 1;
  const [absent, setAbsent] = useState<Set<string>>(() => new Set(calibration ? all.map((l) => l.name).filter((n) => !(n in calibration.landmarks)) : []));
  const [active, setActive] = useState<string>(all.find((l) => !(l.name in (calibration?.landmarks ?? {})))?.name ?? all[0]?.name ?? "");
  const savedId = useRef(calibration?.id);
  const [size, setSize] = useState<{ w: number; h: number } | null>(calibration ? { w: calibration.image_width, h: calibration.image_height } : null);
  const [frameMs, setFrameMs] = useState(calibration?.frame_ms ?? Math.round(playhead));
  const [fit, setFit] = useState<Fit | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [suggested, setSuggested] = useState(false);            // the points on screen are the automatic ones, untouched

  // The court was calibrated elsewhere (a new processing run): start from that. Our own save keeps its result on screen.
  useEffect(() => {
    if (!calibration || calibration.id === savedId.current) return;
    savedId.current = calibration.id;
    setPoints(calibration.landmarks); setFit(null); setDirty(false);
    setAbsent(new Set(all.map((l) => l.name).filter((n) => !(n in calibration.landmarks))));
  }, [calibration, all]);
  const fillIn = (s: CourtSuggestion) => {
    setPoints(s.landmarks); setFit(null); setDirty(true); setSuggested(true);
    setAbsent(new Set());      // a point that is missing was not seen, which does not mean it is outside the picture
    setFrameMs(s.frame_ms);
  };
  const offered = useRef(false);
  useEffect(() => {      // only into an empty editor: never over somebody's own points
    if (!suggestion || calibration || !canEdit || offered.current || dirty || Object.keys(points).length) return;
    offered.current = true;
    fillIn(suggestion);
  });
  useEffect(() => { if (videoRef.current) videoRef.current.currentTime = frameMs / 1000; }, [frameMs]);

  const place = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!canEdit || !size || !active) return;
    const box = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - box.left) / box.width) * size.w, y = ((e.clientY - box.top) / box.height) * size.h;
    const next = { ...points, [active]: [Math.round(x * 10) / 10, Math.round(y * 10) / 10] as [number, number] };
    setPoints(next);
    setDirty(true); setSuggested(false);
    const seen = new Set(absent); seen.delete(active); setAbsent(seen);
    advance(next, seen);
  };
  const advance = (placed: typeof points, gone: Set<string>) => {
    const order = landmarks.map((l) => l.name);
    const following = [...order.slice(order.indexOf(active) + 1), ...order].find((n) => !(n in placed) && !gone.has(n));
    if (following) setActive(following);
  };
  const drop = (name: string) => { const next = { ...points }; delete next[name]; setPoints(next); setDirty(true); setSuggested(false); return next; };
  const notInPicture = () => {
    const gone = new Set(absent).add(active);
    setAbsent(gone);
    advance(active in points ? drop(active) : points, gone);
  };
  const save = async () => {
    if (!size) return;
    setBusy(true);
    try {
      const out = await api.put<{ calibration: Calibration; fit: Fit }>(`/matches/${matchId}/calibration`,
        { landmarks: points, image_width: size.w, image_height: size.h, frame_ms: frameMs });
      savedId.current = out.calibration.id;
      setOwn(out.calibration);
      setFit(out.fit); setError(null); setDirty(false); setSuggested(false);
      onSaved(out.calibration);
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  };
  const count = Object.keys(points).length;
  // A corner that is cut off tends to be clicked at the very border of the picture, which bends the whole court.
  const atEdge = size ? Object.entries(points).filter(([, [x, y]]) => x < size.w * 0.01 || y < size.h * 0.01 || x > size.w * 0.99 || y > size.h * 0.99).map(([n]) => n) : [];
  const label = (name: string) => name.replaceAll("_", " ");
  const status = !canEdit ? "Your role can view this but not change it."
    : count < 4 ? `Mark ${4 - count} more point${count === 3 ? "" : "s"} to save. Six or more is better.`
      : suggested ? "Found automatically and not saved yet. If the lines sit on your court, save it. If not, move the points that are off, or clear them all."
      : dirty ? "Not saved yet."
        : calibration ? `Saved ${dateTime(calibration.created_at)}. Move or add a point to save again.` : "Nothing to save yet.";
  const shown = suggested ? suggestion : dirty ? null : calibration;      // whose lines to draw: they belong to untouched points
  const lines = size && shown?.lines ? shown.lines : null;
  const kx = shown && size ? size.w / shown.image_width : 1, ky = shown && size ? size.h / shown.image_height : 1;
  // Mini court: which landmark is which.
  const mx = (x: number) => 14 + ((x + COURT.half) / (2 * COURT.half)) * 92, my = (y: number) => 206 - (y / COURT.length) * 192;

  return (
    <div className="calib">
      <div className="calib-stage">
        {videoUrl ? (
          <div className="calib-frame">
            <video ref={videoRef} src={videoUrl} muted playsInline preload="auto"
              onLoadedMetadata={(e) => { const v = e.currentTarget; setSize({ w: v.videoWidth, h: v.videoHeight }); v.currentTime = frameMs / 1000; }} />
            {size && (
              <svg viewBox={`0 0 ${size.w} ${size.h}`} onClick={place} className={canEdit ? "placing" : ""} role="img"
                aria-label="Video frame. Click to place the selected court landmark.">
                {lines?.map((line, i) => <polyline key={i} points={line.map(([x, y]) => `${x * kx},${y * ky}`).join(" ")} className="calib-line" style={{ strokeWidth: size.w / 500 }} />)}
                {Object.entries(points).map(([name, [x, y]]) => {
                  const n = numberOf(name), r = size.w / 110;
                  const bad = fit?.outliers.includes(name);
                  return (
                    <g key={name} className={`calib-pt ${name === active ? "active" : ""} ${bad ? "bad" : ""}`}>
                      <circle cx={x} cy={y} r={r} style={{ strokeWidth: r / 4 }} />
                      <text x={x + r * 1.4} y={y - r * 0.9} style={{ fontSize: r * 2.2 }}>{n}</text>
                    </g>
                  );
                })}
              </svg>
            )}
          </div>
        ) : <p className="empty">Calibration needs the match video. This match has none{calibration ? "; its saved calibration is shown on the right." : "."}</p>}
        {videoUrl && canEdit && (
          <div className="calib-bar">
            <span className="mono small dim">Frame at {clock(frameMs, true)}</span>
            <button className="btn small ghost" onClick={() => setFrameMs(Math.round(playhead))}>Use the player&rsquo;s current frame</button>
            <button className="btn small ghost" onClick={() => { setPoints({}); setAbsent(new Set()); setDirty(true); setSuggested(false); setFit(null); setActive(landmarks[0]?.name ?? ""); }} disabled={!count}>Clear all</button>
            {suggestion && !calibration && !suggested && <button className="btn small ghost" onClick={() => fillIn(suggestion)}>Use the court we found</button>}
            <button className="btn small primary" onClick={() => void save()} disabled={busy || count < 4 || !dirty}>{busy ? "Fitting…" : "Save calibration"}</button>
          </div>
        )}
        {videoUrl && <p className={`calib-status small ${dirty && count >= 4 ? "todo" : ""}`} role="status">{status}</p>}
        {atEdge.length > 0 && <p className="calib-status small todo">{atEdge.map(label).join(" and ")} {atEdge.length > 1 ? "sit" : "sits"} on the very edge of the picture. If that corner is cut off, choose &ldquo;Not in the picture&rdquo; for it instead.</p>}
        {error && <p className="form-error" role="alert">{error}</p>}
      </div>

      <div className="calib-side">
        <p className={`calib-quality q-${calibration?.quality ?? "none"}`}>
          <b className="mono">{(calibration?.quality ?? "none").toUpperCase()}</b>{QUALITY[calibration?.quality ?? "none"]}
          {calibration && <span className="mono dim small"> {calibration.n_points} landmarks · mean error {calibration.mean_m?.toFixed(2)} m / {calibration.mean_px?.toFixed(1)} px · {calibration.source}</span>}
        </p>
        {fit?.notes.map((n) => <p key={n} className="dim small">{n}</p>)}
        <div className="calib-pick">
          <svg viewBox="0 0 120 220" className="calib-mini" aria-hidden="true">
            <rect x={mx(-COURT.half)} y={my(COURT.length)} width={92} height={192} />
            <line x1={mx(-COURT.half)} x2={mx(COURT.half)} y1={my(COURT.net)} y2={my(COURT.net)} className="net" />
            {[COURT.net - COURT.kitchen, COURT.net + COURT.kitchen].map((y) => <line key={y} x1={mx(-COURT.half)} x2={mx(COURT.half)} y1={my(y)} y2={my(y)} />)}
            <line x1={mx(0)} x2={mx(0)} y1={my(0)} y2={my(COURT.net - COURT.kitchen)} /><line x1={mx(0)} x2={mx(0)} y1={my(COURT.net + COURT.kitchen)} y2={my(COURT.length)} />
            {landmarks.map((l) => (
              <g key={l.name} className={`${l.name === active ? "active" : ""} ${l.name in points ? "placed" : absent.has(l.name) ? "absent" : ""}`}>
                <circle cx={mx(l.court_xy_m[0])} cy={my(l.court_xy_m[1])} r="7" /><text x={mx(l.court_xy_m[0])} y={my(l.court_xy_m[1]) + 3} textAnchor="middle">{numberOf(l.name)}</text>
              </g>
            ))}
            <text x="60" y="218" textAnchor="middle" className="cap">camera side</text>
          </svg>
          <ol className="calib-list">
            {landmarks.map((l) => (
              <li key={l.name}>
                <button className={l.name === active ? "active" : ""} onClick={() => setActive(l.name)} disabled={!canEdit}>
                  <span className="mono">{numberOf(l.name)}</span>{l.label}
                  <em className="mono">{l.name in points ? (fit?.per_landmark[l.name] ? `${fit.per_landmark[l.name].m.toFixed(2)} m` : "placed") : absent.has(l.name) ? "not in picture" : "—"}</em>
                </button>
                {canEdit && l.name in points && <button className="x" aria-label={`Remove ${l.label}`} onClick={() => drop(l.name)}>×</button>}
              </li>
            ))}
          </ol>
        </div>
        {canEdit && videoUrl && active && !absent.has(active) && <button className="btn small ghost calib-absent" onClick={notInPicture}>{label(active)}: not in the picture</button>}
        <p className="dim small">Pick a landmark, then click it on the frame. {oneSide ? <>Only the half you filmed is needed. &ldquo;Near&rdquo; means that half, seen from its baseline looking at the net.</> : <>&ldquo;Near&rdquo; is the baseline closest to the camera.</>} Four points are enough if they are not all on one line.</p>
      </div>
    </div>
  );
}
