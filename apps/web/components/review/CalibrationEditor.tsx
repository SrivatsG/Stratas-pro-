"use client";

import { useEffect, useRef, useState } from "react";
import { COURT } from "@/components/review/CourtMap";
import { api, type Calibration, type Landmark } from "@/lib/api";
import { clock } from "@/lib/format";

type Fit = { notes: string[]; outliers: string[]; per_landmark: Record<string, { px: number; m: number }> };
type Props = { matchId: string; videoUrl: string | null; playhead: number; calibration: Calibration | null; landmarks: Landmark[]; canEdit: boolean; onSaved: (c: Calibration) => void };

const QUALITY: Record<string, string> = {
  good: "Good: positions are reliable to about 15 cm.", fair: "Fair: positions are approximate. Add or fix landmarks to improve it.",
  poor: "Poor: positions are not used for metrics. Re-mark the landmarks.", none: "Not calibrated.",
};

/** Mark court landmarks on a frame of the video. Four are enough to fit; six or more give a measured quality. */
export default function CalibrationEditor({ matchId, videoUrl, playhead, calibration, landmarks, canEdit, onSaved }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [points, setPoints] = useState<Record<string, [number, number]>>(calibration?.landmarks ?? {});
  const [active, setActive] = useState<string>(landmarks[0]?.name ?? "");
  const [size, setSize] = useState<{ w: number; h: number } | null>(calibration ? { w: calibration.image_width, h: calibration.image_height } : null);
  const [frameMs, setFrameMs] = useState(calibration?.frame_ms ?? Math.round(playhead));
  const [fit, setFit] = useState<Fit | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [dirty, setDirty] = useState(false);

  useEffect(() => { if (videoRef.current) videoRef.current.currentTime = frameMs / 1000; }, [frameMs]);

  const place = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!canEdit || !size || !active) return;
    const box = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - box.left) / box.width) * size.w, y = ((e.clientY - box.top) / box.height) * size.h;
    const next = { ...points, [active]: [Math.round(x * 10) / 10, Math.round(y * 10) / 10] as [number, number] };
    setPoints(next);
    setDirty(true);
    const order = landmarks.map((l) => l.name);
    const following = [...order.slice(order.indexOf(active) + 1), ...order].find((n) => !(n in next));
    if (following) setActive(following);
  };
  const save = async () => {
    if (!size) return;
    setBusy(true);
    try {
      const out = await api.put<{ calibration: Calibration; fit: Fit }>(`/matches/${matchId}/calibration`,
        { landmarks: points, image_width: size.w, image_height: size.h, frame_ms: frameMs });
      setFit(out.fit); setError(null); setDirty(false);
      onSaved(out.calibration);
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  };
  const count = Object.keys(points).length;
  const lines = !dirty && calibration?.lines && size ? calibration.lines : null;
  const kx = calibration && size ? size.w / calibration.image_width : 1, ky = calibration && size ? size.h / calibration.image_height : 1;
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
                  const n = landmarks.findIndex((l) => l.name === name) + 1, r = size.w / 110;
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
            <button className="btn small ghost" onClick={() => { setPoints({}); setDirty(true); setFit(null); setActive(landmarks[0]?.name ?? ""); }} disabled={!count}>Clear all</button>
            <button className="btn small primary" onClick={() => void save()} disabled={busy || count < 4 || !dirty}>{busy ? "Fitting…" : "Save calibration"}</button>
          </div>
        )}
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
            {landmarks.map((l, i) => (
              <g key={l.name} className={`${l.name === active ? "active" : ""} ${l.name in points ? "placed" : ""}`}>
                <circle cx={mx(l.court_xy_m[0])} cy={my(l.court_xy_m[1])} r="7" /><text x={mx(l.court_xy_m[0])} y={my(l.court_xy_m[1]) + 3} textAnchor="middle">{i + 1}</text>
              </g>
            ))}
            <text x="60" y="218" textAnchor="middle" className="cap">camera side</text>
          </svg>
          <ol className="calib-list">
            {landmarks.map((l, i) => (
              <li key={l.name}>
                <button className={l.name === active ? "active" : ""} onClick={() => setActive(l.name)} disabled={!canEdit}>
                  <span className="mono">{i + 1}</span>{l.label}
                  <em className="mono">{l.name in points ? (fit?.per_landmark[l.name] ? `${fit.per_landmark[l.name].m.toFixed(2)} m` : "placed") : "—"}</em>
                </button>
                {canEdit && l.name in points && <button className="x" aria-label={`Remove ${l.label}`} onClick={() => { const next = { ...points }; delete next[l.name]; setPoints(next); setDirty(true); }}>×</button>}
              </li>
            ))}
          </ol>
        </div>
        <p className="dim small">Pick a landmark, then click it on the frame. Landmarks hidden by a player can be skipped. &ldquo;Near&rdquo; is the baseline closest to the camera.</p>
      </div>
    </div>
  );
}
