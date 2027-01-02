"use client";

import { forwardRef, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import CourtMap, { type Dot } from "@/components/review/CourtMap";
import { api, type Calibration, type Match, type Positions, type Rally } from "@/lib/api";
import { clock } from "@/lib/format";

const WINDOW_MS = 30_000;
const SPEEDS = [0.25, 0.5, 1, 2];
const LIME = "rgba(185,242,20,", CYAN = "rgba(20,220,210,", WHITE = "rgba(244,251,250,", GREY = "rgba(169,194,190,", ORANGE = "rgba(255,133,5,";

export type ReviewHandle = { seek: (ms: number, play?: boolean) => void; time: () => number; pause: () => void };
type Props = {
  match: Match; videoUrl: string | null; durationMs: number; rallies: Rally[]; calibration: Calibration | null;
  selectedRallyId: string | null; onTime: (ms: number) => void; onPickRally: (rally: Rally) => void; footer?: React.ReactNode;
};

/** Nearest sample of a time-sorted [[t, ...], ...] list within `tolerance` ms, or null. */
function nearest(points: number[][], t: number, tolerance: number): number {
  let lo = 0, hi = points.length - 1;
  if (hi < 0) return -1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (points[mid][0] < t) lo = mid + 1; else hi = mid; }
  const best = lo > 0 && Math.abs(points[lo - 1][0] - t) < Math.abs(points[lo][0] - t) ? lo - 1 : lo;
  return Math.abs(points[best][0] - t) <= tolerance ? best : -1;
}

const VideoReview = forwardRef<ReviewHandle, Props>(function VideoReview(
  { match, videoUrl, durationMs, rallies, calibration, selectedRallyId, onTime, onPickRally, footer }, ref) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const cache = useRef(new Map<number, Positions>());
  const pending = useRef(new Set<number>());
  const clockRef = useRef(match.clip?.start_ms ?? 0);   // ms; the source of truth when there is no video
  const [time, setTime] = useState(match.clip?.start_ms ?? 0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [layers, setLayers] = useState({ players: true, ball: true, court: false, unnamed: false });
  const [videoError, setVideoError] = useState(false);
  const [mediaMs, setMediaMs] = useState<number | null>(null);   // length the browser read from the file
  const [, bump] = useState(0);
  const hasVideo = !!videoUrl && !videoError;
  const fps = match.asset?.fps ?? 30;
  // Processing records the video's length; until it has run, trust the browser's reading of the file
  // over the page's placeholder, or the timeline ends early and the playhead runs off its end.
  const duration = Math.max(1, match.asset?.duration_ms ?? (hasVideo && mediaMs ? mediaMs : durationMs));

  // A match can be one part of a longer video: the timeline then covers that part only. Times stay times in the file.
  const from = match.clip?.start_ms ?? 0;
  const known = match.asset?.duration_ms ?? mediaMs;        // null until the file has been read
  const until = Math.max(from + 1000, Math.min(match.clip?.end_ms ?? known ?? duration, known ?? Infinity));
  const share = (ms: number) => ((ms - from) / (until - from)) * 100;

  // Once players are named, boxes without a name are mostly not players (net post, passers-by, paddles): hidden unless asked for.
  const hideUnnamed = !layers.unnamed && (match.tracks?.assigned ?? 0) > 0;
  const team = useMemo(() => {
    const map = new Map<string, { team: "us" | "them"; label: string }>();
    match.players.us.forEach((p) => map.set(p.id, { team: "us", label: p.initials }));
    match.players.them.forEach((p) => map.set(p.id, { team: "them", label: p.initials }));
    return map;
  }, [match.players]);

  // Positions are fetched in 30-second windows around the playhead and kept.
  const ensure = useCallback((t: number) => {
    for (const index of [Math.floor(t / WINDOW_MS), Math.floor(t / WINDOW_MS) + 1]) {
      if (index < 0 || index * WINDOW_MS > until || cache.current.has(index) || pending.current.has(index)) continue;
      pending.current.add(index);
      api.get<Positions>(`/matches/${match.id}/positions?from_ms=${index * WINDOW_MS}&to_ms=${(index + 1) * WINDOW_MS + 500}`)
        .then((p) => { cache.current.set(index, p); bump((n) => n + 1); })
        .catch(() => undefined)
        .finally(() => pending.current.delete(index));
    }
  }, [match.id, until]);
  useEffect(() => { cache.current.clear(); pending.current.clear(); bump((n) => n + 1); }, [match.id, match.tracks?.assigned, calibration?.id]);

  const now = useCallback(() => (hasVideo && videoRef.current ? videoRef.current.currentTime * 1000 : clockRef.current), [hasVideo]);
  const seek = useCallback((ms: number, play?: boolean) => {
    const t = Math.max(from, Math.min(until, ms));
    clockRef.current = t;
    const v = videoRef.current;
    if (hasVideo && v) { v.currentTime = t / 1000; if (play) void v.play().catch(() => undefined); }
    else if (play) setPlaying(true);
    setTime(t);
    onTime(t);
    ensure(t);
  }, [from, until, hasVideo, onTime, ensure]);
  const pause = useCallback(() => { if (hasVideo) videoRef.current?.pause(); setPlaying(false); }, [hasVideo]);
  useImperativeHandle(ref, () => ({ seek, time: now, pause }), [seek, now, pause]);

  const toggle = useCallback(() => {
    const v = videoRef.current;
    if (hasVideo && v) { if (v.paused) void v.play().catch(() => undefined); else v.pause(); }
    else setPlaying((p) => !p);
  }, [hasVideo]);
  useEffect(() => { if (videoRef.current) videoRef.current.playbackRate = speed; }, [speed, hasVideo]);

  const window_ = cache.current.get(Math.floor(time / WINDOW_MS)) ?? null;

  // Draw loop: advances the clock (no video) and paints the overlay on every animation frame.
  useEffect(() => {
    let raf = 0, last = performance.now(), lastReport = 0;
    const draw = (stamp: number) => {
      const dt = stamp - last;
      last = stamp;
      if (!hasVideo && playing) {
        clockRef.current = Math.min(until, clockRef.current + dt * speed);
        if (clockRef.current >= until) setPlaying(false);
      }
      const t = now();
      if (hasVideo && t >= until && match.clip?.end_ms) videoRef.current?.pause();      // the next part starts here
      if (stamp - lastReport > 100) { lastReport = stamp; setTime(t); onTime(t); ensure(t); }
      const canvas = canvasRef.current, video = videoRef.current;
      const data = cache.current.get(Math.floor(t / WINDOW_MS));
      if (canvas && hasVideo && video && video.videoWidth) {
        const box = canvas.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
        if (canvas.width !== Math.round(box.width * dpr) || canvas.height !== Math.round(box.height * dpr)) {
          canvas.width = Math.round(box.width * dpr); canvas.height = Math.round(box.height * dpr);
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.setTransform(1, 0, 0, 1, 0, 0);
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          // The video is letter-boxed inside the element; map source pixels onto the picture area.
          const scale = Math.min(canvas.width / video.videoWidth, canvas.height / video.videoHeight);
          ctx.setTransform(scale, 0, 0, scale, (canvas.width - video.videoWidth * scale) / 2, (canvas.height - video.videoHeight * scale) / 2);
          const unit = 1 / scale * dpr;
          // Track boxes are in the pixel frame they were detected in; rescale if the calibration frame differs.
          if (layers.court && calibration?.lines) {
            const kx = video.videoWidth / calibration.image_width, ky = video.videoHeight / calibration.image_height;
            ctx.strokeStyle = `${WHITE}0.85)`; ctx.lineWidth = 1.5 * unit;
            for (const line of calibration.lines) {
              ctx.beginPath();
              line.forEach(([x, y], i) => (i ? ctx.lineTo(x * kx, y * ky) : ctx.moveTo(x * kx, y * ky)));
              ctx.stroke();
            }
          }
          if (data && layers.players) {
            const sx = match.asset?.width ? video.videoWidth / match.asset.width : 1, sy = match.asset?.height ? video.videoHeight / match.asset.height : 1;
            ctx.font = `600 ${11 * unit}px ui-monospace, monospace`;
            for (const track of data.tracks) {
              const i = nearest(track.points, t, 250);
              if (i < 0) continue;
              const [, x1, y1, x2, y2] = track.points[i];
              const who = track.match_player_id ? team.get(track.match_player_id) : undefined;
              if (!who && hideUnnamed) continue;
              const colour = who?.team === "us" ? LIME : who ? CYAN : GREY;
              ctx.strokeStyle = `${colour}0.95)`; ctx.lineWidth = 2 * unit;
              ctx.setLineDash(who?.team === "them" ? [6 * unit, 4 * unit] : []);
              ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
              ctx.setLineDash([]);
              const text = who?.label ?? `#${track.label}`;
              const tw = ctx.measureText(text).width + 8 * unit;
              ctx.fillStyle = `${colour}0.95)`;
              ctx.fillRect(x1 * sx, y1 * sy - 16 * unit, tw, 16 * unit);
              ctx.fillStyle = "#0b1402";
              ctx.fillText(text, x1 * sx + 4 * unit, y1 * sy - 4 * unit);
            }
          }
          if (data && layers.ball && data.ball.length) {
            const sx = match.asset?.width ? video.videoWidth / match.asset.width : 1, sy = match.asset?.height ? video.videoHeight / match.asset.height : 1;
            const i = nearest(data.ball, t, 120);
            if (i >= 0) {
              ctx.strokeStyle = `${ORANGE}0.6)`; ctx.lineWidth = 2 * unit; ctx.beginPath();
              for (let k = Math.max(0, i - 8); k <= i; k++) { const [, bx, by] = data.ball[k]; if (k === Math.max(0, i - 8)) ctx.moveTo(bx * sx, by * sy); else ctx.lineTo(bx * sx, by * sy); }
              ctx.stroke();
              ctx.fillStyle = `${ORANGE}1)`; ctx.beginPath(); ctx.arc(data.ball[i][1] * sx, data.ball[i][2] * sy, 5 * unit, 0, Math.PI * 2); ctx.fill();
            }
          }
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [hasVideo, playing, speed, until, match.clip?.end_ms, layers, hideUnnamed, calibration, match.asset?.width, match.asset?.height, team, now, onTime, ensure]);

  // Keyboard: space play/pause, arrows step a frame, shift+arrows 2 s, [ and ] previous / next rally.
  const onKey = (e: React.KeyboardEvent) => {
    if ((e.target as HTMLElement).tagName === "SELECT" || (e.target as HTMLElement).tagName === "INPUT") return;
    const step = e.shiftKey ? 2000 : 1000 / fps;
    if (e.key === " ") { e.preventDefault(); toggle(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); pause(); seek(now() - step); }
    else if (e.key === "ArrowRight") { e.preventDefault(); pause(); seek(now() + step); }
    else if (e.key === "[" || e.key === "]") {
      const t = now();
      const target = e.key === "]" ? rallies.find((r) => r.start_ms > t + 200) : [...rallies].reverse().find((r) => r.start_ms < t - 1200);
      if (target) { onPickRally(target); seek(target.start_ms); }
    }
  };

  const current = rallies.find((r) => time >= r.start_ms && time <= r.end_ms);
  const dots: Dot[] = [];
  const trails: Record<string, [number, number][]> = {};
  if (window_?.calibrated) {
    for (const track of window_.tracks) {
      const i = nearest(track.points, time, 250);
      if (i < 0 || !track.court) continue;
      const who = track.match_player_id ? team.get(track.match_player_id) : undefined;
      if (!who && hideUnnamed) continue;
      dots.push({ id: track.track_id, label: who?.label ?? `#${track.label}`, team: who?.team ?? null, x: track.court[i][0], y: track.court[i][1] });
      trails[track.track_id] = track.court.slice(Math.max(0, i - 15), i + 1) as [number, number][];
    }
  }

  return (
    <article className="panel video-panel" onKeyDown={onKey}>
      <header>
        <p className="eyebrow">Video review{match.is_sample && " · sample data"}</p>
        <div className="layer-toggles" role="group" aria-label="Overlays">
          {(["players", "ball", "court", "unnamed"] as const).map((k) => (
            <button key={k} aria-pressed={layers[k]} onClick={() => setLayers({ ...layers, [k]: !layers[k] })} disabled={!hasVideo}
              title={k === "unnamed" ? "Also show boxes that were not matched to a player" : undefined}>{k}</button>
          ))}
        </div>
      </header>
      <div className={`video-box ${hasVideo ? "real" : "replay"}`} tabIndex={0} aria-label="Match video. Space plays or pauses, arrow keys step one frame.">
        {hasVideo ? (
          <>
            <video ref={videoRef} src={videoUrl ?? undefined} preload="metadata" playsInline onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
              onLoadedMetadata={(e) => { const v = e.currentTarget, d = v.duration; setMediaMs(Number.isFinite(d) && d > 0 ? d * 1000 : null); if (v.currentTime * 1000 < from) v.currentTime = from / 1000; }}
              onError={() => setVideoError(true)} onClick={toggle} />
            <canvas ref={canvasRef} className="video-canvas" aria-hidden="true" />
          </>
        ) : (
          <div className="replay-court">
            <CourtMap dots={dots} trails={trails} label="Top-down replay of tracked player positions" />
            <p className="replay-note mono">{videoUrl && videoError ? "This video cannot be played in the browser. Showing tracked positions instead."
              : window_ && !window_.calibrated ? "No video and no court calibration yet." : "No video for this match. Replay drawn from tracked positions."}</p>
          </div>
        )}
        <div className="video-hud mono">
          <span>{current ? `RALLY ${current.number}` : "BETWEEN RALLIES"}</span>
          <span>{clock(time, true)} / {clock(until)}</span>
        </div>
      </div>

      <div className="transport">
        <button className="btn small" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>{playing ? "❚❚ Pause" : "▶ Play"}</button>
        <button className="btn small ghost" onClick={() => { pause(); seek(now() - 1000 / fps); }} aria-label="Back one frame" title="Back one frame (←)">◂ frame</button>
        <button className="btn small ghost" onClick={() => { pause(); seek(now() + 1000 / fps); }} aria-label="Forward one frame" title="Forward one frame (→)">frame ▸</button>
        <div className="speed" role="group" aria-label="Playback speed">
          {SPEEDS.map((s) => <button key={s} aria-pressed={speed === s} onClick={() => setSpeed(s)}>{s}×</button>)}
        </div>
        <span className="mono dim small keys">space · ← → · [ ]</span>
      </div>

      <div className="scrub" role="slider" tabIndex={0} aria-label="Match timeline" aria-valuemin={Math.round(from / 1000)} aria-valuemax={Math.round(until / 1000)} aria-valuenow={Math.round(time / 1000)}
        aria-valuetext={clock(time)}
        onClick={(e) => { const r = e.currentTarget.getBoundingClientRect(); seek(from + ((e.clientX - r.left) / r.width) * (until - from)); }}>
        {rallies.map((r) => (
          <button key={r.id} className={`seg ${r.winner_guessed ? "unknown" : r.winner ?? "unknown"} ${r.needs_review ? "review" : ""} ${selectedRallyId === r.id ? "sel" : ""}`}
            style={{ left: `${share(r.start_ms)}%`, width: `${Math.max(0.25, share(r.end_ms) - share(r.start_ms))}%` }}
            title={`Rally ${r.number} · ${clock(r.start_ms)} · ${r.winner_guessed ? "winner guessed, not confirmed" : r.winner === "us" ? "won" : r.winner === "them" ? "lost" : "winner not recorded"}${r.needs_review ? " · needs review" : ""}`}
            onClick={(e) => { e.stopPropagation(); onPickRally(r); seek(r.start_ms); }} aria-label={`Rally ${r.number}`} />
        ))}
        {current?.events.map((ev) => <i key={ev.id} className="mark" style={{ left: `${share(ev.timestamp_ms)}%` }} />)}
        <i className="head" style={{ left: `${Math.max(0, share(time))}%` }} />
      </div>
      <div className="timeline-legend mono">
        <span><i className="sw lime" /> won</span><span><i className="sw hatch" /> lost</span><span><i className="sw grey" /> winner not confirmed</span>
        <span><i className="sw review" /> needs review</span>
      </div>
      {footer}
    </article>
  );
});

export default VideoReview;
