"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import {
  CHAPTERS, INTRO, LAYERS, PLAYERS, SHOTS, TOTAL,
  ballAt, bounceAge, cameraAt, makeProjector, playersAt, shotAt, type PlayerId,
} from "@/lib/rally";

const LIME = (a: number) => `rgba(212,255,58,${a})`;
const IVORY = (a: number) => `rgba(246,242,232,${a})`;
const clamp = (v: number, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const BEAT_VH = 70; // scroll distance per beat

const BASE_CONF: Record<PlayerId, number> = { AJ: 0.94, MR: 0.91, CP: 0.88, LP: 0.86 };
const COURT_LINES: [number, number, number, number][] = [
  [-10, 0, 10, 0], [10, 0, 10, 44], [10, 44, -10, 44], [-10, 44, -10, 0],
  [-10, 15, 10, 15], [-10, 29, 10, 29], [0, 0, 0, 15], [0, 29, 0, 44],
];
const KEYPOINTS: [number, number][] = [[-10, 0], [10, 0], [10, 44], [-10, 44], [-10, 15], [10, 15], [-10, 29], [10, 29], [0, 0], [0, 15], [0, 29], [0, 44]];

function clockAt(t: number) {
  const s = Math.max(0, 14 * 60 + 22 + (t - INTRO) * 1.8);
  return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}.${Math.floor((s % 1) * 10)}`;
}

export default function MatchScroll() {
  const sectionRef = useRef<HTMLElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fillRef = useRef<HTMLDivElement>(null);
  const clockRef = useRef<HTMLSpanElement>(null);
  const [chapter, setChapter] = useState(0);

  useEffect(() => {
    const section = sectionRef.current!, canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const mono = getComputedStyle(document.documentElement).getPropertyValue("--font-mono").trim() || "monospace";
    let W = 0, H = 0, dpr = 1, cur = 0, raf = 0, visible = true, lastCh = -1, lastClock = "";

    const resize = () => {
      const r = canvas.getBoundingClientRect();
      W = r.width; H = r.height; dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    };

    const target = () => {
      const top = section.offsetTop, span = section.offsetHeight - window.innerHeight;
      return clamp((window.scrollY - top) / Math.max(1, span)) * (TOTAL - 0.001);
    };

    function draw(t: number, now: number) {
      const P = makeProjector(cameraAt(t, W > H * 1.1 ? -6 : 0), W, H);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = "#050607"; ctx.fillRect(0, 0, W, H);
      ctx.lineCap = "round"; ctx.lineJoin = "round";

      const seg = (x1: number, y1: number, x2: number, y2: number, z1 = 0, z2 = z1) => {
        const a = P(x1, y1, z1), b = P(x2, y2, z2);
        if (!a || !b) return;
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      };
      const poly = (pts: [number, number, number?][]) => {
        const q = pts.map(([x, y, z]) => P(x, y, z ?? 0));
        if (q.some((p) => !p)) return false;
        ctx.beginPath(); q.forEach((p, i) => (i ? ctx.lineTo(p![0], p![1]) : ctx.moveTo(p![0], p![1]))); ctx.closePath();
        return true;
      };
      const groundEllipse = (x: number, y: number, r: number) => {
        const c = P(x, y), a = P(x + r, y), b = P(x, y + r);
        if (!c || !a || !b) return false;
        ctx.beginPath(); ctx.ellipse(c[0], c[1], Math.hypot(a[0] - c[0], a[1] - c[1]), Math.max(0.5, Math.hypot(b[0] - c[0], b[1] - c[1])), 0, 0, Math.PI * 2);
        return true;
      };

      // Layer visibility, all derived from t
      const courtProg = clamp((t - INTRO) / 0.75);
      const calibrated = clamp((t - 1.75) / 0.5);
      const trk = clamp((t - 2.05) / 0.4) * (1 - clamp((t - 12.7) / 0.6));
      const ballL = clamp((t - 3.0) / 0.3) * (1 - clamp((t - 12.7) / 0.6));
      const zones = clamp((t - 4.0) / 0.4) * (1 - clamp((t - 7.9) / 0.5));

      // Stadium floor grid, in subdivided segments so it clips cleanly
      ctx.strokeStyle = IVORY(0.045); ctx.lineWidth = 1;
      for (let x = -44; x <= 44; x += 4) for (let y = -12; y < 72; y += 4) seg(x, y, x, y + 4);
      for (let y = -12; y <= 72; y += 4) for (let x = -44; x < 44; x += 4) seg(x, y, x + 4, y);

      // Court surface + kitchens
      if (poly([[-15, -7], [15, -7], [15, 51], [-15, 51]])) { ctx.fillStyle = "rgba(14,16,19,0.9)"; ctx.fill(); }
      if (poly([[-10, 0], [10, 0], [10, 44], [-10, 44]])) { ctx.fillStyle = "#15191d"; ctx.fill(); }
      const us = playersAt(t);
      const established = us.AJ[1] > 12.3 && us.MR[1] > 12.3 && us.AJ[1] < 15.8 && us.MR[1] < 15.8;
      for (const [a, b] of [[15, 22], [22, 29]]) {
        if (poly([[-10, a], [10, a], [10, b], [-10, b]])) {
          const near = a === 15;
          ctx.fillStyle = LIME(0.025 + zones * (near && established ? 0.16 : 0.07)); ctx.fill();
        }
      }
      if (zones > 0) {
        ctx.font = `500 ${11}px ${mono}`; ctx.textAlign = "center"; ctx.fillStyle = LIME(0.7 * zones);
        for (const [y, label] of [[18.5, established ? "KITCHEN · ESTABLISHED" : "KITCHEN"], [25.5, "KITCHEN"]] as const) {
          const p = P(0, y); if (p) ctx.fillText(label, p[0], p[1] + 4);
        }
        ctx.textAlign = "start";
      }

      // Court lines: faint as filmed, then drawn in lime by calibration, settling to ivory
      ctx.lineWidth = 1.2; ctx.strokeStyle = IVORY(0.2);
      for (const [a, b, c, d] of COURT_LINES) seg(a, b, c, d);
      if (courtProg > 0) {
        ctx.lineWidth = 2;
        for (const [a, b, c, d] of COURT_LINES) {
          if (calibrated === 0) { ctx.strokeStyle = LIME(0.9); seg(a, b, a + (c - a) * courtProg, b + (d - b) * courtProg); continue; }
          ctx.strokeStyle = IVORY(0.2 + 0.52 * calibrated); seg(a, b, c, d);
          if (calibrated < 1) { ctx.strokeStyle = LIME(0.9 * (1 - calibrated)); seg(a, b, c, d); }
        }
        const kp = courtProg * (1 - calibrated * 0.6);
        ctx.strokeStyle = LIME(kp); ctx.lineWidth = 1.5;
        for (const [x, y] of KEYPOINTS) {
          const p = P(x, y); if (!p) continue;
          ctx.beginPath(); ctx.moveTo(p[0] - 6, p[1]); ctx.lineTo(p[0] + 6, p[1]); ctx.moveTo(p[0], p[1] - 6); ctx.lineTo(p[0], p[1] + 6); ctx.stroke();
        }
      }

      // Bounce rings
      const bo = bounceAge(t);
      if (bo) {
        for (const [m, a] of [[1, 0.9], [2, 0.4]] as const) {
          if (groundEllipse(bo.at[0], bo.at[1], (0.5 + bo.age * 2.4) * m)) { ctx.strokeStyle = LIME(a * (1 - bo.age) * Math.max(0.35, ballL)); ctx.lineWidth = 1.6; ctx.stroke(); }
        }
      }

      // Depth-sorted scene: players, net, ball (far first)
      const ball = ballAt(t);
      const sa = shotAt(t);
      const occluded = sa && SHOTS[sa.i].cls === "unknown" && sa.u < 0.4;
      type Obj = { y: number; draw: () => void };
      const objs: Obj[] = [];
      const idle = reduce ? 0 : now / 1000;

      for (const pl of PLAYERS) {
        const [x, y] = us[pl.id];
        const ph = pl.id.charCodeAt(0) + pl.id.charCodeAt(1);
        objs.push({
          y, draw: () => {
            if (groundEllipse(x, y, 1.1)) { ctx.fillStyle = "rgba(0,0,0,0.45)"; ctx.fill(); }
            const bob = Math.sin(idle * 2.2 + ph) * 0.07;
            const foot = P(x, y, 0), hip = P(x, y, 2.9 + bob), sh = P(x, y, 4.6 + bob), head = P(x, y, 5.45 + bob);
            if (!foot || !hip || !sh || !head) return;
            const k = hip[2];
            ctx.strokeStyle = IVORY(0.8);
            ctx.lineWidth = Math.max(1.2, 0.26 * k);
            for (const dx of [-0.45, 0.45]) { const f = P(x + dx, y, 0); if (f) { ctx.beginPath(); ctx.moveTo(hip[0], hip[1]); ctx.lineTo(f[0], f[1]); ctx.stroke(); } }
            ctx.lineWidth = Math.max(2, 0.7 * k);
            ctx.beginPath(); ctx.moveTo(hip[0], hip[1]); ctx.lineTo(sh[0], sh[1]); ctx.stroke();
            ctx.fillStyle = IVORY(0.85);
            ctx.beginPath(); ctx.arc(head[0], head[1], Math.max(2, 0.33 * head[2]), 0, Math.PI * 2); ctx.fill();
            // paddle arm reaches toward the ball when it is close
            const dx = ball[0] - x, dy = ball[1] - y, d = Math.hypot(dx, dy);
            const reach = d < 9 ? 1 : 0.35;
            const ux = d ? dx / d : 0, uy = d ? dy / d : 1;
            const hand = P(x + ux * 1.5 * reach + 0.5, y + uy * 1.5 * reach, 3.9 + bob);
            if (hand) {
              ctx.lineWidth = Math.max(1, 0.2 * k); ctx.beginPath(); ctx.moveTo(sh[0], sh[1]); ctx.lineTo(hand[0], hand[1]); ctx.stroke();
              ctx.fillStyle = pl.team === "us" ? "#0d1203" : "#1c2024"; ctx.strokeStyle = IVORY(0.85); ctx.lineWidth = 1.2;
              ctx.beginPath(); ctx.ellipse(hand[0], hand[1], Math.max(2, 0.28 * hand[2]), Math.max(3, 0.38 * hand[2]), 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
            }
          },
        });
      }
      objs.push({
        y: 22, draw: () => {
          const h = 2.9;
          if (poly([[-11, 22, 0], [11, 22, 0], [11, 22, h], [-11, 22, h]])) { ctx.fillStyle = IVORY(0.03); ctx.fill(); }
          ctx.strokeStyle = IVORY(0.07); ctx.lineWidth = 1;
          for (let x = -10.5; x < 11; x += 1) seg(x, 22, x, 22, 0, h);
          ctx.strokeStyle = IVORY(0.6); ctx.lineWidth = 2.5; seg(-11, 22, -11, 22, 0, 3); seg(11, 22, 11, 22, 0, 3);
          ctx.strokeStyle = IVORY(0.88); ctx.lineWidth = 2.6; seg(-11, 22, 11, 22, 3, 3);
        },
      });
      objs.push({
        y: ball[1], draw: () => {
          if (groundEllipse(ball[0], ball[1], 0.35)) { ctx.fillStyle = `rgba(0,0,0,${0.5 * clamp(1 - ball[2] / 14)})`; ctx.fill(); }
          // trail
          if (t > INTRO) {
            let prev: [number, number, number] | null = null;
            for (let i = 10; i >= 0; i--) {
              const b = ballAt(Math.max(INTRO, t - i * 0.018));
              const p = P(b[0], b[1], b[2]);
              if (p && prev) { ctx.strokeStyle = LIME(0.55 * (1 - i / 10)); ctx.lineWidth = Math.max(1, 0.32 * p[2] * (1 - i / 12)); ctx.beginPath(); ctx.moveTo(prev[0], prev[1]); ctx.lineTo(p[0], p[1]); ctx.stroke(); }
              prev = p;
            }
          }
          const p = P(ball[0], ball[1], ball[2]); if (!p) return;
          const r = Math.max(3.5, 0.24 * p[2]);
          ctx.globalAlpha = occluded ? 0.35 : 1;
          ctx.shadowColor = LIME(0.9); ctx.shadowBlur = 16;
          ctx.fillStyle = IVORY(1); ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, Math.PI * 2); ctx.fill();
          ctx.shadowBlur = 0; ctx.strokeStyle = LIME(1); ctx.lineWidth = 2; ctx.stroke();
          ctx.globalAlpha = 1;
        },
      });
      objs.sort((a, b) => b.y - a.y).forEach((o) => o.draw());

      // ---- analysis overlays ----
      ctx.font = `500 ${W < 500 ? 9 : 11}px ${mono}`;
      if (trk > 0) {
        for (const pl of PLAYERS) {
          const [x, y] = us[pl.id];
          const pts = [P(x - 1.1, y, 0), P(x + 1.1, y, 0), P(x - 1.1, y, 6.1), P(x + 1.1, y, 6.1)];
          if (pts.some((q) => !q)) continue;
          const xs = pts.map((q) => q![0]), ys = pts.map((q) => q![1]);
          const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
          const mine = pl.team === "us";
          const col = mine ? LIME : IVORY;
          let conf = BASE_CONF[pl.id] - (sa ? (sa.i % 3) * 0.01 : 0);
          if (pl.id === "MR" && occluded) conf = 0.63;
          ctx.strokeStyle = col((mine ? 0.85 : 0.55) * trk); ctx.lineWidth = 1;
          ctx.setLineDash(mine ? [] : [4, 4]); ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); ctx.setLineDash([]);
          if (mine) {
            const c = Math.min(10, (x1 - x0) * 0.3); ctx.lineWidth = 2; ctx.strokeStyle = col(trk);
            for (const [cx, cy, sx, sy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]] as const) {
              ctx.beginPath(); ctx.moveTo(cx + sx * c, cy); ctx.lineTo(cx, cy); ctx.lineTo(cx, cy + sy * c); ctx.stroke();
            }
          }
          const tag = `${pl.tag} ${pl.id}  ${conf.toFixed(2)}`;
          const tw = ctx.measureText(tag).width + 12;
          ctx.fillStyle = mine ? LIME(0.95 * trk) : `rgba(5,6,7,${0.8 * trk})`;
          ctx.fillRect(x0, y0 - 20, tw, 17);
          if (!mine) { ctx.strokeStyle = IVORY(0.5 * trk); ctx.strokeRect(x0 + 0.5, y0 - 19.5, tw - 1, 16); }
          ctx.fillStyle = mine ? `rgba(13,18,3,${trk})` : IVORY(0.9 * trk);
          ctx.fillText(tag, x0 + 6, y0 - 8);
          if (zones > 0 && mine && established) {
            if (groundEllipse(x, y, 1.6)) { ctx.strokeStyle = LIME(0.8 * zones); ctx.lineWidth = 1.5; ctx.setLineDash([3, 4]); ctx.stroke(); ctx.setLineDash([]); }
          }
        }
      }

      if (ballL > 0 && sa) {
        const sh = SHOTS[sa.i];
        const t0 = INTRO + sa.i;
        // full arc of the current shot: travelled solid-dashed, remainder faint
        ctx.lineWidth = 1.8;
        for (const [from, to, a, dash] of [[0, sa.u, 0.9, [7, 6]], [sa.u, 1, 0.28, [2, 7]]] as const) {
          ctx.setLineDash(dash as unknown as number[]); ctx.strokeStyle = LIME(a * ballL); ctx.beginPath();
          let started = false;
          for (let k = 0; k <= 24; k++) {
            const u = from + ((to - from) * k) / 24;
            const b = ballAt(t0 + u), p = P(b[0], b[1], b[2]); if (!p) continue;
            started ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); started = true;
          }
          ctx.stroke();
        }
        ctx.setLineDash([]);
        if (sh.land && sa.u < 0.8 && groundEllipse(sh.land[0], sh.land[1], 0.9)) { ctx.strokeStyle = LIME(0.45 * ballL); ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]); }
        // class pill riding with the ball
        const p = P(ball[0], ball[1], ball[2]);
        if (p) {
          const unknown = sh.cls === "unknown";
          const label = `${sh.cls.toUpperCase()}  ${sh.conf.toFixed(2)}`;
          ctx.font = `500 12px ${mono}`;
          const tw = ctx.measureText(label).width + 16, bx = p[0] + 16, by = p[1] - 30;
          ctx.fillStyle = unknown ? `rgba(5,6,7,${0.85 * ballL})` : LIME(0.95 * ballL);
          ctx.fillRect(bx, by, tw, 22);
          if (unknown) { ctx.setLineDash([4, 3]); ctx.strokeStyle = IVORY(0.8 * ballL); ctx.lineWidth = 1; ctx.strokeRect(bx + 0.5, by + 0.5, tw - 1, 21); ctx.setLineDash([]); }
          ctx.fillStyle = unknown ? IVORY(ballL) : `rgba(13,18,3,${ballL})`;
          ctx.fillText(label, bx + 8, by + 15);
          ctx.strokeStyle = (unknown ? IVORY : LIME)(0.6 * ballL); ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(p[0] + 4, p[1] - 4); ctx.lineTo(bx, by + 11); ctx.stroke();
        }
      }
    }

    const frame = (now: number) => {
      const tgt = target();
      cur = reduce ? tgt : cur + (tgt - cur) * 0.12;
      if (Math.abs(tgt - cur) < 0.0005) cur = tgt;
      draw(cur, now);
      const ch = Math.min(CHAPTERS.length - 1, Math.floor(cur));
      if (ch !== lastCh) { lastCh = ch; setChapter(ch); }
      if (fillRef.current) fillRef.current.style.transform = `scaleX(${cur / TOTAL})`;
      const c = clockAt(cur);
      if (c !== lastClock && clockRef.current) { lastClock = c; clockRef.current.textContent = c; }
      if (visible) raf = requestAnimationFrame(frame);
    };

    resize();
    cur = target();
    const ro = new ResizeObserver(resize); ro.observe(canvas);
    const io = new IntersectionObserver(([e]) => {
      visible = e.isIntersecting;
      cancelAnimationFrame(raf);
      if (visible) raf = requestAnimationFrame(frame);
    }, { threshold: 0 });
    io.observe(section);
    raf = requestAnimationFrame(frame);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); };
  }, []);

  const seek = (beat: number) => {
    const s = sectionRef.current; if (!s) return;
    const span = s.offsetHeight - window.innerHeight;
    window.scrollTo({ top: s.offsetTop + (beat / TOTAL) * span, behavior: "smooth" });
  };

  const ch = CHAPTERS[chapter];
  const won = chapter >= 11;
  return (
    <section ref={sectionRef} className="ms" style={{ height: `calc(${TOTAL * BEAT_VH}vh + 100vh)` }} aria-label="Rally 18, played by scrolling">
      <div className="ms-stage">
        <canvas ref={canvasRef} className="ms-canvas" role="img" aria-label="A doubles rally rendered as the analysis pipeline sees it" />
        <div className="ms-shade" aria-hidden="true" />
        <div className="grain" aria-hidden="true" />

        <div className="bug" aria-label="Score">
          <span className="bug-g mono">G1</span>
          <span className="bug-team us"><i />JENSEN / RIVERA<b className="mono">{won ? 5 : 4}</b></span>
          <span className="bug-team them"><i />CHEN / PARK<b className="mono">3</b></span>
          <span className="bug-srv mono">SRV 2</span>
          <span className="bug-clock mono" ref={clockRef}>14:22.0</span>
        </div>

        <div className={`ms-copy ${chapter === 0 ? "intro" : ""} ${chapter === 13 ? "end" : ""}`} key={chapter}>
          <p className="ms-kicker mono">{ch.kicker}</p>
          <h2 className="ms-title display">{ch.title}</h2>
          <p className="ms-say say">{ch.say}</p>
          {ch.data && <p className="ms-data mono">{ch.data.map((d) => <span key={d}>{d}</span>)}</p>}
          {chapter === 13 && (
            <div className="ms-cta">
              <Link href="/dashboard" className="btn primary">Open the dashboard <span className="arrow">→</span></Link>
              <Link href="/dashboard/matches" className="btn">Match library</Link>
            </div>
          )}
        </div>

        <ol className="ms-layers" aria-label="Analysis layers">
          {LAYERS.map((l, i) => (
            <li key={l} className={i <= ch.layer ? (i === ch.layer ? "on now" : "on") : ""}>
              <span className="mono">{String(i).padStart(2, "0")}</span>{l}
            </li>
          ))}
        </ol>

        {chapter === 11 && (
          <aside className="ms-card" aria-label="Rally summary">
            <p className="mono k">RALLY 18 · LOGGED</p>
            <dl className="mono">
              <div><dt>Shots</dt><dd>10</dd></div>
              <div><dt>Length</dt><dd>0:18</dd></div>
              <div><dt>Won by</dt><dd className="lime">Jensen / Rivera</dd></div>
              <div><dt>Ended</dt><dd>Error · net</dd></div>
              <div><dt>Tag</dt><dd>Kitchen control</dd></div>
              <div><dt>Review</dt><dd>1 shot</dd></div>
            </dl>
          </aside>
        )}
        {chapter === 12 && (
          <aside className="ms-card review" aria-label="Correction">
            <p className="mono k">SHOT 09 · RIVERA · 14:36.4</p>
            <p className="corr"><s className="mono">UNKNOWN 0.41</s><span className="arrow">→</span><b className="mono">COUNTER-VOLLEY</b></p>
            <p className="mono meta">coach_verified · model label kept alongside</p>
            <Link href="/dashboard" className="ms-link">Open in the rally explorer →</Link>
          </aside>
        )}

        <div className="ms-scrub" aria-label="Rally timeline">
          <div className="ms-track"><div className="ms-fill" ref={fillRef} /></div>
          {SHOTS.map((s, i) => (
            <button key={i} className={`ms-tick ${chapter === i + 1 ? "cur" : ""} ${s.cls === "unknown" ? "unk" : ""}`}
              style={{ left: `${((INTRO + i) / TOTAL) * 100}%` }} onClick={() => seek(INTRO + i + 0.4)} aria-label={`Shot ${i + 1}: ${s.cls}`}>
              <span className="mono">{s.short}</span>
            </button>
          ))}
        </div>

        {chapter === 0 && <div className="ms-cue mono" aria-hidden="true">SCROLL TO PLAY<span /></div>}
      </div>
    </section>
  );
}
