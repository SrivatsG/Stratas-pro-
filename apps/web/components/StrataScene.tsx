"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { BOLT, BOLT_SIZE } from "@/components/Brand";
import { CONTACTS, LAYERS, PLAYER_IDS, SHOT_COUNT, TEAM, playersAt } from "@/lib/strata";

// One court, pulled apart into the layers the product works in. Scrolling separates the stack and
// moves the bolt's tip from layer to layer. Everything is drawn from the scroll position plus a slow clock.

type P2 = [number, number];
const N = LAYERS.length;
const YAW = (50 * Math.PI) / 180, PITCH = (29 * Math.PI) / 180;
const CA = Math.cos(YAW), SA = Math.sin(YAW), SP = Math.sin(PITCH), CP = Math.cos(PITCH);
const EDGE_X = 13.5, EDGE_Y = 26;

const LIME = (a: number) => `rgba(190,245,20,${a})`;
const CYAN = (a: number) => `rgba(20,222,214,${a})`;
const WHITE = (a: number) => `rgba(244,251,250,${a})`;
const ORANGE = (a: number) => `rgba(255,133,5,${a})`;
const clamp = (v: number, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const lerp = (a: number, b: number, u: number) => a + (b - a) * u;
const ease = (u: number) => u * u * (3 - 2 * u);

const COURT_LINES: [number, number, number, number][] = [
  [-10, 0, 10, 0], [10, 0, 10, 44], [10, 44, -10, 44], [-10, 44, -10, 0],
  [-10, 15, 10, 15], [-10, 29, 10, 29], [0, 0, 0, 15], [0, 29, 0, 44],
];
const LANDMARKS: P2[] = [[-10, 0], [10, 0], [10, 44], [-10, 44], [-10, 15], [10, 15], [-10, 29], [10, 29]];
// Decorative column heights for the findings layer, back to front so nearer columns cover farther ones.
const COLUMNS = [
  { x: -5, y: 18.5, v: 31 }, { x: 5, y: 18.5, v: 27 },
  { x: -5, y: 11, v: 12 }, { x: 5, y: 11, v: 14 },
  { x: -5, y: 3.5, v: 7 }, { x: 5, y: 3.5, v: 9 },
].sort((a, b) => (b.x * SA + b.y * CA) - (a.x * SA + a.y * CA));
const TALLEST = Math.max(...COLUMNS.map((c) => c.v));
const BOLT_REACH = Math.max(...BOLT.map(([x]) => x)); // how far the bolt leans right of its tip

export default function StrataScene() {
  const sectionRef = useRef<HTMLElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const copyRef = useRef<HTMLDivElement>(null);
  const [step, setStep] = useState(0); // 0 = headline, 1..N = layers

  useEffect(() => {
    const section = sectionRef.current!, canvas = canvasRef.current!, copy = copyRef.current!;
    const ctx = canvas.getContext("2d")!;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const font = getComputedStyle(document.documentElement).getPropertyValue("--font-brand").trim() || "sans-serif";
    let W = 0, H = 0, taken = 0, dpr = 1, raf = 0, visible = true, shown = -1, pos = -1, rippleAt = 0;
    const born = performance.now();

    const resize = () => {
      const r = canvas.getBoundingClientRect();
      const c = copy.getBoundingClientRect();
      W = r.width; H = r.height;
      taken = c.top < r.bottom - 1 ? Math.max(0, c.right + 12 - r.left) : 0;   // canvas width under the text; none when stacked (phones)
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    };
    const wanted = () => {
      const span = section.offsetHeight - window.innerHeight;
      return clamp((window.scrollY - section.offsetTop) / Math.max(1, span)) * N;
    };

    function draw(p: number, now: number) {
      const age = calm ? 9 : (now - born) / 1000;
      const clock = calm ? 5.4 : age;
      const open = lerp(0.52, 1, ease(clamp(p)));
      const active = p - 1;                                   // fractional layer index; below 0 on the headline
      const focus = ease(clamp(p * 1.4 - 0.2));               // 0: whole stack lit, 1: one layer lit
      const strike = clamp((age - 0.25) / 0.38);              // bolt comes down on load
      const flash = age < 0.63 ? 0 : Math.max(0, 1 - (age - 0.63) / 0.9);

      const gapMax = 9.4;
      const S = Math.min((W - taken) / 59, H / 66);
      const gap = gapMax * open;
      const cx = Math.max(W / 2, taken + 29.5 * S), cy = H * 0.53 + (gap * (N - 1) * CP * S) / 2;
      const sway = calm ? 0 : Math.sin(clock * 0.5) * 0.25;
      const P = (x: number, y: number, z: number): P2 => {
        const Y = y - 22, rx = x * CA - Y * SA, ry = x * SA + Y * CA;
        return [cx + rx * S, cy - (ry * SP + z * CP) * S];
      };
      const baseZ = (k: number) => k * gap + sway * (k - 2);

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      ctx.lineCap = "round"; ctx.lineJoin = "round";

      const path = (pts: P2[], close = true) => {
        ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); if (close) ctx.closePath();
      };
      const seg = (z: number, x1: number, y1: number, x2: number, y2: number) => { path([P(x1, y1, z), P(x2, y2, z)], false); ctx.stroke(); };
      const disc = (x: number, y: number, z: number, r: number) => { const c = P(x, y, z); ctx.beginPath(); ctx.ellipse(c[0], c[1], r * S, r * S * SP, 0, 0, Math.PI * 2); };
      const court = (z: number, colour: string, width: number) => { ctx.strokeStyle = colour; ctx.lineWidth = width; for (const [a, b, c, d] of COURT_LINES) seg(z, a, b, c, d); };

      // The bolt stands upright through the stack, its tip on the layer in focus.
      const tipLayer = clamp(active, 0, N - 1) * focus;
      const lo = Math.floor(tipLayer), hi = Math.min(N - 1, lo + 1);
      const tip = P(0, 22, lerp(baseZ(lo), baseZ(hi), ease(tipLayer - lo)));
      const boltH = Math.min(51 * S, tip[1] - 14, ((W - 12 - tip[0]) / BOLT_REACH) * BOLT_SIZE.h), k0 = boltH / BOLT_SIZE.h;
      const bolt = BOLT.map(([x, y]): P2 => [tip[0] + x * k0, tip[1] - boltH + y * k0]);
      const boltSlice = (top: number, bottom: number, dim: number) => {
        const reach = tip[1] - boltH + boltH * strike;
        const b = Math.min(bottom, reach);
        if (b <= top || strike === 0) return;
        ctx.save();
        ctx.beginPath(); ctx.rect(0, top, W, b - top); ctx.clip();
        const g = ctx.createLinearGradient(tip[0], tip[1] - boltH, tip[0], tip[1]);
        g.addColorStop(0, "#ffb02e"); g.addColorStop(0.35, "#ff8505"); g.addColorStop(1, "#f25a05");
        ctx.globalAlpha = dim;
        ctx.shadowColor = ORANGE(0.55 + 0.45 * flash); ctx.shadowBlur = (22 + 60 * flash) * dpr;
        ctx.fillStyle = g; path(bolt); ctx.fill();
        ctx.restore();
      };

      const beat = (clock * 0.9) % (SHOT_COUNT + 1.5);        // loops the scripted rally
      const ripple = calm ? 1 : clamp((now - rippleAt) / 900);

      for (let k = 0; k < N; k++) {
        const z = baseZ(k);
        const near = clamp(1 - Math.abs(active - k));
        const lit = lerp(0.82, 0.22 + 0.78 * near, focus);
        ctx.globalAlpha = lit;

        // Sheet
        const corners = [P(-EDGE_X, 22 - EDGE_Y, z), P(EDGE_X, 22 - EDGE_Y, z), P(EDGE_X, 22 + EDGE_Y, z), P(-EDGE_X, 22 + EDGE_Y, z)];
        path(corners);
        ctx.fillStyle = k === 0 ? "rgba(2,14,16,.92)" : "rgba(3,30,30,.62)"; ctx.fill();
        const rim = ctx.createLinearGradient(corners[3][0], 0, corners[1][0], 0);
        rim.addColorStop(0, LIME(0.95)); rim.addColorStop(1, CYAN(0.95));
        ctx.strokeStyle = rim; ctx.lineWidth = 1.3 + 1.2 * near * focus + 1.6 * flash;
        if (near * focus > 0.5 || flash > 0.05) { ctx.shadowColor = CYAN(0.8); ctx.shadowBlur = 16 * dpr * Math.max(near * focus, flash); }
        ctx.stroke(); ctx.shadowBlur = 0;

        if (k === 0) {
          // Raw footage: soft court, scan line, camera brackets
          court(z, WHITE(0.3), 2.2);
          ctx.strokeStyle = WHITE(0.05); ctx.lineWidth = 1;
          for (let y = -3; y <= 47; y += 2) seg(z, -EDGE_X, y, EDGE_X, y);
          const sy = 22 - EDGE_Y + ((clock * 7) % (EDGE_Y * 2));
          ctx.strokeStyle = WHITE(0.4); ctx.lineWidth = 1.5; seg(z, -EDGE_X, sy, EDGE_X, sy);
          for (const id of PLAYER_IDS) { const at = playersAt(beat)[id]; disc(at[0], at[1], z, 1); ctx.fillStyle = WHITE(0.34); ctx.fill(); }
        } else court(z, WHITE(k === 1 ? 0 : 0.17), 1);

        if (k === 1) {
          path([P(-10, 15, z), P(10, 15, z), P(10, 29, z), P(-10, 29, z)]); ctx.fillStyle = CYAN(0.13); ctx.fill();
          court(z, CYAN(1), 2);
          ctx.strokeStyle = WHITE(0.9); ctx.lineWidth = 2.5; seg(z, -11, 22, 11, 22);
          for (const [x, y] of LANDMARKS) { disc(x, y, z, 0.62); ctx.fillStyle = "#021414"; ctx.fill(); ctx.strokeStyle = LIME(1); ctx.lineWidth = 2; ctx.stroke(); }
        }
        if (k === 2) {
          for (const id of PLAYER_IDS) {
            const colour = TEAM[id] === "us" ? LIME : CYAN;
            for (let j = 0; j < 16; j++) {
              const a = playersAt(beat - j * 0.16)[id], b = playersAt(beat - (j + 1) * 0.16)[id];
              ctx.strokeStyle = colour(0.75 * (1 - j / 16)); ctx.lineWidth = 3.5 * (1 - j / 20); seg(z, a[0], a[1], b[0], b[1]);
            }
            const at = playersAt(beat)[id];
            disc(at[0], at[1], z, 1.7); ctx.fillStyle = colour(0.2); ctx.fill(); ctx.strokeStyle = colour(1); ctx.lineWidth = 2; ctx.stroke();
            disc(at[0], at[1], z, 0.7); ctx.fillStyle = colour(1); ctx.fill();
          }
        }
        if (k === 3) {
          const done = Math.min(CONTACTS.length - 1, beat);
          for (let i = 0; i < CONTACTS.length - 1; i++) {
            const u = clamp(done - i); if (u <= 0) break;
            const [a, b] = [CONTACTS[i].at, CONTACTS[i + 1].at], pts: P2[] = [];
            for (let s = 0; s <= 1.0001; s += 1 / 14) { const t = s * u; pts.push(P(lerp(a[0], b[0], t), lerp(a[1], b[1], t), z + 11 * t * (1 - t))); }
            path(pts, false); ctx.strokeStyle = i === Math.floor(done) ? ORANGE(1) : WHITE(0.4); ctx.lineWidth = i === Math.floor(done) ? 2.6 : 1.4; ctx.stroke();
          }
          CONTACTS.forEach((c, i) => {
            if (i > done) return;
            disc(c.at[0], c.at[1], z, 0.85); ctx.fillStyle = TEAM[c.id] === "us" ? LIME(1) : CYAN(1); ctx.fill();
          });
        }
        if (k === 4) {
          const grow = lerp(0.7, 1, clamp(active - 3));
          for (const c of COLUMNS) {
            const h = (c.v / TALLEST) * 7 * grow, w = 3.7, d = 2.7, top = c.v === TALLEST;
            const [r, g, b] = top ? [255, 133, 5] : [lerp(12, 150, c.v / TALLEST), lerp(120, 226, c.v / TALLEST), lerp(118, 60, c.v / TALLEST)];
            const tone = (m: number) => `rgb(${r * m},${g * m},${b * m})`;
            const q = (x: number, y: number, up: number) => P(c.x + x * w, c.y + y * d, z + up);
            path([q(-1, -1, 0), q(-1, 1, 0), q(-1, 1, h), q(-1, -1, h)]); ctx.fillStyle = tone(0.72); ctx.fill();
            path([q(-1, -1, 0), q(1, -1, 0), q(1, -1, h), q(-1, -1, h)]); ctx.fillStyle = tone(0.46); ctx.fill();
            path([q(-1, -1, h), q(1, -1, h), q(1, 1, h), q(-1, 1, h)]); ctx.fillStyle = tone(1); ctx.fill();
          }
        }

        // Name, painted along the sheet's front edge
        const o = P(-EDGE_X + 0.9, 22 + EDGE_Y - 1.4, z);
        ctx.save();
        ctx.setTransform(dpr * SA, dpr * CA * SP, -dpr * CA, dpr * SA * SP, dpr * o[0], dpr * o[1]);
        ctx.font = `italic 800 ${2.5 * S}px ${font}`; ctx.fillStyle = near * focus > 0.5 ? "#ff9a2e" : WHITE(0.92);
        ctx.fillText(LAYERS[k].label.toUpperCase(), 0, 0);
        ctx.restore();

        // Impact ring where the bolt lands
        if (ripple < 1 && Math.round(tipLayer) === k && strike === 1) {
          disc(0, 22, z, 2 + ripple * 13); ctx.strokeStyle = ORANGE(1 - ripple); ctx.lineWidth = 3 * (1 - ripple) + 0.5; ctx.stroke();
        }
        ctx.globalAlpha = 1;

        const yHere = P(0, 22, z)[1];
        const yNext = k === N - 1 ? 0 : P(0, 22, baseZ(k + 1))[1];
        if (yHere <= tip[1] + 1) boltSlice(yNext, yHere, 1);
        else if (yNext < tip[1]) boltSlice(yNext, tip[1], 1);
      }
    }

    const frame = (now: number) => {
      raf = 0;
      const to = wanted();
      pos = pos < 0 || calm ? to : pos + (to - pos) * 0.16;
      if (Math.abs(to - pos) < 0.001) pos = to;
      const s = Math.round(to);
      if (s !== shown) { if (shown >= 0) rippleAt = now; shown = s; setStep(s); }
      draw(pos, now);
      if (visible && !calm) raf = requestAnimationFrame(frame);
    };
    const kick = () => { if (!raf) raf = requestAnimationFrame(frame); };
    const onResize = () => { resize(); kick(); };

    resize(); rippleAt = born + 630; kick();
    void document.fonts.ready.then(kick);
    const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) kick(); });
    io.observe(section);
    window.addEventListener("resize", onResize);
    window.addEventListener("scroll", kick, { passive: true });
    return () => { cancelAnimationFrame(raf); raf = -1; io.disconnect(); window.removeEventListener("resize", onResize); window.removeEventListener("scroll", kick); };
  }, []);

  const goTo = (k: number) => {
    const section = sectionRef.current!;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.scrollTo({ top: section.offsetTop + (k / N) * (section.offsetHeight - window.innerHeight), behavior: calm ? "auto" : "smooth" });
  };

  return (
    <section className="strata" ref={sectionRef} id="layers" aria-label="How a match is taken apart">
      <div className="strata-stage">
        <canvas ref={canvasRef} aria-hidden="true" />
        <div className="strata-copy" ref={copyRef}>
          <div className={step === 0 ? "strata-panel hero on" : "strata-panel hero"} inert={step !== 0}>
            <h1>Every match has layers</h1>
            <p>Stratas Pro takes your pickleball video apart: court, players, rallies and shots. You check what it found, then coach from it.</p>
            <div className="cta">
              <Link href="/dashboard" className="sbtn solid"><span>Open the dashboard</span></Link>
              <button type="button" className="sbtn" onClick={() => goTo(1)}><span>See the layers</span></button>
            </div>
          </div>
          {LAYERS.map((l, i) => (
            <div key={l.label} className={step === i + 1 ? "strata-panel on" : "strata-panel"}>
              <h2>{l.title}</h2>
              <p>{l.text}</p>
            </div>
          ))}
        </div>
        <nav className="strata-rail" aria-label="Layers">
          {LAYERS.map((l, i) => (
            <button key={l.label} type="button" aria-current={step === i + 1 ? "step" : undefined} onClick={() => goTo(i + 1)}><i aria-hidden="true" />{l.label}</button>
          ))}
        </nav>
      </div>
    </section>
  );
}
