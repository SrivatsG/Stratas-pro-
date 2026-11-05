"use client";

import { useEffect, useRef } from "react";

// Live wallpaper: a simulated doubles rally drawn as the tracking pipeline would see it.
// Geometry, palette and timings follow the "Live wallpaper" key frame + motion spec in Figma.

export type CourtShot = { rally: number; shot: number; cls: string; hitter: string; conf: number; clock: string };

type Props = {
  variant?: "hero" | "panel";
  onShot?: (shot: CourtShot) => void;
  className?: string;
  label?: string;
};

type Team = "us" | "them";
type Player = { id: string; team: Team; x: number; y: number; tx: number; ty: number; conf: number; trail: [number, number][] };
type ShotClass = "serve" | "return" | "dink" | "drive" | "drop" | "volley" | "lob" | "overhead" | "reset";
type Flight = { cls: ShotClass; from: [number, number]; to: [number, number]; recv: Player; t0: number; dur: number; hmax: number; bounced: boolean };

// Court geometry in feet: x across (-10..10), y from the near baseline (0..44). Net at 22, kitchen lines at 15 and 29.
const D = 34.1, F = 1876, HZ = -191.7, K = 34499, HF = 0.55;
const SHOT: Record<ShotClass, { h: number; dur: number }> = {
  serve: { h: 6, dur: 1.25 }, return: { h: 6.5, dur: 1.3 }, dink: { h: 3.2, dur: 1.25 }, drop: { h: 6, dur: 1.4 },
  reset: { h: 3.6, dur: 1.2 }, volley: { h: 2.8, dur: 0.8 }, drive: { h: 2.6, dur: 0.75 }, lob: { h: 14, dur: 1.9 }, overhead: { h: 1.5, dur: 0.65 },
};
const LIME = (a: number) => `rgba(212,255,58,${a})`;
const IVORY = (a: number) => `rgba(246,242,232,${a})`;
const rand = (a: number, b: number) => a + Math.random() * (b - a);
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));

function pickClass(idx: number, prev?: ShotClass): ShotClass {
  if (idx === 0) return "serve";
  if (idx === 1) return "return";
  if (idx === 2) return Math.random() < 0.62 ? "drop" : "drive";
  if (prev === "lob") return "overhead";
  const r = Math.random();
  if (r < 0.52) return "dink";
  if (r < 0.67) return "volley";
  if (r < 0.77) return "drive";
  if (r < 0.85) return "drop";
  if (r < 0.93) return "reset";
  return "lob";
}

function landing(cls: ShotClass, side: Team, serverX: number): [number, number] {
  const far = side === "them";
  const band = (kitchen: [number, number], mid: [number, number], deep: [number, number]) => {
    const r = cls === "dink" || cls === "drop" || cls === "reset" ? kitchen : cls === "volley" || cls === "overhead" ? mid : cls === "drive" ? (Math.random() < 0.5 ? mid : deep) : deep;
    return rand(r[0], r[1]);
  };
  const y = far ? band([23, 28.4], [29.5, 35], [35, 41.5]) : band([15.6, 21], [9, 14.5], [2.5, 9]);
  const x = cls === "serve" ? -Math.sign(serverX || 1) * rand(2, 8) : rand(-8.4, 8.4);
  return [x, y];
}

export default function LiveCourt({ variant = "hero", onShot, className, label }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const onShotRef = useRef(onShot);
  onShotRef.current = onShot;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const monoFamily = getComputedStyle(document.documentElement).getPropertyValue("--font-mono").trim() || "monospace";

    let W = 0, H = 0, dpr = 1, s = 1, ox = 0, oy = 0, cx = 840;
    let floor: HTMLCanvasElement | null = null;

    const proj = (x: number, y: number): [number, number] => {
      const z = D + y;
      return [ox + (cx + (x * F) / z) * s, oy + (HZ + K / z) * s];
    };
    const unit = (y: number) => (F / (D + y)) * s; // pixels per foot at depth y

    function layout() {
      const rect = canvas!.getBoundingClientRect();
      W = rect.width; H = rect.height;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas!.width = Math.round(W * dpr); canvas!.height = Math.round(H * dpr);
      if (variant === "panel") {
        cx = 720; s = Math.min(W / 1440, H / 900) * 1.34;
        ox = (W - 1440 * s) / 2; oy = (H - 900 * s) / 2 - H * 0.05;
      } else if (W >= H) {
        cx = 840; s = Math.max(W / 1440, H / 900);
        ox = (W - 1440 * s) / 2; oy = (H - 900 * s) / 2;
      } else {
        // Portrait: court sits in the upper half, clear of the headline.
        cx = 720; s = W / 920;
        ox = (W - 1440 * s) / 2; oy = H * 0.21 - 250 * s;
      }
      buildFloor();
    }

    function line(c: CanvasRenderingContext2D, a: [number, number], b: [number, number]) { c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke(); }

    // Static layer: perspective grid, court surface and lines — redrawn only on resize.
    function buildFloor() {
      floor = document.createElement("canvas");
      floor.width = canvas!.width; floor.height = canvas!.height;
      const f = floor.getContext("2d")!;
      f.scale(dpr, dpr);
      f.lineCap = "round";
      f.strokeStyle = IVORY(0.05); f.lineWidth = 1;
      for (let x = -48; x <= 48; x += 4) line(f, proj(x, -8), proj(x, 70));
      for (let y = -8; y <= 70; y += 4) line(f, proj(-48, y), proj(48, y));
      const poly = (pts: [number, number][]) => { f.beginPath(); pts.forEach((p, i) => (i ? f.lineTo(p[0], p[1]) : f.moveTo(p[0], p[1]))); f.closePath(); };
      // Court surface and kitchen tint
      poly([proj(-10, 0), proj(10, 0), proj(10, 44), proj(-10, 44)]);
      f.fillStyle = "rgba(18,21,24,0.55)"; f.fill();
      for (const [a, b] of [[15, 22], [22, 29]]) { poly([proj(-10, a), proj(10, a), proj(10, b), proj(-10, b)]); f.fillStyle = LIME(0.035); f.fill(); }
      poly([proj(-15, -7), proj(15, -7), proj(15, 51), proj(-15, 51)]);
      f.strokeStyle = IVORY(0.1); f.lineWidth = 1; f.stroke();
      poly([proj(-10, 0), proj(10, 0), proj(10, 44), proj(-10, 44)]);
      f.strokeStyle = IVORY(0.62); f.lineWidth = Math.max(1.2, 2 * s); f.stroke();
      f.strokeStyle = IVORY(0.5); f.lineWidth = Math.max(1, 1.5 * s);
      line(f, proj(-10, 15), proj(10, 15)); line(f, proj(-10, 29), proj(10, 29));
      line(f, proj(0, 0), proj(0, 15)); line(f, proj(0, 29), proj(0, 44));
      f.strokeStyle = IVORY(0.25); f.lineWidth = 1; line(f, proj(-11, 22), proj(11, 22));
    }

    function drawNet() {
      const l = proj(-11, 22), r = proj(11, 22), h = 3 * unit(22) * HF;
      ctx!.fillStyle = IVORY(0.022);
      ctx!.beginPath(); ctx!.moveTo(l[0], l[1]); ctx!.lineTo(r[0], r[1]); ctx!.lineTo(r[0], r[1] - h); ctx!.lineTo(l[0], l[1] - h); ctx!.closePath(); ctx!.fill();
      ctx!.strokeStyle = IVORY(0.06); ctx!.lineWidth = 1;
      for (let i = 1; i < 22; i++) { const x = l[0] + ((r[0] - l[0]) * i) / 22; line(ctx!, [x, l[1]], [x, l[1] - h]); }
      ctx!.strokeStyle = IVORY(0.55); ctx!.lineWidth = Math.max(1.5, 2 * s);
      line(ctx!, l, [l[0], l[1] - h]); line(ctx!, r, [r[0], r[1] - h]);
      ctx!.strokeStyle = IVORY(0.8); ctx!.lineWidth = Math.max(1.4, 2 * s);
      line(ctx!, [l[0], l[1] - h], [r[0], r[1] - h]);
    }

    // ---------- simulation ----------
    const players: Player[] = [
      { id: "AJ", team: "us", x: -4.6, y: 13.6, tx: -4.6, ty: 13.6, conf: 0.94, trail: [] },
      { id: "MR", team: "us", x: 4.8, y: 12.5, tx: 4.8, ty: 12.5, conf: 0.91, trail: [] },
      { id: "CP", team: "them", x: -4.4, y: 30.2, tx: -4.4, ty: 30.2, conf: 0.88, trail: [] },
      { id: "LP", team: "them", x: 4.2, y: 35.5, tx: 4.2, ty: 35.5, conf: 0.86, trail: [] },
    ];
    const tagOf = (p: Player) => `${p.team === "us" ? "P" : "O"}${p.id === "AJ" || p.id === "CP" ? 1 : 2} ${p.id}`;
    let flight: Flight | null = null;
    let rally = 18, shotIdx = 0, rallyLen = 9, server: Team = "us", prevCls: ShotClass | undefined;
    let pauseUntil = 0, lastTrail = 0, nextScan = 1.5, scanStart = -10;
    const rings: { x: number; y: number; t0: number }[] = [];
    const clockBase = 14 * 60 + 9;

    function formation(serving: Team) {
      const srv = serving === "us";
      const set = (id: string, x: number, y: number) => { const p = players.find((q) => q.id === id)!; p.tx = x; p.ty = y; };
      set("AJ", -5, srv ? 1.5 : 13.8); set("MR", 5, srv ? 1 : 3);
      set("CP", -5, srv ? 41 : 42.5); set("LP", 5, srv ? 30.2 : 43);
    }

    function startShot(now: number, hitter: Player) {
      const cls = pickClass(shotIdx, prevCls);
      const side: Team = hitter.team === "us" ? "them" : "us";
      const to = landing(cls, side, hitter.x);
      const team = players.filter((p) => p.team === side);
      const recv = team.reduce((a, b) => (Math.abs(b.x - to[0]) < Math.abs(a.x - to[0]) ? b : a));
      const partner = team.find((p) => p !== recv)!;
      const far = side === "them";
      const kitchenLine = far ? 30.3 : 13.7;
      const inKitchen = far ? to[1] < 29 : to[1] > 15;
      recv.tx = clamp(to[0] + rand(-0.6, 0.6), -9.5, 9.5);
      recv.ty = inKitchen ? kitchenLine : clamp(to[1] + (far ? 1.6 : -1.6), far ? 29.5 : 0.5, far ? 43.5 : 14.5);
      partner.tx = clamp((recv.tx > 0 ? -4.6 : 4.6) + recv.tx * 0.25, -9, 9);
      partner.ty = recv.ty + (far ? rand(-0.4, 1.2) : rand(-1.2, 0.4));
      // Hitting team recovers: forward after soft shots, holds depth after hard ones.
      const soft = cls === "dink" || cls === "drop" || cls === "reset" || cls === "volley";
      for (const p of players.filter((q) => q.team === hitter.team)) {
        if (shotIdx < 2 && p === hitter) continue;
        const homeX = p.id === "AJ" || p.id === "CP" ? -4.6 : 4.6;
        p.tx = clamp(homeX + hitter.x * 0.15, -9, 9);
        p.ty = hitter.team === "us" ? (soft ? 13.7 : 9) : soft ? 30.3 : 35;
      }
      hitter.conf = clamp(hitter.conf + rand(-0.03, 0.03), 0.78, 0.98);
      const spec = SHOT[cls];
      flight = { cls, from: [hitter.x, hitter.y], to, recv, t0: now, dur: spec.dur * rand(0.9, 1.1), hmax: spec.h, bounced: false };
      prevCls = cls;
      const elapsed = Math.floor(clockBase + now);
      onShotRef.current?.({ rally, shot: shotIdx + 1, cls, hitter: hitter.id, conf: hitter.conf, clock: `${Math.floor(elapsed / 60)}:${String(elapsed % 60).padStart(2, "0")}` });
      shotIdx++;
    }

    function ballAt(f: Flight, t: number): { x: number; y: number; h: number } {
      const tb = 0.82; // bounce point, then a short hop to the receiver's paddle
      if (t <= tb) {
        const u = t / tb;
        return { x: f.from[0] + (f.to[0] - f.from[0]) * u, y: f.from[1] + (f.to[1] - f.from[1]) * u, h: 4 * f.hmax * u * (1 - u) + 2.5 * (1 - u) };
      }
      const u = (t - tb) / (1 - tb);
      return { x: f.to[0] + (f.recv.x - f.to[0]) * u, y: f.to[1] + (f.recv.y - f.to[1]) * u, h: 2.5 * Math.sin((u * Math.PI) / 2) };
    }

    function step(now: number, dt: number) {
      const k = 1 - Math.exp(-dt * 3.2);
      for (const p of players) {
        p.x += (p.tx - p.x) * k; p.y += (p.ty - p.y) * k;
      }
      if (now - lastTrail > 0.05) {
        lastTrail = now;
        for (const p of players) { p.trail.push([p.x, p.y]); if (p.trail.length > 24) p.trail.shift(); }
      }
      if (now < pauseUntil) return;
      if (!flight) {
        const hitter = players.find((p) => p.team === server && (p.id === "MR" || p.id === "LP"))!;
        startShot(now, hitter);
        return;
      }
      const t = (now - flight.t0) / flight.dur;
      if (!flight.bounced && t >= 0.82) { flight.bounced = true; rings.push({ x: flight.to[0], y: flight.to[1], t0: now }); }
      if (t >= 1) {
        if (shotIdx >= rallyLen) {
          flight = null; pauseUntil = now + 1.4; shotIdx = 0; prevCls = undefined;
          rally++; rallyLen = Math.round(rand(6, 14));
          server = Math.random() < 0.5 ? "us" : "them";
          formation(server);
        } else {
          startShot(now, flight.recv);
        }
      }
    }

    // ---------- drawing ----------
    function drawPlayer(p: Player) {
      const team = p.team === "us";
      const col = team ? LIME : IVORY;
      // trail
      for (let i = 1; i < p.trail.length; i++) {
        const a = proj(p.trail[i - 1][0], p.trail[i - 1][1]), b = proj(p.trail[i][0], p.trail[i][1]);
        ctx!.strokeStyle = col((i / p.trail.length) * (team ? 0.75 : 0.5));
        ctx!.lineWidth = (team ? 3 : 2) * Math.max(0.6, s);
        line(ctx!, a, b);
      }
      const [px, py] = proj(p.x, p.y), u = unit(p.y);
      const fw = 2.4 * u;
      ctx!.beginPath(); ctx!.ellipse(px, py, fw / 2, fw * 0.16, 0, 0, Math.PI * 2);
      if (team) { ctx!.fillStyle = col(0.28); ctx!.fill(); }
      ctx!.strokeStyle = col(0.9); ctx!.lineWidth = 1.5; ctx!.stroke();
      const bw = 2.2 * u, bh = 6 * u * HF;
      ctx!.fillStyle = col(team ? 0.07 : 0.03); ctx!.fillRect(px - bw / 2, py - bh, bw, bh);
      ctx!.strokeStyle = col(team ? 0.8 : 0.5); ctx!.lineWidth = 1;
      ctx!.setLineDash(team ? [] : [4, 4]); ctx!.strokeRect(px - bw / 2, py - bh, bw, bh); ctx!.setLineDash([]);
      // corner ticks on our team's boxes
      if (team) {
        ctx!.strokeStyle = col(1); ctx!.lineWidth = 2; const c = Math.min(10, bw * 0.25);
        for (const [x, y, dx, dy] of [[px - bw / 2, py - bh, 1, 1], [px + bw / 2, py - bh, -1, 1], [px - bw / 2, py, 1, -1], [px + bw / 2, py, -1, -1]] as const) {
          ctx!.beginPath(); ctx!.moveTo(x + dx * c, y); ctx!.lineTo(x, y); ctx!.lineTo(x, y + dy * c); ctx!.stroke();
        }
      }
      const hy = py - bh - 14;
      ctx!.beginPath(); ctx!.arc(px, hy, 5.5, 0, Math.PI * 2);
      if (team) { ctx!.shadowColor = LIME(0.8); ctx!.shadowBlur = 12; ctx!.fillStyle = col(1); ctx!.fill(); ctx!.shadowBlur = 0; }
      else { ctx!.fillStyle = "#050607"; ctx!.fill(); ctx!.strokeStyle = col(0.9); ctx!.lineWidth = 2; ctx!.stroke(); }
      const fs = clamp(11 * s * 1.1, 10, 12);
      ctx!.font = `500 ${fs}px ${monoFamily}`;
      ctx!.fillStyle = col(team ? 1 : 0.78);
      ctx!.fillText(`${tagOf(p)}  ${p.conf.toFixed(2)}`, px + 12, hy + fs * 0.35);
    }

    function drawBall(now: number) {
      if (!flight) return;
      const t = clamp((now - flight.t0) / flight.dur, 0, 1);
      const pt = (b: { x: number; y: number; h: number }): [number, number] => { const [x, y] = proj(b.x, b.y); return [x, y - b.h * unit(b.y) * HF]; };
      // ground track
      const g0 = proj(flight.from[0], flight.from[1]), g1 = proj(flight.to[0], flight.to[1]);
      ctx!.strokeStyle = IVORY(0.16); ctx!.lineWidth = 1; ctx!.setLineDash([2, 6]); line(ctx!, g0, g1);
      // travelled arc
      ctx!.setLineDash([6, 7]); ctx!.strokeStyle = LIME(0.85); ctx!.lineWidth = Math.max(1.4, 2 * s);
      ctx!.beginPath();
      const steps = 28;
      for (let i = 0; i <= steps; i++) { const p = pt(ballAt(flight, (t * i) / steps)); i ? ctx!.lineTo(p[0], p[1]) : ctx!.moveTo(p[0], p[1]); }
      ctx!.stroke();
      if (variant === "hero" && t < 0.82) {
        ctx!.setLineDash([3, 9]); ctx!.strokeStyle = LIME(0.25); ctx!.lineWidth = 1.5; ctx!.beginPath();
        for (let i = 0; i <= 16; i++) { const p = pt(ballAt(flight, t + ((0.82 - t) * i) / 16)); i ? ctx!.lineTo(p[0], p[1]) : ctx!.moveTo(p[0], p[1]); }
        ctx!.stroke();
      }
      ctx!.setLineDash([]);
      const b = ballAt(flight, t);
      const [sx, sy] = proj(b.x, b.y);
      ctx!.fillStyle = "rgba(0,0,0,0.45)"; ctx!.beginPath(); ctx!.ellipse(sx, sy, 5 * s + 2, 2 * s + 1, 0, 0, Math.PI * 2); ctx!.fill();
      const [bx, by] = pt(b);
      ctx!.shadowColor = LIME(0.95); ctx!.shadowBlur = 16;
      ctx!.beginPath(); ctx!.arc(bx, by, Math.max(4, 6 * s), 0, Math.PI * 2);
      ctx!.fillStyle = IVORY(1); ctx!.fill(); ctx!.shadowBlur = 0;
      ctx!.strokeStyle = LIME(1); ctx!.lineWidth = 2; ctx!.stroke();
    }

    function drawRings(now: number) {
      for (let i = rings.length - 1; i >= 0; i--) {
        const r = rings[i], age = (now - r.t0) / 0.6;
        if (age > 1) { rings.splice(i, 1); continue; }
        const [x, y] = proj(r.x, r.y), u = unit(r.y);
        for (const [m, a] of [[1, 0.9], [1.9, 0.45]] as const) {
          const rad = (0.6 + age * 2.6) * m * u;
          ctx!.strokeStyle = LIME(a * (1 - age)); ctx!.lineWidth = 1.5;
          ctx!.beginPath(); ctx!.ellipse(x, y, rad, rad * 0.31, 0, 0, Math.PI * 2); ctx!.stroke();
        }
      }
    }

    function drawScan(now: number) {
      if (now > nextScan) { scanStart = now; nextScan = now + 7; }
      const u = (now - scanStart) / 2.4;
      if (u < 0 || u > 1) return;
      const y = u * H;
      const haze = ctx!.createLinearGradient(0, y - 90, 0, y);
      haze.addColorStop(0, LIME(0)); haze.addColorStop(1, LIME(0.06));
      ctx!.fillStyle = haze; ctx!.fillRect(0, y - 90, W, 90);
      const g = ctx!.createLinearGradient(0, 0, W, 0);
      g.addColorStop(0, LIME(0)); g.addColorStop(0.5, LIME(0.55)); g.addColorStop(1, LIME(0));
      ctx!.fillStyle = g; ctx!.fillRect(0, y, W, 1.5);
    }

    let par = { x: 0, y: 0 }, parT = { x: 0, y: 0 };
    function render(now: number) {
      ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx!.clearRect(0, 0, W, H);
      ctx!.save();
      ctx!.translate(par.x, par.y);
      if (floor) ctx!.drawImage(floor, 0, 0, W, H);
      drawRings(now);
      // depth order: far players, net, ball, near players
      const ballY = flight ? ballAt(flight, clamp((now - flight.t0) / flight.dur, 0, 1)).y : 0;
      const far = players.filter((p) => p.y > 22).sort((a, b) => b.y - a.y);
      const near = players.filter((p) => p.y <= 22).sort((a, b) => b.y - a.y);
      far.forEach(drawPlayer);
      if (ballY > 22) drawBall(now);
      drawNet();
      if (ballY <= 22) drawBall(now);
      near.forEach(drawPlayer);
      ctx!.restore();
      if (!reduce) drawScan(now);
    }

    // Key-frame state for reduced motion and first paint
    flight = { cls: "dink", from: [4.8, 12.5], to: [-3.2, 27.2], recv: players[2], t0: 0, dur: 1, hmax: 5, bounced: false };
    for (const p of players) for (let i = 0; i < 6; i++) p.trail.push([p.x + (p.team === "us" ? -0.4 : 0.3) * (6 - i), p.y - (p.team === "us" ? 1.2 : -0.8) * (6 - i)]);

    layout();
    let raf = 0, running = false, visible = true, last = 0, clock = 0;
    const frozen = () => render(0.62);

    function loop(ts: number) {
      const dt = Math.min(0.05, (ts - last) / 1000 || 0.016);
      last = ts; clock += dt;
      par.x += (parT.x - par.x) * 0.06; par.y += (parT.y - par.y) * 0.06;
      step(clock, dt);
      render(clock);
      raf = requestAnimationFrame(loop);
    }
    function start() { if (running || reduce) return; running = true; last = performance.now(); raf = requestAnimationFrame(loop); }
    function stop() { running = false; cancelAnimationFrame(raf); }

    if (reduce) frozen();
    else { flight = null; pauseUntil = 0.6; formation("us"); start(); }

    const ro = new ResizeObserver(() => { layout(); if (reduce) frozen(); });
    ro.observe(canvas);
    const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; visible && !document.hidden ? start() : stop(); }, { threshold: 0.01 });
    io.observe(canvas);
    const onVis = () => (document.hidden || !visible ? stop() : start());
    document.addEventListener("visibilitychange", onVis);
    const onMove = (e: PointerEvent) => {
      if (reduce || variant !== "hero") return;
      parT = { x: (e.clientX / window.innerWidth - 0.5) * -12, y: (e.clientY / window.innerHeight - 0.5) * -8 };
    };
    window.addEventListener("pointermove", onMove, { passive: true });

    return () => {
      stop(); ro.disconnect(); io.disconnect();
      document.removeEventListener("visibilitychange", onVis);
      window.removeEventListener("pointermove", onMove);
    };
  }, [variant]);

  return <canvas ref={canvasRef} className={className} role="img" aria-label={label ?? "Animated court showing a tracked doubles rally"} />;
}
