// Scripted rally for the scroll-driven landing page.
// Everything is a pure function of timeline time `t` (in beats), so scrolling backwards rewinds exactly.
// Court frame: x across (-10..10 ft), y from our baseline (0) to theirs (44), z up. Net at y = 22.

export type V2 = [number, number];
export type V3 = [number, number, number];
export type PlayerId = "AJ" | "MR" | "CP" | "LP";

export const PLAYERS: { id: PlayerId; team: "us" | "them"; tag: string; name: string }[] = [
  { id: "AJ", team: "us", tag: "P1", name: "Jensen" },
  { id: "MR", team: "us", tag: "P2", name: "Rivera" },
  { id: "CP", team: "them", tag: "O1", name: "Chen" },
  { id: "LP", team: "them", tag: "O2", name: "Park" },
];

type Keyframe = Record<PlayerId, V2>;

// Player positions at the moment each shot is struck (index 10 = after the point).
const K: Keyframe[] = [
  { AJ: [-4.6, -0.6], MR: [4.4, -0.9], CP: [-4.8, 41.2], LP: [4.9, 30.4] },
  { AJ: [-4.6, 0.2], MR: [4.2, -0.4], CP: [-4.7, 39.8], LP: [4.8, 30.4] },
  { AJ: [-4.5, 2.2], MR: [3.6, 3.0], CP: [-4.4, 33.5], LP: [4.6, 30.4] },
  { AJ: [-4.3, 10.5], MR: [3.9, 9.8], CP: [-4.4, 30.3], LP: [1.9, 29.7] },
  { AJ: [-3.6, 14.0], MR: [4.2, 13.9], CP: [-4.3, 30.4], LP: [2.8, 30.2] },
  { AJ: [-3.9, 14.2], MR: [4.3, 14.0], CP: [-3.9, 30.4], LP: [4.3, 29.9] },
  { AJ: [-2.0, 14.1], MR: [7.8, 14.4], CP: [-4.0, 30.4], LP: [3.6, 30.2] },
  { AJ: [-1.6, 14.2], MR: [6.2, 14.5], CP: [-0.3, 29.9], LP: [3.4, 30.3] },
  { AJ: [-1.4, 14.0], MR: [5.9, 14.7], CP: [-0.5, 30.0], LP: [3.2, 30.4] },
  { AJ: [-1.5, 14.1], MR: [5.8, 14.8], CP: [-0.8, 30.1], LP: [3.0, 30.6] },
  { AJ: [-2.6, 13.2], MR: [4.6, 13.0], CP: [-1.6, 31.4], LP: [3.4, 31.2] },
];

export type Shot = {
  hitter: PlayerId;
  cls: string;
  conf: number;
  short: string;
  land?: V2; // bounce point; omitted when the next player volleys it
  apex: number; // extra arc height, ft
  hc: number; // contact height
  hNext?: number; // height at the next contact (volleys)
  end?: V3; // final shot only: where the ball stops
};

export const SHOTS: Shot[] = [
  { hitter: "MR", cls: "serve", conf: 0.97, short: "SRV", land: [-4.4, 37.2], apex: 4.5, hc: 1.6 },
  { hitter: "CP", cls: "return", conf: 0.94, short: "RET", land: [3.3, 5.6], apex: 6, hc: 2.4 },
  { hitter: "MR", cls: "drop", conf: 0.81, short: "DRP", land: [1.3, 25.4], apex: 8.5, hc: 2.2 },
  { hitter: "LP", cls: "dink", conf: 0.88, short: "DNK", land: [-3.2, 18.6], apex: 3.0, hc: 1.6 },
  { hitter: "AJ", cls: "dink", conf: 0.86, short: "DNK", land: [4.0, 25.5], apex: 3.0, hc: 1.5 },
  { hitter: "LP", cls: "dink", conf: 0.84, short: "DNK", land: [7.7, 18.5], apex: 3.0, hc: 1.6 },
  { hitter: "MR", cls: "dink", conf: 0.79, short: "DNK", land: [0.2, 25.2], apex: 3.4, hc: 1.2 },
  { hitter: "CP", cls: "drive", conf: 0.77, short: "DRV", apex: 0.6, hc: 2.6, hNext: 3.4 },
  { hitter: "MR", cls: "unknown", conf: 0.41, short: "???", apex: 1.4, hc: 3.4, hNext: 1.0 },
  { hitter: "CP", cls: "volley", conf: 0.83, short: "VOL", apex: 0.4, hc: 1.0, end: [-0.9, 22.15, 2.4] },
];

export const INTRO = 1; // beats before the serve
export const OUTRO = 3; // point, review, pull-out
export const TOTAL = INTRO + SHOTS.length + OUTRO; // 14 beats

const clamp = (v: number, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const lerp = (a: number, b: number, u: number) => a + (b - a) * u;
export const ease = (u: number) => u * u * (3 - 2 * u);

export function playersAt(t: number): Keyframe {
  const s = t - INTRO;
  if (s <= 0) return K[0];
  const i = Math.min(Math.floor(s), SHOTS.length);
  if (i >= SHOTS.length) return K[SHOTS.length];
  const u = ease(clamp(s - i));
  const a = K[i], b = K[i + 1];
  const out = {} as Keyframe;
  for (const p of PLAYERS) out[p.id] = [lerp(a[p.id][0], b[p.id][0], u), lerp(a[p.id][1], b[p.id][1], u)];
  return out;
}

const BOUNCE_AT = 0.8;

/** Ball position for shot i at flight progress u (0..1). */
function ballInShot(i: number, u: number): V3 {
  const sh = SHOTS[i];
  const c = K[i][sh.hitter];
  if (sh.end) {
    const e = sh.end;
    if (u < 0.7) {
      const s = u / 0.7;
      return [lerp(c[0], e[0], s), lerp(c[1], e[1], s), lerp(sh.hc, e[2], s) + 4 * sh.apex * s * (1 - s)];
    }
    const s = (u - 0.7) / 0.3; // drops off the tape onto their side
    return [lerp(e[0], e[0] - 0.1, s), lerp(e[1], e[1] + 0.6, s), e[2] * (1 - s * s)];
  }
  const next = SHOTS[i + 1];
  const n = K[i + 1][next.hitter];
  if (sh.land) {
    const L = sh.land;
    if (u < BOUNCE_AT) {
      const s = u / BOUNCE_AT;
      return [lerp(c[0], L[0], s), lerp(c[1], L[1], s), lerp(sh.hc, 0, s) + 4 * sh.apex * s * (1 - s)];
    }
    const s = (u - BOUNCE_AT) / (1 - BOUNCE_AT);
    return [lerp(L[0], n[0], s), lerp(L[1], n[1], s), next.hc * Math.sin((s * Math.PI) / 2) + 1.2 * Math.sin(s * Math.PI)];
  }
  const hn = sh.hNext ?? next.hc;
  return [lerp(c[0], n[0], u), lerp(c[1], n[1], u), lerp(sh.hc, hn, u) + 4 * sh.apex * u * (1 - u)];
}

export function ballAt(t: number): V3 {
  const s = t - INTRO;
  if (s <= 0) { const p = K[0].MR; return [p[0] - 0.4, p[1] + 0.3, 1.6 + 0.15 * Math.sin(t * 6)]; }
  const i = Math.floor(s);
  if (i >= SHOTS.length) { const e = SHOTS[SHOTS.length - 1].end!; return [e[0] - 0.1, e[1] + 0.6, 0]; }
  return ballInShot(i, clamp(s - i));
}

/** Shot index (0-based) and flight progress at time t, or null outside the rally. */
export function shotAt(t: number): { i: number; u: number } | null {
  const s = t - INTRO;
  if (s < 0 || s >= SHOTS.length) return null;
  return { i: Math.floor(s), u: s - Math.floor(s) };
}

export function bounceAge(t: number): { at: V2; age: number } | null {
  const sa = shotAt(t);
  if (!sa) return null;
  const land = SHOTS[sa.i].land;
  if (!land || sa.u < BOUNCE_AT) return null;
  return { at: land, age: (sa.u - BOUNCE_AT) / (1 - BOUNCE_AT) };
}

// ---------- camera ----------
export type Cam = { pos: V3; tgt: V3; fov: number };
const CAMS: Record<string, Cam> = {
  intro: { pos: [0, -52, 44], tgt: [0, 20, 0], fov: 36 },
  broadcast: { pos: [0, -27, 23], tgt: [0, 16, 0], fov: 46 },
  low: { pos: [0, -22, 12], tgt: [0, 22, 3], fov: 50 },
  overhead: { pos: [0, 21, 120], tgt: [0, 22, 0], fov: 36 },
  action: { pos: [0, -20, 10], tgt: [0, 20, 3], fov: 52 },
  point: { pos: [0, -24, 15], tgt: [0, 20, 2], fov: 48 },
  end: { pos: [0, -80, 90], tgt: [0, 22, 0], fov: 26 },
};
const CAM_KEYS: [number, string][] = [
  [0, "intro"], [1, "broadcast"], [2.6, "broadcast"], [3.4, "low"], [4.3, "overhead"], [7.6, "overhead"],
  [8.4, "action"], [10.6, "action"], [11.2, "point"], [12.2, "point"], [13.4, "end"], [TOTAL, "end"],
];

export function cameraAt(t: number, shiftX: number): Cam {
  let k = CAM_KEYS.length - 2;
  for (let j = 0; j < CAM_KEYS.length - 1; j++) if (t < CAM_KEYS[j + 1][0]) { k = j; break; }
  const [t0, a] = CAM_KEYS[k], [t1, b] = CAM_KEYS[k + 1];
  const u = ease(clamp((t - t0) / (t1 - t0)));
  const A = CAMS[a], B = CAMS[b];
  const mix = (p: V3, q: V3): V3 => [lerp(p[0], q[0], u) + shiftX, lerp(p[1], q[1], u), lerp(p[2], q[2], u)];
  return { pos: mix(A.pos, B.pos), tgt: mix(A.tgt, B.tgt), fov: lerp(A.fov, B.fov, u) };
}

/** Builds a projector for a camera into a W×H viewport. Returns [x, y, scale] or null if behind the camera. */
export function makeProjector(cam: Cam, W: number, H: number) {
  const [px, py, pz] = cam.pos;
  let fx = cam.tgt[0] - px, fy = cam.tgt[1] - py, fz = cam.tgt[2] - pz;
  const fl = Math.hypot(fx, fy, fz); fx /= fl; fy /= fl; fz /= fl;
  // right = forward × worldUp(0,0,1)
  let rx = fy, ry = -fx; const rl = Math.hypot(rx, ry) || 1; rx /= rl; ry /= rl;
  // up = right × forward
  const ux = ry * fz, uy = -rx * fz, uz = rx * fy - ry * fx;
  // Portrait screens zoom in a little and let the court bleed off the sides.
  const f = (Math.min(W * (W < H ? 1.35 : 1), H * 1.6) / 2) / Math.tan(((cam.fov * Math.PI) / 180) / 2);
  return (x: number, y: number, z = 0): [number, number, number] | null => {
    const dx = x - px, dy = y - py, dz = z - pz;
    const zc = dx * fx + dy * fy + dz * fz;
    if (zc < 1) return null;
    const xc = dx * rx + dy * ry;
    const yc = dx * ux + dy * uy + dz * uz;
    return [W / 2 + (f * xc) / zc, H / 2 - (f * yc) / zc, f / zc];
  };
}

// ---------- chapters (DOM copy) ----------
export type Chapter = { kicker: string; title: string; say: string; data?: string[]; layer: number };

export const LAYERS = ["Footage", "Court model", "Player tracks", "Ball path", "Shot class", "Kitchen zones", "Review"];

export const CHAPTERS: Chapter[] = [
  { kicker: "Game 1 · 4–3–2", title: "Rally 18", say: "Jensen and Rivera to serve. Scroll to play the point.", layer: 0 },
  { kicker: "Shot 01 / 10", title: "Serve", say: "Rivera, underhand, deep to the backhand. The court model locks before it lands.", data: ["SERVE 0.97", "court calibrated"], layer: 1 },
  { kicker: "Shot 02 / 10", title: "Return", say: "Chen sends it back deep and follows it in. Four players, four tracks.", data: ["RETURN 0.94", "4 tracks"], layer: 2 },
  { kicker: "Shot 03 / 10", title: "Drop", say: "The third shot. High, soft, falling into the kitchen.", data: ["DROP 0.81", "lands in NVZ"], layer: 4 },
  { kicker: "Shot 04 / 10", title: "Dink", say: "Now the kitchen game. Everyone at the line.", data: ["DINK 0.88", "kitchen 4 / 4"], layer: 5 },
  { kicker: "Shot 05 / 10", title: "Dink", say: "Cross-court. Patience at net height.", data: ["DINK 0.86"], layer: 5 },
  { kicker: "Shot 06 / 10", title: "Dink", say: "Park goes wide to Rivera's right.", data: ["DINK 0.84", "wide right"], layer: 5 },
  { kicker: "Shot 07 / 10", title: "Dink", say: "Stretched. The reply sits up in the middle.", data: ["DINK 0.79", "middle"], layer: 5 },
  { kicker: "Shot 08 / 10", title: "Speed-up", say: "Chen attacks the body.", data: ["DRIVE 0.77", "hitter O1"], layer: 5 },
  { kicker: "Shot 09 / 10", title: "Unknown", say: "Rivera counters with the paddle hidden behind Jensen. The model doesn't guess.", data: ["UNKNOWN 0.41", "needs review"], layer: 5 },
  { kicker: "Shot 10 / 10", title: "Tape", say: "Chen's volley finds the net.", data: ["VOLLEY 0.83", "error · net"], layer: 5 },
  { kicker: "Point", title: "5–3–2", say: "Ten shots, eighteen seconds, the kitchen held from shot four.", data: ["rally 18 logged"], layer: 5 },
  { kicker: "Review", title: "Corrected", say: "One label needed a coach. Unknown became counter-volley; the original stays on record.", data: ["1 correction"], layer: 6 },
  { kicker: "Match", title: "1 of 74", say: "Every rally, on the record.", layer: 6 },
];
