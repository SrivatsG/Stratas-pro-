// Geometry and copy for the landing page's layered court (components/StrataScene.tsx).
// Court frame: x across (-10..10 ft), y from our baseline (0) to theirs (44), z up. Net at y = 22.

export type V2 = [number, number];
export type PlayerId = "AJ" | "MR" | "CP" | "LP";
export const TEAM: Record<PlayerId, "us" | "them"> = { AJ: "us", MR: "us", CP: "them", LP: "them" };
export const PLAYER_IDS = Object.keys(TEAM) as PlayerId[];

type Frame = Record<PlayerId, V2>;

// One scripted rally: where everyone stands as each shot is struck.
const K: Frame[] = [
  { AJ: [-4.6, -0.6], MR: [4.4, -0.9], CP: [-4.8, 41.2], LP: [4.9, 30.4] },
  { AJ: [-4.6, 0.2], MR: [4.2, -0.4], CP: [-4.7, 39.8], LP: [4.8, 30.4] },
  { AJ: [-4.5, 2.2], MR: [3.6, 3.0], CP: [-4.4, 33.5], LP: [4.6, 30.4] },
  { AJ: [-4.3, 10.5], MR: [3.9, 9.8], CP: [-4.4, 30.3], LP: [1.9, 29.7] },
  { AJ: [-3.6, 14.0], MR: [4.2, 13.9], CP: [-4.3, 30.4], LP: [2.8, 30.2] },
  { AJ: [-3.9, 14.2], MR: [4.3, 14.0], CP: [-3.9, 30.4], LP: [4.3, 29.9] },
  { AJ: [-2.0, 14.1], MR: [7.8, 14.4], CP: [-4.0, 30.4], LP: [3.6, 30.2] },
  { AJ: [-1.6, 14.2], MR: [6.2, 14.5], CP: [-0.3, 29.9], LP: [3.4, 30.3] },
];
const HITTERS: PlayerId[] = ["MR", "CP", "MR", "LP", "AJ", "LP", "MR", "CP"];

export const SHOT_COUNT = HITTERS.length;
/** Where each shot of the rally was struck. */
export const CONTACTS = HITTERS.map((id, i) => ({ id, at: K[i][id] }));

/** Player positions `t` shots into the rally. */
export function playersAt(t: number): Frame {
  const i = Math.max(0, Math.min(K.length - 2, Math.floor(t)));
  const s = Math.max(0, Math.min(1, t - i)), u = s * s * (3 - 2 * s);
  const mix = (id: PlayerId): V2 => [K[i][id][0] + (K[i + 1][id][0] - K[i][id][0]) * u, K[i][id][1] + (K[i + 1][id][1] - K[i][id][1]) * u];
  return { AJ: mix("AJ"), MR: mix("MR"), CP: mix("CP"), LP: mix("LP") };
}

// Bottom to top. Every sentence describes something the product does today (docs/requirements_status.md).
export const LAYERS = [
  { label: "Video", title: "Start with the video", text: "Upload a match filmed from a fixed camera. The original file stays exactly as you sent it." },
  { label: "Court", title: "Lay down the court", text: "Mark the court lines once on a frame. From then on, positions are measured on the real court, not on the screen." },
  { label: "Players", title: "Follow every player", text: "Name each player once. They are tracked through the match and told apart by what they wear." },
  { label: "Rallies", title: "Break it into rallies", text: "Paddle sounds suggest when each shot was hit. Serves and returns are labelled for you, and you confirm the rest." },
  { label: "Findings", title: "Read what happened", text: "See where points are won and where they slip. Every finding shows its sample size and opens the moment in the video." },
];
