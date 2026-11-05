// Sample data shaped like the planned shared/schemas contract (Match, Rally, Event, Insight).
// Every number shown in the UI comes from here and is labelled as sample data.

export type ShotClass = "serve" | "return" | "dink" | "drive" | "drop" | "volley" | "lob" | "overhead" | "reset" | "unknown";
export type Provenance = "model_candidate" | "coach_verified" | "coach_corrected";
export type Side = "us" | "them";

export const SHOT_CLASSES: ShotClass[] = ["serve", "return", "dink", "drive", "drop", "volley", "lob", "overhead", "reset", "unknown"];

export type ShotEvent = {
  id: string;
  t: string; // match clock
  actor: string;
  shotClass: ShotClass;
  confidence: number;
  provenance: Provenance;
};

export type Rally = {
  id: number;
  game: 1 | 2 | 3;
  start: string;
  duration: string;
  shots: number;
  winner: Side;
  endedBy: "winner" | "error" | "unknown";
  tag: string;
  confidence: number;
  needsReview: boolean;
  sequence: ShotEvent[];
};

export const match = {
  id: "denver-2026-10-18",
  title: { us: "Jensen / Rivera", them: "Chen / Park" },
  event: "PPA Denver Open",
  format: "Mixed doubles",
  date: "18 Oct 2026",
  camera: "Fixed elevated camera",
  games: [
    { us: 11, them: 7 },
    { us: 8, them: 11 },
    { us: 11, them: 9 },
  ],
  result: { us: 2, them: 1 },
  rallies: 74,
  ralliesWon: 41,
  duration: "58:12",
  lineage: { pipeline: "pipeline-0.4.2", shotModel: "shot-classifier-0.3.1", tracker: "bytetrack-tuned-0.2", metrics: "metrics-0.2.0" },
  status: "completed" as const,
};

export const players = {
  us: [
    { id: "AJ", name: "Alex Jensen", hand: "R" },
    { id: "MR", name: "Maya Rivera", hand: "R" },
  ],
  them: [
    { id: "CP", name: "Chris Chen", hand: "R" },
    { id: "LP", name: "Leah Park", hand: "L" },
  ],
};

// ATP-style head-to-head rows. `better` says which direction is favourable.
export const headToHead = [
  { label: "Rallies won", us: 41, them: 33, unit: "", better: "high", n: "74 rallies" },
  { label: "Kitchen arrival on serve return", us: 64, them: 52, unit: "%", better: "high", n: "37 / 37 return games" },
  { label: "Third-shot drop lands soft", us: 58, them: 44, unit: "%", better: "high", n: "31 / 27 drops" },
  { label: "Transition success", us: 47, them: 39, unit: "%", better: "high", n: "45 / 41 attempts" },
  { label: "Dinks per rally", us: 4.1, them: 3.6, unit: "", better: "none", n: "74 rallies" },
  { label: "Unforced error candidates", us: 9, them: 13, unit: "", better: "low", n: "coach-reviewed" },
] as const;

// Rally-by-rally winners for the point-flow (momentum) chart; 1 = us, 0 = them.
const g1 = "1101101110011101101101101";
const g2 = "0100110100101100100110100";
const g3 = "110100110101101001011001"; // 17 + 11 + 13 = 41 of 74 rallies won
export const rallyFlow = [g1, g2, g3].map((s, i) => ({ game: i + 1, results: s.split("").map((c) => (c === "1" ? 1 : 0)) }));

export const shotDistribution: { cls: ShotClass; count: number; conf: number }[] = [
  { cls: "dink", count: 212, conf: 0.86 },
  { cls: "drive", count: 96, conf: 0.81 },
  { cls: "drop", count: 61, conf: 0.74 },
  { cls: "volley", count: 88, conf: 0.79 },
  { cls: "serve", count: 37, conf: 0.97 },
  { cls: "return", count: 37, conf: 0.93 },
  { cls: "reset", count: 29, conf: 0.66 },
  { cls: "lob", count: 14, conf: 0.72 },
  { cls: "overhead", count: 9, conf: 0.84 },
  { cls: "unknown", count: 31, conf: 0 },
];

// NBA-style zone map: share of our contacts by court zone, split by rally outcome.
export const zones = {
  won: { kitchenL: 31, kitchenR: 27, transitionL: 12, transitionR: 14, baselineL: 7, baselineR: 9 },
  lost: { kitchenL: 18, kitchenR: 16, transitionL: 21, transitionR: 19, baselineL: 12, baselineR: 14 },
  n: { won: 41, lost: 33 },
};

const seq = (rally: number, classes: ShotClass[], confs: number[], start: number): ShotEvent[] =>
  classes.map((c, i) => ({
    id: `r${rally}-s${i + 1}`,
    t: `${Math.floor((start + i * 1.3) / 60)}:${String(Math.floor((start + i * 1.3) % 60)).padStart(2, "0")}`,
    actor: ["MR", "CP", "AJ", "LP"][i % 4],
    shotClass: c,
    confidence: confs[i] ?? 0.8,
    provenance: i === 0 ? "coach_verified" : "model_candidate",
  }));

export const rallies: Rally[] = [
  { id: 18, game: 1, start: "14:22", duration: "0:18", shots: 11, winner: "us", endedBy: "winner", tag: "Kitchen control", confidence: 0.94, needsReview: false,
    sequence: seq(18, ["serve", "return", "drop", "dink", "dink", "dink", "dink", "dink", "volley", "dink", "volley"], [0.98, 0.95, 0.81, 0.9, 0.88, 0.91, 0.86, 0.84, 0.77, 0.89, 0.83], 862) },
  { id: 17, game: 1, start: "13:41", duration: "0:09", shots: 5, winner: "them", endedBy: "error", tag: "Third-shot drop", confidence: 0.82, needsReview: true,
    sequence: seq(17, ["serve", "return", "drop", "unknown", "drive"], [0.97, 0.92, 0.58, 0, 0.71], 821) },
  { id: 16, game: 1, start: "12:57", duration: "0:26", shots: 18, winner: "us", endedBy: "winner", tag: "Transition", confidence: 0.89, needsReview: false,
    sequence: seq(16, ["serve", "return", "drive", "reset", "drop", "dink", "dink", "dink", "dink", "dink", "dink", "dink", "dink", "dink", "volley", "volley", "reset", "overhead"], [0.98, 0.94, 0.86, 0.69, 0.75, 0.9, 0.88, 0.9, 0.87, 0.85, 0.9, 0.88, 0.86, 0.84, 0.8, 0.78, 0.66, 0.9], 777) },
  { id: 15, game: 1, start: "11:48", duration: "0:13", shots: 8, winner: "them", endedBy: "winner", tag: "Return depth", confidence: 0.77, needsReview: true,
    sequence: seq(15, ["serve", "return", "drive", "volley", "lob", "unknown", "overhead", "volley"], [0.97, 0.63, 0.8, 0.79, 0.7, 0, 0.82, 0.74], 708) },
  { id: 14, game: 1, start: "10:19", duration: "0:21", shots: 14, winner: "us", endedBy: "winner", tag: "Middle coverage", confidence: 0.91, needsReview: false,
    sequence: seq(14, ["serve", "return", "drop", "dink", "dink", "dink", "dink", "drive", "volley", "volley", "dink", "dink", "dink", "volley"], [0.98, 0.95, 0.84, 0.9, 0.9, 0.86, 0.88, 0.83, 0.8, 0.79, 0.88, 0.9, 0.87, 0.85], 619) },
  { id: 13, game: 1, start: "09:30", duration: "0:07", shots: 4, winner: "us", endedBy: "error", tag: "Return depth", confidence: 0.92, needsReview: false,
    sequence: seq(13, ["serve", "return", "drive", "volley"], [0.98, 0.94, 0.88, 0.86], 570) },
  { id: 12, game: 1, start: "08:51", duration: "0:16", shots: 10, winner: "them", endedBy: "winner", tag: "Speed-up", confidence: 0.85, needsReview: false,
    sequence: seq(12, ["serve", "return", "drop", "dink", "dink", "dink", "drive", "volley", "volley", "volley"], [0.98, 0.93, 0.8, 0.88, 0.87, 0.85, 0.83, 0.81, 0.8, 0.78], 531) },
  { id: 11, game: 1, start: "08:02", duration: "0:11", shots: 7, winner: "them", endedBy: "unknown", tag: "Wide dink right", confidence: 0.71, needsReview: true,
    sequence: seq(11, ["serve", "return", "drop", "dink", "dink", "unknown", "reset"], [0.97, 0.9, 0.72, 0.8, 0.77, 0, 0.61], 482) },
];

export type Insight = {
  id: string;
  claim: string;
  metric: string;
  sample: { matches: number; rallies: number; events: number };
  clips: number[];
  confidence: "high" | "medium" | "low";
  caveats: string;
  coachNote?: string;
  versions: string;
};

export const insights: Insight[] = [
  {
    id: "ins-kitchen",
    claim: "Rallies where both players reached the kitchen line by the fifth shot were won more often (68%) than rallies with one player back (41%).",
    metric: "Kitchen established = both tracked players within 0.6 m of the NVZ line for ≥ 2 consecutive shots before shot 6.",
    sample: { matches: 1, rallies: 74, events: 590 },
    clips: [18, 16, 14],
    confidence: "high",
    caveats: "Single match, single camera. Association only — does not show the formation caused the outcome.",
    versions: "metrics-0.2.0 · bytetrack-tuned-0.2",
  },
  {
    id: "ins-wide-dink",
    claim: "Across 18 reviewed rallies, the team was forced backward more often after wide dink exchanges to the right.",
    metric: "Forced backward = a tracked player's court y decreases by > 1.5 m within two shots of a dink landing outside the right sideline third.",
    sample: { matches: 2, rallies: 18, events: 97 },
    clips: [11, 15, 17],
    confidence: "low",
    caveats: "Small sample; one match used a different camera. Treat as a review hypothesis, not a proven weakness.",
    coachNote: "Check footwork on the right-side crossover in Thursday's session.",
    versions: "metrics-0.2.0 · shot-classifier-0.3.1",
  },
  {
    id: "ins-drop",
    claim: "Third-shot drops classified with confidence ≥ 0.8 landed in the kitchen 71% of the time; below 0.8 the rate falls to 46%.",
    metric: "Landing estimate from ball track; drops below 0.8 confidence shown separately rather than merged.",
    sample: { matches: 1, rallies: 31, events: 31 },
    clips: [17, 18, 14],
    confidence: "medium",
    caveats: "Landing points are estimates where the ball was visible; 6 drops had no usable ball track and are excluded.",
    versions: "shot-classifier-0.3.1 · ball-candidates-0.1.4",
  },
];

export const matchLibrary = [
  { id: "denver", date: "18 Oct 2026", event: "PPA Denver Open", title: "Jensen / Rivera vs Chen / Park", score: "2–1", result: "Won", status: "completed", rallies: 74, review: 3 },
  { id: "austin", date: "10 Oct 2026", event: "Austin Showcase", title: "Jensen / Rivera vs Santos / Wells", score: "1–2", result: "Lost", status: "completed", rallies: 81, review: 0 },
  { id: "mesa", date: "29 Sep 2026", event: "Mesa Championship", title: "Jensen / Rivera vs Hsu / Carter", score: "2–0", result: "Won", status: "partial", rallies: 52, review: 11 },
  { id: "portland", date: "21 Sep 2026", event: "Portland Open", title: "Jensen / Rivera vs Brooks / King", score: "—", result: "", status: "processing", rallies: 0, review: 0 },
  { id: "chennai", date: "14 Sep 2026", event: "Chennai Club Series", title: "Lee / Rao vs Iyer / Das", score: "—", result: "", status: "failed", rallies: 0, review: 0 },
] as const;

export const AIX_DIMENSIONS = [
  { key: "competitive", label: "Competitive performance", video: false },
  { key: "technical", label: "Technical ability", video: true },
  { key: "tactical", label: "Tactical intelligence", video: true },
  { key: "physical", label: "Physical profile", video: false },
  { key: "velocity", label: "Improvement velocity", video: true },
  { key: "resilience", label: "Competitive resilience", video: true },
  { key: "availability", label: "Injury / availability risk", video: false },
  { key: "window", label: "Age & development window", video: false },
  { key: "international", label: "International potential", video: false },
  { key: "commercial", label: "Commercial potential", video: false },
] as const;

export const roster = [
  { id: "AJ", name: "Alex Jensen", tier: "Tier 2 · Development", matches: 31, winRate: 64, aix: [7, 7.5, 8, 6.5, 8.5, 7, 6, 7.5, 6, 6.5], trend: [52, 55, 54, 58, 61, 60, 64] },
  { id: "MR", name: "Maya Rivera", tier: "Tier 2 · Development", matches: 28, winRate: 61, aix: [6.5, 8, 7, 7, 7.5, 8, 7, 8, 6.5, 7], trend: [50, 53, 57, 56, 58, 60, 61] },
  { id: "JL", name: "Jordan Lee", tier: "Tier 1 · Emerging", matches: 12, winRate: 57, aix: [5.5, 6.5, 6, 7.5, 9, 6, 8, 9, 5, 5.5], trend: [41, 44, 49, 50, 53, 55, 57] },
  { id: "PR", name: "Priya Rao", tier: "Tier 0 · Prospect", matches: 4, winRate: 50, aix: [5, 6, 5.5, 7, 0, 5, 8, 9, 0, 4.5], trend: [50, 50] },
];

export const opponents = [
  { id: "CP", name: "Chen / Park", matches: 2, record: "1–1", rallies: 151, tendency: "Lob off the third shot when pushed deep", conf: "medium" as const },
  { id: "SW", name: "Santos / Wells", matches: 1, record: "0–1", rallies: 81, tendency: "Speed-up from the left on balls above the net", conf: "low" as const },
  { id: "HC", name: "Hsu / Carter", matches: 1, record: "1–0", rallies: 52, tendency: null, conf: "insufficient" as const },
];
