// Sample numbers for the public landing page only, labelled there as sample data.
// The dashboard never reads this file: everything it shows comes from the API.

export type ShotClass = "serve" | "return" | "dink" | "drive" | "drop" | "volley" | "lob" | "overhead" | "reset" | "unknown";
export const SHOT_CLASSES: ShotClass[] = ["serve", "return", "dink", "drive", "drop", "volley", "lob", "overhead", "reset", "unknown"];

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

// NBA-style zone map: share of our contacts by court zone, split by rally outcome.
export const zones = {
  won: { kitchenL: 31, kitchenR: 27, transitionL: 12, transitionR: 14, baselineL: 7, baselineR: 9 },
  lost: { kitchenL: 18, kitchenR: 16, transitionL: 21, transitionR: 19, baselineL: 12, baselineR: 14 },
  n: { won: 41, lost: 33 },
};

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
