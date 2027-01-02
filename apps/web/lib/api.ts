// Client for the match intelligence API (apps/api). Types mirror pbapi/serializers.py.

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
const LEGACY_TOKEN_KEY = "pbiq.token";
const WORKSPACE_KEY = "pbiq.workspace";

export const SHOT_CLASSES = ["serve", "return", "dink", "drive", "drop", "volley", "lob", "overhead", "reset", "unknown"] as const;
export type ShotClass = (typeof SHOT_CLASSES)[number];
export type Team = "us" | "them";
export type Provenance = "model_candidate" | "human_label" | "coach_verified" | "coach_corrected";
export type MatchStatus = "draft" | "uploaded" | "queued" | "processing" | "completed" | "partial" | "failed";

export type User = { id: string; email: string; name: string };
export type Workspace = { id: string; name: string; owner_id: string; retention_days: number | null; training_opt_in: boolean; role: "owner" | "coach" | "analyst" | "viewer" | null };
export type Member = { user_id: string; name: string; email: string; role: string; since: string };
export type RosterPlayer = { id: string; name: string; handedness: "R" | "L" | null; is_own: boolean; tier: number | null; notes: string | null; initials: string; matches: number };
export type MatchPlayer = { id: string; player_id: string | null; name: string; position: number; initials: string; in_view: boolean };
export type Stage = { status: "done" | "skipped" | "failed" | "waiting"; detail: string; warnings: string[] };
export type Run = {
  id: string; status: string; stage: string | null; progress: number; retrying: boolean; attempts: number | null; error: string | null;
  pipeline_version: string; model_versions: Record<string, string>; compute_seconds: number; gpu_seconds: number;
  created_at: string; started_at: string | null; finished_at: string | null; stages?: Record<string, Stage>;
  manifest?: { stages?: Record<string, Stage & { seconds?: number; model_version?: string | null }>; input?: Record<string, unknown>; [k: string]: unknown };
  config_hash?: string; input_sha256?: string;
};
export type Asset = { id: string; filename: string; size_bytes: number | null; sha256: string | null; duration_ms: number | null; fps: number | null; width: number | null; height: number | null; codec: string | null; status: string; warnings: string[]; /** read from the owner's own folder; deleting the match leaves the file there */ in_place: boolean };
export type Match = {
  id: string; workspace_id: string; event: string | null; date: string | null; format: string; camera_profile: string; court: string | null;
  view: "full" | "one_side"; camera_moved: boolean | null; camera_still: boolean; camera_unsteady: boolean;
  score: { us: number; them: number }[]; result: { us: number; them: number } | null;
  players: { us: MatchPlayer[]; them: MatchPlayer[] }; title: { us: string; them: string };
  /** the part of the video that is this match (null = all of it), and the longer match this is one part of */
  clip: { start_ms: number; end_ms: number | null } | null; group: { id: string; name: string; position: number } | null;
  status: MatchStatus; status_detail: string | null; is_sample: boolean; suppressed_metrics: string[];
  counts?: { rallies: number; shots: number; needs_review: number }; run?: Run | null; asset?: Asset | null;
  calibration?: { quality: string; source: string; mean_m: number | null; n_points: number } | null; tracks?: { total: number; assigned: number };
};
/** One match filmed in several parts. `player_id` is null for someone known only by what they wear. */
export type MatchGroup = {
  id: string; workspace_id: string; name: string; note: string;
  parts: (Match & { duration_ms: number | null; filename: string | null; calibration_quality: string | null })[];
  totals: { parts: number; ready: number; failed: number; duration_ms: number; rallies: number; shots: number; needs_review: number; without_winner: number; outdated: number };
  players: { player_id: string | null; name: string; initials: string; parts: number[]; rallies: number; won: number; decided: number; win_rate: number | null;
    shots: number; shots_located: number; shot_mix: { cls: ShotClass; count: number; share: number | null }[]; zones: Record<ZoneKey, number> | null }[];
};
export type ShotEvent = {
  id: string; rally_id: string | null; timestamp_ms: number; hitter_id: string | null; actor_player_id: string | null; actor_track_id: string | null;
  shot_class: ShotClass; confidence: number; provenance: Provenance; model_version: string | null; annotation_status: string;
  original: { shot_class?: ShotClass; timestamp_ms?: number } | null;
};
export type Rally = {
  id: string; number: number; start_ms: number; end_ms: number; duration_ms: number; game: number | null; winner: Team | null; winner_guessed: boolean;
  ended_by: "winner" | "error" | "unknown"; tags: string[]; bookmarked: boolean; confidence: number; provenance: Provenance;
  annotation_status: string; needs_review: boolean; original: { start_ms: number; end_ms: number } | null; events: ShotEvent[];
};
export type Rate = { value: number | null; successes: number; n: number; insufficient: boolean; interval: [number, number] | null };
export type H2HRow = { id: string; label: string; us: number | null; them: number | null; unit: string; better: "high" | "low" | "none"; n_us: number; n_them: number; insufficient: boolean };
export type ZoneKey = "kitchenL" | "kitchenR" | "transitionL" | "transitionR" | "baselineL" | "baselineR";
export type ZoneBlock = { shares: Record<ZoneKey, number>; counts: Record<ZoneKey, number>; n_contacts: number; n_rallies: number; insufficient: boolean };
export type Distribution = { total: number; unknown: number; unknown_share: number | null; verified: number; rows: { cls: ShotClass; count: number; share: number | null; avg_confidence: number | null; verified: number }[] };
export type Occupancy = { cell_m: number; x_range: [number, number]; y_range: [number, number]; cols: number; rows: number; scope: string;
  players: Record<string, { samples: number; insufficient: boolean; grid: number[][]; kitchen_share: number | null; baseline_share: number | null }> };
export type MetricValues = {
  metric_version: string;
  sample: Record<string, number>;
  quality: { calibration: string; camera_moved?: boolean; track_coverage: number | null; players_tracked: number; needs_review: number };
  match_flow: { rally_count: number; won: number; lost: number; unknown_winner: number; final_margin: number; longest_run: number; lead_changes: number; insufficient: boolean;
    flow: { rally_id: string; number: number; game: number | null; winner: Team | null; margin: number; start_ms: number }[];
    duration_ms: { mean: number; median: number; max: number; total: number } | null; shots_per_rally: { mean: number; median: number; max: number } | null };
  teams: Record<Team, Record<string, Rate & { value: number | null }>>;
  head_to_head: H2HRow[];
  shot_distribution: { all: Distribution; us: Distribution; them: Distribution };
  contact_zones: Record<Team, { all: ZoneBlock; won: ZoneBlock; lost: ZoneBlock }>;
  occupancy: Occupancy;
  partner_spacing: Record<Team, { mean_m: number | null; n: number; insufficient: boolean }>;
  win_rate_by_length: { short: Rate; long: Rate };
  players: { id: string; name: string; team: Team; shots: number; shot_counts: Record<string, number>; tracked: boolean }[];
};
export type Metrics = { snapshot_id: string; metric_version: string; computed_at: string; comparable: boolean; suppressed: string[]; values: MetricValues };
export type Insight = {
  id: string; key: string; statement: string; metric_id: string; metric_definition: string; sample: { matches: number; rallies: number; events: number };
  evidence: { rally_ids: string[]; rally_numbers: number[] }; confidence: "high" | "medium" | "low"; caveats: string; coach_note: string | null;
  generation_version: string; status: "active" | "rejected" | "stale"; feedback: { rating: "useful" | "not_useful"; comment: string | null } | null;
};
export type GlossaryMetric = { id: string; name: string; family: string; definition: string; formula: string; requires: string[]; caveats: string; min_sample: number };
export type Glossary = { version: string; constants: Record<string, number>; metrics: GlossaryMetric[] };
export type Track = { id: string; label: string; match_player_id: string | null; start_ms: number; end_ms: number; n_points: number; mean_confidence: number; coverage: number; model_version: string;
  /** "person": a coach named it (never changed automatically); "auto": named from the coach's names */
  assigned_by: "person" | "auto" | null; assign_confidence: number | null; assign_reason: string | null; needs_check: boolean };
export type Positions = { calibrated: boolean; image: { width: number; height: number } | null; ball: number[][];
  tracks: { track_id: string; label: string; match_player_id: string | null; points: number[][]; court: number[][] | null }[] };
export type Calibration = { id: string; source: string; landmarks: Record<string, [number, number]>; image_width: number; image_height: number;
  frame_ms: number | null; n_points: number; mean_px: number | null; max_px: number | null; mean_m: number | null; quality: string; created_at: string; lines: number[][][] | null };
/** A court the last run found from its painted lines. Nothing uses it until a person saves it. */
export type CourtSuggestion = Pick<Calibration, "landmarks" | "image_width" | "image_height"> & { frame_ms: number; lines: number[][][]; agree: number; frames: number };
export type Landmark = { name: string; label: string; court_xy_m: [number, number] };
export type Correction = { id: string; object_type: string; object_id: string; field: string; original_value: string | null; corrected_value: string | null; reason: string | null; user_name: string | null; review_status: string; created_at: string };
export type AuditRow = { id: string; action: string; object_type: string | null; object_id: string | null; detail: Record<string, unknown>; match_id: string | null; actor: string; created_at: string };
export type Report = {
  generated_at: string; generated_by: string; workspace: string; match: Match; notice: string;
  lineage: { pipeline_version: string; model_versions: Record<string, string>; metric_version: string; schema_version: string; config_hash: string | null; run_id: string | null; input_sha256: string | null; processed_at: string | null };
  metrics: Metrics; insights: Insight[]; glossary: GlossaryMetric[];
  rallies: { id: string; number: number; start_ms: number; end_ms: number; duration_ms: number; game: number | null; winner: Team | null; winner_guessed: boolean; ended_by: string; tags: string[]; bookmarked: boolean; provenance: string; needs_review: boolean; shots: number }[];
};
export type Profile = {
  player: RosterPlayer; kind: "singles" | "doubles"; kinds: Record<"singles" | "doubles", number>; included_matches: number; insufficient: boolean; note: string; metric_version: string;
  totals: { rallies_won: number; rallies_decided: number; rally_win_rate: number | null; shots: number; shots_located: number };
  shot_mix: { cls: ShotClass; count: number; share: number | null }[]; zones: Record<ZoneKey, number> | null;
  trend: { date: string | null; match_id: string; win_rate: number | null }[];
  matches: { match: Match; team: Team; flags: string[]; included: boolean; rallies_won?: number; rallies_decided?: number; shots?: number }[];
};
export type Opponent = {
  key: string; names: string[]; title: string; initials: string; matches: number; usable_matches: number; record: { won: number; lost: number }; rallies: number;
  insufficient: boolean; min_matches: number; caveat: string; match_ids: string[];
  tendencies: { metric_id: string; label: string; value: number | null; count: number; n: number; range: [number, number]; matches: number }[];
};
export type QueueItem = { kind: "shot" | "rally"; id: string; match_id: string; match: string | null; date: string | null; timestamp_ms: number; confidence: number; shot_class?: ShotClass; why: string };

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

const store = {
  get(key: string): string | null { try { return window.localStorage.getItem(key); } catch { return null; } },
  set(key: string, value: string | null) { try { value === null ? window.localStorage.removeItem(key) : window.localStorage.setItem(key, value); } catch { /* private mode */ } },
};
export const getWorkspaceId = () => store.get(WORKSPACE_KEY);
export const setWorkspaceId = (id: string | null) => store.set(WORKSPACE_KEY, id);
/** Earlier versions kept the session token in localStorage; the session now lives in an HttpOnly cookie. */
export const forgetLegacyToken = () => store.set(LEGACY_TOKEN_KEY, null);

async function request<T>(method: string, path: string, body?: unknown, raw = false): Promise<T> {
  const headers: Record<string, string> = {};
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let response: Response;
  try {
    // The session is an HttpOnly cookie set by the API; "include" sends it to the API origin.
    response = await fetch(`${API_URL}/api/v1${path}`, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), cache: "no-store", credentials: "include" });
  } catch {
    throw new ApiError(0, `Cannot reach the API at ${API_URL}. Is it running?`);
  }
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try { const data = await response.json(); if (typeof data?.detail === "string") message = data.detail; } catch { /* not JSON */ }
    if (response.status === 401 && !path.startsWith("/auth/")) window.dispatchEvent(new Event("pbiq:signed-out"));
    throw new ApiError(response.status, message);
  }
  if (raw) return response as unknown as T;
  return (response.status === 204 ? undefined : await response.json()) as T;
}

export const api = {
  get: <T>(path: string) => request<T>("GET", path),
  post: <T>(path: string, body?: unknown) => request<T>("POST", path, body),
  patch: <T>(path: string, body?: unknown) => request<T>("PATCH", path, body),
  put: <T>(path: string, body?: unknown) => request<T>("PUT", path, body),
  del: <T>(path: string, body?: unknown) => request<T>("DELETE", path, body),

  /** Download a CSV export through the signed-in session and hand it to the browser as a file. */
  async download(path: string, fallbackName: string) {
    const response = await request<Response>("GET", path, undefined, true);
    const name = /filename="([^"]+)"/.exec(response.headers.get("Content-Disposition") ?? "")?.[1] ?? fallbackName;
    const url = URL.createObjectURL(await response.blob());
    const a = Object.assign(document.createElement("a"), { href: url, download: name });
    document.body.append(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },

  /** Upload a video to the target the API handed out (a presigned URL in production), reporting progress. */
  upload(target: { method: string; url: string; headers: Record<string, string> }, file: File, onProgress: (fraction: number) => void): Promise<void> {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open(target.method, target.url);
      Object.entries(target.headers).forEach(([k, v]) => xhr.setRequestHeader(k, v));
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
      xhr.onload = () => (xhr.status >= 200 && xhr.status < 300 ? resolve() : reject(new ApiError(xhr.status, `Upload failed (${xhr.status})`)));
      xhr.onerror = () => reject(new ApiError(0, "The upload was interrupted. Check the connection and try again."));
      xhr.send(file);
    });
  },
};
