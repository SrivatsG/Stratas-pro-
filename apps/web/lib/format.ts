// Small display helpers shared by the dashboard pages.

/** 83500 -> "1:23"; with tenths -> "1:23.5". */
export function clock(ms: number, tenths = false): string {
  const total = Math.max(0, ms) / 1000;
  const m = Math.floor(total / 60);
  const s = total - m * 60;
  return tenths ? `${m}:${s.toFixed(1).padStart(4, "0")}` : `${m}:${String(Math.floor(s)).padStart(2, "0")}`;
}

/** Rally tags from the sound detector are sentences; the rally table shows a short form (full text on hover). */
export function shortTag(tag: string): string {
  if (tag.startsWith("check: maybe two points")) return "2 points?";
  if (tag.startsWith("cut off")) return "cut off";
  return tag.length > 14 ? `${tag.slice(0, 13)}…` : tag;
}

export function shortDate(iso: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso.length === 10 ? `${iso}T00:00:00` : iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
}

export function dateTime(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

export function fileSize(bytes: number | null): string {
  if (!bytes) return "—";
  const units = ["B", "KB", "MB", "GB"];
  let v = bytes, i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(v >= 10 || i === 0 ? 0 : 1)} ${units[i]}`;
}

export const FORMAT_LABEL: Record<string, string> = { doubles: "Doubles", mixed_doubles: "Mixed doubles", singles: "Singles" };
export const CAMERA_LABEL: Record<string, string> = { fixed_elevated: "Fixed elevated camera", fixed_baseline: "Fixed baseline camera", broadcast: "Broadcast", other: "Other camera" };
export const STATUS_LABEL: Record<string, { label: string; cls: string }> = {
  draft: { label: "No video yet", cls: "dim" },
  uploaded: { label: "Uploaded", cls: "" },
  queued: { label: "Queued", cls: "" },
  processing: { label: "Processing", cls: "" },
  completed: { label: "Completed", cls: "lime" },
  partial: { label: "Partial · review", cls: "ivory" },
  failed: { label: "Failed · retry", cls: "fail" },
};
export const STAGE_LABEL: Record<string, string> = {
  ingest: "File check", quality: "Footage quality", calibration: "Court calibration", players: "Player tracking",
  ball: "Ball tracking", rallies: "Rally detection", shots: "Shot detection", analytics: "Metrics",
};
