"""Player tracking: ByteTrack over the detector's boxes, then fragment stitching.

Nothing is trained here. "Training" is a parameter sweep on the train + val clips; the best
setting is written to tracker.json, which plays the role of the checkpoint.

Tracker    ByteTrack (Roboflow `trackers`, Apache-2.0). A track whose box jumps has moved on to
           someone else and is cut there. Fragments are then stitched: a track that starts shortly
           after another one ended nearby continues that identity, unless the two are dressed
           differently. (Swaps without a jump are cut later, in `pbapi.identity`, once the players'
           own clothing is known.)
           At most `max_players` tracks (4 for doubles) are kept at any moment. Where more overlap,
           the lesser track loses those frames only, never its whole length, and people standing
           still beside the court give way first. Over a whole match a player's identity breaks into
           several tracks (long pauses, leaving the frame); all of them are kept, one after another,
           and a person joins them by naming the player in the dashboard.
Court      With a court calibration, detections whose feet fall outside the court plus a margin
           are dropped before tracking. Without it, people who stay in view all session
           (spectators, a coach on the bench) outlast the players' fragmented tracks and are
           kept instead of them.
Metrics    id_switches_per_10_rallies, track_coverage (share of labelled player boxes that a
           track covers at IoU >= 0.5) and IDF1. Scored on frames that have labels.
Detector   `detector.checkpoint` is a player_detection checkpoint, "pretrained" for the COCO
           baseline, or "labels" to feed the tracker the ground-truth boxes (tracker-only bound).
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .. import court, imaging, metrics
from ..datasets import TrackClip, list_frames, load_split
from ..runlog import section, write_json
from . import RunContext, player_identity

Box = tuple[float, float, float, float]
Detections = list[list[tuple[Box, float]]]           # per frame: [(box, score)]
Tracks = dict[int, list[tuple[int, Box]]]            # track id -> [(frame, box)], frames ascending
Looks = dict[int, list[tuple[Box, np.ndarray]]]      # frame -> [(box, clothing description)] for some frames

TRACKER_DEFAULTS = {
    "min_score": 0.1,                    # detections below this never reach the tracker
    "duplicate_iou": 0.6,                # two boxes overlapping this much are one person: the surer one is kept; 0 disables
    "lost_track_buffer_s": 1.0,          # how long a lost track waits for its player to reappear
    "track_activation_threshold": 0.5,   # detection confidence needed to start a track
    "high_conf_det_threshold": 0.5,      # split between first- and second-stage association
    "minimum_iou_threshold": 0.1,
    "minimum_consecutive_frames": 2,
    "stitch_max_gap_s": 2.0,             # 0 disables stitching
    "stitch_max_dist": 1.5,              # in box heights, between the end of one fragment and the start of the next
    "jump_box_heights": 0.35,            # a box that moves further than this (plus running speed) between frames is someone else; 0 disables
    "look_change": 0.42,                 # fragments whose clothing differs by more than this (0..1) are never stitched; 0 disables
    "max_players": 4,                    # at most N tracks at any moment, longest first; null keeps all
    "court_margin_side_m": 1.5,          # with a calibration: how far outside the sidelines a player may stand
    "court_margin_end_m": 3.5,           # ... and behind the baselines (deep returns and serves)
}
DETECTOR_DEFAULTS = {"checkpoint": None, "batch_size": 4}
EVAL_DEFAULTS = {"iou": 0.5}
SWEEP_DEFAULTS = {
    "lost_track_buffer_s": [0.5, 1.0, 2.0],
    "track_activation_threshold": [0.4, 0.6],
    "minimum_iou_threshold": [0.1, 0.3],
    "stitch_max_gap_s": [0.0, 2.0],
}


# ---------- tracking ----------

def run_bytetrack(detections: Detections, fps: float, params: dict) -> Tracks:
    import supervision as sv
    from trackers import ByteTrackTracker

    tracker = ByteTrackTracker(
        lost_track_buffer=max(0, int(round(params["lost_track_buffer_s"] * 30))),  # the library counts in 30 fps frames
        frame_rate=float(fps),
        track_activation_threshold=float(params["track_activation_threshold"]),
        minimum_consecutive_frames=int(params["minimum_consecutive_frames"]),
        minimum_iou_threshold=float(params["minimum_iou_threshold"]),
        high_conf_det_threshold=float(params["high_conf_det_threshold"]),
    )
    tracks: Tracks = defaultdict(list)
    pending: dict[int, list[Box]] = defaultdict(list)  # boxes the tracker has seen but not yet given an identity
    for frame, rows in enumerate(detections):
        rows = [r for r in rows if r[1] >= params["min_score"]]
        if rows:
            det = sv.Detections(xyxy=np.array([r[0] for r in rows], dtype=np.float32),
                                confidence=np.array([r[1] for r in rows], dtype=np.float32),
                                class_id=np.zeros(len(rows), dtype=int))
        else:
            det = sv.Detections.empty()
        out = tracker.update(det)
        if out.tracker_id is None:
            continue
        for box, tid in zip(out.xyxy, out.tracker_id):
            b = tuple(float(v) for v in box)
            if int(tid) >= 0:
                tracks[int(tid)].append((frame, b))
            else:
                pending[frame].append(b)
    # A new track only gets its id after a few frames; give those first frames back to it.
    lookback = max(1, int(params["minimum_consecutive_frames"]))
    for tid in sorted(tracks, key=lambda t: tracks[t][0][0]):
        frame, box = tracks[tid][0]
        for f in range(frame - 1, max(-1, frame - 1 - lookback), -1):
            candidates = pending.get(f, [])
            if not candidates:
                break
            best = max(candidates, key=lambda c: metrics.iou(c, box))
            if metrics.iou(best, box) < 0.3:
                break
            candidates.remove(best)
            tracks[tid].insert(0, (f, best))
            box = best
    return dict(tracks)


RUN_HEIGHTS_PER_S = 4.0      # a sprinting player covers about this many of their own box heights per second


def _cut(tracks: Tracks, cuts: dict[int, list[int]]) -> Tracks:
    """Split tracks at row indices (each cut starts a new track). The first piece keeps the track's id."""
    out: Tracks = {}
    fresh = max(tracks, default=0) + 1
    for tid, rows in tracks.items():
        edges = [0, *sorted(cuts.get(tid, [])), len(rows)]
        for k, (a, b) in enumerate(zip(edges, edges[1:])):
            if b <= a:
                continue
            if k == 0:
                out[tid] = rows[a:b]
            else:
                out[fresh] = rows[a:b]
                fresh += 1
    return out


def split_jumps(tracks: Tracks, fps: float, limit: float) -> Tracks:
    """Cut a track where its box moves further than a person can run: the tracker swapped to someone else.

    The top of the box is used for the vertical move, since the net and other players often hide the feet."""
    if limit <= 0:
        return tracks
    cuts: dict[int, list[int]] = defaultdict(list)
    for tid, rows in tracks.items():
        for i in range(1, len(rows)):
            (f0, a), (f1, b) = rows[i - 1], rows[i]
            h = max(1.0, min(a[3] - a[1], b[3] - b[1]))
            allowed = (limit + RUN_HEIGHTS_PER_S * (f1 - f0) / fps) * h
            if abs((a[0] + a[2]) - (b[0] + b[2])) / 2 > allowed or abs(a[1] - b[1]) > allowed:
                cuts[tid].append(i)
    return _cut(tracks, cuts)


def track_looks(rows: list[tuple[int, Box]], looks: Looks) -> list[tuple[int, np.ndarray]]:
    """(row index, clothing description) for the rows of a track that were described."""
    out = []
    for i, (frame, box) in enumerate(rows):
        best = max(looks.get(frame, []), key=lambda d: metrics.iou(d[0], box), default=None)
        if best is not None and metrics.iou(best[0], box) >= 0.8:
            out.append((i, best[1]))
    return out


def stitch_tracks(tracks: Tracks, fps: float, max_gap_s: float, max_dist: float, looks: Looks | None = None,
                  look_change: float = 0.0) -> Tracks:
    """Join fragments: a track that starts within `max_gap_s` after another ended, no further than
    `max_dist` box heights away, continues that identity. Joined tracks never overlap in time.
    With `looks`, two fragments whose clothing differs by more than `look_change` are never joined."""
    if max_gap_s <= 0 or len(tracks) < 2:
        return {k: list(v) for k, v in tracks.items()}
    max_gap = max_gap_s * fps

    def centre(b: Box) -> np.ndarray:
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

    def look(rows: list[tuple[int, Box]], last: bool) -> np.ndarray | None:
        seen = [v for _, v in track_looks(rows[-150:] if last else rows[:150], looks)] if looks else []
        return np.mean(seen, axis=0) if seen else None

    merged: dict[int, list[tuple[int, Box]]] = {}
    for tid in sorted(tracks, key=lambda t: (tracks[t][0][0], t)):
        rows = tracks[tid]
        start_frame, first_box = rows[0]
        best, best_d = None, float("inf")
        for mid, mrows in merged.items():
            end_frame, last_box = mrows[-1]
            gap = start_frame - end_frame
            if gap <= 0 or gap > max_gap:
                continue
            height = ((last_box[3] - last_box[1]) + (first_box[3] - first_box[1])) / 2
            d = float(np.linalg.norm(centre(first_box) - centre(last_box))) / max(height, 1e-6)
            if d <= max_dist and d < best_d:
                if looks and look_change > 0:
                    before, after = look(mrows, True), look(rows, False)
                    if before is not None and after is not None and player_identity.distance(before, after) > look_change:
                        continue
                best, best_d = mid, d
        if best is None:
            merged[tid] = list(rows)
        else:
            merged[best].extend(rows)
    return merged


def bystanders(tracks: Tracks, homography: np.ndarray, fps: float, outside_m: float = 0.25, still_m: float = 0.8,
               min_s: float = 2.0) -> set[int]:
    """Tracks of someone (or something, such as a net post) that stays put just outside a sideline."""
    out = set()
    for tid, rows in tracks.items():
        if len(rows) < min_s * fps:
            continue
        feet = np.array([[(b[0] + b[2]) / 2, b[3]] for _, b in rows], dtype=np.float64)
        xy = court.image_to_court(homography, feet)
        x, y = xy[:, 0], xy[:, 1]
        spread = max(np.ptp(np.percentile(x, [10, 90])), np.ptp(np.percentile(y, [10, 90])))
        if abs(float(np.median(x))) > court.COURT_WIDTH_M / 2 + outside_m and spread < still_m:
            out.add(tid)
    return out


def keep_longest(tracks: Tracks, n: int | None, last: set[int] | None = None, min_rows: int = 3) -> Tracks:
    """At most `n` tracks in any frame, longest first; tracks in `last` only fill places nobody else wants.

    A track that meets `n` longer ones loses the frames where they overlap and keeps the rest: one
    crowded frame must not erase a player. What is left of a track under `min_rows` frames is dropped."""
    if not n or len(tracks) <= n:
        return tracks
    last = last or set()
    active: dict[int, int] = defaultdict(int)   # frame -> tracks kept that cover it
    keep: Tracks = {}
    for tid in sorted(tracks, key=lambda t: (t in last, -len(tracks[t]), t)):
        rows = [r for r in tracks[tid] if active[r[0]] < n]
        if len(rows) < len(tracks[tid]) and len(rows) < min_rows:
            continue
        keep[tid] = rows
        for f in {f for f, _ in rows}:
            active[f] += 1
    return {t: keep[t] for t in sorted(keep)}


def on_court(boxes: np.ndarray, homography: np.ndarray, side_m: float, end_m: float) -> np.ndarray:
    """Which boxes (N, 4 image pixels) stand on the court plus margins, judged by the bottom centre.

    `homography` maps court metres to image pixels. Image points on the far side of the horizon
    map behind the camera; they are never on court.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if not len(boxes):
        return np.zeros(0, dtype=bool)
    inv = np.linalg.inv(np.asarray(homography, dtype=np.float64))
    feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3], np.ones(len(boxes))], axis=1)
    hom = feet @ inv.T
    centre = np.asarray(homography, dtype=np.float64) @ np.array([0.0, court.NET_Y_M, 1.0])
    ref = (inv @ centre)[2]                      # sign of w for a point that is certainly on the ground
    w = hom[:, 2]
    ok = (np.sign(w) == np.sign(ref)) & (np.abs(w) > 1e-12)
    xy = np.full((len(boxes), 2), np.nan)
    xy[ok] = hom[ok, :2] / w[ok, None]
    half = court.COURT_WIDTH_M / 2 + side_m
    with np.errstate(invalid="ignore"):
        inside = (np.abs(xy[:, 0]) <= half) & (xy[:, 1] >= -end_m) & (xy[:, 1] <= court.COURT_LENGTH_M + end_m)
    return ok & inside


def court_filter(detections: Detections, homography: np.ndarray, params: dict) -> tuple[Detections, int]:
    """Drop detections standing off court. Returns the kept detections and how many were dropped."""
    kept: Detections = []
    dropped = 0
    for rows in detections:
        if not rows:
            kept.append([])
            continue
        mask = on_court(np.array([b for b, _ in rows]), homography, params["court_margin_side_m"], params["court_margin_end_m"])
        kept.append([r for r, m in zip(rows, mask) if m])
        dropped += int((~mask).sum())
    return kept, dropped


def drop_duplicates(detections: Detections, iou: float) -> Detections:
    """One box per person. The detector has no such step of its own, and a second box on one player would
    start a second track and take one of the places meant for the others."""
    if iou <= 0:
        return detections
    out: Detections = []
    for rows in detections:
        kept: list[tuple[Box, float]] = []
        for box, score in sorted(rows, key=lambda r: -r[1]):
            if all(metrics.iou(box, other) < iou for other, _ in kept):
                kept.append((box, score))
        out.append(kept)
    return out


def track_clip(detections: Detections, fps: float, params: dict, homography: np.ndarray | None = None,
               looks: Looks | None = None) -> Tracks:
    """Detections -> player tracks. `looks` (clothing on some frames) lets it notice a change of person."""
    if homography is not None:
        detections, _ = court_filter(detections, homography, params)
    params = {**TRACKER_DEFAULTS, **params}
    looks = looks or {}
    detections = drop_duplicates(detections, params["duplicate_iou"])
    tracks = run_bytetrack(detections, fps, params)
    tracks = split_jumps(tracks, fps, params["jump_box_heights"])
    tracks = stitch_tracks(tracks, fps, params["stitch_max_gap_s"], params["stitch_max_dist"], looks, params["look_change"])
    aside = bystanders(tracks, homography, fps) if homography is not None else set()
    return keep_longest(tracks, params["max_players"], aside)


# ---------- scoring ----------

def score_clip(clip: TrackClip, tracks: Tracks, iou_thr: float) -> dict:
    """Counts for one clip, scored on the frames that have labels."""
    gt_by_frame: dict[int, list[tuple[str, Box]]] = defaultdict(list)
    for row in clip.boxes:
        gt_by_frame[row.frame].append((row.player, tuple(row.box)))
    pred_by_frame: dict[int, list[tuple[int, Box]]] = defaultdict(list)
    for tid, rows in tracks.items():
        for frame, box in rows:
            if frame in gt_by_frame:
                pred_by_frame[frame].append((tid, box))
    players = sorted({row.player for row in clip.boxes})
    frames = sorted(gt_by_frame)
    frame_pos = {f: i for i, f in enumerate(frames)}
    matched: dict[str, list[int | None]] = {p: [None] * len(frames) for p in players}
    overlap: dict[tuple[str, int], int] = defaultdict(int)  # frames where gt player and pred track overlap
    covered = 0
    for f in frames:
        gts, preds = gt_by_frame[f], pred_by_frame.get(f, [])
        if not preds:
            continue
        ious = np.array([[metrics.iou(g[1], p[1]) for p in preds] for g in gts])
        for gi, pi in zip(*np.nonzero(ious >= iou_thr)):
            overlap[(gts[gi][0], preds[pi][0])] += 1
        rows, cols = linear_sum_assignment(-ious)
        for gi, pi in zip(rows, cols):
            if ious[gi, pi] >= iou_thr:
                matched[gts[gi][0]][frame_pos[f]] = preds[pi][0]
                covered += 1
    n_gt = len(clip.boxes)
    n_pred = sum(len(v) for v in pred_by_frame.values())
    track_ids = sorted({t for _, t in overlap})
    idtp = 0
    if track_ids:
        table = np.array([[overlap.get((p, t), 0) for t in track_ids] for p in players])
        rows, cols = linear_sum_assignment(-table)
        idtp = int(table[rows, cols].sum())
    return {"switches": metrics.id_switches(matched)["id_switches"], "covered": covered, "n_gt": n_gt, "n_pred": n_pred,
            "idtp": idtp, "rallies": clip.rallies, "n_tracks": len(tracks)}


def summarise(parts: list[dict]) -> dict:
    tot = {k: sum(p[k] for p in parts) for k in ("switches", "covered", "n_gt", "n_pred", "idtp", "rallies", "n_tracks")}
    idfp, idfn = tot["n_pred"] - tot["idtp"], tot["n_gt"] - tot["idtp"]
    denom = 2 * tot["idtp"] + idfp + idfn
    return {
        "id_switches_per_10_rallies": round(10.0 * tot["switches"] / tot["rallies"], 3) if tot["rallies"] else None,
        "track_coverage": round(tot["covered"] / tot["n_gt"], 4) if tot["n_gt"] else 0.0,
        "idf1": round(2 * tot["idtp"] / denom, 4) if denom else 0.0,
        "id_switches": tot["switches"], "rallies": tot["rallies"], "clips": len(parts),
        "labelled_boxes": tot["n_gt"], "tracks_per_clip": round(tot["n_tracks"] / len(parts), 2) if parts else 0.0,
    }


# ---------- detections ----------

def clip_detections(ctx: RunContext, clips: list[TrackClip], detector_cfg: dict) -> dict[str, Detections]:
    """Detector output for every frame of every clip (ground-truth boxes when checkpoint == 'labels')."""
    out: dict[str, Detections] = {}
    source = detector_cfg["checkpoint"]
    if not source:
        raise ValueError("set detector.checkpoint to a player_detection checkpoint, 'pretrained' (COCO baseline) "
                         "or 'labels' (ground-truth boxes), e.g. --set detector.checkpoint=runs/.../best.pt")
    if source == "labels":
        for clip in clips:
            n = len(list_frames(ctx.data_dir, clip))
            rows: Detections = [[] for _ in range(n)]
            for b in clip.boxes:
                if b.frame >= n:
                    raise ValueError(f"clip {clip.clip_id}: label on frame {b.frame} but the clip has {n} frames")
                rows[b.frame].append((tuple(b.box), 1.0))
            out[clip.clip_id] = rows
        return out
    from . import player_detection

    checkpoint = player_detection.export_pretrained(_detector_context(ctx)) if source == player_detection.PRETRAINED else Path(source)
    model, meta = player_detection.load_model(checkpoint, ctx.device)
    for clip in clips:
        frames = list_frames(ctx.data_dir, clip)
        rows = []
        bs = int(detector_cfg["batch_size"])
        for i in range(0, len(frames), bs):
            images = [imaging.read_rgb(p) for p in frames[i:i + bs]]
            rows.extend(player_detection.detect_images(model, meta["preprocessing"], images, ctx.device, batch_size=bs))
        out[clip.clip_id] = rows
    return out


def _detector_context(ctx: RunContext) -> RunContext:
    from ..runlog import load_config
    return RunContext(load_config("player_detection"), ctx.data_dir, ctx.split_file, ctx.out_dir, ctx.device)


def _check_ids(clips: list[TrackClip]) -> None:
    ids = [c.clip_id for c in clips]
    if len(ids) != len(set(ids)):
        raise ValueError("clip_id values must be unique within a dataset")


def score_params(clips: list[TrackClip], detections: dict[str, Detections], params: dict, iou_thr: float) -> dict:
    return summarise([score_clip(c, track_clip(detections[c.clip_id], c.fps, params), iou_thr) for c in clips])


# ---------- entry points ----------

def train(ctx: RunContext) -> dict:
    """Sweep tracker parameters on the train + val clips and keep the best by IDF1 (then fewest switches)."""
    cfg = ctx.cfg
    base = section(cfg, "tracker", TRACKER_DEFAULTS)
    detector_cfg = section(cfg, "detector", DETECTOR_DEFAULTS)
    eval_cfg = section(cfg, "eval", EVAL_DEFAULTS)
    sweep = cfg.get("sweep")
    sweep = SWEEP_DEFAULTS if sweep is None else sweep
    unknown = sorted(set(sweep) - set(TRACKER_DEFAULTS))
    if unknown:
        raise ValueError(f"sweep has unknown tracker parameter(s): {unknown}")
    clips = (load_split(ctx.data_dir, ctx.split_file, TrackClip, "train", "train")
             + load_split(ctx.data_dir, ctx.split_file, TrackClip, "val", "train"))
    if not clips:
        raise ValueError("no clips in the train or val split")
    _check_ids(clips)
    detections = clip_detections(ctx, clips, detector_cfg)
    keys = sorted(sweep)
    trials = []
    for values in itertools.product(*(sweep[k] for k in keys)):
        params = {**base, **dict(zip(keys, values))}
        report = score_params(clips, detections, params, eval_cfg["iou"])
        trials.append({"params": dict(zip(keys, values)), **report})
        print("  ".join(f"{k}={v}" for k, v in zip(keys, values)) or "(defaults)",
              f"-> idf1 {report['idf1']:.4f}  switches/10 {report['id_switches_per_10_rallies']}  coverage {report['track_coverage']:.4f}", flush=True)
        if ctx.logger:
            ctx.logger.log_metrics(report, step=len(trials), prefix="sweep/")
    best = max(trials, key=lambda t: (t["idf1"], -t["id_switches"], t["track_coverage"]))
    params = {**base, **best["params"]}
    metrics_best = {k: v for k, v in best.items() if k != "params"}
    out = Path(ctx.out_dir) / "tracker.json"
    write_json(out, {"component": "player_tracking", "tracker": params, "detector": detector_cfg, "eval": eval_cfg,
                     "tuned_on": "train+val", "metrics": metrics_best, "trials": trials, "lineage": ctx.lineage})
    return {"best": best["idf1"], "metrics": metrics_best, "checkpoint": str(out), "trials": len(trials), "clips": len(clips)}


def load_tracker(checkpoint: Path) -> dict:
    data = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
    if data.get("component") != "player_tracking":
        raise ValueError(f"{checkpoint} is not a tracker.json written by the player_tracking sweep")
    return data


def evaluate(ctx: RunContext, checkpoint: Path, split: str, purpose: str = "report") -> dict:
    saved = load_tracker(Path(checkpoint))
    # the detector the sweep was tuned with, unless another one is named explicitly
    detector_cfg = {**saved["detector"], **{k: v for k, v in (ctx.cfg.get("detector") or {}).items() if v is not None}}
    clips = load_split(ctx.data_dir, ctx.split_file, TrackClip, split, purpose)  # type: ignore[arg-type]
    if not clips:
        raise ValueError(f"no clips in split {split!r}")
    _check_ids(clips)
    detections = clip_detections(ctx, clips, detector_cfg)
    report = score_params(clips, detections, saved["tracker"], saved["eval"]["iou"])
    report.update({"split": split, "checkpoint": str(checkpoint), "detector": detector_cfg["checkpoint"]})
    return report
