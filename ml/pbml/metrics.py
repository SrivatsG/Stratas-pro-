"""Evaluation metrics for each pipeline component. Pure Python so they run anywhere.

Headline accuracy is never enough on its own: report per-class numbers, the unknown rate,
event timing error and confidence calibration alongside it.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Hashable, Sequence

UNKNOWN = "unknown"


def plateau_argmax(values: Sequence[float]) -> int:
    """Index of the maximum; when several neighbouring settings tie, the middle of the longest
    tied run, which is the most robust choice for a tuned threshold."""
    if not values:
        raise ValueError("no values")
    top = max(values)
    best_start, best_len, start = 0, 0, None
    for i, v in enumerate(list(values) + [None]):
        if v is not None and v >= top - 1e-9:
            start = i if start is None else start
        elif start is not None:
            if i - start > best_len:
                best_start, best_len = start, i - start
            start = None
    return best_start + (best_len - 1) // 2


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# ---------- classification (shot classes) ----------

def classification_report(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] | None = None,
                          abstain: str = UNKNOWN) -> dict:
    """Per-class precision / recall / F1 and macro-F1 over real classes.

    A prediction of `abstain` on a known example counts against that class's recall but
    never as a false positive for another class. The abstain rate is reported separately.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred differ in length")
    classes = list(labels) if labels else sorted({*y_true, *y_pred} - {abstain})
    per: dict[str, dict] = {}
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        p, r, f = _prf(tp, fp, fn)
        per[c] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                  "support": sum(1 for t in y_true if t == c)}
    scored = [c for c in classes if per[c]["support"] > 0]
    n = len(y_true)
    return {
        "per_class": per,
        "macro_f1": round(sum(per[c]["f1"] for c in scored) / len(scored), 4) if scored else 0.0,
        "accuracy": round(sum(t == p for t, p in zip(y_true, y_pred)) / n, 4) if n else 0.0,
        "unknown_rate": round(sum(p == abstain for p in y_pred) / n, 4) if n else 0.0,
        "confusion": {f"{t}->{p}": c for (t, p), c in sorted(Counter(zip(y_true, y_pred)).items())},
        "n": n,
    }


def selective_accuracy(y_true: Sequence[str], y_pred: Sequence[str], confidence: Sequence[float],
                       threshold: float) -> dict:
    """Accuracy on the predictions we would actually show above a confidence threshold."""
    kept = [(t, p) for t, p, c in zip(y_true, y_pred, confidence) if c >= threshold]
    n = len(y_true)
    return {
        "threshold": threshold,
        "coverage": round(len(kept) / n, 4) if n else 0.0,
        "accuracy": round(sum(t == p for t, p in kept) / len(kept), 4) if kept else 0.0,
    }


def expected_calibration_error(confidence: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    """How far stated confidence is from observed accuracy (0 = perfectly calibrated)."""
    if not confidence:
        return 0.0
    buckets: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for c, ok in zip(confidence, correct):
        buckets[min(int(c * bins), bins - 1)].append((c, ok))
    n = len(confidence)
    ece = 0.0
    for rows in buckets.values():
        avg_c = sum(c for c, _ in rows) / len(rows)
        acc = sum(ok for _, ok in rows) / len(rows)
        ece += len(rows) / n * abs(avg_c - acc)
    return round(ece, 4)


# ---------- temporal events (contacts, bounces, rally boundaries) ----------

def match_event_pairs(gt_ms: Sequence[float], pred_ms: Sequence[float], tol_ms: float) -> list[tuple[int, int]]:
    """One-to-one matching within a tolerance, closest pairs first. Returns (gt index, pred index) pairs."""
    pairs = sorted((abs(g - p), gi, pi) for gi, g in enumerate(gt_ms) for pi, p in enumerate(pred_ms) if abs(g - p) <= tol_ms)
    used_g: set[int] = set()
    used_p: set[int] = set()
    out: list[tuple[int, int]] = []
    for _, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi); used_p.add(pi); out.append((gi, pi))
    return out


def match_events(gt_ms: Sequence[float], pred_ms: Sequence[float], tol_ms: float) -> dict:
    """Event precision / recall / F1 and timing error under one-to-one matching within a tolerance."""
    errors = [abs(gt_ms[gi] - pred_ms[pi]) for gi, pi in match_event_pairs(gt_ms, pred_ms, tol_ms)]
    tp = len(errors)
    p, r, f = _prf(tp, len(pred_ms) - tp, len(gt_ms) - tp)
    return {"tp": tp, "fp": len(pred_ms) - tp, "fn": len(gt_ms) - tp, "precision": round(p, 4),
            "recall": round(r, 4), "f1": round(f, 4),
            "mean_abs_error_ms": round(sum(errors) / tp, 1) if tp else None}


def pool_event_scores(parts: Sequence[dict]) -> dict:
    """Combine `match_events` results from several videos into one score (counts are summed)."""
    tp, fp, fn = (sum(d[k] for d in parts) for k in ("tp", "fp", "fn"))
    p, r, f = _prf(tp, fp, fn)
    err = sum(d["mean_abs_error_ms"] * d["tp"] for d in parts if d["tp"])
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "mean_abs_error_ms": round(err / tp, 1) if tp else None}


def rally_boundary_scores(gt: Sequence[tuple[int, int]], pred: Sequence[tuple[int, int]], tol_ms: int = 1000) -> dict:
    """Rally starts and ends scored as events; boundary F1 combines both."""
    starts = match_events([s for s, _ in gt], [s for s, _ in pred], tol_ms)
    ends = match_events([e for _, e in gt], [e for _, e in pred], tol_ms)
    tp, fp, fn = starts["tp"] + ends["tp"], starts["fp"] + ends["fp"], starts["fn"] + ends["fn"]
    p, r, f = _prf(tp, fp, fn)
    return {"start": starts, "end": ends, "boundary_precision": round(p, 4), "boundary_recall": round(r, 4),
            "boundary_f1": round(f, 4)}


# ---------- detection & tracking (players, ball) ----------

Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def detection_scores(gt: dict[Hashable, list[Box]], pred: dict[Hashable, list[tuple[Box, float]]],
                     iou_thr: float = 0.5, score_thr: float = 0.0) -> dict:
    """Per-frame greedy matching by score; precision / recall at one IoU threshold."""
    tp = fp = fn = 0
    for frame in set(gt) | set(pred):
        g = list(gt.get(frame, []))
        used = [False] * len(g)
        for box, score in sorted(pred.get(frame, []), key=lambda x: -x[1]):
            if score < score_thr:
                continue
            best, best_j = 0.0, -1
            for j, gb in enumerate(g):
                if not used[j] and (v := iou(box, gb)) >= iou_thr and v > best:
                    best, best_j = v, j
            if best_j >= 0:
                used[best_j] = True; tp += 1
            else:
                fp += 1
        fn += used.count(False)
    p, r, f = _prf(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def average_precision(gt: dict[Hashable, list[Box]], pred: dict[Hashable, list[tuple[Box, float]]],
                      iou_thr: float = 0.5) -> float:
    """Average precision at one IoU threshold (area under the interpolated precision-recall curve).

    Detections are ranked by score over the whole set; each ground-truth box can be matched once.
    """
    n_gt = sum(len(v) for v in gt.values())
    if n_gt == 0:
        return 0.0
    dets = sorted(((score, frame, box) for frame, rows in pred.items() for box, score in rows), key=lambda d: -d[0])
    used = {frame: [False] * len(boxes) for frame, boxes in gt.items()}
    hits: list[bool] = []
    for _, frame, box in dets:
        best, best_j = 0.0, -1
        for j, gb in enumerate(gt.get(frame, [])):
            if not used[frame][j] and (v := iou(box, gb)) >= iou_thr and v > best:
                best, best_j = v, j
        if best_j >= 0:
            used[frame][best_j] = True
        hits.append(best_j >= 0)
    precisions, recalls = [], []
    tp = 0
    for i, hit in enumerate(hits, 1):
        tp += hit
        precisions.append(tp / i)
        recalls.append(tp / n_gt)
    for i in range(len(precisions) - 2, -1, -1):  # precision envelope
        precisions[i] = max(precisions[i], precisions[i + 1])
    ap, prev_r = 0.0, 0.0
    for p_, r_ in zip(precisions, recalls):
        ap += (r_ - prev_r) * p_
        prev_r = r_
    return round(ap, 4)


def id_switches(matched_pred_ids: dict[Hashable, Sequence[Hashable | None]]) -> dict:
    """For each ground-truth player, the predicted track id matched in each frame (None = missed).
    Counts identity changes, ignoring gaps."""
    total = 0
    per: dict[Hashable, int] = {}
    for gt_id, seq in matched_pred_ids.items():
        last = None
        n = 0
        for pid in seq:
            if pid is None:
                continue
            if last is not None and pid != last:
                n += 1
            last = pid
        per[gt_id] = n
        total += n
    return {"id_switches": total, "per_player": per}


# ---------- court calibration ----------

Matrix3 = Sequence[Sequence[float]]


def apply_homography(h: Matrix3, x: float, y: float) -> tuple[float, float]:
    w = h[2][0] * x + h[2][1] * y + h[2][2]
    if abs(w) < 1e-12:
        raise ValueError("point maps to infinity")
    return ((h[0][0] * x + h[0][1] * y + h[0][2]) / w, (h[1][0] * x + h[1][1] * y + h[1][2]) / w)


def reprojection_error(court_to_image: Matrix3, court_pts: Sequence[tuple[float, float]],
                       image_pts: Sequence[tuple[float, float]]) -> dict:
    """Pixel distance between projected court landmarks and where annotators clicked them."""
    if len(court_pts) != len(image_pts) or not court_pts:
        raise ValueError("need matching, non-empty point lists")
    d = []
    for (cx, cy), (ix, iy) in zip(court_pts, image_pts):
        px, py = apply_homography(court_to_image, cx, cy)
        d.append(((px - ix) ** 2 + (py - iy) ** 2) ** 0.5)
    return {"mean_px": round(sum(d) / len(d), 3), "max_px": round(max(d), 3), "n": len(d)}
