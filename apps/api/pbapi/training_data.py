"""From checked matches to a dataset the training commands read.

`labels_of` is one match's verified rallies and shots in the `labels.jsonl` format (one SequenceItem);
the label export endpoint returns the same thing. `package` writes a whole dataset version: labels, the
per-frame feature files built from the named tracks, and the split file.

Rules:
  - only workspaces that opted in to training use, only footage with confirmed rights, never sample matches;
  - only what a person looked at: a rally counts when it is verified and so is every shot in it;
  - videos of one recording share a split, and a recording keeps the split it had in earlier versions;
  - a dataset version is never overwritten.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, undefer

from .analytics import service as analytics
from .deps import audit
from .models import Asset, Event, Match, Rally, Track, Workspace

SPAN_PAD_MS = 2000        # labelled time kept around each rally, so its edges are seen from outside too
FEATURE_FPS = 30.0        # one rate for every video, whatever it was recorded at
MAX_GAP_MS = 400          # a player missing for longer than this is missing, not in between two places
GOPRO = re.compile(r"^(?:GOPR|G[PHX]\d\d)(\d{4})\.", re.IGNORECASE)   # chapters of one recording share the last four digits


class PackageError(Exception):
    """The dataset cannot be made yet; the message says what to do."""


def labels_of(db: Session, match: Match) -> dict:
    """Verified rallies and shots of one match, in times counted from the start of its part of the video."""
    rallies = list(db.execute(select(Rally).where(Rally.match_id == match.id, Rally.deleted.is_(False)).order_by(Rally.start_ms)).scalars())
    # A shot nobody watched (still a candidate, or accepted in bulk) is no label. A rally holding one is left
    # out whole; otherwise the missing shot would teach "nothing was hit here".
    unwatched = {rid for rid, in db.execute(select(Event.rally_id).where(
        Event.match_id == match.id, Event.deleted.is_(False), Event.provenance == "model_candidate"))}
    checked = [r for r in rallies if r.annotation_status == "verified" and r.provenance != "model_candidate"]
    verified = [r for r in checked if r.id not in unwatched]
    track_label: dict[str, str] = {}
    for t in db.execute(select(Track).where(Track.match_id == match.id).order_by(Track.n_points.desc())).scalars():
        track_label.setdefault(t.id, t.label)
        if t.match_player_id:
            track_label.setdefault(t.match_player_id, t.label)
    zero = match.clip[0] if match.clip else 0
    events = []
    for r in verified:
        shots = db.execute(select(Event).where(Event.rally_id == r.id, Event.deleted.is_(False), Event.event_type == "shot",
                                               Event.annotation_status == "verified").order_by(Event.timestamp_ms)).scalars().all()
        for index, e in enumerate(shots, start=1):
            events.append({"timestamp_ms": e.timestamp_ms - zero, "shot_class": e.shot_class, "rally_id": r.id, "shot_index": index,
                           "actor_track_id": track_label.get(e.actor_player_id or "") or track_label.get(e.actor_track_id or "")})
    whole = bool(rallies) and len(verified) == len(rallies)
    return {"item_id": match.id, "features": f"features/{match.id}.npz",
            "rallies": [{"start_ms": r.start_ms - zero, "end_ms": r.end_ms - zero} for r in verified],
            "events": events, "labelled_spans": None if whole else _spans(rallies, verified, zero),
            "half_checked": len(checked) - len(verified),
            "note": "Rally spans marked verified and their verified shots. labelled_spans is null only when every rally was verified."}


def _spans(rallies: list[Rally], verified: list[Rally], zero: int) -> list[dict]:
    """The time around each verified rally, stopping short of a neighbour nobody has checked."""
    keep = {r.id for r in verified}
    out = []
    for i, r in enumerate(rallies):
        if r.id not in keep:
            continue
        start, end = r.start_ms - SPAN_PAD_MS, r.end_ms + SPAN_PAD_MS
        if i > 0 and rallies[i - 1].id not in keep:
            start = max(start, min(rallies[i - 1].end_ms, r.start_ms))
        if i + 1 < len(rallies) and rallies[i + 1].id not in keep:
            end = min(end, max(rallies[i + 1].start_ms, r.end_ms))
        out.append({"start_ms": max(0, start - zero), "end_ms": end - zero})
    return out


def _resample(points: list, zero: int) -> np.ndarray:
    """[[t, x1, y1, x2, y2, conf], ...] -> (N, 5) t_ms and box on the feature frames, filling only short gaps."""
    arr = np.asarray(points, dtype=np.float64)[:, :5]
    t = arr[:, 0] - zero
    step = 1000.0 / FEATURE_FPS
    grid = np.arange(np.ceil(t[0] / step), np.floor(t[-1] / step) + 1) * step
    after = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    before = np.maximum(after - 1, 0)
    grid_ok = (t[after] - t[before] <= MAX_GAP_MS) | (np.abs(t[after] - grid) < step / 2)
    boxes = np.stack([np.interp(grid, t, arr[:, k]) for k in range(1, 5)], axis=1)
    return np.concatenate([grid[:, None], boxes], axis=1)[grid_ok]


def features_of(db: Session, match: Match, video: Asset):
    """Per-frame features from the named tracks, so the hitter in a label is a player the features know."""
    from pbml.features import build_features

    homography = analytics.trusted_homography(db, match)
    if homography is None:
        raise PackageError("no usable court marks")
    if not (video.duration_ms and video.width and video.height):
        raise PackageError("the video's size or length is not known")
    start, end = match.clip or (0, None)
    players = {p.id: p for p in match.players}
    records = []
    for t in db.execute(select(Track).where(Track.match_id == match.id, Track.match_player_id.is_not(None))
                        .options(undefer(Track.points)).order_by(Track.start_ms)).scalars():
        if t.match_player_id not in players or not t.points:
            continue
        rows = _resample(t.points, start)
        court = analytics.track_court_points(rows.tolist(), homography)
        records.append({"track_id": t.label, "team": players[t.match_player_id].team, "player_id": t.match_player_id,
                        "points": [{"t_ms": r[0], "bbox_xyxy": r[1:5].tolist(), "court_xy_m": xy[1:].tolist()} for r, xy in zip(rows, court)]})
    if not records:
        raise PackageError("nobody is named on the tracks yet (Setup, \"Who is who\")")
    length = min(end or video.duration_ms, video.duration_ms) - start
    return build_features(records, [], fps=FEATURE_FPS, n_frames=max(2, int(length * FEATURE_FPS / 1000) + 1), frame_wh=(video.width, video.height))


def recording_of(match: Match, video: Asset) -> str:
    """What may not be divided between training and testing: all videos of one recording."""
    chapter = GOPRO.match(video.filename or "")
    return f"rec-{chapter.group(1)}" if chapter else f"video-{(video.sha256 or match.id)[:12]}"


def choose_splits(rallies: dict[str, int], earlier: dict[str, str]) -> dict[str, str]:
    """recording -> train | val | test. The largest trains; validation and test are filled next, then the rest trains.

    A recording never changes sides between versions: a model tested on it may have been trained by then."""
    out = {g: earlier[g] for g in rallies if g in earlier}
    for g in sorted((g for g in rallies if g not in out), key=lambda g: (-rallies[g], g)):
        out[g] = next((s for s in ("train", "val", "test") if s not in out.values()), "train")
    return out


def _earlier(splits_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in sorted(splits_dir.glob("*.json"), key=lambda f: f.stat().st_mtime):
        try:
            out.update(json.loads(f.read_text(encoding="utf-8")).get("meta", {}).get("recordings") or {})
        except (ValueError, AttributeError):
            continue
    return out


def package(db: Session, name: str, ml_dir: Path) -> dict:
    """Write `ml/data/<name>` and `ml/datasets/splits/<name>.json` from every match with checked rallies."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise PackageError("a dataset name may use letters, digits, dots, dashes and underscores, for example ds-v1")
    data_dir, split_file = ml_dir / "data" / name, ml_dir / "datasets" / "splits" / f"{name}.json"
    if data_dir.exists() or split_file.exists():
        raise PackageError(f"{name} exists already and a dataset version is never changed; use the next name, for example ds-v2")
    rows, built, skipped = [], {}, []
    matches = db.execute(select(Match).join(Workspace, Workspace.id == Match.workspace_id)
                         .where(Workspace.training_opt_in.is_(True), Match.is_sample.is_(False), Match.status != "deleted",
                                Match.rights_status == "authorised").order_by(Match.created_at)).unique().scalars().all()
    for match in matches:
        labels = labels_of(db, match)
        half = labels.pop("half_checked")
        title = match.event or match.id[:8]
        if match.group is not None:
            title = f"{match.group.name}, part {match.group_position}"
        if half:
            skipped.append((title, f"{half} verified rallies left out: some of their shots are not checked one by one"))
        if not labels["rallies"]:
            continue
        video = db.execute(select(Asset).where(Asset.match_id == match.id, Asset.kind == "source_video")).scalars().first()
        try:
            if video is None:
                raise PackageError("its video is gone")
            built[match.id] = features_of(db, match, video)
        except (PackageError, ValueError) as exc:
            skipped.append((title, f"left out: {exc}"))
            continue
        rows.append({**labels, "recording": recording_of(match, video), "title": title, "sha256": video.sha256, "workspace_id": match.workspace_id})
    if not rows:
        raise PackageError("no checked rallies yet. In a match, open Rallies, check every shot and press Verify rally.")
    size: Counter = Counter()
    for r in rows:
        size[r["recording"]] += len(r["rallies"])
    recordings = choose_splits(dict(size), _earlier(split_file.parent))

    for r in rows:
        built[r["item_id"]].save(data_dir / r["features"])
    keys = ("item_id", "features", "rallies", "events", "labelled_spans")
    (data_dir / "labels.jsonl").write_text("".join(json.dumps({k: r[k] for k in keys}) + "\n" for r in rows), encoding="utf-8")
    (data_dir / "sources.json").write_text(json.dumps([{k: r[k] for k in ("item_id", "title", "recording", "sha256")} for r in rows], indent=2), encoding="utf-8")
    from pbml.splits import write_split_file
    write_split_file({r["item_id"]: recordings[r["recording"]] for r in rows}, split_file, {"name": name, "recordings": recordings})
    for r in rows:
        audit(db, workspace_id=r["workspace_id"], actor_id=None, action="labels.exported", object_type="match", object_id=r["item_id"],
              match_id=r["item_id"], detail={"dataset": name, "rallies": len(r["rallies"]), "events": len(r["events"])})
    db.commit()
    return {"folder": str(data_dir), "splits": str(split_file), "recordings": recordings, "skipped": skipped,
            "matches": [{"title": r["title"], "recording": r["recording"], "split": recordings[r["recording"]], "rallies": len(r["rallies"]),
                         "shots": len(r["events"])} for r in rows],
            "train_classes": dict(Counter(e["shot_class"] for r in rows if recordings[r["recording"]] == "train" for e in r["events"]).most_common())}
