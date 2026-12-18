"""Player identity: name every track from a few tracks a person named.

A person names each player once (one track each, more if they like). Every other track then goes to
the player it looks most like (`pbml.components.player_identity` describes shirt and shorts colours),
subject to hard rules:

  - one person is never in two places at once: a player's tracks may not overlap in time
    (a hand-over of up to `OVERLAP_ALLOWED_MS` between the tracker's fragments is tolerated);
  - partners are on the same side of the net and opponents on the other (when the court is calibrated);
  - a track that starts where one of a player's tracks just ended, a moment later, is probably that
    player (a bonus, not a rule).

Matching is best-first: the track whose best player beats the runner-up most clearly is decided first,
then the rules narrow the choices for the harder ones. Deciding the long tracks first instead lets one
ambiguous long track push a chain of others onto the wrong player.

A track stays unnamed when it looks like none of the four (colour distance above `UNLIKE_ANYONE`), when
it is someone sitting or standing still beside the court (a spectator), or when no player can take it
without breaking a rule. Named tracks below `CHECK_BELOW` confidence are flagged for a person to check.

Pure numpy; `pbapi.routers.review` stores what it returns.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pbml import court
from pbml.components.player_identity import distance as appearance_distance

VERSION = "identity-0.2"
OVERLAP_ALLOWED_MS = 300   # two of a player's tracks may be on screen together this long (in different places)
SAME_PERSON_IOU = 0.4      # boxes overlapping this much at the same moment are on one person
EDGE_FORGIVEN_MS = 1500    # overlap at a track's first or last moments, up to this long, is a messy hand-over
CHECK_BELOW = 0.6           # confidence under this: the dashboard asks a person to check
UNLIKE_ANYONE = 0.36        # colour distance above which a track looks like none of the players
SIDE_MARGIN_M = 0.75        # positions this close to the net say nothing about the side
SIDE_DISAGREE_MAX = 0.25
CONTINUITY_GAP_MS = 4000
SPECTATOR_OUTSIDE_M = 0.25  # this far outside a sideline ...
SPECTATOR_STILL_M = 0.6     # ... and moving less than this (90th-10th percentile spread): someone watching
MIXED_SHARE = 0.35          # this share of a track's samples clearly looking like another player: it may follow two people
MIXED_MARGIN = 0.1


@dataclass
class TrackInfo:
    id: str
    label: str
    points: list                                  # [[t_ms, x1, y1, x2, y2, conf], ...]
    appearance: np.ndarray | None
    samples: np.ndarray | None = None             # (k, D) per-sample descriptions in time order
    court_xy: np.ndarray | None = None            # (N, 3) t_ms, x_m, y_m
    bins: set[int] = field(default_factory=set)   # 100 ms bins the track covers
    boxes: dict[int, tuple] = field(default_factory=dict)   # 100 ms bin -> box

    @property
    def start(self) -> int:
        return int(self.points[0][0])

    @property
    def end(self) -> int:
        return int(self.points[-1][0])


@dataclass
class Decision:
    player_id: str | None
    confidence: float
    reason: str


def prepare(tracks: list[dict], homography: list | None) -> list[TrackInfo]:
    out = []
    h = np.asarray(homography, dtype=np.float64) if homography is not None else None
    for t in tracks:
        pts = t["points"]
        if not pts:
            continue
        app = t.get("appearance")
        vec = np.asarray(app["vector"], dtype=np.float64) if app and app.get("vector") else None
        xy = None
        if h is not None:
            arr = np.asarray(pts, dtype=np.float64)
            feet = np.stack([(arr[:, 1] + arr[:, 3]) / 2, arr[:, 4]], axis=1)
            xy = np.concatenate([arr[:, :1], court.image_to_court(h, feet)], axis=1)
        out.append(TrackInfo(id=t["id"], label=str(t["label"]), points=pts, appearance=vec, court_xy=xy,
                             samples=np.asarray(app["per_sample"], dtype=np.float64) if app and app.get("per_sample") else None,
                             bins={int(p[0]) // 100 for p in pts}, boxes={int(p[0]) // 100: tuple(p[1:5]) for p in pts}))
    return out


def _iou(a: tuple, b: tuple) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def apart_ms(a: TrackInfo, b: TrackInfo) -> tuple[int, list[int]]:
    """How long two tracks are on screen together in different places (ms), and those 100 ms bins.

    Moments where their boxes sit on top of each other do not count: that is the tracker putting two
    boxes on one person while it hands over from one track to the next, not two people."""
    if b.start > a.end or a.start > b.end:
        return 0, []
    apart = [k for k in a.bins & b.bins if _iou(a.boxes[k], b.boxes[k]) < SAME_PERSON_IOU]
    if not apart:
        return 0, []
    edge = EDGE_FORGIVEN_MS // 100
    ends = [(a.start // 100, a.end // 100), (b.start // 100, b.end // 100)]
    at_edges = sum(1 for k in apart if any(k - s0 <= edge or e0 - k <= edge for s0, e0 in ends))
    return (len(apart) - min(at_edges, edge)) * 100, apart


def clashes(tracks: list[TrackInfo], owner: dict[str, str]) -> list[dict]:
    """Pairs of tracks given to the same player that overlap in time beyond a hand-over."""
    by_player: dict[str, list[TrackInfo]] = {}
    for t in tracks:
        if owner.get(t.id):
            by_player.setdefault(owner[t.id], []).append(t)
    out = []
    for pid, ts in by_player.items():
        ts = sorted(ts, key=lambda t: t.start)
        for i, a in enumerate(ts):
            for b in ts[i + 1:]:
                if b.start > a.end:
                    break
                ms, apart = apart_ms(a, b)
                if ms > OVERLAP_ALLOWED_MS:
                    out.append({"player_id": pid, "a": a.id, "b": b.id, "a_label": a.label, "b_label": b.label,
                                "from_ms": min(apart) * 100, "to_ms": max(apart) * 100})
    return out


def is_spectator(t: TrackInfo) -> bool:
    """Someone sitting or standing still just outside a sideline."""
    if t.court_xy is None or len(t.court_xy) < 10:
        return False
    x, y = t.court_xy[:, 1], t.court_xy[:, 2]
    outside = abs(float(np.median(x))) > court.COURT_WIDTH_M / 2 + SPECTATOR_OUTSIDE_M
    spread = max(float(np.percentile(x, 90) - np.percentile(x, 10)), float(np.percentile(y, 90) - np.percentile(y, 10)))
    return outside and spread < SPECTATOR_STILL_M


def _sides(t: TrackInfo) -> dict[int, int]:
    """100 ms bin -> +1 far side, -1 near side (bins too close to the net left out)."""
    if t.court_xy is None:
        return {}
    out = {}
    for tm, _, y in t.court_xy:
        off = y - court.NET_Y_M
        if abs(off) >= SIDE_MARGIN_M:
            out[int(tm) // 100] = 1 if off > 0 else -1
    return out


def _end_xy(t: TrackInfo, first: bool) -> np.ndarray | None:
    if t.court_xy is None:
        return None
    rows = t.court_xy[:5] if first else t.court_xy[-5:]
    return np.median(rows[:, 1:], axis=0)


def assign(tracks: list[TrackInfo], players: list[dict], seeds: dict[str, str], passes: int = 2,
           trace: list | None = None) -> dict[str, Decision]:
    """Decide a player (or none) for every track that is not a seed.

    `players`: [{"id", "team"}]; `seeds`: track id -> player id, as named by a person (never changed)."""
    team = {p["id"]: p["team"] for p in players}
    partner = {p["id"]: next((q["id"] for q in players if q["team"] == p["team"] and q["id"] != p["id"]), None) for p in players}
    by_id = {t.id: t for t in tracks}
    sides = {t.id: _sides(t) for t in tracks}
    seeds = {tid: pid for tid, pid in seeds.items() if tid in by_id and pid in team}

    def prototypes(owner: dict[str, str], weight_of) -> dict[str, np.ndarray]:
        protos = {}
        for pid in team:
            vs = [(by_id[tid].appearance, weight_of(tid)) for tid, p in owner.items() if p == pid and by_id[tid].appearance is not None]
            if vs:
                protos[pid] = np.average(np.stack([v for v, _ in vs]), axis=0, weights=np.array([w for _, w in vs], dtype=np.float64))
        return protos

    def feasible(t: TrackInfo, pid: str, owned: dict[str, list[TrackInfo]]) -> bool:
        # rule 1: never two places at once
        if any(apart_ms(t, o)[0] > OVERLAP_ALLOWED_MS for o in owned[pid]):
            return False
        # rule 2: partners share a side of the net, opponents are across it
        my = sides[t.id]
        if not my:
            return True
        agree = disagree = 0
        for qid, same in ((partner[pid], True), *((o, False) for o in team if team[o] != team[pid])):
            for o in owned.get(qid, []) if qid else []:
                if o.end < t.start or o.start > t.end:
                    continue
                for b, s in sides[o.id].items():
                    if b in my:
                        if (my[b] == s) == same:
                            agree += 1
                        else:
                            disagree += 1
        return not (agree + disagree >= 5 and disagree / (agree + disagree) > SIDE_DISAGREE_MAX)

    def continuity(t: TrackInfo, pid: str, owned: dict[str, list[TrackInfo]]) -> float:
        """Bonus when the track picks up where one of this player's tracks stopped, a moment before (or the reverse)."""
        bonus = 0.0
        for o in owned[pid]:
            if o.end <= t.start:
                gap, a, b = t.start - o.end, _end_xy(o, False), _end_xy(t, True)
            elif t.end <= o.start:
                gap, a, b = o.start - t.end, _end_xy(t, False), _end_xy(o, True)
            else:
                continue
            if gap > CONTINUITY_GAP_MS or a is None or b is None:
                continue
            d = float(np.linalg.norm(a - b))
            if d <= 1.0 + 6.0 * gap / 1000.0:
                bonus = max(bonus, 0.15 * float(np.exp(-d / 1.5)))
        return bonus

    def run(protos: dict[str, np.ndarray]) -> dict[str, Decision]:
        owned: dict[str, list[TrackInfo]] = {pid: [] for pid in team}
        for tid, pid in seeds.items():
            owned[pid].append(by_id[tid])
        decisions: dict[str, Decision] = {}
        todo = []
        for t in tracks:
            if t.id in seeds:
                continue
            if is_spectator(t):
                decisions[t.id] = Decision(None, 0.0, "someone sitting or standing still beside the court")
                continue
            dist = {pid: appearance_distance(t.appearance, protos[pid]) for pid in team if t.appearance is not None and pid in protos}
            if dist and min(dist.values()) > UNLIKE_ANYONE:
                decisions[t.id] = Decision(None, 0.0, "does not look like any of the four players")
                continue
            todo.append((t, dist))
        while todo:
            best = None
            for k, (t, dist) in enumerate(todo):
                scored = sorted((dist.get(pid, 0.5) - continuity(t, pid, owned), pid) for pid in team if feasible(t, pid, owned))
                if not scored:
                    margin = -1.0
                elif len(scored) == 1:
                    # the rules leave one player: as sure as its colours make it, so a weak look waits for later
                    margin = max(0.0, UNLIKE_ANYONE - dist.get(scored[0][1], UNLIKE_ANYONE))
                else:
                    margin = scored[1][0] - scored[0][0]
                # clearest decision first; ties go to the longer track
                key = (margin, len(t.points))
                if best is None or key > best[0]:
                    best = (key, k, scored)
            (margin, _), k, scored = best
            t, dist = todo.pop(k)
            if not scored:
                decisions[t.id] = Decision(None, 0.0, "no player fits without being in two places at once or on the wrong side")
                continue
            pid = scored[0][1]
            colour = dist.get(pid, 0.5)
            if len(scored) == 1:
                conf, reason = 0.9 - max(0.0, colour - 0.2), "the only player who fits the rules"
            else:
                conf, reason = 0.5 + 1.6 * margin, f"looks most like this player (margin {margin:.2f} over the next)"
            if colour > 0.3:
                conf *= 0.8
                reason += "; colours are a weak match"
            other = _other_look_share(t, pid, protos)
            if other >= MIXED_SHARE:
                conf = min(conf, 0.45)
                reason += f"; {other:.0%} of it looks like another player, so it may follow two people"
            decisions[t.id] = Decision(pid, round(float(np.clip(conf, 0.05, 0.98)), 2), reason)
            owned[pid].append(t)
            if trace is not None:
                trace.append((t.label, pid, [(round(c, 2), q) for c, q in scored]))
        return decisions

    first = run(prototypes(seeds, lambda tid: max(1, len(by_id[tid].points))))
    if passes < 2:
        return first
    # second pass: learn each player's look from the seeds plus the long, confident tracks of the first pass
    learned = dict(seeds)
    learned.update({tid: d.player_id for tid, d in first.items() if d.player_id and d.confidence >= 0.75 and len(by_id[tid].points) >= 50})
    return run(prototypes(learned, lambda tid: max(1, len(by_id[tid].points)) * (3 if tid in seeds else 1)))


def _other_look_share(t: TrackInfo, pid: str, protos: dict[str, np.ndarray]) -> float:
    """Share of a track's samples that look clearly more like another player than like `pid`."""
    if t.samples is None or len(t.samples) < 4 or pid not in protos:
        return 0.0
    other = 0
    for x in t.samples:
        mine = appearance_distance(x, protos[pid])
        if any(appearance_distance(x, v) < mine - MIXED_MARGIN for q, v in protos.items() if q != pid):
            other += 1
    return other / len(t.samples)


def missing_players(players: list[dict], seeds: dict[str, str]) -> list[str]:
    named = set(seeds.values())
    return [p["id"] for p in players if p["id"] not in named]
