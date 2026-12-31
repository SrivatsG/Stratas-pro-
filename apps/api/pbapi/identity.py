"""Player identity: name every track from a few tracks a person named.

A person names each player once (one track each, more if they like). Every other track goes to the player
whose clothing it matches (`pbml.components.player_identity`). Where someone stands on court does not decide
who they are: partners swap sides, teams change ends, and a player may be anywhere.

  1. `looks_of`: each player's own look, from the tracks a person named.
  2. `person_changes`: a track is compared with the four looks second by second and cut where it steadily
     becomes someone else, or nobody (a net post, a passer-by).
  3. `assign`: each piece goes to the player it looks like. One person is never in two places at once, so
     where two pieces claim the same player the weaker claim loses the seconds they share (`Decision.lost`),
     not its whole length; if they share most of its length it is offered to the next most similar player.

The court only helps with a close call between two players: standing on the other side of the net from one's
partner, or picking up where a player's track just ended, tips the balance slightly.

A track stays unnamed when it looks like none of the four, or when it is someone sitting or standing still
beside the court (a spectator). Named tracks below `CHECK_BELOW` confidence are flagged for a person to check.

Pure numpy; `pbapi.naming` stores what it returns.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pbml import court
from pbml.components.player_identity import distance as appearance_distance

VERSION = "identity-0.3"
OVERLAP_ALLOWED_MS = 300   # two of a player's tracks may be on screen together this long (in different places)
SAME_PERSON_IOU = 0.4      # boxes overlapping this much at the same moment are on one person
EDGE_FORGIVEN_MS = 1500    # overlap at a track's first or last moments, up to this long, is a messy hand-over
CHECK_BELOW = 0.6           # confidence under this: the dashboard asks a person to check
UNLIKE_ANYONE = 0.38        # clothing distance above which a track looks like none of the players
SIDE_MARGIN_M = 0.75        # positions this close to the net say nothing about the side
SIDE_DISAGREE_MAX = 0.25    # ... and this share of moments on the wrong side of the net from the others counts against a player
SIDE_PENALTY = 0.06         # how much (in clothing distance): enough for a close call, never enough to overrule clear clothing
SHARED_MAX = 0.5            # a piece that shares more of its life than this with the same player's other tracks is someone else
CONTINUITY_GAP_MS = 4000
SPECTATOR_OUTSIDE_M = 0.25  # this far outside a sideline ...
SPECTATOR_STILL_M = 0.6     # ... and moving less than this (90th-10th percentile spread): someone watching
MIXED_SHARE = 0.35          # this share of a track's samples clearly looking like another player: it may follow two people
MIXED_MARGIN = 0.1
CHANGE_COST = 0.45          # how much summed clothing distance a change of person must save before a track is cut there
CHANGE_MIN_SAMPLES = 3      # ... and for how many samples (about seconds) on each side


@dataclass
class TrackInfo:
    id: str
    label: str
    points: list                                  # [[t_ms, x1, y1, x2, y2, conf], ...]
    appearance: np.ndarray | None
    samples: np.ndarray | None = None             # (k, D) per-sample descriptions in time order
    sample_times: np.ndarray | None = None        # (k,) t_ms of each sample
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
    lost: list[tuple[int, int]] = field(default_factory=list)   # (from_ms, to_ms) when a stronger track is this player instead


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
                             sample_times=np.asarray(app["times"], dtype=np.int64) if app and app.get("times") else None,
                             bins={int(p[0]) // 100 for p in pts}, boxes={int(p[0]) // 100: tuple(p[1:5]) for p in pts}))
    return out


def looks_of(tracks: list[TrackInfo], seeds: dict[str, str]) -> dict[str, np.ndarray]:
    """Each named player's look, from the tracks a person named. A named track may itself follow two people for
    a while, so samples that look more like one of the other players are left out and the looks worked out again."""
    own: dict[str, list[np.ndarray]] = {}
    for t in tracks:
        pid = seeds.get(t.id)
        if pid and t.appearance is not None:
            own.setdefault(pid, []).extend(t.samples if t.samples is not None else [t.appearance])
    looks = {pid: np.median(np.stack(vs), axis=0) for pid, vs in own.items()}
    for _ in range(3):
        kept = {pid: [v for v in vs if min(looks, key=lambda q: appearance_distance(v, looks[q])) == pid] for pid, vs in own.items()}
        looks = {pid: np.mean(np.stack(kept[pid] or own[pid]), axis=0) for pid in own}
    return looks


def person_changes(t: TrackInfo, looks: dict[str, np.ndarray]) -> list[tuple[int | None, str | None]]:
    """Whom a track follows over time: [(cut time in ms, player or None for nobody)], the first entry with no cut time.

    The cheapest explanation of the samples: each costs its distance to the player it is given to, and every
    change of player costs `CHANGE_COST`, so one odd glimpse never cuts a track but a lasting difference does."""
    if t.samples is None or t.sample_times is None or len(t.samples) < 2 * CHANGE_MIN_SAMPLES or len(looks) < 2:
        return []
    pids = sorted(looks)
    # the extra column is "none of them": a net post, a passer-by
    cost = np.array([[*(appearance_distance(v, looks[p]) for p in pids), UNLIKE_ANYONE] for v in t.samples])
    pids = [*pids, None]
    total, back = cost[0].copy(), []
    for row in cost[1:]:
        jump = int(total.argmin())
        stay = total <= total[jump] + CHANGE_COST
        back.append(np.where(stay, np.arange(len(pids)), jump))
        total = np.where(stay, total, total[jump] + CHANGE_COST) + row
    path = [int(total.argmin())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    path.reverse()
    runs: list[list[int]] = []                              # [player index, first sample, last sample]
    for i, k in enumerate(path):
        if runs and runs[-1][0] == k:
            runs[-1][2] = i
        else:
            runs.append([k, i, i])
    solid: list[list[int]] = []
    for r in runs:
        if solid and (r[2] - r[1] + 1 < CHANGE_MIN_SAMPLES or solid[-1][0] == r[0]):
            solid[-1][2] = r[2]
        else:
            solid.append(r)
    if len(solid) > 1 and solid[0][2] - solid[0][1] + 1 < CHANGE_MIN_SAMPLES:
        solid[1][1] = solid[0][1]
        solid.pop(0)
    out: list[tuple[int | None, str | None]] = [(None, pids[solid[0][0]])]
    for before, after in zip(solid, solid[1:]):
        out.append((_swap_time(t, int(t.sample_times[before[2]]), int(t.sample_times[after[1]])), pids[after[0]]))
    return out if len(out) > 1 else []


def _swap_time(t: TrackInfo, a: int, b: int) -> int:
    """The moment between two samples at which the box moved most abruptly (or lost the player for longest)."""
    pts = [p for p in t.points if a - 500 <= p[0] <= b + 500]
    best, when = -np.inf, (a + b) // 2
    for p, q in zip(pts, pts[1:]):
        h = max(1.0, min(p[4] - p[2], q[4] - q[2]))
        move = (abs((p[1] + p[3]) - (q[1] + q[3])) / 2 + abs(p[2] - q[2]) + abs((p[4] - p[2]) - (q[4] - q[2]))) / h + (q[0] - p[0]) / 1000.0
        move -= 0.05 * abs((p[0] + q[0]) / 2 - (a + b) / 2) / 500.0       # nothing stands out: the middle
        if move > best:
            best, when = move, int((p[0] + q[0]) // 2)
    return when


def cut(points: list, appearance: dict | None, times: list[int]) -> list[tuple[list, dict | None]]:
    """A track's points and clothing samples divided at `times`: [(points, appearance)], empty pieces left out."""
    edges = [-np.inf, *times, np.inf]
    out = []
    for a, b in zip(edges, edges[1:]):
        pts = [p for p in points if a < p[0] <= b]
        if not pts:
            continue
        app = None
        if appearance and appearance.get("times"):
            idx = [i for i, t in enumerate(appearance["times"]) if a < t <= b]
            if idx:
                per = [appearance["per_sample"][i] for i in idx]
                app = {**appearance, "per_sample": per, "times": [appearance["times"][i] for i in idx], "samples": len(idx),
                       "vector": [round(float(v), 5) for v in np.mean(np.asarray(per, dtype=np.float64), axis=0)]}
        out.append((pts, app))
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


def _wrong_side(t: TrackInfo, pid: str, sides: dict[str, dict[int, int]], owned: dict[str, list[TrackInfo]], team: dict[str, str]) -> bool:
    """Would this player stand across the net from their partner, or beside an opponent, for much of the track?"""
    mine = sides[t.id]
    agree = disagree = 0
    for qid, tracks in owned.items():
        if qid == pid:
            continue
        for o in tracks:
            if o.end < t.start or o.start > t.end:
                continue
            theirs = sides[o.id]
            for b in mine.keys() & theirs.keys():
                if (mine[b] == theirs[b]) == (team[qid] == team[pid]):
                    agree += 1
                else:
                    disagree += 1
    return agree + disagree >= 5 and disagree / (agree + disagree) > SIDE_DISAGREE_MAX


def _continuity(t: TrackInfo, others: list[TrackInfo]) -> float:
    """Bonus when the track picks up where one of this player's tracks stopped, a moment before (or the reverse)."""
    bonus = 0.0
    for o in others:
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
            bonus = max(bonus, 0.08 * float(np.exp(-d / 1.5)))
    return bonus


def _shared(t: TrackInfo, others: list[TrackInfo]) -> set[int]:
    """The 100 ms bins in which this track and the player's other tracks are in different places."""
    out: set[int] = set()
    for o in others:
        ms, bins = apart_ms(t, o)
        if ms > OVERLAP_ALLOWED_MS:
            out.update(bins)
    return out


def _spans(bins: set[int], join: int = 10) -> list[tuple[int, int]]:
    """100 ms bins -> (from_ms, to_ms) stretches; stretches less than a second apart are one."""
    out: list[list[int]] = []
    for b in sorted(bins):
        if out and b - out[-1][1] <= join:
            out[-1][1] = b
        else:
            out.append([b, b])
    return [(a * 100, (b + 1) * 100) for a, b in out]


def assign(tracks: list[TrackInfo], players: list[dict], seeds: dict[str, str]) -> dict[str, Decision]:
    """Decide a player (or none) for every track that is not a seed.

    `players`: [{"id", "team"}]; `seeds`: track id -> player id, as named by a person (never changed)."""
    team = {p["id"]: p["team"] for p in players}
    by_id = {t.id: t for t in tracks}
    seeds = {tid: pid for tid, pid in seeds.items() if tid in by_id and pid in team}
    looks = looks_of(tracks, seeds)
    sides = {t.id: _sides(t) for t in tracks}
    owned: dict[str, list[TrackInfo]] = {pid: [] for pid in team}
    for tid, pid in seeds.items():
        owned[pid].append(by_id[tid])

    decisions: dict[str, Decision] = {}
    todo: list[tuple[float, TrackInfo, dict[str, float]]] = []
    for t in tracks:
        if t.id in seeds:
            continue
        if is_spectator(t):
            decisions[t.id] = Decision(None, 0.0, "someone sitting or standing still beside the court")
            continue
        dist = {pid: appearance_distance(t.appearance, looks[pid]) for pid in team if t.appearance is not None and pid in looks}
        if dist and min(dist.values()) > UNLIKE_ANYONE:
            decisions[t.id] = Decision(None, 0.0, "does not look like any of the players in this match")
            continue
        near = sorted(dist.values())
        clear = near[1] - near[0] if len(near) > 1 else 0.0
        # clear clothing seen for longer is the stronger claim, and is settled first
        todo.append((clear * min(1.0, len(t.points) / 50), t, dist))
    todo.sort(key=lambda x: (-x[0], -len(x[1].points)))

    for _, t, dist in todo:
        scored = sorted((dist.get(pid, 0.5) - _continuity(t, owned[pid]) + (SIDE_PENALTY if _wrong_side(t, pid, sides, owned, team) else 0.0), pid)
                        for pid in team)
        free = []
        for score, pid in scored:
            if dist and dist.get(pid, 1.0) > UNLIKE_ANYONE:
                continue
            shared = _shared(t, owned[pid])
            if len(shared) <= SHARED_MAX * max(1, len(t.bins)):
                free.append((score, pid, shared))
        if not free:
            decisions[t.id] = Decision(None, 0.0, "the player it looks like is already somewhere else at that time")
            continue
        score, pid, shared = free[0]
        colour = dist.get(pid, 0.5)
        if len(free) == 1:
            conf, reason = 0.9 - max(0.0, colour - 0.2), "the only player it can be"
        else:
            margin = free[1][0] - score
            conf, reason = 0.5 + 1.6 * margin, f"looks most like this player (margin {margin:.2f} over the next)"
        if pid != scored[0][1]:
            conf, reason = min(conf, 0.55), reason + "; the closest match was already somewhere else"
        if colour > 0.3:
            conf *= 0.8
            reason += "; colours are a weak match"
        other = _other_look_share(t, pid, looks)
        if other >= MIXED_SHARE:
            conf = min(conf, 0.45)
            reason += f"; {other:.0%} of it looks like another player, so it may follow two people"
        decisions[t.id] = Decision(pid, round(float(np.clip(conf, 0.05, 0.98)), 2), reason, _spans(shared))
        owned[pid].append(t)
    return decisions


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
