"""Match metrics from rallies, shot events and calibrated player positions.

`compute(data)` is a pure function: plain records in, a JSON-ready dict out. It never guesses.
A value with too few samples is returned with `insufficient: true` and the count it had, and a
shot with no usable position is counted as "not located" rather than placed somewhere plausible.

Definitions and constants come from shared/metric_definitions/metrics.yaml.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from statistics import median

import numpy as np
from pbml import court

from . import glossary

SHOT_CLASSES = ("serve", "return", "dink", "drive", "drop", "volley", "lob", "overhead", "reset", "unknown")
ZONES = ("kitchenL", "kitchenR", "transitionL", "transitionR", "baselineL", "baselineR")
TEAMS = ("us", "them")
VERIFIED = {"coach_verified", "coach_corrected", "human_label"}

# Heat-map extent: the court plus the space players actually use around it.
OCC_X = (-4.5, 4.5)
OCC_Y = (-3.0, court.COURT_LENGTH_M + 3.0)


@dataclass
class PlayerRef:
    id: str
    name: str
    team: str
    position: int
    roster_id: str | None = None


@dataclass
class RallyRec:
    id: str
    start_ms: int
    end_ms: int
    winner: str | None = None
    ended_by: str = "unknown"
    game: int | None = None
    confidence: float = 1.0
    provenance: str = "human_label"
    annotation_status: str = "unreviewed"
    tags: list[str] = field(default_factory=list)


@dataclass
class ShotRec:
    id: str
    t_ms: int
    shot_class: str
    rally_id: str | None = None
    player_id: str | None = None          # match player id; None when the hitter is unknown
    court_xy: tuple[float, float] | None = None
    confidence: float = 1.0
    provenance: str = "human_label"
    annotation_status: str = "unreviewed"


@dataclass
class MatchData:
    players: list[PlayerRef]
    rallies: list[RallyRec]
    shots: list[ShotRec]
    positions: dict[str, np.ndarray] = field(default_factory=dict)   # match player id -> (N, 3) [t_ms, x_m, y_m]
    calibration_quality: str = "none"
    track_coverage: float | None = None
    duration_ms: int | None = None
    singles: bool = False
    camera_moved: bool = False            # positions are left out: the marked court fits one frame only
    teams_out_of_view: set[str] = field(default_factory=set)   # one-sided footage: a team the camera never sees


# ---------- helpers ----------

def zone_of(x: float, y: float, c: dict) -> str:
    """Zone of a court position, with left/right taken from that player's own view facing the net."""
    depth = abs(y - court.NET_Y_M)
    band = "kitchen" if depth <= c["kitchen_zone_m"] else "baseline" if depth > c["baseline_zone_m"] else "transition"
    near_side = y < court.NET_Y_M
    left = x < 0 if near_side else x > 0
    return band + ("L" if left else "R")


def position_at(track: np.ndarray | None, t_ms: float, max_gap_ms: float) -> tuple[float, float] | None:
    """Interpolated court position at a time, or None when the nearest sample is too far away."""
    if track is None or len(track) == 0:
        return None
    times = track[:, 0]
    i = int(np.searchsorted(times, t_ms))
    if i == 0:
        return (float(track[0, 1]), float(track[0, 2])) if times[0] - t_ms <= max_gap_ms else None
    if i == len(track):
        return (float(track[-1, 1]), float(track[-1, 2])) if t_ms - times[-1] <= max_gap_ms else None
    t0, t1 = times[i - 1], times[i]
    if min(t_ms - t0, t1 - t_ms) > max_gap_ms:
        return None
    if t1 == t0 or t1 - t0 > 2 * max_gap_ms:   # across a gap: take the nearer sample, do not interpolate
        j = i - 1 if t_ms - t0 <= t1 - t_ms else i
        return float(track[j, 1]), float(track[j, 2])
    w = (t_ms - t0) / (t1 - t0)
    return float(track[i - 1, 1] + w * (track[i, 1] - track[i - 1, 1])), float(track[i - 1, 2] + w * (track[i, 2] - track[i - 1, 2]))


def wilson(successes: int, n: int, z: float = 1.645) -> tuple[float, float]:
    """Wilson score interval for a proportion (90% by default). (0, 1) when n is 0."""
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def pct(part: float, whole: float) -> float | None:
    return None if whole <= 0 else round(100.0 * part / whole, 1)


def rate(successes: int, n: int, min_sample: int) -> dict:
    lo, hi = wilson(successes, n)
    return {"value": pct(successes, n), "successes": successes, "n": n, "insufficient": n < min_sample,
            "interval": [round(100 * lo, 1), round(100 * hi, 1)] if n else None}


def other(team: str) -> str:
    return "them" if team == "us" else "us"


# ---------- per-rally facts (also the input to insight rules) ----------

@dataclass
class RallyFacts:
    rally: RallyRec
    number: int
    shots: list[ShotRec]
    server: str | None                      # team that served
    third_shot: str | None                  # class of the serving team's third shot
    kitchen: dict[str, bool | None]         # team -> established (None = could not be judged)
    contacts: list[tuple[str, str, str]]    # (team, zone, shot id) for located shots

    @property
    def n_shots(self) -> int:
        return len(self.shots)


def build_facts(data: MatchData, c: dict) -> list[RallyFacts]:
    team_of = {p.id: p.team for p in data.players}
    partners: dict[str, list[str]] = defaultdict(list)
    for p in data.players:
        partners[p.team].append(p.id)

    rallies = sorted(data.rallies, key=lambda r: (r.start_ms, r.id))
    by_rally: dict[str, list[ShotRec]] = defaultdict(list)
    for shot in data.shots:
        rid = shot.rally_id
        if rid is None:   # fall back to time containment
            rid = next((r.id for r in rallies if r.start_ms <= shot.t_ms <= r.end_ms), None)
        if rid is not None:
            by_rally[rid].append(shot)

    facts: list[RallyFacts] = []
    for number, rally in enumerate(rallies, start=1):
        shots = sorted(by_rally.get(rally.id, []), key=lambda s: (s.t_ms, s.id))
        first = shots[0] if shots else None
        server = team_of.get(first.player_id) if first is not None and first.shot_class == "serve" and first.player_id else None
        third = None
        if server and len(shots) >= 3 and team_of.get(shots[2].player_id or "") == server:
            third = shots[2].shot_class

        contacts: list[tuple[str, str, str]] = []
        for shot in shots:
            team = team_of.get(shot.player_id or "")
            if team is None:
                continue
            xy = shot.court_xy or position_at(data.positions.get(shot.player_id), shot.t_ms, c["position_gap_ms"])
            if xy is not None:
                contacts.append((team, zone_of(xy[0], xy[1], c), shot.id))

        kitchen: dict[str, bool | None] = {}
        for team in TEAMS:
            ids = partners.get(team, [])
            if len(ids) < (1 if data.singles else 2) or not shots:
                kitchen[team] = None
                continue
            judged, established = False, False
            for shot in shots[: c["kitchen_by_shot"]]:
                pts = [position_at(data.positions.get(pid), shot.t_ms, c["position_gap_ms"]) for pid in ids]
                if any(p is None for p in pts):
                    continue
                judged = True
                if all(abs(p[1] - court.NET_Y_M) <= c["kitchen_zone_m"] for p in pts):
                    established = True
                    break
            kitchen[team] = established if judged else None
        facts.append(RallyFacts(rally, number, shots, server, third, kitchen, contacts))
    return facts


# ---------- metric families ----------

def _match_flow(facts: list[RallyFacts], c: dict) -> dict:
    durations = [f.rally.end_ms - f.rally.start_ms for f in facts]
    shot_counts = [f.n_shots for f in facts if f.n_shots]
    margin, run, best_run, lead_changes, prev_sign = 0, 0, 0, 0, 0
    flow = []
    for f in facts:
        w = f.rally.winner
        margin += 1 if w == "us" else -1 if w == "them" else 0
        run = run + 1 if w == "us" else 0
        best_run = max(best_run, run)
        sign = (margin > 0) - (margin < 0)
        if sign and prev_sign and sign != prev_sign:
            lead_changes += 1
        prev_sign = sign or prev_sign
        flow.append({"rally_id": f.rally.id, "number": f.number, "game": f.rally.game, "winner": w, "margin": margin,
                     "start_ms": f.rally.start_ms})
    won = sum(1 for f in facts if f.rally.winner == "us")
    lost = sum(1 for f in facts if f.rally.winner == "them")
    return {
        "rally_count": len(facts), "won": won, "lost": lost, "unknown_winner": len(facts) - won - lost,
        "final_margin": margin, "longest_run": best_run, "lead_changes": lead_changes, "flow": flow,
        "duration_ms": None if not durations else {"mean": round(sum(durations) / len(durations)), "median": round(median(durations)),
                                                   "max": max(durations), "total": sum(durations)},
        "shots_per_rally": None if not shot_counts else {"mean": round(sum(shot_counts) / len(shot_counts), 1),
                                                         "median": median(shot_counts), "max": max(shot_counts)},
        "insufficient": len(facts) < c["min_sample"],
    }


def _distribution(shots: list[ShotRec]) -> dict:
    total = len(shots)
    rows = []
    for cls in SHOT_CLASSES:
        group = [s for s in shots if s.shot_class == cls]
        if not group and cls != "unknown":
            continue
        scored = [s.confidence for s in group if s.provenance == "model_candidate"]
        rows.append({"cls": cls, "count": len(group), "share": pct(len(group), total),
                     "avg_confidence": round(sum(scored) / len(scored), 2) if scored else None,
                     "verified": sum(1 for s in group if s.provenance in VERIFIED)})
    unknown = sum(1 for s in shots if s.shot_class == "unknown")
    return {"total": total, "rows": rows, "unknown": unknown, "unknown_share": pct(unknown, total),
            "verified": sum(1 for s in shots if s.provenance in VERIFIED)}


def _zones(facts: list[RallyFacts], c: dict) -> dict:
    out: dict = {}
    for team in TEAMS:
        out[team] = {}
        for outcome in ("all", "won", "lost"):
            counts: Counter = Counter()
            rallies = 0
            for f in facts:
                w = f.rally.winner
                if outcome == "won" and w != team or outcome == "lost" and w != other(team):
                    continue
                mine = [z for t, z, _ in f.contacts if t == team]
                if mine:
                    rallies += 1
                    counts.update(mine)
            n = sum(counts.values())
            out[team][outcome] = {"shares": {z: pct(counts[z], n) or 0.0 for z in ZONES}, "counts": {z: counts[z] for z in ZONES},
                                  "n_contacts": n, "n_rallies": rallies, "insufficient": n < 2 * c["min_sample"]}
    return out


def _occupancy(data: MatchData, facts: list[RallyFacts], c: dict) -> dict:
    cell = c["occupancy_cell_m"]
    cols = int(round((OCC_X[1] - OCC_X[0]) / cell))
    rows = int(round((OCC_Y[1] - OCC_Y[0]) / cell))
    spans = [(f.rally.start_ms, f.rally.end_ms) for f in facts]
    out = {"cell_m": cell, "x_range": list(OCC_X), "y_range": [OCC_Y[0], round(OCC_Y[1], 3)], "cols": cols, "rows": rows,
           "scope": "rallies" if spans else "whole video", "players": {}}
    for player in data.players:
        track = data.positions.get(player.id)
        if track is None or len(track) == 0:
            continue
        keep = np.ones(len(track), dtype=bool)
        if spans:
            keep = np.zeros(len(track), dtype=bool)
            for a, b in spans:
                keep |= (track[:, 0] >= a) & (track[:, 0] <= b)
        pts = track[keep]
        if len(pts) == 0:
            continue
        gx = np.floor((pts[:, 1] - OCC_X[0]) / cell).astype(int)
        gy = np.floor((pts[:, 2] - OCC_Y[0]) / cell).astype(int)
        inside = (gx >= 0) & (gx < cols) & (gy >= 0) & (gy < rows)
        grid = np.zeros((rows, cols), dtype=np.int64)
        np.add.at(grid, (gy[inside], gx[inside]), 1)
        total = int(grid.sum())
        if total == 0:
            continue
        depth = np.abs(pts[inside][:, 2] - court.NET_Y_M)
        out["players"][player.id] = {
            "samples": total, "outside": int((~inside).sum()), "insufficient": total < 50,
            "grid": [[round(float(v) / total, 4) for v in row] for row in grid],
            "kitchen_share": pct(int((depth <= c["kitchen_zone_m"]).sum()), total),
            "baseline_share": pct(int((depth > c["baseline_zone_m"]).sum()), total),
        }
    return out


def _spacing(data: MatchData, facts: list[RallyFacts], c: dict) -> dict:
    out = {}
    for team in TEAMS:
        ids = [p.id for p in data.players if p.team == team]
        dists = []
        if len(ids) == 2:
            for f in facts:
                for shot in f.shots:
                    a = position_at(data.positions.get(ids[0]), shot.t_ms, c["position_gap_ms"])
                    b = position_at(data.positions.get(ids[1]), shot.t_ms, c["position_gap_ms"])
                    if a is not None and b is not None:
                        dists.append(math.hypot(a[0] - b[0], a[1] - b[1]))
        out[team] = {"mean_m": round(sum(dists) / len(dists), 2) if dists else None, "n": len(dists), "insufficient": len(dists) < 20}
    return out


def _team_rates(facts: list[RallyFacts], c: dict) -> dict:
    m = c["min_sample"]
    out: dict = {}
    rallies_with_shots = sum(1 for f in facts if f.shots)
    for team in TEAMS:
        decided = [f for f in facts if f.rally.winner in TEAMS]
        serving = [f for f in decided if f.server == team]
        returning = [f for f in decided if f.server == other(team)]
        judged = [f for f in facts if f.kitchen.get(team) is not None]
        thirds = [f for f in facts if f.server == team and f.third_shot is not None]
        out[team] = {
            "rallies_won": {"value": sum(1 for f in facts if f.rally.winner == team), "n": len(decided), "insufficient": len(decided) < m},
            "serve_win_rate": rate(sum(1 for f in serving if f.rally.winner == team), len(serving), m),
            "return_win_rate": rate(sum(1 for f in returning if f.rally.winner == team), len(returning), m),
            "kitchen_established": rate(sum(1 for f in judged if f.kitchen[team]), len(judged), m),
            "third_shot_drop_share": rate(sum(1 for f in thirds if f.third_shot == "drop"), len(thirds), m),
            "error_ended": {"value": sum(1 for f in facts if f.rally.winner == other(team) and f.rally.ended_by == "error"),
                            "n": sum(1 for f in facts if f.rally.winner == other(team)),
                            "insufficient": sum(1 for f in facts if f.rally.ended_by != "unknown") < m},
            "rallies_with_shots": rallies_with_shots,
        }
    return out


def _head_to_head(rates: dict, dinks: dict) -> list[dict]:
    def row(metric_id: str, label: str, key: str, unit: str, better: str) -> dict:
        us, them = rates["us"][key], rates["them"][key]
        return {"id": metric_id, "label": label, "us": us["value"], "them": them["value"], "unit": unit, "better": better,
                "n_us": us["n"], "n_them": them["n"], "insufficient": bool(us["insufficient"] or them["insufficient"])}

    rows = [
        row("rallies_won", "Rallies won", "rallies_won", "", "high"),
        row("serve_win_rate", "Won when serving", "serve_win_rate", "%", "high"),
        row("return_win_rate", "Won when returning", "return_win_rate", "%", "high"),
        row("kitchen_established", "Kitchen line established", "kitchen_established", "%", "high"),
        row("third_shot_drop_share", "Third-shot drop share", "third_shot_drop_share", "%", "none"),
        {"id": "dinks_per_rally", "label": "Dinks per rally", "us": dinks["us"]["value"], "them": dinks["them"]["value"], "unit": "",
         "better": "none", "n_us": dinks["us"]["n"], "n_them": dinks["them"]["n"],
         "insufficient": bool(dinks["us"]["insufficient"] or dinks["them"]["insufficient"])},
        row("error_ended", "Rallies lost on an error", "error_ended", "", "low"),
    ]
    return rows


def compute(data: MatchData) -> tuple[dict, list[RallyFacts]]:
    """All match metrics. Returns the JSON-ready values and the per-rally facts the insight rules read."""
    c = glossary.constants()
    facts = build_facts(data, c)
    team_of = {p.id: p.team for p in data.players}
    in_rally = [s for f in facts for s in f.shots]
    flow = _match_flow(facts, c)

    by_team = {t: [s for s in in_rally if team_of.get(s.player_id or "") == t] for t in TEAMS}
    rallies_with_shots = sum(1 for f in facts if f.shots)
    # Rally shots (not serve or return) whose class nobody knows: when most are unknown, a dink count of 0 means "not typed", not "no dinks".
    play = [s for s in in_rally if s.shot_class not in ("serve", "return")]
    untyped = bool(play) and sum(1 for s in play if s.shot_class == "unknown") > len(play) / 2
    dinks = {t: {"value": round(sum(1 for s in by_team[t] if s.shot_class == "dink") / rallies_with_shots, 1) if rallies_with_shots else None,
                 "n": rallies_with_shots, "insufficient": rallies_with_shots < c["min_sample"] or untyped} for t in TEAMS}
    for t in data.teams_out_of_view:      # nobody saw them hit: not "no dinks"
        dinks[t] = {"value": None, "n": 0, "insufficient": True}
    rates = _team_rates(facts, c)

    by_length = {}
    for name, test in (("short", lambda n: 0 < n <= c["short_rally_shots"]), ("long", lambda n: n >= c["long_rally_shots"])):
        group = [f for f in facts if test(f.n_shots) and f.rally.winner in TEAMS]
        by_length[name] = rate(sum(1 for f in group if f.rally.winner == "us"), len(group), 8)

    hitter_of = {s.id: s.player_id for s in in_rally}
    players = []
    for p in data.players:
        mine = [s for s in in_rally if s.player_id == p.id]
        counts = Counter(s.shot_class for s in mine)
        zone_counts = Counter(z for f in facts for (_, z, sid) in f.contacts if hitter_of.get(sid) == p.id)
        players.append({"id": p.id, "roster_id": p.roster_id, "name": p.name, "team": p.team, "shots": len(mine),
                        "shot_counts": {cls: counts[cls] for cls in SHOT_CLASSES if counts[cls]},
                        "zone_counts": {z: zone_counts[z] for z in ZONES if zone_counts[z]},
                        "tracked": p.id in data.positions and len(data.positions[p.id]) > 0})

    located = sum(len(f.contacts) for f in facts)
    with_hitter = sum(1 for s in in_rally if s.player_id)
    values = {
        "metric_version": glossary.metric_version(),
        "sample": {
            "rallies": len(facts), "rallies_with_winner": flow["won"] + flow["lost"], "shots": len(in_rally),
            "shots_outside_rallies": len(data.shots) - len(in_rally), "shots_with_hitter": with_hitter, "shots_located": located,
            "shots_verified": sum(1 for s in in_rally if s.provenance in VERIFIED),
            "shots_corrected": sum(1 for s in in_rally if s.provenance == "coach_corrected"),
            "shots_model": sum(1 for s in in_rally if s.provenance == "model_candidate"),
            "rallies_model": sum(1 for f in facts if f.rally.provenance == "model_candidate"),
            "rallies_edited": sum(1 for f in facts if f.rally.provenance in VERIFIED),
        },
        "quality": {
            "calibration": data.calibration_quality, "camera_moved": data.camera_moved, "track_coverage": data.track_coverage,
            "players_tracked": sum(1 for p in data.players if p.id in data.positions and len(data.positions[p.id]) > 0),
            "needs_review": sum(1 for s in in_rally if s.annotation_status == "needs_review")
            + sum(1 for f in facts if f.rally.annotation_status == "needs_review"),
        },
        "match_flow": flow,
        "teams": rates,
        "dinks_per_rally": dinks,
        "head_to_head": _head_to_head(rates, dinks),
        "shot_distribution": {"all": _distribution(in_rally), "us": _distribution(by_team["us"]), "them": _distribution(by_team["them"])},
        "contact_zones": _zones(facts, c),
        "occupancy": _occupancy(data, facts, c),
        "partner_spacing": _spacing(data, facts, c),
        "win_rate_by_length": by_length,
        "players": players,
    }
    return values, facts
