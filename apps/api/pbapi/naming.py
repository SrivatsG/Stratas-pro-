"""Naming tracks in the database: a coach names each player once, the rest follows (`pbapi.identity`).

Rules for what is stored:
  - a track a person named (`assigned_by = "person"`) is never changed here;
  - every other track is (re)named on each run: `assigned_by = "auto"` with a confidence and a reason,
    or left unnamed when it looks like none of the players or no player can take it;
  - after naming, the first two sound- or model-detected shots of each rally become the serve and the
    return, with the server and returner read from where the players stand (see `attribute_serve_return`).
"""

from __future__ import annotations

import json

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, undefer

from . import identity, serving
from .analytics import service as analytics
from .deps import audit
from .models import Correction, Event, Match, Rally, Track
from pbml import court
from pbml.components.audio_contacts import TAG_CUT_START

SERVE_VERSION = "serve-return-from-positions-0.1"
ORDER_VERSION = "serve-return-from-order-0.1"
# A serve crosses the court, bounces and is returned: on one recording (GP020273) the first two hits of
# 35 of 41 checked rallies were 0.8-2.2 s apart. Closer than that, one of the two sounds is usually a
# bounce; further apart, the return was too quiet to hear and the second sound is a later shot.
RETURN_AFTER_SERVE_MS = (800, 2200)
KITCHEN_DEPTH = 3.0      # m from the net: the returner's partner waits at the kitchen line
DEEP = 5.0               # m from the net: server, server's partner and returner start near their baselines
POSITION_TOLERANCE_MS = 400


class NamingError(Exception):
    """Naming cannot run yet; the message says what the coach should do."""


def _clock(ms: int) -> str:
    return f"{ms // 60000}:{(ms % 60000) // 1000:02d}"


def load(db: Session, match: Match) -> tuple[list[Track], list[identity.TrackInfo], list | None]:
    rows = list(db.execute(select(Track).where(Track.match_id == match.id).options(undefer(Track.points), undefer(Track.appearance))
                           .order_by(Track.start_ms)).scalars())
    h = analytics.trusted_homography(db, match)
    infos = identity.prepare([{"id": t.id, "label": t.label, "points": t.points, "appearance": t.appearance} for t in rows], h)
    return rows, infos, h


def person_clash(db: Session, track: Track, player_id: str) -> Track | None:
    """Another track a person gave to this player that is on screen at the same time, somewhere else."""
    rows, infos, _ = load(db, db.get(Match, track.match_id))
    by_id = {i.id: i for i in infos}
    me = by_id.get(track.id)
    for t in rows:
        if t.id == track.id or t.match_player_id != player_id or t.assigned_by != "person" or me is None or t.id not in by_id:
            continue
        if identity.apart_ms(me, by_id[t.id])[0] > identity.OVERLAP_ALLOWED_MS:
            return t
    return None


def clear_auto_clashes(db: Session, track: Track, player_id: str) -> int:
    """Unname automatically named tracks of this player that would now put them in two places at once."""
    rows, infos, _ = load(db, db.get(Match, track.match_id))
    by_id = {i.id: i for i in infos}
    me, cleared = by_id.get(track.id), 0
    for t in rows:
        if t.id != track.id and t.match_player_id == player_id and t.assigned_by == "auto" and me is not None and t.id in by_id:
            if identity.apart_ms(me, by_id[t.id])[0] > identity.OVERLAP_ALLOWED_MS:
                t.match_player_id, t.assigned_by, t.assign_confidence, t.assign_reason = None, None, None, None
                cleared += 1
    return cleared


def _divide(db: Session, t: Track, pieces: list[tuple[list, dict | None]], taken: set[str]) -> list[Track]:
    """Store a track as several rows, one per piece. The first piece keeps the row, the others are labelled "12.2", "12.3"..."""
    n_all, cover, base, out = max(1, t.n_points), t.coverage, t.label.split(".")[0], []
    for i, (points, appearance) in enumerate(pieces):
        row = t
        if i:
            label = next(f"{base}.{s}" for s in range(2, 10_000) if f"{base}.{s}" not in taken)
            taken.add(label)
            row = Track(match_id=t.match_id, run_id=t.run_id, label=label, model_version=t.model_version)
            db.add(row)
        row.points, row.appearance = points, appearance
        row.start_ms, row.end_ms, row.n_points = int(points[0][0]), int(points[-1][0]), len(points)
        row.mean_confidence = round(float(np.mean([p[5] if len(p) > 5 else 0.0 for p in points])), 3)
        row.coverage = round(cover * len(points) / n_all, 4)
        out.append(row)
    return out


def cut_mixed_tracks(db: Session, match: Match) -> int:
    """Split every track that moves on to another of the four players (judged by clothing), so each piece can be named.

    The first piece keeps the row. A name a person gave stays on the longest piece that looks like that player;
    the other pieces are named automatically. Returns how many cuts were made."""
    rows, infos, _ = load(db, match)
    seeds = {t.id: t.match_player_id for t in rows if t.assigned_by == "person" and t.match_player_id}
    looks = identity.looks_of(infos, seeds)
    if len(looks) < len(match.players):
        return 0
    taken = {t.label for t in rows}
    by_id, cuts = {t.id: t for t in rows}, 0
    for info in infos:
        changes = identity.person_changes(info, looks)
        if not changes:
            continue
        t = by_id[info.id]
        pieces = identity.cut(t.points, t.appearance, [when for when, _ in changes[1:]])
        if len(pieces) != len(changes):
            continue
        named = t.match_player_id if t.assigned_by == "person" else None
        keeper = max((i for i, (_, pid) in enumerate(changes) if pid == named), key=lambda i: len(pieces[i][0]), default=None)
        for i, row in enumerate(_divide(db, t, pieces, taken)):
            keep = named is not None and i == keeper
            row.match_player_id, row.assigned_by = (named, "person") if keep else (None, None)
            row.assign_confidence, row.assign_reason = None, None
        cuts += len(pieces) - 1
    db.flush()
    return cuts


def name_tracks(db: Session, match: Match, actor_id: str | None) -> dict:
    """Name every track not named by a person. Raises NamingError when the coach's own names are not ready."""
    players = [{"id": p.id, "team": p.team, "name": p.name} for p in match.players]
    if not players:
        raise NamingError("This match has no players to name. Add them in Details first.")
    rows, infos, h = load(db, match)
    if not rows:
        raise NamingError("There are no player tracks yet. They appear after the video has been processed.")
    seeds = {t.id: t.match_player_id for t in rows if t.assigned_by == "person" and t.match_player_id}
    # only the players in the picture need a name; anyone a person did name was evidently there
    seen = {p.id for p in match.players_in_view} | set(seeds.values())
    players = [p for p in players if p["id"] in seen]
    missing = identity.missing_players(players, seeds)
    if missing:
        names = ", ".join(p["name"] for p in players if p["id"] in missing)
        raise NamingError(f"Name at least one track for every player first. Still missing: {names}. "
                          "If someone is never in the picture, say so under \"What the camera sees\".")
    # before looking for clashes: a named track that follows two people would clash with itself further on
    cuts = cut_mixed_tracks(db, match)
    if cuts:
        rows, infos, h = load(db, match)
        seeds = {t.id: t.match_player_id for t in rows if t.assigned_by == "person" and t.match_player_id}
    clashes = identity.clashes(infos, seeds)
    if clashes:
        name = {p["id"]: p["name"] for p in players}
        c = clashes[0]
        more = f" ({len(clashes) - 1} more like this)" if len(clashes) > 1 else ""
        raise NamingError(f"{name[c['player_id']]} is named on #{c['a_label']} and #{c['b_label']}, which are on screen together in "
                          f"different places ({_clock(c['from_ms'])}–{_clock(c['to_ms'])}). Change one of them first{more}.")
    if not any(i.appearance is not None for i in infos):
        raise NamingError("These tracks have no clothing description yet. Process the video again, then name the players.")

    decisions = identity.assign(infos, players, seeds)
    named = to_check = unnamed = 0
    taken = {t.label for t in rows}
    for t in rows:
        d = decisions.get(t.id)
        if d is None:
            continue
        if d.player_id and d.lost:
            # a stronger track is this player for part of this one: that part stays unnamed
            pieces = identity.cut(t.points, t.appearance, sorted({edge for a, b in d.lost for edge in (a - 1, b)}))
            for row in _divide(db, t, pieces, taken):
                middle = row.points[len(row.points) // 2][0]
                gone = any(a <= middle <= b for a, b in d.lost)
                row.match_player_id = None if gone else d.player_id
                row.assigned_by = None if gone else "auto"
                row.assign_confidence = None if gone else d.confidence
                row.assign_reason = ("another track is this player at that time" if gone else d.reason)[:200]
            cuts += len(pieces) - 1
            named += 1
            to_check += d.confidence < identity.CHECK_BELOW
            continue
        t.match_player_id = d.player_id
        t.assigned_by = "auto" if d.player_id else None
        t.assign_confidence = d.confidence if d.player_id else None
        t.assign_reason = d.reason[:200]
        if d.player_id:
            named += 1
            to_check += d.confidence < identity.CHECK_BELOW
        else:
            unnamed += 1
    db.flush()
    if cuts:
        rows, infos, h = load(db, match)
    owner = {t.id: t.match_player_id for t in rows if t.match_player_id}
    serve_return_from_order(db, match)
    serves = attribute_serve_return(db, match, infos, owner, players)
    order = serving.infer(db, match, infos, owner)
    summary = {"named": named, "to_check": to_check, "unnamed": unnamed, "from_person": len(seeds), "cuts": cuts, "serves": serves,
               "serving_found": order["serving_found"], "winners": order["winners_set"], "version": identity.VERSION}
    audit(db, workspace_id=match.workspace_id, actor_id=actor_id, action="tracks.named", object_type="match", object_id=match.id,
          match_id=match.id, detail=summary)
    analytics.recompute(db, match)
    return summary


def _position(player_tracks: list[identity.TrackInfo], t_ms: int) -> np.ndarray | None:
    best, gap = None, POSITION_TOLERANCE_MS + 1
    for tr in player_tracks:
        if tr.court_xy is None or t_ms < tr.start - POSITION_TOLERANCE_MS or t_ms > tr.end + POSITION_TOLERANCE_MS:
            continue
        k = int(np.argmin(np.abs(tr.court_xy[:, 0] - t_ms)))
        g = abs(tr.court_xy[k, 0] - t_ms)
        if g < gap:
            best, gap = tr.court_xy[k, 1:], g
    return best


def attribute_serve_return(db: Session, match: Match, infos: list[identity.TrackInfo], owner: dict[str, str], players: list[dict]) -> int:
    """Mark the first two machine-found shots of each rally as serve and return, with their hitters.

    At the return, the receiving team has its returner deep and its partner at the kitchen line, while
    the serving team stands deep. The serve crosses the court diagonally, so the server is the serving
    player on the opposite side (left/right) of the centre line from the returner. Rallies where the
    positions do not show that pattern clearly are left alone, as is anything a person has touched."""
    by_player: dict[str, list[identity.TrackInfo]] = {p["id"]: [] for p in players}
    for i in infos:
        if owner.get(i.id) in by_player:
            by_player[owner[i.id]].append(i)
    if not any(tr.court_xy is not None for trs in by_player.values() for tr in trs):
        return 0
    team = {p["id"]: p["team"] for p in players}
    touched = {c.object_id for c in db.execute(select(Correction).where(Correction.match_id == match.id)).scalars()}
    done = 0
    rallies = db.execute(select(Rally).where(Rally.match_id == match.id, Rally.deleted.is_(False)).order_by(Rally.start_ms)).scalars()
    for rally in rallies:
        shots = list(db.execute(select(Event).where(Event.rally_id == rally.id, Event.deleted.is_(False), Event.event_type == "shot")
                                .order_by(Event.timestamp_ms)).scalars())
        if len(shots) < 2:
            continue
        serve, ret = shots[0], shots[1]
        if any(e.provenance != "model_candidate" or e.id in touched or e.annotation_status == "verified"
               or serving.named_elsewhere(e) for e in (serve, ret)):
            continue
        at_ret = {pid: _position(trs, ret.timestamp_ms) for pid, trs in by_player.items()}
        at_serve = {pid: _position(trs, serve.timestamp_ms) for pid, trs in by_player.items()}
        if any(v is None for v in at_ret.values()) or any(v is None for v in at_serve.values()):
            continue
        found = serve_and_return(team, at_serve, at_ret)
        if found is None:
            continue
        server, returner = found
        for e, cls, pid in ((serve, "serve", server), (ret, "return", returner)):
            e.shot_class, e.actor_player_id = cls, pid
            e.confidence = min(e.confidence, 0.55)
            e.annotation_status = "needs_review"
            e.model_version = f"{(e.model_version or 'unknown').split(' + ')[0]} + {SERVE_VERSION}"
            e.original = {**(e.original or {}), "shot_class": cls, "actor_player_id": pid}
        done += 1
    return done


def serve_return_from_order(db: Session, match: Match) -> int:
    """Type the first shot of each rally as the serve and the second as the return, from their order alone.

    Needs no player names, so it works before anyone is named; the hitter stays unknown until
    attribute_serve_return() can place the players. Left alone: rallies cut off at the start of the
    video (they do not begin with a serve), a first gap that does not fit a serve and its return (the
    return only, when it is too long), and any shot a person verified, corrected or touched.
    Returns the number of shots typed."""
    db.flush()   # sessions do not autoflush: shots just re-attached to new rally boundaries must be visible to the queries below
    touched = {c.object_id for c in db.execute(select(Correction).where(Correction.match_id == match.id)).scalars()}

    def machine(e: Event) -> bool:
        return (e.provenance == "model_candidate" and e.id not in touched and e.annotation_status != "verified"
                and e.shot_class in ("unknown", "serve", "return"))

    typed = 0
    keep: set[str] = set()
    rallies = db.execute(select(Rally).where(Rally.match_id == match.id, Rally.deleted.is_(False))).scalars()
    for rally in rallies:
        if TAG_CUT_START in (rally.tags or []):
            continue
        shots = list(db.execute(select(Event).where(Event.rally_id == rally.id, Event.deleted.is_(False), Event.event_type == "shot")
                                .order_by(Event.timestamp_ms)).scalars())
        if len(shots) < 2:
            continue   # a rally is at least a serve and a return; one sound alone says too little
        gap = shots[1].timestamp_ms - shots[0].timestamp_ms
        if gap < RETURN_AFTER_SERVE_MS[0]:
            continue   # one of the first two sounds is probably a bounce: which one is the serve is unclear
        wanted = [(shots[0], "serve")]
        if gap <= RETURN_AFTER_SERVE_MS[1]:
            wanted.append((shots[1], "return"))
        for e, cls in wanted:
            if not machine(e):
                continue
            keep.add(e.id)
            if e.shot_class == cls:
                continue
            e.shot_class = cls
            e.confidence = min(e.confidence, 0.5)
            e.annotation_status = "needs_review"
            e.model_version = f"{(e.model_version or 'unknown').split(' + ')[0]} + {ORDER_VERSION}"
            e.original = {**(e.original or {}), "shot_class": cls}
            typed += 1
    # an earlier guess of this rule that no longer sits first or second in a rally (boundaries moved) goes back to unknown
    for e in db.execute(select(Event).where(Event.match_id == match.id, Event.deleted.is_(False),
                                            Event.model_version.like(f"%{ORDER_VERSION}"))).scalars():
        if e.id not in keep and machine(e) and e.shot_class != "unknown":
            e.shot_class = "unknown"
            e.original = {**(e.original or {}), "shot_class": "unknown"}
    return typed


def serve_and_return(team: dict[str, str], at_serve: dict[str, np.ndarray], at_ret: dict[str, np.ndarray]) -> tuple[str, str] | None:
    """(server, returner) from court positions (x across, y along; metres) at the first two shots, or None if unclear."""
    depth = {pid: abs(float(xy[1]) - court.NET_Y_M) for pid, xy in at_ret.items()}
    receiving = None
    for side in set(team.values()):
        mine = [pid for pid in team if team[pid] == side]
        if len(mine) != 2:
            return None
        a, b = sorted(mine, key=lambda pid: depth[pid])
        if depth[a] < KITCHEN_DEPTH and depth[b] > DEEP:
            if receiving is not None:
                return None          # both teams look like receivers: not a serve
            receiving = (side, b)
    if receiving is None:
        return None
    side, returner = receiving
    servers = [pid for pid in team if team[pid] != side]
    if len(servers) != 2 or any(abs(float(at_serve[pid][1]) - court.NET_Y_M) < DEEP for pid in servers):
        return None
    rx = float(at_ret[returner][0])
    if abs(rx) < 0.3:
        return None
    # the serve crosses diagonally: the server stands on the other side of the centre line from the returner
    diagonal = [pid for pid in servers if float(at_serve[pid][0]) * rx < 0 and abs(float(at_serve[pid][0])) >= 0.3]
    if len(diagonal) != 1:
        return None
    if (float(at_serve[diagonal[0]][1]) - court.NET_Y_M) * (float(at_ret[returner][1]) - court.NET_Y_M) >= 0:
        return None              # server and returner must be at opposite ends
    return diagonal[0], returner


def clear_names(db: Session, match: Match, user_id: str) -> int:
    """Remove every name (a person's and automatic ones), recording a correction for each a person had given."""
    n = 0
    for t in db.execute(select(Track).where(Track.match_id == match.id, Track.match_player_id.is_not(None))).scalars():
        if t.assigned_by == "person":
            db.add(Correction(workspace_id=match.workspace_id, match_id=match.id, object_type="track", object_id=t.id,
                              field="match_player_id", original_value=json.dumps(t.match_player_id), corrected_value=json.dumps(None),
                              reason="cleared all names", user_id=user_id, guideline_version="handbook-0.1"))
        t.match_player_id, t.assigned_by, t.assign_confidence, t.assign_reason = None, None, None, None
        n += 1
    audit(db, workspace_id=match.workspace_id, actor_id=user_id, action="tracks.cleared", object_type="match", object_id=match.id,
          match_id=match.id, detail={"cleared": n})
    refresh_rally_inferences(db, match)   # hitters and winners that came from the names no longer follow
    analytics.recompute(db, match)
    return n


def refresh_rally_inferences(db: Session, match: Match) -> None:
    """After rallies, shots or names change: serve / return by order, then hitters and winners from the serving order."""
    serve_return_from_order(db, match)
    rows, infos, _ = load(db, match)
    owner = {t.id: t.match_player_id for t in rows if t.match_player_id}
    serving.infer(db, match, infos, owner)
