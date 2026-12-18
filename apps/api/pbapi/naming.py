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

from . import identity
from .analytics import service as analytics
from .deps import audit
from .models import Correction, Event, Match, Rally, Track
from pbml import court

SERVE_VERSION = "serve-return-from-positions-0.1"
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
    cal = analytics.active_calibration(db, match.id)
    h = cal.homography if cal is not None and cal.homography and cal.quality in analytics.USABLE_CALIBRATION else None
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


def name_tracks(db: Session, match: Match, actor_id: str | None) -> dict:
    """Name every track not named by a person. Raises NamingError when the coach's own names are not ready."""
    players = [{"id": p.id, "team": p.team, "name": p.name} for p in match.players]
    if not players:
        raise NamingError("This match has no players to name. Add them in Details first.")
    rows, infos, h = load(db, match)
    if not rows:
        raise NamingError("There are no player tracks yet. They appear after the video has been processed.")
    seeds = {t.id: t.match_player_id for t in rows if t.assigned_by == "person" and t.match_player_id}
    missing = identity.missing_players(players, seeds)
    if missing:
        names = ", ".join(p["name"] for p in players if p["id"] in missing)
        raise NamingError(f"Name at least one track for every player first. Still missing: {names}.")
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
    for t in rows:
        d = decisions.get(t.id)
        if d is None:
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
    owner = {t.id: t.match_player_id for t in rows if t.match_player_id}
    serves = attribute_serve_return(db, match, infos, owner, players)
    summary = {"named": named, "to_check": to_check, "unnamed": unnamed, "from_person": len(seeds), "serves": serves,
               "version": identity.VERSION}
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
        if any(e.provenance != "model_candidate" or e.id in touched or e.annotation_status == "verified" for e in (serve, ret)):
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
    analytics.recompute(db, match)
    return n
