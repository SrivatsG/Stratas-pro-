"""Who served each rally, and who won it, from where the named players stand (doubles; singles is in `singles.py`).

At the serve, the receiving team has one player at the kitchen line and the returner deep; the
serving team stands deep. The serve goes diagonally, so the server is the serving player on the
other half of the court (left/right) from the returner.

Winners follow from the doubles serving order, with no ball tracking: if the other team serves the
next rally, the serving team lost (side out); if the same player serves again, the serving team won;
if the partner serves next, the serving team lost (second server). Nothing is inferred across a
long break (a new game or a missing rally), for the last rally, for a rally that starts before the
video, or where a person set the winner or it was read from the video (TAG_VIDEO). When the serve
already has a named hitter, that player is the server, whatever the positions say. Missing points (a rally the detector never found) make the
rally before it wrong, so every winner set here is tagged for checking and left out of the statistics
until a person confirms it (`guessed_winner`).

Checked on one recording (GP020273, Dec 2026): the serving team was found for 38 of 41 rallies and
the server for 25; the serving order it gives obeys the doubles rules and matched the frames looked
at (rallies 2, 10, 11). Winners for 22 of 41 rallies. No labelled score to measure against yet.
"""

from __future__ import annotations

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import Correction, Event, Match, MatchPlayer, Rally
from pbml import court
from pbml.components.audio_contacts import TAG_CUT_START

VERSION = "serving-order-0.1"
TAG_WINNER = "winner: from the serving order (check)"
TAG_VIDEO = "winner: read from the video (check)"   # set by watching the rally; the serving order does not override it
WINNER_TAGS = (TAG_WINNER, TAG_VIDEO)
KITCHEN_M = 4.0          # a receiving partner waits within this distance of the net
BEFORE_SERVE_MS = 600    # positions are taken as the median over this stretch before the serve
LONG_BREAK_MS = 30_000   # a gap this long between rallies may be a new game or a missed point


def guessed_winner(rally: Rally) -> bool:
    """The winner was worked out from the serving order and nobody has confirmed it, so it must not count."""
    return rally.winner is not None and TAG_WINNER in (rally.tags or [])


def _position(tracks: list, t_ms: int) -> np.ndarray | None:
    from .naming import _position as near
    samples = [p for p in (near(tracks, t_ms - k) for k in range(0, BEFORE_SERVE_MS + 1, 100)) if p is not None]
    return np.median(np.array(samples), axis=0) if samples else None


def serve_setup(team_of: dict[str, str], pos: dict[str, np.ndarray]) -> tuple[str | None, str | None, str | None]:
    """(serving team, server, returner) from player positions just before the serve; None where unclear."""
    depth = {pid: abs(float(xy[1]) - court.NET_Y_M) for pid, xy in pos.items()}
    teams = {t: [p for p in pos if team_of.get(p) == t] for t in ("us", "them")}
    close = {t: [p for p in ps if depth[p] < KITCHEN_M] for t, ps in teams.items()}
    serving = None
    if close["us"] and not close["them"]:
        serving = "them"
    elif close["them"] and not close["us"]:
        serving = "us"
    elif not close["us"] and not close["them"]:
        whole = [t for t in ("us", "them") if len(teams[t]) == 2]   # the receiving team always has someone at the kitchen
        if len(whole) == 1:
            serving = whole[0]
    if serving is None:
        return None, None, None
    receiving = "them" if serving == "us" else "us"
    deep = [p for p in teams[receiving] if depth[p] >= KITCHEN_M]
    returner = deep[0] if len(deep) == 1 else None
    server = None
    if returner is not None:
        diagonal = [p for p in teams[serving] if np.sign(pos[p][0]) == -np.sign(pos[returner][0]) != 0]
        server = diagonal[0] if len(diagonal) == 1 else None
    return serving, server, returner


def named_elsewhere(e: Event) -> bool:
    """The shot's hitter came from a person or from watching the video, not from this module or `naming`."""
    return e.actor_player_id is not None and "serv" not in (e.model_version or "")


def winner_from_order(serving: str | None, server: str | None, next_serving: str | None, next_server: str | None) -> str | None:
    """The rally's winner from who serves it and who serves the next one (doubles rules), or None if that does not say."""
    if not serving or not next_serving:
        return None
    other = "them" if serving == "us" else "us"
    if next_serving != serving:
        return other                                   # side out: the serving team lost
    if server and next_server:
        return serving if next_server == server else other   # same server: point won; partner: second server, point lost
    return None


def infer(db: Session, match: Match, infos: list, owner: dict[str, str]) -> dict:
    """Set serve / return hitters and rally winners that follow from the serving order. Returns counts."""
    if match.format == "singles":
        from . import singles

        return singles.infer(db, match)
    db.flush()
    players = list(db.execute(select(MatchPlayer).where(MatchPlayer.match_id == match.id)).scalars())
    team_of = {p.id: p.team for p in players}
    by_player = {p.id: [i for i in infos if owner.get(i.id) == p.id and i.court_xy is not None] for p in players}
    corrections = list(db.execute(select(Correction).where(Correction.match_id == match.id)).scalars())
    touched = {c.object_id for c in corrections}
    winner_by_person = {c.object_id for c in corrections if c.object_type == "rally" and c.field == "winner"}
    rallies = list(db.execute(select(Rally).where(Rally.match_id == match.id, Rally.deleted.is_(False)).order_by(Rally.start_ms)).scalars())

    setups = []
    hitters = 0
    for rally in rallies:
        shots = list(db.execute(select(Event).where(Event.rally_id == rally.id, Event.deleted.is_(False), Event.event_type == "shot")
                                .order_by(Event.timestamp_ms)).scalars())
        if not shots or TAG_CUT_START in (rally.tags or []):
            setups.append((rally, None, None, None))
            continue
        pos = {pid: xy for pid, trs in by_player.items() if trs and (xy := _position(trs, shots[0].timestamp_ms)) is not None}
        serving, server, returner = serve_setup(team_of, pos)
        if shots[0].shot_class == "serve" and named_elsewhere(shots[0]) and shots[0].actor_player_id in team_of:
            server = shots[0].actor_player_id
            if serving != team_of[server]:
                serving, returner = team_of[server], None
        setups.append((rally, serving, server, returner))
        for e, cls, who in ((shots[0], "serve", server), (shots[1] if len(shots) > 1 else None, "return", returner)):
            if (e is None or who is None or e.shot_class != cls or e.provenance != "model_candidate" or e.id in touched
                    or e.annotation_status == "verified" or e.actor_player_id == who or named_elsewhere(e)):
                continue
            e.actor_player_id = who
            e.model_version = f"{(e.model_version or 'unknown').split(' + ')[0]} + {VERSION}"
            e.original = {**(e.original or {}), "actor_player_id": who}
            hitters += 1

    winners = 0
    for k, (rally, serving, server, _) in enumerate(setups):
        known = rally.winner is not None and not guessed_winner(rally)      # confirmed, set by hand or read from the video
        if known or rally.id in winner_by_person:
            continue
        new = None
        if k + 1 < len(setups) and serving:
            nxt, serving2, server2, _ = setups[k + 1]
            if nxt.start_ms - rally.end_ms <= LONG_BREAK_MS:
                new = winner_from_order(serving, server, serving2, server2)
        tags = [t for t in (rally.tags or []) if t != TAG_WINNER]
        if new is not None:
            if rally.winner != new or TAG_WINNER not in (rally.tags or []):
                winners += 1
            rally.winner = new
            rally.tags = tags + [TAG_WINNER]
        elif TAG_WINNER in (rally.tags or []):
            rally.winner = None          # an earlier guess that no longer follows
            rally.tags = tags
    return {"serving_found": sum(1 for s in setups if s[1]), "servers_found": sum(1 for s in setups if s[2]),
            "hitters_set": hitters, "winners_set": sum(1 for s in setups if TAG_WINNER in (s[0].tags or [])), "winners_changed": winners}
