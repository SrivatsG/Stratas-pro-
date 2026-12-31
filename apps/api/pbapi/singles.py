"""Singles: who served, who won and who hit each shot, from the rules of the game.

Two rules carry it, under side-out and rally scoring alike:
- whoever wins a rally serves the next one, so a known winner gives the next server and a known server
  gives the winner before it;
- the two players hit in turn, so the server fixes the hitter of every shot after it.

This needs no court positions, calibration or named tracks. What it does need is a start: a winner or a
server set by a person. Nothing is inferred across a long break or a change of game (either player may
serve first), for the server of a rally that starts before the video, or past a gap between two shots
that does not fit one shot answering another: a missed or extra sound would swap the hitters of
everything after it. A hitter set by a person further on picks the order up again.

Winners set here are tagged for checking, as in doubles. The gap limits come from how long a ball takes
to cross the court, not from measurement: no singles match with a labelled score has been checked yet.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from pbml.components.audio_contacts import TAG_CUT_START

from .models import Correction, Event, Match, Rally

VERSION = "serving-singles-0.1"
TURN_MS = (450, 2400)     # one shot answers another within this time; outside it a sound was missed or added
TAG_DISAGREE = "check: this server did not win the rally before (a point may be missing)"


@dataclass
class RallyRow:
    """One rally as a person left it: teams, not player ids (each team is one player)."""
    server: str | None = None       # known because a person set the hitter of the serve or return
    winner: str | None = None       # known because a person set it, or it was read from the video
    follows: bool = False           # the rally before it is the previous point of the same game


def other(team: str) -> str:
    return "them" if team == "us" else "us"


def follow_the_serve(rows: list[RallyRow]) -> list[tuple[str | None, str | None, bool]]:
    """(server, winner, disagrees) per rally, filling in what follows from the neighbours. Known values stay."""
    servers = [r.server for r in rows]
    winners = [r.winner for r in rows]
    disagrees = [False] * len(rows)
    for k in range(1, len(rows)):
        if not rows[k].follows:
            continue
        if servers[k] is None:
            servers[k] = winners[k - 1]
        elif winners[k - 1] is None:
            winners[k - 1] = servers[k]
        else:
            disagrees[k] = servers[k] != winners[k - 1]
    return list(zip(servers, winners, disagrees))


def take_turns(server: str | None, times: list[int], known: list[str | None]) -> list[str | None]:
    """The team hitting each shot. `known`: hitters a person set. None where the order cannot be trusted."""
    out: list[str | None] = []
    turn = server
    for i, t in enumerate(times):
        if i and turn is not None:
            turn = other(turn) if TURN_MS[0] <= t - times[i - 1] <= TURN_MS[1] else None
        turn = known[i] or turn
        out.append(turn)
    return out


def infer(db: Session, match: Match) -> dict:
    """Fill in servers, hitters and winners for a singles match. Returns the same counts as `serving.infer`."""
    from .serving import LONG_BREAK_MS, TAG_WINNER, named_elsewhere

    db.flush()
    player = {p.team: p.id for p in match.players}
    team = {p.id: p.team for p in match.players}
    by_person = {c.object_id for c in db.execute(select(Correction).where(
        Correction.match_id == match.id, Correction.object_type == "shot_event", Correction.field == "actor_player_id")).scalars()}

    def set_by_person(e: Event) -> bool:
        """A person said who hit this shot (or that nobody can tell), or confirmed it as shown. A shot added by
        hand with the hitter left blank is open, and stays open once this module has filled it in."""
        added = e.provenance == "human_label" and e.actor_player_id is not None and VERSION not in (e.model_version or "")
        return e.id in by_person or added or e.provenance == "coach_verified" or named_elsewhere(e)

    winner_by_person = {c.object_id for c in db.execute(select(Correction).where(
        Correction.match_id == match.id, Correction.object_type == "rally", Correction.field == "winner")).scalars()}
    rallies = list(db.execute(select(Rally).where(Rally.match_id == match.id, Rally.deleted.is_(False)).order_by(Rally.start_ms)).scalars())
    shots: dict[str, list[Event]] = {r.id: [] for r in rallies}
    for e in db.execute(select(Event).where(Event.match_id == match.id, Event.deleted.is_(False), Event.event_type == "shot")
                        .order_by(Event.timestamp_ms)).scalars():
        if e.rally_id in shots:
            shots[e.rally_id].append(e)
    known = {r.id: [team.get(e.actor_player_id or "") if set_by_person(e) else None for e in shots[r.id]] for r in rallies}

    rows = []
    for k, r in enumerate(rallies):
        row = RallyRow(winner=r.winner if TAG_WINNER not in (r.tags or []) else None)
        if TAG_CUT_START not in (r.tags or []):
            first = list(zip(shots[r.id], known[r.id]))[:2]
            if first and first[0][1]:
                row.server = first[0][1]
            elif len(first) == 2 and first[1][1] and first[1][0].shot_class == "return":
                row.server = other(first[1][1])
        if k:
            before = rallies[k - 1]
            new_game = before.game is not None and r.game is not None and before.game != r.game
            row.follows = r.start_ms - before.end_ms <= LONG_BREAK_MS and not new_game
        rows.append(row)

    counts = {"serving_found": 0, "servers_found": 0, "hitters_set": 0, "winners_set": 0, "winners_changed": 0}
    for r, row, (server, winner, disagrees) in zip(rallies, rows, follow_the_serve(rows)):
        tags = [t for t in (r.tags or []) if t not in (TAG_WINNER, TAG_DISAGREE)]
        if disagrees:
            tags.append(TAG_DISAGREE)
        if row.winner is None and r.id not in winner_by_person:      # "not recorded", when a person chose it, stays
            if winner is not None:
                tags.append(TAG_WINNER)
                counts["winners_set"] += 1
            if winner != r.winner:
                counts["winners_changed"] += 1
                r.winner = winner
        if tags != (r.tags or []):
            r.tags = tags
        if server:
            counts["serving_found"] += 1
            counts["servers_found"] += 1
        cut = TAG_CUT_START in (r.tags or [])       # the first sound is not the serve: only a person's hitter can start the order
        turns = take_turns(None if cut else server, [e.timestamp_ms for e in shots[r.id]], known[r.id])
        for e, side in zip(shots[r.id], turns):
            if set_by_person(e):
                continue
            who = player[side] if side else None
            ours = VERSION in (e.model_version or "")
            if who == e.actor_player_id or (who is None and not ours):
                continue
            e.actor_player_id = who
            if who and not ours:
                e.model_version = f"{(e.model_version or 'unknown').split(' + ')[0]} + {VERSION}"
            counts["hitters_set"] += 1 if who else 0
    return counts
