"""Insight rules.

Each rule compares two groups of rallies, and only speaks when both groups are large enough and
the difference is large enough. The wording is fixed by the rule and filled with numbers that this
code computed, so an insight can never claim more than its counts support. Every insight carries
the full card contract: claim, metric definition, sample, evidence rallies, confidence, caveats, version.
"""

from __future__ import annotations

from . import glossary
from .engine import TEAMS, MatchData, RallyFacts, wilson

RULES_VERSION = "insight-rules-0.1.0"
MAX_EVIDENCE = 4
ASSOCIATION = "Association only: it does not show that one caused the other."


def _level(a: tuple[int, int], b: tuple[int, int], cap: str | None = None) -> str:
    lo_a, hi_a = wilson(*a)
    lo_b, hi_b = wilson(*b)
    separated = lo_a > hi_b or lo_b > hi_a
    n = min(a[1], b[1])
    level = "high" if separated and n >= 30 else "medium" if separated and n >= 12 else "low"
    order = ["low", "medium", "high"]
    if cap and order.index(level) > order.index(cap):
        level = cap
    return level


def _spread(rallies: list[RallyFacts], k: int = MAX_EVIDENCE) -> list[RallyFacts]:
    """Up to k rallies, spread through the match rather than the first k."""
    if len(rallies) <= k:
        return rallies
    step = (len(rallies) - 1) / (k - 1)
    return [rallies[round(i * step)] for i in range(k)]


def _pct(s: int, n: int) -> int:
    return round(100 * s / n)


def _base_caveats(data: MatchData, facts: list[RallyFacts], positional: bool) -> list[str]:
    out = ["Single match."]
    shots = [s for f in facts for s in f.shots]
    model = sum(1 for s in shots if s.provenance == "model_candidate")
    if model:
        out.append(f"{model} of {len(shots)} shots are model candidates a coach has not verified.")
    if positional and data.calibration_quality != "good":
        out.append(f"Court calibration quality is {data.calibration_quality}, so positions are approximate.")
    unknown_winner = sum(1 for f in facts if f.rally.winner not in TEAMS)
    if unknown_winner:
        out.append(f"{unknown_winner} rallies have no recorded winner and are left out.")
    return out


def _insight(key: str, metric_id: str, statement: str, groups: list[RallyFacts], evidence: list[RallyFacts], confidence: str,
             caveats: list[str]) -> dict:
    metric = glossary.definition(metric_id)
    return {
        "key": key, "metric_id": metric_id, "statement": statement,
        "metric_definition": f"{metric['name']}: {metric['definition']}",
        "sample": {"matches": 1, "rallies": len(groups), "events": sum(f.n_shots for f in groups)},
        "evidence": {"rally_ids": [f.rally.id for f in _spread(evidence)], "rally_numbers": [f.number for f in _spread(evidence)]},
        "confidence": confidence, "caveats": " ".join(caveats),
        "generation_version": f"{RULES_VERSION} · {glossary.metric_version()}",
    }


def _two_groups(a: list[RallyFacts], b: list[RallyFacts], min_n: int, min_diff: float) -> tuple[int, int, int, int] | None:
    """(wins_a, n_a, wins_b, n_b) when both groups are big enough and their win rates differ enough."""
    if len(a) < min_n or len(b) < min_n:
        return None
    wa, wb = sum(1 for f in a if f.rally.winner == "us"), sum(1 for f in b if f.rally.winner == "us")
    if abs(wa / len(a) - wb / len(b)) * 100 < min_diff:
        return None
    return wa, len(a), wb, len(b)


def generate(data: MatchData, facts: list[RallyFacts]) -> list[dict]:
    decided = [f for f in facts if f.rally.winner in TEAMS]
    positional_cap = None if data.calibration_quality == "good" else "medium"
    out: list[dict] = []

    # 1. Kitchen line established vs not.
    yes = [f for f in decided if f.kitchen.get("us") is True]
    no = [f for f in decided if f.kitchen.get("us") is False]
    got = _two_groups(yes, no, 8, 15)
    if got:
        wa, na, wb, nb = got
        out.append(_insight(
            "kitchen_outcome", "kitchen_established",
            f"In rallies where {'our player' if data.singles else 'both of our players'} reached the kitchen line within the first five shots we won {_pct(wa, na)}% "
            f"({wa} of {na}); in rallies where they did not, {_pct(wb, nb)}% ({wb} of {nb}).",
            yes + no, [f for f in (no if wa / na > wb / nb else yes) if f.rally.winner == "them"],
            _level((wa, na), (wb, nb), positional_cap),
            _base_caveats(data, facts, True) + ["Arrival is checked only at shot contacts.", ASSOCIATION]))

    # 2. Where we made contact in rallies won vs lost.
    won = [f for f in decided if f.rally.winner == "us"]
    lost = [f for f in decided if f.rally.winner == "them"]
    cw = [z for f in won for t, z, _ in f.contacts if t == "us"]
    cl = [z for f in lost for t, z, _ in f.contacts if t == "us"]
    if len(cw) >= 30 and len(cl) >= 30:
        kw, kl = sum(1 for z in cw if z.startswith("kitchen")), sum(1 for z in cl if z.startswith("kitchen"))
        if abs(kw / len(cw) - kl / len(cl)) * 100 >= 10:
            out.append(_insight(
                "zone_shift", "contact_zone",
                f"In rallies we won, {_pct(kw, len(cw))}% of our located contacts came from the kitchen zones "
                f"({kw} of {len(cw)}); in rallies we lost, {_pct(kl, len(cl))}% ({kl} of {len(cl)}).",
                won + lost, lost if kw / len(cw) > kl / len(cl) else won,
                _level((kw, len(cw)), (kl, len(cl)), "medium"),
                _base_caveats(data, facts, True) + ["Contacts within one rally are not independent, so confidence is capped at medium.",
                                                    ASSOCIATION]))

    # 3. Third-shot choice when we serve.
    drops = [f for f in decided if f.server == "us" and f.third_shot == "drop"]
    drives = [f for f in decided if f.server == "us" and f.third_shot == "drive"]
    got = _two_groups(drops, drives, 6, 15)
    if got:
        wa, na, wb, nb = got
        out.append(_insight(
            "third_shot_choice", "third_shot_drop_share",
            f"When we served and played a third-shot drop we won {_pct(wa, na)}% of those rallies ({wa} of {na}); "
            f"with a third-shot drive, {_pct(wb, nb)}% ({wb} of {nb}).",
            drops + drives, [f for f in (drives if wa / na > wb / nb else drops) if f.rally.winner == "them"],
            _level((wa, na), (wb, nb)),
            _base_caveats(data, facts, False) + ["The choice of third shot depends on the return it answered.", ASSOCIATION]))

    # 4. Short vs long rallies.
    c = glossary.constants()
    short = [f for f in decided if 0 < f.n_shots <= c["short_rally_shots"]]
    long_ = [f for f in decided if f.n_shots >= c["long_rally_shots"]]
    got = _two_groups(short, long_, 8, 15)
    if got:
        wa, na, wb, nb = got
        out.append(_insight(
            "rally_length", "win_rate_by_length",
            f"We won {_pct(wa, na)}% of short rallies of {c['short_rally_shots']} shots or fewer ({wa} of {na}) and "
            f"{_pct(wb, nb)}% of long rallies of {c['long_rally_shots']} shots or more ({wb} of {nb}).",
            short + long_, [f for f in (long_ if wa / na > wb / nb else short) if f.rally.winner == "them"],
            _level((wa, na), (wb, nb)),
            _base_caveats(data, facts, False) + ["Rally length is partly a result of how the rally went.", ASSOCIATION]))

    # 5. Serving vs returning.
    serving = [f for f in decided if f.server == "us"]
    returning = [f for f in decided if f.server == "them"]
    got = _two_groups(serving, returning, 10, 15)
    if got:
        wa, na, wb, nb = got
        out.append(_insight(
            "serve_return_split", "serve_win_rate",
            f"We won {_pct(wa, na)}% of rallies when serving ({wa} of {na}) and {_pct(wb, nb)}% when returning ({wb} of {nb}).",
            serving + returning, [f for f in (returning if wa / na > wb / nb else serving) if f.rally.winner == "them"],
            _level((wa, na), (wb, nb)),
            _base_caveats(data, facts, False) + ["The returning team normally has the positional advantage in pickleball, "
                                                 "so some gap is expected."]))
    return out
