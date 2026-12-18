"""Match-level dataset splits.

- Whole matches (or source recordings) go to one split, never individual frames.
- Assignment is a stable hash of the group key, so adding matches never reshuffles old ones.
- Gold matches are frozen for release gates only; hold-out venues go straight to test.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .manifest import DatasetItem, eligible

SPLIT_USE = {"train": "train", "val": "eval", "test": "eval", "gold": "eval"}


def stable_bucket(key: str) -> float:
    """Deterministic value in [0, 1) for a group key."""
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) / 0x1_0000_0000


def assign_splits(items: Iterable[DatasetItem], ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
                  gold: Iterable[str] = (), holdout_venues: Iterable[str] = ()) -> dict[str, str]:
    """Returns item_id -> train | val | test | gold | excluded."""
    if abs(sum(ratios) - 1.0) > 1e-6 or any(r < 0 for r in ratios):
        raise ValueError("ratios must be non-negative and sum to 1")
    gold_set, holdout = set(gold), set(holdout_venues)
    out: dict[str, str] = {}
    for item in items:
        if item.match_id in gold_set or item.group in gold_set:
            split = "gold"
        elif item.venue and item.venue in holdout:
            split = "test"
        else:
            b = stable_bucket(item.group)
            split = "train" if b < ratios[0] else "val" if b < ratios[0] + ratios[1] else "test"
        out[item.item_id] = split if eligible(item, SPLIT_USE[split]) else "excluded"  # type: ignore[arg-type]
    return out


def check_leakage(items: Iterable[DatasetItem], assignment: dict[str, str]) -> list[str]:
    """Groups (matches / recordings) that appear in more than one active split."""
    seen: dict[str, set[str]] = defaultdict(set)
    for item in items:
        split = assignment.get(item.item_id, "excluded")
        if split != "excluded":
            seen[item.group].add(split)
    return sorted(g for g, s in seen.items() if len(s) > 1)


def read_gold(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def write_split_file(assignment: dict[str, str], path: Path, meta: dict | None = None) -> None:
    counts: dict[str, int] = defaultdict(int)
    for s in assignment.values():
        counts[s] += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta or {}, "counts": dict(sorted(counts.items())),
                                "assignment": dict(sorted(assignment.items()))}, indent=2) + "\n", encoding="utf-8")
