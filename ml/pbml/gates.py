"""Release gates: compare a metric report against the thresholds in a component config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

OPS = {">=": lambda v, t: v >= t, "<=": lambda v, t: v <= t, ">": lambda v, t: v > t, "<": lambda v, t: v < t}


@dataclass
class GateRow:
    metric: str
    op: str
    threshold: float
    value: float | None
    passed: bool
    note: str = ""


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def lookup(metrics: dict, dotted: str) -> Any:
    """'per_class.dink.recall' -> metrics['per_class']['dink']['recall']"""
    cur: Any = metrics
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def check_gates(metrics: dict, gates: dict[str, dict]) -> tuple[bool, list[GateRow]]:
    rows = []
    for name, rule in gates.items():
        op, thr = rule["op"], float(rule["value"])
        if op not in OPS:
            raise ValueError(f"unknown operator {op!r} for {name}")
        value = lookup(metrics, name)
        if value is None:
            rows.append(GateRow(name, op, thr, None, False, "missing from report"))
            continue
        rows.append(GateRow(name, op, thr, float(value), OPS[op](float(value), thr)))
    return all(r.passed for r in rows) and bool(rows), rows


def format_rows(rows: list[GateRow]) -> str:
    out = []
    for r in rows:
        val = "-" if r.value is None else f"{r.value:g}"
        out.append(f"{'PASS' if r.passed else 'FAIL'}  {r.metric:<32} {val:>10} {r.op} {r.threshold:g}  {r.note}".rstrip())
    return "\n".join(out)
