"""The metric glossary (shared/metric_definitions/metrics.yaml): definitions for people, constants for code."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

from ..config import REPO_ROOT

REQUIRED_FIELDS = ("id", "name", "family", "definition", "formula", "requires", "caveats", "min_sample")
REQUIRED_CONSTANTS = ("kitchen_zone_m", "baseline_zone_m", "position_gap_ms", "kitchen_by_shot", "short_rally_shots",
                      "long_rally_shots", "min_sample", "occupancy_cell_m")


def glossary_path() -> Path:
    override = os.environ.get("PB_METRICS_FILE")
    return Path(override) if override else REPO_ROOT / "shared" / "metric_definitions" / "metrics.yaml"


@lru_cache(maxsize=1)
def load_glossary() -> dict:
    data = yaml.safe_load(glossary_path().read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "version" not in data:
        raise ValueError("metrics.yaml needs a top-level version")
    for name in REQUIRED_CONSTANTS:
        if name not in data.get("constants", {}):
            raise ValueError(f"metrics.yaml is missing the constant '{name}'")
    seen: set[str] = set()
    for metric in data.get("metrics", []):
        missing = [f for f in REQUIRED_FIELDS if f not in metric]
        if missing:
            raise ValueError(f"metric '{metric.get('id', '?')}' is missing {missing}")
        if metric["id"] in seen:
            raise ValueError(f"metric id '{metric['id']}' is defined twice")
        seen.add(metric["id"])
        metric["definition"] = " ".join(str(metric["definition"]).split())
        metric["caveats"] = " ".join(str(metric["caveats"]).split())
    return data


def metric_version() -> str:
    return load_glossary()["version"]


def constants() -> dict:
    return load_glossary()["constants"]


def definition(metric_id: str) -> dict:
    for metric in load_glossary()["metrics"]:
        if metric["id"] == metric_id:
            return metric
    raise KeyError(f"metric '{metric_id}' is not in the glossary")
