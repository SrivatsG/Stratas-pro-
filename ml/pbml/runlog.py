"""Run records: config loading, lineage and experiment logging.

Every run writes run.json and metrics.jsonl into its output folder, so it stays traceable
even without a tracking server. When MLflow is installed and enabled the same parameters,
metrics and files are logged there too.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

ML_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = ML_DIR / "configs"
DEFAULT_TRACKING_URI = "sqlite:///" + (ML_DIR / "mlflow.db").as_posix()
TRACKED_PACKAGES = ("pbml", "torch", "torchvision", "transformers", "supervision", "trackers", "lightgbm",
                    "scikit-learn", "opencv-python-headless", "numpy", "scipy", "mlflow")


# ---------- config ----------

_EXPONENT_FLOAT = re.compile(r"^[+-]?\d+(\.\d*)?[eE][+-]?\d+$")


def _numbers(value: Any) -> Any:
    """YAML reads `1e-4` (no decimal point) as text; turn such strings into floats, recursively."""
    if isinstance(value, str) and _EXPONENT_FLOAT.match(value.strip()):
        return float(value)
    if isinstance(value, dict):
        return {k: _numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_numbers(v) for v in value]
    return value


def load_config(component: str, path: Path | None = None, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load ml/configs/<component>.yaml (or `path`) and apply `a.b.c=value` overrides."""
    path = Path(path) if path else CONFIG_DIR / f"{component}.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} is not a mapping")
    if cfg.get("component") != component:
        raise ValueError(f"{path} is for component {cfg.get('component')!r}, not {component!r}")
    cfg = _numbers(copy.deepcopy(cfg))
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override {item!r} is not key=value")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            nxt = node.get(part)
            if nxt is None:
                nxt = node[part] = {}
            if not isinstance(nxt, dict):
                raise ValueError(f"override {item!r}: {part!r} is not a section")
            node = nxt
        node[parts[-1]] = _numbers(yaml.safe_load(raw))
    return cfg


def section(cfg: dict, name: str, defaults: dict[str, Any]) -> dict[str, Any]:
    """cfg[name] laid over `defaults`; unknown keys are an error so typos cannot hide."""
    given = cfg.get(name) or {}
    if not isinstance(given, dict):
        raise ValueError(f"config section {name!r} must be a mapping")
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise ValueError(f"unknown key(s) in config section {name!r}: {unknown}; allowed: {sorted(defaults)}")
    return {**defaults, **given}


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


# ---------- lineage ----------

def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=ML_DIR, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def lineage(cfg: dict, dataset_dir: Path | None, split_file: Path | None, seed: int | None) -> dict[str, Any]:
    """What is needed to trace a result back to code, config and data (FR-19)."""
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    status = _git("status", "--porcelain")
    info: dict[str, Any] = {
        "component": cfg.get("component"),
        "config_hash": config_hash(cfg),
        "code_commit": _git("rev-parse", "HEAD"),
        "code_dirty": bool(status) if status is not None else None,
        "seed": seed,
        "python": platform.python_version(),
        "packages": versions,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if dataset_dir is not None:
        info["dataset"] = Path(dataset_dir).name
        labels = Path(dataset_dir) / "labels.jsonl"
        if labels.exists():
            info["labels_sha256"] = file_sha256(labels)
    if split_file is not None and Path(split_file).exists():
        info["split_file"] = Path(split_file).name
        info["split_sha256"] = file_sha256(Path(split_file))
    return info


# ---------- logging ----------

def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def numeric_leaves(d: dict, prefix: str = "") -> dict[str, float]:
    """Flatten a nested metric report to the numeric values only (what a tracker can plot)."""
    out = {}
    for k, v in _flatten(d, prefix).items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if v == v and abs(v) != float("inf"):
            out[k] = float(v)
    return out


def _metric_key(key: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_-. /" else "_" for ch in key)[:240]


class RunLogger:
    def __init__(self, out_dir: Path, experiment: str, run_name: str, *, mlflow_enabled: bool = True,
                 tracking_uri: str | None = None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._metrics_path = self.out_dir / "metrics.jsonl"
        self._mlflow = None
        self.run_id: str | None = None
        if mlflow_enabled:
            try:
                import mlflow
            except ImportError:
                print("note: mlflow is not installed; logging to the run folder only", file=sys.stderr)
            else:
                uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
                mlflow.set_tracking_uri(uri or DEFAULT_TRACKING_URI)
                if not uri and mlflow.get_experiment_by_name(experiment) is None:
                    # local store: keep artifacts under ml/ no matter where the command is run from
                    mlflow.create_experiment(experiment, artifact_location=(ML_DIR / "mlartifacts" / experiment).as_uri())
                mlflow.set_experiment(experiment)
                run = mlflow.start_run(run_name=run_name)
                self._mlflow = mlflow
                self.run_id = run.info.run_id

    def log_params(self, params: dict) -> None:
        flat = {k: (v if isinstance(v, (int, float, bool)) or v is None else str(v)) for k, v in _flatten(params).items()}
        (self.out_dir / "run.json").write_text(json.dumps(params, indent=2, default=str) + "\n", encoding="utf-8")
        if self._mlflow:
            items = [(k[:240], str(v)[:480]) for k, v in flat.items()]
            for i in range(0, len(items), 90):
                self._mlflow.log_params(dict(items[i:i + 90]))

    def log_metrics(self, metrics: dict, step: int | None = None, prefix: str = "") -> None:
        flat = numeric_leaves(metrics, prefix)
        with open(self._metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, **flat}) + "\n")
        tracked = {_metric_key(k): v for k, v in flat.items() if "per_item." not in k}  # per-video rows stay in the run folder
        if self._mlflow and tracked:
            self._mlflow.log_metrics(tracked, step=step)

    def log_artifact(self, path: Path) -> None:
        if self._mlflow and Path(path).exists():
            self._mlflow.log_artifact(str(path))

    def set_tags(self, tags: dict) -> None:
        if self._mlflow:
            self._mlflow.set_tags({k: str(v)[:480] for k, v in tags.items()})

    def close(self, ok: bool = True) -> None:
        if self._mlflow:
            self._mlflow.end_run(status="FINISHED" if ok else "FAILED")
            self._mlflow = None


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
