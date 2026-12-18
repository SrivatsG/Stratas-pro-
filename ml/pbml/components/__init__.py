"""One module per pipeline component. Each exposes

    train(ctx)                                   -> summary dict (includes the checkpoint path)
    evaluate(ctx, checkpoint, split, purpose)    -> metric report, in the shape `pbml gates` reads
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

COMPONENTS = ("court_calibration", "player_detection", "player_tracking", "ball_tracking",
              "rally_segmentation", "contact_spotting", "shot_classification")


@dataclass
class RunContext:
    cfg: dict[str, Any]
    data_dir: Path
    split_file: Path
    out_dir: Path
    device: Any                 # torch.device
    logger: Any = None          # pbml.runlog.RunLogger
    lineage: dict | None = None
    resume: bool = False


def get(component: str):
    if component not in COMPONENTS:
        raise ValueError(f"unknown component {component!r}; choose from {', '.join(COMPONENTS)}")
    return import_module(f"pbml.components.{component}")
