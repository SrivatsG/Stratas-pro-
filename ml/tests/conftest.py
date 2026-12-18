"""Shared fixtures. Tests that train real models are marked `slow` and only run with --runslow."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="also run the tests that train real models")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="trains a real model; run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def _splits(n_train: int, n_val: int, n_gold: int) -> dict[str, str]:
    names = ["train"] * n_train + ["val"] * n_val + ["gold"] * n_gold
    return {f"m{i:02d}": s for i, s in enumerate(names)}


@pytest.fixture(scope="session")
def torch_or_skip():
    return pytest.importorskip("torch", reason="needs the train extra: pip install -e ml[train]")


@pytest.fixture(scope="session")
def timeline_data(tmp_path_factory, torch_or_skip):
    import synth

    root = tmp_path_factory.mktemp("timeline")
    return root, synth.make_timeline_dataset(root, _splits(8, 3, 3), n_rallies=6)


@pytest.fixture(scope="session")
def clip_data(tmp_path_factory, torch_or_skip):
    import synth

    root = tmp_path_factory.mktemp("clips")
    return root, synth.make_clip_dataset(root, _splits(2, 1, 1), clips_per_item=2, n_frames=30)


@pytest.fixture(scope="session")
def court_data(tmp_path_factory, torch_or_skip):
    import synth

    root = tmp_path_factory.mktemp("court")
    return root, synth.make_court_dataset(root, _splits(10, 3, 2), frames_per_item=5)


@pytest.fixture(scope="session")
def detection_data(tmp_path_factory, torch_or_skip):
    import synth

    root = tmp_path_factory.mktemp("players")
    return root, synth.make_detection_dataset(root, _splits(12, 3, 2), frames_per_item=6)


@pytest.fixture
def make_ctx(tmp_path, torch_or_skip):
    """Build a RunContext for a component on a dataset, logging to a temp run folder."""
    def build(component: str, data: tuple[Path, Path], cfg: dict | None = None, device: str = "cpu"):
        import torch

        from pbml.components import RunContext
        from pbml.runlog import RunLogger, load_config

        full = load_config(component)
        for key, value in (cfg or {}).items():
            merge = isinstance(value, dict) and key != "sweep"   # a sweep grid replaces the default grid
            full[key] = {**(full.get(key) or {}), **value} if merge else value
        root, split = data
        out = tmp_path / component
        return RunContext(full, root, split, out, torch.device(device), RunLogger(out, "test", component, mlflow_enabled=False))
    return build
