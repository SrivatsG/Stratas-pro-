"""Write small synthetic datasets for every component, in the real on-disk format.

    python ml/tests/make_synthetic_data.py <output folder>

Useful for trying the commands before real footage exists:

    pbml train --component court_calibration --data <output>/ds-court-synth --splits <output>/ds-court-synth/splits.json
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import synth  # noqa: E402


def split_names(n_train: int, n_val: int, n_test: int, n_gold: int) -> dict[str, str]:
    names = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test + ["gold"] * n_gold
    return {f"m{i:02d}": s for i, s in enumerate(names)}


def main(out: Path) -> None:
    synth.make_court_dataset(out / "ds-court-synth", split_names(10, 3, 1, 2), frames_per_item=5)
    synth.make_detection_dataset(out / "ds-players-synth", split_names(12, 3, 2, 2), frames_per_item=6)
    clips = synth.make_clip_dataset(out / "ds-clips-synth", split_names(8, 2, 1, 2), clips_per_item=2, n_frames=36)
    synth.make_timeline_dataset(out / "ds-timeline-synth", split_names(12, 4, 2, 3), n_rallies=8)
    print(f"synthetic datasets written to {out}")
    print(f"each folder has labels.jsonl and its own splits.json, e.g. {clips}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
