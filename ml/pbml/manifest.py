"""Dataset manifest: one line per source video, with rights, provenance and quality.

Media stays in object storage; the manifest (JSONL) is what lives in git.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field

Use = Literal["train", "eval", "report"]


class Rights(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["authorised", "pending", "restricted"]
    permitted_uses: list[Use] = Field(default_factory=list)
    consent_ref: str | None = None  # id of the signed consent / licence record
    licence: str | None = None
    checked_on: str | None = None  # ISO date


class DatasetItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str
    match_id: str
    source_group: str | None = None  # items sharing a recording must share a split
    uri: str
    sha256: str
    size_bytes: int
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    duration_s: float | None = None
    camera_profile: Literal["fixed_elevated", "fixed_baseline", "broadcast", "other"] = "fixed_elevated"
    venue: str | None = None
    quality: Literal["unchecked", "ok", "limited", "unsuitable"] = "unchecked"
    rights: Rights

    @property
    def group(self) -> str:
        return self.source_group or self.match_id


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def probe_video(path: Path) -> dict:
    """fps / size / duration via ffprobe when it is installed; empty dict otherwise."""
    exe = shutil.which("ffprobe")
    if not exe:
        return {}
    out = subprocess.run(
        [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,avg_frame_rate:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(out.stdout)
    stream = (data.get("streams") or [{}])[0]
    num, _, den = stream.get("avg_frame_rate", "0/1").partition("/")
    fps = float(num) / float(den) if den and float(den) else None
    duration = data.get("format", {}).get("duration")
    return {
        "fps": round(fps, 3) if fps else None,
        "width": stream.get("width"),
        "height": stream.get("height"),
        "duration_s": round(float(duration), 3) if duration else None,
    }


def build_item(path: Path, match_id: str, rights: Rights, *, uri: str | None = None, venue: str | None = None,
               camera_profile: str = "fixed_elevated", source_group: str | None = None) -> DatasetItem:
    digest = sha256_file(path)
    return DatasetItem(
        item_id=f"{match_id}-{digest[:8]}",
        match_id=match_id,
        source_group=source_group,
        uri=uri or path.as_posix(),
        sha256=digest,
        size_bytes=path.stat().st_size,
        camera_profile=camera_profile,
        venue=venue,
        rights=rights,
        **probe_video(path),
    )


def eligible(item: DatasetItem, use: Use) -> bool:
    """Only authorised, usable footage with the right permission may enter a split."""
    return item.rights.status == "authorised" and use in item.rights.permitted_uses and item.quality != "unsuitable"


def read_manifest(path: Path) -> list[DatasetItem]:
    if not path.exists():
        return []
    return [DatasetItem.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_manifest(items: Iterable[DatasetItem], path: Path) -> None:
    rows = sorted(items, key=lambda i: i.item_id)
    ids = [r.item_id for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate item_id in manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")


def upsert(items: list[DatasetItem], new: DatasetItem) -> list[DatasetItem]:
    return [i for i in items if i.item_id != new.item_id] + [new]
