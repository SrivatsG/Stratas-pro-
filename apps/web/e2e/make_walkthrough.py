"""Turn the raw walkthrough recording into the final video.

    python apps/web/e2e/make_walkthrough.py [--out docs/media/pickleballiq-walkthrough.mp4]

Reads the newest video.webm under apps/web/e2e/.results and walkthrough-cuts.json (stretches of
waiting to drop) and writes an H.264 MP4. With ffmpeg available (on PATH, or through
`pip install imageio-ffmpeg`) the file is small and carries no container metadata; without it
OpenCV's encoder is used, which works but writes a much larger file. Frames are copied as
recorded: nothing is drawn on them here.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
RESULTS = HERE / ".results"
REPO = HERE.parents[2]


def newest_recording() -> Path:
    videos = sorted(RESULTS.rglob("*.webm"), key=lambda p: p.stat().st_mtime)
    if not videos:
        raise SystemExit(f"no recording under {RESULTS}; run: WALKTHROUGH=1 npx playwright test walkthrough")
    return videos[-1]


def open_writer(out: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, Path]:
    for suffix, fourccs in ((".mp4", ("avc1", "H264")), (".webm", ("VP90", "VP80"))):
        target = out.with_suffix(suffix)
        for fourcc in fourccs:
            writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*fourcc), fps, size)
            if writer.isOpened():
                return writer, target
            writer.release()
    raise SystemExit("OpenCV on this machine has no H.264 or VP8/VP9 encoder")


def find_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode_with_ffmpeg(ffmpeg: str, source: Path, out: Path, cuts: list[list[float]]) -> None:
    keep = "*".join(f"not(between(t,{a / 1000:.3f},{b / 1000:.3f}))" for a, b in cuts) or "1"
    command = [ffmpeg, "-y", "-loglevel", "error", "-i", str(source), "-an",
               "-vf", f"select='{keep}',setpts=N/FRAME_RATE/TB", "-c:v", "libx264", "-preset", "slow", "-crf", "21",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
               str(out.with_suffix(".mp4"))]
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPO / "docs" / "media" / "pickleballiq-walkthrough.mp4"))
    parser.add_argument("--source", help="recording to use (default: the newest under e2e/.results)")
    args = parser.parse_args()
    source = Path(args.source) if args.source else newest_recording()
    cuts_file = RESULTS / "walkthrough-cuts.json"
    cuts = json.loads(cuts_file.read_text(encoding="utf-8"))["cuts_ms"] if cuts_file.exists() else []

    ffmpeg = find_ffmpeg()
    if ffmpeg:
        target = Path(args.out).with_suffix(".mp4")
        target.parent.mkdir(parents=True, exist_ok=True)
        encode_with_ffmpeg(ffmpeg, source, target, cuts)
        check = cv2.VideoCapture(str(target))
        frames, rate = int(check.get(cv2.CAP_PROP_FRAME_COUNT)), check.get(cv2.CAP_PROP_FPS) or 25.0
        size = (int(check.get(cv2.CAP_PROP_FRAME_WIDTH)), int(check.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        check.release()
        print(f"{source.name}: {sum(b - a for a, b in cuts) / 1000:.0f} s of waiting removed")
        print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB, {size[0]}x{size[1]}, {frames / rate:.0f} s at {rate:g} fps)")
        return 0

    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, target = open_writer(out, fps, size)
    kept = dropped = index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = index * 1000.0 / fps
        index += 1
        if any(a <= t <= b for a, b in cuts):
            dropped += 1
            continue
        writer.write(frame)
        kept += 1
    cap.release()
    writer.release()
    print(f"{source.name}: kept {kept} frames ({kept / fps:.0f} s), dropped {dropped} ({dropped / fps:.0f} s of waiting)")
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB, {size[0]}x{size[1]} at {fps:g} fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
