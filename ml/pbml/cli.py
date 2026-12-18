"""python -m pbml <command>

  manifest  add a source video to the dataset manifest (hash, probe, rights)
  split     assign manifest items to train / val / test / gold by match
  frames    print (or run) ffmpeg commands for a sampling plan
  gates     check a metric report against a component's release gates
  validate  validate a JSONL file of records against the shared schemas
  train     train (or tune) one component on a dataset version
  evaluate  score a checkpoint on val / test / gold and write a metric report
  features  build the per-frame feature file the timeline models read from tracks + ball
  infer     run the trained models over one whole video (tracks, ball, rallies, shot events)
  import-cvat  turn a CVAT XML export into labels.jsonl rows
  doctor  show the Python, GPU and library versions the training code will use
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

from . import frames, gates, manifest, splits

ML_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ML_DIR / "datasets" / "manifest.jsonl"
DEFAULT_GOLD = ML_DIR / "datasets" / "gold.txt"


def cmd_manifest(a: argparse.Namespace) -> int:
    rights = manifest.Rights(status=a.rights, permitted_uses=[u for u in a.uses.split(",") if u],
                             consent_ref=a.consent_ref, licence=a.licence, checked_on=a.checked_on or date.today().isoformat())
    item = manifest.build_item(Path(a.video), a.match_id, rights, uri=a.uri, venue=a.venue,
                               camera_profile=a.camera, source_group=a.source_group)
    items = manifest.upsert(manifest.read_manifest(Path(a.manifest)), item)
    manifest.write_manifest(items, Path(a.manifest))
    size = f"{item.width}x{item.height}" if item.width else "?"
    print(f"{item.item_id}  sha256={item.sha256[:12]}...  fps={item.fps or '?'}  {size}  "
          f"rights={item.rights.status}/{','.join(item.rights.permitted_uses) or '-'}")
    if item.fps is None:
        print("note: ffprobe not found, fps/size/duration left empty")
    return 0


def cmd_split(a: argparse.Namespace) -> int:
    items = manifest.read_manifest(Path(a.manifest))
    ratios = tuple(float(x) for x in a.ratios.split(","))
    assignment = splits.assign_splits(items, ratios, splits.read_gold(Path(a.gold)), a.holdout_venue or [])  # type: ignore[arg-type]
    leaks = splits.check_leakage(items, assignment)
    if leaks:
        print("leakage: these groups span several splits:", ", ".join(leaks), file=sys.stderr)
        return 1
    splits.write_split_file(assignment, Path(a.out), {"name": a.name, "ratios": ratios, "manifest": str(a.manifest)})
    for split in ("train", "val", "test", "gold", "excluded"):
        print(f"{split:<9}{sum(v == split for v in assignment.values())}")
    return 0


def cmd_frames(a: argparse.Namespace) -> int:
    windows = None
    if a.plan == "windows":
        events = [int(x) for x in Path(a.events).read_text(encoding="utf-8").split()]
        windows = frames.plan_windows(events, a.before_ms, a.after_ms)
    cmds = frames.ffmpeg_commands(Path(a.video), Path(a.out), a.plan, every_s=a.every, fps=a.fps,
                                  windows=windows, window_fps=a.window_fps)
    if a.run:
        if not shutil.which("ffmpeg"):
            print("ffmpeg is not installed; run with --dry-run or install it first", file=sys.stderr)
            return 1
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for c in cmds:
            subprocess.run(c, check=True)
    else:
        for c in cmds:
            print(" ".join(f'"{x}"' if " " in x else x for x in c))
    return 0


def cmd_gates(a: argparse.Namespace) -> int:
    cfg = gates.load_config(Path(a.config))
    report = json.loads(Path(a.metrics).read_text(encoding="utf-8"))
    ok, rows = gates.check_gates(report, cfg.get("gates", {}))
    print(f"{cfg.get('component', a.config)} - {'RELEASE GATE PASSED' if ok else 'RELEASE GATE FAILED'}")
    print(gates.format_rows(rows))
    return 0 if ok else 2


def cmd_validate(a: argparse.Namespace) -> int:
    try:
        import pickleball_schemas as ps
    except ImportError:
        print("install shared/schemas first: pip install -e shared/schemas", file=sys.stderr)
        return 1
    model = getattr(ps, a.kind)
    bad = 0
    for n, line in enumerate(Path(a.file).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            model.model_validate_json(line)
        except Exception as e:  # noqa: BLE001 - report every invalid line
            bad += 1
            print(f"line {n}: {e}".splitlines()[0], file=sys.stderr)
    print(f"{a.kind}: {'all valid' if not bad else f'{bad} invalid line(s)'}")
    return 0 if not bad else 1


def _default_splits(data_dir: Path) -> Path:
    return ML_DIR / "datasets" / "splits" / f"{data_dir.name}.json"


def _context(a: argparse.Namespace, out_dir: Path, logger=None, lineage: dict | None = None):
    from .components import RunContext
    from .engine import resolve_device
    from .runlog import load_config

    cfg = load_config(a.component, Path(a.config) if a.config else None, a.set or [])
    data_dir = Path(a.data)
    if not data_dir.is_dir():
        raise SystemExit(f"dataset folder not found: {data_dir}")
    split_file = Path(a.splits) if a.splits else _default_splits(data_dir)
    if not split_file.exists():
        raise SystemExit(f"split file not found: {split_file} (make it with `pbml split`, or pass --splits)")
    return RunContext(cfg, data_dir, split_file, out_dir, resolve_device(a.device), logger, lineage, getattr(a, "resume", False))


def cmd_train(a: argparse.Namespace) -> int:
    from . import components
    from .runlog import RunLogger, config_hash, lineage, load_config, write_json

    cfg = load_config(a.component, Path(a.config) if a.config else None, a.set or [])
    run_name = a.run_name or f"{time.strftime('%Y%m%d-%H%M%S')}-{config_hash(cfg)}"
    out_dir = Path(a.out) if a.out else ML_DIR / "runs" / a.component / run_name
    if a.resume and not out_dir.exists():
        raise SystemExit(f"--resume needs the run folder of the interrupted run (--out); {out_dir} does not exist")
    data_dir = Path(a.data)
    split_file = Path(a.splits) if a.splits else _default_splits(data_dir)
    seed = (cfg.get("train") or {}).get("seed", 0)
    info = lineage(cfg, data_dir, split_file if split_file.exists() else None, seed)
    ctx = _context(a, out_dir, None, info)  # fails early, before a run is opened, when the data is missing
    logger = RunLogger(out_dir, experiment=a.component, run_name=run_name, mlflow_enabled=not a.no_mlflow)
    ctx.logger = logger
    ok = False
    try:
        logger.log_params({"config": cfg, "lineage": info, "data_dir": str(data_dir), "split_file": str(split_file),
                           "device": str(ctx.device)})
        logger.set_tags({"component": a.component, "dataset": data_dir.name, "config_hash": info["config_hash"],
                         "code_commit": info["code_commit"]})
        summary = components.get(a.component).train(ctx)
        write_json(out_dir / "summary.json", {**summary, "lineage": info, "mlflow_run_id": logger.run_id})
        logger.log_metrics(summary.get("metrics", {}), prefix="best/")
        logger.log_artifact(out_dir / "summary.json")
        logger.log_artifact(out_dir / "run.json")
        logger.set_tags({"checkpoint": summary["checkpoint"]})
        ok = True
    finally:
        logger.close(ok)
    print(f"\nbest validation {summary['best']:.4f}  checkpoint: {summary['checkpoint']}")
    print("next: score it on the frozen gold set and check the release gates:")
    print(f"  pbml evaluate --component {a.component} --checkpoint \"{summary['checkpoint']}\" --data \"{data_dir}\" --split gold --gate")
    return 0


def cmd_evaluate(a: argparse.Namespace) -> int:
    from . import components
    from .runlog import write_json

    checkpoint = Path(a.checkpoint)
    is_keyword = a.checkpoint == "pretrained"
    if not is_keyword and not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    out_dir = (ML_DIR / "runs" / a.component / "pretrained") if is_keyword else checkpoint.parent
    ctx = _context(a, out_dir)
    purpose = "gate" if a.split == "gold" else "report"
    report = components.get(a.component).evaluate(ctx, a.checkpoint if is_keyword else checkpoint, a.split, purpose)
    out = Path(a.out) if a.out else out_dir / f"report-{a.split}.json"
    write_json(out, report)
    for key, value in report.items():
        if isinstance(value, (int, float, str)) or value is None:
            print(f"{key:<28} {value}")
    print(f"report written to {out}")
    if a.split == "gold":
        print("gold is for the release decision only: do not change thresholds or pick checkpoints from this number")
    if a.gate:
        ok, rows = gates.check_gates(report, ctx.cfg.get("gates", {}))
        print(f"\n{a.component} - {'RELEASE GATE PASSED' if ok else 'RELEASE GATE FAILED'}")
        print(gates.format_rows(rows))
        return 0 if ok else 2
    return 0


def cmd_features(a: argparse.Namespace) -> int:
    from .features import build_features

    def rows(path: str) -> list[dict]:
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

    tracks = rows(a.tracks)
    ball = rows(a.ball) if a.ball else []
    mf = build_features(tracks, ball, fps=a.fps, n_frames=a.frames, frame_wh=(a.width, a.height))
    mf.save(Path(a.out))
    unplaced = sorted(str(t["track_id"]) for t in tracks if str(t["track_id"]) not in mf.track_slots)
    print(f"{a.out}: {len(mf)} frames at {mf.fps:g} fps, {len(mf.track_slots)} of {len(tracks)} tracks placed in player slots, "
          f"{int((mf.ball_conf > 0).sum())} frames with a ball")
    if unplaced:
        print(f"not placed (no court position, or a third simultaneous track on one side): {', '.join(unplaced[:10])}")
    return 0


def cmd_infer(a: argparse.Namespace) -> int:
    from . import inference

    homography = None
    if a.calibration:
        data = json.loads(Path(a.calibration).read_text(encoding="utf-8"))
        homography = data["homography"] if isinstance(data, dict) else data
    last = {"stage": ""}

    def progress(stage: str, fraction: float) -> None:
        if stage != last["stage"]:
            last["stage"] = stage
            print(f"  {stage} ...", flush=True)

    result = inference.run_video(Path(a.video), models_file=Path(a.models) if a.models else None, homography=homography,
                                 out_dir=Path(a.out), device=a.device, progress=progress)
    v = result["video"]
    print(f"{a.video}: {v['frame_count']} frames at {v['fps']:g} fps, {v['width']}x{v['height']} ({result['device']})")
    for name, stage in result["stages"].items():
        print(f"  {name:<12} {stage['status']:<8} {stage['seconds']:>7.1f}s  {stage['detail']}")
    print(f"wrote {', '.join(sorted(result['files']))} to {a.out}")
    return 1 if any(s["status"] == "failed" for s in result["stages"].values()) else 0


def cmd_import_cvat(a: argparse.Namespace) -> int:
    from . import cvat

    export = cvat.CvatExport(Path(a.xml))
    rows = cvat.convert(export, a.kind, item_id=a.item_id, dataset_dir=Path(a.dataset), frames=a.frames, pattern=a.pattern, fps=a.fps,
                        every=a.every, clip_id=a.clip_id, rallies=a.rallies)
    total = cvat.append_labels(Path(a.dataset), rows, replace_item=a.item_id if a.replace else None)
    print(f"{a.xml}: {len(rows)} {a.kind} row(s) for item {a.item_id}; {Path(a.dataset) / 'labels.jsonl'} now has {total}")
    return 0


def cmd_doctor(a: argparse.Namespace) -> int:
    from importlib import metadata

    print(f"python      {sys.version.split()[0]}")
    try:
        import torch
    except ImportError:
        print("torch       NOT INSTALLED - see docs/ml_training.md for the install commands")
        return 1
    print(f"torch       {torch.__version__}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"gpu         {props.name}, {props.total_memory / 2 ** 30:.1f} GB, CUDA {torch.version.cuda}")
    else:
        print("gpu         none visible to torch: training runs on the CPU (fine for the timeline models, slow for vision)")
    missing = 0
    for name in ("torchvision", "transformers", "supervision", "trackers", "opencv-python", "lightgbm", "scikit-learn", "scipy", "mlflow"):
        try:
            print(f"{name:<15} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            print(f"{name:<15} NOT INSTALLED")
            missing += 1
    print(f"ffmpeg      {'found' if shutil.which('ffmpeg') else 'not on PATH (only needed by `pbml frames --run` and video probing)'}")
    return 1 if missing else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pbml", description="Pickleball ML pipeline toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("manifest", help="add a source video to the manifest")
    m.add_argument("--video", required=True)
    m.add_argument("--match-id", required=True)
    m.add_argument("--rights", choices=["authorised", "pending", "restricted"], required=True)
    m.add_argument("--uses", default="", help="comma list of train,eval,report")
    m.add_argument("--consent-ref")
    m.add_argument("--licence")
    m.add_argument("--checked-on")
    m.add_argument("--uri", help="object-storage URI, e.g. s3://bucket/raw/<sha>.mp4")
    m.add_argument("--venue")
    m.add_argument("--camera", default="fixed_elevated", choices=["fixed_elevated", "fixed_baseline", "broadcast", "other"])
    m.add_argument("--source-group")
    m.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    m.set_defaults(fn=cmd_manifest)

    s = sub.add_parser("split", help="assign items to splits by match")
    s.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    s.add_argument("--gold", default=str(DEFAULT_GOLD))
    s.add_argument("--ratios", default="0.7,0.15,0.15")
    s.add_argument("--holdout-venue", action="append")
    s.add_argument("--name", required=True, help="dataset version, e.g. ds-players-v1")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_split)

    f = sub.add_parser("frames", help="sampling plan -> ffmpeg commands")
    f.add_argument("--video", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--plan", choices=["sparse", "uniform", "windows"], required=True)
    f.add_argument("--every", type=float, default=10.0)
    f.add_argument("--fps", type=float, default=1.0)
    f.add_argument("--events", help="file of event times in ms (whitespace separated) for --plan windows")
    f.add_argument("--before-ms", type=int, default=600)
    f.add_argument("--after-ms", type=int, default=600)
    f.add_argument("--window-fps", type=float, default=30.0)
    f.add_argument("--run", action="store_true", help="execute instead of printing")
    f.set_defaults(fn=cmd_frames)

    g = sub.add_parser("gates", help="check a metric report against release gates")
    g.add_argument("--config", required=True)
    g.add_argument("--metrics", required=True, help="JSON metric report")
    g.set_defaults(fn=cmd_gates)

    v = sub.add_parser("validate", help="validate records against the shared schemas")
    v.add_argument("--kind", required=True, choices=["Match", "Track", "Rally", "ShotEvent", "Correction", "ProcessingRun"])
    v.add_argument("--file", required=True)
    v.set_defaults(fn=cmd_validate)

    from .components import COMPONENTS

    def run_args(q: argparse.ArgumentParser) -> None:
        q.add_argument("--component", required=True, choices=COMPONENTS)
        q.add_argument("--data", required=True, help="dataset folder, e.g. ml/data/ds-shots-v1")
        q.add_argument("--splits", help="split file (default: ml/datasets/splits/<dataset folder name>.json)")
        q.add_argument("--config", help="component config (default: ml/configs/<component>.yaml)")
        q.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value, e.g. --set train.epochs=20")
        q.add_argument("--device", default="auto", help="auto, cuda or cpu")

    t = sub.add_parser("train", help="train (or tune) one component")
    run_args(t)
    t.add_argument("--out", help="run folder (default: ml/runs/<component>/<time>-<config hash>)")
    t.add_argument("--run-name")
    t.add_argument("--resume", action="store_true", help="continue an interrupted run from its last.pt (needs --out)")
    t.add_argument("--no-mlflow", action="store_true", help="log to the run folder only")
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("evaluate", help="score a checkpoint on a split")
    run_args(e)
    e.add_argument("--checkpoint", required=True, help="checkpoint from `pbml train` (player_detection also accepts: pretrained)")
    e.add_argument("--split", required=True, choices=["val", "test", "gold"])
    e.add_argument("--out", help="where to write the metric report (default: next to the checkpoint)")
    e.add_argument("--gate", action="store_true", help="also check the report against the component's release gates")
    e.set_defaults(fn=cmd_evaluate)

    ft = sub.add_parser("features", help="build the per-frame feature file the timeline models read")
    ft.add_argument("--tracks", required=True, help="JSONL of Track records (track_id, team, player_id, points with t_ms, bbox_xyxy, court_xy_m)")
    ft.add_argument("--ball", help='JSONL of ball points: {"t_ms", "x", "y", "confidence"} in pixels')
    ft.add_argument("--fps", type=float, required=True)
    ft.add_argument("--frames", type=int, required=True, help="number of frames in the video")
    ft.add_argument("--width", type=int, required=True)
    ft.add_argument("--height", type=int, required=True)
    ft.add_argument("--out", required=True, help="output .npz, e.g. ml/data/ds-shots-v1/features/<item_id>.npz")
    ft.set_defaults(fn=cmd_features)

    inf = sub.add_parser("infer", help="run the trained models over one whole video")
    inf.add_argument("--video", required=True)
    inf.add_argument("--out", required=True, help="folder for tracks.jsonl, ball.jsonl, features.npz, rallies.jsonl, events.jsonl")
    inf.add_argument("--models", help="JSON file: component -> checkpoint (default: pretrained player detection only)")
    inf.add_argument("--calibration", help="JSON with a 3x3 court-to-image homography (or {\"homography\": ...}); skips the court model")
    inf.add_argument("--device", default="auto")
    inf.set_defaults(fn=cmd_infer)

    cv = sub.add_parser("import-cvat", help="turn a CVAT XML export into labels.jsonl rows")
    cv.add_argument("--xml", required=True, help="CVAT for video 1.1 or CVAT for images 1.1 export")
    cv.add_argument("--kind", required=True, choices=["players", "tracks", "ball", "court"])
    cv.add_argument("--dataset", required=True, help="dataset folder, e.g. ml/data/ds-players-v1")
    cv.add_argument("--item-id", required=True, help="manifest item (match) the frames come from; decides the split")
    cv.add_argument("--frames", required=True, help="frames folder inside the dataset folder; frame N of the export is its N-th file")
    cv.add_argument("--pattern", default="*")
    cv.add_argument("--fps", type=float, help="frame rate of the extracted frames (tracks and ball)")
    cv.add_argument("--every", type=int, default=1, help="keep every N-th labelled frame (players and court)")
    cv.add_argument("--clip-id")
    cv.add_argument("--rallies", type=int, default=1, help="rallies covered by a tracking clip")
    cv.add_argument("--replace", action="store_true", help="replace this item's existing rows of the same kind")
    cv.set_defaults(fn=cmd_import_cvat)

    d = sub.add_parser("doctor", help="show the environment the training code will use")
    d.set_defaults(fn=cmd_doctor)

    args = p.parse_args(argv)
    return args.fn(args)
