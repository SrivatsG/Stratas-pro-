"""pbapi command line.

  serve       run the API (development server with auto-reload off)
  worker      run the job worker as its own process
  migrate     apply database migrations
  seed-demo   create the demo workspace with simulated sample matches
  purge       delete matches older than their workspace's retention period
  stats       print queue, cost, drift and trust numbers as JSON
  training-data    package the checked rallies and shots into a dataset version for `pbml train`
  describe-tracks  add clothing descriptions to a processed match's tracks (for matches processed before them)
"""

from __future__ import annotations

import argparse
import logging
import threading

from .config import load_settings


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("pbapi.asgi:app", host=args.host, port=args.port, log_level="info")
    return 0


def _context():
    from .db import make_engine, make_session_factory
    from .pipeline.perception import default_perception
    from .pipeline.runner import WorkerContext
    from .storage import make_storage

    settings = load_settings()
    factory = make_session_factory(make_engine(settings.database_url))
    return WorkerContext(settings=settings, session_factory=factory, storage=make_storage(settings), perception=default_perception)


def _worker(args: argparse.Namespace) -> int:
    from .worker import Worker

    worker = Worker(_context())
    if args.once:
        while worker.run_once():
            pass
        return 0
    try:
        worker.run_forever(threading.Event())
    except KeyboardInterrupt:
        pass
    return 0


def _migrate(args: argparse.Namespace) -> int:
    from .migrate import downgrade, upgrade

    url = load_settings().database_url
    if args.down:
        downgrade(url, args.down)
        print("database downgraded to", args.down)
    else:
        upgrade(url, args.revision)
        print("database is at", args.revision)
    return 0


def _seed(args: argparse.Namespace) -> int:
    from .migrate import upgrade
    from .seed import seed_demo

    ctx = _context()
    upgrade(ctx.settings.database_url)
    with ctx.session_factory() as db:
        result = seed_demo(db, ctx.storage, with_video=not args.no_video, reset=args.reset)
    print(f"demo workspace ready: {result['matches']} sample matches for {result['email']}")
    print("the password is PB_DEMO_PASSWORD (see apps/api/.env.example)")
    return 0


def _purge(args: argparse.Namespace) -> int:
    from .deletion import purge_expired

    ctx = _context()
    with ctx.session_factory() as db:
        removed = purge_expired(db, ctx.storage, dry_run=args.dry_run)
    for row in removed:
        print(("would delete" if args.dry_run else "deleted"), row["match_id"], "created", row["created_at"])
    print(f"{len(removed)} match(es) past retention")
    return 0


def _stats(args: argparse.Namespace) -> int:
    import json

    from .monitoring import collect

    with _context().session_factory() as db:
        print(json.dumps(collect(db, args.days), indent=2))
    return 0


def _describe_tracks(args: argparse.Namespace) -> int:
    """Read the match's video once more and describe each track's clothing, without re-running detection."""
    import tempfile
    from pathlib import Path

    from sqlalchemy import select
    from sqlalchemy.orm import undefer

    from pbml.components import player_identity

    from .models import Asset, Match, Track

    ctx = _context()
    with ctx.session_factory() as db:
        match = db.get(Match, args.match_id)
        if match is None:
            print("no such match")
            return 1
        asset = db.execute(select(Asset).where(Asset.match_id == match.id, Asset.kind == "source_video")).scalars().first()
        tracks = list(db.execute(select(Track).where(Track.match_id == match.id).options(undefer(Track.points))).scalars())
        if asset is None or not tracks:
            print("this match has no video or no tracks")
            return 1
        with tempfile.TemporaryDirectory() as work, ctx.storage.local_copy(asset.storage_key, Path(work)) as video:
            looks = player_identity.describe_tracks(video, [{"track_id": t.id, "points": t.points} for t in tracks])
        for t in tracks:
            t.appearance = looks.get(t.id)
        db.commit()
    print(f"described {len(looks)} of {len(tracks)} tracks")
    return 0


def _training_data(args: argparse.Namespace) -> int:
    from pbml.cli import ML_DIR

    from .training_data import PackageError, package

    with _context().session_factory() as db:
        try:
            made = package(db, args.name, ML_DIR)
        except PackageError as exc:
            print(exc)
            return 1
    for m in made["matches"]:
        print(f"{m['split']:<6}{m['rallies']:>4} rallies {m['shots']:>5} shots   {m['title']} ({m['recording']})")
    for title, why in made["skipped"]:
        print(f"note  {title}: {why}")
    print("shot types to train on:", ", ".join(f"{c} {n}" for c, n in made["train_classes"].items()) or "none")
    print(f"written to {made['folder']}")
    if "val" not in made["recordings"].values():
        print("not enough to train yet: checked rallies from at least 2 different recordings are needed, 3 to also test the result")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="pbapi", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="run the API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=_serve)
    w = sub.add_parser("worker", help="run the job worker")
    w.add_argument("--once", action="store_true", help="process the queue until it is empty, then exit")
    w.set_defaults(fn=_worker)
    m = sub.add_parser("migrate", help="apply database migrations")
    m.add_argument("--revision", default="head")
    m.add_argument("--down", metavar="REVISION", help="downgrade to this revision instead (e.g. base, or -1 for one step back)")
    m.set_defaults(fn=_migrate)
    d = sub.add_parser("seed-demo", help="create the demo workspace with simulated sample matches")
    d.add_argument("--no-video", action="store_true", help="skip rendering the synthetic demo video")
    d.add_argument("--reset", action="store_true", help="delete the existing demo workspace's sample matches first")
    d.set_defaults(fn=_seed)
    p = sub.add_parser("purge", help="delete matches past their workspace's retention period")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=_purge)
    st = sub.add_parser("stats", help="print queue, cost, drift and trust numbers as JSON")
    st.add_argument("--days", type=int, default=7)
    st.set_defaults(fn=_stats)
    td = sub.add_parser("training-data", help="package checked rallies and shots into a dataset for `pbml train`")
    td.add_argument("--name", required=True, help="dataset version, e.g. ds-v1; a version is never overwritten")
    td.set_defaults(fn=_training_data)
    dt = sub.add_parser("describe-tracks", help="add clothing descriptions to a processed match's tracks")
    dt.add_argument("match_id")
    dt.set_defaults(fn=_describe_tracks)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
