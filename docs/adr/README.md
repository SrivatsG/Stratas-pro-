# Architecture decisions

Short records of choices that are not obvious from the code: what was decided, what else was considered, and what would make us revisit it.

## ADR-001 · Job queue in the database, not Redis + Celery (11 Nov 2026)

**Decision.** Processing jobs live in a `jobs` table and are claimed by a worker loop (`pbapi worker`) with a single conditional UPDATE.

**Why.** The requirements suggest Redis + Celery "for a simple MVP, or a managed queue". The MVP has one job type and one worker. A table gives the properties the requirements actually ask for (jobs survive restarts, bounded retries, stale-job recovery, a stable id so re-queueing never duplicates work) with no extra service to run, secure and pay for. It is also fully testable without infrastructure, and the tests cover claim-once, retry, give-up and recovery.

**Trade-off.** Polling every two seconds instead of push; no built-in scheduling, rate limits or fan-out.

**Revisit when** there are several job types or more than a handful of workers. The queue is behind four functions in `pbapi/jobs.py`, so swapping it is contained.

## ADR-002 · SQLite for local work and tests, PostgreSQL in production (11 Nov 2026)

**Decision.** One SQLAlchemy model set and one Alembic migration history serve both. Column types are kept generic (JSON, not JSONB).

**Why.** A laptop with nothing installed can run the whole product and its test suite. CI applies the migrations to PostgreSQL on every push, and a test checks that the migrations produce exactly the model schema.

**Trade-off.** No PostgreSQL-only features yet. Track points are stored as JSON per track at 10 Hz (about 1 MB per player for a one-hour match), which is simple but not queryable by time inside the database.

**Revisit when** track queries get slow or multi-match analytics need SQL over positions; then move positions to a table or columnar files.

## ADR-003 · Insights from fixed rules, no language model (11 Nov 2026)

**Decision.** Insights are produced by rules in `pbapi/analytics/insights.py`. Each rule compares two groups of rallies and speaks only when both groups are large enough and the difference is large enough. The sentence is a template filled with counts the code computed.

**Why.** The requirements' biggest stated risks are misleading tactical claims and hallucinated statistics. A rule cannot claim more than its counts support, always carries its evidence rallies, and is testable (the tests include hand-counted matches). It also costs nothing to run.

**Trade-off.** Five rules, plain wording, no free-form questions (FR-16 is not built).

**Revisit when** verified events from real matches exist in volume. A language model, if added, should phrase a structured payload produced by this code, never compute or select the numbers.

## ADR-004 · Perception lives in `ml/pbml`; no separate `services/` packages (11 Nov 2026)

**Decision.** The requirements sketch one folder per service. The code has three Python packages instead: `pickleball_schemas` (records), `pbml` (models, training, whole-video inference) and `pbapi` (API, worker, pipeline, analytics, reports). The API calls the ML pipeline through one function (`pbapi/pipeline/perception.py`).

**Why.** Eight installable packages for a two-person team is overhead without benefit. The boundary that matters, API host without GPU libraries against worker with them, is kept: the API imports only the light part of `pbml` and runs without PyTorch.

**Revisit when** a component needs its own deployment or scaling.

## ADR-005 · ML libraries chosen for licence as well as accuracy (10 Nov 2026)

**Decision.** RT-DETRv2 through Hugging Face `transformers` (Apache-2.0) for player detection, Roboflow `trackers` ByteTrack (Apache-2.0) for tracking, hand-written augmentation, LightGBM (MIT), MLflow (Apache-2.0).

**Why.** Ultralytics YOLO and BoxMOT are AGPL-3.0, and the maintained successor of Albumentations is AGPL too. AGPL obligations do not fit a hosted commercial product without buying a licence. Details in [ml_training.md](../ml_training.md).

**Revisit when** a commercial licence is budgeted, or a benchmark on real footage shows a clear accuracy gap.

## ADR-006 · Sample data comes from a simulator and is always labelled (11 Nov 2026)

**Decision.** The demo workspace is filled by a small rally simulator (`pbapi/simulate.py`). Every match it creates is stored with `is_sample = true`, the dashboard and the report label it "sample data", and its rendered footage carries a visible "synthetic sample footage" line.

**Why.** The dashboard needs data to be usable and testable before any authorised footage exists, and invented numbers typed into the UI would break the product's own rule that every number is computed from events.

**Revisit when** real, authorised sample matches are available; then ship one of those as the demo instead.

## ADR-007 · Local storage stands in for S3 in development (11 Nov 2026)

**Decision.** Storage is an interface with two implementations. In S3 mode the browser uploads straight to the bucket through a presigned URL. In local mode the API hands out a signed link to its own upload route.

**Why.** Same client code and same flow in both modes, with no cloud account needed to develop. Signed links are purpose-bound (an upload signature cannot fetch media) and expire.

**Status.** The local path is covered end to end by tests. For S3, link generation is tested; a real upload to S3 or MinIO has not been run yet.
