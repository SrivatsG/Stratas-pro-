# Stratas Pro — Pickleball Intelligence Platform

A coach-first, post-match analysis platform for pickleball. It turns authorised match video into a structured, reviewable record of a match — players, positions, rallies, shot events, court zones and outcomes — and from that into tactical findings, scouting reports and athlete development data.

> **Status (31 December 2026): working on real match video, on one laptop.** 32 matches or parts of matches have been processed, about 199 minutes from 21 videos, all doubles. Players are found and tracked automatically, and rallies and shot times are proposed from the sound of the paddle. A person still marks the court, names each player once and checks the proposals. Only 45 of 561 rallies have been checked so far, nearly all in one match, so treat other statistics as unchecked. None of our own models has been trained yet, and nothing is deployed.

---

## Principles

- **Evidence before explanation.** Every finding links to the rallies, clips, sample size and confidence behind it.
- **Unknown is an answer.** Low-confidence predictions stay visible as "unknown / needs review" instead of becoming guesses.
- **Coach in control.** Coaches can correct, reject and annotate; the original inference and the correction are both kept.
- **Not a referee.** No automated fault calls, no promised ball speed, spin or exact bounce point.
- **Rights first.** Only footage the uploader is authorised to process; no customer footage used for shared training without explicit opt-in.
- **Observational language.** Patterns are reported as associations, never as "this tactic caused the win".

## What's in the product

| Route | What it does |
|---|---|
| `/` | Landing page: one court pulled apart, by scrolling, into the layers the product works in. No sample match or numbers. |
| `/login` | Sign in or create an account and workspace, by email and password or with Google. Google appears once its keys are set: [`docs/runbooks/google-sign-in.md`](docs/runbooks/google-sign-in.md). |
| `/dashboard/matches` | Match library with live processing states. New match: doubles or singles, whole court or one side in view, players, video, and a rights confirmation that blocks upload until ticked. |
| `/dashboard/matches/{id}` | Review workspace. **Overview**: scoreboard, video with tracking overlays, timeline, match stats, momentum. **Rallies**: explorer, shot list, corrections that keep the original. **Court**: contact zones, occupancy maps. **Shots**: mix per team and player. **Insights**: evidence-linked cards with feedback. **Setup**: court calibration, player identities, processing record, details, history, exports, deletion. |
| `/dashboard/matches/{id}/report` | Printable report (save as PDF) with definitions and version lineage; CSV exports. |
| `/dashboard/matches/group/{id}` | One match filmed in several videos, shown as one. A player's totals add up only the parts they play in. |
| `/dashboard/review` | Review queue: the model's least certain calls across matches. |
| `/dashboard/players`, `/dashboard/opponents` | Multi-match profiles; opponent tendencies once two matches are analysed. |
| `/dashboard/settings` | Workspace: members and roles, retention, training opt-in, audit trail. |

A captioned walkthrough video can be recorded from the running app: see [Tests](#tests).

## Running it locally

Requirements: Python 3.11+ and Node.js 20+.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e shared/schemas -e ml -e "apps/api[test]"   # macOS/Linux: .venv/bin/python
npm --prefix apps/web install

.venv/Scripts/python -m pbapi.cli seed-demo        # demo workspace with simulated sample matches
.venv/Scripts/python -m pbapi.cli serve            # API on http://localhost:8000 (docs at /docs)
npm --prefix apps/web run dev -- -p 3100           # dashboard on http://localhost:3100
```

Sign in with the demo account in [`apps/api/.env.example`](apps/api/.env.example) (`PB_DEMO_EMAIL` / `PB_DEMO_PASSWORD`), or create your own account. Local state (SQLite database, uploads) lives in `apps/api/var/`. Uploaded videos get player tracking only if the ML extra is installed (next section); everything else works without it.

Deployment with PostgreSQL and S3-compatible storage, jobs, models, monitoring and backups: [`docs/runbooks/operations.md`](docs/runbooks/operations.md).

> Keep the project out of OneDrive / Dropbox-synced folders. Sync clients turn files in `apps/web/.next` into placeholders and `next dev` fails with `EINVAL: readlink`. If that happens, delete `apps/web/.next` and start again.

## ML pipeline

How footage becomes training data and how each model is judged and released: [`docs/ml_pipeline.md`](docs/ml_pipeline.md). How to install the training stack, the label formats and the commands: [`docs/ml_training.md`](docs/ml_training.md).

```bash
python -m venv .venv
.venv/Scripts/pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126   # CUDA build; see docs/ml_training.md
.venv/Scripts/pip install -e shared/schemas -e "ml[dev,train]"   # macOS/Linux: .venv/bin/pip
.venv/Scripts/python -m pytest ml/tests shared/schemas/tests
.venv/Scripts/python -m pbml doctor
```

`pbml` commands: `manifest` (hash, probe and rights-check a video), `split` (match-level train / val / test / gold), `frames` (ffmpeg sampling plans), `import-cvat` (CVAT exports to label files), `features` (per-frame inputs for the timeline models), `train` and `evaluate` (one component on one dataset version), `infer` (run the trained models over a whole video), `gates` (check a metric report against a component's release gates), `validate` (check records against the shared schemas), `doctor` (Python, GPU and library versions). Video probing and frame extraction need [ffmpeg](https://ffmpeg.org/) on the PATH. The data tools (`manifest`, `split`, `frames`, `gates`, `validate`) work with `ml[dev]` alone.

Training code exists for all seven components, and `pbml infer` chains them over a whole video; both are tested on synthetic data. No model has been trained on real footage yet.

## Tests

```bash
.venv/Scripts/python -m pytest apps/api/tests                    # API, pipeline, analytics (about 40 s)
.venv/Scripts/python -m pytest ml/tests shared/schemas/tests     # models and inference on synthetic data (about 5 min; needs ml[train])
npm --prefix apps/web exec -- playwright test                    # browser tests; needs the API and dashboard running with the demo seeded
```

To record the dashboard walkthrough: `WALKTHROUGH=1 npm --prefix apps/web exec -- playwright test walkthrough`, then `python apps/web/e2e/make_walkthrough.py`. The video is written to `docs/media/` (not tracked by git).

## Tech stack

| Layer | Choice |
|---|---|
| Web | Next.js 15, React 19, TypeScript; hand-written SVG charts; HTML5 video with a canvas overlay |
| API | FastAPI, SQLAlchemy 2, Alembic migrations |
| Database | SQLite today; PostgreSQL planned for production |
| Storage | A local folder today; S3-compatible object storage with presigned uploads planned for production |
| Jobs | A durable queue in the database and a worker process (see [`docs/adr`](docs/adr/README.md) for why not Redis + Celery yet) |
| ML, in use | PyTorch, RT-DETRv2 (ready-made player detector), ByteTrack, clothing colours to tell players apart, paddle-sound detection for rallies and shots |
| ML, written but untrained | Court, ball, rally, contact and shot models, including LightGBM; MLflow for experiments |
| Analytics | Plain Python from a versioned metric glossary; rule-based insights, no language model |
| Deploy | Docker images and a compose file, not run yet; GitHub Actions CI |

## Repository layout

```
apps/
  web/                  Next.js app: landing page, sign-in, dashboard
    app/                routes and styles
    components/         charts, session, review workspace (video, rallies, calibration, setup)
    lib/                api.ts (API client and types), strata.ts (landing page only)
    e2e/                browser tests and the walkthrough recorder
  api/                  FastAPI service (pbapi)
    pbapi/routers/      auth, workspaces, matches and uploads, review edits, metrics / insights / reports
    pbapi/pipeline/     ingest checks, footage quality, the call into pbml, the job runner
    pbapi/analytics/    metric engine, insight rules, glossary loader
    migrations/         Alembic migrations
    tests/              API and pipeline tests
ml/                     pipeline toolkit (pbml): manifests, splits, training, inference, metrics, release gates
  pbml/components/      one module per model: court, players, tracking, ball, rallies, contacts, shot classes
  pbml/inference.py     whole-video inference
  configs/              one YAML per component: baseline, data, metrics, provisional gates, training settings
  datasets/             manifests, split files, frozen gold list (no media)
  model_cards/          model card template
  tests/                unit tests and synthetic-data training tests
shared/
  schemas/              versioned Match / Track / Rally / ShotEvent / Correction records (pydantic + JSON Schema)
  metric_definitions/   metrics.yaml: every metric's definition, formula, caveats and constants
infra/docker/           Dockerfiles and docker-compose.yml
docs/                   context, requirements status, runbooks, governance, annotation handbook, decisions
```

## Documentation

- [`docs/requirements_status.md`](docs/requirements_status.md) — every requirement: built, partly built, not built, not verified.
- [`docs/runbooks/`](docs/runbooks/operations.md) — operations, data deletion, incidents.
- [`docs/data_governance/policy.md`](docs/data_governance/policy.md) — rights, access, training use, retention, open legal decisions.
- [`docs/annotation_guidelines/handbook.md`](docs/annotation_guidelines/handbook.md) — how to label courts, players, ball, rallies and shots.
- [`docs/adr/README.md`](docs/adr/README.md) — architecture decisions and their trade-offs.
- [`docs/ml_pipeline.md`](docs/ml_pipeline.md) and [`docs/ml_training.md`](docs/ml_training.md) — the ML pipeline, training and inference.
- [`docs/data_sources.md`](docs/data_sources.md) — every dataset and footage source considered, with licence and verdict.

## Data

Videos, databases, trained models and secrets are never committed. A copy of this repository contains no match footage.

There is no public pickleball match-video dataset with rally or shot labels. The plan is:

- **Own footage first:** fixed, elevated, full-court camera; signed player consent. Used for training and for a frozen, match-level gold test set.
- **Coded match data** (no video) for taxonomy, priors and metric checks — e.g. the University of Vigo PPA 2023 men's doubles dataset (CC BY 4.0).
- **Adjacent racket-sport datasets** (e.g. PadelTracker100, CC BY 4.0) for pretraining ball tracking and shot spotting.

Professional tour footage is not scraped; it requires a licence. Details in [`docs/data_sources.md`](docs/data_sources.md).

## Roadmap

1. **Consent and definitions** — written player consent for the footage already recorded; a coach to confirm the shot definitions in the handbook.
2. **Check what has been processed** — verify rallies and shots in more of the 32 processed matches, and measure tracking and serve results beyond the one match used to tune them. Go / reduced scope / pause.
3. **Label and train** — label per the handbook, freeze a gold set, train the court, detection and ball models, then rallies, contacts and shots; release only what passes its gate.
4. **Pilot** — 3–5 coaches on a deployed stack; measure review time, corrections per match and which insights get used.
5. **v1** — clip export and share links, more insight rules, model registry and staged rollout, natural-language questions over verified events.

## Design

- Palette, from the Stratas logo: teal-black surfaces, white text and three accents. Orange for buttons, links and items waiting for review; lime for our team and good results; cyan for opponents.
- Type: Archivo (text at 100% width, display at 125%), Exo 2 italic for the wordmark and landing headings, Instrument Serif italic for commentary, DM Mono for data.
- Team encoding in charts: our team solid lime; opponents cyan with a hatch or dashed outline, always with direct labels.

## Licence

Private and proprietary. All rights reserved.
