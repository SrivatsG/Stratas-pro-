# pickleballIQ — Pickleball Intelligence Platform

A coach-first, post-match analysis platform for pickleball. It turns authorised match video into a structured, reviewable record of a match — players, positions, rallies, shot events, court zones and outcomes — and from that into tactical findings, scouting reports and athlete development data.

> **Status: early prototype.** The web front end exists and runs on sample data. The API, data store, processing pipeline and models are not built yet. See [Roadmap](#roadmap).

---

## Principles

- **Evidence before explanation.** Every finding links to the rallies, clips, sample size and confidence behind it.
- **Unknown is an answer.** Low-confidence predictions stay visible as "unknown / needs review" instead of becoming guesses.
- **Coach in control.** Coaches can correct, reject and annotate; the original inference and the correction are both kept.
- **Not a referee.** No automated fault calls, no promised ball speed, spin or exact bounce point.
- **Rights first.** Only footage the uploader is authorised to process; no customer footage used for shared training without explicit opt-in.
- **Observational language.** Patterns are reported as associations, never as "this tactic caused the win".

## What's in the prototype

| Route | What it shows |
|---|---|
| `/` | Landing page: one rally played by scrolling. A pinned canvas scene where scroll position is the match clock, with a moving camera and the analysis layers (court model, player tracks, ball path, shot class, kitchen zones, review) switching on shot by shot. Then the whole match, the athlete index and the principles. |
| `/dashboard` | Match review: scoreboard, simulated replay, match stats, momentum chart, contact zones, shot mix, rally explorer with shot-class **correction** (original label kept), metric definitions, insight cards with feedback. |
| `/dashboard/matches` | Match library with processing states, and a new-match dialog that blocks upload until footage rights are confirmed. |
| `/dashboard/players` | Player cards with the Athlete Intelligence Index (AIX). |
| `/dashboard/opponents` | Opponent scouting, gated until there is enough evidence. |

All numbers in the UI come from `apps/web/lib/sample-data.ts` and are labelled as sample data. Nothing is connected to a backend yet: uploads, corrections and feedback live in browser state only.

## Running it locally

Requirements: Node.js 20+ (developed on Node 24).

```bash
cd apps/web
npm install
npm run dev
```

Then open http://localhost:3000.

> Keep the project out of OneDrive / Dropbox-synced folders. Sync clients turn files in `apps/web/.next` into placeholders and `next dev` fails with `EINVAL: readlink`. If that happens, delete `apps/web/.next` and start again.

## Tech stack

| Layer | Now | Planned |
|---|---|---|
| Web | Next.js 15, React 19, TypeScript; hand-written SVG charts; canvas for the court scenes | Real `<video>` with synced overlays |
| API | — | FastAPI (Python) |
| Storage | — | PostgreSQL; S3-compatible object storage with presigned uploads |
| Processing | — | Redis + Celery, one on-demand GPU worker |
| ML | — | PyTorch; pretrained detection / tracking first, fine-tuned only after error analysis |
| Experiments | — | MLflow; CVAT or Roboflow for annotation |

## Repository layout

```
apps/
  web/                  Next.js prototype (landing page + dashboard)
    app/                routes and styles
    components/         MatchScroll (scroll-driven rally), LiveCourt (replay), charts, dashboard UI
    lib/                sample-data.ts (sample match data), rally.ts (scripted rally + camera)
  api/                  FastAPI service (not started)
services/               video_ingestion, court_calibration, player_tracking, ball_tracking,
                        rally_segmentation, shot_classification, analytics_engine,
                        report_generation (not started)
ml/                     datasets (manifests only), annotations, training, evaluation, model_cards
shared/                 versioned event / API schemas and metric definitions (not started)
infra/                  docker, deployment, monitoring (not started)
tests/                  unit, integration, golden-match tests (not started)
docs/                   project context, requirements, data source register
```

Empty folders are not tracked by git; they appear as soon as they contain files.

## Documentation

- [`docs/data_sources.md`](docs/data_sources.md) — every dataset and footage source considered, with licence, contents and verdict.

## Data

There is no public pickleball match-video dataset with rally or shot labels. The plan is:

- **Own footage first:** fixed, elevated, full-court camera; signed player consent. Used for training and for a frozen, match-level gold test set.
- **Coded match data** (no video) for taxonomy, priors and metric checks — e.g. the University of Vigo PPA 2023 men's doubles dataset (CC BY 4.0).
- **Adjacent racket-sport datasets** (e.g. PadelTracker100, CC BY 4.0) for pretraining ball tracking and shot spotting.

Professional tour footage is not scraped; it requires a licence. Details in [`docs/data_sources.md`](docs/data_sources.md).

## Roadmap

1. **Foundations** — footage rights and 1–2 recorded matches; coach-approved shot taxonomy (serve, return, dink, drive, drop, volley, lob, overhead, reset, unknown).
2. **Schemas** — versioned Match / Rally / Event / Correction schemas and metric definitions in `shared/`; replace sample data with real-shaped data.
3. **Release 0 feasibility spike (2–3 weeks)** — pretrained player tracking and manual court calibration on the recorded matches; annotated video and top-down plot. Go / reduced scope / pause.
4. **MVP pilot (12–16 weeks)** — upload and processing status, four-player tracking, semi-automated rallies, shot classes with "unknown", dashboard on real data, corrections, exportable report, audit and deletion.
5. **v1** — multi-match profiles, opponent scouting, better ball tracking, roles and collaboration, model registry.

## Design

- Palette: midnight black surfaces, soft ivory type, neon lime as the only accent (your team, the ball, active states).
- Type: Archivo (text at 100% width, display at 125%), Instrument Serif italic for commentary, DM Mono for data.
- Team encoding in charts: our team solid lime; opponents ivory with a hatch or dashed outline, always with direct labels.

## Licence

Private and proprietary. All rights reserved.
