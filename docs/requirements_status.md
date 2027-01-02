# Requirements status

Where each requirement of the baseline document (v0.9, 19 Oct 2026) stands on 12 November 2026.

**Read this first.** Everything marked "built" works and is tested, but only on simulated data and synthetic video. No real match has been through the system. The models that would detect rallies and shots automatically are trainable but untrained, so on real footage today the platform tracks players (pretrained detector) and a person calibrates the court and tags rallies and shots. That is the "human-in-the-loop first" route the baseline recommends, and it is the honest state.

## Functional requirements

| ID | Requirement | Status | Where | Notes |
|---|---|---|---|---|
| FR-01 | Upload video, keep file metadata | Built | `routers/matches.py`, `pipeline/video.py` | Size, hash, resolution, frame rate, duration, codec. MP4, MOV, MKV, AVI, WebM |
| FR-02 | Rights confirmation blocks upload | Built | Match creation in API and dialog | Enforced by the API, not only the form |
| FR-03 | Status visible without refresh | Built | `/matches/{id}/status`, polled every 2.5 s | Queued, stage and percent, completed, partial, failed, retrying |
| FR-04 | Match details editable with audit | Built | Setup tab, `/matches/{id}/history` | Before and after values per field |
| FR-05 | Court calibration, quality saved | Built: found from the painted lines and confirmed by a person, or marked by hand. No trained model | `calibration.py`, `court_lines.py`, `CalibrationEditor.tsx` | Good / fair / poor from measured error |
| FR-06 | Player tracks with confidence, correctable | Built | `pbml/inference.py`, `pbapi/identity.py`, Setup tab "Who is who" | Pretrained detector + ByteTrack; coach names each player once, the other tracks are named from clothing colours under position rules, with confidence and a "check" flag. Checked by eye on one real match; no labelled accuracy yet |
| FR-07 | Rally boundaries, editable, dependents update | Built; candidates proposed from paddle sounds and, in doubles, player movement until a rally model is trained | `routers/review.py`, `pbml/components/audio_contacts.py`, `point_resets.py` | Metrics recompute in the same transaction. Sound candidates all need review; ends checked against player movement (mean end error 0.9 s on 13 ends of one match); rallies that may hold two points are tagged. A person's "verify" can be undone |
| FR-08 | Shot candidates with unknown, confidence, provenance | Built; shot times proposed from paddle sounds, serve and return (with hitter) from player positions; other classes need trained models | Events table, Rallies tab, `pbapi/naming.py` | "Unknown" and "cannot determine" are first-class; about a quarter to a third of sound candidates are ball bounces. Serve and return are also typed from shot order alone (first two hits 0.8-2.2 s apart); hitters, the serving team and rally winners follow from the named players' positions and the doubles serving order (`pbapi/serving.py`; winners tagged for checking) |
| FR-09 | Chart item seeks the video | Built | Momentum chart, timeline, insight clips, review queue | Checked by a browser test |
| FR-10 | Normalised court view | Built | Court tab: zones, occupancy maps | Left/right from the hitter's view; documented in the glossary |
| FR-11 | Metric definitions in the UI | Built | `shared/metric_definitions/metrics.yaml`, "i" buttons, report | The file the UI shows is the file the code reads |
| FR-12 | Corrections, original kept | Built | `corrections` table, `original` on rallies and shots | Who, when, why, guideline version |
| FR-13 | Export with version metadata (Should) | Built | Printable report (browser PDF), shots and rallies CSV | No video clip export; rallies are listed with timestamps |
| FR-14 | Multi-match profiles (V1) | Built, basic | Players page | Excludes and flags incompatible or thin matches |
| FR-15 | Opponent scouting (V1) | Built, basic | Opponents page | Needs two analysed matches; shows counts and match-to-match range |
| FR-16 | Natural-language questions (V1) | **Not built** | | Deliberate: needs verified events first. See ADR-003 |
| FR-17 | Audit trail | Built | `audit_log`, Workspace page | Uploads, edits, exports, deletions, role changes |
| FR-18 | Deletion workflow | Built | `deletion.py`, Setup tab, `pbapi purge` | Records completion and exceptions; retention purge |
| FR-19 | Lineage per processed match | Built | Processing record, report footer | Pipeline, model, metric and schema versions, config hash, input hash |
| FR-20 | Insight feedback, apart from ground truth (Should) | Built | `insight_feedback` table | One rating per person per insight |

## MVP capabilities (section 3.2)

| Capability | Status |
|---|---|
| Authentication, workspaces, roles | Built: accounts, sessions, owner / coach / analyst / viewer, workspace isolation. No password reset by email, no two-factor |
| Video ingestion | Built |
| Player tracking | Built with the pretrained detector; fine-tuning needs labelled footage |
| Court mapping | Built (manual). Automatic court model: trainable, untrained |
| Rally segmentation | Manual tagging built. Model: trainable, untrained, and it depends on a ball track |
| Shot events | Manual tagging built. Models: trainable, untrained |
| Dashboard | Built: overview, rally explorer, court, shots, insights, setup |
| Reports | Built: printable report, CSV |
| Feedback loop | Built: corrections, review queue, opt-in label export. No automatic retraining, by design |
| Operational controls | Built: logs, retry, version tags, deletion, `pbapi stats` |

## Dashboard modules (section 4.3)

| Module | Status |
|---|---|
| Match overview | Built |
| Video review | Built: synced timeline, toggleable overlays (players, ball, court), slow motion, frame step, keyboard |
| Rally explorer | Built: filter, correct, bookmark. No side-by-side compare |
| Court map | Built: contact zones, occupancy. No shot landing estimates (needs a reliable ball track) |
| Shot analytics | Built: mix per team and player, confidence, verified counts. No direction analysis |
| Tactical insights | Built: five rules (kitchen line, contact zones, third shot, rally length, serve and return). No transition-pattern or coverage-gap rules yet |
| Opponent profile | Built, basic |
| Report builder | Partly: fixed layout, bookmarked rallies, coach notes. No chart picking, no share link |

## Not built

- **Automatic rallies, shots, ball and court on real footage.** The training code, whole-video inference and release gates exist; the models need labelled real footage.
- **Pose estimation** and hitter identification from pose.
- **FR-16** natural-language questions.
- **Video clip export** and **controlled share links**.
- **Model registry promotion** in MLflow (a models file names the released checkpoints instead), staged rollout, shadow testing.
- **Per-condition evaluation reports** (by venue, camera, lighting).
- **Password reset, two-factor sign-in, sign-in rate limiting, dependency scanning.**
- **Error tracking, tracing, cloud cost alerts.**
- Everything the baseline excludes or defers: officiating, speed or spin, biomechanics, broadcast footage, live or multi-camera, mobile app, billing.

## Not verified

- Any accuracy figure on real matches.
- Docker images and the compose stack (written, not run).
- Uploads against real S3 or MinIO (link generation is tested).
- PostgreSQL beyond migrations (CI applies them; the test suite runs on SQLite).
- Load: large uploads, long videos, concurrent jobs.
- Usability with an actual coach.

## Test evidence

| Suite | Count | Covers |
|---|---|---|
| `apps/api/tests` | 61 | Sign-in, access rules, uploads, signed links, queue and retries, deletion, retention, calibration, corrections, metrics (hand-counted), insights, reports, profiles, migrations, storage |
| `ml/tests` | 89 (+3 slow) | Each model component, whole-video inference end to end, CVAT import |
| `shared/schemas/tests` | included in the ML run | Record validation |
| `apps/web/e2e` | 4 browser tests | Sign-in, video seek from a chart, correction keeps the original, report, people pages, rights gate; any console error fails the test |
