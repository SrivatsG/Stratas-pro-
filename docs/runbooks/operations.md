# Operations runbook

How to run the platform, deploy it, and deal with the things that go wrong. Commands are run from the repository root.

## 1. Run it on a laptop

One-time setup (Python 3.11+, Node 20+):

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install -e shared/schemas -e ml -e "apps/api[test]"
```

```bash
npm --prefix apps/web install
```

On macOS or Linux the interpreter is `.venv/bin/python`. For the ML pipeline (player tracking on uploads) also install the training extra as described in [ml_training.md](../ml_training.md) section 1.

Every day:

```bash
.venv/Scripts/python -m pbapi.cli seed-demo
```

```bash
.venv/Scripts/python -m pbapi.cli serve
```

```bash
npm --prefix apps/web run dev -- -p 3100
```

- Dashboard: http://localhost:3100, API docs: http://localhost:8000/docs.
- `seed-demo` creates the demo workspace with four simulated sample matches. Its sign-in is `PB_DEMO_EMAIL` / `PB_DEMO_PASSWORD` from [apps/api/.env.example](../../apps/api/.env.example). Run it again with `--reset` to restore the sample matches.
- Local state lives in `apps/api/var/` (SQLite database, uploaded files, signing key). Delete that folder to start clean.
- In this mode the API process also runs the job worker, and uploads go to a local folder through a signed link. Nothing else needs to be running.

## 2. Deploy the full stack

`infra/docker/docker-compose.yml` runs PostgreSQL, S3-compatible storage (MinIO), the API, a worker and the dashboard.

```bash
cp infra/docker/.env.example infra/docker/.env
```

Fill in `PB_SECRET_KEY`, `POSTGRES_PASSWORD` and `MINIO_ROOT_PASSWORD`, then:

```bash
docker compose -f infra/docker/docker-compose.yml --env-file infra/docker/.env up --build -d
```

- The `migrate` service applies database migrations before the API starts.
- The default `worker` runs on CPU. On a GPU host start `worker-gpu` instead: add `--profile gpu` and scale `worker` to 0.
- For real cloud storage, set `PB_STORAGE=s3`, `PB_S3_BUCKET`, `PB_S3_REGION` and leave `PB_S3_ENDPOINT` empty; credentials come from the standard AWS variables or the instance role. Turn on bucket encryption and block public access. The bucket needs a CORS rule allowing `PUT` and `GET` from the dashboard's origin.
- Put the API and dashboard behind HTTPS (a reverse proxy or the cloud load balancer). Set `PB_PUBLIC_URL`, `PB_CORS_ORIGINS` and the web build argument `NEXT_PUBLIC_API_URL` to the public addresses. With an `https://` `PB_PUBLIC_URL` the session cookie is marked Secure and the API sends HSTS.
- **Serve the dashboard and the API from the same site**, for example `app.example.com` and `api.example.com`. The session is an HttpOnly, `SameSite=Strict` cookie; on two unrelated domains the browser treats it as third-party and drops it, and nobody can sign in.
- Local storage only: `PB_LIBRARY_DIR` names a folder of videos already on the computer. An asset whose `storage_key` starts with `library/` is read from there in place. The app never copies, changes or deletes those files, so deleting a match leaves the video where it is: remove it from the folder by hand when it has to go.
- With S3 storage, set the web build argument `NEXT_PUBLIC_MEDIA_ORIGINS` to the bucket's public endpoint (compose passes `PB_S3_PUBLIC_ENDPOINT`). The dashboard's Content-Security-Policy only lets the browser upload to and play video from the API and these origins.
- Behind a reverse proxy, set `FORWARDED_ALLOW_IPS` on the API container to the proxy's address so uvicorn uses the real client address. Otherwise the per-address sign-in limit counts every user as one client.
- Sign-in limits (`PB_LOGIN_ACCOUNT_FAILURES`, `PB_LOGIN_ADDRESS_FAILURES`, `PB_LOGIN_WINDOW_S`, `PB_SIGNUPS_PER_HOUR`) are counted inside the API process: correct for the single API container here, but they multiply with more API processes and reset on restart. Move them to the database or Redis before scaling the API out.
- Once the pilot users have accounts, set `PB_ALLOW_SIGNUP=0`. This also stops Google sign-in from creating accounts; people who already have one can still use it.
- Google sign-in needs its own keys and the public address registered with Google: [google-sign-in.md](google-sign-in.md).

Status of this path: the compose file and images were written and their YAML validated, but they have not been run on the development laptop (no Docker there). Expect to fix small things on the first `up`. CI applies the migrations to PostgreSQL on every push.

## 3. Configuration

All settings are environment variables, listed with comments in [apps/api/.env.example](../../apps/api/.env.example). On a laptop they can also go in `apps/api/.env`, which the API reads at start-up; real environment variables win over it. In `PB_ENV=prod` the API refuses to start without `PB_SECRET_KEY` and `PB_DATABASE_URL`.

## 4. Models used for processing

The worker reads `PB_MODELS_FILE`, a JSON file that names the checkpoint for each component:

```json
{
  "court_calibration": "runs/court/best.pt",
  "player_detection": "runs/players/best.pt",
  "player_tracking": "runs/tracking/tracker.json",
  "ball_tracking": "runs/ball/best.pt",
  "rally_segmentation": "runs/rally/best.pt",
  "contact_spotting": "runs/contact/best.pt",
  "shot_classification": "runs/shot/lgbm/best.json",
  "options": {"target_fps": 30, "batch_size": 4}
}
```

- Paths are relative to the file. Leave a component out and its stage is skipped and reported as skipped.
- With no file at all, only the pretrained player detector runs. That is the Release 0 setup: player tracks on any footage, everything else tagged by hand.
- A checkpoint's version in reports is `component@<first 12 hex digits of the file's SHA-256>`, so two different files can never share a version.

**Releasing a model.** Train and gate it (`pbml evaluate --split gold --gate`), fill in a model card, copy the checkpoint next to the models file, edit the file, restart the worker. Keep the previous checkpoint and the previous models file.

**Rolling back.** Restore the previous models file and restart the worker. Matches processed with the bad model keep saying so in their processing record; use "Process again" on those matches. Model candidates a coach has not touched are replaced; anything verified or corrected is kept.

## 5. Jobs

Processing is one job per run, stored in the `jobs` table.

| Situation | What happens by itself | What to do |
|---|---|---|
| A stage throws an error | The job is retried up to `PB_JOB_MAX_ATTEMPTS` (3) with a growing delay, then the run is marked failed with the error | Read the error on the match's Setup tab; fix the cause; press Retry |
| The file is not a usable video | The run fails at once with a plain message; no retry | Ask for a proper export of the recording |
| The worker dies mid-job | After `PB_JOB_STALE_SECONDS` (15 min) without a heartbeat, the next worker loop re-queues the job | Nothing, unless it keeps happening |
| A match is stuck on "queued" | No worker is running | Start one: `pbapi worker` |

Useful commands:

```bash
.venv/Scripts/python -m pbapi.cli worker --once
```

```bash
.venv/Scripts/python -m pbapi.cli stats
```

`worker --once` drains the queue and exits (handy on an on-demand GPU machine). Re-running a job never duplicates tracks, rallies or shots.

## 6. Monitoring

`pbapi stats` prints JSON with four groups. Run it from cron and alert on the marked values.

| Group | Numbers | Alert when |
|---|---|---|
| workflow | jobs by state, oldest queued job, jobs without heartbeat, runs by status, failure rate | oldest queued > 30 min; any job without heartbeat; failure rate above the pilot's norm |
| cost | compute and GPU seconds, compute seconds per video minute, storage used | compute per video minute jumps; storage growth beats the budget |
| model_drift | unknown share, needs-review share, mean model confidence | unknown share or needs-review share climbs after new footage or a model change |
| user_trust | corrections per corrected match, insight feedback | corrections per match rising; "not useful" outweighs "useful" |

`GET /api/v1/health` returns 200 when the API can reach its database; point the load balancer's health check at it. The API logs to standard output.

Not in place yet: error tracking, tracing and cloud billing alerts. Set a storage and compute budget alert in the cloud console before collecting a video library.

## 7. Backups and restore

- **Database**: nightly `pg_dump`, kept 14 days. Restore with `pg_restore` into an empty database, then `pbapi migrate`.
- **Object storage**: turn on bucket versioning with a lifecycle rule that expires old versions after 14 days. That window is also how long a deleted video can survive in backups; the data governance policy states it.
- Rehearse a restore before the pilot starts: restore the dump to a scratch database, start the API against it, open a match.

## 8. Retention

A workspace owner can set "delete matches automatically after N days" on the Workspace page. The purge itself is a command; schedule it daily:

```bash
.venv/Scripts/python -m pbapi.cli purge
```

Add `--dry-run` to list what would be deleted. Each purge writes the same audit entry as a manual deletion.
