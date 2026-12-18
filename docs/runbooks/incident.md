# Incident runbook

For the pilot, one person is on call during agreed hours. This page is what they follow.

## Severity

| Level | Example | Response |
|---|---|---|
| 1 | Footage or match data visible to someone outside its workspace; credentials leaked | Act immediately, any hour |
| 2 | Nobody can sign in, upload or open matches | Same working day |
| 3 | One match fails to process; a number looks wrong | Next working day |

## Level 1: possible data exposure

1. **Contain.** Take the dashboard and API offline if the exposure is ongoing. Rotate `PB_SECRET_KEY`: every session and every signed video link stops working at once (users sign in again). Rotate storage and database credentials if they may have leaked.
2. **Establish the facts** from the audit trail and server logs: which workspace, which matches, from when to when, which accounts.
3. **Tell the workspace owner** what is known, plainly, the same day. Do not wait for a full analysis.
4. **Fix and verify.** The access-control tests in `apps/api/tests/test_auth_access.py` must pass with a new test that reproduces the hole.
5. **Write it up** within a week: timeline, cause, what changed. Check the legal notification duties that apply (see the data governance policy; this needs legal advice the project has not yet taken).

## Level 2: service down

1. `GET /api/v1/health`. No answer: the API process or its database is down; check the container logs.
2. Uploads fail but the rest works: storage. Check the bucket's CORS rule and credentials.
3. Matches sit on "queued": no worker. Start one and run `pbapi stats` to see the queue drain.
4. After a bad deploy: redeploy the previous image tags. Database migrations are backwards-compatible within a release; if one is not, its release note says how to step back (`pbapi migrate --down -1`).

## Level 3: a wrong result

1. Open the match's Setup tab: processing record, model versions, calibration quality.
2. If the cause is a model: roll back as described in the operations runbook, then "Process again".
3. If the cause is a metric definition: fix it in `shared/metric_definitions/metrics.yaml` and the engine, bump the metric version, add a test with a hand-counted example. Older snapshots keep their old version and are flagged as not comparable.
4. Tell the coach who reported it what was wrong and what changed.

## After any incident

Add a test that would have caught it. Note it in the pilot log with date, impact and fix.
