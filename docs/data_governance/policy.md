# Data governance policy

Version 0.1, 12 November 2026. Draft for the founder to confirm. It states what the platform does today and marks the decisions that are still open. It is not legal advice.

## 1. What the platform holds

| Data | Where | Who can see it |
|---|---|---|
| Match video (the original, never modified) | Object storage, under the workspace's own prefix | Members of that workspace, through links that expire |
| Derived data: tracks, calibration, rallies, shots, metrics, insights | Database | Members of that workspace |
| Corrections, coach notes, insight feedback | Database | Members of that workspace |
| Accounts: name, email, password hash | Database | The person; workspace owners see name and email of their members |
| Audit trail: who uploaded, edited, exported, deleted, and when | Database | Members of that workspace |

Passwords are stored only as salted scrypt hashes. Session tokens are stored only as hashes.

## 2. Footage rights

- A match cannot be created until the uploader confirms: *"I confirm I have permission to upload and process this footage, and that it may be stored for analysis in this workspace. It will not be used to train shared models without separate opt-in."* The confirmation is recorded with the user and time.
- Public availability is not permission. No scraping of YouTube or other platforms. Tutorials are for taxonomy research only unless licensed.
- Every external dataset or source is logged in [data_sources.md](../data_sources.md) with licence, permitted use and the date checked, before it is used.
- Players in footage are identifiable people. Sharing clips or reports outside the workspace needs the players' agreement; for minors, a parent's or guardian's.

## 3. Access

- Each workspace is isolated. A non-member asking for another workspace's match gets "not found", in the API as well as in the dashboard.
- Roles: **owner** (everything, including deletion, members and settings), **coach** and **analyst** (view and edit), **viewer** (view only).
- Video links are signed and expire (6 hours by default). There is no public share link.
- Production footage is not copied to laptops or to development and staging environments.

## 4. Use for model training

- Off by default. A workspace owner can turn on "allow verified labels to be exported for model training" on the Workspace page; the change is in the audit trail.
- Only labels a person verified or corrected are exported, and only from opted-in workspaces. The export itself is logged.
- Corrections never retrain a model by themselves. They go: correction, review, a new dataset version with a manifest, training, evaluation on the frozen gold set, release gate, model card, release.
- Opt-in can be withdrawn. Withdrawal stops future exports; removing a match's labels from an existing dataset version means cutting a new version without it. *Open decision: whether withdrawal also requires retraining models that used the data.*

## 5. Retention and deletion

- Default: kept until the workspace owner deletes it. An owner can set automatic deletion after N days.
- Deleting a match removes the video and everything derived from it; only an audit entry remains. One exception: a video read in place from the owner's own folder (`PB_LIBRARY_DIR`) stays in that folder, and the delete screen says so. Steps and verification: [runbooks/data-deletion.md](../runbooks/data-deletion.md).
- Backups can hold deleted data for up to 14 days.
- *Open decision: the default retention period for the pilot, and for intermediate files.*

## 6. Security measures in place

- HTTPS in production (terminated at the proxy or load balancer); encryption at rest is a storage-provider setting that must be switched on for the bucket and the database volume.
- Secrets come from the environment, never from source code. In production the API will not start without its signing key and database address.
- Uploads go straight from the browser to storage through a short-lived signed link; the original is written once and cannot be replaced.
- Sessions live in an HttpOnly, SameSite=Strict cookie that page scripts cannot read; requests that change data must come from the dashboard's own origin.
- Google sign-in runs on the server: no Google script on our pages, and only the account id, verified email and name are read. The id is stored; no Google token is. An existing password account is connected only after its password is entered once.
- Sign-in pauses after repeated failures, per account and per client address; sign-ups are limited per address.
- The dashboard sends a Content-Security-Policy with a per-request nonce, so only its own scripts run; it cannot be framed by other sites.
- An upload must start like a video container (MP4/MOV, MKV/WebM, AVI) and fit the size and resolution limits before any decoder opens it. App containers run without Linux capabilities or privilege escalation; the worker has memory and CPU ceilings.
- Automated tests cover workspace isolation, role checks, forged and expired links, deletion, sign-in limits, the session cookie and the cross-site request guard.

Not yet in place: dependency scanning in CI, two-factor sign-in, password reset, an external security review. These should be done before footage from outside the founding team is accepted.

## 7. What the product will not claim

It is an analysis assistant, not a referee and not a medical or biomechanical authority. Every number shows its definition, sample size and caveats; low-evidence values are shown as "insufficient evidence"; insights use observational wording and link to the rallies behind them.

## 8. Open decisions for the founder

1. Legal entity that is the data controller (ASCEND Sports Management Pvt Ltd or Coup de Grâce).
2. Hosting region, and whether Indian data-residency expectations apply to the footage. India's Digital Personal Data Protection Act applies to identifiable athletes; consent wording, notice and children's data rules need a lawyer's review.
3. A written footage licence or consent form for players and venues, and the extra safeguards for minors.
4. Default retention period.
5. Who is on call for incidents and who signs off model releases.
