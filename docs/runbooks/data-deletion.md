# Data deletion runbook

What "delete" means on this platform, how to do it, and how to prove it was done.

## Deleting one match

Who: the workspace owner. Where: the match's Setup tab, "Delete match and video". The owner types DELETE to confirm.

What is removed, in one transaction:

- the original video and every stored artifact of the match (tracks, features, inference files)
- player tracks, ball track, calibrations
- rallies, shot events and the corrections made to them
- metric snapshots, insights and insight feedback
- processing runs and their jobs
- the match's player line-up, event name, date, court and score

What stays: a tombstone row with the match id and deletion time, and one audit entry (`match.deleted`) listing how many rows and files were removed, who did it, the reason if one was given, and any exception.

A match that is being processed cannot be deleted; wait for the run to finish.

## Verifying a deletion

1. Workspace page, Audit trail: find `match.deleted`. `completed: true` and an empty `exceptions` list mean every row and file went.
2. If `exceptions` is not empty (typically a storage error), the database rows are gone but files may remain. Delete the prefix by hand:
   `workspaces/<workspace id>/matches/<match id>/` in the bucket, or the same path under `apps/api/var/storage/` locally. Add a note of what you did to the incident log.

## Backups

Deleting a match does not reach into backups. A deleted video can remain in bucket versions and database dumps until those expire (14 days with the settings in the operations runbook). Tell the requester this when confirming a deletion. If someone needs removal from backups sooner, expire the bucket versions for that prefix by hand and note the dump dates that still contain the rows.

## Retention

A workspace can set a retention period; `pbapi purge` (scheduled daily) deletes matches older than it through the same code path and writes the same audit entry with the reason "retention period of N days".

## Deleting a person

There is no single button yet. To remove a player:

1. Delete the matches they appear in, if the request covers footage (see above).
2. Remove them from the roster (Players are removable through the API: `DELETE /api/v1/players/{id}`). Remaining matches keep the name as text; edit the match details to change it.

To remove a user account, remove them from every workspace (Workspace page, Members). Deactivating the account itself is a database operation for now: set `users.is_active` to false. Their past actions stay in the audit trail, shown as "former member" once the account row is removed.

## Request log

Keep a simple record outside the system of each deletion request: who asked, when, what was deleted, the audit entry id, and when backups expire.
