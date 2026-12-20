# OKFgraph 0.20.0 release notes

## Summary

0.20.0 adds schema **v12**: agent session state stored next to the knowledge
graph. Transcripts are append-only with forks, compactions, rewinds and
redaction; plans are revisioned with optimistic concurrency and single-winner
task claims; run history records runs, turns and compactions with full-text
recall and crash reaping. The `okf-ops/1` vocabulary grows additively from 48
to 85 ops; existing v11 graphs (and v10 graphs, through both steps) migrate
automatically on the first writable open.

Earlier release notes remain in
[`release-notes-0.19.0.md`](release-notes-0.19.0.md) and
[`CHANGELOG.md`](../CHANGELOG.md).

## Schema v12

Eleven node tables (`Conversation`, `Entry`, `Head`, `Blob`, `Plan`, `Task`,
`TaskRevision`, `Agent`, `Run`, `Turn`, `Compaction`), eight relationship
tables (`PARENT`, `IN_CONV`, `FORKED_FROM`, `REPLACES`, `HAS_BLOB`, `IN_RUN`,
`BY_AGENT`, `COMPACTS`) and three FTS indexes (`entry_fts`, `turn_fts`,
`run_fts`). The v11 → v12 migration only adds tables and indexes; it is
idempotent, runs under the `<db>.lock` file lock and bumps
`Meta.schema_version` last. A read-only open of an unmigrated v11 graph
refuses with a remedy naming `okf serve`. Back up `graph.db` first.

## Session ops

| Area | Reads | Writes |
|---|---|---|
| Blobs | `blob_get` | `blob_put` |
| Transcript | `transcript_head`, `transcript_entry`, `transcript_path`, `transcript_context`, `transcript_list` | `transcript_create`, `transcript_fork`, `transcript_append`, `transcript_compact`, `transcript_rewind`, `transcript_redact` |
| Plan | `plan_get`, `plan_revisions` | `plan_start`, `task_add`, `task_update`, `task_complete`, `task_rescope`, `goal_revise`, `task_claim` |
| History | `history_run`, `history_runs`, `history_turns`, `history_compactions`, `history_touched`, `history_used`, `history_recall` | `history_run_start`, `history_turn_append`, `history_run_finish`, `history_compact`, `history_reap` |
| Whole session | `session_stats`, `session_export` | `session_import` |

Every op is in Python `okfgraph.client.OPS`, has a facade method on the
router (`okf.plan_start(plan_id, goal=...)`), a typed entry in the contract
and a recorded fixture in `tests/contract/okf-ops-1/`.

**Transcripts.** Entry ids are `msg:`, `cmp:` or `bsum:<conv>:<seq>`.
`transcript_append` creates the conversation on first use and refuses a
stale `expected_seq` with `REVISION_CONFLICT`. The head is a versioned row,
so `transcript_head`, `transcript_path` and `transcript_context` accept
`as_of`. `transcript_context` gives the window a model sees: a compaction
replaces the entries it covers. `transcript_redact` removes content and
deletes the blob when no other entry references it.

**Blobs.** Content over 4096 bytes, and any non-empty tool output, is stored
as a blob keyed by a BLAKE3 derive-key hash (context
`okfgraph.session_blob.v1`) and sent as base64. The entry keeps an empty
string for text and `null` for structured content. `blob_get` reads ranges:
default 1 MiB, maximum 4 MiB, with an `eof` flag.

**Plans.** `plan_start` begins at revision 1. Each mutation takes
`expected_revision` and returns `status: "applied"` with the new revision,
or `status: "conflict"` with `conflict.reason`: `stale_revision`, `task_closed`,
`claimed` or `plan_exists`. Conflicts are data, not errors, so an agent can
re-read and retry without exception handling. `task_rescope` and
`goal_revise` record deviations (`drop_task`, `rescope_task`, `revise_goal`,
`change_acceptance`) in `plan_revisions`. `task_claim` has exactly one winner
under concurrent claims (tested with eight threads).

**History.** `history_run_start`, `history_turn_append` and
`history_run_finish` record a run; `history_turn_append` creates a stub run
if none exists. `history_recall` searches turn text and run goals.
`history_reap` marks runs whose owner is gone as `interrupted` and releases
their task claims as the `system` actor.

**Export and import.** `session_export` writes an `okfgraph.session.v1`
document; `session_import` accepts it only into an empty session store,
validates the whole document first and rebuilds the edges from columns.

## Error codes

New: `REVISION_CONFLICT` (Refused) and `UNKNOWN_CONVERSATION`,
`UNKNOWN_ENTRY`, `UNKNOWN_BLOB`, `UNKNOWN_RUN` (NotFound). Python
`okfgraph.errors.STATE_CODES` carries the same set.

## Performance: periodic checkpoints

Ladybug keeps a new version of a row on every `SET` until a checkpoint. The
transcript head is updated on every append, so append latency grew linearly
(3.5 → 6 ms over 5,000 appends), and the automatic checkpoint waited for a
large WAL and then stalled for about 6 s. An explicit `CHECKPOINT` costs
about 150 ms regardless of the interval, so session writes now run one every
1,000 writes. A failed checkpoint is ignored; the next one retries.

Measured through the Router over 10,000 appends:

| p50 | p95 | p99 | max |
|---|---|---|---|
| 3.74 ms | 4.19 ms | 5.16 ms | 239 ms (checkpoint) |

Building the context window over all 10,000 entries takes about 150 ms.

## Upgrade notes

See [`migration-guide.md`](migration-guide.md#from-019-to-020). `CONTRACT`
stays `okf-ops/1`; no existing op changed shape.
