# Quick reference — OKFgraph 0.21.5

One-page reference for the Rust-backed release. For explanation, see
[`docs/rust-architecture.md`](rust-architecture.md) and
[`docs/migration-guide.md`](migration-guide.md).

## Install

```bash
pip install "okfgraph[cpu]"              # CPU ONNX Runtime
pip install "okfgraph[gpu]"              # NVIDIA GPU ONNX Runtime
pip install "okfgraph[cpu,pdf]"          # `pdf` is a no-op alias
pip install "okfgraph[gpu,pdf]"          # PDF/Office is bundled
```

Use one of `cpu` or `gpu`, never both. Supported: Windows x64, Linux x86_64,
macOS arm64; Python 3.12–3.14. One wheel carries the facade, the Rust core and
the native PDF/Office plugin; `pdf` remains an accepted alias.

**Upgrading from 0.21.4 to 0.21.5:** patch release for PDF and markdown image
reporting. Pins move to `embroider =0.17.2` and `bobine =0.13.2` (bobine fixes
PDF bitmap placement/captioning and restores vector figures in `Auto`;
embroider adds ONNX Runtime preflight diagnostics). PDF ingest forwards bobine's
`report` (`status`, page counts, `issues`, `stage_timings`) and surfaces
degraded runs/issues in `warnings`, and exposes `render_dpi`,
`min_figure_area_pts` and `append_unreferenced_images` via settings, CLI, MCP
and ingest params. Markdown ingest/import warn on skipped pictures
(`skipped_image_count` / `skipped_images`), and `okf doctor` reports
`missing_image` findings. Schema stays v12, `okf-ops/1` keeps the 85 graph ops
and default builds are unchanged.

**Upgrading from 0.21.3 to 0.21.4:** patch release for traversal, single-signal
search and import errors. `traverse` follows only the named relationship
(`CONTAINS` is the default; pass `LINKS_TO` for linked concepts) and
`link_kinds` works. `search` takes `retrieval=hybrid|vector|keyword` (`keyword`
never calls the embedder; refused with `rank=ppr`, `query_vector`, `efs`, or
images). `import_file` returns `BAD_VALUE` for unreadable or unparseable files
instead of an empty `concept_id`, and `import_files` adds a `failed` list
(`path`, `error`) when any file fails. Schema stays v12, `okf-ops/1` keeps the
85 graph ops and default builds are unchanged.

**Upgrading from 0.21.2 to 0.21.3:** patch release for the opt-in `http-embed`
backend: `image_api_key_env` scopes the image-lane token, omitted lanes are
disabled explicitly with `"none"`, `HttpBackend::with_timeout` /
`with_concurrency` (and `Settings.http_timeout_ms` / `http_concurrency`) tune
the timeout and bounded batch pool, and transient `EXTERNAL_UNAVAILABLE` lane
failures retry while permanent `CONFIG_INVALID` stays cached. Schema stays v12,
the 85 graph ops are unchanged and default builds are unchanged.

**Upgrading from 0.21.1 to 0.21.2:** additive `http-embed` feature (implies
`external`, links no `ort`) and `okfgraph::embed::http::{HttpBackend,
HttpEndpoint}` per-graph selection for text, image and rerank over HTTP; schema
stays v12, the 85 graph ops are unchanged and default builds are unchanged.

**Upgrading from 0.21.0 to 0.21.1:** patch release; no schema, op, API or
server change. `mordant` moves from `=0.12.0` to `=0.13.0` (additive Rust APIs
only); no reindex or re-embed needed.

**Upgrading from 0.20 to 0.21:** no schema, op-contract or default-server
change (`okf serve --mode full` is unchanged; schema stays v12 and the 85-op
`okf-ops/1` vocabulary is unchanged). New: `okf serve --mode session` (and
the lean `canette` binary) serves the 37 session ops plus `ping`/`status` and
the lease/shutdown routes, refuses graph ops with `FEATURE_DISABLED` naming
session mode, and never loads a model. Release archives now carry `canette`
next to `okf` and `okf-mcp`.

**Upgrading from 0.17 to 0.18:** `okf serve` wants a bearer token on every
route but `GET /health` (401 `AUTH_REQUIRED`), binds loopback only, and
refuses a non-loopback `Host` (421 `HOST_REFUSED`). The token is in
`<db>.serve.token`, named by the discovery record; `connect` helpers read it
for you. `--no-auth` turns it off.

**Upgrading from 0.16 to 0.17:** the first open upgrades a graph's ladybug
storage (49 → 53, one way). Back up `graph.db` (and `graph.db.wal`) first.

Rust crate:

```toml
okfgraph = "0.21"                      # store, producer-sqlite, embed, external, vision
okfgraph = { version = "0.21", default-features = false, features = ["client"] }
```

Features: `meta` (settings, model metadata, ops, contract), `client` (async
HTTP client), `client-blocking`, `store` (LadybugDB + router), `producer-sqlite`,
`embed`, `external`, `http-embed`, `vision`, `cli`, `server`, `mcp`, `pdf`. The
`pdf` feature is a marker read by `build_features()`; the converter itself is
the separate `okfgraph-pdf` plugin. `http-embed` implies `external` and links
no `ort`: select HTTP text, image and rerank lanes per graph with
`okfgraph::embed::http::{HttpBackend, HttpEndpoint}`. Embeds batch by
`import.batch_size` (default 32, flattened `Settings.batch_size`) with up to 4
concurrent requests; base64 vectors fall back to JSON arrays; image and rerank
lanes resolve lazily on first use. See `docs/external-api.md`. A build with
`store` needs `LBUG_VERSION=0.23.1`; on Windows also
`CXXFLAGS_x86_64_pc_windows_msvc=-DNOMINMAX`.

## First graph

```bash
okf init --db-path graph.db --embedding-dim 512
okf import --all --bundle-root ./notes --db-path graph.db
okf search --db-path graph.db "how does retrieval work?"
okf export --output-dir ./export --flavor okf --db-path graph.db
```

```python
from okfgraph import OKFRouter

router = OKFRouter(db_path="graph.db", bundle_root="./notes")
router.import_bundle()
hits = router.search("how does retrieval work?", limit=5)
router.close()
```

## CLI verbs (30)

`init`, `model-info`, `import`, `ingest`, `search`, `read`, `traverse`,
`export`, `images`, `image`, `shell`, `broken-links`, `repair-links`,
`retitle-thoughts`, `diff`, `doctor`, `lint`, `produce`, `reindex`,
`reembed`, `deleted-list`, `deleted-recover`, `delete`, `deleted-purge`,
`detach`, `update`, `supersede`, `serve`, `setup`, and the Rust-only
`settings` (merged settings, or `--schema`).

`okf --help` shows global settings flags; `--json` emits the canonical
`{ok, op, data, warnings, error}` envelope. Exit codes: `0` success, `2`
usage, `1` state/outcome error.

`okf --version --json` prints one object, outside the envelope:
`{version, contract, features, ort, lbug}`. `contract` is `okf-ops/1`,
`features` is what `/health` reports (`embed`, `external`, `http-embed`,
`vision`, `pdf`, `producer-sqlite` among them), `ort` is the ONNX Runtime
release the build expects (`1.31.1`; the runtime is loaded dynamically) and
`lbug` the ladybug
crate version. `null` means the engine is not compiled in. Plain
`okf --version` still prints `okf 0.21.5` on one line,
`canette --version` prints `canette 0.21.5`, and `--version --json` is the
form a program parses.

`okf ingest --kind pdf --pdf-path` takes one or more files, folders, or
`*?` patterns, plus optional `--routing-mode`, `--no-extract-images`,
`--render-dpi` (72..=600), `--min-figure-area-pts` (>= 0), and
`--no-append-unreferenced-images`. Multiple matches are deduplicated and
sorted; the result is a per-file `data.files` report and the first failure is
the envelope error. Each converted PDF includes bobine's `report` (`status`,
`pages_total`, `pages_done`, `pages_fast`, `pages_surgical`,
`pages_full_structure`, `issues`, `stage_timings`), and degraded runs or page
issues (`model_fallback`, `missing_figure`, etc.) are surfaced in `warnings`.
For markdown ingest/import, local pictures outside the bundle root, missing on
disk, or using unsupported paths (`C:/...`, `file:...`, invalid `okf-asset://`)
are skipped with one warning per picture (and reported in `skipped_image_count`
/ `skipped_images` and `okf doctor`'s `missing_image` check); the outside-root
safety refusal stays the default.

**Image ingest and reembed (0.18.3).** `okf ingest --kind image --image-path
F|DIR [--caption TEXT] [--concept-id ID] [--folder DIR] [--materialize]` turns
each png/jpeg/gif/webp file into one concept (format read from the bytes;
`title` defaults to the file stem, `type` to `image`), copies the bytes to
`<root>/_assets/<sha256-prefix>.<ext>` and references
`![caption](okf-asset://<id>)`. A directory is non-recursive and reports what
it cannot take in `skipped`. `mode=text` captions; `mode=optional|omni` uses
the paired vision lane, and an implicit lane with no partner for the graph's
text model falls back to captions. `okf reembed [--dry-run] [--images
strict|reembed|demote]` (default `strict`) plans image rows before dropping an
index: `reembed` re-encodes vision rows with a paired vision lane (ingest
`mode=optional|omni`), `demote` moves every image row to the text route from
its caption (ingest `mode=text`), and `strict` refuses a model change that
would orphan vision rows, naming remedies in `images.options`.

## Router ops (85)

Read-oriented: `search`, `read`, `traverse`, `embed`, `doctor`, `pin_info`,
`lanes`, `list_broken_links`, `list_deleted`, `list_images`, `get_image`,
`get_by_id`, `list_directory`, `provenance_verify_chain`,
`provenance_edit_history`, `provenance_agent_blame`, `annotations_on`,
`annotations_comments_on`, `annotations_open_items`, `annotations_versions`,
`annotations_export`, `annotations_enrich`, `code_entities_search`,
`code_entities_embedding_pins`, and the session reads listed below.

Write/ingest: `ingest`, `export_bundle`, `export_concept`, `import_bundle`,
`import_file`, `import_files`, `sync`, `update`, `supersede`, `delete`,
`repair_links`, `recover_deleted`, `purge_deleted`, `detach`, `diff`,
`reindex`, `reembed`, `provenance_record_commit`, `provenance_record_edit`,
`annotations_create`, `annotations_revise`, `annotations_retire`,
`annotations_import`, `code_entities_upsert_embeddings`, and the session
writes listed below.

### Session ops (0.20, schema v12)

Agent session state: transcripts, plans and run history. Each op is also a
Python facade method (`okf.transcript_append(conv_id, role=..., content=...)`).

| Area | Reads | Writes |
|---|---|---|
| Blobs | `blob_get` | `blob_put` |
| Transcript | `transcript_head`, `transcript_entry`, `transcript_path`, `transcript_context`, `transcript_list` | `transcript_create`, `transcript_fork`, `transcript_append`, `transcript_compact`, `transcript_rewind`, `transcript_redact` |
| Plan | `plan_get`, `plan_revisions` | `plan_start`, `task_add`, `task_update`, `task_complete`, `task_rescope`, `goal_revise`, `task_claim` |
| History | `history_run`, `history_runs`, `history_turns`, `history_compactions`, `history_touched`, `history_used`, `history_recall` | `history_run_start`, `history_turn_append`, `history_run_finish`, `history_compact`, `history_reap` |
| Whole session | `session_stats`, `session_export` | `session_import` |

- **Transcripts** are append-only. Entry ids are `msg:`, `cmp:` or
  `bsum:<conv>:<seq>`. `transcript_append` creates the conversation on first
  use; `expected_seq` refuses a stale append with `REVISION_CONFLICT`.
  `transcript_context` returns the model-facing window (compactions replace
  the entries they cover); `as_of` reads past heads.
- **Blobs**: content over 4096 bytes, and any non-empty tool output, moves to
  a BLAKE3-addressed blob (base64 on the wire). `blob_get` reads ranges
  (default 1 MiB, max 4 MiB) and reports `eof`.
- **Plans** are revisioned. Mutations take `expected_revision`; a stale
  revision, a closed task, a held claim or an existing plan comes back as data
  (`status: "conflict"` with `conflict.reason: stale_revision | task_closed | claimed |
  plan_exists`), not as an error. `task_claim` has one winner under
  concurrency; `release: true` gives the claim back.
- **History** records runs and turns; `history_recall` is full-text over
  turns and runs; `history_reap` marks runs whose owner died as
  `interrupted` and releases their task claims.
- **Export/import** use the `okfgraph.session.v1` document; import requires
  an empty session store and validates before writing.
- **Checkpoints**: the store runs a Ladybug `CHECKPOINT` every 1,000 session
  writes. This keeps `transcript_append` under 5 ms p95; the checkpoint
  itself takes about 150–250 ms.

**Schema v12 (0.20).** Adds the session tables (`Conversation`, `Entry`,
`Head`, `Blob`, `Plan`, `Task`, `TaskRevision`, `Agent`, `Run`, `Turn`,
`Compaction`; edges `PARENT`, `IN_CONV`, `FORKED_FROM`, `REPLACES`,
`HAS_BLOB`, `IN_RUN`, `BY_AGENT`, `COMPACTS`) plus FTS indexes over entry
text, turn text and run goals. Writable owners migrate
v11 in place on first open; read-only opens of v11 refuse naming `okf serve`.

**Schema v11 (0.19).** Writable owners migrate v10 graphs in place on first
open (recorded in `provenance.migrated_from`/`migrated_at`); a read-only open
of v10 refuses naming `okf serve`. New ops cover BLAKE3-chained `EditEvent`
provenance, CodeRadar-parity annotations with `coderadar.annotations.v1`
export/import and enrichment, and `CodeEntity` vectors; explicit `int8` is
honored on CPU with no silent FP32 fallback.

`search` accepts `retrieval=hybrid|vector|keyword` (`keyword` needs no
embedder, but refuses `rank=ppr`, `query_vector`, `efs` and images); `traverse`
follows only the named `relationship` (default `CONTAINS`; use `LINKS_TO` for
links) and `link_kinds` filters edge kinds; `import_file` returns `BAD_VALUE`
for a file it cannot read or parse, while `import_files` keeps going and lists
failed files under `failed` (`path`, `error`).

`ingest` accepts `kind=md|pdf|thoughts|bib|image`; `reembed` accepts
`dry_run` and `images=strict|reembed|demote` (default `strict`).

`init` is CLI-only; it is not a router op.

## Settings file and schema

```bash
okf --settings okf.json serve --port 0      # TOML < env < file < flags
echo '{"db_path": "g.db"}' | okf --settings - settings   # merged settings
okf settings --schema                       # JSON Schema of every setting
```

The file holds one JSON object of canonical names (as in the schema) plus
`roots` (`{alias: path}`). `$schema` is ignored; any other unknown key is
`CONFIG_INVALID`. Each schema property has `x-okf: {section, env, flag, mcp,
show_when?}`, and `show_when` is `{setting: [values]}`, all of which must
hold.

## Serve and clients

```bash
okf serve --listen 127.0.0.1:8765                 # TCP
okf serve --port 0                               # 127.0.0.1, a free port
okf serve --listen unix:///tmp/okfgraph.sock     # POSIX UDS
okf serve --port 0 --idle-exit 600               # exit after 10 idle minutes
okf serve --no-auth                              # no bearer token (warns)
okf serve --listen 0.0.0.0:8765 --allow-remote   # non-loopback: opt in
okf serve --mode session --port 0                # 37 session ops + ping/status, no model
canette --db-path .silk/session.okf --port 0     # lean session-only binary (same core)
```

`--mode session` (and `canette`, whose only mode is session) accepts the 37
session ops plus `ping` and `status` and the lease/shutdown routes; any other
op answers `FEATURE_DISABLED` with `fields.mode = "session"` and a remedy
naming `--mode full`. The wire contract stays `okf-ops/1`; `/health` adds
`mode: "session"` and lists the 37 session ops + `ping` + `status` (39). Build
canette lean with `cargo build --release --no-default-features --features
server --bin canette` (no `ort`, `image` or `rusqlite`). `ping` returns
`{pong: true, mode: "session"}` and `status` returns the same data as
`/health` inside the `okf-ops/1` envelope; `okfgraph.client.CONTROL_OPS`
names both for the Python client while the 85 graph `OPS` stay unchanged.

```python
from okfgraph import OKFClient, connect, discover, token_for

client = connect("graph.db")      # discovery + token; None without an owner
client = client or OKFClient("http://127.0.0.1:8765", token=token_for("graph.db"))
client.health()
client.search("retrieval", limit=5)
```

HTTP: `GET /health`, `GET /ops`, `POST /ops/<op>`, `/jobs`, `/leases`,
`POST /admin/shutdown`, `/mcp`.

```bash
TOKEN=$(cat graph.db.serve.token)
curl -s localhost:8765/health | jq .data        # no token on /health
curl -s -H "Authorization: Bearer $TOKEN" localhost:8765/ops
curl -s -H "Authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' \
  -d '{"query": "retrieval", "limit": 5}' localhost:8765/ops/search
```

**Auth (0.18).** `okf serve` writes a fresh bearer token to
`<db>.serve.token` (mode 0600; on Windows an ACL for the current user only)
and names it in the discovery record (`token_file`, `auth: true`). Every
route but `GET /health` wants `Authorization: Bearer <token>`, else 401
`AUTH_REQUIRED` (with `WWW-Authenticate: Bearer`); `/mcp` too. Requests whose
`Host` is not loopback (`localhost`, `*.localhost`, a loopback IP) get 421
`HOST_REFUSED` (DNS rebinding). `okf serve` binds loopback only: another
address is `CONFIG_INVALID` without `--allow-remote`, which also drops the
`Host` check. `--no-auth` writes no token (`auth: false`). Clients read the
token from the record's file, else from `$OKFGRAPH_TOKEN`; the Rust
`OkfClient::connect`, `okf` (borrowing a live owner) and `okf-mcp --connect`
do this themselves.

**Jobs (0.18).** `JOB_OPS`: `reembed`, `import_files`, `import_bundle`, `sync`,
`produce`, `reindex`, `export_bundle` (`POST /jobs/<op>`). One job at a time:
a second one, or a write over `POST /ops/<op>`, is 409 `JOB_IN_PROGRESS`
(`REEMBED_IN_PROGRESS` while a reembed runs) naming `fields.job`; reads keep
working. `GET /jobs/<id>/events` streams Server-Sent Events: `progress` on
each change, then one `done`, `failed` or `cancelled` with the final view.
A view has `progress {fraction, done, total, message}` and `cancellable`.
`reembed` and `import_files` (16 files per batch) report progress and stop at
the next batch on `POST /jobs/<id>/cancel`; a cancelled import reports
`imported {files, total}` and `resumable: true` (rerun it to finish). Other
job ops can be cancelled only while queued.

**Lifetime (0.18).** `POST /leases {client, pid}` gives `{lease_id, ttl: 60}`;
renew with `POST /leases/<id>/renew` before `ttl`, release with
`DELETE /leases/<id>`. `--idle-exit SECONDS` stops the owner once it had no
live lease, no unfinished job and no request (`GET /health` does not count)
for that long. `POST /admin/shutdown` stops it like Ctrl+C. `/health` adds
`auth`, `leases`, `jobs` and `idle_exit`. `okf` and `okf-mcp --connect` hold
a lease while they use an owner.

`/health` names the op contract (`contract: "okf-ops/1"`), the crate
`version`, the build's optional `features` and an `op_catalog` (each op's
`read`/`write` kind and whether it can run as a job). A client accepts an
owner with the same contract major (0.17). `pins` shows, per lane (`embed`,
`image`), the graph's pinned space (`db_pin`), the loaded engine's
(`engine_pin`), `engine_loaded` and `match`, without loading an engine; a pin
refusal carries the same `db_pin` / `engine_pin` in `fields`. What an
`external` host must answer: `docs/external-api.md`.
Jobs are in-memory and non-durable. A reembed job claims the active slot
before it is queued; every HTTP op, job and MCP tool shares one owner lock.

Discovery file `<db>.serve.json` (format 1): `{format, url, pid, db_path
(canonical), started_at (Unix seconds), version, contract, auth, token_file}`.
It is written
atomically, only after the database is open and locked, so "the file exists"
means "ready". A clean exit removes it; a killed owner leaves it stale, and the
next owner replaces it (clients check `/health` before trusting it).

When another process holds the database, `okf serve` exits with code **3** and
prints one JSON line on stderr: `{"kind": "locked", "code": "DB_LOCKED",
"db_path", "holder_pid", "holder_url", "fix"}`. `holder_*` come from the
holder's record and are `null` without one.

Ctrl+C, SIGTERM (Unix) and Ctrl+Break, console close or system shutdown
(Windows) stop `okf serve` cleanly: in-flight requests finish, running jobs
are cancelled (a reembed stops at its next batch; up to 60 s), then the record
is removed. `okf serve` reads no stdin and needs no TTY.

```bash
okf-mcp                                   # stdio, direct DB
okf-mcp --connect http://127.0.0.1:8765   # proxy through owner
```

## Common settings

| Setting | Purpose |
| --- | --- |
| `db_path` | Ladybug DB path; default `.okfgraph/okfgraph.db`. `OKFRouter`/`okf` create the file and parent dirs; `open_read_only` refuses a missing file |
| `bundle_root` | Markdown root(s), `ALIAS=PATH` for multi-root. Defaults to `.` for the CLI and the DB parent for `serve`/MCP |
| `model_id`, `embedding_dim` | Text engine identity and width |
| `device`, `precision` | `cpu`/`cuda`, `auto`/`fp16`/`int8`/`fp32` |
| `enable_chunking`, `chunk_size`, `chunk_overlap` | Chunking contract |
| `mode` | Per-ingest image mode: `text`, `optional`, `omni` |
| `extension_dir` | Directory with `libvector`/`libfts` extensions |
| `allow_remote_images`, `allowed_image_domains` | SSRF opt-in and allowlist |
| `pdf_device`, `pdf_precision`, `pdf_idle_seconds` | PDF converter device, precision and warm idle window |
| `pdf_render_dpi`, `pdf_min_figure_area_pts`, `pdf_append_unreferenced_images` | Bobine PDF picture options: render DPI (`72..=600`), min figure area in pt² (`>= 0`), trailing unreferenced-image gallery |
| `wal_mode` | Accepted for compatibility; no-op since 0.16.0 |

Config file: `okfgraph.toml` in the working directory or user config dir.
CLI flags override environment variables, which override TOML.

## Environment

| Variable | Purpose |
| --- | --- |
| `OKFGRAPH_DB`, `OKFGRAPH_DIM`, `OKFGRAPH_MODEL`, `OKFGRAPH_BUNDLE` | Common settings aliases |
| `OKFGRAPH_NO_SERVER=1` | Force CLI/MCP to open the DB locally |
| `OKFGRAPH_TOKEN` | Bearer token a client sends when the discovery record names no token file |
| `OKFGRAPH_PDF_PLUGIN` | Override native PDF plugin path |
| `OKFGRAPH_NO_CHUNKING` | Disable chunking (inverted `OKFGRAPH_ENABLE_CHUNKING`) |
| `OKFGRAPH_WRITE_LOCK_TIMEOUT` | Test-only lock timeout override |
| `OKFGRAPH_PARITY_READ_ONLY=1` | Force read-only parity runner |
| `OKFGRAPH_JOB_TEST_DELAY_MS` | Smoke-only job delay hook |
| `OKFGRAPH_ORACLE_ROOT`, `OKFGRAPH_ORACLE_TAG` | Tag-oracle overrides |
| `ORT_DYLIB_PATH`, `OKFGRAPH_ORT_DLL_DIRS` | ONNX Runtime library selection |
| `OKF_CRASH_DIR` | Crash report directory |

## Error codes

Closed set shared with Python 0.15, plus the additions marked below:

- Usage: `BAD_VALUE`, `MISSING_PARAM`, `FILE_NOT_FOUND`, `CONFIG_INVALID`
- State: `UNKNOWN_CONCEPT`, `UNKNOWN_ASSET`, `NOT_RECOVERABLE`, `DETACHED`,
  `DETACH_REFUSED`, `PURGE_REFUSED_ABSENT_ROOT`, `SEARCH_UNAVAILABLE`,
  `WRITE_LOCK_TIMEOUT`, `DB_LOCKED`, `DIM_MISMATCH`, `MODEL_PIN_MISMATCH`,
  `PRECISION_PIN_MISMATCH`, `SPACE_PIN_MISMATCH`, `IMAGE_PIN_MISMATCH`,
  `VISION_INCOMPATIBLE`, `EXTERNAL_UNAVAILABLE`, `CONVERSION_FAILED`,
  `NO_ORT_RUNTIME`, `EMBROIDER_TOO_OLD`, `REEMBED_IN_PROGRESS`,
  `JOB_IN_PROGRESS` (0.18: another job, or a write during a job, is running),
  `AUTH_REQUIRED` (0.18: missing or wrong bearer token, 401),
  `HOST_REFUSED` (0.18: `Host` is not loopback, 421),
  `FEATURE_DISABLED` (0.17: the build left out a feature the op needs),
  `CONTRACT_MISMATCH` (0.17: the database's owner speaks another op contract),
  `REVISION_CONFLICT` (0.20: a transcript append with a stale `expected_seq`),
  `UNKNOWN_CONVERSATION`, `UNKNOWN_ENTRY`, `UNKNOWN_BLOB`, `UNKNOWN_RUN`
  (0.20: session lookups), `INTERNAL`
- Outcome: `DOCTOR_FINDINGS`, `LINT_ERRORS`, `DIFF_DIFFERENT`

Unknown codes normalize to `INTERNAL`. Empty Python `fields` are `null`.

## Files and paths

| Path | Meaning |
| --- | --- |
| `<db>.lock` | Inter-process write lock; compatible with Python `fasteners` |
| `<db>.serve.json` | Live `okf serve` discovery record |
| `<db>.serve.token` | The owner's bearer token, 0600 (Windows: an ACL for the current user); removed on a clean exit |
| `<root>/.okf-trash/<stamp>/` | Trashed source files (recoverable for 24 h) |
| `<root>/_assets/` | Bundled image assets |
| `OKF_CRASH_DIR` or platform state dir | Redacted crash reports (newest 20) |

## Verification shortcuts

```bash
cargo fmt --all -- --check
cargo deny check
cargo clippy --workspace --all-features --all-targets -- -D warnings
cargo test --workspace --all-features --lib
python parity/tools/run_matrix.py
python parity/tools/check_coverage.py
python parity/tools/check_perf_bench.py
```
