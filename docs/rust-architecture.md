# Rust architecture (0.21.5)

This is the architecture of the shipped implementation. The older
`docs/architecture.md` is retained as historical Python 0.15 design evidence.
See [`docs/README.md`](README.md) for the full documentation map and
[`quickref.md`](quickref.md) for command/ops/environment lookup.

## Ownership

One `Router` owns one database. The HTTP server `okf serve`, the stdio MCP
server, the CLI and the Python facade either create that owner or borrow a
live one through the discovery file `<db>.serve.json`. A stale discovery file
is verified against `GET /health` before use. Since 0.21 the same server core
also runs as `canette`, the lean session-only binary (`--mode session` as its
default and only mode; see below).

All ops run through `Router::call`. The server serializes them with one
per-owner `op_lock`; writes additionally take a 300 s inter-process
`<db>.lock` compatible with Python `fasteners`. Cancellation stays lock-free
and cooperative. HTTP ops, jobs and the MCP tools all pass through that same
`op_lock`. Every op in `JOB_OPS` (`reembed`, `import_files`,
`import_bundle`, `sync`, `produce`, `reindex`, `export_bundle`) is accepted
only while no job runs, and a `reembed` job claims its slot before the queued
record is published.

`okf serve` writes the versioned discovery file (`format: 1`, with `version`,
`contract`, `auth` and `token_file`) atomically, only after the database is
open and locked, and removes it with the token file on a clean exit; Ctrl+C,
SIGTERM and the Windows console signals cancel running jobs first. A database
held by another process exits 3 with one JSON line naming the holder.

## HTTP surface: access, jobs and lifetime

One axum app, one middleware (`guard`), one `AppState` holding the router, the
`op_lock`, `Access`, `JobManager`, `LeaseManager`, `Activity` and the stop
notify.

**Access (OKF-7).** `Access { token, allow_remote }` carries the bearer token.
`guard` answers 421 `HOST_REFUSED` when the `Host` header is not loopback
(`localhost`, `*.localhost`, a loopback IP), `--allow-remote` excepted; then it
lets `GET /health` through and compares `Authorization: Bearer` byte by byte
in constant time on every other route, `/mcp` included, answering 401
`AUTH_REQUIRED` with `WWW-Authenticate: Bearer`. `okf serve` binds loopback
only; another address is `CONFIG_INVALID` without `--allow-remote`. Before the
discovery record is written it writes the token: 64 random hex characters to
`<db>.serve.token`, mode 0600, or on Windows an ACL for the current user
instead, set before the token lands. `--no-auth` writes no token, sets
`auth: false` and warns on stderr.

**Jobs (OKF-5).** `JobManager` keeps job views in memory next to the cancel
flags. Submitting a job while another runs, or a write over `POST /ops/<op>`
while any job runs, is refused at once with 409 `JOB_IN_PROGRESS`
(`REEMBED_IN_PROGRESS` during a reembed) and `fields.job`; reads keep working.
A view carries `progress {fraction, done, total, message}` and `cancellable`.
`GET /jobs/<id>/events` serialises the same view as Server-Sent Events over
`futures_util::stream`: one `progress` event per change, then exactly one
`done`, `failed` or `cancelled` with the final view. Cancellation is
cooperative: a reembed and a job-lane `import_files` (batches of 16,
`ops::IMPORT_JOB_BATCH`) stop at their next batch and commit what finished; a
cancelled import reports `resumable` and `imported {files, total}`, and
rerunning it finishes the work. Other job ops stop only while still queued.

**Lifetime (OKF-6).** `LeaseManager` holds `lease_id -> {client, pid,
expires}` with a 60 s `LEASE_TTL`. `POST /leases`, `POST /leases/<id>/renew`
and `DELETE /leases/<id>` take, extend and drop one. `Activity` counts
in-flight requests, so `--idle-exit SECONDS` can stop the owner once no live
lease, no unfinished job and no request (`GET /health` aside) was seen for
that long. `POST /admin/shutdown` fires the same stop notify as a signal; both
run the graceful shutdown that cancels jobs, waits up to 60 s, then removes
the discovery record, the token and a Unix socket. `/health` reports `auth`,
`leases`, `jobs` and `idle_exit`. `okf` and `okf-mcp --connect` take a lease
while they borrow an owner; the blocking client's `OpHttpClient::lease`
renews it on a thread until its guard drops.

## Session mode and Canette (0.21, M1b)

`ServerMode` (`full`, the default, or `session`) travels in `ServeOptions`
into `AppState`. In `session` mode `/ops/<op>` accepts the 37 `SESSION_OPS`
(schema v12 transcript, blob, plan, history and session ops) plus the control
ops `ping` and `status`; `/leases`, `/admin/shutdown`, `/health`, the discovery
record, `<db>.lock`, the BLAKE3 blob store and the 1,000-write checkpoint
policy are the same code as a full owner. Any other op (or any job submission)
is refused with HTTP 403 `FEATURE_DISABLED` on the normal `okf-ops/1`
envelope: the message names session mode, `fields.mode = "session"`, the
remedy names `--mode full`, and there is no new contract name. `/health` adds
`mode: "session"` and advertises the 39 accepted ops (`37 + ping + status`);
`/ops` returns the same subset. No model is ever loaded in session mode:
the embedder, vision and reranker pools stay lazy and `/health.pins` reports
`engine_loaded: false`. In `full` mode the `/health` payload and every
existing op are unchanged.

`canette` is a root-package `[[bin]]` (`src/bin/canette.rs`, `required-features
= ["server"]`) that parses the same settings sources and serve flags and calls
`server::serve_with` with `mode: ServerMode::Session`. Built with
`--no-default-features --features server`, its dependency tree has no `ort`,
`image`, `rusqlite`, `libsqlite3-sys` or `bobine` (`scripts/check_canette_tree.py`,
run in CI with the session test); the graph database stays because the session
tables are schema v12. The release workflow builds, smokes (`--version --json`
with `--canette`), stages and attaches `canette` next to `okf` and `okf-mcp`.
Size and cold-start measurements are in `CHANGELOG.md` under 0.21.0.

## Features and the client build

The crate is split by feature so a program that only talks to an owner links
none of the engines:

| Feature | Brings |
| --- | --- |
| `meta` | settings, settings schema, model metadata (embroider `registry` only), op vocabulary, op contract, errors |
| `client` / `client-blocking` | async `OkfClient` and discovery / the blocking `OpHttpClient` |
| `store` | LadybugDB, the router and every op that touches a graph |
| `producer-sqlite` | the SQLite producer (`produce`, `sync`) |
| `embed` / `vision` / `external` | the in-process ONNX lanes / image encoding / HTTP lanes |
| `http-embed` | opt-in HTTP-only backend: implies `external`, links no `ort`, and selects per-graph text, image and rerank endpoints through `embed::http` |
| `cli` / `server` / `mcp` / `pdf` | the adapters; `pdf` is a marker reported by `build_features()` (the converter is the separate `okfgraph-pdf` plugin) |

The defaults are `store`, `producer-sqlite`, `embed`, `external` and
`vision`. An op whose feature is missing answers `FEATURE_DISABLED`.
`scripts/check_client_tree.py` keeps `client` free of lbug, SQLite, ORT,
tokenizers, hf-hub, ndarray, bobine, image and axum; `server` alone is enough
to build the `canette` binary (no `embed`, `vision`, `external` or
`producer-sqlite`), and `scripts/check_canette_tree.py` enforces its tree.

`http-embed` is opt-in (implies `external`, no `ort`):
`embed::http::{HttpEndpoint, HttpBackend}` selects per-graph text, image and
rerank endpoints and `apply` fills the flat external settings, so `Router`
uses the HTTP lanes for `search`, `ingest`/`import_*`/`update`, `reembed`,
image embeddings/reembed and `cross_rerank`. Embeddings batch by
`import.batch_size` (default 32) with bounded concurrency (default 4, up to 16
through `http_concurrency` or `with_concurrency`); text and image requests ask
for base64 little-endian f32 vectors and fall back to JSON arrays. Omitted
image/rerank lanes are set to `"none"` (disabled) rather than falling back, and
`image_api_key_env` scopes the image-lane bearer token. Space pins are checked
on every path before a request is sent, and image/rerank lanes resolve lazily
on first use: a host missing that model returns `CONFIG_INVALID` naming the
lane and model on that call instead of failing `Router::open`. Transient
`EXTERNAL_UNAVAILABLE` lane failures retry on the next call while permanent
`CONFIG_INVALID`/pin failures stay cached.

## Op contract

`meta::contract` types the params of every served op (trait `Op`, and
`JobOp` for ops that can run as jobs) and the outputs whose shape is fixed;
each type keeps a flattened `rest` map, so nothing is dropped. The contract is
versioned (`okf-ops/1`); `/health` reports it with the version, the built
features and the op catalog, and `OkfClient::connect` refuses another major
(`CONTRACT_MISMATCH`). The recorded fixtures in `tests/contract/okf-ops-1/`
cannot change without a new major (`scripts/check_contract_fixtures.py`).

The 0.21.5 catalog has **85 router ops**. 0.21 added no graph op: it added
session mode and the session-only control ops `ping` and `status`
(`SESSION_CONTROL_OPS`, accepted by the server and client in session mode but
not part of `OP_NAMES` or Python `OPS`). 0.21.1 was a dependency-pin patch
(`mordant =0.13.0`) with no op or schema change; 0.21.2 adds the opt-in
`http-embed` backend (`embed::http`) without adding an op or changing schema
v12; 0.21.3 hardens that backend (lane auth, `"none"` lanes, timeout and
concurrency knobs, transient lane recovery) with no op or schema change; 0.21.4
fixes named `traverse` relationships and `link_kinds`, adds single-signal
`search` (`retrieval`), and reports unreadable imports as errors; and 0.21.5
moves the bobine/embroider pins, forwards bobine's conversion report and
picture options, and warns on skipped markdown pictures, again without adding
an op or changing schema v12. 0.20
added 37 session ops (module `session`: `blob`, `transcript`,
`plan`, `history`, `export`) over the schema v12 tables; they write through
`session::write`, which wraps
`Store::with_write_tx` and runs a Ladybug `CHECKPOINT` every 1,000 session
writes, because updated rows (the transcript head) otherwise accumulate
versions and slow every later write. Before that, 0.19 had **48 ops**: the
original 30 plus 18 additive
`okf-ops/1` ops — five provenance (`provenance_record_commit`,
`provenance_record_edit`, `provenance_verify_chain`,
`provenance_edit_history`, `provenance_agent_blame`), ten annotation
(`annotations_create`, `annotations_revise`, `annotations_retire`,
`annotations_on`, `annotations_comments_on`, `annotations_open_items`,
`annotations_versions`, `annotations_export`, `annotations_import`,
`annotations_enrich`), and three code-entity vector ops
(`code_entities_upsert_embeddings`, `code_entities_search`,
`code_entities_embedding_pins`). `OP_NAMES`, `READ_OPS` and `WRITE_OPS` carry
the split; Python `okfgraph.client.OPS` lists the same 85 names and the
facade delegates each one without adding Python-side logic.

`client::OkfClient` also exposes the owner-facing surface added in 0.18: `connect`
finds the owner and its token, `with_token` pins one by hand, `job_events`
returns a `JobEvents` whose `next` yields one event, and `take_lease`,
`renew_lease`, `release_lease` and `shutdown` cover the owner's lifetime.
The 0.19, 0.20 and 0.21 additions use the same typed `Op` path and HTTP
`/ops/<op>` route (0.21's `ping`/`status` are server-handled session control
ops on the same envelope).

## Vector spaces and pins

A graph pins its embedding model, width, precision and vector space. The
in-process engine and an embroider host name an embroider space
(`embroider/<model>@<rev>:<precision>:<dim>:<max_len>:<tuning>:<contract>`);
a llama.cpp host that reports its model on `GET /v1/models` names
`gguf/<stem>+p<6hex>:<dim>` (file name plus a fingerprint of `n_vocab`,
`n_ctx_train`, `n_embd`, `n_params`, `size` and `ftype`); a declared external
host (no `/v1/models` identity) names `declared/<family>@<model_id>:<dim>`.
The three kinds never match, so a graph refuses the other kind with
`SPACE_PIN_MISMATCH` (`differs: "host"`), and `okf reembed` is the only way
across. A 0.17.0 `declared/...` pin on a llama.cpp host is accepted and
upgraded to the gguf space on the next write, with no re-embed.
`/health.pins` shows the graph's pin
next to the loaded engine's without loading one. A declared text lane sends
images to captions, since image vectors share the embroider text space.

**Code-entity vectors and consumer-owned pins.** Repo-scoped `CodeEntity`
vectors use the same schema width as `Concept`. `embedding_key` must be
`{model}#pp{preprocess_version}#{64 lowercase hex}` (the consumer's 64-hex
BLAKE3 dedup component); the upsert validates the key and width, skips rows
whose key is unchanged, nudges the HNSW `code_entity_embedding` index, and
records the repo's `{model, preprocess_version, precision}` pins in
`MetaText` beside the schema width. `code_entities_embedding_pins` reports
that shared space; `code_entities_search` refuses a query whose model,
preprocess version, width or precision differs from the repo pins
(`BAD_VALUE`) instead of mixing spaces. `CodeEntity.embedding` is intentionally
schema-coupled: a future model or MRL-width change needs an explicit v12
migration and re-embed, never an implicit reshuffle.

The pins are consumer-owned configuration. A database owner sets `model_id`,
`embedding_dim`, `precision` and `device` through the existing settings
surface at owner startup (and may pass `precision` on an upsert); OKFgraph's
generic defaults remain the pre-0.19 baseline (`google/embeddinggemma-2`,
512d, `device = "auto"`, `precision = "auto"`). No consumer's model or
precision is a global default — a CodeRadar-style graph, for example, gets
Gemma 2 / 512d / `int8` on CPU from CodeRadar's own configuration. Explicit
precision is fail-closed: `NativeEmbedder::open` and `NativeVision::open`
refuse an explicit `int8`/`fp16` tier the embroider registry ships no measured
artifact for, returning `CONFIG_INVALID` with a remedy instead of silently
falling back to FP32; generic `precision = "auto"` keeps its existing device
rule. The registry ships a measured INT8 artifact for `google/embeddinggemma-2`
on CPU.

## Store and connections

LadybugDB 0.23 (`lbug =0.23.1`, prebuilt core 0.23.1 pinned through
`LBUG_VERSION`) holds graph, vectors and FTS in one file at storage version 53.

`Store` owns a shared `Database`/`Connection` pair through `self_cell` behind
`Arc<Mutex<SharedConnection>>`:

- read-only stores open the DB read-only;
- writable stores use one connection for reads and writes;
- vector/FTS extensions load once per connection;
- each `with_write_tx` uses the same connection and commits atomically.

This keeps Python 0.15 connection lifetime behavior without per-query DB
opens. Pin checks are cached per `Router` and invalidated on writes.

`Router::open` is the writable constructor: it creates a missing database and
its parent directory, and it initializes a `:memory:` schema. `open_read_only`
still refuses a missing file. The graph width comes from the stored schema
`FLOAT[N]`, never from `Meta.embedding_dim`.

## Data model

Schema v12 (`SCHEMA_VERSION = 12`) is the supported schema. There are 28 node
tables and 17 relationship tables. The 0.20 additions are the eleven session
node tables (`Conversation`, `Entry`, `Head`, `Blob`, `Plan`, `Task`,
`TaskRevision`, `Agent`, `Run`, `Turn`, `Compaction`), the eight relationship
tables `PARENT`, `IN_CONV`, `FORKED_FROM`, `REPLACES`, `HAS_BLOB`, `IN_RUN`,
`BY_AGENT` and `COMPACTS`, and the FTS indexes `entry_fts`, `turn_fts` and
`run_fts` over entry text, turn text and run goals. The 0.19 additions are the
node tables `CodeEntity`, `Commit`, `EditEvent` and `Annotation`; the
relationship tables `TRIGGERED` (`Concept` → `EditEvent`), `TARGETS`
(`EditEvent` → `CodeEntity`), `SUPERSEDES`, `ANCHORED_IN` and `ABOUT`
(`Annotation` → `CodeEntity`); and the `code_entity_embedding` HNSW index on
`CodeEntity.embedding` (cosine, same parameters as the `Concept` index).
`Meta.embedding_dim` is never written by `okf init`; the width is adopted from
the schema `FLOAT[N]`.

Writable owners migrate a v11 graph idempotently before validation: additive
`IF NOT EXISTS` DDL, FTS index creation, and then a transaction that bumps
`Meta.schema_version` and records `session.migrated_from`/`migrated_at` in
`MetaText`, under the `<db>.lock` file lock. A v10 graph runs `migrate_v10_to_v11`
first, which creates the v11 vector index outside the transaction (Ladybug
rejects `CREATE_VECTOR_INDEX` inside an explicit transaction) and records
`provenance.migrated_from`/`migrated_at` with the version bump. An interrupted
migration re-runs cleanly and a repeated open is a no-op. A read-only
`Store::open` on an unmigrated v10 or v11 graph refuses with `CONFIG_INVALID`
and a remedy naming `okf serve`; run the writable owner once to migrate.
Older/schema-less graphs and newer-than-v12 schemas remain refused, and
`okf doctor` reports the schema version and v10→v11 migration state.

### Provenance, annotations and canonical ids

`src/canonical.rs` provides the shared lexical canonicalizers:
`normalize_file_path` normalizes Windows/POSIX separators, leading `./` and
duplicate slashes, preserves Unicode and case, refuses absolute/drive/`..`
paths and newlines; `normalize_canonical_id` applies that to the path half of
`<path>::<symbol>` or a file-only anchor. Annotation `about` keeps legacy
arbitrary targets (`commit:…`, branch-scoped strings, URLs) verbatim, refuses
empty/newline/nested `annotation:`/`comment:` targets, and otherwise
canonicalizes the id.

The provenance ledger is an append-only BLAKE3 hash chain:
`src/provenance.rs` encodes each `EditEvent` in a fixed canonical byte order
(length-prefixed strings, fixed 32-byte digests, explicit optional fields)
under `blake3::Hasher::new_derive_key("okfgraph.edit_event.v1")`; the API
exposes lowercase 64-hex digests while `EditEvent` stores 32-byte `BLOB`
columns. Genesis is `seq = 1` with empty `prev_event_id` and a zero
`prev_hash`; `provenance_record_edit` appends a whole batch in one write
transaction (one lock acquisition and one HTTP round trip), validates
`op_kind`/`status`/`based_on` and digest shapes, closes the prior active event
per target with `SUPERSEDES` and `valid_to`, and performs the lazy HEAD commit
closure when `head.sha` moved. `provenance_record_commit` is idempotent per
`(repo, sha)` and path-scoped. Because `valid_to` is part of the canonical
hash, closing events rehashes the affected suffix; the returned event hashes
are the final ones. `provenance_verify_chain` walks `seq` order and returns
every fault (contiguity, linkage, recomputed hash, enum/shape errors, digest
widths, head metadata mismatch) rather than stopping at the first.
`provenance_edit_history` and `provenance_agent_blame` read newest-first
history, targets, latest-per-file blame and chain summary.

`src/annotations.rs` ports CodeRadar's annotation contract: IDs
`annotation:<about>:<n>` / `comment:<about>:<n>` with monotonic `n` including
retired rows; a repair-or-refuse markdown linter (annotations require a flat
list/question-list shape, comments take prose/code/headings/tables); each
revision is an `Annotation` node closed with `valid_to` and linked by
`SUPERSEDES`; retired rows vanish from live reads but stay in version history.
Prefix scopes are exact (`a.py` matches `a.py` and `a.py::C`; `a.pyx` is
separate; `a.py/` does not match). `annotations_export` emits
`coderadar.annotations.v1`; `annotations_import` validates every row/version
before writing anything, preserves bodies, timestamps, `retired`, `branch`
and `n`, supports `skip` or `replace`, and verifies read-back before commit.
`annotations_enrich` answers many ids with two batched list queries for live
annotations/comments and recent `EditEvent`s (default five per entity), with
empty lists for unknown ids.

## Traverse

`traverse` follows only the relationship named by `relationship`; the name is
whitelisted in the store because it is rendered into the query text. The
default is `CONTAINS` (directories contain their concepts), `LINKS_TO` walks
link edges, and `PART_OF`/`INCLUDES_ASSET` target chunks and image assets.
`link_kinds` filters `LINKS_TO` edges one hop per query with parameterized
kind lists. Shortest path (`target=`) names no relationship and still crosses
every edge label.

## Search

`search` combines vector and FTS candidates with RRF, optional hub PPR,
chunk expansion, token budget, cross-encoder rerank, filters, and image
routes. `retrieval=hybrid` (default), `vector` or `keyword` selects both
signals or one; `keyword` never calls the embedder, and `vector`/`keyword`
are refused with `rank=ppr` while `keyword` also refuses `query_vector`,
`efs` and image targets. Both candidate queries use one shared connection;
row projection is limited to search-visible fields. Text, chunk and image
spaces are pinned and verified against the loaded engine, excluding volatile
`max_length`.

## Ingest

Import is delta-aware and transactional: vectors are encoded before any
destructive delete, then one write transaction replaces the concept, chunks,
links and ledger rows. `import_file` returns `BAD_VALUE` for a file that
cannot be read or parsed instead of an empty success; `import_files` keeps
going and reports failed paths and reasons in `failed`, absent when every file
parsed. File hashes are keyed root-relative after absolute normalization.
Remote images are fetched only after DNS/IP screening, with redirects disabled
and a 20 MiB body cap. Failed remote fetches keep a caption-row asset for
retry. A vision-route failure that is not a lane outage falls back to the same
caption row instead of aborting the import, and `okf-asset://` ids are
confined to one safe name inside the asset store.

## Image ingest and reembed

`ingest kind="image"` takes one png/jpeg/gif/webp file or a directory (no
recursion, name order; anything else is listed in `skipped`). The format is
read from the bytes, never the extension. Bytes are copied to the owning
root's `_assets/<content hash>.<ext>` and the concept body references
`![caption](okf-asset://<id>)`, so the ordinary import pipeline writes the
`ImageAsset` row, links `INCLUDES_ASSET`, and applies the normal caption or
vision route and pins. Re-ingesting the same bytes reuses one row and skips
re-encoding: both routes hash the caption or bytes before encoding, and an
alt-text/caption change is refreshed in place without a `write_epoch` bump.
Only the generated content-addressed copy
(`<32 lowercase hex>.<ext>`, bytes still hashing to the id) is deleted with
the last row; a hand-placed `_assets` file stays.

`reembed` plans image rows before touching indexes. `strict` (default) keeps
vision rows when their pinned partner still matches the configured text
model, reports precision/space or model drift, and refuses before any write
when the rows would no longer answer the text model; `images=reembed`
re-encodes vision rows from stored bytes with the configured paired vision
lane (requires ingest `mode=optional`/`omni` and refuses a text host whose
space cannot be reached); `images=demote` re-encodes every image row from its
caption and clears the vision pins (requires ingest `mode=text`). Both
cancellation and error exits rebuild the vector indexes. An implicit vision
lane that cannot pair with the graph's text model routes ingest to captions
instead of pinning unreachable vectors, and each pin group moves in one
transaction with the write that depends on it.

## Roots, writes and lifecycle

`src/roots.rs` owns alias validation, longest-prefix root matching and
namespaced key resolution; import, materialize, update and delete all write
through the owning root. Every write path checks `detach::require_attached`,
and `rebuild=defer|force` is honored on reattach. Delete stages the file move
and graph transaction so a failure rolls both back; trashed files stay
recoverable for 24 hours before purge.

## Bundled PDF plugin

The `okfgraph` wheel contains `okfgraph/_plugin/` with the native converter
(`addons/pdf`, `bobine` linked in). The plugin exports the stable C ABI
`okf_pdf_abi_version`, `okf_pdf_convert`, `okf_pdf_free`; the facade points
`OKFGRAPH_PDF_PLUGIN` at it before the first router call. `okf_pdf_convert`
accepts bobine's routing, device, precision and picture options
(`extract_images`, `render_dpi`, `min_figure_area_pts`,
`append_unreferenced_images`) and returns `HybridConverter::last_report()`
beside `md_path`, `image_dir` and `page_count` so degraded runs and page issues
(`model_fallback`, `missing_figure`, etc.) surface in `data.report` and
`Envelope.warnings`. A wheel or source build without the plugin returns
`CONVERSION_FAILED` with the install hint; a loaded plugin failure carries
`fields.path` and `fields.converter`.

## Security and diagnostics

`util::security` paths and SSRF rules, `util::extensions` scratch-DB load
verification, and `util::crash` redacted crash reports are part of the core.
Markdown image ingestion keeps the bundle-root boundary as the default and
emits per-picture warnings (outside bundle root, not found, unsupported path)
alongside `skipped_image_count` / `skipped_images`. `doctor` reports scored
findings (including `missing_image` for unlinked markdown picture references)
and portable `info` probes; host-specific probes are normalized only by name in
the parity gate.

## Python boundary

`bindings/python` is a PyO3 adapter with no business logic. The facade in
`python/okfgraph/` exposes only the documented public API. Native errors map
to Python exception classes through the same closed code set, and empty
`fields` serialize as `null`.

## Parity

`parity/` resolves the frozen Python 0.15 oracle from the
`python-oracle-0.15.0` git tag into a cached detached worktree. All parity
tools import from that worktree, so the old root package is absent from the
default tree. The full GPU matrix and paired performance benchmark are manual
release gates; hosted CI builds and smokes every target.
