# Rust architecture (0.18.3)

This is the architecture of the shipped implementation. The older
`docs/architecture.md` is retained as historical Python 0.15 design evidence.
See [`docs/README.md`](README.md) for the full documentation map and
[`quickref.md`](quickref.md) for command/ops/environment lookup.

## Ownership

One `Router` owns one database. The HTTP server `okf serve`, the stdio MCP
server, the CLI and the Python facade either create that owner or borrow a
live one through the discovery file `<db>.serve.json`. A stale discovery file
is verified against `GET /health` before use.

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
| `cli` / `server` / `mcp` / `pdf` | the adapters; `pdf` is a marker reported by `build_features()` (the converter is the separate `okfgraph-pdf` plugin) |

The defaults are `store`, `producer-sqlite`, `embed`, `external` and
`vision`. An op whose feature is missing answers `FEATURE_DISABLED`.
`scripts/check_client_tree.py` keeps `client` free of lbug, SQLite, ORT,
tokenizers, hf-hub, ndarray, bobine, image and axum.

## Op contract

`meta::contract` types the params of every served op (trait `Op`, and
`JobOp` for ops that can run as jobs) and the outputs whose shape is fixed;
each type keeps a flattened `rest` map, so nothing is dropped. The contract is
versioned (`okf-ops/1`); `/health` reports it with the version, the built
features and the op catalog, and `OkfClient::connect` refuses another major
(`CONTRACT_MISMATCH`). The recorded fixtures in `tests/contract/okf-ops-1/`
cannot change without a new major (`scripts/check_contract_fixtures.py`).

`client::OkfClient` also reads the server side of the 0.18 surfaces: `connect`
finds the owner and its token, `with_token` pins one by hand, `job_events`
returns a `JobEvents` whose `next` yields one event, and `take_lease`,
`renew_lease`, `release_lease` and `shutdown` cover the owner's lifetime.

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

Schema v10 is the only supported schema. There are 13 node tables and 4
relationship tables. `Meta.embedding_dim` is never written by `okf init`; the
width is adopted from the schema `FLOAT[N]`. Older/missing schemas are refused
with `CONFIG_INVALID`.

## Search

`search` combines vector and FTS candidates with RRF, optional hub PPR,
chunk expansion, token budget, cross-encoder rerank, filters, and image
routes. Both candidate queries use one shared connection; row projection is
limited to search-visible fields. Text, chunk and image spaces are pinned and
verified against the loaded engine, excluding volatile `max_length`.

## Ingest

Import is delta-aware and transactional: vectors are encoded before any
destructive delete, then one write transaction replaces the concept, chunks,
links and ledger rows. File hashes are keyed root-relative after absolute
normalization. Remote images are fetched only after DNS/IP screening, with
redirects disabled and a 20 MiB body cap. Failed remote fetches keep a
caption-row asset for retry. A vision-route failure that is not a lane outage
falls back to the same caption row instead of aborting the import, and
`okf-asset://` ids are confined to one safe name inside the asset store.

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
`OKFGRAPH_PDF_PLUGIN` at it before the first router call. A wheel or source
build without the plugin returns `CONVERSION_FAILED` with the install hint; a
loaded plugin failure carries `fields.path` and `fields.converter`.

## Security and diagnostics

`util::security` paths and SSRF rules, `util::extensions` scratch-DB load
verification, and `util::crash` redacted crash reports are part of the core.
`doctor` reports scored findings and portable `info` probes; host-specific
probes are normalized only by name in the parity gate.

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
