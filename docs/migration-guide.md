# Migration guide — Python 0.15 and 0.16 to 0.17.0, 0.17 to 0.18.0, 0.18 to 0.19.0, 0.19 to 0.20.0, 0.20 to 0.21.0, 0.21.0 to 0.21.1, 0.21.1 to 0.21.2, 0.21.2 to 0.21.3, 0.21.3 to 0.21.4, and 0.21.4 to 0.21.5

See [`docs/README.md`](README.md) for the documentation map and
[`quickref.md`](quickref.md) for the new command/op surface.

## From 0.21.4 to 0.21.5

- **No schema or op-contract change.** Schema stays v12 and `okf-ops/1` keeps
  the same 85 graph ops plus session mode; default builds and the Python API
  are unchanged.
- **Dependency pins.** `embroider` moves to `=0.17.2` (ONNX Runtime preflight
  diagnostics, failed-load cache fix) and `bobine` to `=0.13.2` (PDF bitmap
  placement/captioning fixes, vector figures in `Auto`, `missing_figure`
  reporting, gallery `min_figure_area_pts`). No model or vector-space change.
- **PDF ingest visibility and options.** `ingest kind="pdf"` returns bobine's
  `report` (`status`, page counts, `issues`, `stage_timings`) and surfaces
  degraded runs/page issues in `warnings`. `render_dpi`,
  `min_figure_area_pts` and `append_unreferenced_images` are configurable via
  settings, env, CLI, MCP and per-call PDF ingest params.
- **Skipped markdown pictures are reported.** `ingest kind="md"` reports
  `skipped_image_count` and per-picture `warnings`; `import_file`,
  `import_files` and `import_bundle` include `skipped_images`; `okf doctor`
  reports `missing_image` findings. The outside-bundle-root refusal remains
  the default.

## From 0.21.3 to 0.21.4

- **No schema or op-contract change.** Schema stays v12 and `okf-ops/1` keeps
  the same 85 graph ops plus session mode; default builds and the Python API
  are unchanged.
- **`traverse` follows only the named relationship.** `relationship` was
  previously ignored, so every edge matched. It now defaults to `CONTAINS`
  (a directory lists its concepts; a concept returns an empty list). Pass
  `relationship="LINKS_TO"` to follow links. `link_kinds` now works, and
  shortest path (`target=`) still crosses every relationship.
- **Single-signal search.** `search` accepts `retrieval` = `hybrid` (default),
  `vector` or `keyword` for concepts and chunks, in Python, CLI (`--retrieval`),
  MCP and HTTP. `keyword` never calls the embedder. `rank="ppr"` refuses
  either single signal, and `keyword` refuses `query_vector`, `efs` and image
  targets.
- **Failed imports are errors.** `import_file` returns `BAD_VALUE` for a file
  it cannot read or parse instead of success with an empty `concept_id`; `okf
  import FILE` exits non-zero. `import_files` keeps going and adds a `failed`
  list (`path`, `error`) when any file failed.

## From 0.21.2 to 0.21.3

- **Patch release for `http-embed`.** No schema, op-contract, Python API, CLI,
  MCP tool or default-build change; schema stays v12 and `okf-ops/1` keeps the
  same 85 graph ops plus session mode.
- **Lane auth and disabled lanes.** `image_api_key_env` gives the image lane
  its own bearer-token variable (empty or whitespace values are refused), and
  omitting `HttpBackend::with_image`/`with_rerank` now selects the `"none"`
  lane backend, which fails first use with a clear `CONFIG_INVALID` naming the
  lane and model instead of falling back.
- **Timeout, concurrency and recovery.** `HttpBackend::with_timeout` /
  `with_concurrency` (or `Settings.http_timeout_ms` / `http_concurrency`) tune
  the HTTP timeout (`1..=3_600_000` ms) and bounded batch pool (`1..=16`).
  Transient `EXTERNAL_UNAVAILABLE` lane failures retry on the next call;
  permanent `CONFIG_INVALID` errors stay cached. See
  [`external-api.md`](external-api.md).

## From 0.21.1 to 0.21.2

- **No schema or op-contract change.** Schema stays v12 and `okf-ops/1` keeps
  the same 85 graph ops plus session mode; default builds and the Python API
  are unchanged.
- **Opt-in `http-embed` feature.** Implies `external` and links no `ort`;
  `okfgraph::embed::http::{HttpEndpoint, HttpBackend}` selects text, image and
  rerank HTTP endpoints per graph. `http-embed` builds include the
  registry-backed image defaults; image and rerank lanes resolve lazily on
  first use, and a missing host model is a per-call `CONFIG_INVALID` naming
  `lane` and `model`.
- **HTTP behavior.** Embedding requests batch by `import.batch_size` (default
  32) with up to 4 concurrent requests, ask for base64 little-endian f32
  vectors with JSON-array fallback, and expose transport timeouts through
  `open_with_timeout`/`open_with_options`. Space-pin refusals name both the
  graph pin and the session-reported space before any embedding request.
  See [`external-api.md`](external-api.md).

## From 0.21.0 to 0.21.1

- **Patch release.** No schema, op-contract, Python API, CLI, MCP tool,
  setting or server behavior change; schema stays v12 and `okf-ops/1` stays at
  the same 85 graph ops plus session mode from 0.21.0.
- **mordant 0.13.0.** The pin moves from `=0.12.0` to `=0.13.0` for additive
  Rust APIs and panic-safe Mermaid SVG fallback. OKFgraph's chunker, linter and
  parser paths are unchanged, so no reindex or re-embed is needed.

## From 0.20 to 0.21

- **No schema or op-contract change.** Schema stays v12 and `okf-ops/1` keeps
  the same 85 graph ops; no existing op or setting changed shape.
- **Session mode is additive.** `okf serve --mode session` (default remains
  `--mode full`) serves only the 37 session ops plus `ping`/`status` and the
  lease/shutdown routes. Graph ops and job submissions are refused with HTTP
  403 `FEATURE_DISABLED` naming session mode (`fields.mode = "session"`,
  remedy naming `--mode full`); no model is loaded. The lean `canette` binary
  runs the same server core with session mode as its only mode.
- **Lean server build and release assets.** `cargo build --release
  --no-default-features --features server --bin canette` produces a binary
  whose tree has no `ort`, `image` or `rusqlite`. Release archives now carry
  `canette` next to `okf` and `okf-mcp`.
- **Client control ops.** `ping` and `status` are session control ops on the
  `okf-ops/1` envelope (`okfgraph.client.CONTROL_OPS` in Python, accepted by
  `OkfClient::call_raw`/`OpHttpClient::request`); the 85 graph `OPS` are
  unchanged.

## From 0.19 to 0.20

- **Schema v12.** A writable open of a 0.19 graph migrates v11 to v12 in
  place: it adds the session tables and their FTS indexes and touches no
  existing data. Back up `graph.db` first. A v10 graph runs both migrations in
  one open. Read-only opens of v11 are refused with an `okf serve` remedy, as
  in 0.19.
- **Ops grew from 48 to 85.** The 37 additive session ops (`blob_*`,
  `transcript_*`, `plan_*`/`task_*`/`goal_revise`, `history_*`, `session_*`)
  are in Python `OPS`, the facade, the typed contract and `/health`.
  `CONTRACT` stays `okf-ops/1`; nothing existing changed shape.
- **New error codes.** `REVISION_CONFLICT`, `UNKNOWN_CONVERSATION`,
  `UNKNOWN_ENTRY`, `UNKNOWN_BLOB` and `UNKNOWN_RUN`. Clients with an exhaustive
  match on codes need the new arms; unknown codes still normalize to
  `INTERNAL`. Plan conflicts are data (`status: "conflict"`), not errors.
- **Periodic checkpoints.** Session writes trigger a Ladybug `CHECKPOINT`
  every 1,000 writes, so an owner doing heavy session traffic sees an
  occasional 150–250 ms write instead of a multi-second stall.

## From 0.18 to 0.19

- **Schema v11.** A writable open of an existing 0.18 graph migrates v10 to
  v11 in place (adds `CodeEntity`, `Commit`, `EditEvent`, `Annotation`, their
  edges and `code_entity_embedding`). Back up `graph.db` first. The migration
  is idempotent and records `provenance.migrated_from`/`migrated_at`;
  `okf doctor` reports schema version and migration state.
- **Read-only opens of v10 are refused** with `CONFIG_INVALID` and an `okf
  serve` remedy: start the writable owner once (`okf serve --db-path graph.db`)
  to migrate, then reopen read-only.
- **Ops grew from 30 to 48.** The additive `okf-ops/1` ops are
  `provenance_*`, `annotations_*` and `code_entities_*`; Python `OPS`, the
  typed contract fixtures and `/health` advertise them. `CONTRACT` stays
  `okf-ops/1`.
- **Explicit precision is fail-closed.** `precision = "int8"` (and explicit
  `fp16`/`int8` vision tiers) now refuse with `CONFIG_INVALID` when the model
  registry has no measured artifact, instead of silently falling back to
  FP32. `google/embeddinggemma-2` ships INT8 for CPU; `precision = "auto"`
  is unchanged.
- **Code-entity vector spaces are pinned per repo.** Read
  `code_entities_embedding_pins` before searching; mixed model/preprocess/
  dimension/precision queries refuse with `BAD_VALUE` instead of mixing
  spaces. OKFgraph's generic defaults are unchanged (`precision`/`device`
  stay `auto`, with the existing model and width); each database owner sets
  `model_id`, `embedding_dim`, `precision` and `device` explicitly for its own
  graph. A consumer pin such as Gemma 2 / 512d / `int8` on CPU is consumer
  configuration, not an OKFgraph global default.

## From 0.17 to 0.18

- **The bearer token.** `okf serve` writes 64 random hex characters to
  `<db>.serve.token` (0600, current-user ACL on Windows) and names the file in
  the discovery record. Every route but `GET /health`, `/mcp` included, wants
  it as `Authorization: Bearer <token>`; a missing or wrong token is 401
  `AUTH_REQUIRED`.
- **Which clients find it.** Anything that connects through the discovery
  record reads the token itself: `OkfClient::connect`, `blocking::connect`,
  Python `okfgraph.connect`, `okf` and `okf-mcp --connect`. Nothing changes
  for them.
- **Scripts that call the HTTP API.** Read `<db>.serve.token` (or the
  `token_file` in `<db>.serve.json`) and pass it, or set `OKFGRAPH_TOKEN`;
  Rust callers use `with_token(token)`, Python callers
  `OKFClient(..., token=)`.
- **`--no-auth`** serves without a token (with a warning on stderr). Use it
  only where every local process is trusted.
- **`--allow-remote`.** `okf serve` binds loopback only; another `--listen`
  address is `CONFIG_INVALID`, and a request whose `Host` is not loopback is
  421 `HOST_REFUSED` (DNS rebinding). `--allow-remote` allows both. The
  default does not change.
- **Long ops as jobs.** `reembed`, `import_files`, `import_bundle`, `sync`,
  `produce`, `reindex` and `export_bundle` run as jobs, one at a time. A
  second job, or a write over `POST /ops/<op>`, answers 409
  `JOB_IN_PROGRESS` (`REEMBED_IN_PROGRESS` while a reembed runs) at once
  instead of waiting on the owner lock; `fields.job` names the job. Reads keep
  working. Callers that retried a write should treat 409 as "busy, retry"
  rather than as a failure. `GET /jobs/<id>/events` streams progress and one
  final `done` / `failed` / `cancelled`.
- **Cancelling.** `reembed` and `import_files` stop at a batch boundary and
  report `cancelled` plus `resumable`; rerunning an `import_files` job
  finishes it. The other job ops can be cancelled only while queued.
- **Managing owners.** Leases are new (OKF-6): `POST /leases {client, pid}`
  → `{lease_id, ttl: 60}`, `POST /leases/<id>/renew`, `DELETE /leases/<id>`.
  `okf serve --idle-exit SECONDS` exits once no lease, job or request was live
  that long, so a supervisor that wants an owner to stay up takes a lease and
  renews it. `POST /admin/shutdown` stops the owner like Ctrl+C (cancels jobs,
  removes the discovery record, releases the database). `/health` reports
  `auth`, `leases`, `jobs` and `idle_exit`.
- **The GGUF space pin.** A llama.cpp host that reports its model at
  `GET /v1/models` now pins `gguf/<stem>+p<6hex>:<dim>` instead of
  `declared/<family>@<model_id>:<dim>`. A graph pinned by 0.17 is accepted and
  takes the gguf pin on its next write, with no re-embed.
- **Not changed:** storage (ladybug `=0.23.1` since v0.17.0, so no upgrade
  step), schema v10, the Python API and the CLI verbs. Upgrade okf, okf-mcp
  and every client together: a 0.17 client gets 401 from a 0.18 owner.

## From 0.16 to 0.17

- **Storage upgrade, one way.** The first open under 0.17 (ladybug 0.23)
  upgrades a graph from storage version 49 to 53; 0.16 and Python 0.15 cannot
  open it afterwards. Back up `kb.db` (and `kb.db.wal`), stop every older
  `okf` / `okf-mcp` on the file, and upgrade them together.
- **Declared external hosts** (llama-server, TEI, vLLM: no `/v1/models`
  identity) now write the space `declared/<family>@<model_id>:<dim>`. A graph
  embedded in-process or by an embroider host refuses such a host, and the
  reverse, with `SPACE_PIN_MISMATCH` (`differs: "host"`). Keep the lane the
  graph was built with, or `okf reembed` under the new one. A graph a declared
  host filled before 0.17 takes the declared space on its next write.
- **Rust crate users with `default-features = false`:** the router now needs
  `store`, and `produce` / `sync` need `producer-sqlite`
  (`features = ["store", "producer-sqlite"]` is 0.16's no-default build). A
  program that only talks to an owner can use `client` alone.
- `OpHttpClient` moved to `client::blocking`; the old `server::client` paths
  still work.
- A build with `store` needs `LBUG_VERSION=0.23.1`; Windows also needs
  `CXXFLAGS_x86_64_pc_windows_msvc=-DNOMINMAX`.
- The Python API, CLI verbs, router ops, MCP tools and schema v10 are
  unchanged. New: `okf settings [--schema]`, `--settings FILE`,
  `okf serve --port`, and `contract` / `pins` on `/health`.

## Databases and bundles

- v10 databases and bundle trees are compatible. Rust opens and writes them
  without conversion.
- Older or schema-less databases are refused with `CONFIG_INVALID`. Migrate
  them once with Python 0.15, then reopen with 0.17 or later.
- Do not run a Python 0.15 core and the Rust core in one process. Use separate
  processes; the `<db>.lock` protocol excludes writers across both.

## Python API

| 0.15 | 0.16, 0.17 and 0.18 |
| --- | --- |
| `from okfgraph import OKFRouter` | unchanged |
| `OKFRouter(...)` constructor kwargs | unchanged |
| `router.<op>(...)` public methods | unchanged |
| `okfgraph.models`, `okfgraph.errors`, `okfgraph.settings` | unchanged public constants/classes |
| `okfgraph.components.*` | removed; use `OKFRouter` or `okf` |
| `okfgraph.ops.*` | removed; use `OKFRouter` or `okf` |
| Python fallback on native import failure | fails loudly instead |
| `doctor()` with no kwargs | `doctor(*, stale_days=365, fix=False, strict=False, cache_dir=None)` |

Errors keep the closed code set and envelope order
`{ok, op, data, warnings, error}`.

## CLI and MCP

- All 29 oracle CLI verbs are registered. Global settings flags are unchanged.
- JSON envelopes are byte-compatible except for documented host-specific
  doctor/model-info fields.
- `okf serve` owns a database and exposes HTTP ops, jobs and `/mcp`.
- Rust CLI and `okf-mcp` borrow a live owner unless `OKFGRAPH_NO_SERVER=1`.

## Packaging

- Install one ORT extra: `okfgraph[cpu]` XOR `okfgraph[gpu]`.
- PDF/Office conversion is inside the `okfgraph` wheel; the `pdf` extra is a
  no-op alias so 0.15 install commands keep working.
- A source build without the plugin returns `CONVERSION_FAILED` with the
  install hint instead of Python 0.15's raw `INTERNAL`.
- Only Python 3.12–3.14 on Windows x64, Linux x86_64 and macOS arm64.

## Behavior changes

- Settings resolve as CLI > environment > `okfgraph.toml` > defaults; `OKFRouter`
  and `okf` create a missing database instead of failing.
- `bundle_root` defaults to `.` for the CLI and the database parent for
  `serve`/MCP.
- Engine pins are checked against the loaded engine; `max_length` is ignored.
- External lanes: embroider-backed hosts pin precision and space; declared
  hosts pin `declared/<family>@<model_id>:<dim>`, never an embroider space.
- Image import mode is per operation (`mode=text|optional|omni`). Non-outage
  vision failures fall back to caption rows; `okf-asset://` ids are confined
  to the asset store (stricter than Python 0.15).
- All writes refuse while a graph is detached; `detach` takes
  `rebuild=defer|force`.
- `okf ingest --kind pdf --pdf-path` accepts several files, folders and globs.
- HTTP jobs are in-memory and non-durable; seven ops run as jobs (see
  **From 0.17 to 0.18**).
- `wal_mode` is accepted for compatibility but is a no-op: `lbug` (0.22 and 0.23)
  always journals through WAL.

## Verification before cutover

```bash
python parity/tools/run_matrix.py
python parity/tools/check_perf_bench.py
python parity/tools/check_coverage.py
python parity/tools/check_facade.py
python parity/tools/check_python_matrix.py
```

See [`docs/release-gate.md`](release-gate.md) for the full sign-off checklist.
