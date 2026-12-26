# Changelog

All notable changes to OKFgraph are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com); entries are grouped from
commit history, newest first.

## [0.21.5] — 2026-12-26

### Added

- **PDF picture options in settings, CLI, MCP and `ingest`.** Bobine's
  `render_dpi` (default `300`, `72..=600`), `min_figure_area_pts` (default
  `100.0`, `>= 0`), and `append_unreferenced_images` (default `true`) are now
  configurable via `[import]` settings (`pdf_render_dpi`,
  `pdf_min_figure_area_pts`, `pdf_append_unreferenced_images`, global CLI flags
  `--pdf-render-dpi`, `--pdf-min-figure-area-pts`,
  `--no-pdf-append-unreferenced-images`, and `OKFGRAPH_PDF_*` env vars) and per
  `ingest --kind pdf` call (`--render-dpi`, `--min-figure-area-pts`,
  `--no-append-unreferenced-images`).

- **`doctor` reports unlinked markdown image references (`missing_image`).**
  Concepts whose markdown body links an image with no stored `ImageAsset` row
  are flagged with the link and reason (outside bundle root, file not found,
  unsupported path, or pending re-import).

### Fixed

- **PDF ingest surfaces bobine's conversion report and issues (#6).**
  `okfgraph-pdf` now forwards `HybridConverter::last_report()` (`status`,
  `pages_total`, `pages_done`, `pages_fast`, `pages_surgical`,
  `pages_full_structure`, `issues`, `stage_timings`) through `pdf::Converted`
  into `ingest kind="pdf"` (`data.report`). Degraded runs (`partial_success`,
  `cancelled`) and page issues (`model_fallback`, `missing_figure`,
  `image_extraction`, etc.) are surfaced as warnings in `data.warnings` and the
  top-level envelope `warnings` instead of returning silent `ok: true` with an
  empty warning list.

- **Markdown ingest and import warn on skipped pictures (#7).** Local image
  links that cannot be stored — outside the bundle root (including pictures
  next to a markdown file outside the bundle root), missing files, absolute
  drive paths, `file:` URIs, or invalid `okf-asset://` ids — now emit a warning
  per skipped picture naming the link and reason in both op data and
  `Envelope.warnings`, while keeping the outside-root safety refusal as the
  default. `ingest kind="md"` reports `skipped_image_count` beside
  `image_count`, and `import_file` / `import_files` / `import_bundle` include
  `skipped_images` when any picture is skipped.

### Changed

- **Version and docs.** Crate, Python binding and PDF addon are `0.21.5`;
  README, quick reference, Rust architecture, migration guide, release gate,
  compatibility checklist and the website document the bobine/embroider pins,
  PDF conversion report and picture options, and skipped-picture warnings.
  Schema stays v12 and the 85 graph ops are unchanged.

### Pins

- `embroider =0.17.2` — was `=0.17.1`. Every model open checks ONNX Runtime
  presence and version (>= 1.27) before `ort` loads it, returning a clear error
  naming the file, version and minimum instead of risking an `ort` panic; a
  failed load is no longer cached, so `configure_runtime` can correct the path
  in the same process. `runtime_info`/`runtime_report` gain `ort_problem`.
  Same models and vector spaces.

- `bobine =0.13.2` — was `=0.13.0`. 0.13.1 fixes embedded bitmap placement and
  captioning (bottom-up PDF boxes flipped to top-down), restores vector figures
  on the default `Auto` fast path, reports `missing_figure` when figure-looking
  pages emit no picture, and honors `min_figure_area_pts` in the gallery;
  0.13.2 moves its embroider pin to 0.17.2. Additive API/config changes.

## [0.21.4] — 2026-12-25

### Added

- **`search` can run on one signal.** `retrieval` = `hybrid` (default),
  `vector` or `keyword`, for concepts and chunks (CLI `--retrieval`, MCP and
  Python `retrieval=`). `keyword` never calls the embedder, so it works with
  none available; `vector` ignores full-text hits. Leaving it out gives the
  same results as before. It is refused where it cannot be honoured:
  `rank='ppr'`, `keyword` with `query_vector`, `efs` or `target='images'`.

- **`import_files` names the files it could not read.** The answer has a
  `failed` list (`path`, `error`), absent when every file was read.

### Changed

- **`import_file` fails on a file it cannot read or parse** (a binary file,
  text that is not UTF-8, bad frontmatter). It now returns `BAD_VALUE` with
  the file and the reason, instead of success with an empty `concept_id`, and
  `okf import FILE` exits non-zero.

- **Version and docs.** Crate, Python binding and PDF addon are `0.21.4`;
  README, quick reference, Rust architecture, migration guide, release gate,
  compatibility checklist and the website document the traverse fix,
  single-signal search and failed-import reporting. Schema stays v12 and the
  85 graph ops are unchanged.

### Fixed

- **`traverse` follows only the relationship you name.** The walk used to
  follow every relationship, whatever `relationship` said.
  **If you passed no `relationship`, you now get `CONTAINS` only, the
  documented default:** a directory lists its concepts, and a concept, which
  contains nothing, returns an empty list where it used to return linked
  concepts. Pass `relationship='LINKS_TO'` for those. `LINKS_TO` walks no
  longer cross other edges, so `search(expand=true)` link lists hold only
  linked concepts. Shortest path (`target=`) still crosses every relationship.

- **`traverse` with `link_kinds` works.** It failed with a Ladybug binder
  error for every call.

## [0.21.3] — 2026-12-22

### Added

- **`http-embed` timeout and concurrency knobs.** `HttpBackend::with_timeout`
  and `HttpBackend::with_concurrency` (and the flat `Settings` fields
  `http_timeout_ms`, default `120000` ms, and `http_concurrency`, default `4`)
  tune the HTTP request timeout (`1..=3_600_000` ms) and the bounded batch
  pool (`1..=16`) across external text, image and rerank lanes. Out-of-range
  values are refused by settings validation and `HttpBackend::apply`.

- **Per-lane image auth.** `Settings.image_api_key_env` scopes the image lane's
  bearer token separately from the text lane; `HttpBackend::apply` carries the
  image endpoint's `.token_env(...)` into it. A missing, empty or
  whitespace-only variable value is refused, and a stale `image_api_key_env`
  (or `api_key_env`/`rerank_api_key_env`) without an external backend is a
  settings check error.

### Changed

- **Optional lanes are disabled explicitly.** Omitting `HttpBackend::with_image`
  or `with_rerank` sets that lane's backend to `"none"` (clearing any stale
  endpoint or token env) rather than falling back to an in-process engine or
  captions. First use fails with a `CONFIG_INVALID` naming the lane and
  configured model; `Router::pin_info` and `lanes` report `"none"` lanes as
  disabled without guessing a model.

- **Batch pool and probe hardening.** The external HTTP pool serializes first
  open and base64-probe negotiation, fails batches fast without head-of-line
  blocking across lanes, and reports errors scoped to the failing pool. Base64
  vectors reject non-finite values and honor `data[].index` ordering, and the
  JSON-array retry heuristic is narrowed.

- **Transient vs permanent lane failure caching.** A transient
  `EXTERNAL_UNAVAILABLE` result (unreachable host, HTTP 429/502/503/504,
  restart) is retried on the next call for text probes, image and rerank lanes;
  permanent `CONFIG_INVALID` and `IMAGE_PIN_MISMATCH` failures stay cached for
  the session, and non-transport rerank refusals still disable the rerank lane.

- **`Router::pin_info` and `reembed_vision_rows` hardening.** `pin_info`
  preserves the full image pin-mismatch diagnostics and exact lane models;
  `reembed_vision_rows` batches stale image rows through `encode_images`,
  validates batch vector counts, falls back per row on an ordinary batch
  failure, and keeps the outage remedy without per-asset attribution when a
  batch is `EXTERNAL_UNAVAILABLE`.

- **Version and docs.** Crate, Python binding and PDF addon are `0.21.3`;
  README, quick reference, Rust architecture, migration guide,
  `docs/external-api.md`, release gate, compatibility checklist and the website
  document the `http-embed` hardening. Schema stays v12 and the 85 graph ops
  are unchanged.

## [0.21.2] — 2026-12-22

### Added

- **`http-embed` HTTP embedding backend (M4b, D12).** The opt-in `http-embed`
  feature implies `external` and links no `ort`: text, image and rerank lanes
  run against an `embroider` host's OpenAI-shaped HTTP wire. The typed
  per-graph selection API is `okfgraph::embed::http` (`HttpEndpoint`,
  `HttpBackend::new(...).with_image(...).with_rerank(...).apply(&settings)`).
  With `HttpBackend` selected, `search`, `ingest`, `import_*`, `update`,
  `reembed`, image ingest/reembed and `cross_rerank` (`rank="cross"` and
  `rerank=true`) use the HTTP lanes without a caller-supplied `query_vector`;
  `pin_info`/`lanes` report external image and rerank state, and `http-embed`
  builds include the registry-backed image defaults.
- **Batched, concurrent HTTP embedding and base64 vectors.** Text and image
  embedding requests ask for `encoding_format: "base64"` (little-endian f32)
  and fall back to JSON float arrays for hosts that return them.
  `import.batch_size` (default 32) batches inputs, up to 4 requests run
  concurrently (bounded and configurable through `open_with_options`), and
  `open_with_timeout`/`open_with_options` expose transport timeouts across
  text, image and rerank lanes.
- **Lazy image and rerank lanes with per-call errors.** Opening a graph whose
  host serves only text now succeeds; the image and rerank lanes resolve on
  first use and a missing host model returns `CONFIG_INVALID` from that call
  naming the lane and configured model (also in error fields `lane` and
  `model`) without sending a request. External image open failures propagate
  instead of falling back to captions; the native caption fallback and
  per-image external refusal fallback stay unchanged.
- **Pin diagnostics.** `SPACE_PIN_MISMATCH` names both the graph pin and the
  session-reported space before any embedding request is sent.

### Changed

- **Version and docs.** Crate, Python binding and PDF addon are `0.21.2`;
  README, quick reference, Rust architecture, migration guide,
  `docs/external-api.md`, release notes and the website document
  `http-embed`. Schema stays v12 and the 85 graph ops are unchanged.

See `docs/release-notes-0.21.2.md`.

## [0.21.1] — 2026-12-21

Patch release. No public API, router op, CLI verb, MCP tool, setting, schema or
server behavior change.

### Changed

- **Version and docs.** Crate, Python binding and PDF addon are `0.21.1`;
  README, quick reference, Rust architecture, migration guide, release notes
  and the website carry the patch release and the mordant pin.

### Pins

- `mordant =0.13.0` — was `=0.12.0`. Additive Rust APIs
  (`highlighter::register_syntect_theme`, `diagram::render_mermaid_svg`) and
  panic-safe Mermaid SVG fallback; existing signatures and behavior unchanged.
  OKFgraph's chunker, linter and parser paths are unchanged.

See `docs/release-notes-0.21.1.md`.

## [0.21.0] — 2026-12-21

### Added

- **Canette, the lean session-only server (M1b).** A `canette` binary target
  (`src/bin/canette.rs`, `[[bin]]` with `required-features = ["server"]`) in
  this repository runs the same server core as `okf serve` in session mode as
  its default and only mode. It takes the same settings, `<db>.lock` locking,
  leases, `--idle-exit`, `<db>.serve.json` discovery record, HTTP loop,
  BLAKE3 blob store and checkpoint policy; nothing is forked. It uses the
  session ops (schema v12), `ping`/`status`, the lease and shutdown routes,
  and refuses every other op with a structured `FEATURE_DISABLED` error on
  the `okf-ops/1` envelope naming session mode (`fields.mode = "session"`).
  It can also be called as `canette --version --json` (same five keys;
  `features` is `[]`, `ort` is `null`).
- **`okf serve --mode session`** (default `--mode full`, unchanged): serves
  the 37 session ops plus `ping`, `status` and the lease/shutdown routes; a
  graph op (or job submission) is refused with HTTP 403 and `FEATURE_DISABLED`
  naming session mode; `/health` adds `mode: "session"` and lists the 39
  accepted ops (`/ops` returns the same subset). No model is ever loaded in
  session mode; the wire contract stays `okf-ops/1`.
- **Lean build profile.** `cargo build --no-default-features --features server`
  builds (and builds `canette`); `cargo tree -p okfgraph --no-default-features
  --features server` has no `ort`, `image` or `rusqlite`
  (`scripts/check_canette_tree.py`, wired into CI with the session test).
  The existing `cfg` gates on `embed`/`vision` were sufficient; no default
  build behaviour changed.
- **Release assets.** `release.yml` builds `canette` per platform with
  `--no-default-features --features server`, smokes it with
  `scripts/check_binary_version.py --canette`, and stages/attaches it next to
  `okf` and `okf-mcp` on release. `docs/binaries-README.txt`, README,
  `docs/quickref.md`, `docs/rust-architecture.md`, `docs/release-notes-0.21.0.md`
  and the website document Canette and session mode.
- **Measured release numbers** (Windows x64, 2026-12-21, release profile with
  `strip = true`, `lto = "thin"`, `codegen-units = 1`):
  - binary size: `okf` 46,862,336 bytes (44.69 MiB) vs `canette` 24,941,568
    bytes (23.79 MiB) — **20.9 MiB smaller (46.8%)**;
  - cold start to a `GET /health` answer on a fresh session database (median
    of 12 runs): `okf serve` 485.7 ms vs `canette` 479.8 ms — **5.9 ms faster
    (about 1%)**, as opening LadybugDB dominates both;
  - `--version` process time (median of 15 runs): `okf` 13.5 ms vs `canette`
    9.8 ms — **3.7 ms faster (about 27%)**.

### Changed

- **Version and docs.** Crate, Python binding and PDF addon are `0.21.0`;
  README, quick reference, Rust architecture, migration guide, release notes
  and the website describe Canette, `--mode session` and the lean build.

### Pins

- `mordant =0.12.0` — was `=0.11.0`. Includes the `MarkdownChunker` fix for
  top-level nodes left out of source order (opticsWolf/mordant#1): the former
  crashing body now produces its real Heading and Table blocks with valid
  offsets. The chunker panic guard stays as a defensive fallback.

## [0.20.0] — 2026-12-20

Schema **v12** adds agent session state: transcripts, plans and run history.
Existing v11 (and v10) graphs migrate in place on the first writable open;
`okf-ops/1` grows additively from 48 to 85 ops.

### Added

- **Schema v12 (`SCHEMA_VERSION = 12`)**: node tables `Conversation`, `Entry`,
  `Head`, `Blob`, `Plan`, `Task`, `TaskRevision`, `Agent`, `Run`, `Turn` and
  `Compaction`; relationship tables `PARENT`, `IN_CONV`, `FORKED_FROM`,
  `REPLACES`, `HAS_BLOB`, `IN_RUN`, `BY_AGENT` and `COMPACTS`; FTS indexes
  `entry_fts`, `turn_fts` and `run_fts`, created with the schema.
- **Idempotent v11 -> v12 migration** (`migrate_v11_to_v12`), under the
  `<db>.lock` file lock; a v10 graph runs both migrations in one open.
  Read-only opens of v11 refuse naming `okf serve`.
- **37 session ops** (85 router ops total; Python `OPS`, facade methods and
  typed contract fixtures cover them):
  - blobs: `blob_put`, `blob_get` (BLAKE3-addressed, base64, range reads);
  - transcript: `transcript_create`, `transcript_fork`, `transcript_append`,
    `transcript_compact`, `transcript_rewind`, `transcript_redact`,
    `transcript_head`, `transcript_entry`, `transcript_path`,
    `transcript_context`, `transcript_list`;
  - plan: `plan_start`, `task_add`, `task_update`, `task_complete`,
    `task_rescope`, `goal_revise`, `task_claim`, `plan_get`,
    `plan_revisions`;
  - history: `history_run_start`, `history_turn_append`,
    `history_run_finish`, `history_compact`, `history_run`, `history_runs`,
    `history_turns`, `history_compactions`, `history_touched`,
    `history_used`, `history_recall`, `history_reap`;
  - whole session: `session_stats`, `session_export`, `session_import`
    (`okfgraph.session.v1`).
- **Error codes** `REVISION_CONFLICT` (Refused) and `UNKNOWN_CONVERSATION`,
  `UNKNOWN_ENTRY`, `UNKNOWN_BLOB`, `UNKNOWN_RUN` (NotFound), mirrored in
  Python `errors.py`.
- Bitemporal reads: transcript heads, plans and tasks are versioned rows, so
  `as_of` reads return the state at a past instant.
- Plan conflicts (`stale_revision`, `task_closed`, `claimed`, `plan_exists`)
  come back as data with `status: "conflict"`; `task_claim` has exactly one
  winner under concurrent claims.

### Changed

- Session writes run a Ladybug `CHECKPOINT` every 1,000 writes. Without it,
  rows updated on every append (the transcript head) build up versions:
  append latency grew linearly and the automatic checkpoint stalled for
  about 6 s. Measured through the Router over 10,000 appends: p50 3.7 ms,
  p95 4.2 ms, p99 5.2 ms, max 239 ms (the checkpoint itself).
- `Store::fts_hits` delegates to a table/index-generic `fts_hits_by`.

## [0.19.0] — 2026-12-19

Schema **v11** adds the provenance chain, CodeRadar-parity annotations and
repo-scoped code-entity vectors. Existing v10 graphs migrate in place on the
first writable open; `okf-ops/1` grows additively from 30 to 48 ops.

### Added

- **Schema v11 (`SCHEMA_VERSION = 11`)**: `CodeEntity`, `Commit`, `EditEvent`
  and `Annotation` node tables; `TRIGGERED`, `TARGETS`, `SUPERSEDES`,
  `ANCHORED_IN` and `ABOUT` relationship tables; and the `code_entity_embedding`
  HNSW index. `NODE_TABLES`/`REL_TABLES` and the table-count tests cover the
  new schema.
- **Idempotent v10 -> v11 migration**: writable owners run `migrate_v10_to_v11`
  before validation under the `<db>.lock` file lock with `IF NOT EXISTS` DDL,
  creating the vector index and bumping `Meta.schema_version` last. It records
  `provenance.migrated_from`/`provenance.migrated_at` and is safe to re-run
  after an interrupted migration. Read-only `Store::open` refuses v10 with a
  remedy naming `okf serve`; newer/unknown schemas stay refused. `okf doctor`
  reports schema version and migration state.
- **Canonicalization helpers**: `normalize_file_path` and
  `normalize_canonical_id` (Windows/POSIX separators, `./`, duplicate `/`,
  drive/absolute/`..`/newline refusal, Unicode/case preserved, idempotent) with
  unit tests; shared by provenance and annotation writes.
- **18 new `okf-ops/1` ops** (48 router ops total; Python `OPS` and typed
  `okf-ops/1` params/fixtures updated, client-only builds stay free of
  `lbug`/`ort`):
  - Provenance: `provenance_record_commit`, `provenance_record_edit`,
    `provenance_verify_chain`, `provenance_edit_history`,
    `provenance_agent_blame`.
  - Annotations: `annotations_create`, `annotations_revise`,
    `annotations_retire`, `annotations_on`, `annotations_comments_on`,
    `annotations_open_items`, `annotations_versions`, `annotations_export`,
    `annotations_import`, `annotations_enrich`.
  - Code-entity vectors: `code_entities_upsert_embeddings`,
    `code_entities_search`, `code_entities_embedding_pins`.
- **BLAKE3 `EditEvent` chain**: Appendix C canonical encoder
  (`blake3::Hasher::new_derive_key("okfgraph.edit_event.v1")`, lowercase
  64-char hex in JSON, 32-byte `BLOB` columns). `provenance_record_edit` appends
  a batch in one transaction, closes prior active events per target via
  `SUPERSEDES`, performs the lazy HEAD commit closure when `head.sha` moved,
  stores chain head metadata for write/verify, and rejects invalid
  status/op-kind/`based_on` shapes, duplicates and uppercase/truncated
  digests. `provenance_verify_chain` walks events in `seq` order and reports
  every failure (contiguity, linkage, recomputed hash, enums, widths, head
  match). Commit closure is idempotent per `(repo, sha)` and path-scoped.
- **Annotation parity** with CodeRadar's `annotations.rs`, including the ported
  markdown linter test vectors (repair-or-refuse task-list grammar, canonical
  bodies, positive `open` count), monotonic `n` including retired rows, flat
  `about` grammar, exact prefix scope rules, revisions via `SUPERSEDES`,
  `coderadar.annotations.v1` export/import with validate-before-write,
  `skip`/`replace` conflict handling and read-back verification.
- **Batched `annotations_enrich`**: two list-parameter queries for live
  annotations/comments and recent `EditEvent`s (`take(5)` per entity), open
  items derived from canonical bodies, unknown ids get empty lists; 100-id
  batch test.
- **Code-entity vector contract**: `{model}#pp{version}#{64 lowercase hex}`
  key validation, lazy `CodeEntity` anchors, unchanged-key dedup skip,
  schema-width dimension refusal, repo model/preprocess/precision pins with
  mixed-space refusal on search, and `code_entities_embedding_pins`.
- **Explicit precision guard**: `precision = "int8"`/`"fp16"` (and vision
  `image_precision`) require a measured registry artifact; an unavailable
  explicit tier returns `CONFIG_INVALID` with a remedy instead of silently
  falling back to FP32. `precision = "auto"` behavior is unchanged; the
  registry confirms `google/embeddinggemma-2` ships INT8 for CPU.

### Changed

- Crate, Python binding and PDF addon versions are `0.19.0`; `Cargo.lock`
  refreshed (`blake3`, optional `pulldown-cmark` under `store`, `uuid` v7).
- Python `OKFRouter` gains thin delegating methods for all 18 new ops and
  `OKFClient.OPS` lists 48 names; facade/client smoke tools expect 48.
- README, quick reference, Python binding guide and migration guide describe
  the v11 migration and the new ops.

### Fixed

- **Linux/macOS wheels link the shared Ladybug core.** Rust cdylibs hide
  statically linked C++ symbols, so the dynamically loaded `vector`/`fts`
  extensions failed on the first v10 -> v11 migration with undefined
  `IndexAuxInfo`/`DUMMY_TRANSACTION` symbols. `build_wheel.py` now fetches the
  matching `liblbug.so`/`liblbug.dylib`, links it into the Unix wheel, and the
  Python facade loads `_native` with `RTLD_GLOBAL` so extension symbols resolve.
  Windows keeps the static core path.

## [0.18.3] — 2026-12-19

A reembed now looks at the graph's images before it touches anything, can
re-encode them with a paired vision model or demote them to the text route, and
a cancelled or failed one no longer leaves the graph without vector indexes.
Ingest also stops leaving stale image text behind when only the alt text
changed, and stops re-encoding an image whose bytes never moved.

### Added

- **`ingest kind="image"`**: a standalone png/jpeg/gif/webp file — or a
  directory of them (no recursion, name order; what it cannot take is listed
  in `skipped`) — becomes one small concept per image, with
  `image_path`, `caption` (the alt text), and the `concept_id`, `title`,
  `description`, `tags`, `type` (default `image`), `folder`, `extra` and
  `materialize` parameters the markdown and thought kinds already have. The
  format is read from the bytes, never the extension. The bytes are copied
  into the bundle root's `_assets` store under a content-derived id
  (`<sha256-prefix>.<ext>`) and the concept body references them as
  `![caption](okf-asset://<id>)`, so the normal import pipeline writes the
  ImageAsset row: no second image-writing path, the same image ingested
  twice (or referenced from a markdown document) is one shared row, and a
  re-ingest writes no row and no encode twice. The caption is also a
  paragraph under the image, so the concept's own text search finds it. `mode`
  decides the route as for any image (caption, or the pinned vision lane).
  `materialize=true` also writes `<concept_id>.md` under the bundle root, so
  `sync` and export keep working.
- **`images` on `reembed`** (`okf reembed --images strict`, the default).
  Before an index is dropped or a vector written, the op plans the
  ImageAsset rows from pins and counts only — the `data` column is not read
  and no vision lane is opened (a real `images=reembed` opens it only to
  learn its identity, still before anything is dropped). Caption rows
  (encoded by the text engine) are always re-encoded, with the progress phase
  `image_caption`. Vision rows stay when the new text model is the one their
  encoder partners
  (`embedding_image_text_partner`, or the model registry when an older graph
  has no such pin, and compared by model id so a precision-only change keeps
  them valid); otherwise a dry run reports `images.plan = "refuse"` with the
  reason and the ways forward, and a real run fails `IMAGE_PIN_MISMATCH`
  before writing anything. A successful reembed re-pins
  `embedding_image_text_space` and leaves every vision pin
  (`embedding_image_model`, `embedding_image_precision`,
  `embedding_image_space`, `embedding_image_text_partner`) alone.
- **`images=demote`**: every ImageAsset row — vision and caption alike — is
  re-encoded from text with the configured engine and left on the text route
  (`embed_route = 'text'`, the caption as `content_hash = text_hash(caption)`
  so the next ingest skips it), with the progress phase `image_demote` and
  `reembedded.images_demoted` in the report. The bytes stay in the graph. A
  row imported before captions were kept has an empty caption: it is rebuilt
  from the stored alt text, or from `"<file> (image in <leaf>)"` named after
  the lexicographically first concept that links the asset (`document` when
  none does), counted as `images.captions_rebuilt`. Because ingest would
  re-promote the rows, demote only runs with image ingest mode `text`; with
  `optional`/`omni` a dry run reports `images.plan = "refuse"` and a real run
  fails `IMAGE_PIN_MISMATCH` with the remedy `set mode=text first`. On success
  the vision pins (`embedding_image_model`, `embedding_image_precision`,
  `embedding_image_space`, `embedding_image_text_partner`) are deleted, so a
  later vision ingest re-pins from scratch, and `embedding_image_text_space`
  names the new text space.
- **`images=reembed`**: every vision row is re-encoded from its stored bytes
  with the configured vision lane, in the progress phase `image_vision`
  (`reembedded.images_vision`). The lane must be paired with the new text
  model — otherwise the dry run reports `images.plan = "refuse"` naming the
  models and a real run fails `IMAGE_PIN_MISMATCH` — and image ingest mode
  must be `optional` or `omni`, because under `text` the next import would
  move these rows back to the caption route. A declared text host (llama.cpp,
  TEI) writes another space, so its queries can never reach vision vectors
  and the plan refuses too. Rows are read one keyset page at a time, never a
  whole graph of blobs, and a row whose `content_hash` already names the
  configured encoder is skipped (`images.vision_skipped`): a cancelled or
  failed run resumes without re-encoding what it finished. When the stored
  rows already answer the new text model at the configured model and
  precision, the plan is `captions_only` and no vision session is loaded. A
  vision row with no stored bytes refuses with its ids listed, never a silent
  demotion, and an encode error aborts the run with the asset id named. On
  success every image pin (`embedding_image_model`,
  `embedding_image_precision`, `embedding_image_space`,
  `embedding_image_text_partner`, `embedding_image_text_space`) is repointed
  at the lane that re-encoded the rows.
- The `reembed` report gains `images.vision_skipped`, `reembedded.images_vision`,
  and on a `vision` plan `images.vision_model` (the configured model),
  `paired`, `vision_missing_blob` and `vision_identity` — `resolved`, or
  `deferred` when naming it needs the engine, which only a real run opens.
- The `reembed` report gains `images` (`caption`, `vision`, `plan`,
  `captions_rebuilt` on a demote, plus `reason` and `options` on a refusal),
  `reembedded.images_caption` and `images.vision_kept`.

### Changed

- **Dependency pins: `embroider =0.17.1`, `bobine =0.13.0` and LadybugDB
  `lbug =0.23.1` (prebuilt core `LBUG_VERSION=0.23.1`).** The core no longer
  depends on `bobine`: `pdf` is a marker feature read by `build_features()`,
  while the converter is built only as the separate `okfgraph-pdf` plugin.
  That keeps tokenizers' default `esaxx_fast` feature (and the vendored
  `esaxx-rs` CRT patch) out of the core build; the plugin build still
  enables `esaxx_fast` through bobine and keeps the patch.
- **An implicit vision lane that cannot pair with the graph's text model now
  stores captions.** With `embedding.image_model_id` unset, the lane follows
  the registry pairing of the text model, and a text model the registry pairs
  with nobody fell back to nano vision
  (`jina-v5-omni-nano-retrieval-vision`), whose vectors only answer text-nano.
  Ingest now reads settings plus the registry before it opens any lane and
  routes those images to the caption route with a `tracing::warn!` naming both
  models, so an unreachable vision space is no longer written and no ONNX
  session is loaded just to fall back. A registry with no partner for the
  model (a custom repo, a mirror) keeps today's behaviour: no pairing is
  claimed, so none is refused. A graph an older fallback pinned re-imports
  without a pin error and moves its unreachable vision rows onto the caption
  route (their `vision_hash` no longer matches the `text_hash`); the import
  that moves the last one clears the pins that described it.
- **`images=demote` also holds in `optional`/`omni` when the vision lane is
  the implicit mismatched fallback.** The mode gate exists because a re-import
  would re-promote demoted rows; with an implicit lane ingest now routes to
  captions anyway, so the guarantee holds and the demote is the working way
  out for a legacy fallback graph. The plan carries a `note` saying why, the
  refusal for a paired lane is unchanged, and only `mode=text` remains its
  remedy. `images=reembed` on such a graph refuses and names `images=demote`,
  and a strict refusal no longer offers `images=reembed` when the configured
  lane cannot pair either.
- **The image pins of one lane move in one transaction.** Ingest's pin group,
  `images=reembed`'s repin and a demote's pin deletes each run on one
  `Store::with_write_tx` connection (new `Store::meta_text_on`, `meta_int_on`,
  `set_meta_*_on` and `delete_meta_*_on` accessors), so no error can leave a
  graph pinned to a model whose space or text partner was never recorded.
- The `embedding.image_model_id` help now states that the model must be paired
  with the graph's text model, and what an unpaired lane does.

### Fixed

- **A deleted image row no longer leaves its `_assets` file behind.** The copy
  `ingest kind="image"` makes is only a cache of the row's `data` BLOB, so the
  file now goes with the row: every path that removes an `ImageAsset` row —
  `delete` and `purge_deleted` through the purge, `import --prune-missing`, the
  import orphan pass that drops an image a document stopped referencing,
  `doctor --fix`'s orphan sweep, and `Store::delete_image_asset` — deletes
  `<root>/_assets/<id>` in every configured root after the transaction that
  removed the row committed, and only when that row really went (a row a second
  concept or document still links keeps its file). Only a *content-addressed
  copy* is deleted: the name must be exactly the id `kind="image"` writes —
  `<32 lowercase hex>.<png|jpg|gif|webp>`, the same helper that mints it — **and**
  the bytes on disk must hash to the hex part of that name. `_assets` predates
  the kind, so a hand-placed `logo.png` a markdown reference resolves from is
  user data, not a cache: it stays even when a row with its name goes, and so
  does a content-shaped name whose bytes do not hash to it; an id with a
  separator, `..` or a drive colon names no file at all. A file-delete failure is
  a warning, never an op failure. The copy a failed commit made is taken back
  too, while a file that was already there (a shared asset, or one placed for a
  markdown reference) stays.
- **`search --target images` spent result slots on images no concept owns.**
  The image path asked the vector index for exactly `limit` hits and looked
  their owners up afterwards, so an `ImageAsset` row no `INCLUDES_ASSET` edge
  reaches — the leak a graph built before a re-import dropped its rows still
  holds until `doctor --fix` runs — came back with a null `id` and `concept_id`
  and used up a slot an owned image should have had. The fetch now grows when
  the owned rows fall short: `search::deeper_k` takes the index query from
  `limit` to at most `FETCH_CAP` (1000) hits until `limit` linked rows are found
  or the index is exhausted, unlinked rows are dropped before the trim, and the
  rows keep the order the index returned them, so `distance`, `relevance_score`
  and the smallest-cid owner choice are unchanged, as is the result shape the
  recorded `okf-ops/1` fixtures pin. Two lib tests cover it: a graph whose two
  nearest neighbours are leaks still answers with its three linked images, and
  a graph with fewer linked images than `limit` answers with all of them.
- **A markdown body mordant cannot chunk aborted the document's import.**
  mordant 0.11.0's `MarkdownChunker::get_all_chunks` panics with `byte range
  starts at 2 but ends at 0` on a body like `"/\n:\n-:\n- "` (a node whose end
  precedes its start; opticsWolf/mordant#1,
  https://github.com/opticsWolf/mordant/issues/1, unfixed on main), and
  `split_into_chunks` called it unguarded, so one document carrying that shape
  failed its own import — and the process, for a caller that does not catch
  it. The call is wrapped in `std::panic::catch_unwind`, and a panic falls back
  to one `Paragraph` chunk from byte 0 to the body's last non-space byte, still
  through `cap_chunk_budget`, so the size caps and the offset-tiling contract
  hold; a `tracing::warn!` names the document and the panic message. The
  default panic hook still prints the panic to stderr — silencing it around one
  call needs `set_hook`, which is process-global and would race every other
  thread in a server. The parser, linter, meta and `BasicReader` entry points
  were audited on the crashing body and on 4000 generated ones and did not
  panic, so only the chunker is guarded. The shrunk body is a unit test, and
  the proptest regression seed that found it stays in
  `tests/fuzz_robustness.proptest-regressions`.
- **A strict reembed reported a vision model change as an encoding
  difference.** `strict_vision_encoding` compared the precision and space pins
  only, so switching `image_model_id` to another vision model paired with the
  same text model planned `captions_only` and reported a space difference,
  while the next image import fails `IMAGE_PIN_MISMATCH` until those rows move
  — a note that never said so. The configured model id (`vision_identity`, no
  session opened) is now compared with `embedding_image_model`, by id, exactly
  as ingest decides whether the pins may follow the lane: when it differs, the
  `images` block's `vision_encoding` carries `pinned_model` and
  `configured_model` beside the precision and space fields it already had, and
  the `note` says the graph's N vision rows were encoded by the pinned model,
  that the next import is refused, and lists the ways out that refusal names —
  one function builds them for both (`stale_pin_options`), and
  `okf reembed --images reembed` is still offered only for a lane paired with
  the graph's text model. A same-model precision or space change reports
  exactly what it did, a deferred identity stays `"deferred"`, and strict still
  re-encodes no vision row.
- **A re-import leaked the image rows a document stopped referencing.** A
  replacement deletes and recreates the concept (`import_one`'s `DETACH
  DELETE c`), which took the concept's `INCLUDES_ASSET` edges with it before
  `ingest_concept_images` ran, so its orphan loop — the reference count that
  drops a row once no document links it — had nothing to look at. An image the
  document stopped referencing stayed as an `ImageAsset` row no concept linked,
  keeping its bytes, its vector in `image_omni_idx`, and (for a vision row) the
  image pins that described it. The replacement now reads the linked asset ids
  in its own transaction (`Store::linked_image_asset_ids_on`) and MERGEs the
  edges back after the concept is recreated, so the existing orphan loop
  deletes what the document dropped, with its reference counting and its pin
  handling. Every path through `import_one` gets this: an explicit
  `import_files`, an `import_bundle` (bulk or not, and the `rebuild=force`
  index drop), and `update`/`supersede` through `write_and_import`. A graph
  that already leaked is repaired by `doctor --fix`, which now sweeps every
  `ImageAsset` row no concept links in one `with_write_tx`
  (`Store::sweep_orphan_image_assets`, through
  `Store::delete_orphan_image_asset_on`) so the image pins clear once, with the
  last vision row; the count is logged rather than returned, because the
  recorded `okf-ops/1` contract fixture pins the `fixed` result shape.
- **The image pins outlived the last vision row.** The pins
  (`embedding_image_model`, `embedding_image_space`,
  `embedding_image_text_partner`, `embedding_image_precision`) describe the
  encoding of the stored vision vectors, but only a vision import
  (`pin_image_graph`) or `images=demote` ever removed them, so a graph that
  deleted or rewrote its last vision row kept naming an encoder it no longer
  held. Every path that removes an `ImageAsset` row or moves one off the vision
  route — a concept purge (`purge_concept`, shared by the tombstone sweep and
  the deleted-file sweep), ingest's orphan unlink
  (`Store::delete_image_asset_on`) and an import that rewrites a vision row as
  a caption row — now runs the removal, a `LIMIT 1` `vision-onnx` existence
  probe (`Store::has_vision_rows_on`, the probe `pin_info` already used) and
  the pin deletion (`Store::clear_image_pins_if_unused_on`) in one
  `with_write_tx`, logging one `tracing::info!` when it clears them. Caption
  rows never keep the vision pins alive, and `embedding_image_text_space` is
  not part of the group: it names the text engine's space, which the caption
  rows still hold vectors in.
- **A shared `okf-asset://` image failed the second document's import.**
  `asset_id` gave every document that references one stored asset the same
  `ImageAsset` id, while the caption route hashed a fallback caption naming
  *that* document and the image's index — different per document. The first
  import wrote the row; the second one computed another hash, deleted the row
  (which another document still linked, so nothing was deleted) and then failed
  `CREATE (i:ImageAsset ...)` with `Found duplicated primary key value logo`,
  after the document's text had already committed. Each image is now written in
  one transaction that upserts the row (`MERGE` on the id, every column set),
  links this document to it and bumps `write_epoch` once, so a shared asset is
  rewritten instead of refused whatever document imports it, the last import
  wins its text, and a failure between the old delete and create can no longer
  leave the image gone until the next import. The orphan unlink and its epoch
  bump move in one transaction too. The fallback caption of a *shared* asset is
  now the asset name alone (no document, no index), since the one row serves
  every document that links it; path-based images keep the caption they had
  (their id already names the document, and changing it would re-encode every
  existing caption row).
- **`pin_info` reported an image-model mismatch nothing depended on.** A graph
  whose vision rows are all gone, or one that ingests with `mode=text`, kept
  `embedding_image_model` and reported it as a mismatch even though no stored
  vector reads the pin: ingest replaces a pin like that on the next vision
  import, and the reembed planner ignores it with no vision row. `pin_info`
  now names the image mismatch only while at least one `vision-onnx` row
  exists, asked as a `LIMIT 1` existence probe rather than a count (the
  `embed_route` column has no index, so the scan stops at the first match);
  the `mismatch` list the op surfaces follows it. The pinned values stay in
  the `image` block either way, so a reader still sees what the graph holds.
- **A precision change of the same vision model left the image pins behind.**
  `pin_image_graph` wrote `embedding_image_precision` and
  `embedding_image_space` only when they were absent, so `image_precision`
  fp32 -> fp16 (or `auto` landing differently on another device) kept the old
  values while imports hashed and encoded rows at the new one — and a native
  space string names its precision. The pins now follow the configured lane in
  the same transaction when no `vision-onnx` row depends on them (logged at
  info); with rows stored they are kept, because they describe those rows, and
  ingest warns once per call with the pinned and configured precision and the
  remedy `okf reembed --images reembed`, which re-encodes only the rows written
  at another precision and re-pins precision and space. A precision-only change
  is never refused, and the model-mismatch handling is unchanged.
- **A strict reembed said nothing about a graph at two vision encodings.** With
  the precision and space pins describing the rows already stored and the
  configured lane encoding new ones at another precision or space, the default
  `strict` policy planned `captions_only` and reported nothing, so a user
  running a plain `okf reembed` never learned that `images=reembed` makes the
  rows uniform. The `images` block now carries `vision_encoding` —
  `pinned_precision`, `configured_precision`, `pinned_space`,
  `configured_space`, or `"deferred"` when only an open lane could name them
  (`image_precision=auto`, an external host), resolved from settings and the
  registry without opening a session or reading `data` — and a `note` naming
  the remedy: `okf reembed --images reembed` for a lane paired with the graph's
  text model, otherwise a paired lane or `okf reembed --images demote`. How
  many rows sit at each encoding is not knowable (hashes are opaque), so the
  note says "may be", never a count. Strict still never re-encodes a vision
  row, and a dry run reports the same block as a real run.
- **A stale image-model pin dead-ended every import.** A graph an older
  unpaired fallback pinned (`embedding_image_model` = the jina nano vision
  model, plus its precision, space and text partner) refused any later vision
  model with `IMAGE_PIN_MISMATCH` and no way out — and the same refusal hit a
  legitimate vision model switch, because `pin_image_graph` compared the stored
  pin with the configured model and stopped there. A pin no vision row holds a
  vector from constrains nothing, so inside the same pin transaction the graph
  is now repointed to the configured lane (model, precision, space and text
  partner, logged at info; `embedding_image_text_space` unchanged). With vision
  rows still stored the switch is refused as before, now with `pinned_model`,
  `configured_model` and `vision_rows` fields and a remedy naming what ends it:
  `okf reembed --images reembed` (offered only when the configured lane is
  paired with the graph's text model), `okf reembed --images demote` (with its
  `mode=text` gate), or setting `image_model_id` back to the pinned model.
- **A native vision lane was paired with the wrong text model, silently.**
  `NativeVision` implemented no `text_partner()`, nothing validated the
  pairing, and `default_image_model_id` fell back to nano vision for any text
  model the registry did not partner: ingest encoded and pinned vision vectors
  that no query of the graph could reach, on every import, while only
  `plan_vision_reembed` checked the pairing. `NativeVision::text_partner()` now
  returns the registry partner (`builtin_text_partner(model_id)`, cached at
  open), so the single pre-write check in `pin_image_graph` covers native and
  external lanes alike; an explicit `image_model_id` naming a lane paired with
  another text model fails `IMAGE_PIN_MISMATCH` before any store write, naming
  the vision model, its partner and the graph's text model, with a remedy that
  offers a paired model, unsetting `image_model_id`, or `mode=text`. A real
  `images=reembed` run refuses a native lane whose registry partner is another
  text model before opening an ONNX session for it.
- **A re-ingested image kept stale text when its bytes did not change.** The
  hash-matched branch only re-linked the asset, so an edited alt text (or a
  caption a pre-0.18 vision row never stored) stayed wrong until the bytes
  changed: a `vision_hash` ignores the caption. Ingest now compares the
  stored `alt_text`/`caption` with what it computed and updates them in
  place — no re-encode, no delete-and-create, and no `write_epoch` bump,
  because no index covers those columns.
- **Re-importing an unchanged image paid a full vision encode.** Ingest
  encoded the bytes first and compared the hash afterwards. It now hashes
  `vision.model_id()`, its precision and the bytes up front, so unchanged
  bytes take the existing hash-matched branch (link the row, refresh its
  text) without touching the encoder; only new bytes are encoded.
- **Re-importing an unchanged caption image paid a full text encode.** The
  caption route encoded the caption first and compared the hash afterwards, so
  every re-import ran the text model once per caption that had not changed and
  then threw the vector away (the hash-matched branch links the row and
  refreshes its text). Ingest now hashes the caption up front, exactly as the
  vision route hashes the bytes, and encodes only when the stored
  `content_hash` differs — including the caption fallback of an image the
  vision lane refused. `text_hash` is model independent, so a text-model change
  is still the reembed's job, as before.
- **A cancelled or failed `reembed` left the vector indexes dropped.** Both
  cancellation returns and any `?` error in the batch loop skipped
  `create_search_indexes`, and `reindex if_dirty` cannot repair it because a
  reembed never bumps `write_epoch`. A guard now rebuilds the indexes
  (including `image_omni_idx`) on every exit path that skips the normal
  rebuild.
- **Ingest left `embedding_image_text_space` unset on an external vision
  host.** `pin_image_graph` returned as soon as it had written the host's own
  `embedding_image_space`, so the text space queries land in was never
  recorded, while `images=reembed` writes that pin unconditionally. The
  partner-mismatch refusal is unchanged; the text space is now pinned for
  every vision lane, native or external.
- **A refused external vision host kept its pins, and the next import skipped
  the check.** `pin_image_graph` wrote `embedding_image_model`,
  `embedding_image_text_partner`, `embedding_image_precision` and
  `embedding_image_space` before it compared the host's declared text partner
  with the configured model, and that comparison only ran while
  `embedding_image_space` was still unset. The first import of a mismatched
  host therefore failed after pinning, and the second stored vision vectors no
  text query could reach, with no error. The partner mismatch is now refused
  before any pin is written and on every import, so a graph an earlier refused
  import already left pinned is refused again rather than silently accepted.

### Pins

- `embroider =0.17.1` — was `=0.17.0`. Same models and vector spaces; it is
  still the crate that pins `ort` at `=2.0.0-rc.13`. It turns off
  `tokenizers`' default features, so the core no longer builds
  `esaxx-rs/cpp`.
- `bobine =0.13.0` — was `=0.10.3`. Built only as the separate
  `okfgraph-pdf` plugin; the plugin still enables `tokenizers`' defaults
  (and so `esaxx-rs/cpp`), which keeps the vendored CRT patch needed there.
- LadybugDB prebuilt core `LBUG_VERSION=0.23.1` — was `0.23.0`; the `lbug`
  crate pin stays `=0.23.1` (storage 53 unchanged).
- `ort =2.0.0-rc.13`, `mordant =0.11.0`, `rmcp =3.11.0`, `image =0.25.10` —
  unchanged.

## [0.18.2] — 2026-12-06

A dependency pin release. `embroider` and `bobine` both moved and neither
published an API change, so the source tree is untouched: what moved is the
two pins, the lock, and the versions the site, the release gate and the
packaging scripts state.

### Changed

- **`embroider =0.17.0`** (was `=0.16.1`) and **`bobine =0.10.3`** (was
  `=0.10.1`). No code moves with them. 0.17.0 still pins `ort` exactly at
  `=2.0.0-rc.13`, and bobine 0.10.3 accepts `embroider >=0.15, <0.18`, so a
  build with `embed` and `pdf` keeps a single `embroider` and a single `ort`
  in the graph. `cargo update -p embroider -p bobine` moves two lock lines and
  nothing else.

### Removed

- **`uv.lock`**, and the site test that cross-checked it
  (`tests/test_pages.py::test_pages_published_stack_matches_pins`). The root
  `pyproject.toml` was deleted in the 0.16.0 Rust-core cutover, so `uv lock`
  refuses to run and the file pinned bobine 0.9.1 / embroider 0.15.1 two
  trains behind the crates. Nothing read it: the Python package is the
  maturin-built wheel in `bindings/python`, whose only dependency is pydantic.

### Pins

- `embroider =0.17.0` — was `=0.16.1`. Same models, same vector space; it is
  still the crate that pins `ort`.
- `bobine =0.10.3` — was `=0.10.1`. PDF and Office import produces the same
  documents.
- `ort =2.0.0-rc.13`, `mordant =0.11.0`, `rmcp =3.11.0`, `image =0.25.10` —
  unchanged.

## [0.18.1] — 2026-12-01

One build carries one `embroider`, one `ort` and one `reqwest`: a crate that
links okfgraph and Silk's crates resolves no duplicate of any of the three,
and a fresh `cargo update` cannot drift the ONNX Runtime API under the embed
lane. It is also the first release that ships standalone `okf` and `okf-mcp`
archives beside the wheel.

### Added

- **Release binaries** (OKF-10). Every tagged release now attaches `okf` and
  `okf-mcp` for Windows x64 (zip), Linux x64 and macOS arm64 (tar.gz), named
  `okfgraph-<version>-<target-triple>.<ext>`, built with
  `server, cli, mcp, embed, vision, pdf, producer-sqlite`. Each archive holds
  both binaries, the `okfgraph_pdf` plugin (which is what PDF/Office import
  loads — the `pdf` feature only adds the dependency), the licence files and
  a short README; the workflow also writes a `.sha256` per archive and one
  `SHA256SUMS` for the release. ONNX Runtime stays dynamic: the assets state
  that they expect ONNX Runtime 1.31.1, any 1.27 or newer loads.
- **`okf --version --json`** (OKF-10): `{version, contract, features, ort,
  lbug}` — the op contract (`okf-ops/1`), the same `features` list `GET
  /health` reports, the ONNX Runtime release the build expects and the ladybug
  crate version. `null` where the engine is not compiled in. Plain `okf
  --version` keeps its one-line output. `scripts/check_binary_version.py` is
  the release smoke.

### Changed

- **`embroider =0.16.1`** (was `=0.16.0`). 0.16.1 pins `ort` exactly at
  `=2.0.0-rc.13`; 0.16.0 wrote a bare `2.0.0-rc.13`, which cargo reads as a
  caret range, so a downstream workspace that resolved fresh took
  `2.0.0-rc.15` and stopped compiling. bobine 0.10.1 accepts
  `>=0.15, <0.17`, so `embed` and `pdf` in one build link a single embroider.
  Same models, same vectors, no code changes.
- **`reqwest 0.13`** for the `client` and `external` features (was 0.12).
  0.13 renames the TLS feature (`rustls-tls` → `rustls`, now the default
  backend) and makes `query`/`form` opt-in; okfgraph keeps `json` and `rustls`
  only, builds its own URLs, and the `client`, `client-blocking` and `external`
  wiring (`reqwest/blocking`) is unchanged. Nothing in `src/client` or
  `src/embed/external.rs` needed an API change. The client now trusts the
  platform verifier instead of bundled webpki roots — the same root store
  `hf-hub`'s 0.13 build already used — so `reqwest 0.12.28` and `webpki-roots`
  leave the lock and one `reqwest` remains for every crate in the graph.

### Fixed

- **The macOS release archives relocate cleanly** (OKF-10). The staged
  `lib/libssl.3.dylib` and `lib/libcrypto.3.dylib` are re-identified with
  `install_name_tool -id` before their dependencies are rewritten, so no file
  in the archive names `/opt/homebrew/opt/openssl@3/lib` — not even the first
  line `otool -L` prints — and the "Verify the relocated macOS binaries" step
  now reads dependency lines only instead of matching that header.

### Pins

The exact pins Silk checks (`OKFGRAPH_INTEGRATION_PLAN.md` OKF-11;
`cargo xtask pins --okfgraph` in Silk's CI compares them with what Silk
resolves). A bump of any of these is announced here, under this heading, in
the release that makes it, so Silk moves in the same cycle:

- `embroider =0.16.1` — lane B parity: `silk-onnx-serve` and okfgraph's embed
  lane load the same models and write the same vectors. It is also the crate
  that pins `ort`.
- `ort =2.0.0-rc.13` — the ONNX Runtime ABI embroider 0.16.1 links
  (`2.0.0-rc.15` takes an `&Environment` in `Session::builder()` and does not
  compile against it).
- `bobine =0.10.1` — unchanged; PDF and Office import produces the same
  documents on both sides.
- `mordant =0.11.0` — unchanged; the converter engine bobine drives.
- `rmcp =3.11.0` — unchanged; `silk-mcp` and `okf-mcp` speak the same
  protocol.
- `image =0.25.10` — unchanged; the vision lane decodes the same pixels.

## [0.18.0] — 2026-11-30

**Breaking: `okf serve` now wants a bearer token** on every route but
`GET /health` (OKF-7). Clients that find the owner through its discovery
record (`OkfClient::connect`, Python `okfgraph.connect`, `okf`, `okf-mcp
--connect`) pick it up themselves; others pass `token=` or set
`OKFGRAPH_TOKEN`, or the owner runs with `--no-auth`. This is 0.18.0; see
`docs/release-notes-0.18.0.md`.

### Added

- **Long ops as jobs** (OKF-5). `JOB_OPS` grows from `reembed` to
  `import_files`, `import_bundle`, `sync`, `produce`, `reindex` and
  `export_bundle`. One job runs at a time; another job, or a write over
  `POST /ops/<op>`, answers 409 `JOB_IN_PROGRESS` (`REEMBED_IN_PROGRESS`
  while a reembed runs) at once instead of waiting on the owner lock. Reads
  keep working.
- `GET /jobs/<id>/events`: the job as Server-Sent Events, `progress` on
  each change, then one `done`, `failed` or `cancelled`. Job views gain
  `progress {fraction, done, total, message}` and `cancellable`.
  `OkfClient::job_events` reads them (`JobEvents::next`).
- A job-lane `import_files` runs in batches of 16 files
  (`ops::IMPORT_JOB_BATCH`), reporting progress after each; a cancel stops
  at the next batch, rebuilds the indexes and reports `cancelled`,
  `resumable` and `imported {files, total}`. Rerunning the import finishes
  it. Other job ops can be cancelled only while queued (documented).
- **Leases and idle exit** (OKF-6). `POST /leases {client, pid}` →
  `{lease_id, ttl: 60}`, `POST /leases/<id>/renew`, `DELETE /leases/<id>`.
  `okf serve --idle-exit SECONDS` exits once no lease, job or request
  (`GET /health` aside) was live that long. `POST /admin/shutdown` stops the
  owner like Ctrl+C. `/health` reports `auth`, `leases`, `jobs` and
  `idle_exit`. `okf` and `okf-mcp --connect` hold a lease while they use an
  owner; the blocking client's `OpHttpClient::lease` renews one on a thread
  until its guard drops. Async: `take_lease`, `renew_lease`,
  `release_lease`, `shutdown`.
- **The bearer token** (OKF-7). `okf serve` writes 64 random hex characters
  to `<db>.serve.token` (mode 0600; on Windows an ACL for the current user
  only, set before the token is written) and names it in the discovery
  record (`token_file`, `auth`). A missing or wrong token is 401
  `AUTH_REQUIRED` with `WWW-Authenticate: Bearer`. `client::token_for`,
  `client::env_token`, `with_token` on both Rust clients,
  `blocking::connect`; Python `OKFClient(..., token=)`, `token_for` and
  `connect`. `--no-auth` turns it off with a warning.
- The `JOB_IN_PROGRESS`, `AUTH_REQUIRED` and `HOST_REFUSED` codes.
- `tests/lane_parity.rs`, the OKF-8 lane test (ignored by default; needs
  running hosts). It imports one bundle through lane A (in-process
  embroider), lane B (`python -m embroider.serve`) and lane C (a declared
  host such as llama-server), then checks that A and B pin one space and
  store identical vectors (`abs = 0`), C's gguf (or declared) pin and its
  upgrade from a 0.17.0 pin, and that a graph refuses the other kind of
  host. First run (CPU, fp32, 512 dims): 42 rows, max |A − B| = 0; lane C
  on a jina-embeddings-v5-text-nano GGUF (llama.cpp b10715). On Windows
  set `ORT_DYLIB_PATH` to an ONNX Runtime 1.31 DLL, or a system
  `onnxruntime.dll` (1.17) aborts lane A.

### Changed (breaking)

- `okf serve` binds loopback only; another address is `CONFIG_INVALID`
  unless `--allow-remote`. Requests whose `Host` is not loopback are 421
  `HOST_REFUSED` (DNS rebinding) unless `--allow-remote`.
- Every route but `GET /health`, `/mcp` included, wants the token.
- `server::serve_with(settings, &ServeOptions)` carries the new options;
  `serve(settings, listen)` keeps its signature with the defaults.

### Changed

- **The GGUF space pin.** A llama.cpp host that reports its model at
  `GET /v1/models` (`data[].meta`) now writes the space
  `gguf/<stem>+p<6hex>:<dim>`: the file name plus a SHA-256 fingerprint of
  `n_vocab`, `n_ctx_train`, `n_embd`, `n_params`, `size` and `ftype`. Another
  quantization or model under the same name is refused
  (`SPACE_PIN_MISMATCH`, `differs: "space"`); embroider, GGUF and plain
  declared spaces never mix (`differs: "host"`). A known `embed_family`
  whose native width is not the GGUF's `n_embd` is `CONFIG_INVALID`.
  `docs/external-api.md` describes the hash exactly.
- `Embedder::space_aliases()`: pins an older release wrote for the same
  engine. A llama.cpp graph from 0.17.0 (`declared/...`) is accepted and
  its next write upgrades the pin to the gguf space, with no re-embed.
- A GGUF text host turns image ingestion to captions, as a declared host
  does.

### Fixed

- `okf produce --sync` always failed with `MISSING_PARAM` (`producer is
  required`): the `--from` value never reached `producer`. It now does, and
  plain `okf produce` still sends it as `source_type`.
- A `sync` whose cursor matches no longer counts `log.md` in `files`, so the
  count matches the run that wrote the bundle.
- A lib test runs SQLite produce, an unchanged-cursor sync and a changed
  source in CI's `store,producer-sqlite` build.

## [0.17.0] — 2026-11-30

**The first open of a graph upgrades its ladybug storage (49 → 53, one
way); back graphs up first. The Python API, ops, CLI, MCP and schema v10 are
unchanged.** See `docs/release-notes-0.17.0.md`.

### Added

- **A client-only build** (OKF-1). `default-features = false, features =
  ["client"]` gives settings, model metadata, the op vocabulary, errors and
  an HTTP client, with no LadybugDB, SQLite, ONNX Runtime, bobine, image
  codecs or axum. `scripts/check_client_tree.py` checks this in CI.
- `client::OkfClient`: an async client (`at`, `connect`, `health`,
  `health_raw`, `call`, `call_raw`) and async `client::discover`, safe
  inside a tokio runtime.
- The `FEATURE_DISABLED` error code, with `fields.feature` and a remedy
  that names the feature to build with.
- **A typed, versioned op contract, `okf-ops/1`** (OKF-3). `meta::contract`
  has a params type for each of the 32 served ops (the trait `Op`) and typed
  outputs where the shape is fixed (`SearchHit`, `Concept`, `DeleteResult`,
  ...). Unset optional params are left out, so the server's defaults apply.
  Each type keeps a flattened `rest` map for fields it does not type, so
  nothing is dropped. `OkfClient::call(&params)` returns the typed output.
- `tests/contract/okf-ops-1/`: one fixture per op, with real calls recorded
  by the parity runner (`parity/tools/gen_contract_fixtures.py`). A test
  round-trips every example through the types. CI fails when a fixture
  changes without a new contract major (`scripts/check_contract_fixtures.py`).
- `/health` also reports `contract`, `version`, `features` (the optional
  engines in the build) and `op_catalog` (each op's `read`/`write` kind and
  whether it can run as a job). `GET /ops` is unchanged.
- `OkfClient::connect` checks the contract. An owner with another major, or
  one with no contract (0.16 and older), is the new `CONTRACT_MISMATCH`
  error, not `None`: it still holds the database.
- `error::ErrorCategory` and `OkfError::category()`: a closed mapping from
  each code to what it means for the caller (`not_found`, `invalid_params`,
  `space_mismatch`, `locked`, `busy`, `feature_disabled`, `unavailable`,
  `refused`, `cancelled`, `io`, `outcome`, `internal`). The wire envelope is
  unchanged: `remedy` is the fix and `fields` the details.
- Typed jobs on the async client (OKF-4): `submit_job(&params)` (only for
  ops that can run as jobs, the trait `JobOp`: today `reembed`), `job(&id)`,
  `cancel_job(&id)` and `jobs()`. `JobStatus` has the state (`JobState`,
  with `is_terminal`), the progress (`phase`, `done`, `total`, `fraction`),
  the typed result (`output::<P>()`) and the typed error (`failure()`).
- A daemon lifecycle a manager can rely on (OKF-6 basics):
  - `okf serve --port N` serves on `127.0.0.1:N`; `--port 0` picks a free
    port, and the discovery file has the real URL.
  - The discovery file `<db>.serve.json` is versioned (`format: 1`) and adds
    `started_at`, `version` and `contract`; `db_path` is canonical. It is
    written atomically (temp file, then rename) after the database is open
    and locked, and removed on a clean exit.
  - A database another process holds makes `okf serve` exit with code 3 and
    one JSON line on stderr, `{"kind": "locked", "holder_pid", "holder_url",
    "fix", ...}`, instead of an `INTERNAL` lbug error.
  - Shutdown on Ctrl+C, SIGTERM and the Windows console signals cancels
    running jobs and waits for them (up to 60 s) before removing the record.
- Settings by file (OKF-8): the global `--settings FILE` (`-` for stdin)
  reads one JSON object of canonical setting names (plus `roots`; `$schema`
  is ignored), for every verb and for `okf-mcp`. An unknown key is
  `CONFIG_INVALID` with `fields.setting`. Precedence: `okfgraph.toml` < env
  < file < flags. Library: `Settings::load_with_file`,
  `settings::read_settings_file`.
- The settings schema: `okf settings --schema` and
  `meta::settings::schema()` give JSON Schema (draft 2020-12, `$id`
  `urn:okfgraph:settings:1`) with each setting's type, default, allowed
  values and help. An `x-okf` object adds its section, env var, flag,
  okf-mcp support and `show_when` (for example `endpoint_url` only when
  `backend` is `external`). `okf settings` alone prints the merged settings.
  `settings` is a Rust-only verb (`cli::RUST_COMMANDS`).
- `/health` reports `pins`: for the `embed` and `image` lanes, the graph's
  pinned space (`db_pin`), the loaded engine's (`engine_pin`, `null` until
  one loads), `engine_loaded` and `match`; plus `empty` for a graph with no
  vectors yet. Reading it never loads an engine. Typed as
  `contract::PinReport` / `LanePin` on `Health::pins`.
- Pin refusals (`SPACE_PIN_MISMATCH`, `PRECISION_PIN_MISMATCH`,
  `MODEL_PIN_MISMATCH`, `DIM_MISMATCH`) carry `fields.lane`, `db_pin` and
  `engine_pin` (and `differs` for a space), so a client can show both sides.
  Their remedies say what works: switch back, or `okf reembed` into the new
  space; a new width needs a new graph, since reembed cannot change it.
- **Model metadata without ONNX Runtime** (OKF-2). `meta::models` lists
  the builtin text, image and rerank models (`embed_models`,
  `vision_models`, `rerank_models`, `embed_model`), with width, ladder,
  measured precision tiers, vision partner and token ceiling; the external
  families (`external_families`, `external_family`); `family_ladder`; and
  `DIM_RANGE`. It reads embroider's registry, built with only embroider's
  new `registry` feature, so the `client` build lists models offline and
  still links no ORT, tokenizers, hf-hub or ndarray
  (`scripts/check_client_tree.py` checks those instead of embroider).
  The external lane reads its `nomic-v1.5` ladder and prefixes from the
  same table.
- `docs/external-api.md`: the routes, request and response shapes, auth and
  `/v1/models` identity an `external` embed, image or rerank host must
  answer.
- **`embeddinggemma-2` external family**: EmbeddingGemma 2 as GGUF on
  llama.cpp (`--embeddings --pooling mean`). Native 768, ladder
  128/256/512/768 (checked against embroider's model), and
  `embed_prefixes = "embeddinggemma-2"` applies embroider's prefixes
  (`task: search result | query: ` / `title: none | text: `).

### Fixed

- **Declared hosts and embroider vectors no longer mix.** A host without
  an identity row had no space, and the space pin was skipped when either
  side lacked one: an embroider-built graph accepted llama-server vectors
  whenever model id and width matched, and the first write from an
  embroider engine stamped its space onto a declared host's graph. A
  declared host now writes `declared/<family>@<model_id>:<dim>`, and the
  pin refuses embroider vs declared both ways (`SPACE_PIN_MISMATCH`,
  `differs: "host"`). Two identical declared spaces match. Graphs a
  declared host wrote before 0.17 carry no space and take the declared one
  on their next write; `okf reembed` moves a graph between the two.
- A declared text host turns the vision route off (images go to
  captions): embroider image vectors share the ONNX text space, which a
  declared host's queries cannot reach.
- The `server` feature without `mcp` compiles again. The `mcp` cfg sat on
  the wrong line of `http_router`. CI now checks `server` on its own.

### Changed

- New features: `meta`, `client`, `client-blocking`, `store` and
  `producer-sqlite`. The defaults are `store`, `producer-sqlite`, `embed`,
  `external` and `vision`, so a default build is the same as 0.16.
- **Breaking for `default-features = false` users:** LadybugDB and the
  router now need `store`, and the SQLite producer needs `producer-sqlite`.
  Without it, `produce` and `sync` answer `FEATURE_DISABLED`. Use
  `features = ["store", "producer-sqlite"]` for 0.16's no-default build.
- The blocking `OpHttpClient` moved to `client::blocking` (feature
  `client-blocking`, implied by `cli` and `server`). `server::client` and
  `server::discovery_file` still work as aliases.
- The op vocabulary (`OP_NAMES`, `READ_OPS`, `WRITE_OPS`, `OpClient`,
  `is_op`) lives in `meta::ops`. `ops` re-exports it.
- The `reqwest` dependency no longer turns on `blocking` by itself;
  `client-blocking` and `external` do.
- embroider `=0.16.0` (was `=0.15.1`), with `default-features = false,
  features = ["registry"]`. `meta` turns it on and `embed` adds
  `embroider/runtime`; `external` now implies `meta`. Same models and
  vectors as 0.15.1.
- bobine `=0.10.1` (was `=0.10.0`) in okfgraph and `okfgraph-pdf`.
  bobine 0.10.1 accepts embroider 0.16, so a `pdf` build links one
  embroider instead of 0.15.1 and 0.16.0 side by side.
- **ladybug 0.22.1 → 0.23.1** (`lbug =0.23.1`, core 0.23.0). Storage
  version 49 → 53: the first open under 0.23 upgrades a graph in place,
  and 0.22.x can no longer read it afterwards. Back up graphs and upgrade
  every `okf`/`okf-mcp` that opens the same file together (README
  "Upgrading ladybug"). The 0.15 Python oracle (`ladybug==0.22.1`) cannot
  read graphs written by 0.17. Checked on a copy of the `oracle-v10`
  parity fixture: open, upgrade, full dump.
- lbug 0.23 rows are `Result<Vec<Value>, ConversionError>`; a value that
  does not convert now returns an error from the query instead of
  aborting it.
- `.cargo/config.toml` pins `LBUG_VERSION` (the prebuilt core). Without
  it the lbug build script downloads the core's *latest* release, so a
  fresh build of 0.16.x after 2026-11-25 linked core 0.23.0 under the
  0.22.1 crate. It also sets `-DNOMINMAX` for MSVC: lbug 0.23.1's
  C++ shim does not compile on Windows without it. Both live in this
  repository's cargo config, so crates depending on okfgraph from
  crates.io need the same two variables.

## [0.16.1] — 2026-11-22

**Patch release. No public API, op, CLI, MCP or schema change.**

### Changed

- `bobine` 0.9.1 → 0.10.0: tagged-PDF math/provenance, explicit input/body
  limits, binary text fallback detection and corrected PPTX slide image order.
- `mordant` 0.10.1 → 0.11.0: new engine switches and extensions; the old
  engine set is pinned explicitly with `default-features = false`, so 0.16
  Markdown output is unchanged.
- The parity oracle venv now uses the same `bobine`/`mordant` versions; the
  tagged Python 0.15 source itself is unchanged.

See `docs/release-notes-0.16.1.md`.

## [0.16.0] — 2026-11-22

**Rust core cutover.**

### Added

- Native Rust core in `src/` implementing all 30 router ops, the 29-command
  CLI, 11 MCP tools, HTTP ops/jobs and `okf serve` with TCP and POSIX UDS.
- Public stdlib `OKFClient`, `discover()` and `serve_file_for()`.
- External embed/rerank/vision lanes behind the `external` feature.
- Native PDF/Office plugin with a stable C ABI, bundled inside the wheel as
  `okfgraph/_plugin/` so a tag publishes one PyPI project.
- Python 3.12–3.14 wheels for Windows x64, Linux x86_64 and macOS arm64.
- Differential, fuzz, performance, SSRF, extension-integrity, crash-report
  and dependency-audit gates; see `docs/release-gate.md`.

### Changed

- Python is now a thin public facade over a PyO3 native extension; there is no
  Python fallback.
- Engine pins are checked against the loaded engine and vector space;
  `max_length` is ignored.
- Image import mode is per operation (`text`, `optional`, `omni`).
- `doctor` accepts `stale_days`, `fix`, `strict` and `cache_dir`.
- HTTP jobs are in-memory and non-durable; `okf serve` serializes all ops
  through one owner lock.
- CLI and MCP proxy borrow a live `okf serve` owner unless
  `OKFGRAPH_NO_SERVER=1`.

### Removed

- The Python implementation from the default tree, including
  `okfgraph.components.*`, `okfgraph.ops.*` and the root `pyproject.toml`.
  Python 0.15 remains available at tag `python-oracle-0.15.0`.
- Python 3.11, Linux aarch64 and macOS x86_64 from the first release matrix.
- The separate `okfgraph-pdf` wheel; `pdf` remains a no-op install alias.

### Fixed

- Transactional imports, preserved timestamps, file-backed delete/restore,
  image pruning, path/resource safety, frontmatter identity, YAML parsing,
  export paths, doctor findings/fixes, typed error envelopes and op coverage.
- Ready Ladybug connections, cached pin checks, one-connection hybrid search
  and lean search row projection; the paired benchmark now meets parity.
- Remote-image SSRF redirects/DNS rebinding, extension load verification and
  redacted CLI crash reports.
- Post-cutover review fixes (BUG-067–089): schema-width adoption and
  create-on-open; strict settings precedence and CLI shape normalization;
  shared named-root resolution; graph-only writes, detach guards, staged
  delete and the 24-hour recovery window; Python-shaped traversal, search
  bounds, frontmatter, link and discovery semantics; image caption fallback
  and confined `okf-asset://` ids; sparse BibTeX, export See Also matching
  and multi-path PDF ingest; reembed-only job claiming and owner-wide MCP
  serialization.

### Compatibility

- v10 databases and bundles remain compatible; older or schema-less databases
  are refused with `CONFIG_INVALID`. Python 0.15 is the one-time migration
  path.
- Missing PDF plugin returns `CONVERSION_FAILED` with an install hint instead
  of Python 0.15's raw `INTERNAL`.

See `docs/release-notes-0.16.0.md`, `docs/migration-guide.md`,
`docs/quickref.md` and `docs/README.md`.

## [0.15.0] — 2026-11-16

The EmbeddingGemma 2 precision release: explicit int8 text and vision,
the W3 fusion pin, and the labelled text/image gates.

### Added

- **EmbeddingGemma 2 int8 is a supported explicit precision.** The
  precision codec learned `int8: 8`; unknown stored codes fail closed. The
  image lane accepts `image_precision=int8`, the vision content-hash and
  doctor paths decode it, `pin_info` compares the image model/precision/
  space, and reembed validates precision before it rewrites (it clears an
  unnamed pin rather than leaving a lie). `auto` still never selects
  int8; an unmeasured request falls back to fp32.
- **Labelled text and image gates passed.** Text int8 stayed inside the
  0.5 pt NDCG@10 / recall@20 bar against fp32 at 768 and 512 on BEIR
  scifact and nfcorpus. Vision int8 stayed inside 0.4 pt in both
  directions on a 199-image/995-caption COCO subset, with finite CPU and
  CUDA encodes. Record: `docs/eg2-int8-gates.md`.
- **W3 fusion pin.** Image vectors now carry the partner text space in
  `embedding_image_text_space`; a mismatch with the graph's text space
  refuses. Gemma text and image precision must match because the host
  fuses at the image precision. The fusion identity requires embroider
  0.15.1, which is the release floor.
- **Downgrade check passed.** okfgraph 0.14.2 refuses a new int8 graph
  through the space pin (pinned int8, landed fp32); no schema floor was
  needed. Record: `docs/compat.md`.

### Docs

- `docs/bench-eg2-precision-width.md` now records the codec landing and
  the text gate; `docs/eg2-int8-gates.md` carries the full method and
  numbers for text, image and downgrade, and `scripts/eval_precision.py`
  / `eval_image_precision.py` reproduce them.
- Int8 stays a model-footprint choice, not a database-size one, and image
  graphs still need a fresh database plus re-encode. Audio remains
  mirrored but has no slot.

## [0.14.2] — 2026-11-13

Two operational fixes for the surfaces that run unattended, plus the design
decision for images on a GGUF text graph.

- **A graph this boot created says so (G1).** `okf-mcp` and `okf serve`
  create a missing database on first boot, which is right for new projects —
  but a mistyped `OKFGRAPH_DB_PATH` then looks exactly like a healthy empty
  graph, and an agent sees `data: []`. The router now records whether the
  file existed before this boot; while that graph is still empty, **every
  MCP tool envelope carries a warning** naming the absolute path and the
  setting to check (from `okf-mcp` and from `okf serve`'s `/mcp`; a
  `--connect` client relies on the owning server), `okf serve`'s `/health`
  reports `created`, `okf doctor` leads with a `db_created` line, and the
  server logs a WARNING at boot. The warning stops for good at the first
  concept, and a concept count that fails never reads as "empty";
  `--create`/failing to boot would break every existing setup, and an agent
  cannot run `okf init`.
- **`--pdf-path` takes folders and patterns (G2).** PowerShell does not
  expand `*`/`?` for programs, so `--pdf-path docs\*.pdf` used to be a
  missing file. A folder now expands to the convertible files directly
  inside it (no recursion) and patterns expand in-process — both keep only
  the extensions bobine converts (pdf, docx, xlsx, pptx, doc, xls, ppt),
  sorted by name, skipping Office owner files (`~$…`) and hidden files, and
  converting a file reached twice only once. Only `*` and `?` are wildcards
  (`papers [2024]\*.pdf` works). A folder or pattern matching nothing is
  `FILE_NOT_FOUND` naming it. A literal path is passed through untouched, so
  bobine's own refusal still names the file. CLI only: MCP ingest stays one
  file per call, where each write is its own approval.
- **Design note for declared image identity.** `docs/plan-declared-image-identity.md`:
  llama-server's `/v1/embeddings` accepts images with `--mmproj`, so a GGUF
  graph keeps both lanes in one runtime and the declared image lane becomes
  the right shape again. Records the checks (name agreement via `--alias`,
  the `multimodal` capability, a two-image probe for the reported
  identical-vector bug, truncation/normalization) and the open questions to
  settle on a current build. No code until those are answered.

### Docs

- Skills: the MCP skill tells an agent what to do with the new-graph
  warning (expected on first setup, a wrong path otherwise) and lists
  `CONVERSION_FAILED`; the ingest skill documents folder/pattern
  `--pdf-path`, says MCP pdf ingest is one file per call, and corrects the
  image-content note (gemma-2 or text-nano graphs; a GGUF graph keeps
  captions); the CLI skill names the `pdf_converter` and `db_created`
  doctor rows.
- README, `docs/converters.md`, `docs/architecture.md` and
  `docs/harness-integration.md` cover both behaviours; the 0.14 plan
  records G1/G2 as decided.

## [0.14.1] — 2026-11-13

The converter-control release: PDF conversion gets the same device and
precision words the embedding and rerank lanes already take, and one
command builds bobine's ONNX sessions once instead of once per file.

- **`pdf_device` / `pdf_precision` (plan E).** Two settings in the `import`
  group, defaults `auto`, validated against the same vocabulary bobine
  exports (`bobine.DEVICES` / `bobine.PRECISIONS`: `auto|cpu|cuda`,
  `auto|fp32|fp16|int8`; `q8` does not exist in the stack and is refused by
  name). They reach `bobine.ConverterConfig` through
  `BobineConverter(device=…, precision=…)`, so conversion can run on a
  different device than embedding — `--pdf-device cpu` while the graph
  embeds on CUDA, or `int8` for the formula pair on a small machine.
  The `pdf` extra floor rises to `bobine>=0.9`, the release that introduced
  the vocabulary.
- **`converter_status()` reports the plan.** `okf model-info --converters`
  and `okf doctor` show what the words resolve to per pass, from bobine's
  `describe()` — requested words before the first session, landed provider
  after. `model_status()` stays cache status only; the two are never mixed.
- **Warm PDF converter (plan F).** `BobineConverter` holds one native
  `HybridConverter` and calls `ingest_document` on it, so
  `okf ingest --kind pdf --pdf-path a.pdf b.pdf c.pdf` builds the
  layout/OCR sessions once. A `threading.Lock` serialises conversions —
  load-bearing, because bobine raises on a concurrent call rather than
  waiting (it cannot block on a native mutex while holding the GIL).
- **Bounded lifetime.** `pdf_idle_seconds` (import group, default 300, `0` =
  release after every conversion) arms one daemon timer per held converter;
  `okf serve` and `okf-mcp` therefore release layout and OCR weights when
  nothing converts, and a one-shot CLI command releases them on exit
  (`OKFRouter.close()`). A knob change closes the warm converter instead of
  holding two sets. `okf doctor` gains a `pdf_converter` line: warm or
  released, which device/precision it resolves to, the last conversion, and
  the pending release.

## [0.14.0] — 2026-11-13

The image-lane release: the vision model can run in an `embroider.serve`
host, so a process that must not load ONNX can embed image content
instead of falling back to captions. No schema change; one new MetaText
key (`embedding_image_space`) and one new error code.

### Added
- **`embedding.image_backend` / `embedding.image_endpoint_url`** — the
  image twin of the text and rerank lanes. `external` points the vision
  route at an `embroider.serve --kind vision --dim <graph dim>` host,
  which receives the **original image bytes** over
  `POST /v1/images/embeddings` and owns the resize, so host and
  in-process vectors hash the same (`vision_content_hash` is unchanged)
  and a graph moves between them with no re-embed.
- **The lane has no declared mode.** The host must answer
  `GET /v1/models` with `engine: embroider`, `kind: vision`, its width,
  landed precision, `space` and `text_partner`; a non-embroider host, a
  text model, a different id/precision/width and a host naming no partner
  are each refused with the remedy named. The compat check runs on the
  host's `text_partner` without importing the crate, and the branch skips
  `_require_ort`, so an import with images succeeds with neither
  `onnxruntime` nor `embroider` in the process.
- **Image space pin**: `MetaText embedding_image_space`, set by whichever
  lane opens first (crate `describe().space` or the host's identity) and
  refused with `IMAGE_PIN_MISMATCH` on a differing space; a graph with no
  vision-route vectors re-pins, so caption-only graphs stay free to adopt.
- **`CONVERSION_FAILED`** — a bobine failure (a corrupt PDF, an
  unsupported file) is now a typed outcome about that file, with
  `fields={"path", "converter": "bobine"}`, instead of `INTERNAL` plus a
  crash log that read like an OKFgraph bug. A missing file is still
  `FILE_NOT_FOUND`, checked before conversion starts.
- **`EXTERNAL_UNAVAILABLE`** — a typed outage for all three external
  lanes. An unreachable embedding/rerank/vision host raises it (with the
  endpoint in `fields`) instead of a per-item error; the vision engine
  also latches broken, so a dead host costs one error rather than one
  caption per image.
- **`lanes()` gains an `image` row** (backend, model, endpoint, identity,
  precision, space, `pinned_space`), so `okf doctor` prints `image_lane`
  and `model-info` reports the image pins and space.

### Fixed
- **A vision-open failure no longer drops a document's images.** The
  caption fallback covered preparation only; the open/encode half
  propagated, so on a declared (GGUF) text lane `mode=omni` prepared
  happily and then dropped the concept's images (a warning on bundle
  import, silence on single-file import, a hard error on `okf ingest`).
  The fallback now covers both halves, recomputes the text hash for the
  caption row, and warns once per concept with the first reason. Outages
  still raise — a downed host must not become a hundred captions.
- `_vision_precision()` no longer probes `embroider.cuda_available()` on
  an external image lane (the host names its precision), and
  `runtime`/`external` helpers are shared through
  `okfgraph/components/_http.py` instead of being copied per lane.
- **One resize contract.** `prepare_vision_rgb` and its per-slot
  `target_size_fn` branch are gone; the in-process lane calls
  `embroider.prepare_image`, the same function the vision host uses,
  after a byte-for-byte equivalence check across both slots and seven
  image shapes (JPEG, alpha PNG, palette PNG, 1×1, very wide, very tall,
  EXIF-rotated). `VISION_CONTRACT` is unchanged, so no graph re-embeds.

### Docs
- README "Models in another process" covers all three external lanes and
  the vision host command; the README, architecture, converters and the
  three skills name `EXTERNAL_UNAVAILABLE` and `CONVERSION_FAILED`.
- This changelog is newest first again (the 0.11.0 block had drifted to
  the top).

## [0.13.1] — 2026-11-11

Setup and CLI fixes. No schema or vector change.

### Added
- **The agent skills ship in the wheel.** `skills/` moved to
  `okfgraph/skills/` (package data), and **`okf setup skills`** copies them
  to `.claude/skills/<name>/SKILL.md` (`--to DIR` for another harness,
  `--skill NAME` to pick). A rerun updates changed files only.
- **`okf ingest --kind pdf --pdf-path A B …`** takes several PDF/Office
  files in one process, so the embedding model loads once for the batch.
  A failed file is reported and the rest continue; the exit code and the
  `--json` envelope's `error` carry the first failure, `data.files` each
  file's result. bobine still opens its converter per file (a warm
  converter needs bobine 0.9).
- `okf --help` names where things live: the default database
  (`.okfgraph/okfgraph.db`) and bundle root, the `okfgraph.toml` lookup
  order, precedence, and how relative paths resolve.

### Fixed
- Global flags before the command (`okf --db-path kb.db init`) read the
  value as the command name. They now work before or after it.
- A database path whose folder didn't exist failed as `INTERNAL` with
  Ladybug's raw IO error (CLI, `okf-mcp`, `okf serve`). The commands that
  create a database (`okf init`, `import`, `ingest`, and `okf-mcp` /
  `okf serve` on first boot) now create its folders too, for relative and
  absolute paths alike.
- Help, MCP instructions and package metadata no longer say "Jina v5";
  the default engine has been EmbeddingGemma 2 since 0.12.

### Changed
- **Read commands no longer create a database.** Every `okf` command
  except `init`, `import` and `ingest` (`search`, `read`, `doctor`,
  `export`, `shell`, …) refuses a missing database with `FILE_NOT_FOUND`
  (exit 2) instead of creating an empty one, so a mistyped path leaves
  nothing behind. Run `okf init` first in a fresh directory.
- The `pdf` extra requires `bobine>=0.8.1` (same onnxruntime 1.31.1 pin
  as `cpu`/`gpu`). A missing bobine names `pip install "okfgraph[pdf]"`.
- README: a table of what each extra installs, why the ONNX Runtime isn't
  a core dependency, how bobine is loaded, and the path defaults; the
  core-dependency list no longer names `onnxruntime`.

## [0.13.0] — 2026-11-10

One ONNX story across embroider, bobine and okfgraph: okfgraph asks
embroider where the runtime is, which vector space a session landed in,
and who an external host is. Requires `embroider>=0.15,<0.16`.

### Added
- **Vector-space pin.** A graph now records the embroider `space` its
  vectors live in (`MetaText embedding_space`: model, revision,
  precision, dim, tuning, contract). Opening it with a session that
  landed elsewhere refuses with `SPACE_PIN_MISMATCH` and names the
  difference (e.g. `pinned precision=fp16, landed fp32`, with a CUDA hint
  for fp16 graphs). `max_length` is not compared — stored texts are
  chunked below it. Empty graphs re-pin; graphs a declared engine filled
  are never adopted. A session that can't name its space warns instead of
  refusing. `reembed` re-pins the space; `pin_info` reports
  `pinned.space`, `configured.space` and a `space` mismatch.
- **Identity probe for external lanes.** New settings `embed_identity` and
  `rerank_identity` (`auto` | `declared`, default `auto`). In `auto` the
  router first asks the host `GET /v1/models`; an embroider host names
  its model, family, dim, ceiling, precision and space, so `embed_family`
  / `rerank_family` become optional (given, they must agree), counts use
  the host's exact `/tokenize` count, and embeds send `task`. Any other
  server keeps the declared 0.12 contract; an unreachable host falls back
  to it when a family is declared and refuses otherwise.
- **`lanes()` (op, `/health`, `okf doctor`).** Per lane (embed, rerank):
  backend, model, endpoint, identity (`in-process` | `embroider` |
  `declared`), family, precision, and for embeds the session and pinned
  space. It never opens a session or reads the database; `doctor` adds
  `embed_lane` / `rerank_lane` info rows.

### Changed
- **Runtime discovery is embroider's.** `locate_ort_runtime()` returns
  embroider's `{dylib, source, version}` (`env`, `pip:<dist>` or `os`)
  without importing `onnxruntime`; okfgraph's own DLL search and GPU-DLL
  warm-up are gone. `resolve_ort_dylib()` is a deprecated shim.
- Crate sessions are wrapped in `embroider.Model`, which carries the
  `space`.
- A constructor refusal (pin, identity disagreement) releases the
  database handle.

## [0.12.1] — 2026-11-08

### Changed
- **Skill + docs surface alignment (post-release audit).** No behavior
  changes — the agent-facing story now matches the shipped 0.12.0:
  the `okfgraph-mcp` skill front matter names the default engine
  (EmbeddingGemma 2, was "Jina v5 semantic search") and counts the
  eleven-tool surface, with `update` / `supersede` / `delete` usage rows
  in the which-tool-when table; the `okfgraph-cli` skill lists the
  maintenance verbs (`reindex`, `model-info`, `retitle-thoughts
  [--topic] [--apply]`); architecture's MCP row (5 → 8 → 11) and the
  "CLI is a strict superset" paragraph count all eleven; the chunking
  doc's pointer note and the README source-tree comments drop the stale
  8-tool / 8-verb counts.

## [0.12.0] — 2026-11-08

### Added (0.12.0 — the embedder-loader seam)
- **`[embedding] backend = "external"`.** A second embedding lane that talks
  to any OpenAI-shaped `POST /embeddings` endpoint (llama.cpp `llama-server`,
  LM Studio, TEI, Ollama…): new settings `endpoint_url`, `api_key_env`,
  `embed_family` (the declared contract, e.g. `nomic-v1.5` — per-side
  prefixes, pooling, native dim and Matryoshka ladder live in a declared
  `EngineSpec`, never guessed), `embed_pooling`, `embed_prefixes`,
  `embed_max_tokens`, `embed_counter` (heuristic counts are flagged, once,
  per process). A graph keeps one model per vector space; the crate lane
  (`jinaai/jina-embeddings-v5-text-small-retrieval` via embroider/ONNX)
  stays the default.
- **Counting ladder for the external budget (W4).** `embed_counter`
  declares where token counts come from: `server-tokenize` (exact — the
  host's own `POST /tokenize`, which llama.cpp serves at the server root;
  probed once, degrading to the heuristic with one loud warning when
  absent), `gguf-meta` + `embed_counter_gguf` (a measured chars/token
  prior read from the model's GGUF header — pure Python, no `tokenizers`
  wheel: the header's vocabulary is greedily matched against a fixed
  English probe), `declared` + `embed_chars_per_token` (0.5..64), or
  `heuristic` (`max(8, len/4)`, logged once). A failed probe lands on
  `heuristic-fallback`, and `POST /ops/embed` reports the effective
  source in its `counter` field.
- **Interruptible re-embed: the serve job lane (0.12.0).** The re-embed
  used to ride one blocking HTTP request with a 6 h timeout — Silk could
  only abandon it by dropping the connection, and the op kept the graph
  lock while every other call queued. `POST /ops/reembed
  {"mode": "job"}` now answers a job id inline; `GET /jobs/<id>`
  reports status + per-batch progress (`concepts`/`chunks`, done/total);
  `POST /jobs/<id>/cancel` stops the op at its next batch boundary
  (`reembed(progress=, cancelled=)` hooks, batch-boundary only). Cancel
  never queues behind the op lock. A cancelled run returns
  `cancelled: true` (`resumable: true`) with partial counts — the
  vector indexes stay dropped exactly as after a crash, and a re-run
  converges the graph. A second concurrent reembed (job or sync)
  refuses `REEMBED_IN_PROGRESS` instead of silently queueing.
- **External rerank backends (W9) and the 0.12.0 hardening on top.**
  `rerank_backend='external'` scores the top hits over a standard rerank
  wire (`POST <endpoint>/v1/rerank`, llama.cpp `--rerank`,
  Jina/Cohere-compat) instead of the crate cross-encoder — no pins, no
  reimport; the first failure disables the lane for the session with one
  loud warning and search answers unranked (fail-down-once: the optional
  half never takes retrieval with it). The dialect probes once per
  session: the standard shape first, then the TEI shape (bare
  `[{index, score}]` over `{query, texts, truncate}` at the host root);
  rows accept `relevance_score` or `score` in either shape and the
  answering dialect latches for the session. `rerank_count` picks the
  short/long split-counting source: `heuristic` (len/4, one warning;
  default) or `server-tokenize` — exact counts from the rerank host's
  `/tokenize`, **gated**: texts far from the pair cap never pay a call
  and only the ambiguous middle band asks (~0.9 ms loopback per call on
  the live probe host; 8 of 30 typical candidates asked, so ~5% added to
  the rerank step); a host failure latches to `heuristic-fallback` with
  one warning. `[search]` rows: `rerank_endpoint_url`, `rerank_family`,
  `rerank_api_key_env`, `rerank_max_tokens`, `rerank_count`.
  `OKFClient` gains `job`/`jobs`/`cancel_job`/`reembed_job`. The
  blocking default is unchanged.
- **`okf reembed` / `POST /ops/reembed` (0.12).** Rebuild every vector under
  the configured embed engine, then re-pin (`dry_run` reports counts, dim
  and model without writing). Refuses dim migrations (`DIM_MISMATCH`) and
  multimodal graphs (`IMAGE_PIN_MISMATCH`). Boot with
  `OKFGRAPH_ALLOW_REPIN=1` to open a graph whose model pin disagrees with
  the configured model — that is the sanctioned path to a reembed; without
  it pins stay fail-closed.
- **`POST /ops/embed` (0.12).** Embed arbitrary texts with the graph's own
  pinned encoder (`{texts, task, dim}` → `{vectors, dim, model_id,
  renormalised, honours_dimensions, counter}`; per-call Matryoshka dims
  slice + renormalise client-side; caps 256 texts / 1 MiB).

### Changed
- **A graph's default home is `.okfgraph/` (0.12.0).** The built-in
  `db_path` is `.okfgraph/okfgraph.db` (was `okfgraph.db`) and the default
  bundle root is `.okfgraph/bundle` (CLI was `.`); both are created on
  first use. The bundle default follows the db's layout, on every surface:
  any db inside a `.okfgraph` folder (the default, or an explicit
  `<root>/.okfgraph/okfgraph.db` as Silk passes it) gets that folder's
  `bundle/`; any other db keeps the old rule (CLI `.`, `okf serve` /
  `okf-mcp` the db's parent), and an explicit `--bundle-root` always wins.
  `okf produce` without `--output-dir` writes into the graph's bundle root.
  **Backward compatible, nothing moves:** a CWD with `./okfgraph.db` and
  no `./.okfgraph/` keeps that db (bundle root `.`) and logs one warning
  naming the new default; a `.okfgraph/` whose db already exists without
  `bundle/` keeps its old bundle tree (one warning), so a bundle import
  never reads existing files as deleted. Configs that pin a `db_path`
  outside a `.okfgraph` folder (`okfgraph.toml`, `OKFGRAPH_DB_PATH`,
  `--db-path`) are unaffected.
- **EmbeddingGemma 2 is the default embedding engine (0.12.0).**
  `[embedding] model_id` now defaults to `google/embeddinggemma-2`
  (registry entry added in embroider 0.13.0 — mean pooling, 8K context,
  Matryoshka ladder 128/256/512/768, Gemma search prompts applied inside
  the crate): native 768 with the 512 built-in default on-ladder, and
  Apache-2.0 where jina-v5-small is CC BY-NC (the model table in the
  README keeps the licences front and centre). The crate floor rises to
  `embroider>=0.13,<0.14`, and again to `embroider>=0.14,<0.15` after the
  crate release round (0.13.1 — the CUDA loader self-service — was
  folded into 0.14.0 and never reached PyPI; 0.14 adds the general
  `Tokenizer` handle (the `JinaTokenizer` consumers keep, renamed with a
  deprecation alias) and the GemmaVision vision slot whose image vectors
  share the gemma-2 text space, while bobine 0.8.0 rides the same
  0.14.1 requirement). Fresh installs therefore get the cuDNN loader
  fix; the resolver-safe surface used by okfgraph is unchanged.
  **Nothing moves for existing graphs**: one
  model per graph is a create-time pin and switching ids is a measured
  reimport (`okf reembed`) — jina-v5-small stays registered as the
  0.11-era default.
- **Tokenizer + GemmaVision adoption (embroider 0.14).** The two
  tokenizer factories move to `embroider.Tokenizer` (the general handle;
  `JinaTokenizer` resolves via a deprecation alias). Image-content
  search gains the gemma-2 vision slot: with `image_model_id=None` the
  vision model is now the registry vision pairing of the graph's text
  model (`default_image_model_id`) — gemma-2 graphs select
  `google/embeddinggemma-2-vision` (`GemmaVision`, Apache-2.0, image
  vectors sharing the gemma-2 text space), text-nano graphs keep the
  jina omni slot (`JinaV5Vision`); texts without a pairing entry fall
  back to the legacy default and compat refuses (caption fallback
  named). The host-side resize follows the slot (`gemma_vision_target_size`);
  `enforce_vision_compat` needs no edit — partners ride
  `available_models()`, as always. New tests: pairing default, loader
  class, gemma compat pass (`test_vision` → 15).
- **ladybug 0.21.2 → 0.22.1.** Storage version 47 → 49: the first open
  under 0.22 upgrades a graph in place, and 0.21.2 can no longer read it
  afterwards — back up graphs and upgrade every `okf`/`okf-mcp` on the
  same file together (README "Upgrading ladybug"). Verified on copies of
  three real graphs (479 / 7.6k / 31k chunks): open, counts, indexes,
  vector + FTS + PPR search, write + checkpoint.
- The unbounded-`QUERY_FTS_INDEX` crash (0.21.2, exit 139 on the 31k-chunk
  copy) is gone in 0.22.1; okfgraph keeps passing `top := k` regardless.
- Known, not new: an intermittent access violation in
  `CREATE_VECTOR_INDEX` during router open, pytest-process only (a
  standalone 150-round loop never crashes). Crash rate over the
  `test_bibtex`..`test_detach` prefix: 0.21.2 2/3 runs, 0.22.1 1/4 runs
  (full + prefix). The "Step 6" crash class was not fully retired by 0.21.2.
- Floor-pinned `embroider>=0.12,<0.13` (registry surface, revision pins,
  `Reranker`, q8 tier); the missing-embroider hint names it.
- **Search rows carry a stable owner key (WS5.3).** Every row from
  `search` now has the owning concept under `id` in every target and rank.
  Chunk rows and `chunks:expand` rows also carry `concept_id`, and chunk rows
  keep `chunk_id`. **Image rows change meaning:** `id` was the asset id and
  is now the owning concept (`concept_id`, lowest id when shared); the asset
  id moved to `asset_id`. Consumers that read an image's `id` to fetch it
  must read `asset_id` instead. Other keys are unchanged.

### Fixed
- **First open after a ladybug upgrade.** ladybug loads an existing
  graph's `vector`/`fts` extensions at open, from a per-version cache —
  before okfgraph's own `INSTALL` runs — so the open failed with "Failed
  to load library … libvector.lbug_extension". The router now installs
  both through an in-memory database and retries once; if the extension
  repository is unreachable it raises `SEARCH_UNAVAILABLE` with a remedy.
- **Stale `<db>.lock` is removed on close.** fasteners leaves the lock file
  after every write; `OKFRouter.close()` now unlinks it when no other
  process holds the lock. A live writer's file is left alone, and doctor's
  `stale_lock` info still reports a leftover from a crash.
- **Path links resolve from the source file (R29-A/B/C/D).** `](path.md)`
  links were read from the bundle root, so `architecture/x` linking
  `s13.md` pointed at `s13` and broke. They now resolve relative to the
  source file, with the old root-relative reading as a fallback for bundles
  that relied on it. Links that leave the bundle are broken, never guessed.
  Also: `%20` is decoded; `<angle>` targets and `"titles"` parse; code
  spans and fenced blocks are never read as links; `.txt` and `.markdown`
  targets count. Broken-link rows record the resolved target.
  **Existing graphs** are fixed on each concept's next import; for a whole
  graph run `okf import --all --force`.

### Known (recorded, not fixed)
- **CPU encode costs on long documents (Q8).** Very long single rows pay
  quadratic attention once past ~2–4K tokens — the token-bucket loop never
  splits a text, and each new padded row width re-plans the ONNX graph.
  Chunk rows are capped (512 tokens) and unaffected; concept rows of
  multi-K-token docs dominate wall time. `[embedding] max_length` exists
  as an opt-in clamp (raising it re-computes vectors); the cut stays off
  by default. Chunk-layer per-call overhead (~6.5 s per concept even on
  CUDA) is the next perf target. Fix candidates on file.
- **GPU wheel `device=auto` hangs on Windows** during the CUDA auto-probe
  (py-spy: `_open_session`). Pin `--device cuda` (or `cpu`) explicitly;
  explicit requests open fine — the whole 0.11.0 acceptance lane ran on
  CUDA/fp16 this way.
- **Thought titles are unique per topic (R31-A, R31-B).** Every thought
  used to be titled `Thought: <topic>`, so `[[wikilinks]]` could not reach
  one. `ingest(kind="thoughts")` now accepts `title` and `description`. With
  no title, the title is the first sentence (at most 72 characters, cut at a
  word). A clash gets ` (2)`, ` (3)`. An explicit title that clashes in its
  topic is refused with `BAD_VALUE`, naming the existing id. The CLI prints
  the minted id as the last line. Existing `Thought: <topic>` titles are
  unchanged until **`okf retitle-thoughts [--topic T] [--apply]`** (CLI-only,
  dry run by default) gives each the title a new thought would get, keeping
  its id, tags, description and `created`. Doctor's `duplicate_title`
  warning now says that `[[title]]` links resolve to neither concept.
- **`--rank ppr` surfaces matching thoughts (R31-C1).** A thought has no
  links, so PPR treated it as dangling and spread its mass over every seed:
  the strongest lexical match fell below the linked notes it outscored. An
  unlinked node now keeps its own mass, so an isolated seed scores its seed
  weight. Rankings over fully linked graphs are unchanged.
- **Filtered searches fill `limit` (WS5.4).** `concept_type` / `tags` /
  `parent_id` filter after the index top-`k`, so selective filters whose
  matches ranked low returned fewer hits, or none. Filtered concept and
  chunk searches now fetch `max(limit * 10, 50)` per index and, if still
  short with a full window, deepen once to `4 × k` (capped at 1000).
- **Directory change detection covers direct children (R29-G).** A
  directory's hash used to cover its whole subtree, so one nested edit
  queued every ancestor (22 to 38 of 49 files). It now covers the files
  directly in each folder: a nested edit queues only its own folder.
  **One-time cost:** every stored directory hash changes meaning, so the
  first import after upgrading re-embeds each bundle once.
- **Honest delta counts.** The directory pass logs `N changed dir(s) —
  Q file(s) queued, A actually changed`, and `okf import --all --json`
  returns the same numbers under `delta`.
- **Vanished sources are named (R29-G').** An import without
  `--prune-missing` that finds a recorded source file gone warns once,
  listing up to five, and drops nothing.

## [0.11.0] — 2026-11-03

The findings-store release: OKFgraph safe to update continuously from
producers and agents (Silk). Schema **v8 → v10** in two migrating steps
(typed links · link diagnostics · producer cursors, then graph-kept
concept times for recency; both run on first open). The single-writer
rule holds: every new write path writes a bundle file and imports it.
Design record: `docs/architecture.md` "Summary of Changes (v6.7 →
v6.8)" and its Design Decisions table.

### Added
- **`okf serve` (O4).** One process owns the database and serves MCP over
  streamable HTTP (`/mcp`) plus the ops as JSON (`POST /ops/<op>`,
  `GET /health`), on TCP or a Unix socket. **`OKFClient(url)`** mirrors the
  router's ops and raises the same `OKFError`s; **`okf-mcp --connect URL`**
  is a stdio proxy for existing `.mcp.json` setups; the CLI uses a running
  owner automatically (`<db>.serve.json` + `/health`; opt out with
  `OKFGRAPH_NO_SERVER=1`).
- **Offline extensions (O5).** `[database] extension_dir` loads
  `libvector`/`libfts` by path and never downloads; `okf setup extensions
  [--from DIR] [--to DIR] [--no-download]` fills and verifies it.
- **Typed relations (O6).** Frontmatter `relations: {kind: [targets]}`
  creates `LINKS_TO {kind}` edges (targets by id, path or wiki name); body
  links are `kind: mention`. `traverse(link_kinds=...)`, `search(rank="hub"
  | "ppr", link_kinds=...)`; export round-trips `relations:`.
- **Search filters (O7).** `where={extra_key: value}`, `since`/`until`
  (on `timestamp`), `exclude_tags`; `[search] exclude_tags` default
  (e.g. `["superseded"]`), overridden per call (`[]` = everything). CLI
  `--where K=V --since --until --exclude-tags`; MCP `search` parameters.
- **Neighbourhood search and paging.** `search(near_id=ID, hops=1..3)`
  (default 2; CLI `--near ID --hops N`) keeps results within that many
  links of a concept, either direction, itself included. The
  neighbourhood is scored exactly against stored embeddings, so a small
  one is never starved by the index window. `offset=N` (CLI `--offset`)
  skips results. Concepts (every `rank`) and plain chunks.
- **Exact pages.** Every search ranks at least `PAGE_WINDOW` (25) rows
  and RRF ties break by id, so pages within the first 25 results are
  exact slices of one ranking, in any process. The index window grows
  accordingly (unfiltered 30 → 75 hits per index at `limit=10`,
  filtered 100 → 250), and `rank="hub"` reranks that 25-row pool, so a
  well-linked concept from ranks 11–25 can now reach the top 10.
- **Every concept has a date.** The graph keeps `created_at` (first
  import; kept across re-imports), `updated_at` (the last import that
  changed body or frontmatter, by content hash, not file mtime) and
  `effective_at`: the authored date when the frontmatter has one
  (`timestamp`, else `updated` / `date` / `created`, the Obsidian
  conventions), otherwise `updated_at`. `read` shows them; export never
  writes them. Thoughts are dated by when they were first written.
- **Recency boost.** `search(recency=DAYS)` (CLI `--recency 30`) blends
  how recent each result is into its order:
  `(1 - w) * relevance + w * 0.5 ** (age / DAYS)`, age from
  `effective_at`, `w = recency_weight` (default 0.3). Off by default.
  Concepts (every `rank`) and plain chunks; rows carry `recency_score`.
- **Cross-encoder rerank (opt-in).** `search(target="chunks", rerank=True)`
  (CLI `--rerank`; also after `hub_rerank`) and `search(rank="cross")` for
  concepts let a cross-encoder reread the top hits against the query and
  reorder them. Off by default: nothing changes, and no model loads,
  unless a search asks. Only the filtered top `rerank_top_n` (default 30)
  are rescored; they gain `cross_score` (the model's raw logit, not a
  probability, never mixed into the other scores). The scored text is
  always whole: chunks are re-read past the 500-char display cut, concepts
  are scored on their body, long texts in windows (best window wins).
  Settings under `[search]`: `rerank_model_id` (default
  `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, multilingual;
  `cross-encoder/ms-marco-MiniLM-L-6-v2` is smaller and English-only),
  `rerank_device`, `rerank_precision` (`auto` = fp32, or `q8`),
  `rerank_top_n`, `rerank_window` / `rerank_stride`. No reimport, no pins:
  the reranker writes no vectors. Not combined with `recency`. One model
  load per process, so `okf shell` / `okf serve` keep it warm.
- **Vector search breadth.** `search(efs=N)` (CLI `--efs N`, MCP `efs`),
  16–1000, widens the vector index search for that call: slower, finds
  near misses the default skips. `[search] efs` sets a default; unset,
  ladybug's own applies. Concepts (not `rank="ppr"`, which uses no vector
  index) and plain / `hub_rerank` chunks; refused with `near_id`, whose
  neighbourhood is scored exactly anyway.
- **Near-duplicate collapse (opt-in).** `search(target="chunks",
  dedupe=True)` (CLI `--dedupe`, MCP `dedupe`; plain and `hub_rerank`
  chunks) drops a passage that repeats a higher-ranked hit, such as a
  section copied from a plan into its successor: stored embeddings at
  cosine >= 0.97, so no model call. The kept hit lists the dropped chunk
  ids in `collapsed`. Runs last, after any rerank; off by default.
- **Search eval harness.** `scripts/eval_search.py LABELS --db DB` runs a
  JSONL label set (graded concept ids per query, `target`, `lang`,
  `split`) against configs such as `rrf,hub,cross,cross:mmarco@q8,
  rrf+dedupe` and reports nDCG/MRR/recall@k, wins/losses per query
  against the first config, p50/p95 latency, the share of texts scored
  in windows, and nDCG per target/language slice (`--md`, `--json`).
  `--copy` works on a copy of the graph; `--offline` uses cached weights
  only. `noul[:decider2b|laya|laya-ml]` configs try an embroider
  typed-decision classifier as the reranker (one yes/no question per
  passage, scored by P(true)). `scripts/eval_labels_okfgraph.jsonl` is a 28-query starter set
  for this repo's own notes. No thresholds or defaults change.
- **Index policy and batch import (O8).** `rebuild="auto"|"defer"|"force"`
  on `import_bundle`, `import_file`, `import_files`, `ingest`;
  **`import_files(paths)`** imports a list with one index step (CLI
  `import FILE FILE ...`).
- **Typed, idempotent ingest (O9).** `type`, `extra`, `materialize` for
  `kind="md"|"thoughts"`; an explicit `concept_id` upserts;
  `materialize=True` writes `<concept_id>.md` into the bundle and imports
  that file. MCP `ingest` takes the same parameters.
- **Thoughts link to what they are about.** `ingest(kind="thoughts",
  related=[ids])` (CLI `--related ID`, repeatable; MCP `related`) writes
  typed `related` links (O6) to those concepts, by id, path or title, so
  `traverse` walks from a thought and `rank="hub"|"ppr"` see it. Targets
  that resolve to nothing come back as `unresolved_related` and link
  automatically once they exist. The ingest skill now tells agents to
  write `[[Title]]` links in thought text and pass `related`.
- **Thoughts into a folder.** `ingest(kind="thoughts", folder="decisions/perf",
  title="Cache per file")` (CLI `--folder DIR`, MCP `folder`) writes
  `decisions/perf/cache-per-file.md` into the bundle and imports it, in
  the same call: `concept_id` + `materialize=True` without naming the
  file. Untitled thoughts get a timestamp name; `@alias/dir` targets
  another root; `..`, absolute paths, `concept_id` beside it and
  `materialize=False` are refused.
- **Producer plugins with a cursor (O10).** Entry-point group
  `okfgraph.producers`; `produce(..., cursor=)` returns
  `ProducedBundle(cursor, written)`; **`sync(producer, source)`** (CLI
  `produce --sync`) imports exactly the written files and stores the cursor
  after the import succeeds. The SQLite producer's cursor is the source
  file's hash.
- **Write ops (O11).** `update(concept_id, title=, description=, type=,
  tags=|add_tags=|remove_tags=, extra=, relations=)` and
  `supersede(old, new)` edit the bundle file, then import it;
  `delete(remove_file=True)` moves the file to `.okf-trash/<ts>/` and
  soft-deletes; `recover_deleted` moves it back. MCP gains `update`,
  `supersede`, `delete` (11 tools). CLI `okf update`, `okf supersede`,
  `delete --remove-file`.
- `[import] identity = "frontmatter"` (O3) — see Changed.

### Changed
- **bobine floor 0.6 → 0.7; stacks ride 0.7.5.** The PDF/Office converter
  lane now pairs with the 0.7.x era (TexTeller fp32 default, fp16 decode
  fix); okfgraph's API floor stays `bobine.model_status()` (0.6+).
  Lock refreshed; the published-stack tables follow the lock.
- **`traverse(a, target=b)` is one breadth-first query.** `find_path`
  uses Ladybug's `SHORTEST` path match instead of re-running the match
  once per length (up to 10 queries, each listing every path). Same
  edges, same 1–10 cap, same result shape. An unknown `start_id` or
  `target` now raises `UNKNOWN_CONCEPT` instead of returning `[]`, so
  `[]` means "no path".
- **Doctor reports the search indexes.** One `search_index` info line
  per index (table, type, properties; metric and dimension for vector
  indexes) and a `missing_index` warning, with no score deduction, for an
  expected index that is absent. Remedy: `okf reindex`.
- **Re-import keeps incoming links (O1).** Links into a re-imported
  concept from unchanged files are restored in the same transaction;
  purging a concept turns links into it into `BrokenLink` rows (kind kept)
  instead of dropping them; every import repairs earlier misses it now
  satisfies (`repair_links` by hand is rarely needed).
- **Path links read source-relative first (O1).** `[t](t.md)` in
  `findings/a.md` means `findings/t`; the pre-0.11 root-relative reading is
  the fallback, so existing bundles keep resolving. A miss records the
  source-relative target and the link as written (`BrokenLink.raw`).
- **Per-file change detection (O2).** Inside a changed directory only new
  or changed files (or files whose concept is missing) re-import;
  `import_file` and `ingest(kind="md")` on a bundle file record its hash.
  **Behaviour change:** `import_bundle` returns only the re-imported ids.
- **Frontmatter identity, opt-in (O3).** With `identity = "frontmatter"` a
  file's `id:` is its concept id and `source_path` records the file; moving
  it keeps the concept and its links; two files with one id → the second is
  refused (`import_bundle` returns `duplicates` and `moved`; lint
  `duplicate_id`).
- **Index step (O8).** Measured on Ladybug 0.21.2: vector and FTS indexes
  are maintained in place, so writes only create missing indexes; `okf
  reindex` now really drops and recreates them (it silently did nothing
  before).
- **Ambiguous wikilinks (O12)** are `BrokenLink {reason: ambiguous,
  candidates}`; doctor reports `ambiguous_link`, lint names the candidates.
- `doctor`: missing search extensions are an error (`search_unavailable`,
  −20), no longer a log line.
- `list_broken_links()` rows gain `kind`, `reason`, `candidates`, `raw`, `id`.
- MCP `delete` is exposed (soft, recoverable, destructive-annotated);
  hard purge stays CLI/Python.

### Fixed
- `okf serve` on Windows: asyncio has no Unix-socket server there, so a
  `unix://` listen falls back to TCP loopback on a free port (logged).
  `<db>.serve.json` now records the port actually bound (also for an
  explicit `HOST:0`).
- Server discovery on Windows: the liveness check no longer calls
  `os.kill(pid, 0)`, which there sends `CTRL_C_EVENT` instead of probing;
  it queries the process exit code.
- Import report: `moved` lists bundle paths with forward slashes on
  Windows (was `evidence\x.md`).
- `since` / `until` matched only concepts with a frontmatter `timestamp:`
  (few have one); they now read `effective_at`, so every concept is in
  range of a time filter.
- A YAML date in frontmatter (`date: 2024-01-02`) failed the import
  (not JSON-serializable); it is stored as an ISO string.

### Migration
- v8 → v9 on open: `LINKS_TO.kind` (existing edges become `mention`),
  `BrokenLink.kind/reason/candidates/raw`, new `ProducerCursor` table.
  Probe-before-ALTER, so an interrupted migration finishes on the next open.
- v9 → v10 on open: `Concept.created_at/updated_at/effective_at/content_sig`.
  Existing concepts get the migration time as created/updated (nothing
  older is known) and `effective_at` from their authored date if any.
  `rank="ppr"` now also returns a slice of a 25-row pool, like the others.

## [0.10.2] — 2026-10-07

Supersedes the untagged 0.10.1 line: graph-reunification follow-ups
(field report 2026-10-07 — positional import flattened 8 thoughts to
bare-stem IDs; relative `--bundle-path` crashed in delta; dot-dir lint
endorsed an unscanned tree) plus BibTeX ingest, released as one version.
Forward behavior + diagnostics + one new ingest kind — no schema change,
no migration, no embedding/doctor-score or MCP changes.

### Added
- **BibTeX ingest (`ingest --kind bib --bib-path refs.bib`).** One
  `reference` concept per `@entry` under stable `refs/<key>` IDs
  (idempotent re-imports; slug collisions disambiguated, never silently
  overwritten). Stdlib-only parser: nested braces, quotes, `#` concat,
  `@string` macros, `%` comments; malformed entries reported per-entry
  (`skipped_entries`) without aborting the run. Titles unwrapped,
  `Author (Year). Venue` descriptions, DOI/URL links, abstracts.
- `doctor` reports a leftover `<db>.lock` with no live holder as
  info-only `stale_lock` (never auto-deleted — check processes first).
- Documented `deleted-purge --older-than 0` as the immediate-purge path,
  and the `okfgraph.toml` `db_path` pin + `OKFGRAPH_DB_PATH` precedence
  that keeps a held-open default from silently forking a second database.

### Fixed
- **Positional import hierarchy (A1/A2).** `import FILES --bundle-path DIR`
  now takes DIR as an explicit identity root (not a scan): IDs are minted
  relative to it, and every file must live under it (rejected up front,
  before any import). Without it, configured-root lookup is kept but the
  bare-stem fallback warns (`hierarchy-dropped`, naming the source path
  and the minted ID) instead of misplacing silently. **Behavior fix:**
  rooted multi-file lists now mint `thoughts/<topic>/<stem>` where 0.10.0
  minted bare stems. Python return shapes unchanged.
- **Bundle-path crash (B1).** `--bundle-path` is resolved once at the
  boundary, so relative paths (the incident's `merge-tmp`) and absolute
  trees outside the configured root (the `/tmp` variant) import with
  correct hierarchical IDs instead of `ValueError`. Pinned trees import
  isolated — every file imports, nothing tombstones, and nothing is
  written to the shared DirHash/FileHash ledger — so repeated imports stay
  stable without colliding with the owned tree's baseline. Genuinely
  invalid inputs raise typed `BAD_VALUE`, never a raw traceback.
- **Lint skip diagnostics (B2).** `lint` (and the `import --all` zero-file
  path) reports `skipped <n> file(s) in hidden/tool dirs`; a fully-filtered
  non-empty walk no longer claims `lint-clean (safe to import)`.

## [0.10.0] — 2026-10-06

Surface unification. **Breaking release**: every operation exists once
across CLI / MCP / Python — one vocabulary, one rendering, one error
contract. Renames are atomic; legacy spellings are gone, not deprecated.

### Added
- **Typed errors + result envelope (§4).** `okfgraph.errors`:
  `OKFError(code, message, fields?, remedy?)` with a closed code set;
  the subclass encodes the class (usage `exit 2`, state/outcome `exit 1`;
  diff/doctor/lint outcomes are domain results). Adapters: CLI prints
  `[ERROR] code: message [remedy]` on stderr and exits by code; failure
  exit codes all non-zero (0.9's silent-error paths are gone). Every
  CLI/MCP success response is an envelope
  `{ok, op, data, warnings, error}`; MCP failures raise so the result
  carries `isError: true` with the error envelope as text, and untyped
  exceptions arrive wrapped as `INTERNAL` — no bare tracebacks anywhere.
- **Global `--json`** on every CLI command (D5): human render by default,
  envelope on stdout with `--json` (outcome reports ride in `data`,
  never inside `error`); `[ERROR]` lines stay on stderr (D6).
- **Image ops on all three surfaces (Q5→B).** MCP tools `list_images`
  and `get_image` (surface 5 → 8); CLI verbs `okf images CONCEPT_ID` and
  `okf image ASSET_ID [--output-path F]`; ops `list_images(concept_id)` /
  `get_image(asset_id)` (`UNKNOWN_CONCEPT` / `UNKNOWN_ASSET` typed).
- **23 canonical ops on the `OKFRouter` facade** (`ops/query.py`,
  `ops/ingest.py`, `ops/export.py`, `ops/admin.py`): query ops
  (`search`, `read`, `traverse`), ingest (`ingest(kind,…)`), export
  (`export_bundle`, `export_concept`), admin (`init`, `model_info`,
  `import_bundle`, `import_file`, `doctor`, `diff`, `lint`, `produce`,
  `reindex`, `list_deleted`/`recover_deleted`/`purge_deleted`, `detach`,
  `list_broken_links`/`repair_links`, `list_images`/`get_image`);
  static ops for router-free paths (model_info/lint/produce). The
  interactive shell now parses every line through the same
  `build_parser()` subcommands (`search chunks:<q> hub` shorthand kept).
- `okfgraph.toml` is the canonical settings table (§3.1): per-key
  precedence CLI > env > TOML > defaults with a presence-based merge;
  generated CLI flags + env names; `[database] db_path` etc.; invalid
  values/scopes are refused (`CONFIG_INVALID`).
- **Converter cache aggregation.** `converters.converter_status()`
  wraps `bobine.model_status()` (bobine ≥ 0.6.0) in the `model_info`
  report shape — never raises (missing/old bobine come back as data).
  Surfaced as `okf model-info --converters` and the informational
  `converter_cache` doctor entry.
- **Hub-cache hygiene.** `EmbeddingEngine.cache_hygiene()` flags
  legacy snapshot-only repos (files under `snapshots/` but no
  `refs/<rev>` resolving to a populated snapshot — the offline lookup can
  never reach them) as dead weight. An empty `blobs/` alone is *not*
  legacy: Windows `huggingface_hub` without symlink rights leaves it
  empty, and that cache is still reused. Read-only walk, report-only doctor entry
  (`cache_hygiene`) naming repos, reclaimable bytes, and the remedy.
  Both cache sections accept the configured `cache_dir` (threaded
  through `doctor` → `diagnose`) and never affect score or `--strict`.

### Changed
- **Ingest (§3.5):** one `ingest(kind, …)` dispatcher on `IngestManager`
  and the router (`ingest_md`/`ingest_pdf`/`ingest_thoughts` deleted);
  `auto_import` defaults **true** (X4) with CLI `--no-auto-import` for
  convert-only; per-kind refusal typed as `MISSING_PARAM`, missing file
  as `FILE_NOT_FOUND` (exit 2, was warning-with-success).
- **Search refusals (X3):** a chosen path ignores a param →
  `BAD_VALUE` naming it (images refuses all extras; rank on chunks
  refused; documented precedence `hub_rerank` > `expand` > plain).
  `read`: unknown ids refused (`UNKNOWN_CONCEPT`) instead of silent
  empties; traversal walks the same (`node_exists` check); empty
  `traverse` start lists the root.
- **CLI flags (§3.6/§3.7):** `--db` → `--db-path`; `--bundle` →
  `--bundle-root` (single value) or `--bundle-path` (one-call pin);
  `--primary` collapsed into `--bundle-root`; extra roots via the
  global `--root ALIAS=PATH` (per call) or TOML `[[roots]]` (persisted);
  `--dim` → `--embedding-dim`; `--model`
  → `--model-id`; `--image-model` → `--image-model-id`; ingest
  `--md-file/--pdf-file/--output` → `--md-path/--pdf-path/--output-dir`;
  `--purge` → `--prune-missing` (also on `import`); export/produce
  `--output` → `--output-dir`, `--type` → `--concept-type`,
  `--parent` → `--directory-id`; `no_chunking` → `enable_chunking`
  (`--no-chunking` flips); `import_from_okf` → `import_file`;
  `export_to_okf` → `export_concept`; `diagnose` → `doctor(stale_days,…)`
  and `doctor_fix` → `doctor(fix=True)`; `diff_db_dir`/`diff_dirs` →
  `diff(old?, new?)`; component `import_bundle(purge_deleted=…)` →
  `prune_missing`; `PurgeManager._recover_concept` → public
  `recover_deleted`. **`okfgraph/tools.py` deleted** (the duplicate
  tool list) and `okfgraph/config.py` deleted (absorbed by
  `okfgraph/settings.py` — config spellings raise a pointed error, X6).
- **Exit codes (§4):** CLI exits `0` ok, `1` state/outcome (diff
  different 0.9's exit 2 → 1, doctor `--strict`=1, lint errors),
  `2` usage (refusals that 0.9 reported as 0-nowarn), `130` interrupt.
- **Contract hardening (review pass):**
  - Outcome errors carry their result on `err.data` (lint report, diff
    report, doctor `{report, fixed}`); envelopes put it in `data`
    automatically. The error class always follows the code, whichever
    subclass is constructed; errors pickle.
  - New state code `DETACH_REFUSED`; remaining untyped `ValueError`s
    on caller paths (`_require_root`, converter `routing_mode`, produce,
    drift diff without a root, router construction) are typed instead of
    surfacing as `INTERNAL`.
  - More refusals (X3): search `context_hops` without `expand`,
    `max_chunks_per_doc` off the plain chunk path, `hub_weight` without
    `rank='hub'`/`hub_rerank`, bad `limit`/`target`/`rank`; traverse
    params the chosen mode ignores (incl. `max_path_length` on a walk);
    ingest params belonging to another kind; `read max_tokens < 1`.
  - `read(include="chunks")` returns plain dicts (no embeddings) —
    `--json`/MCP no longer emit model reprs.
  - MCP: `db_path` may come from `OKFGRAPH_DB_PATH` or TOML (was an
    argparse-required flag); a missing/invalid config exits 2 with
    `[ERROR] CONFIG_INVALID`. `ingest` `mode`/`batch_size` follow
    `[import]` settings, as do CLI `import`/`ingest`.
  - CLI: every command takes `--json`; results print to stdout (`-q`
    silences logs only); `import F...` refuses missing files up front
    (`FILE_NOT_FOUND`) instead of skipping them; `export` requires
    exactly one of `--all`/`--concept-id`; `search --max-chunks-per-doc`
    added; the shell's `ingest` auto-imports like the CLI.

### Removed
- `okfgraph/config.py`, `okfgraph/tools.py`, the legacy tool list, all
  facade `*args/**kwargs` proxies; 0.9's per-surface flag spellings
  (`--db`, `--bundle`, `--dim`, `--model`, `--md-file`, `--pdf-file`,
  `--purge`, `no_chunking`, …). No aliases: old spellings raise — CLI
  parsers run with `allow_abbrev=False`, so prefix shortcuts like
  `okf export --output` (argparse prefix matching) refuse too.

### Fixed (field report)
- **`okf model-info` crashed with `ModuleNotFoundError: huggingface_hub`.
  Now `embroider.cache_info` (embroider ≥ 0.3.2, new pin floor) answers
  the cache offline: it inspects the repo the engine would really open
  (the FP16 mirror on CUDA), returning `repo`, `files`, `precision`,
  `cached`, `snapshot_path`, `disk_usage_bytes`. An embroider below
  0.3.2 raises typed `EMBROIDER_TOO_OLD` with an upgrade remedy.
- **Chunk search segfault (exit 139).** ladybug 0.21.2 crashes
  deterministically in multi-threaded scoring of an unbounded
  `QUERY_FTS_INDEX` whose terms match many rows (a 28k-chunk graph, a
  common word like "index"). Both FTS stages (chunks, concepts) now pass
  `top := limit * 3`, the depth RRF consumes anyway; any explicit `top`
  avoids the crash.
- **Windows render crash (cp1252).** `print()` on a Windows console
  dies with `UnicodeEncodeError` when graph content carries `←`, `≤`,
  arrows or emoji — typed `INTERNAL`, exit 1 (stress harness caught it:
  2 of 90 search cases). The CLI now reconfigures stdout/stderr to
  UTF-8 (`errors="replace"`) at boot, like every modern CLI.
- **md ingest never rewrites the source file.** Lint runs report-only
  (`lint_issues` gains `fixable_count`; `fixed_count` stays 0), matching
  bulk import; the old in-place auto-fix could touch any file passed as
  `md_path` (e.g. a `.bib`). Converter output (pdf kind) is still fixed.
- **md ingest `image_count`** reported `len()` of the 7-key stats dict
  (always 7); now counts linked images. Relative image paths resolve
  against the source file's folder instead of the CWD.
- **ONNX Runtime hint:** an installed-but-unimportable runtime (partial
  uninstall, locked DLL) was reported as "no ONNX Runtime installed";
  now typed `NO_ORT_RUNTIME` naming the installed distribution and the
  import error (also in `doctor`'s `ort_runtime` info; `ort_info()`
  gains `import_error`).
- **Database held by another process** (an `okf-mcp` server, a parallel
  `okf`) raised a raw ladybug `RuntimeError` (`INTERNAL`); now the new
  state code `DB_LOCKED` with a remedy.
- **`model_info` precision on a CPU-only runtime.** `device="auto"`/
  `"cuda"` without a usable CUDA provider now inspects the fp32 repo the
  engine actually falls back to (was the fp16 mirror → false "not
  cached"). Returned paths are `os.path.normpath`-ed (no mixed `/`/`\`
  on Windows); the `EMBROIDER_TOO_OLD` remedy names the real pin
  (`embroider>=0.3.2,<0.4`), as does the router's missing-embroider
  error (still said `>=0.2,<0.3`).

### Added (field-report decisions)
- **`delete(concept_id)` op (D2-a; surface 23 → 24 ops).** Soft-deletes a
  concept — recoverable 24 h (`deleted-recover`/`deleted-purge` manage the
  window). Refuses with `BAD_VALUE` (remedy included) while a source file
  backing the concept still exists: delete or move the file, then
  `import --all --prune-missing`; rootless content (thoughts) deletes
  freely. CLI `okf delete ID`. An unknown id is `UNKNOWN_CONCEPT`
  (exit 1), like `read`/`traverse`/`deleted-recover`. **Not on MCP**
  (destructive; agents get `ingest` only).
- **`--json` quiets the log stream (D3).** With `--json` the console log
  level defaults to WARNING (verbose/quiet still win), so harnesses that
  merge stderr into stdout keep parsing the stdout envelope. Only the
  console is quieted: `--log-file` keeps INFO.
- **Crash reports.** An unexpected failure (`INTERNAL`) now writes its
  full traceback, with argv, versions and platform, to
  `%LOCALAPPDATA%\okfgraph\crash\` (else `$XDG_STATE_HOME`/`~/.local/state`;
  `OKF_CRASH_DIR` overrides; newest 20 kept). The final `[ERROR]` line
  names the file, so it survives `2>&1 | tail -n 1`; `--json` carries it
  in `error.fields.crash_report`. Start-up failures (a broken install, a
  native DLL, a half-edited editable checkout) are covered too: the `okf`
  script now enters through `okfgraph._entry`, which guards the package
  import, and `okfgraph/__init__.py` exports lazily (PEP 562) so the guard
  loads without the router. Reinstall to regenerate the `okf` launcher.
- **CPU-or-GPU guidance.** The README install section opens with a
  "CPU or GPU?" table (when to pick `[gpu]`/`[cpu]`, what `--device
  auto` lands on, the FP16/FP32 precision pin) and gives one `uv sync`
  per choice. The old sequential `uv sync --extra …` lines uninstalled
  each other's extras. With an NVIDIA GPU (`nvidia-smi`) next to a
  CPU-only runtime, `okf doctor` adds an `ort_gpu_unused` info note
  (never scored), `--device auto` logs a WARNING on landing on CPU, and
  the no-runtime hint recommends the matching extra.
- **`pdf` extra requires `bobine>=0.6`** (was `>=0.5`): 0.5.x fetched
  converter models into each temporary output directory, re-downloading
  them on every conversion; 0.6 uses the shared hub cache that
  `converter_status()` reports on. Lock refreshed (bobine 0.6.0,
  embroider 0.3.3).

## [0.9.0] — 2026-10-03

### Added
- Observation notes (bundle-hardening §5): `okf produce` runs a fixed
  check-suite per table (empty, NULL rate ≥ 50%, dup rate ≥ 10%, orphan
  FKs, storage-type variance; FK-holder columns exempt from dup-rate)
  into `## Observations` — absent when there's nothing to say. Every run
  appends one line to `<prefix>/log.md` (dedupe on rerun); `log.md`
  joined `RESERVED_FILENAMES`, so import/diff/lint skip it.
- File-free mode: `bundle_root` is now optional (`OKFRouter(db_path=...)`
  alone is a complete constructor). Thoughts ingest, search, read,
  traverse, doctor, and export work with no bundle; file-side calls
  (default bundle import/drift/detach) fail fast naming the missing root.
  Explicit paths still work (single file → bare-stem ID, explicit bundle
  dir → adopted by the primary detector, named `roots=` without a primary).
- Thought IDs are namespaced (`thoughts/<topic>/<ts>_<id>`): a fileless
  graph exports into a tidy tree with no export changes. Topic slugs are
  sanitized to one safe level (no nesting, no `..` traversal); explicit
  `concept_id` values may use `/` namespaces. Flat legacy `thought_*`
  IDs round-trip unchanged (no migration).

### Added (bundle-hardening §3)
- `okf produce --from sqlite --source DB --output DIR`: generate a bundle
  from a SQLite database (stdlib only) — one concept per table under
  `<output>/database/` (`tables/*.md` + `overview.md`), `PRAGMA`-mapped
  schema tables, FKs as root-relative links, counts/PK in frontmatter
  extras. `SourceProducer` protocol + `PRODUCERS` registry (DOCX-via-extra
  fits the seam later). CLI-only (MCP stays at 5 tools); every run is
  pre-flighted with `lint_bundle` (exit 1 on errors).

## [0.8.0] — 2026-10-03

### Added (ONNX vision route, plan-onnx-only Phase 6)
- `mode="optional"`/`"omni"` are live again — on the ONNX vision model,
  not torch: `optional` embeds images lacking alt-text by content,
  `omni` embeds every image by content (`EmbedRoute VISION`, stored as
  `vision-onnx`). Needs a text-nano graph (the vision `text_partner`)
  and embroider>=0.3 (`JinaV5Vision`); anything else fails fast with the
  caption fallback named. Requires `Pillow` (now a core dep) for
  decode + bicubic resize to `vision_target_size`.
- `image_model_id` / `image_precision` (`--image-model`,
  `--image-precision`, TOML `[embedding]`, `OKFGRAPH_IMAGE_MODEL` /
  `OKFGRAPH_IMAGE_PRECISION`): pinned per graph in Meta/MetaText
  (`embedding_image_model`, `embedding_image_precision`) — a second
  image model or precision is refused, never mixed. `auto` precision
  follows the device (CUDA→FP16, CPU→FP32); explicit fp16 on CPU fails
  fast (the vision graph stalls on CPU).
- Vision content hash covers route + image model + precision +
  resolution contract + bytes: contract changes re-embed only image
  vectors. Caption rows keep their historical hash (no churn).
- `okf doctor` reports per-route image counts plus the pinned image
  model/precision (`image_routes`, informational). CPU vision batches
  log the expected cost (~0.6–6.7 s/image).

## [0.7.0] — 2026-10-02

### Removed (BREAKING: ONNX-only chain, plan-onnx-only Phase 1)
- Torch image path: `omni` extra (`sentence-transformers`, `Pillow`),
  `IngestMode` optional/omni, `EmbedRoute` omni minting, `_get_omni` /
  `_encode_image` / `_encode_omni_text`, `--omni-model-id`, `--use-omni`,
  `use_text_model=False`, MCP/tool `mode` enum now `["text"]`.
  `mode="optional"/"omni"` (API/CLI/TOML/MCP) and `OKFGRAPH_OMNI_MODEL_ID`
  refuse or warn instead of silently downgrading — use `mode="text"`.
- `requirements.txt` deleted (pyproject is the source of truth).
- ONNX Runtime moves to `cpu`/`gpu` extras (exactly one): core installs carry
  no ORT wheel; the first encode fails fast with the install hint.
  `okf doctor` reports the resolved runtime (`ort_runtime`, incl. a hard
  error when both distributions are installed).
- Existing graphs: pre-0.7.0 `route='omni'` image rows are stale (different
  space); the next import re-embeds them by caption automatically, and
  `okf doctor` reports the count (`stale_omni_images`, informational).
- `pip install okfgraph` is now torch-free end to end.

## [0.6.0] — 2026-09-15

### Added (model registry: text-small + text-nano)
- `embedding.model_id` (default `jinaai/jina-embeddings-v5-text-small-retrieval`,
  frozen) on every surface: TOML, `OKFGRAPH_MODEL`, `--model` (CLI + MCP),
  router `model_id=`. The default never moves — different weights live in
  different vector spaces, so a model switch forces a fresh reimport.
- Fail-closed model pin (`MetaText.embedding_model`, same contract as the
  precision pin): first open records, later opens refuse on mismatch,
  empty graphs re-pin silently. The space fork is impossible to do
  accidentally — including via explicit local files (path pinned as id).
- `precision` accepts `int8` (explicit opt-in only; `auto` never selects
  it): nano probe kept rank @0.99980 with zero top-5 flips at 247MB.
  Unlisted (model, precision) pairs fall back to fp32 in embroider.
- Floor `embroider>=0.2.0` (registry + per-model ladders/ceilings).
- Nano is the supported CPU-side choice (5-7x faster encodes than small),
  not the default: a device-dependent default would fork vector spaces
  across machines. Small stays the default everywhere.

## [0.5.1] — 2026-09-14

### Fixed (chunk cap now enforced, in tokens)
- `chunk_size` (default 512 — documented as tokens, implemented as
  nothing) is now a real token cap: mordant splits purely by block
  structure, so a giant block became one giant chunk (wild max: 1178
  words / ~1500 tokens). `_split_into_chunks` takes the tokenizer
  counter (threaded from the import path that already owns it) and
  post-splits oversized blocks via binary-searched word cuts into
  exact-tiling continuation pieces (`"Type+"`, zero-gap byte
  offsets). `count_tokens=None` keeps the word-count fallback so cold
  paths stay tokenizer-free; the router docstring's "in tokens" is
  finally true.
- Reconstruct-neutral by construction: continuations rejoin with `""`,
  every other pair takes the unchanged delimiter path (base types).
  Proven over 39 doc files (2543 chunks, 15 split): reconstructions
  with/without the cap are byte-identical; corpus max pure chunk now
  <= 512 tokens (was 2289), 0 violations, mean payload 84 tokens.
- Structural tail rules preserved via base types (code pieces stay
  tail-free, prose continuations chain tails). No schema change
  (`block_type` stays STRING); existing graphs adopt the cap for
  new/changed docs on reimport (delta is file-hash based).
- First-class multi-root rebuilds: `--primary PATH` sets the bare-ID
  root without pinning, so `import --all --db DB --primary P
  --bundle-root ALIAS=PATH...` imports every configured root from any
  directory (previously required `cd <primary>`). `--bundle` +
  `--primary` is refused as a scope clash. TOML `bundle` was already
  the file equivalent.
- Import scope made discoverable: `import --all --bundle TREE` pins one
  tree (now a warning, was info) while omitting `--bundle` imports every
  configured root — `--all` help text says so, the CLI skill documents
  both recipes (`cd <primary>` first when the primary isn't the CWD).
  No behavior change: single-tree pinning stays deliberate.
- Receiver-bounded overlap tail: the fixed 40-word tail is truncated to
  the receiving chunk's own word count ("never more context than
  content"). A/B on 2543 doc chunks (FP16-CUDA, vector-only
  self-retrieval): small-chunk hit@1 0.843 -> 0.887, MRR
  0.895 -> 0.923, neighbor-steals 30 -> 10; large/structural slices
  tied-or-better (structural control exactly tied). Full-size behavior
  unchanged. Takes effect on reimport (payload formula is invisible
  to file-hash delta) — see `tail_ab.py` scratch for the experiment.

## [0.5.0] — 2026-09-14

### Changed (precision follows device, embroider>=0.1.5)
- New defaults: `device="auto"` (CUDA when the loaded ORT has it, else
  CPU), `precision="auto"` (follows the *resolved* device: CUDA → FP16
  mirror weights, CPU → FP32), CPU arena off (8x lower peak RSS for
  ~1.4x encode time, measured). FP16-CUDA encodes the spike corpus 96x
  faster than FP32-CPU at 0.981 min / 0.997 mean cosine (length-
  correlated drift) — see `quant_spike/README.md`.
- New surface end-to-end (router → TOML/env/CLI → MCP): `precision`
  (`auto`/`fp32`/`fp16`, `OKFGRAPH_PRECISION`), `--cpu-arena`
  (`OKFGRAPH_CPU_ARENA`); `--device` gains `auto`. Explicit fp16 on CPU
  warns loudly but is honoured; omni (torch path) always runs FP32.
- Precision pinned per graph in Meta (`embedding_precision`, 16/32 — no
  schema bump): first session open records it, later opens refuse on
  mismatch (FP16/FP32 share the dim but not the space; delta hashes
  would never catch a switch). Empty graphs re-pin silently.

## [0.4.0] — 2026-09-14

### Added (Phase 2 — multi-root bundles, plan `docs/archive/plan-multi-root-detach.md`)
- One graph, N live roots: `OKFRouter(roots={alias: path})`, CLI
  `--bundle-root ALIAS=PATH` (repeatable), TOML `[[roots]]`, MCP `--root`
  + `create_mcp_server(roots=...)`. Named roots mint `@alias/rel` IDs;
  the primary tree keeps bare IDs (no migration).
- Per-root delta namespaces (schema v7→v8: `FileHash.dir`/`DeletedPath.dir`
  store the exact parent DirHash key; v7 DBs migrate on open with backfill).
- Liveness: absent roots skip with a warning (unmounted ≠ deleted);
  `--purge-deleted` refuses unless all roots are present; doctor reports
  per-root status (informational).
- Cross-root links: `[[alias/Name]]` (+ exact `[[@alias/Name]]`, alias folds
  case); export writes `@alias/rel.md` (single-root re-import round-trips);
  drift diff unions all present trees; detach covers all roots with
  per-alias provenance (full-set `--force` re-attach).
- Ingest namespaces: path-based md ingest resolves roots (outside keeps
  bare-stem fallback); PDF auto-import mints stable `@pdf-<hash12>/...` IDs.

## [0.3.0] — 2026-09-14

### Added
- Configurable token limit (requires embroider>=0.1.4): `--max-length`
  (CLI/MCP/`OKFRouter`/toml `embedding.max_length`/`OKFGRAPH_MAX_LENGTH`),
  1..=32768 validated before any I/O, default 8192 (existing graphs keep
  bit-identical vectors). Jina v5 small is a Qwen3 with 32768 position
  embeddings — the old 8192 cap was a ported tokenizer default, not a
  model limit. Raising the limit changes vectors for inputs longer than
  the old truncation only (short inputs bit-identical at any limit) —
  reimport fully after changing it, don't mix limits in one graph.
- Token-budgeted encode buckets: each forward capped at ~16K tokens
  (greedy bins over token-sorted texts), so raising the ceiling cannot
  OOM the box; `count_tokens` no longer truncates (true length).

## [0.2.20] — 2026-09-13

### Fixed
- Stale chunks on reimport: concept replacement drops PART_OF edges
  first, so the edge-joined chunk delete found nothing and the re-CREATE
  died on duplicate primary keys (22 docs kept stale chunk vectors on
  the family-kb refresh — silently, chunk errors are non-fatal).
  Chunk deletion now matches `parent_doc_id` at all three sites.

## [0.2.19] — 2026-09-13

### Fixed
- Delta false-deletion on nested bundles: DirHash `files` are recursive
  (rglob) but the per-file deletion check compared them against direct
  children, tombstoning every nested file whenever an ancestor dir
  changed (24 false tombstones on the family-kb refresh — one
  `--purge-deleted` away from purging 24 live concepts). The check now
  re-walks recursively so both sides are dir-relative recursive
  listings. No format change, no re-baseline needed.

## [0.2.18] — 2026-09-13

### Fixed
- Image ingest hardening (found live on the 44-doc family-kb import:
  three successive deaths right after the links phase, one with a torn
  WAL):
  - ladybug 0.20.3 segfaults (access violation) on
    `WHERE NOT EXISTS { }` + `DETACH DELETE` against the HNSW-indexed
    ImageAsset table when it runs after an earlier image-ingest
    transaction in the same session (deterministic two-doc recipe;
    isolated statements survive). Orphan cleanup now counts edges then
    plain-deletes — proven safe against the same recipe. Revisit on a
    ladybug upgrade.
  - Phantom refs (`![alt](rel)`, `![x](<id>)` mentioned in prose) no
    longer grow asset rows: unresolvable refs are skipped unless the
    asset already exists with real bytes (DB-only preservation kept,
    remote srcs exempt).
  - Reused assets re-link their concept: concept replacement drops
    INCLUDES_ASSET edges and reuse previously wrote nothing, silently
    unlinking images on every doc edit. Asset lookup is now node-direct
    by planned id (edge joins go blind after replacement).

## [0.2.17] — 2026-09-13

### Fixed
- Length-bucketed batch encoding for bundle imports: concept
  search_texts span three orders of magnitude, and naive batches of 32
  padded every sequence to the batch max — one giant doc inflated 31
  small ones into a 32x8192-token forward (tens of GB, tens of minutes
  on CPU; found live on the 44-doc family-kb import). Texts now encode
  shortest-first in buckets of 8 with per-bucket progress logs.
  Stored vectors are unchanged (padding is masked out; only compute
  order changed).

## [0.2.16] — 2026-09-13

Phase 1 (plan-multi-root-detach): `okf detach` ends the mirror
relationship — the database becomes the artifact. A sources-vs-graph
fidelity check runs by default (mismatches abort; untracked/source-only
files are WILL-NOT-SURVIVE and require --force); the
FileHash/DirHash/DeletedPath baseline is dropped and provenance recorded
(schema v7 `SourceRoot` + `Meta` flags, auto-migrated on open).

### Added
- `okf detach [--bundle DIR] [--no-verify] [--force]` (CLI-only).
- `--force` on `import` / `ingest`: re-attaches when the bundle matches
  the recorded source tree (baseline rebuilt, detached state cleared);
  allows explicitly addressed single-file / thought writes without
  re-attaching. PDF auto-import cannot re-attach (its temp dir never
  matches provenance). The graph's own db files are excluded from the
  source-only walk.
- `doctor` reports detach state (informational; no score/`--strict`
  impact).

### Changed
- Schema v6 → v7: `SourceRoot(alias, path, file_count, last_seen)`
  provenance table; `Meta` gains `detached` / `detached_at` (both INT64).
- Mirror writes on a detached graph refuse with a clear error unless
  forced; reads/search/traverse/export/recover/reindex/`deleted-*` keep
  working.

## [0.2.15] — 2026-09-13

Phase 0 (plan-multi-root-detach): import crash-consistency and true
deletion detection. An interrupted `import --all` previously committed
file/dir hashes *before* parsing — the next run trusted them and skipped
everything, leaving a graph with hash rows and zero concepts (observed
live with 44 hashes / 0 concepts). Hashes are now persisted only after
concepts commit, so a crash degrades to wasted re-import work, never a
silent wedge.

### Fixed
- Hash-before-commit wedge: `DirHash`/`FileHash` are written post-commit
  (failed parses keep no hash state and retry; their directories are
  re-walked next run).
- Per-file deletions were invisible unless a whole directory emptied:
  surviving-but-changed directories now diff stored vs current file
  lists. Deletions persist as `DeletedPath` tombstones, so they survive
  no-purge runs until a later `--purge-deleted` consumes them.
- Purge log reported `len(deleted)` instead of the actual purged count.
- PDF auto-import (the MCP default) imported from a `TemporaryDirectory`
  with `bundle_root` pointed at it, clobbering the real bundle's
  top-level delta row (mass silent re-encode on the next import) and
  leaking temp keys. Work-dir imports now bypass the delta baseline.
- `okf doctor` gains an `orphan_hash` error rule (hash rows with no
  concept — the wedge signature) and `okf doctor --fix` clears them plus
  their parent dir rows, so a wedged pre-0.2.15 DB heals on next import.
- Removed dead `_changed_files` detector (tests-only); one delta
  implementation remains.

## [0.2.14] — 2026-09-13

Unified embedding dimension: **512 is the default everywhere**. `okf-mcp`
previously defaulted to `--embedding-dim 1024` while the router/CLI
defaulted to 512, so a graph created over MCP opened requesting 512 on
CLI (and vice versa) — harmless via dim adoption, but confusing and one
stale-closure bug away from a real mismatch (fixed in 0.2.13's session
factory). The dim stays freely settable at creation on both surfaces
(`--dim` / `--embedding-dim`, full Matryoshka ladder
32/64/128/256/512/768/1024); existing DBs keep their on-disk dim.

### Changed
- `okf-mcp --embedding-dim` default 1024 → 512 (signature, flag, help).
- `okfgraph.toml` dim validation accepts the full ladder (32/64 now
  allowed, matching `OKFRouter.ALLOWED_DIMS`; off-ladder stays a router
  warning, not an error).
- `--dim` / `--embedding-dim` help texts list the ladder.

## [0.2.13] — 2026-09-13

Batch G hardening: the new error-path tests caught a completely broken
soft-delete path (never executed since extraction), plus the first
wire-level MCP coverage and a scheduled full-suite workflow.

### Fixed
- Soft-delete lifecycle was dead code: missing `time`/`json` imports
  (`NameError` on first call), SQLite `INSERT INTO` against the Cypher
  store, and fresh DBs never getting the `DeletedConcept` table at all.
  All fixed; `deleted-list`/`-recover`/`-purge` work end to end.
- Recovered concepts kept only title/body/type/tags — the vector and
  metadata were silently dropped. `DeletedConcept` now carries a
  full-fidelity `snapshot` (schema v6; v5 DBs migrate on open via ALTER
  or CREATE branch), so recover restores embeddings byte-identically.
- `purge_deleted_concepts` counts tombstone removals (the concept body
  is usually already gone — soft-delete purges it).

### Added
- `tests/test_mcp_stdio.py`: wire-level MCP test — the real `okf-mcp`
  entry point as a child process, raw JSON-RPC over stdio (handshake,
  5-tool list, root-listing `traverse`, unknown-tool error). Model-free,
  in the CI fast list.
- `tests/test_error_paths.py` (14 tests): links ambiguity/precedence/
  normalization, schema re-init/dim-adoption/v5→v6 both branches, purge
  lifecycle/idempotency, dylib pass-through, corrupt-ONNX fail-fast.
  Model-free, in the CI fast list.
- `.github/workflows/full.yml`: weekly (Sun 02:00 UTC, default branch)
  + dispatchable full non-slow suite with warmed model cache. Deliberately
  weekly, not nightly — the frozen lockfile gives daily re-runs no drift
  signal.

## [0.2.12] — 2026-09-13

Spin-off Phase 3 (docs/archive/plan-embed-spinoff.md): the embedding engine is no
longer built in-tree. `rust/okf-embed/` is deleted and okfgraph now depends
on the released external crate — `embroider` (github.com/opticsWolf/embroider,
crates.io rlib + PyPI wheels, version floor `>=0.1,<0.2`). Same Python
surface, same vectors, no Rust toolchain needed to build or use okfgraph.

### Changed
- Dependency swap: `okf-embed>=0.1` (path dep) → `embroider>=0.1,<0.2`
  (plain PyPI pin); `[tool.uv.sources]` removed; `uv.lock` re-resolved.
- Module import `okf_embed` → `embroider` in the router wiring, lazy
  encoder, and all tests — class names, signatures, and behavior
  unchanged (Jina contract frozen; golden parity tests pass against the
  0.1.3 wheel byte-identically).
- `rust/okf-embed/` deleted from the tree (in-tree copy frozen at 0.2.0
  in git history; live development is in the embroider repo).
- CI: `cargo test` job removed (nothing Rust left in-tree); Rust
  toolchain steps dropped from the fast job; Requires-Dist sanity check
  now pins `embroider>=`.
- Release workflow: okf-embed wheel build/publish jobs removed —
  okfgraph releases now publish only the okfgraph sdist+wheel; embroider
  wheels live from their own repo/releases.
- Docs: README + `docs/harness-integration.md` repointed (external
  wheel, no path dep, embroider repo owns Rust tests).

## [0.2.11] — 2026-09-13

ONNX-runtime alignment with bobine (`docs/archive/plan-onnx-alignment.md`): robust
cross-platform runtime discovery, graceful accelerator fallback, lazy
session init, and air-gapped model loading. Ships with `okf-embed 0.2.0`
wheels (Rust changes in every phase below).

### Added
- Cross-platform ONNX Runtime discovery: explicit `ORT_DYLIB_PATH` still
  wins, otherwise pip-installed `onnxruntime`/`onnxruntime-gpu` is resolved
  on Windows (`capi/onnxruntime.dll`), macOS
  (`capi/libonnxruntime.dylib`), and Linux (preferred versioned
  `capi/libonnxruntime.so.*`, fallback `capi/libonnxruntime.so`). GPU DLL
  warming and Windows DLL-directory setup are best-effort and never fatal.
  The resolved runtime is exposed as `OKFRouter.ort_dylib` /
  `EmbeddingEngine.ort_dylib` before the native module is imported.
- Explicit local model files: `JinaV5.open_files(onnx_path, tokenizer_path)`
  and `JinaTokenizer.open_files(tokenizer_path)` load with zero network
  access (air-gapped / reproducible installs). `OKFRouter(model_path=...,
  tokenizer_path=...)` threads them through the lazy factories; the pair
  must be given together, missing files fail fast at construction, and an
  external-data sidecar must sit next to the ONNX file. Vectors are
  identical to HF acquisition (pinned by test).
- New `JinaTokenizer` handle in `okf-embed`: exact token counts without the
  ONNX session, so budgeted reads and the context-window guard never warm
  the session. Counts are identical to the session tokenizer path.

### Changed
- Lazy text-encoder initialization: `OKFRouter` construction no longer
  downloads the model or builds the ONNX session. The `okf-embed` wheel
  import is still validated eagerly, and an invalid `device` still fails at
  construction — but `JinaV5.open` waits for the first real encode, so
  model-free commands (PPR search, budgeted reads, diff, doctor) stay cold.
  The CUDA fallback warning now fires on first encode instead of at
  construction. Open failures are cached and re-raised (fail fast once).
- `okf-embed`: clone-and-fallback provider application (bobine pattern) —
  unknown provider names warn and are skipped, registration failure
  degrades to CPU; EP registration features
  (CUDA/ROCm/DirectML/OpenVINO/CoreML/TensorRT/half) enabled. The public
  device surface is unchanged (`auto`/`cpu`/`cuda`) and embedding numerics
  are untouched.
- `okf-embed`: explicit optional `extension-module` Cargo feature — pure
  Rust crate by default, Python extension only for wheel builds (maturin
  enables the feature; `cargo test` stays link-clean).
- Session/threading policy measured and kept (Level3, intra=phys/2,
  inter=1): fastest of the tested configs; results in
  `rust/okf-embed/README.md`.

### Fixed
- CUDA availability probing stays on the EP availability check: a
  session-builder registration probe reported CUDA on CPU-only runtimes
  (ort 2.0.0-rc.13 returns `Ok` from `with_execution_providers` even when
  the loaded library has no CUDA EP). The clone-and-fallback provider
  helper is retained for genuine registration failures.

## [0.2.7] — 2026-09-13

### Fixed
- Declare both package READMEs as published project descriptions: the root
  `README.md` for `okfgraph` and `rust/okf-embed/README.md` for `okf-embed`
  (released as `okf-embed 0.1.1` so PyPI picks up the corrected metadata).

## [0.2.6] — 2026-09-13

### Changed
- `okf ingest` now requires an explicit `--kind md|pdf|thoughts`. This removes
  the unsafe implicit PDF default and aligns the CLI discriminator with the
  required MCP `ingest` `kind` parameter.

### Added
- Rust unit tests for `okf-embed` (`cargo test`): device parsing, task-
  prefix idempotence, the L2 → truncate → re-normalise Matryoshka math,
  contract constants, and `open()` validation firing before any network
  access. Pooling math extracted into `task_prefixed` / `l2_truncate`
  helpers (behavior pinned by the Python parity suite — wheel rebuilt and
  re-verified). CI runs `cargo test --locked` on Ubuntu.

### Fixed
- Replaced three-clause `MERGE` hierarchy writes with equivalent separate
  node and edge statements after isolating a deterministic ladybug 0.20.3
  access violation on repeated sibling imports. `test_integration.py` now
  passes (11/11).
- Updated stale CLI contract tests for the consolidated five-verb CLI and
  made the CUDA fallback test deterministic on machines without a CUDA
  execution provider.

## [0.2.4] — 2026-09-12

### Added
- `okf lint [DIR] [--json]` — pre-import bundle gate: parse errors, missing
  `type:`/`title:` (warnings; import synthesizes them), dangling path links
  and unresolvable/ambiguous wikilinks (errors). No database, no model load.
  Exit codes: 0 clean / 1 errors / 2 bad directory (`--json` machine form).

## [0.2.3] — 2026-09-12

### Added
- `resource:` URI sanitization at parse time — credentials in
  `scheme://user:pass@host` rewritten to `***@` so secrets never persist into
  the graph, exports, or vaults. Covers bundle import, single-file import,
  and all ingest kinds.

## [0.2.2] — 2026-09-12

### Fixed
- Reserved filenames: bulk import, diff, and delta detection now skip
  `index.md` (case-insensitive). Re-importing an exported bundle no longer
  creates `*/index` noise concepts; export → re-import round-trips with a
  clean drift diff. Explicit single-file import of `index.md` still works.

## [0.2.1] — 2026-09-12

### Changed
- Pydantic hardening: `ConfigDict(extra="allow")`, tags coercion
  (`tags: foo` no longer crashes), model-owned serialization surfaces
  (`ConceptModel.public_dict()`, `export_frontmatter()`).
- MCP `read` and CLI `get` no longer emit the 1024-float embedding vector.
- Timestamp validator uses native `datetime.fromisoformat` (garbage input
  raises a proper `ValidationError` instead of guessing).

## [0.2.0] — 2026-09-12

### Added
- Rust embedding engine `okf-embed` (`rust/okf-embed`): Jina v5 via ONNX
  Runtime (ort), last-token pooling, Matryoshka truncation; replaces the
  Python ONNX stack entirely (numerics pinned by parity tests).
- `DocumentConverter` seam (`okfgraph/components/converters.py`) with
  `BobineConverter` as the default PDF converter; bring-your-own converter
  supported, no legacy fallback.
- Model-free retrieval round (`docs/archive/plan-retrieval-roundup.md`):
  - lexical seeds + exact Personalized PageRank — `search --rank ppr`
    (MCP `rank` param), zero embedding-model load;
  - token-budgeted reads — `read --max-tokens` (PPR-ranked neighbours);
  - structural `diff` — snapshot (dir vs dir) and drift (graph vs dir)
    with CI exit codes and `--json`;
  - scored `doctor` (0–100) with safe `--fix` that never touches
    `reviewed: true` concepts;
  - Obsidian-compatible wikilinks (`[[name]]` via uid → aliases → title →
    stem; ambiguous names never resolve) and `export --flavor obsidian`.
- Harness integration: `.mcp.json`, harness-neutral skills
  (`okfgraph-mcp`, `okfgraph-cli`, `okfgraph-ingest`),
  `docs/harness-integration.md`.
- CI (frozen `uv sync`, no-model test subset, wheel metadata check) and
  PyPI release pipeline (maturin wheels, OIDC trusted publishing, tag
  version guard).

### Changed
- Dependency surface slimmed to a fraction: `ladybug==0.20.3` (pinned),
  `okf-embed`, `onnxruntime==1.29.0` (single shared ORT, `ORT_DYLIB_PATH`-
  overridable), `mordant>=0.9`, `mcp>=2.0`, `pydantic`, `pyyaml`, `numpy`,
  `python-frontmatter`, `fasteners`. PDF via optional `bobine` extra;
  images via optional `omni` extra.
- MCP server migrated to `mcp >= 2.0` (`MCPServer`, `ToolAnnotations`).
- Agent surface consolidated: **16 MCP tools → 5**
  (`search`, `read`, `traverse`, `ingest`, `export_bundle`); CLI mirrors
  the same 5 verbs plus maintenance commands.
- CLI token surface slimmed (top-level help 5987 → 2251 tokens; global
  options documented once and hidden per-command).
- Self-routing MCP tool descriptions (skills optional, not required).

### Removed
- Legacy `okfgraph/ingest/` ONNX/Rapid PDF engine (replaced by the bobine
  seam).
- `optimum`, `transformers`, `torch` dependencies.
- Granular CLI commands (`search-chunks`, `hub-search`, `path`, `chunks`,
  `reconstruct`, `search-images`, `context`, `siblings`, `ancestry`,
  `get` — folded into `search`/`read`/`traverse`/`export`).

## [0.1.0] — 2026-06-25 to 2026-07-10

Initial development (per commit history): Ladybug-backed OKF knowledge
graph with hybrid RRF search (vector + FTS), mordant chunking with
graph-aware retrieval (hub rerank, context expansion, reconstruction),
three-mode image ingestion (`text`/`optional`/`omni`) with content-hash
dedup, incremental import with SHA-256 delta detection and `--purge`,
OKF-compliant export with See Also/Cited By enrichment and index files,
ONNX/Rapid PDF OCR engine, OpenAI-compatible LLM tool definitions + MCP
server, CLI, TOML config, WAL mode, SSRF guards, and router refactor into
injected components (`okfgraph/components/`).

[Unreleased]: changes land on `dev` and merge to `main` per feature with a
`0.0.1` version bump each.
