# OKFgraph 0.21.2 release notes

## Summary

0.21.2 adds the opt-in **`http-embed`** backend for hosts that must not link
ONNX Runtime. A build with `http-embed` (which implies `external` and links no
`ort`) can run text embeddings, image embeddings and cross-encoder reranking
over an `embroider` HTTP host. The schema stays v12, `okf-ops/1` keeps the
same 85 graph ops plus session mode, and default builds are unchanged.

The 0.21.1 notes remain in
[`release-notes-0.21.1.md`](release-notes-0.21.1.md) and
[`CHANGELOG.md`](../CHANGELOG.md).

## `http-embed`

- The new Cargo feature `http-embed = ["external"]` is opt-in. A hosting
  process such as Brocart can depend on `okfgraph` with
  `default-features = false, features = ["server", "http-embed"]` and avoid ONNX
  Runtime entirely.
- Per-graph selection is typed in `okfgraph::embed::http`:
  `HttpEndpoint::new(url)` (optionally `.token_env("VAR")`),
  `HttpBackend::new(text_endpoint)` with optional `.with_image(...)` and
  `.with_rerank(...)`, then `.apply(&settings)` returns validated `Settings`
  for that graph only. The bearer token stays in the named environment
  variable.
- With those settings, `Router` sends **all** lanes over HTTP: `search` embeds
  its query without a caller-supplied `query_vector`, `ingest` / `import_*` /
  `update` embed documents and images, `reembed` re-encodes concepts, chunks
  and (with `images=reembed`) vision rows, and `cross_rerank` (`rank="cross"`
  or `rerank=true`) scores over `POST /v1/rerank`.
- `pin_info` and `lanes` report the external image/rerank state accurately, and
  `http-embed` builds include the registry-backed image defaults from
  `embroider`'s registry.

## Batching, base64 and timeouts

- Text and image embeddings batch by `import.batch_size` (default 32,
  flattened as `Settings.batch_size` in Rust). Up to 4 batches are sent
  concurrently by default; `ExternalEmbedder::open_with_options` and
  `ExternalVision::open_with_options` accept a bounded concurrency (clamped to
  1–16). `open_with_timeout` is available on the text, image and rerank open
  helpers, with a 120 s default transport timeout.
- Embedding requests ask for `encoding_format: "base64"` (little-endian f32
  bytes). A host that answers JSON float arrays is accepted, and the client
  falls back to JSON arrays for subsequent batches. `embroider-plugin` 0.1.0
  ignores `encoding_format` and returns JSON arrays; the change it needs is
  documented in `docs/external-api.md`.

## Pins and lazy lane errors

- Space-pin checks apply on every path. `search` and `embed` validate the
  graph's text pin before asking the host for a vector; ingest pins or refuses
  with `SPACE_PIN_MISMATCH`; the image lane refuses a host whose declared
  `text_partner` is not the graph's text model (`IMAGE_PIN_MISMATCH`) before
  uploading bytes. The `SPACE_PIN_MISMATCH` message names both the graph pin
  and the session-reported space.
- Opening a graph whose host serves only text now succeeds. The image and
  rerank lanes resolve lazily on first use; a host with no image model or
  reranker fails that call with `CONFIG_INVALID` naming the lane and configured
  model (also in error fields `lane` and `model`) and sends no request. External
  image open failures propagate instead of being swallowed as captions; the
  native caption fallback and per-image external refusal fallback are
  unchanged.

## Upgrade notes

See [`migration-guide.md`](migration-guide.md#from-0211-to-0212). No schema
migration, graph migration, reindex or re-embed is required for existing
graphs unless you deliberately switch to a host with a different embedding
space. Default feature builds behave exactly as 0.21.1.

## Verification

- `cargo test --no-default-features --features server,http-embed --test
  http_embed_router` — passes with no `ort` in the tree.
- `cargo test --features http-embed --test http_embed_router` — passes with
  the default engines plus the opt-in backend.
- Unit tests in `src/embed/external.rs` cover batching, concurrency bounds,
  base64 decoding and fallback, timeouts and pin refusal; the live parity and
  bulk throughput test in `tests/http_embed_parity.rs` is gated and ignored by
  default.
- `cargo clippy`/`cargo fmt --check` pass for the changed targets; the wheel and
  binary version assertions move to `0.21.2`.
