# OKFgraph 0.17.0 release notes

## Summary

0.17.0 makes okfgraph a dependency other programs can build on (Weave and
Silk first). It adds a client-only Rust build, a typed and versioned op
contract, an async client with typed jobs, a dependable daemon lifecycle,
settings by file with a JSON Schema, model metadata without ONNX Runtime, and
vector-space pins per lane. It moves to ladybug 0.23, embroider 0.16 and
bobine 0.10.1.

The Python API (`OKFRouter`, `OKFClient`), the router ops, CLI verbs, MCP tools
and the v10 schema are unchanged. Two things need attention before upgrading:

- **Storage upgrade (one way).** The first open of a graph under 0.17 upgrades
  its ladybug storage from version 49 to 53. 0.16 and Python 0.15 cannot open
  it afterwards. Back up each graph (`kb.db`, plus `kb.db.wal` if present) and
  upgrade every `okf` / `okf-mcp` that opens the same file together.
- **Declared external hosts get their own vector space.** A llama-server, TEI
  or vLLM host (no `/v1/models` identity) no longer shares a graph with
  embroider vectors. A graph embedded by one is refused by the other with
  `SPACE_PIN_MISMATCH` (`differs: "host"`); `okf reembed` moves it.

The 0.16 notes remain in [`release-notes-0.16.1.md`](release-notes-0.16.1.md)
and [`release-notes-0.16.0.md`](release-notes-0.16.0.md).

## Added

- **Client-only build** (`default-features = false, features = ["client"]`):
  settings, model metadata, the op vocabulary and contract, errors and an async
  HTTP client, with no LadybugDB, SQLite, ONNX Runtime, bobine, image codecs or
  axum. `scripts/check_client_tree.py` checks the dependency tree in CI.
- **Op contract `okf-ops/1`** (`meta::contract`): a params type for each of the
  32 served ops and typed outputs where the shape is fixed. Recorded fixtures
  live in `tests/contract/okf-ops-1/`; CI refuses a fixture change without a
  new contract major.
- **Async client** `client::OkfClient` (`connect`, `health`, `call`,
  `submit_job`, `job`, `cancel_job`, `jobs`) and async `client::discover`.
  `connect` refuses an owner on another contract major with
  `CONTRACT_MISMATCH`.
- **Error categories**: `OkfError::category()` maps each code to what it
  means for a caller. New codes: `FEATURE_DISABLED`, `CONTRACT_MISMATCH`.
- **Daemon lifecycle**: `okf serve --port N` (`0` picks a free port); a
  versioned discovery file written atomically after the database is locked; a
  held database exits 3 with one JSON line naming the holder; Ctrl+C, SIGTERM
  and Windows console signals cancel jobs and clean up.
- **Settings by file**: the global `--settings FILE` (`-` for stdin), for
  every verb and `okf-mcp`; unknown keys are refused. `okf settings --schema`
  and `meta::settings::schema()` give a JSON Schema with types, defaults,
  allowed values, env vars, flags and `show_when` dependencies.
- **Pins on `/health`**: per lane (`embed`, `image`), the graph's pinned space,
  the loaded engine's and whether they match, without loading an engine. Pin
  refusals carry `lane`, `db_pin`, `engine_pin` and a remedy.
- **Model metadata** (`meta::models`): builtin text, image and rerank models
  with width, ladder, precision tiers, partners and token ceiling, read from
  embroider's registry without ONNX Runtime; the external families.
- **`embeddinggemma-2` external family** for EmbeddingGemma 2 GGUF on
  llama.cpp: native 768, ladder 128/256/512/768, embroider's prefixes.
- **`docs/external-api.md`**: the contract an external embed, image or rerank
  host must meet.

## Fixed

- Declared hosts and embroider vectors no longer mix (see Summary). A declared
  text host also sends images to captions, since embroider image vectors live
  in the ONNX text space.
- The `server` feature builds without `mcp`.

## Changed

- Rust features: `meta`, `client`, `client-blocking`, `store`,
  `producer-sqlite` are new. The defaults build what 0.16 built.
  **Breaking for `default-features = false` users:** the router needs `store`,
  and `produce` / `sync` need `producer-sqlite`.
- The blocking `OpHttpClient` moved to `client::blocking`; the old paths are
  aliases.
- ladybug 0.22.1 → 0.23.1 (core 0.23.0), embroider 0.15.1 → 0.16.0 (registry
  feature), bobine 0.10.0 → 0.10.1 (one embroider in a `pdf` build).
- `.cargo/config.toml` pins `LBUG_VERSION` (lbug otherwise downloads the
  newest core) and sets `-DNOMINMAX` for MSVC. Crates that depend on okfgraph
  with `store` need both; `client` needs neither.

## Verification

- `cargo fmt --check`; clippy `-D warnings` on `--no-default-features`,
  `meta`, `client`, `server`, `store,producer-sqlite`, `external` and
  `--workspace --all-features`.
- Rust tests: **148** all-feature lib tests plus the integration tests
  (Windows); hosted CI on Linux, macOS and Windows.
- `check_client_tree.py` and `check_contract_fixtures.py` are clean.
- A copy of the `oracle-v10` parity fixture opens, upgrades to storage 53 and
  dumps in full under ladybug 0.23.

Not covered: the lane A/B/C parity test (needs a `silk-onnx-serve` build and
llama-server) and the GGUF space pin.

## Upgrade

```bash
pip install --upgrade "okfgraph[cpu,pdf]"   # or [gpu,pdf]
```

Back up graphs first (storage upgrade). No re-embed is needed unless a graph
was filled by a declared external host and you switch it to embroider, or the
reverse.
