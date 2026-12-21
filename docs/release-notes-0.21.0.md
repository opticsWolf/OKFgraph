# OKFgraph 0.21.0 release notes

## Summary

0.21.0 adds **Canette**, the lean session-only server, and `okf serve --mode
session`. A workspace's session database (`<workspace>/.silk/session.okf`)
only needs the 37 session ops from schema v12; it no longer has to be served
by the full `okf` binary with ONNX Runtime, the vision stack and the graph
tooling linked in. The wire contract stays `okf-ops/1` and the schema stays
v12: no existing op, table or default server behaviour changed.

Earlier release notes remain in
[`release-notes-0.20.0.md`](release-notes-0.20.0.md) and
[`CHANGELOG.md`](../CHANGELOG.md).

## `okf serve --mode session`

- `--mode full` is the default and unchanged: all 85 graph ops, jobs and
  `/mcp`.
- `--mode session` accepts the 37 session ops (transcript, blob, plan,
  history and session export/import) plus the control ops `ping` and
  `status`, and the lease, health, shutdown and discovery routes. Any other
  op or job submission is refused with HTTP 403 `FEATURE_DISABLED` on the
  normal `okf-ops/1` envelope, naming session mode (`fields.mode =
  "session"`, remedy naming `--mode full`). No new contract name.
- `/health` in session mode adds `mode: "session"` and lists the 39 accepted
  ops (37 session ops + `ping` + `status`); `/ops` returns the same subset.
  `ping` returns `{pong: true, mode: "session"}` and `status` returns the
  `/health` data inside the envelope.
- No model is ever loaded in session mode: the embedder, vision and reranker
  pools stay lazy and `/health.pins` reports `engine_loaded: false`.

## Canette

`canette` is a `[[bin]]` target in the `okfgraph` package
(`src/bin/canette.rs`, `required-features = ["server"]`). It parses the same
settings sources (`okfgraph.toml` < `OKFGRAPH_*` env < `--settings` file <
CLI flags) and serve flags as `okf serve`, and calls the same
`server::serve_with` core with session mode as its default and only mode.
Locking (`<db>.lock`), leases, `--idle-exit`, the discovery record
(`<db>.serve.json`), the HTTP loop, the BLAKE3 blob store and the 1,000-write
checkpoint policy are shared code, not a fork. `canette --version [--json]`
uses the same version report (`features: []`, `ort: null`).

Build it lean:

```bash
cargo build --release --no-default-features --features server --bin canette
cargo tree -p okfgraph --no-default-features --features server
```

`server` brings `store` (the session tables are schema v12) but not `embed`,
`vision`, `external` or `producer-sqlite`. `scripts/check_canette_tree.py`
(also run in CI with the session tests) verifies the tree has no `ort`,
`image`, `rusqlite`, `libsqlite3-sys`, `bobine`, `tokenizers`, `hf-hub` or
`ndarray`.

## Measured size and cold start

Windows x64, 2026-12-21, release profile (`strip = true`, `lto = "thin"`,
`codegen-units = 1`):

| Metric | `okf` | `canette` | Delta |
| --- | --- | --- | --- |
| Binary size | 46,862,336 B (44.69 MiB) | 24,941,568 B (23.79 MiB) | 20.9 MiB smaller (46.8%) |
| Cold start to `GET /health` on a fresh session DB (median of 12) | 485.7 ms | 479.8 ms | 5.9 ms faster (~1%) |
| `--version` process time (median of 15) | 13.5 ms | 9.8 ms | 3.7 ms faster (~27%) |

Opening LadybugDB dominates cold start for both; the size drop is the main
win for a server shipped with every Silk install.

## Release assets

The release workflow builds `canette` per platform with
`--no-default-features --features server`, smokes `--version --json` with
`scripts/check_binary_version.py --canette`, relocates macOS OpenSSL
references for it, and stages it next to `okf` and `okf-mcp` in the same
archive (with the licence files and `README.txt`). `okf` and `okf-mcp` are
unchanged and still expect ONNX Runtime 1.31.1 at run time.

## Upgrade notes

See [`migration-guide.md`](migration-guide.md#from-020-to-021). There is no
schema migration (v12 stays), no op contract change (`okf-ops/1`, 85 graph
ops), and no default-behaviour change. `okfgraph.client.CONTROL_OPS` adds
`ping` and `status` for session owners; the 85 graph `OPS` are unchanged.

## Verification

- `cargo build --no-default-features --features server` builds the library
  and `canette`; `scripts/check_canette_tree.py` reports none of the banned
  crates.
- `tests/session_ops.rs` (9 passed, 2 ignored) runs the session suite plus
  the canette HTTP round trip, graph-op refusals, lease endpoints, second
  owner lock refusal and `--idle-exit`; with `cli,server,mcp` it also checks
  `okf serve --mode session`.
- `cargo clippy` for `store,producer-sqlite` and `server`, `cargo fmt --check`,
  `cargo check --workspace --no-default-features` and the meta/client/server
  unit tests pass.
- Dispatched CI is green on Windows x64, Linux x86_64 and macOS arm64
  (including the `server`-only build, tree check and session tests).
