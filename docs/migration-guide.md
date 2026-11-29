# Migration guide — Python 0.15 and 0.16 to 0.17.0

See [`docs/README.md`](README.md) for the documentation map and
[`quickref.md`](quickref.md) for the new command/op surface.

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
- A build with `store` needs `LBUG_VERSION=0.23.0`; Windows also needs
  `CXXFLAGS_x86_64_pc_windows_msvc=-DNOMINMAX`.
- The Python API, CLI verbs, router ops, MCP tools and schema v10 are
  unchanged. New: `okf settings [--schema]`, `--settings FILE`,
  `okf serve --port`, and `contract` / `pins` on `/health`.

## Databases and bundles

- v10 databases and bundle trees are compatible. Rust opens and writes them
  without conversion.
- Older or schema-less databases are refused with `CONFIG_INVALID`. Migrate
  them once with Python 0.15, then reopen with 0.17.
- Do not run a Python 0.15 core and the Rust core in one process. Use separate
  processes; the `<db>.lock` protocol excludes writers across both.

## Python API

| 0.15 | 0.16 and 0.17 |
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
- HTTP jobs are in-memory and non-durable, and only `reembed` is job-capable.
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
