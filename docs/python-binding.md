# Python binding guide (0.21.0)

The Python package is a facade over the native Rust core. It deliberately
supports only the documented public surface. For commands, ops and environment
variables, see [`quickref.md`](quickref.md).

## Public imports

```python
from okfgraph import (
    OKFRouter,
    OKFClient,
    ConceptModel,
    ChunkModel,
    ImageAssetModel,
    OKFError,
    SETTINGS,
    connect,
    discover,
    serve_file_for,
    token_for,
)
```

Also available:

- `okfgraph.client.OPS` (85 ops, including the 0.19 `provenance_*`,
  `annotations_*` and `code_entities_*` ops and the 0.20 session ops:
  `blob_*`, `transcript_*`, `plan_*`/`task_*`/`goal_revise`, `history_*`,
  `session_*`, each also a router facade method), `OKFClient(url, timeout=600.0, token=None)`,
  `discover`, `serve_file_for`, `token_for(db_path)` and `connect(db_path)`
  (0.18: the owner's bearer token; `OKFClient` falls back to
  `$OKFGRAPH_TOKEN`). `okfgraph.client.CONTROL_OPS = ("ping", "status")` are
  the session-mode control ops accepted by `OKFClient.call` on a session
  owner; they are not in the 85 `OPS` and have no `OKFRouter` method.
- `okfgraph.errors` exception classes and `envelope()`
- `okfgraph.models` Pydantic models
- `okfgraph.settings` constants and a read-only settings view
- `okfgraph.cli.main`, `okfgraph.mcp_server.main` entry shims
- `okfgraph._pdf.bundled_plugin()` for the plugin shipped in the wheel

`okfgraph.components.*` and `okfgraph.ops.*` do not exist.

## Router

`OKFRouter` keeps the 0.15 constructor and method names. It is a thin
delegator to `okfgraph._native.NativeRouter`; no graph logic is implemented in
Python. Every documented operation is available as a method, including
`search`, `read`, `traverse`, `import_bundle`, `ingest`, `doctor`, `reembed`
and `sync`. The constructor creates a missing database and its parent
directory; a read-only open still refuses a missing file.

```python
router = OKFRouter(db_path="graph.db", device="cuda")
try:
    print(router.get_by_id("alpha").title)
finally:
    router.close()
```

Errors are raised as `OKFError` with stable `code`, `message`, `op`, `fields`,
`remedy` and `data`. Empty error `fields` are `None`, not `{}`.

## HTTP client

`OKFClient` uses only the standard library and speaks `POST /ops/<op>`:

```python
from okfgraph import OKFClient, connect, token_for

client = connect("graph.db")            # discovery record + token, None if no owner
client = client or OKFClient("http://127.0.0.1:8765",
                             token=token_for("graph.db"))
client.health()
client.search("retrieval", limit=5)
```

`token=` is the 0.18 bearer token; without it the client reads
`$OKFGRAPH_TOKEN`, and without either every route but `GET /health` answers
401 `AUTH_REQUIRED`. `token_for(db_path)` reads the file the discovery record
names, and `connect(db_path)` does discovery, liveness check and token in one
call. `health()` needs no token.

It also accepts `unix:///absolute/path` on POSIX, discovers an owner with
`discover(db)`, and exposes `jobs()`, `job(id)`, `cancel_job(id)` and
`reembed_job(...)`. Every op in `JOB_OPS` (0.18: `reembed`, `import_files`,
`import_bundle`, `sync`, `produce`, `reindex`, `export_bundle`) can be
submitted as a job, one at a time; jobs share the owner lock with HTTP ops
and MCP. The event stream (`GET /jobs/<id>/events`) is a Rust client feature;
from Python, poll `job(id)` for `progress {fraction, done, total, message}`.

## Failure behavior

- Native extension import failure is fatal; there is no Python fallback.
- A build without the bundled plugin raises `CONVERSION_FAILED` with the
  install hint `pip install "okfgraph[cpu,pdf]" or "okfgraph[gpu,pdf]"`.
- Loaded converter failures carry `fields.path` and `fields.converter`.
- A missing or wrong token raises `OKFError("AUTH_REQUIRED")`; a non-loopback
  `Host` raises `HOST_REFUSED`; a write during a running job raises
  `JOB_IN_PROGRESS`.
- Console scripts resolve native CLI/MCP entry points through thin shims.

## Wheel layout

One wheel contains `okfgraph/`, `okfgraph/_native*.pyd|so`,
`okfgraph/_plugin/` (the native PDF/Office plugin), and the OpenSSL libraries it
needs. Linux and macOS wheels also bundle Ladybug's shared core
(`liblbug.so`/`liblbug.dylib`) and load `_native` with `RTLD_GLOBAL` so the
dynamically loaded `vector`/`fts` extensions resolve its C++ symbols; Windows
links the static core instead. `cpu`/`gpu` install ONNX Runtime; `pdf` is a
no-op alias for 0.15 install commands. Importability is extras-independent.

## Verification

```bash
python parity/tools/check_facade.py
python parity/tools/check_wheel.py
python parity/tools/check_python_matrix.py
```

These check signatures, op delegation, typed errors, GIL release, wheel
metadata, console scripts, and Python 3.12/3.13/3.14 installs.
