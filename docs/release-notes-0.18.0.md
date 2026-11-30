# OKFgraph 0.18.0 release notes

## Summary

0.18.0 makes `okf serve` safe to leave running: a bearer token on every route,
long ops as jobs with progress events, leases with idle exit, a shutdown
route, and a space pin that names the GGUF file a llama.cpp host really
serves. Storage does not change.

**Breaking: the bearer token (OKF-7).** Every route but `GET /health` wants
the token from `<db>.serve.token` (64 random hex characters, mode 0600). A
missing or wrong token is 401 `AUTH_REQUIRED`. Clients that connect through
the discovery record read the token themselves: `OkfClient::connect`,
`blocking::connect`, Python `okfgraph.connect`, `okf` and `okf-mcp
--connect`. Scripts that call the HTTP API directly read `<db>.serve.token`
and send it, or use `token=` / `OKFGRAPH_TOKEN`, or the owner runs with
`--no-auth`.

`okf serve` also binds loopback only now; another address is `CONFIG_INVALID`
unless `--allow-remote`, and a request whose `Host` is not loopback is 421
`HOST_REFUSED` (DNS rebinding) unless `--allow-remote`.

No storage upgrade. The ladybug pin (`lbug = "=0.23.1"`) is unchanged since
v0.17.0, so a 0.17 graph opens in 0.18 and nothing in the file changes on
open.

The 0.17 notes remain in [`release-notes-0.17.0.md`](release-notes-0.17.0.md).

## Added

- **Long ops as jobs (OKF-5).** `JOB_OPS` grows from `reembed` to seven:
  `reembed`, `import_files`, `import_bundle`, `sync`, `produce`, `reindex` and
  `export_bundle`. Every one writes, so one job runs at a time.
- **Job events.** `GET /jobs/<id>/events` streams the job as Server-Sent
  Events: `progress` on each change, then one `done`, `failed` or
  `cancelled`. Job views gain `progress {fraction, done, total, message}` and
  `cancellable`. `OkfClient::job_events` reads them (`JobEvents::next`).
- **Batch import jobs.** A job-lane `import_files` runs in batches of 16
  files (`ops::IMPORT_JOB_BATCH`) and reports progress after each.
- **Cancel semantics.** `reembed` and `import_files` stop at a batch
  boundary, rebuild the indexes and report `cancelled`, `resumable` and
  `imported {files, total}`; rerunning the import finishes it. The other job
  ops can be cancelled only while queued.
- **Leases (OKF-6).** `POST /leases {client, pid}` → `{lease_id, ttl: 60}`,
  `POST /leases/<id>/renew`, `DELETE /leases/<id>`. `okf` and `okf-mcp
  --connect` hold one while they use an owner; the blocking client's
  `OpHttpClient::lease` renews on a thread until its guard drops. Async:
  `take_lease`, `renew_lease`, `release_lease`.
- **Idle exit and shutdown (OKF-6).** `okf serve --idle-exit SECONDS` exits
  once no lease, job or request (`GET /health` aside) was live that long.
  `POST /admin/shutdown` stops the owner like Ctrl+C: it cancels jobs,
  removes the discovery record and releases the database.
- **The bearer token (OKF-7).** `okf serve` writes `<db>.serve.token` (0600;
  on Windows an ACL for the current user only, set before the token is
  written) and names it in the discovery record (`token_file`, `auth`). A 401
  carries `WWW-Authenticate: Bearer`. `client::token_for` and
  `client::env_token` (`OKFGRAPH_TOKEN`) read it; `with_token` on both Rust
  clients sends it; `blocking::connect` and `OkfClient::connect` use it.
  Python has `OKFClient(..., token=)`, `token_for` and `connect`.
  `--no-auth` turns the token off with a warning.
- **The GGUF space pin.** A llama.cpp host that reports its model at
  `GET /v1/models` (`data[].meta`) pins the file itself:
  `gguf/<stem>+p<6hex>:<dim>`, for example
  `gguf/jina-v5-text-nano-f16+p2514fb:768`. Another quantization or model
  under the same name is refused (`SPACE_PIN_MISMATCH`, `differs: "space"`).
  `docs/external-api.md` describes the hash exactly.
- `Embedder::space_aliases()`: the pins an older release wrote for the same
  engine. A llama.cpp graph from 0.17.0 (`declared/...`) is accepted, and its
  next write upgrades the pin to the gguf space with no re-embed.
- The `JOB_IN_PROGRESS`, `AUTH_REQUIRED` and `HOST_REFUSED` codes.
- `tests/lane_parity.rs`: the OKF-8 lane test (ignored by default; needs
  running hosts).

## Changed

- `okf serve` binds loopback only and checks `Host` (see Summary).
- `server::serve_with(settings, &ServeOptions)` carries the new options;
  `serve(settings, listen)` keeps its signature with the defaults.
- `POST /ops/<op>` and `POST /jobs` answer 409 at once instead of waiting on
  the owner lock: `JOB_IN_PROGRESS` while another job runs, or
  `REEMBED_IN_PROGRESS` while a reembed runs. Both name the job in
  `fields.job`. Reads keep working.
- `/health` reports `auth`, `leases`, `jobs` and `idle_exit` in addition to
  0.17's fields.
- A llama.cpp host no longer pins `declared/<family>@<model_id>:<dim>`; it
  pins the gguf space. A graph pinned by 0.17 upgrades on the first write.
- A GGUF text host turns image ingestion to captions, as a declared host
  does.

## Fixed

- `okf produce --sync` always failed with `MISSING_PARAM` (`producer is
  required`): the `--from` value never reached `producer`. It does now, and
  plain `okf produce` still sends it as `source_type` (OKF-9).
- A `sync` whose cursor matches no longer counts `log.md` in `files`, so the
  count matches the run that wrote the bundle.

## Verification

- `cargo fmt --check`; clippy `-D warnings` on `--no-default-features`,
  `meta`, `client`, `server`, `store,producer-sqlite`, `external` and
  `--workspace --all-features`.
- Rust tests (Windows): **161** lib tests with `cli,server,mcp`, **110** with
  `store,producer-sqlite`, **74** with `client` only, and the two-process
  `serve_lifecycle` test; hosted CI on Linux, macOS and Windows.
- `check_client_tree.py` and `check_contract_fixtures.py` are clean.
- Lane A/B/C parity (OKF-8): one bundle through lane A (in-process
  embroider), lane B (`python -m embroider.serve`) and lane C (a declared
  host such as llama-server). A and B pin one space and store identical
  vectors (`abs = 0`); C pins the gguf space and upgrades a 0.17.0 pin; a
  graph refuses the other kind of host. First run (CPU, fp32, 512 dims): 42
  rows, max |A − B| = 0; lane C on a jina-embeddings-v5-text-nano GGUF
  (llama.cpp b10715). On Windows set `ORT_DYLIB_PATH` to an ONNX Runtime 1.31
  DLL, or a system `onnxruntime.dll` (1.17) aborts lane A.
- Lib tests cover the token (401 without it, 421 for a foreign `Host`, an
  open `GET /health`), a lease that keeps an `--idle-exit` owner up and lets
  it exit once released, admin shutdown, a 64-file import job cancelled after
  two batches and rerun to the end, and an SSE stream to `done` with writes
  busy meanwhile. The parity smokes `check_client`, `check_jobs`,
  `check_mcp_connect` and `check_mcp_http` passed with the token.

## Upgrade

```bash
pip install --upgrade "okfgraph[cpu,pdf]"   # or [gpu,pdf]
```

Upgrade okf, okf-mcp and every client together; a 0.17 client gets 401 from a
0.18 owner. No storage upgrade and no re-embed; a graph pinned by a 0.17
llama.cpp host takes the gguf space on its next write.
