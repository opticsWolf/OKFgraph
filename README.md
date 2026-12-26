# OKFgraph 0.21.5

[![PyPI](https://img.shields.io/badge/pypi-okfgraph-blue)](https://pypi.org/project/okfgraph/)
[![crates.io](https://img.shields.io/crates/v/okfgraph.svg)](https://crates.io/crates/okfgraph)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/core-Rust-orange)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0_OR_MIT-green)](LICENSE)
[![MCP](https://img.shields.io/badge/MCP-%E2%89%A52.0-purple)](https://modelcontextprotocol.io/)
[![Ladybug](https://img.shields.io/badge/ladybug-0.23-orange)](https://pypi.org/project/ladybug/)
[![Website](https://img.shields.io/badge/website-OKFgraph-blue)](https://opticswolf.github.io/OKFgraph/)

**Ladybug-backed knowledge graph with Rust retrieval, model-free graph ranking,
and agent-first MCP + CLI + HTTP surfaces.**

OKFgraph builds, queries, and maintains a knowledge graph from Markdown/OKF
documents. It combines hybrid semantic search (vector + FTS, RRF-fused),
chunk-level retrieval, **model-free PPR retrieval that works with no embedding
model loaded**, structural diffing, scored health checks, and Obsidian-vault
compatible wikilinks — in a single LadybugDB file.

Since 0.16.0 the implementation has been **Rust**. One native core powers the
CLI, MCP server, HTTP owner and Python facade. Python is a thin PyO3 layer with
the same public API as 0.15; there is no Python core and no Python fallback.

0.18.0 breaks one thing on purpose. **`okf serve` now wants a bearer token on
every route but `GET /health`, `/mcp` included.** The owner writes 64 hex
characters to `<db>.serve.token` (readable only by its user) and names the
file in the discovery record, so `OkfClient::connect`, Python
`okfgraph.connect`, `okf` and `okf-mcp --connect` pick the token up
themselves; any other client passes `token=` or `OKFGRAPH_TOKEN`, or the owner
runs with `--no-auth`. The same release runs the long ops as cancellable jobs
with Server-Sent Event progress, adds client leases, `--idle-exit` and
`POST /admin/shutdown` so an owner can be managed by another program, and pins
a llama.cpp host by the GGUF file it serves. `okf serve` also binds loopback
only and refuses a non-loopback `Host` unless you pass `--allow-remote`. See
[`docs/release-notes-0.18.0.md`](docs/release-notes-0.18.0.md).

0.21.5 moves the pins to `embroider =0.17.2` and `bobine =0.13.2` (bobine
0.13.1 fixes PDF bitmap placement/captioning and restores vector figures in
`Auto`; embroider 0.17.2 adds ONNX Runtime preflight diagnostics). PDF ingest
now forwards bobine's conversion report and page issues as warnings and exposes
`render_dpi`, `min_figure_area_pts` and `append_unreferenced_images`; markdown
ingest/import warn on skipped pictures with `skipped_image_count` /
`skipped_images`, and `okf doctor` reports `missing_image` findings. See
[`CHANGELOG.md`](CHANGELOG.md).

Current dependency pins are `embroider =0.17.2` and `bobine =0.13.2` (the
separate `okfgraph-pdf` plugin), with LadybugDB `lbug =0.23.1` and prebuilt
core `0.23.1`. `embroider 0.17.2` still pins `ort` exactly at `=2.0.0-rc.13`,
and `bobine 0.13.2` accepts `embroider >=0.15, <0.18`, so a build with `embed`
and `pdf` keeps one `embroider` and one `ort`.

0.21.4 fixes relationship traversal and failed-import reporting and adds
single-signal search: `traverse` now follows only the relationship named by
`relationship` (default `CONTAINS`; use `LINKS_TO` for linked concepts) and
`link_kinds` works, `search` takes `retrieval=hybrid|vector|keyword` with
`keyword` needing no embedder, and `import_file` returns `BAD_VALUE` for an
unreadable or unparseable file while `import_files` names those files in a
`failed` list. See [`docs/quickref.md`](docs/quickref.md) and `CHANGELOG.md`.

0.21.3 hardens the opt-in `http-embed` backend: the image lane gets its own
bearer-token variable (`image_api_key_env`), omitted image or rerank lanes are
disabled explicitly with `"none"` and a clear per-call `CONFIG_INVALID`, and
`HttpBackend::with_timeout` / `with_concurrency` tune the request timeout and
bounded batch pool. Transient `EXTERNAL_UNAVAILABLE` host failures are retried
on the next call while permanent `CONFIG_INVALID` lane errors stay cached;
`Router::pin_info` and `reembed_vision_rows` preserve full diagnostics and batch
vision rows. See [`docs/external-api.md`](docs/external-api.md).

0.21.2 adds the opt-in `http-embed` backend: text, image and rerank lanes can
all run over an `embroider` HTTP host without linking ONNX Runtime, selected
per graph with `okfgraph::embed::http::{HttpBackend, HttpEndpoint}`. Requests
batch by `import.batch_size` (default 32) with bounded concurrency and base64
vectors with JSON-array fallback; image and rerank lanes resolve lazily on
first use and fail per call when the host lacks the model. See
[`docs/release-notes-0.21.2.md`](docs/release-notes-0.21.2.md) and
[`docs/external-api.md`](docs/external-api.md).

0.21.1 is a patch release: no public API, router op, CLI verb, MCP tool,
setting, schema or server change. It moves the `mordant` pin to `=0.13.0`
(additive Rust APIs only; chunking, linting and parsing behavior are unchanged)
and refreshes the version and documentation. See
[`docs/release-notes-0.21.1.md`](docs/release-notes-0.21.1.md).

0.21.0 adds **Canette**, the lean session-only server, and `okf serve --mode
session`. Session mode serves the 37 session ops plus `ping`, `status` and the
lease/shutdown routes with no model ever loaded; any graph op is refused with
a structured error naming the mode on the same `okf-ops/1` contract. `canette`
is the same server core in that mode as its only mode, built from this
repository with the `server` feature alone (no ONNX Runtime, vision codecs or
SQLite in its tree) and shipped next to `okf` and `okf-mcp` in the release
archives. See [`docs/release-notes-0.21.0.md`](docs/release-notes-0.21.0.md).

0.20.0 adds schema v12 agent session state: append-only transcripts with
forks, compactions and content blobs; revisioned plans whose conflicts come
back as data and whose task claims have one winner; and run history with
full-text recall and crash reaping. That is 37 new ops (85 router ops total),
each with a Python facade method. Existing v11 graphs migrate automatically on
the first writable open. See
[`docs/release-notes-0.20.0.md`](docs/release-notes-0.20.0.md).

0.19.0 adds the schema v11 provenance, annotation and code-entity vector
surface: the `provenance_*`, `annotations_*` and `code_entities_*` ops (48
router ops total), a BLAKE3-chained `EditEvent` ledger with canonical
`CodeEntity` anchors, CodeRadar-parity annotations with `coderadar.annotations.v1`
export/import and batched enrichment, and explicit model/precision pins that
never silently fall back to FP32. Existing v10 graphs migrate automatically
on the first writable open (a read-only open refuses with an `okf serve`
remedy). Explicit `precision = "int8"` now requires a measured artifact and is
honored on CPU. See
[`docs/release-notes-0.19.0.md`](docs/release-notes-0.19.0.md) for the
complete migration and surface notes.

0.18.3 adds standalone image ingest (`okf ingest --kind image`), makes
`okf reembed` image-aware (`--images strict|reembed|demote`), and routes an
implicit vision lane that cannot pair with the graph's text model to captions.
It also moves the pins: `embroider =0.17.1`, `bobine =0.13.0` (the separate
`okfgraph-pdf` plugin) and LadybugDB `lbug =0.23.1` with prebuilt core
`0.23.1`. `embroider 0.17.1` still pins `ort` exactly at `=2.0.0-rc.13`, and
`bobine 0.13.0` accepts `embroider >=0.15, <0.18`, so a build with `embed`
and `pdf` keeps one `embroider` and one `ort`. The core links no `bobine`:
`pdf` is a marker feature read by `build_features()`, while the converter is
the separate plugin. What moved is listed under [`CHANGELOG.md`](CHANGELOG.md).

Design stance: **one wheel, few dependencies, no legacy fallbacks.** Embeddings
run through the `embroider` Rust crate (ONNX Runtime, no torch / transformers /
optimum anywhere). PDF and Office conversion is the `bobine` Rust engine, bundled
inside the wheel. What isn't needed isn't installed.

---

## Features

| Category | Features |
|---|---|
| **Core** | Rust core in `src/`; 85 router ops shared by the Python facade, CLI, HTTP and MCP; transactional imports; one writer per database |
| **Embeddings** | `google/embeddinggemma-2` (default), Jina v5 text-nano, and the gemma vision pairing through `embroider`; device `cpu`/`cuda`, precision `auto`/`fp32`/`fp16`/`int8`; model, precision and vector space pinned per graph, never mixed |
| **Search** | Hybrid RRF fusion (vector + FTS) at concept and chunk granularity; `rank=none\|hub\|ppr\|cross`; `retrieval=hybrid\|vector\|keyword`; PPR is lexical-seeded and model-free; chunk collapse, expansion, token budgets, filters |
| **Read** | Body / chunks / rebuilt document / graph context, with optional token budgets (`max_tokens`) |
| **Storage** | LadybugDB 0.23 (`lbug =0.23.1`, core 0.23.1, pinned): graph + vector + FTS in one file; schema v12 (session tables `Conversation`, `Entry`, `Head`, `Blob`, `Plan`, `Task`, `TaskRevision`, `Agent`, `Run`, `Turn`, `Compaction` on top of the v11 `CodeEntity`, `Commit`, `EditEvent`, `Annotation` tables) |
| **Links** | Path links (`](doc.md)`) and `[[wikilinks]]` resolved by `uid` → `aliases` → `title` → filename stem; ambiguity never resolves; broken links tracked and repairable |
| **Import** | Single files, bundles (delta-aware: only changed files re-embed, `--prune-missing` drops deleted concepts), PDF/Office, raw thoughts, BibTeX; mordant lint on the way in; `okf produce` builds bundles from SQLite |
| **PDF** | Bundled native converter (`bobine`): PDF, DOCX/XLSX/PPTX and legacy Office; routing `auto\|surgical\|always\|never`; one warm converter per batch |
| **Diff** | `okf diff`: structural snapshot (dir vs dir, no model) and drift (graph vs dir); CI exit codes and `--json` |
| **Doctor** | `okf doctor`: 0–100 health score, safe `--fix` that never touches `reviewed: true`, `--strict` CI gate, cache/stale/lock probes |
| **Export** | OKF round-trip with See Also / Cited By enrichment and index files, or `--flavor obsidian` (`[[Title]]` wikilinks, no index files, edge-lossless re-import) |
| **Images** | Caption-based (`mode=text`) or image-content (`mode=optional`/`omni`) with content-hash dedup and the `okf-asset://` protocol; standalone `ingest kind="image"` (single file or directory) and image-aware `reembed --images strict\|reembed\|demote`; unsafe asset ids are refused |
| **Surfaces** | Python (`OKFRouter`, `OKFClient`), 30-command `okf` CLI (29 from 0.15 plus `settings`), 11 MCP tools over stdio or `/mcp`, and one `okf serve` owner over TCP or POSIX UDS serving all 85 router ops; `okf serve --mode session` (and the lean `canette` binary built with `server` alone) serves only the 37 session ops plus `ping` and `status`, with no model loaded |
| **Jobs** | In-memory HTTP job lane; `reembed`, `import_files`, `import_bundle`, `sync`, `produce`, `reindex` and `export_bundle` run as jobs, one at a time, with progress over `GET /jobs/<id>/events` (SSE) and cooperative cancel |

---

## Installation

Requires Python 3.12, 3.13 or 3.14. The extras decide what you get:

| Extra | Installs | Gives you |
|---|---|---|
| `cpu` **or** `gpu` (pick exactly one) | `onnxruntime==1.31.1` / `onnxruntime-gpu[cuda,cudnn]==1.31.1` | the ONNX Runtime that embedding, search and rerank run on |
| `pdf` | nothing (compatibility alias) | PDF/Office conversion is already in the wheel |
| `dev` | `pytest` | the Python compatibility suite |

**Why the runtime isn't installed by default.** `onnxruntime` and
`onnxruntime-gpu` are two distributions of the same `onnxruntime` module, and
pip can't pick one from the hardware or install both side by side. A bare
`pip install okfgraph` installs, but the first embedding fails with
`NO_ORT_RUNTIME` and the install line to run.

**Why `pdf` is a no-op.** Since 0.16 one wheel contains the facade, the Rust
core and the `bobine` converter. The extra stays so 0.15 install commands
(`okfgraph[cpu,pdf]`) keep working.

### CPU or GPU?

| | `[gpu]` | `[cpu]` |
|---|---|---|
| **Pick it when** | the machine has an NVIDIA GPU (`nvidia-smi` prints it) | no NVIDIA GPU, macOS, CI, or a small install |
| Runtime | `onnxruntime-gpu[cuda,cudnn]==1.31.1` (large download) | `onnxruntime==1.31.1` (small) |
| `--device auto` lands on | CUDA, FP16 weights | CPU, FP32 weights |
| Platforms | Windows and Linux x86-64 with a recent NVIDIA driver | all |

Not sure? Run `nvidia-smi`: if it lists a GPU, take `[gpu]`. After installing,
`okf doctor` shows `cuda_usable=True/False`. With a GPU present but the CPU
runtime installed it adds an `ort_gpu_unused` note. Switching later is safe for
the install, but vectors made on CPU (FP32) and GPU (FP16) cannot share one
graph (the precision pin refuses it), so pick before the first import or plan a
reimport.

**PyPI**

```bash
pip install "okfgraph[gpu,pdf]"   # NVIDIA GPU
pip install "okfgraph[cpu,pdf]"   # everything else
```

**Supported targets:** Windows x64, Linux x86_64 and macOS arm64. Python 3.11,
Linux aarch64 and macOS x86_64 are not part of the first release.

**From source** needs a Rust toolchain (1.88+) and OpenSSL. On Windows use
vcpkg:

```bash
export VCPKG_ROOT='C:\path\to\vcpkg'
export VCPKGRS_DYNAMIC=1
vcpkg install --classic openssl:x64-windows
python bindings/python/build_wheel.py --release
```

On macOS install `openssl@3` and set `OPENSSL_ROOT_DIR=$(brew --prefix
openssl@3)`. Linux needs the usual OpenSSL development package.

Prefer a system-wide ONNX Runtime (conda, distro package, self-built)? Skip
both extras and point `ORT_DYLIB_PATH` at your onnxruntime 1.31 library instead
— but never rely on bare OS-loader discovery: a stale system DLL (e.g. in
`System32`) fails the load instead of being used.

After installing, copy the agent skills into your harness:
`okf setup skills` writes them to `.claude/skills/` (Claude Code); `--to DIR`
for another harness, `--skill NAME` for one of them.

### Models in another process

Each model can run in its own server instead of inside okfgraph:
`[embedding] backend = "external"` (text), `[search] rerank_backend =
"external"` (reranker) and `[embedding] image_backend = "external"` (vision),
each with an endpoint URL (`endpoint_url`, `rerank_endpoint_url`,
`image_endpoint_url`). An embroider host serves any of them:

```bash
python -m embroider.serve --kind vision --model <image model id> --dim <graph dim> --port 8091
```

```toml
[embedding]
image_backend = "external"
image_endpoint_url = "http://127.0.0.1:8091"
```

The image lane has no declared mode: the host must be embroider and report its
model, width, precision, vector space and text partner on `GET /v1/models`;
okfgraph refuses a host whose model, width or text partner doesn't match the
graph. okfgraph sends the original image bytes and the host resizes them, so
vectors match the in-process lane. An unreachable host is
`EXTERNAL_UNAVAILABLE`.

A text or rerank host without an identity row (llama-server, TEI, vLLM) is a
*declared* host: you name its family, width and prefixes. Its vectors get their
own space (`declared/<family>@<model_id>:<dim>`), so a graph never mixes them
with embroider's, in either direction. The known families are `embeddinggemma-2`
(EmbeddingGemma 2 GGUF on llama.cpp) and `nomic-v1.5`. The full host contract
(routes, shapes, identity, families, a llama-server example) is
[`docs/external-api.md`](docs/external-api.md).

A Rust build that must not link ONNX Runtime can use the opt-in `http-embed`
feature instead of `embed`: it implies `external` and routes text, image and
rerank lanes over HTTP. Select endpoints per graph with
`okfgraph::embed::http::{HttpBackend, HttpEndpoint}` (`with_image`,
`with_rerank`, then `apply(&settings)`) and open the graph with those settings.
`http-embed` builds include the registry-backed image defaults; image and
rerank lanes resolve lazily on first use and a missing host model is a
per-call `CONFIG_INVALID` naming the lane and model. Omitting `with_image` or
`with_rerank` selects the `"none"` lane backend (disabled) instead of falling
back, `image_api_key_env` scopes the image lane token separately from the text
lane, and `with_timeout` / `with_concurrency` tune the HTTP timeout and bounded
batch pool. Transient `EXTERNAL_UNAVAILABLE` failures retry on the next call;
permanent `CONFIG_INVALID` errors stay cached. The wire contract and batching
behavior are in [`docs/external-api.md`](docs/external-api.md).

### Rust crate

```toml
okfgraph = "0.21"                                   # everything, as the wheel
okfgraph = { version = "0.21", default-features = false, features = ["client"] }
```

The defaults (`store`, `producer-sqlite`, `embed`, `external`, `vision`) build
what 0.16 built. `client` alone is settings, model metadata, the typed op
contract, errors and an async HTTP client, with no LadybugDB, SQLite, ONNX
Runtime, bobine or image codecs (CI checks the tree). Other features: `meta`,
`client-blocking`, `cli`, `server`, `mcp`, `pdf`, `http-embed`. `http-embed`
implies `external` and links no ONNX Runtime; it routes text, image and rerank
lanes over HTTP.

### Standalone binaries

Every release also attaches `okf`, `okf-mcp` and `canette` built for Windows
x64 (zip), Linux x64 and macOS arm64 (tar.gz), named
`okfgraph-<version>-<target-triple>.<ext>` with a `SHA256SUMS` file and one
`.sha256` per archive. Each archive carries the three binaries, the
`okfgraph_pdf` plugin (`pdf` and Office import loads it from the binary's own
directory), the licence files and a short README.

Canette is the lean session-only server: the same server core as `okf serve`
in `--mode session` as its default and only mode, built from this repository
with `cargo build --release --no-default-features --features server --bin
canette`. Its dependency tree has no `ort`, `image` or `rusqlite` (the graph
database stays, because the session tables are schema v12). See
[Canette and session mode](#canette-and-session-mode).

They do not link ONNX Runtime: it is loaded dynamically (`load-dynamic`), so
one build serves CPU, CUDA and DirectML. These builds expect **ONNX Runtime
1.31.1** — the release `pip install onnxruntime==1.31.1` installs, and what
`okf --version --json` reports as `ort`; any 1.27 or newer loads. Set
`ORT_DYLIB_PATH` when the runtime is not where the locator looks.

```bash
okf --version --json    # {version, contract, features, ort, lbug}
okf --version           # okf 0.21.5
canette --version --json  # same five keys; features [], ort null
canette --version       # canette 0.21.5
```

`contract` is the op contract (`okf-ops/1`), `features` is the same list
`GET /health` reports, `ort` the ONNX Runtime release the build expects and
`lbug` the ladybug crate it links. A program that found the binary on `PATH`
checks that line before it runs it; `scripts/check_binary_version.py` does
the same check.

---

## Quick start

```bash
okf init --db-path kb.db --bundle-root kb/   # once; persists to okfgraph.toml
okf import --all                             # delta-aware bulk import
okf search "honey badger defense"            # hybrid semantic search
okf search --rank ppr "honey badger"         # same question, no model load
okf read savanna --include context --max-tokens 1500
okf traverse savanna --relationship LINKS_TO --direction BOTH
okf diff                                     # drift: graph vs bundle dir
okf doctor                                   # health score + findings
okf lint kb/                                 # pre-import gate, no model
okf produce --from sqlite --source shop.db --output-dir kb/
okf images savanna                           # image assets on one concept
okf image img-1 --output-path asset.png      # fetch one asset
```

### Programmatic usage

```python
from pathlib import Path
from okfgraph import OKFRouter

# The constructor creates a missing database and its parent directory.
router = OKFRouter(db_path="kb.db", bundle_root="kb/", embedding_dim=512)

# Import: whole bundle (delta-aware), one file, or raw reasoning
result = router.import_bundle(None)          # every configured root
cid = router.import_file("kb/auth.md", mode="text")["concept_id"]
th = router.ingest("thoughts", thoughts="Session decided X because Y",
                   topic="auth-refactor")["concept_id"]

# Search: hybrid (default), hub-blended, model-free PPR, cross-encoder
hits   = router.search("session auth decisions", limit=5)
hubbed = router.search("session auth decisions", rank="hub")
cold   = router.search("auth refactor", rank="ppr")
ranked = router.search("auth refactor", rank="cross")

# Read: full shapes, or a token-budgeted section list
doc     = router.read("auth", include="body")
reading = router.read("auth", include="context", max_tokens=1500)

# Image assets are first-class read ops
imgs = router.list_images(cid)
row = router.get_image(imgs[0]["id"])

# Maintain: drift, health, links
print(router.diff(Path("kb/"))["identical"])    # differs -> DIFF_DIFFERENT on err.data
print(router.doctor()["report"]["score"])       # 0-100
print(router.doctor(stale_days=365, fix=True))
print(router.repair_links())                    # {"repaired": n}

# Export: OKF bundle or Obsidian vault
router.export_bundle(Path("out-okf/"))
router.export_bundle(Path("out-vault/"), flavor="obsidian")

router.close()
```

The supported Python surface is documented in
[`docs/python-binding.md`](docs/python-binding.md). Internal modules
(`okfgraph.components.*`, `okfgraph.ops.*`) are intentionally gone; use the
router, the CLI or MCP.

### Ingestion kinds

| Kind | Entry point | Notes |
|---|---|---|
| `md` | `router.ingest("md", md_path=…, concept_id?, title?, description?, tags?, mode?) -> {"concept_id","chunk_count","image_count","skipped_image_count","lint_issues",…}` | mordant-linted, report-only (the source file is never rewritten); frontmatter wins over overrides; skipped pictures (outside bundle root, missing, unsupported path) are counted in `skipped_image_count` and listed in `warnings` |
| `pdf` | `router.ingest("pdf", pdf_path=…, routing_mode?, extract_images?, render_dpi?, min_figure_area_pts?, append_unreferenced_images?, auto_import?, output_dir?) -> {"concept_ids","page_count","md_path","image_dir","report",…}` | bundled converter; auto-imports by default (`auto_import=False` converts only); `report` carries bobine's status, per-path page counts and page issues, and degraded runs / issues surface in `warnings` |
| `thoughts` | `router.ingest("thoughts", thoughts=…, topic=…, concept_id?, tags?) -> {"concept_id","topic","chunk_count",…}` | persist session reasoning under `thoughts/<topic>/<ts>_<id>` |
| `bib` | `router.ingest("bib", bib_path=…, tags?) -> {"concept_ids","entry_count","skipped_entries",…}` | one `reference` concept per `@entry` as `refs/<key>`; malformed entries are reported per entry, never fatal |
| `image` | `router.ingest("image", image_path=…, caption?, concept_id?, title?, description?, tags?, type?, folder?, extra?, materialize?, mode?) -> {"concept_id","asset_id","file_name","mime_type","route","image_count","chunk_count",…}` | one png/jpeg/gif/webp file — or a directory (no recursion; unsupported entries in `skipped`) — becomes one concept per image. Format is read from the bytes; the bytes are copied to `<bundle_root>/_assets/<sha256-prefix>.<ext>` and referenced as `okf-asset://<id>`, so a shared image is one row. `mode=text` captions it, `optional`/`omni` uses the paired vision lane; a directory refuses per-file `concept_id`/`title`/`caption` and returns `{images, skipped}` |

Params that belong to another kind are refused (`BAD_VALUE` naming them), not
silently dropped. `okf ingest --kind image --image-path F|DIR [--caption TEXT]
[--folder DIR] [--materialize]` is the CLI form. `okf ingest --kind pdf
--pdf-path A.pdf B.docx` (or a folder or a `*.pdf` pattern) converts a batch
with one warm converter and reports each file.

`reembed` is image-aware too. `--images strict` (the default) leaves vision
rows alone when their pinned partner still matches the configured text model,
reports the two encodings a graph may hold, and refuses before dropping an
index if the rows would become unreachable; `--images reembed` re-encodes
vision rows with the configured paired vision lane (ingest `mode=optional` or
`omni`); `--images demote` re-encodes every image row from its caption and
leaves it on the text route (ingest `mode=text`). A dry run reports the plan,
counts, reason and options under `images`.

Frontmatter that matters: `title`, `type`, `tags`, `aliases: [...]`,
`id:` (stable identity, preserved as `uid`, written back on export),
`reviewed: true` (immune to `doctor --fix`). Credentials in `resource:` URIs
are stripped to `***@` at parse time. Rule of thumb: thoughts > md > pdf —
reasoning you already hold beats re-extracting it from files.

---

## CLI reference

The native `okf` binary exposes the full 29-command oracle surface, plus the Rust-only `settings`. Global
flags (`--db-path`, `--bundle-root`, `--embedding-dim`, `--model-id`,
`--max-length`, …) are documented once in `okf --help`, accepted before or
after the command, and usually live in `okfgraph.toml`.

| What | Set by | Default |
|---|---|---|
| database | `--db-path`, `OKFGRAPH_DB_PATH`, `[database] db_path` | `.okfgraph/okfgraph.db` in the current directory (`okf-mcp` requires one) |
| bundle root | `--bundle-root`, `OKFGRAPH_BUNDLE_ROOT`, `bundle_root` | `.` for the CLI; the database parent for `okf serve`/MCP |
| config file | — | `okfgraph.toml` in the current directory, else in the bundle root, else the user config dir (first found wins) |

Precedence is flag > environment > `okfgraph.toml` > default. `OKFRouter` and
`okf` create a missing database and parent directories; a read-only Rust store
refuses one. Every command accepts `--json`: human output by default, the
envelope `{ok, op, data, warnings, error}` on stdout with `--json`. Results go
to stdout and logs to stderr (`-q` silences logs, never results). Failures
print `[ERROR] CODE: message (remedy)` on stderr and exit 0 ok / 1
state·outcome / 2 usage. Outcomes (`lint` errors, `diff` differences,
`doctor --strict` findings) still render their report before exiting 1.

Concurrency: one process per database file. Writers take an inter-process
`<db>.lock` compatible with Python `fasteners` (300 s timeout); a live
`okf serve` serializes ops, jobs and MCP through one owner lock, and CLI/MCP
calls borrow that owner unless `OKFGRAPH_NO_SERVER=1`. `DB_LOCKED` means the
database is held elsewhere — query through the owner instead.

Unexpected failures (`INTERNAL`) write a redacted traceback report with argv,
versions and platform to `OKF_CRASH_DIR` or the platform state directory
(newest 20 kept). The final error line names the file, and `--json` carries it
in `error.fields.crash_report`.

| Command | Description |
|---|---|
| `okf search QUERY [--target concepts\|chunks\|images] [--rank none\|hub\|ppr\|cross] [--retrieval hybrid\|vector\|keyword] [--expand] [--hub-rerank]` | Concepts (RRF hybrid), chunks, images; `--rank ppr` is model-free, `--retrieval keyword` needs no embedder |
| `okf read ID [--include body\|chunks\|document\|context] [--max-tokens N]` | Full shapes uncapped; budgeted section list with `--max-tokens` |
| `okf traverse [ID] [--relationship CONTAINS\|LINKS_TO\|PART_OF\|INCLUDES_ASSET] [--direction …] [--target ID]` | Relationships, directory listing (empty ID = root), shortest path via `--target` |
| `okf ingest --kind md\|pdf\|thoughts\|bib\|image …` | `--md-path`, `--pdf-path FILE\|DIR\|PATTERN...`, `--thoughts --topic`, `--bib-path`, `--image-path FILE\|DIR [--caption TEXT]` |
| `okf export --all\|--concept-id ID --output-dir DIR [--flavor okf\|obsidian]` | Bundle or single-concept export |
| `okf images CONCEPT_ID` / `okf image ASSET_ID [--output-path F]` | Image metadata; `image` also returns bytes |
| `okf diff [OLD] [NEW] [--json]` | Snapshot (two dirs, no model) or drift (graph vs dir) |
| `okf lint [DIR] [--json]` | Pre-import gate (no DB, no model) |
| `okf doctor [--fix] [--strict] [--stale-days N] [--cache-dir DIR] [--json]` | Score + findings; `--fix` repairs safely, `--strict` exits 1 on any finding |
| `okf import [FILE...] [--all] [--prune-missing] [--mode text] [--force]` | Delta-aware import; TOML `[[roots]]` or `--root ALIAS=PATH` add named roots; `--bundle-path DIR` pins one tree |
| `okf produce --from sqlite --source DB --output-dir DIR` | Generate a bundle from SQLite; lint pre-flighted, CLI-only |
| `okf detach [--bundle-path DIR] [--no-verify] [--force]` | End the mirror: the DB becomes the artifact |
| `okf serve --listen HOST:PORT\|unix:///PATH [--mode full\|session]` | One owner for HTTP ops, jobs and `/mcp`; writes `<db>.serve.json`. `--mode session` serves only the 37 session ops plus `ping` and `status` |
| `okf init`, `okf model-info`, `okf shell`, `okf reindex`, `okf reembed [--dry-run] [--images strict\|reembed\|demote]`, `okf broken-links`, `okf repair-links`, `okf retitle-thoughts`, `okf deleted-*`, `okf delete ID`, `okf update`, `okf supersede`, `okf setup` | Setup, cache inspection, REPL, index rebuild, link/thought/soft-delete maintenance, frontmatter writes, skills and extensions |

Only commands that embed text (`search` except `--rank ppr`, `import`,
`ingest`) load the model; `read`, `traverse`, `lint`, `diff`, `doctor` and
`export` never do. Batch searches, use `okf shell` for a warm session, and
reach for `--rank ppr` for topic queries in cold sessions. With `okf serve`
running, every `okf` call reuses the server's loaded model.

Omit `--bundle-root` entirely for file-free mode: thoughts ingest, search,
read, traverse, doctor and export work from the DB alone (file-side ops fail
fast naming the missing root).

---

## HTTP and MCP

Run one owner process per database:

```bash
okf serve --listen 127.0.0.1:8765                 # TCP
okf serve --port 0                               # 127.0.0.1, a free port
okf serve --listen unix:///tmp/okfgraph.sock     # POSIX UDS
okf --settings lanes.json serve --port 0         # settings from a JSON file
```

It exposes:

- `GET /health`, `GET /ops`, `POST /ops/<op>`
- `POST /jobs`, `GET /jobs`, `GET /jobs/<id>`, `GET /jobs/<id>/events`
  (Server-Sent Events), cancel
- `POST /leases`, renew and release; `POST /admin/shutdown`
- `/mcp` with all 11 annotated MCP tools

### Canette and session mode

A workspace's session database (`<workspace>/.silk/session.okf`) only needs
the 37 session ops (transcript, blob, plan, history and session
export/import). Two ways to serve exactly that surface from this repository:

```bash
okf serve --mode session --db-path .silk/session.okf --port 0 --idle-exit 300
canette --db-path .silk/session.okf --port 0 --idle-exit 300
```

- `--mode full` (the default) is unchanged: every `okf-ops/1` op, jobs and
  `/mcp`. `--mode session` accepts the 37 session ops plus the control ops
  `ping` and `status`, and the lease/shutdown endpoints; any other op is
  refused with a structured `FEATURE_DISABLED` error on the same `okf-ops/1`
  envelope naming session mode (`fields.mode = "session"`). No model is ever
  loaded in session mode.
- `canette` is a binary target from this package (`[[bin]]` with
  `required-features = ["server"]`) that defaults to and only accepts session
  mode. Build it lean:

```bash
cargo build --release --no-default-features --features server --bin canette
cargo tree -p okfgraph --no-default-features --features server   # no ort, image or rusqlite
```

- It shares the server core: the same `<db>.lock` locking, leases,
  `--idle-exit`, discovery record (`<db>.serve.json`), HTTP loop, BLAKE3 blob
  store and checkpoint policy as `okf serve`. `/health` in session mode adds
  `mode: "session"` and lists the accepted ops (`37 + ping + status`).
- Size and cold-start numbers against `okf` are recorded in
  [`CHANGELOG.md`](CHANGELOG.md) under 0.21.0.

Since 0.18 every route but `GET /health` wants the bearer token `okf serve`
writes to `<db>.serve.token` (readable only by its user; the discovery record
names it), and only loopback `Host`s are answered. `--no-auth` and
`--allow-remote` opt out; `--idle-exit SECONDS` stops an owner nobody holds a
lease on. See `docs/quickref.md`.

`/health` names the op contract (`okf-ops/1`), version, built features, the op
catalog and, per lane, the graph's pinned vector space next to the loaded
engine's (`pins`). The discovery file `<db>.serve.json` is written atomically
once the database is locked; a database another process holds makes `okf
serve` exit 3 with one JSON line naming the holder. `okf settings --schema`
prints the JSON Schema of every setting.

Jobs are in-memory and non-durable. `reembed`, `import_files`,
`import_bundle`, `sync`, `produce`, `reindex` and `export_bundle` run as jobs
(`JOB_OPS`), one at a time; writes over `/ops` are busy (409) meanwhile.
Every HTTP op, job and MCP tool shares one owner lock.

The public `OKFClient` is stdlib-only (`http://host:port` or
`unix:///absolute/path`):

```python
from okfgraph import OKFClient, connect, token_for

client = connect("kb.db")  # finds the owner and its token
client = client or OKFClient("http://127.0.0.1:8765", token=token_for("kb.db"))
client.health()
client.search("retrieval", limit=5)
```

`okf-mcp` serves MCP over stdio, or proxies through a live owner:

```bash
okf-mcp                                   # stdio, direct DB
okf-mcp --connect http://127.0.0.1:8765   # proxy through owner
```

The MCP server needs a stable database: `--db-path`, `OKFGRAPH_DB_PATH` or
`[database] db_path`. It refuses to boot without one (`CONFIG_INVALID`)
because a temp dir means amnesia every session. Every tool returns the result
envelope; failures set `isError: true` with the error envelope as text.

| Tool | Routing |
|---|---|
| `search(query, target?, rank?, …)` | `concepts` = open questions; `chunks` = exact passages; `images` = assets; `rank=ppr` = model-free |
| `read(concept_id, include?, max_tokens?)` | Full shapes, or a budgeted section list |
| `traverse(start_id, relationship?, direction?, target?, …)` | Walk edges, list dirs, connect two concepts |
| `ingest(kind, …)` | `md` / `pdf` / `thoughts` / `bib` / `image` with per-kind params |
| `export_bundle(output_dir, …, flavor?)` | `okf` or `obsidian` |
| `export_concept(concept_id, output_dir, flavor?)` | Single concept |
| `list_images(concept_id)` / `get_image(asset_id)` | Asset metadata; `get_image` adds base64 `data` |
| `update(concept_id, …)` / `supersede(old_id, new_id)` / `delete(concept_id, …)` | Frontmatter writes and soft delete |

### Skills

Harness-neutral skill sources live in `src/cli/skills/` and ship in the wheel.
`okf setup skills` copies them to `.claude/skills/<name>/SKILL.md`; `--to DIR`
targets another harness and `--skill NAME` (repeatable) picks some.

- **`okfgraph-mcp`** — finding knowledge via MCP tools.
- **`okfgraph-cli`** — the same graph through `okf` commands.
- **`okfgraph-ingest`** — feeding discipline: what to store, which kind,
  converter modes, wikilink/alias conventions.

---

## Architecture

```
src/                     Rust core (all business logic)
  store/                 v12 Ladybug schema, migration, one owned connection, write lock
  embed/                 native and external embed/rerank/vision lanes
  search/                hybrid RRF/PPR, filters, expansion, budget
  ingest/                import, delta, links, export, doctor, images
  session/               transcripts, plans, run history, session export/import
  ops/                   the public 85-op router
  cli/, server/, mcp/    feature-gated adapters (also native binaries)
  util/                  paths, hashing, SSRF, extension checks, crash reports
bindings/python/         PyO3 adapter, no business logic
python/okfgraph/         pure-Python public facade
addons/pdf/              native converter crate, bundled into the wheel
parity/                  tag-based Python 0.15 oracle and differential gates
```

Key design decisions:

- **One owner per database.** `okf serve`, stdio MCP and direct CLI use share
  one router; the discovery file `<db>.serve.json` is verified against
  `GET /health` before a borrowed owner is used.
- **Rust-only core, fail-fast.** No Python fallback and no mixed core in one
  process; a mid-run stack switch would silently mix vector spaces in one
  index.
- **Lazy sessions.** Router construction never downloads a model; the first
  encode opens the session once. PPR search, budgeted reads, diff and doctor
  stay cold.
- **Transactional ingest.** Vectors are encoded before any destructive delete,
  then one write transaction replaces the concept, chunks, links and ledger
  rows.
- **Pinned runtime.** `onnxruntime==1.31.1` shared by the core and the bundled
  converter; `ORT_DYLIB_PATH` overrides discovery.
- **Deterministic by construction.** Sorted traversal, fixed PPR constants and
  accumulation order, checked-in goldens for chunking, frontmatter, search,
  diff, doctor and export.
- **Bundle is source of truth, graph is the index.** Edit Markdown, re-import;
  verify ingests by searching, since empty `[]` proves wiring while errors
  prove broken setup.

---

## API reference (`OKFRouter` ops)

The facade delegates every op to the native core. Failures raise
`OKFError(code, message, fields?, remedy?)` with the same closed code set as
0.15; outcome errors (`DIFF_DIFFERENT`, `DOCTOR_FINDINGS`, `LINT_ERRORS`)
carry the report on `err.data`. A passed param the chosen path ignores is
refused with `BAD_VALUE` naming it.

Read-oriented (13, plus 11 provenance/annotation/code-entity reads in 0.19 and 17 session reads in 0.20):

| Op | Description |
|---|---|
| `search(query, target?, limit?, rank?, retrieval?, filters…, rerank?)` | RRF hybrid, or one signal with `retrieval=vector\|keyword` (`keyword` needs no embedder); `hub` blends authority, `ppr` is model-free, `cross` reorders by the cross-encoder; chunk collapse, expansion, budgets, `where`/tag/time/`near_id` filters |
| `read(concept_id, include?, max_tokens?)` | Body / chunks / document / context, or a budgeted section list |
| `traverse(start_id, relationship?, direction?, depth?, target?, max_path_length?, link_kinds?)` | Walk `relationship` edges (default `CONTAINS`; `LINKS_TO` for links), list (empty id = root), shortest path over any edge |
| `embed(texts, task?, dim?)` | Embed with the graph's pinned encoder |
| `doctor(stale_days?, fix?, strict?, cache_dir?)` | Scored findings; `strict` raises `DOCTOR_FINDINGS` |
| `pin_info()` / `lanes()` | Pins and active embed/rerank/vision lanes |
| `list_broken_links()` / `list_deleted()` / `list_images()` / `list_directory()` | Maintenance listings |
| `get_image(asset_id)` / `get_by_id(concept_id)` | One asset (bytes + base64) or one concept |
| `provenance_verify_chain(repo)` / `provenance_edit_history(repo, ...)` / `provenance_agent_blame(repo, canonical_id)` | Verify the BLAKE3 `EditEvent` chain, list history, or read latest per-file blame |
| `annotations_on(repo, about)` / `annotations_comments_on(repo, about)` / `annotations_open_items(repo, scope?)` / `annotations_versions(repo, id)` / `annotations_export(repo)` / `annotations_enrich(repo, canonical_ids)` | Live annotations/comments, open task items, revision history, v1 export and batched enrichment (`annotations`, `comments`, `open_items`, `recent_edits`) |
| `code_entities_search(repo, vector, k?)` / `code_entities_embedding_pins(repo)` | HNSW search over repo-scoped `CodeEntity` vectors and its consumer-set pins |
| `blob_get` / `transcript_head` / `transcript_entry` / `transcript_path` / `transcript_context` / `transcript_list` | Session blobs and append-only transcripts; `as_of` reads past heads, `transcript_context` returns the model-facing window |
| `plan_get` / `plan_revisions` / `history_run` / `history_runs` / `history_turns` / `history_compactions` / `history_touched` / `history_used` / `history_recall` / `session_stats` / `session_export` | Revisioned plans, run history with full-text recall, and whole-session stats/export (`okfgraph.session.v1`) |

Write/ingest (17, plus 7 provenance/annotation/code-entity writes in 0.19 and 20 session writes in 0.20):

| Op | Description |
|---|---|
| `ingest(kind, …)` / `import_file(path, …)` / `import_files(paths, …)` / `import_bundle(path?, …, prune_missing?, rebuild?)` | Import paths; `rebuild` = `auto\|defer\|force` |
| `sync(producer, source?, output_dir?, prefix?, rebuild?)` | Incremental producer run with a stored cursor |
| `update(concept_id, …)` / `supersede(old_id, new_id)` | Edit frontmatter, then import |
| `delete(concept_id, remove_file?)` / `recover_deleted(id)` / `purge_deleted(older_than?)` | Soft delete, 24-hour recovery, purge |
| `detach(bundle_path?, verify?, force?)` | End or refuse the mirror |
| `repair_links()` | Re-point broken links |
| `export_bundle(output_dir, …, flavor?)` / `export_concept(concept_id, output_dir, flavor?)` | OKF or Obsidian |
| `diff(old?, new?)` / `reindex(if_dirty?)` / `reembed(dry_run?, images?)` | Drift, index rebuild, re-encode under the configured engine; `images` = `strict` (default) / `reembed` / `demote` |
| `provenance_record_edit(repo, events, head?)` / `provenance_record_commit(repo, sha, ...)` | Append atomic `EditEvent` batches (lazy HEAD closure included) or close live events at a commit |
| `annotations_create(repo, kind, about, body)` / `annotations_revise(repo, id, body)` / `annotations_retire(repo, id)` / `annotations_import(repo, document, on_conflict?)` | Linted annotation/comment writes, revisions, retirement and validate-before-write v1 import (`skip` or `replace`) |
| `code_entities_upsert_embeddings(repo, model, preprocess_version, items, precision?)` | Deduplicated, dimension/key/pin-checked `CodeEntity` vector upsert |
| `blob_put` / `transcript_create` / `transcript_fork` / `transcript_append` / `transcript_compact` / `transcript_rewind` / `transcript_redact` | Session blob and transcript writes; a stale `expected_seq` refuses with `REVISION_CONFLICT` |
| `plan_start` / `task_add` / `task_update` / `task_complete` / `task_rescope` / `goal_revise` / `task_claim` | Revisioned plan writes; conflicts return `status: "conflict"` as data; `task_claim` has one winner |
| `history_run_start` / `history_turn_append` / `history_run_finish` / `history_compact` / `history_reap` / `session_import` | Run history writes, crash reaping, and validate-before-write session import into an empty session store |

---

## Compatibility and migration

- v11 databases migrate to schema v12 automatically on the first writable
  open (`okf serve`, CLI/MCP owner or `Store::open_writable`); a v10 graph
  runs both migrations in one open. The migrations are idempotent, leave
  earlier data intact, and record the source schema and time in `MetaText`
  (`provenance.migrated_from`/`migrated_at` for v10 → v11, which `okf doctor`
  reports; `session.migrated_from`/`migrated_at` for v11 → v12).
- A read-only open of an unmigrated v10 or v11 database refuses with
  `CONFIG_INVALID` and a remedy naming `okf serve`; run the writable owner once
  to migrate. Older or schema-less databases and newer-than-v12 databases are
  refused.
- `code_entities_embedding_pins` reports the consumer-set model, preprocess
  version, dimension and precision of each repo's shared `CodeEntity` vector
  space; mixed-space searches are refused. Explicit `int8` on CPU is honored
  when the model registry ships a measured artifact, and an unavailable
  explicit precision refuses instead of falling back to FP32; generic
  `precision = "auto"` is unchanged. Each database owner sets `model_id`,
  `embedding_dim`, `precision` and `device` for its own graph through the
  existing settings; no consumer-specific model or precision is a global
  default.
- A 0.17 client that calls a 0.18 `okf serve` directly gets 401
  `AUTH_REQUIRED` on every route but `GET /health`; it cannot read the token
  file. Use a 0.18 client's `connect`, pass the token, or run the owner with
  `--no-auth`.
- 0.17's first open upgrades a graph's ladybug storage (49 → 53). After that,
  0.16 and Python 0.15 cannot open it; back it up first.
- Do not run a Python 0.15 core and the Rust core in one process. The
  `<db>.lock` protocol excludes writers across both.
- The public Python API, settings constants, models, errors, console scripts
  and module entry shims are preserved. `okfgraph.components.*` and
  `okfgraph.ops.*` are removed.
- A source build without the bundled converter returns `CONVERSION_FAILED`
  with the install hint; Python 0.15 returned a raw `INTERNAL`.
- See [`docs/migration-guide.md`](docs/migration-guide.md) before cutover.

---

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-features --all-targets -- -D warnings
cargo test --workspace --all-features --lib
cargo test -p okfgraph --no-default-features --lib
cargo test -p okfgraph --no-default-features --test fuzz_robustness
cargo deny check
python bindings/python/build_wheel.py --profile dev
```

The differential matrix uses the frozen `python-oracle-0.15.0` git tag, not a
root Python package:

```bash
python parity/tools/run_matrix.py --pdf-plugin target/debug/okfgraph_pdf.dll
python parity/tools/check_coverage.py
python parity/tools/check_perf_bench.py
```

Hosted CI is a build/smoke gate. The full GPU parity suite and paired
performance benchmark are a documented manual release gate; see
[`docs/release-gate.md`](docs/release-gate.md).

---

## Project structure

```text
src/                     Rust core and native binaries
  bin/okf.rs             CLI entry point
  bin/okf-mcp.rs         MCP entry point
bindings/python/         PyO3 binding (no business logic)
python/okfgraph/         public Python facade, client, models, errors
addons/pdf/              native PDF/Office converter crate
parity/                  oracle worktree, corpus, scenarios, gate tools
docs/                    current docs, historical 0.15 records, release gates
```

---

## Requirements

- Rust 1.88+ to build from source; Python 3.12–3.14 for the wheel.
- LadybugDB 0.23 (`lbug =0.23.1`, core 0.23.1; statically linked; storage
  and extensions move with the minor version).
- Exactly one ORT provider: `okfgraph[cpu]` or `okfgraph[gpu]`; shared by the
  core and the bundled converter via `ORT_DYLIB_PATH`.
- No torch, transformers, optimum or Python PDF stack anywhere.
- The crates.io package targets Linux and macOS Rust builds. The core's `store`
  build no longer enables tokenizers' `esaxx_fast` C++ helper, avoiding the
  static MSVC CRT mismatch on Windows. The separate `okfgraph-pdf` plugin
  build still enables `esaxx_fast` through bobine, so building the plugin from
  this repository uses the vendored `esaxx-rs` patch to keep the MSVC CRT
  compatible with Ladybug's prebuilt archive; wheel users are unaffected. Any
  build with `store` needs `LBUG_VERSION=0.23.1` (this
  repository sets it in `.cargo/config.toml`), and Windows needs
  `CXXFLAGS_x86_64_pc_windows_msvc=-DNOMINMAX`. The `client` build links no
  ladybug and needs neither.

### Upgrading ladybug (0.23, okfgraph 0.17)

okfgraph 0.17 links ladybug 0.23 (crate `lbug` 0.23.1, core 0.23.1). The
first open of a graph rewrites its storage version (49 → 53). **This is
one-way:** okfgraph 0.16 and the Python 0.15 install (both on ladybug 0.22)
can no longer open that file afterwards. Back up each graph file (`kb.db`
plus `kb.db.wal` if present) and stop every older `okf`/`okf-mcp` on that
graph first. The extension note below applies again: 0.23 fetches its own
`vector` and `fts` builds on the first open.

Building okfgraph from crates.io on Windows needs two environment variables
that this repository sets in `.cargo/config.toml`: `LBUG_VERSION=0.23.1`
(otherwise lbug downloads whatever core is latest) and
`CXXFLAGS_x86_64_pc_windows_msvc=-DNOMINMAX` (lbug 0.23.1's C++ shim
fails under MSVC without it).

### Upgrading ladybug (0.22.1)

The first open of a graph under ladybug 0.22 rewrites its storage version
(47 → 49). **This is one-way:** a Python 0.15 install still on ladybug 0.21.2
can no longer open that file afterwards. Before upgrading, back up each graph
file (`kb.db` plus `kb.db.wal` if present) and stop every old process on that
graph.

Ladybug fetches its `vector` and `fts` extensions per version into
`~/.lbdb/extension/<version>/`. An existing graph needs them at open time, so
the first open after the upgrade installs them; offline, it fails with
`SEARCH_UNAVAILABLE` until one online open has cached them. `okf setup
extensions --from DIR` fills an offline directory.

---

## Model licences

okfgraph's **code** is Apache-2.0 OR MIT. The **model weights** it downloads
at runtime are not part of this repository and carry their own licences.
Check them before any commercial use.

| Used for | Model (Hugging Face repo) | Fetched by | Licence |
|---|---|---|---|
| Text embeddings (default) | `google/embeddinggemma-2` (`onnx-community/embeddinggemma-2-ONNX` fp32; fp16 mirror) | embroider | Apache-2.0 |
| Text embeddings (Jina v5) | `jinaai/jina-embeddings-v5-text-small-retrieval` / `-nano-retrieval` | embroider | CC BY-NC 4.0 — check before commercial use |
| Image embeddings (gemma slot) | `onnx-community/embeddinggemma-2-vision` | embroider | Apache-2.0 |
| Image embeddings (Jina slot) | `opticsWolf/jina-embeddings-v5-omni-nano-retrieval-onnx` | embroider | CC BY-NC 4.0 |
| PDF layout | `wybxc/DocLayout-YOLO-DocStructBench-onnx` | bobine | Apache-2.0 |
| PDF OCR det/rec | `SWHL/RapidOCR` (PP-OCRv4) | bobine | Apache-2.0 |
| PDF tables | `opendatalab/PDF-Extract-Kit-1.0` (`SlanetPlus`) | bobine | repo declares AGPL-3.0 |
| PDF formulas | `OleehyO/TexTeller` | bobine | Apache-2.0 |

- **Every Jina v5 model is non-commercial (CC BY-NC 4.0).** okfgraph cannot
  embed anything without a model, so commercial use requires a commercial
  licence from Jina AI (see the model cards).
- **PDF tables:** bobine fetches SLANet-plus from a repository whose card
  declares AGPL-3.0. Weights are downloaded, never redistributed; review
  before redistributing a service built on the PDF converter.
- Licences are as declared in each repository's model card when checked. The
  model cards are authoritative and can change. This table is a pointer, not
  legal advice.

---

## License

The code is licensed Apache-2.0 OR MIT (see [`LICENSE`](LICENSE),
[`LICENSES`](LICENSES), and [`docs/license-review.md`](docs/license-review.md)).
Downloaded model weights are licensed separately; see
[Model licences](#model-licences).
