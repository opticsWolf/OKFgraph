OKFgraph standalone binaries
============================

This archive holds the `okf` command line tool, the `okf-mcp` MCP server and
the `canette` session-only server for one platform, built from the release
tag named in the archive file name.

Contents
--------
  okf / okf.exe                      the CLI (30 verbs, `okf serve`, jobs)
  okf-mcp / okf-mcp.exe              the MCP server (stdio, or `--connect`)
  canette / canette.exe              the lean session-only server (`server`
                                     feature alone: no ONNX Runtime, image
                                     codecs or SQLite)
  okfgraph_pdf.dll / libokfgraph_pdf.*   the PDF and Office converter plugin
  README.txt                         this file
  LICENSE, Apache-2.0.txt, MIT.txt   licences
  lib/                               ONNX Runtime is NOT here (see below);
                                     on macOS this holds OpenSSL 3
  libssl-3-x64.dll, libcrypto-3-x64.dll,
  vcruntime140.dll, vcruntime140_1.dll,
  msvcp140.dll                       Windows only, next to the binaries

Quick start
-----------
  ./okf --version --json
  ./okf init --db-path graph.db --embedding-dim 512
  ./okf import --all --bundle-root ./notes --db-path graph.db
  ./okf search --db-path graph.db "how does retrieval work?"
  ./okf serve --listen 127.0.0.1:8765
  ./canette --db-path .silk/session.okf --port 0 --idle-exit 300

Canette and `okf serve --mode session`
-------------------------------------
`canette` is the lean session-only server: the same server core as `okf
serve`, in `--mode session` as its default and only mode. Use it for a
workspace's `.silk/session.okf` (D3).
It serves the 37 session ops (transcript, blob, plan, history, session
export/import) plus `ping`, `status` and the lease endpoints; any graph op is
refused with a structured `FEATURE_DISABLED` error naming session mode. The
contract stays `okf-ops/1`. Locking (`<db>.lock`), leases, `--idle-exit`, the
HTTP loop and the BLAKE3 blob store are shared code with `okf serve`.

`okf serve --mode session` takes the same flags as `okf serve` plus
`--mode session` (default `--mode full`); its default behaviour is unchanged.
No model is ever loaded in session mode. `canette` accepts `--db-path`,
`--settings`, `--listen`/`--port`, `--no-auth`, `--allow-remote`,
`--idle-exit` and `--version [--json]`.

Keep `okfgraph_pdf` next to the binaries: PDF and Office conversion loads it
from the executable's own directory. Without it, PDF import answers
CONVERSION_FAILED with an install hint and everything else keeps working.

ONNX Runtime
------------
Embeddings, rerank and image ingests run on ONNX Runtime, which is loaded
dynamically and not shipped here, so one build serves CPU, CUDA and DirectML.
These builds expect ONNX Runtime 1.31.1, the release `okf --version --json`
reports as `ort`. Any 1.27 or newer loads. Install one of:

  pip install onnxruntime==1.31.1           # CPU
  pip install "onnxruntime-gpu[cuda,cudnn]==1.31.1"   # NVIDIA GPU

Then point the loader at it, or let the crate find a pip install:

  ORT_DYLIB_PATH=/path/to/onnxruntime/capi/libonnxruntime.so ./okf ...
  ORT_DYLIB_PATH=C:\...\site-packages\onnxruntime\capi\onnxruntime.dll okf ...

On Windows a stale `C:\Windows\System32\onnxruntime.dll` (1.17) is found
before anything else and fails with a version error; set ORT_DYLIB_PATH.

Platform notes
--------------
  Windows x64   needs no other install: OpenSSL 3 and the MSVC C/C++ runtime
                (MSVCP140, VCRUNTIME140) travel next to the binaries.
  Linux x64     built on Ubuntu 24.04, so it needs glibc 2.39 or newer and a
                system OpenSSL 3 (`libssl.so.3`).
  macOS arm64   needs macOS 13.3 or newer; OpenSSL 3 is in `lib/` and found
                through `@loader_path`, so no Homebrew install is required.

Verification
------------
  sha256sum -c okfgraph-<version>-<target>.tar.gz.sha256
  # or, from the release's SHA256SUMS:
  sha256sum -c SHA256SUMS --ignore-missing

`okf --version --json` prints
`{version, contract, features, ort, lbug}` so a program can check the binary
before it runs it. `contract` is the op contract (`okf-ops/1`).

Not a package: these archives install no man pages and no shell completion.
`okf --help`, `docs/quickref.md` and `okf settings --schema` are the reference.
