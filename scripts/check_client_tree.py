"""OKF-1 acceptance: the client-only build links nothing heavy.

Weave and Silk build okfgraph with ``default-features = false,
features = ["client"]`` inside a GUI process. That build must not pull in
the graph database, a second SQLite, ONNX Runtime, the PDF engine, the
image codecs or the HTTP server. Run from the repository root:

    python scripts/check_client_tree.py
"""

from __future__ import annotations

import subprocess
import sys

FEATURE_SETS = ["client", ""]
# embroider itself is allowed: `meta` reads its registry (OKF-2), built with
# only the `registry` feature, so its runtime crates must stay out.
BANNED = ["lbug", "rusqlite", "libsqlite3-sys", "ort", "tokenizers", "hf-hub", "ndarray",
          "bobine", "image", "axum"]


def crates(features: str) -> set[str]:
    cmd = ["cargo", "tree", "-p", "okfgraph", "--no-default-features", "-e", "normal",
           "--prefix", "none", "--format", "{p}"]
    if features:
        cmd += ["--features", features]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return {line.split()[0] for line in out.splitlines() if line.strip()}


def main() -> int:
    failed = False
    for features in FEATURE_SETS:
        found = sorted(crates(features) & set(BANNED))
        label = features or "(meta only)"
        if found:
            failed = True
            print(f"{label}: links {', '.join(found)}")
        else:
            print(f"{label}: none of {', '.join(BANNED)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
