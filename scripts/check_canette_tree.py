"""Canette acceptance (0.21, M1b): the session-only server links nothing heavy.

`canette` is built from okfgraph with `--no-default-features --features server`
(no embed, vision, external or producer-sqlite). That build keeps the graph
database (the session tables are schema v12) but must have no ONNX Runtime,
image codecs, SQLite or bobine in its dependency tree. Run from the repository
root::

    python scripts/check_canette_tree.py
"""

from __future__ import annotations

import subprocess
import sys

BANNED = ["ort", "image", "rusqlite", "libsqlite3-sys", "bobine", "tokenizers",
          "hf-hub", "ndarray"]


def crates() -> set[str]:
    cmd = ["cargo", "tree", "-p", "okfgraph", "--no-default-features",
           "--features", "server", "-e", "normal", "--prefix", "none",
           "--format", "{p}"]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return {line.split()[0] for line in out.splitlines() if line.strip()}


def main() -> int:
    found = sorted(crates() & set(BANNED))
    if found:
        print(f"canette (server only): links {', '.join(found)}")
        return 1
    print(f"canette (server only): none of {', '.join(BANNED)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
