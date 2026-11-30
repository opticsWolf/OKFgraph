#!/usr/bin/env python3
"""Smoke `okf --version --json` on a release binary (OKF-10).

The release job runs this on the binary it just built; anyone who downloads an
asset can run it too::

    python scripts/check_binary_version.py okf

It checks the five keys Silk reads before it uses a binary it found on `PATH`:
`version`, `contract`, `features`, `ort`, `lbug`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

KEYS = ["version", "contract", "features", "ort", "lbug"]
CONTRACT = "okf-ops/1"
# What the release asset is built with (`.github/workflows/release.yml`).
REQUIRED_FEATURES = {"embed", "external", "vision", "pdf", "producer-sqlite"}


def binary(argument: str) -> Path:
    for candidate in (Path(argument), Path(argument + ".exe")):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"no binary at {argument}")


def main(argv: list[str]) -> int:
    path = binary(argv[1] if len(argv) > 1 else "okf")
    done = subprocess.run(
        [str(path), "--version", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(done.stdout)
    assert list(report) == KEYS, f"keys {list(report)} != {KEYS}"
    assert report["contract"] == CONTRACT, f"contract {report['contract']} != {CONTRACT}"
    assert isinstance(report["version"], str) and report["version"], "no version"
    assert isinstance(report["features"], list), f"features {report['features']}"
    missing = REQUIRED_FEATURES - set(report["features"])
    assert not missing, f"features missing {sorted(missing)}"
    assert isinstance(report["ort"], str), f"ort {report['ort']} (no `embed` in this build?)"
    assert isinstance(report["lbug"], str), f"lbug {report['lbug']} (no `store` in this build?)"
    print(
        f"ok  {path}: okfgraph {report['version']} {report['contract']} "
        f"features={','.join(report['features'])} "
        f"ort={report['ort']} lbug={report['lbug']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
