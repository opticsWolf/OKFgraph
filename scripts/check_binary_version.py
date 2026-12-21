#!/usr/bin/env python3
"""Smoke `okf --version --json` on a release binary (OKF-10).

The release job runs this on the binary it just built; anyone who downloads an
asset can run it too::

    python scripts/check_binary_version.py okf
    python scripts/check_binary_version.py okf --expect-version 0.21.0
    python scripts/check_binary_version.py canette --expect-version 0.21.0 --canette

It checks the five keys Silk reads before it uses a binary it found on `PATH`:
`version`, `contract`, `features`, `ort`, `lbug`. `--expect-version` adds the
release gate: the binary must name the version this run is publishing, which on
a tag push is the tag without its `v` (`.github/workflows/release.yml` checks
that tag/version pair in its guard job before anything builds). `--canette`
checks the lean session-only build: no `embed`, `vision`, `external`, `pdf` or
`producer-sqlite`, so `ort` is null.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

KEYS = ["version", "contract", "features", "ort", "lbug"]
CONTRACT = "okf-ops/1"
# What the release asset is built with (`.github/workflows/release.yml`).
REQUIRED_FEATURES = {"embed", "external", "vision", "pdf", "producer-sqlite"}
# `canette` is built with `--no-default-features --features server` only.
BANNED_CANETTE_FEATURES = REQUIRED_FEATURES


def binary(argument: str) -> Path:
    for candidate in (Path(argument), Path(argument + ".exe")):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"no binary at {argument}")


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("binary", nargs="?", default="okf", help="path to okf")
    parser.add_argument(
        "--expect-version",
        metavar="VERSION",
        help="assert the binary was built from this version",
    )
    parser.add_argument(
        "--canette",
        action="store_true",
        help="check the lean session-only build (no embed/vision/external/pdf/producer-sqlite)",
    )
    return parser.parse_args(argv[1:])


def main(argv: list[str]) -> int:
    args = parse(argv)
    path = binary(args.binary)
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
    if args.expect_version is not None:
        assert report["version"] == args.expect_version, (
            f"version {report['version']} != expected {args.expect_version}"
        )
    assert isinstance(report["features"], list), f"features {report['features']}"
    if args.canette:
        present = sorted(BANNED_CANETTE_FEATURES & set(report["features"]))
        assert not present, f"canette build has features {present}"
        assert report["ort"] is None, f"canette must not link ONNX Runtime, got {report['ort']!r}"
        assert isinstance(report["lbug"], str), "canette keeps the graph database (store)"
    else:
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
