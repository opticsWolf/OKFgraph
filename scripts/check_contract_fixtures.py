"""OKF-3: a recorded op-contract fixture changes only with a new major.

The fixtures in ``tests/contract/okf-ops-<major>/`` are what clients in other
repositories (Silk) test against. Adding a fixture (a new op, a new example)
is a minor change and always fine. Changing or deleting one means the wire
format moved: bump ``CONTRACT`` in ``src/meta/ops.rs`` to the next major and
record the fixtures into the new ``okf-ops-<major>`` directory instead.

Compares against the merge base with ``origin/main`` (or the ref given):

    python scripts/check_contract_fixtures.py [base-ref]
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def major(text: str) -> str | None:
    found = re.search(r'pub const CONTRACT: &str = "okf-ops/(\d+)', text)
    return found.group(1) if found else None


def main() -> int:
    base_ref = sys.argv[1] if len(sys.argv) > 1 else "origin/main"
    try:
        base = git("merge-base", "HEAD", base_ref).strip()
    except subprocess.CalledProcessError:
        print(f"no merge base with {base_ref}; nothing to compare")
        return 0
    now = major((ROOT / "src" / "meta" / "ops.rs").read_text(encoding="utf-8"))
    try:
        before = major(git("show", f"{base}:src/meta/ops.rs"))
    except subprocess.CalledProcessError:
        before = None  # the contract is new on this branch
    changed = []
    for line in git("diff", "--name-status", base, "--", "tests/contract").splitlines():
        status, *paths = line.split("\t")
        if status.startswith("A"):
            continue
        for path in paths:
            m = re.match(r"tests/contract/okf-ops-(\d+)/", path)
            if m and m.group(1) == before:
                changed.append(f"{status[0]} {path}")
    if changed and now == before:
        print(f"okf-ops/{now} fixtures changed without a new contract major:")
        for entry in changed:
            print(f"  {entry}")
        print("bump CONTRACT in src/meta/ops.rs and record the new fixtures under the new major")
        return 1
    print(f"contract okf-ops/{now}: fixtures consistent with {base_ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
