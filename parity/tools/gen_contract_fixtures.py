#!/usr/bin/env python3
"""Record the op contract fixtures from parity runs (OKF-3).

Pairs each scenario in ``parity/scenarios`` with the Rust runner's output in
``parity/out/<name>.rust.json`` and keeps, per op, up to four successful
calls that together cover the most param and result keys. Long float lists
(embeddings) are cut to four values: the fixtures show shapes, not vectors.

Writes ``tests/contract/okf-ops-<major>/<op>.json``. Existing fixtures of the
current major are part of the contract: this tool refuses to overwrite one
unless ``--force`` is given, and CI refuses a changed one without a new major
(``scripts/check_contract_fixtures.py``). Run ``parity/tools/run_matrix.py``
first so ``parity/out`` is current.

    python parity/tools/gen_contract_fixtures.py [--force]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PER_OP = 4


def contract() -> str:
    text = (ROOT / "src" / "meta" / "ops.rs").read_text(encoding="utf-8")
    return re.search(r'pub const CONTRACT: &str = "([^"]+)";', text).group(1)


def shorten(value):
    """Cut embeddings, and replace this checkout's path with ``<root>``."""
    if isinstance(value, str):
        for root in {str(ROOT), ROOT.as_posix()}:
            if value.lower().startswith(root.lower()):
                return "<root>" + value[len(root):].replace("\\", "/")
        return value
    if isinstance(value, list):
        if len(value) > 8 and all(isinstance(v, float) for v in value):
            return value[:4]
        return [shorten(v) for v in value]
    if isinstance(value, dict):
        return {k: shorten(v) for k, v in value.items()}
    return value


def keys(value) -> set[str]:
    items = value if isinstance(value, list) else [value]
    return {k for item in items if isinstance(item, dict) for k in item}


def samples() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for spec_path in sorted((ROOT / "parity" / "scenarios").glob("*.json")):
        run_path = ROOT / "parity" / "out" / f"{spec_path.stem}.rust.json"
        if not run_path.exists():
            continue
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        run = json.loads(run_path.read_text(encoding="utf-8"))
        steps = [s for s in spec.get("ops", []) if isinstance(s, dict) and "op" in s]
        envs = run.get("ops", [])
        if len(steps) != len(envs):
            continue
        for step, env in zip(steps, envs):
            if isinstance(env, dict) and env.get("ok") and env.get("op") == step["op"]:
                out.setdefault(step["op"], []).append(
                    {"scenario": spec_path.stem, "params": step.get("params", {}), "data": env.get("data")}
                )
    return out


def pick(calls: list[dict]) -> list[dict]:
    """Greedy cover of param and result keys; the first call always counts."""
    chosen, seen = [], set()
    pool = list(calls)
    while pool and len(chosen) < PER_OP:
        def gain(c):
            return len(({f"p:{k}" for k in c["params"]} | {f"d:{k}" for k in keys(c["data"])}) - seen)
        best = max(pool, key=gain)
        if chosen and gain(best) == 0:
            break
        pool.remove(best)
        seen |= {f"p:{k}" for k in best["params"]} | {f"d:{k}" for k in keys(best["data"])}
        chosen.append(best)
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite fixtures of the current major")
    args = ap.parse_args()
    name = contract()
    major = name.split("/")[1].split(".")[0]
    out_dir = ROOT / "tests" / "contract" / f"okf-ops-{major}"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for op, calls in sorted(samples().items()):
        path = out_dir / f"{op}.json"
        if path.exists() and not args.force:
            continue
        examples = [
            {"scenario": c["scenario"], "params": shorten(c["params"]), "data": shorten(c["data"])}
            for c in pick(calls)
        ]
        body = {"op": op, "contract": name, "examples": examples}
        path.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        written += 1
    print(f"wrote {written} fixtures to {out_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
