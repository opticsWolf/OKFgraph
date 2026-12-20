#!/usr/bin/env python3
"""Smoke-test the built wheel from a clean environment."""
from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
import threading
import time
from importlib.metadata import metadata
from pathlib import Path

import okfgraph
from okfgraph import _native


def main() -> int:
    print("module:", okfgraph.__file__)
    print("version:", okfgraph.version())
    print("schema_version:", okfgraph.schema_version())
    names = tuple(okfgraph.op_names())
    expected = (
        "search", "read", "traverse", "embed", "ingest", "export_bundle",
        "export_concept", "import_bundle", "import_file", "import_files",
        "sync", "update", "supersede", "delete", "doctor", "diff", "reindex",
        "reembed", "pin_info", "lanes", "list_broken_links", "repair_links",
        "list_deleted", "recover_deleted", "purge_deleted", "detach",
        "list_images", "get_image", "get_by_id", "list_directory",
        "provenance_record_commit", "provenance_record_edit",
        "provenance_verify_chain", "provenance_edit_history",
        "provenance_agent_blame", "annotations_create", "annotations_revise",
        "annotations_retire", "annotations_on", "annotations_comments_on",
        "annotations_open_items", "annotations_versions", "annotations_export",
        "annotations_import", "annotations_enrich",
        "code_entities_upsert_embeddings", "code_entities_search",
        "code_entities_embedding_pins",
        "transcript_create", "transcript_fork", "transcript_append",
        "transcript_compact", "transcript_rewind", "transcript_redact",
        "transcript_head", "transcript_entry", "transcript_path",
        "transcript_context", "transcript_list", "blob_put", "blob_get",
        "plan_start", "plan_get", "plan_revisions", "task_add", "task_update",
        "task_complete", "task_rescope", "goal_revise", "task_claim",
        "history_run_start", "history_turn_append", "history_run_finish",
        "history_compact", "history_reap", "history_run", "history_runs",
        "history_turns", "history_compactions", "history_touched",
        "history_used", "history_recall", "session_stats", "session_export",
        "session_import",
    )
    print("op_names:", len(names), names[:3])
    assert callable(_native.run_cli) and callable(_native.run_mcp)
    forbidden = {"ladybug", "numpy", "mcp", "fasteners", "yaml", "PIL"}
    assert not (forbidden & set(sys.modules)), forbidden & set(sys.modules)
    from importlib.util import find_spec

    assert find_spec("okfgraph.components") is None
    assert find_spec("okfgraph.ops") is None
    from okfgraph import mcp_server

    assert callable(mcp_server.main)
    if names != expected:
        raise SystemExit(f"FAIL: op_names drift: {names!r} != {expected!r}")

    # Two 250 ms native sleeps should overlap if allow_threads releases the GIL.
    # The generous ceiling still fails the serialized ~500 ms case on slower CI.
    start = time.perf_counter()
    threads = [threading.Thread(target=_native.sleep_ms, args=(250,)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - start
    print(f"two native sleeps: {elapsed:.3f}s")
    if elapsed >= 0.45:
        raise SystemExit("FAIL: native call did not release the GIL")
    info = metadata("okfgraph")
    assert info["Requires-Python"] == ">=3.12, <3.15", info["Requires-Python"]
    scripts = Path(sysconfig.get_path("scripts"))
    okf = scripts / ("okf.exe" if os.name == "nt" else "okf")
    okf_mcp = scripts / ("okf-mcp.exe" if os.name == "nt" else "okf-mcp")
    assert okf.is_file() and okf_mcp.is_file(), (okf, okf_mcp)
    version = subprocess.check_output([str(okf), "--version"], text=True)
    assert "0.20.0" in version, version
    help_text = subprocess.check_output([str(okf_mcp), "--help"], text=True)
    assert "OKFgraph MCP server" in help_text, help_text

    print("OK: wheel imports, console scripts and native calls release the GIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
