"""Public HTTP client surface for an ``okf serve`` owner.

The transport is stdlib-only HTTP/1.1: ``POST /ops/<op>`` takes the same
keyword arguments as :class:`~okfgraph.OKFRouter` and returns the op's
``data``; failures raise the same :class:`~okfgraph.errors.OKFError`.
"""
from __future__ import annotations

import http.client
import inspect
import json
import os
import socket
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from .errors import OKFError

__all__ = ["OKFClient", "OPS", "serve_file_for", "discover", "token_for", "connect"]

#: The environment variable a client reads its bearer token from when it
#: was given only a URL (okfgraph 0.18).
TOKEN_ENV = "OKFGRAPH_TOKEN"

OPS = (
    "search", "read", "traverse", "embed",
    "ingest", "export_bundle", "export_concept",
    "import_bundle", "import_file", "import_files", "sync",
    "update", "supersede", "delete",
    "doctor", "diff", "reindex", "reembed", "pin_info", "lanes",
    "list_broken_links", "repair_links",
    "list_deleted", "recover_deleted", "purge_deleted", "detach",
    "list_images", "get_image",
    "get_by_id", "list_directory",
    "provenance_record_commit", "provenance_record_edit",
    "provenance_verify_chain", "provenance_edit_history", "provenance_agent_blame",
    "annotations_create", "annotations_revise", "annotations_retire",
    "annotations_on", "annotations_comments_on", "annotations_open_items",
    "annotations_versions", "annotations_export", "annotations_import",
    "annotations_enrich",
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
    "history_turns", "history_compactions", "history_touched", "history_used",
    "history_recall", "session_stats", "session_export", "session_import",
)

#: Session-mode control ops (0.21): accepted on a session owner beside the
#: 37 session ops, not part of the 85 graph `OPS`.
CONTROL_OPS = ("ping", "status")


def serve_file_for(db_path: str | os.PathLike) -> Path:
    """The discovery file a running ``okf serve`` writes next to the db."""
    p = Path(db_path).expanduser().resolve()
    return p.with_name(p.name + ".serve.json")


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def discover(db_path: str | os.PathLike, timeout: float = 2.0) -> Optional[str]:
    """URL of a live server owning ``db_path``, or None for a stale file."""
    try:
        info = json.loads(serve_file_for(db_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    url, pid = info.get("url"), info.get("pid")
    if not url or not isinstance(pid, int) or not _pid_alive(pid):
        return None
    try:
        health = OKFClient(url, timeout=timeout).health()
    except Exception:
        return None
    expected = Path(db_path).expanduser().resolve()
    return url if Path(health.get("db_path", "")).resolve() == expected else None


def token_for(db_path: str | os.PathLike) -> Optional[str]:
    """The bearer token of the ``okf serve`` owning ``db_path`` (0.18).

    Read from the file the discovery record names (``<db>.serve.token``,
    readable only by the user who started the owner); ``None`` for an owner
    started with ``--no-auth``. Falls back to ``$OKFGRAPH_TOKEN``.
    """
    try:
        info = json.loads(serve_file_for(db_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = {}
    if info.get("auth") is False:
        return None
    path = info.get("token_file")
    if not path:
        p = Path(db_path).expanduser().resolve()
        path = p.with_name(p.name + ".serve.token")
    try:
        token = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        token = ""
    return token or os.environ.get(TOKEN_ENV) or None


def connect(db_path: str | os.PathLike, timeout: float = 600.0) -> Optional["OKFClient"]:
    """A client for the live owner of ``db_path``, with its token, or None."""
    url = discover(db_path)
    if url is None:
        return None
    return OKFClient(url, timeout=timeout, token=token_for(db_path))


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._path)
        self.sock = sock


class OKFClient:
    """Router-shaped client for an ``okf serve`` owner."""

    def __init__(self, url: str, timeout: float = 600.0, token: Optional[str] = None):
        self.url = url
        self.timeout = timeout
        # okfgraph 0.18: `okf serve` wants this on every route but /health.
        self._token = token or os.environ.get(TOKEN_ENV) or None
        parsed = urlparse(url)
        if parsed.scheme == "unix":
            self._unix = parsed.path or parsed.netloc
            self._host = self._port = None
        elif parsed.scheme == "http":
            self._unix = None
            self._host = parsed.hostname or "127.0.0.1"
            self._port = parsed.port or 80
        else:
            raise ValueError(
                f"OKFClient url must be http://host:port or unix:///path, got {url!r}"
            )

    def _conn(self) -> http.client.HTTPConnection:
        if self._unix:
            return _UnixHTTPConnection(self._unix, self.timeout)
        return http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)

    def _request(self, method: str, path: str, payload: Optional[dict] = None) -> dict:
        conn = self._conn()
        try:
            body = json.dumps(payload or {}, default=str).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if self._token:
                headers["Authorization"] = f"Bearer {self._token}"
            conn.request(
                method,
                path,
                body=body if method == "POST" else None,
                headers=headers,
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
        finally:
            conn.close()
        try:
            return json.loads(raw)
        except ValueError:
            raise OKFError("INTERNAL", f"server answered non-JSON ({raw[:200]!r})") from None

    @staticmethod
    def _unwrap(env: dict) -> Any:
        if env.get("ok"):
            return env.get("data")
        err = env.get("error") or {}
        raise OKFError(
            err.get("code") or "INTERNAL",
            err.get("message") or "server error",
            op=env.get("op"),
            fields=err.get("fields"),
            remedy=err.get("remedy"),
            data=env.get("data"),
        )

    def health(self) -> Dict[str, Any]:
        return self._unwrap(self._request("GET", "/health"))

    def call(self, op: str, **kwargs: Any) -> Any:
        if op not in OPS and op not in CONTROL_OPS:
            raise OKFError("BAD_VALUE", f"unknown op {op!r}", fields={"op": op})
        return self._unwrap(self._request("POST", f"/ops/{op}", kwargs))

    def jobs(self) -> list:
        return self._unwrap(self._request("GET", "/jobs"))

    def job(self, job_id: str) -> Dict[str, Any]:
        return self._unwrap(self._request("GET", f"/jobs/{job_id}"))

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        return self._unwrap(self._request("POST", f"/jobs/{job_id}/cancel"))

    def reembed_job(self, **kwargs: Any) -> str:
        out = self.call("reembed", mode="job", **kwargs)
        return str(out.get("job"))

    def close(self) -> None:
        """Nothing to release: one connection per call."""

    def __enter__(self) -> "OKFClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __getattr__(self, name: str) -> Any:
        if name not in OPS:
            raise AttributeError(name)
        from .router import OKFRouter

        target = getattr(OKFRouter, name)
        try:
            sig = inspect.signature(target)
        except (TypeError, ValueError):
            sig = None

        def op(*args: Any, **kwargs: Any) -> Any:
            if args and sig is not None:
                bound = sig.bind_partial(None, *args, **kwargs)
                kwargs = {k: v for k, v in bound.arguments.items() if k != "self"}
            elif args:
                raise TypeError(f"{name}() takes keyword arguments only here")
            return self.call(name, **kwargs)

        op.__name__ = name
        op.__doc__ = getattr(target, "__doc__", None)
        return op

    def __repr__(self) -> str:
        return f"OKFClient({self.url!r})"
