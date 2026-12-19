"""Public OKFRouter facade over the Rust core. No business logic."""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional

from ._loader import load_native
from ._pdf import resolve_plugin
from .errors import OKFError
from .models import ConceptModel

_native = load_native()


class OKFRouter:
    def __init__(
        self,
        db_path: Optional[str] = None,
        bundle_root: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        resolve_plugin()
        if db_path is None:
            raise TypeError("OKFRouter() missing required argument: 'db_path'")
        params: Dict[str, Any] = {"db_path": db_path}
        if bundle_root is not None:
            params["bundle_root"] = bundle_root
        params.update({key: value for key, value in kwargs.items() if value is not None})
        if "embed_backend" in params:
            params["backend"] = params.pop("embed_backend")
        try:
            self._native = _native.NativeRouter.open(json.dumps(params, default=str))
        except RuntimeError as exc:
            # Constructor validation is a typed configuration error, not a
            # raw binding failure. The facade already translates call errors.
            raise OKFError.from_native(str(exc)) from None

    def close(self) -> None:
        self._native.close()

    def __enter__(self) -> "OKFRouter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def call(self, op: str, params: Optional[Dict[str, Any]] = None) -> Any:
        try:
            raw = self._native.call(op, json.dumps(params or {}, default=str))
        except RuntimeError as exc:
            raise OKFError.from_native(str(exc)) from None
        return json.loads(raw)

    # ------------------------------------------------------------------
    # query / read
    # ------------------------------------------------------------------

    def search(self, query: str, **kwargs: Any) -> List[Dict[str, Any]]:
        return self.call("search", {"query": query, **kwargs})

    def read(
        self,
        concept_id: str,
        *,
        include: str = "body",
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        params: Dict[str, Any] = {"concept_id": concept_id, "include": include, **kwargs}
        if max_tokens is not None:
            params["max_tokens"] = max_tokens
        data = self.call("read", params)
        if include == "body" and isinstance(data, dict):
            return ConceptModel(**data)
        return data

    def traverse(self, start_id: str = "", **kwargs: Any) -> List[Dict[str, Any]]:
        return self.call("traverse", {"start_id": start_id, **kwargs})

    def embed(self, *, texts: Iterable[str], task: str = "Document", **kwargs: Any) -> Any:
        return self.call("embed", {"texts": list(texts), "task": task, **kwargs})

    # ------------------------------------------------------------------
    # ingest / import / export
    # ------------------------------------------------------------------

    def ingest(self, kind: str, **kwargs: Any) -> Dict[str, Any]:
        return self.call("ingest", {"kind": kind, **kwargs})

    def import_bundle(self, bundle_path: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        params: Dict[str, Any] = dict(kwargs)
        if bundle_path is not None:
            params["bundle_path"] = bundle_path
        return self.call("import_bundle", params)

    def import_file(self, file_path: str, **kwargs: Any) -> Dict[str, Any]:
        return self.call("import_file", {"file_path": file_path, **kwargs})

    def import_files(self, paths: Iterable[str], **kwargs: Any) -> Dict[str, Any]:
        return self.call("import_files", {"paths": list(paths), **kwargs})

    def sync(self, producer: str, source: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        params: Dict[str, Any] = {"producer": producer, **kwargs}
        if source is not None:
            params["source"] = source
        return self.call("sync", params)

    def produce(
        self,
        source_type: str,
        source_path: Optional[str] = None,
        output_dir: str = ".",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "source_type": source_type,
            "output_dir": output_dir,
            **kwargs,
        }
        if source_path is not None:
            params["source_path"] = source_path
        return self.call("produce", params)

    def export_bundle(self, output_dir: str, **kwargs: Any) -> Dict[str, Any]:
        return self.call("export_bundle", {"output_dir": output_dir, **kwargs})

    def export_concept(self, concept_id: str, *, output_dir: str, **kwargs: Any) -> Dict[str, Any]:
        return self.call(
            "export_concept",
            {"concept_id": concept_id, "output_dir": output_dir, **kwargs},
        )

    # ------------------------------------------------------------------
    # writes / lifecycle
    # ------------------------------------------------------------------

    def update(self, concept_id: str, **kwargs: Any) -> Dict[str, Any]:
        return self.call("update", {"concept_id": concept_id, **kwargs})

    def supersede(self, old_id: str, new_id: str) -> Dict[str, Any]:
        return self.call("supersede", {"old_id": old_id, "new_id": new_id})

    def delete(self, concept_id: str, *, remove_file: bool = False) -> Dict[str, Any]:
        return self.call(
            "delete", {"concept_id": concept_id, "remove_file": remove_file}
        )

    def recover_deleted(self, concept_id: str) -> Dict[str, Any]:
        return self.call("recover_deleted", {"concept_id": concept_id})

    def purge_deleted(self, *, older_than: Optional[int] = None) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        if older_than is not None:
            params["older_than"] = older_than
        return self.call("purge_deleted", params)

    def detach(self, **kwargs: Any) -> Dict[str, Any]:
        return self.call("detach", kwargs)

    def repair_links(self) -> Dict[str, Any]:
        return self.call("repair_links", {})

    # ------------------------------------------------------------------
    # health / diagnostics
    # ------------------------------------------------------------------

    def diff(self, old: Optional[str] = None, new: Optional[str] = None) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        if old is not None:
            params["old"] = old
        if new is not None:
            params["new"] = new
        return self.call("diff", params)

    def lint(self, bundle_dir: str = ".", identity: str = "path") -> Dict[str, Any]:
        return self.call("lint", {"bundle_dir": bundle_dir, "identity": identity})

    def reindex(self, *, if_dirty: bool = False) -> Dict[str, Any]:
        return self.call("reindex", {"if_dirty": if_dirty})

    def reembed(self, **kwargs: Any) -> Dict[str, Any]:
        return self.call("reembed", kwargs)

    def doctor(
        self,
        *,
        stale_days: int = 365,
        fix: bool = False,
        strict: bool = False,
        cache_dir: str | None = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "stale_days": stale_days,
            "fix": fix,
            "strict": strict,
        }
        if cache_dir is not None:
            params["cache_dir"] = cache_dir
        return self.call("doctor", params)

    # ------------------------------------------------------------------
    # info
    # ------------------------------------------------------------------

    def get_by_id(self, concept_id: str) -> Optional[ConceptModel]:
        data = self.call("get_by_id", {"concept_id": concept_id})
        return ConceptModel(**data) if data is not None else None

    def list_directory(self, directory_id: str = "") -> List[Dict[str, Any]]:
        return self.call("list_directory", {"directory_id": directory_id})

    def list_images(self, concept_id: str) -> List[Dict[str, Any]]:
        return self.call("list_images", {"concept_id": concept_id})

    def get_image(self, asset_id: str) -> Dict[str, Any]:
        return self.call("get_image", {"asset_id": asset_id})

    def list_deleted(self) -> List[Dict[str, Any]]:
        return self.call("list_deleted", {})

    def list_broken_links(self) -> List[Dict[str, Any]]:
        return self.call("list_broken_links", {})

    def pin_info(self) -> Dict[str, Any]:
        return self.call("pin_info", {})

    def lanes(self) -> Dict[str, Any]:
        return self.call("lanes", {})

    # ------------------------------------------------------------------
    # provenance / annotations / code-entity embeddings (0.19)
    # ------------------------------------------------------------------

    def provenance_record_commit(
        self,
        repo: str,
        sha: str,
        *,
        committed_at: Optional[int] = None,
        message: Optional[str] = None,
        paths: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"repo": repo, "sha": sha}
        if committed_at is not None:
            params["committed_at"] = committed_at
        if message is not None:
            params["message"] = message
        if paths is not None:
            params["paths"] = list(paths)
        return self.call("provenance_record_commit", params)

    def provenance_record_edit(
        self,
        repo: str,
        events: Iterable[Dict[str, Any]],
        *,
        head: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"repo": repo, "events": list(events)}
        if head is not None:
            params["head"] = head
        return self.call("provenance_record_edit", params)

    def provenance_verify_chain(self, repo: str) -> Dict[str, Any]:
        return self.call("provenance_verify_chain", {"repo": repo})

    def provenance_edit_history(
        self,
        repo: str,
        *,
        canonical_ids: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
        since: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"repo": repo}
        if canonical_ids is not None:
            params["canonical_ids"] = list(canonical_ids)
        if limit is not None:
            params["limit"] = limit
        if since is not None:
            params["since"] = since
        return self.call("provenance_edit_history", params)

    def provenance_agent_blame(self, repo: str, canonical_id: str) -> Dict[str, Any]:
        return self.call(
            "provenance_agent_blame", {"repo": repo, "canonical_id": canonical_id}
        )

    def annotations_create(
        self, repo: str, kind: str, about: str, body: str
    ) -> Dict[str, Any]:
        return self.call(
            "annotations_create",
            {"repo": repo, "kind": kind, "about": about, "body": body},
        )

    def annotations_revise(self, repo: str, id: str, body: str) -> Dict[str, Any]:
        return self.call("annotations_revise", {"repo": repo, "id": id, "body": body})

    def annotations_retire(self, repo: str, id: str) -> Dict[str, Any]:
        return self.call("annotations_retire", {"repo": repo, "id": id})

    def annotations_on(
        self, repo: str, about: str, *, include_retired: bool = False
    ) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"repo": repo, "about": about}
        if include_retired:
            params["include_retired"] = True
        return self.call("annotations_on", params)

    def annotations_comments_on(self, repo: str, about: str) -> List[Dict[str, Any]]:
        return self.call("annotations_comments_on", {"repo": repo, "about": about})

    def annotations_open_items(
        self, repo: str, *, scope: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"repo": repo}
        if scope is not None:
            params["scope"] = scope
        return self.call("annotations_open_items", params)

    def annotations_versions(self, repo: str, id: str) -> List[Dict[str, Any]]:
        return self.call("annotations_versions", {"repo": repo, "id": id})

    def annotations_export(self, repo: str) -> Dict[str, Any]:
        return self.call("annotations_export", {"repo": repo})

    def annotations_import(
        self,
        repo: str,
        document: Dict[str, Any],
        *,
        on_conflict: str = "skip",
    ) -> Dict[str, Any]:
        return self.call(
            "annotations_import",
            {"repo": repo, "document": document, "on_conflict": on_conflict},
        )

    def annotations_enrich(
        self, repo: str, canonical_ids: Iterable[str]
    ) -> Dict[str, Any]:
        return self.call(
            "annotations_enrich",
            {"repo": repo, "canonical_ids": list(canonical_ids)},
        )

    def code_entities_upsert_embeddings(
        self,
        repo: str,
        model: str,
        preprocess_version: int,
        items: Iterable[Dict[str, Any]],
        *,
        precision: Optional[str] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "repo": repo,
            "model": model,
            "preprocess_version": preprocess_version,
            "items": list(items),
        }
        if precision is not None:
            params["precision"] = precision
        return self.call("code_entities_upsert_embeddings", params)

    def code_entities_search(
        self,
        repo: str,
        vector: Iterable[float],
        *,
        k: int = 10,
        filter: Optional[Any] = None,
        model: Optional[str] = None,
        preprocess_version: Optional[int] = None,
        dimension: Optional[int] = None,
        precision: Optional[str] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "repo": repo,
            "vector": list(vector),
            "k": k,
        }
        for key, value in (
            ("filter", filter),
            ("model", model),
            ("preprocess_version", preprocess_version),
            ("dimension", dimension),
            ("precision", precision),
        ):
            if value is not None:
                params[key] = value
        return self.call("code_entities_search", params)

    def code_entities_embedding_pins(self, repo: str) -> Dict[str, Any]:
        return self.call("code_entities_embedding_pins", {"repo": repo})
