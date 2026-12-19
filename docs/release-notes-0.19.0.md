# OKFgraph 0.19.0 release notes

## Summary

0.19.0 adds schema **v11**: a BLAKE3-chained `EditEvent` provenance ledger
with canonical `CodeEntity` anchors, CodeRadar-parity annotations with
`coderadar.annotations.v1` export/import and batched enrichment, and
repo-scoped code-entity vector embeddings with consumer-owned pins. The
`okf-ops/1` vocabulary grows additively from 30 to 48 ops; existing v10
graphs migrate automatically on the first writable open.

**Schema v11.** Four node tables (`CodeEntity`, `Commit`, `EditEvent`,
`Annotation`), five relationship tables (`TRIGGERED`, `TARGETS`,
`SUPERSEDES`, `ANCHORED_IN`, `ABOUT`) and the `code_entity_embedding` HNSW
index extend the schema. Writable owners run an idempotent v10 → v11
migration before validation and record `provenance.migrated_from` /
`provenance.migrated_at` for `okf doctor`. A read-only open of an unmigrated
v10 graph refuses with `CONFIG_INVALID` and a remedy naming `okf serve`; run
the writable owner once to migrate. Back up `graph.db` first. Older or
schema-less graphs and newer-than-v11 graphs remain refused. Because
Ladybug rejects `CREATE_VECTOR_INDEX` inside an explicit transaction, the
additive DDL and index creation auto-commit before the version-bump
transaction, under the `<db>.lock` file lock; an interrupted migration
re-runs cleanly.

Earlier release notes remain in
[`release-notes-0.18.0.md`](release-notes-0.18.0.md) and
[`CHANGELOG.md`](../CHANGELOG.md).

## Added

- **Provenance (5 ops).** `provenance_record_commit`,
  `provenance_record_edit`, `provenance_verify_chain`,
  `provenance_edit_history`, `provenance_agent_blame`. `EditEvent` uses the
  Appendix-C canonical encoder under
  `blake3::Hasher::new_derive_key("okfgraph.edit_event.v1")`, lowercase
  64-character hex at the API and 32-byte `BLOB` storage. Batches append in
  one transaction/lock acquisition, close prior active events per target with
  `SUPERSEDES`, perform lazy HEAD commit closure, and reject duplicate,
  invalid-enum or malformed-digest events. Verify walks `seq` order and
  reports every failure.
- **Annotations (10 ops).** `annotations_create`, `annotations_revise`,
  `annotations_retire`, `annotations_on`, `annotations_comments_on`,
  `annotations_open_items`, `annotations_versions`, `annotations_export`,
  `annotations_import`, `annotations_enrich`. CodeRadar parity includes the
  repair-or-refuse markdown linter, monotonic `n` including retired rows,
  exact prefix scopes, `coderadar.annotations.v1` export/import with
  validate-before-write, `skip`/`replace` conflicts and read-back
  verification, and two-query batched enrichment for many ids.
- **Code-entity vectors (3 ops).** `code_entities_upsert_embeddings`,
  `code_entities_search`, `code_entities_embedding_pins`. Keys are
  `{model}#pp{version}#{64 lowercase hex}`; upsert skips unchanged keys,
  validates the schema width and repo pins, and lazily anchors `CodeEntity`.
  Search refuses mixed model/preprocess/dimension/precision spaces with
  `BAD_VALUE`; pins report the shared vector space.
- **Canonicalization helpers.** `normalize_file_path` and
  `normalize_canonical_id` share lexical Windows/POSIX path and entity-id
  normalization across provenance and annotations.
- **Contract and Python surface.** `okf-ops/1` remains the contract name;
  `OP_NAMES`/`READ_OPS`/`WRITE_OPS`, typed contract params/fixtures, Python
  `OPS` and `OKFRouter` thin wrappers cover all 48 ops. Client-only builds
  (`client`/`client-blocking`) stay free of `lbug` and `ort`.

## Changed

- **Consumer-owned embedding pins.** OKFgraph's generic defaults stay the
  pre-0.19 baseline (`google/embeddinggemma-2`, 512d, `device = "auto"`,
  `precision = "auto"`). Each database owner sets `model_id`,
  `embedding_dim`, `precision` and `device` explicitly for its own graph via
  the existing settings surface (or `precision` on an upsert). A
  CodeRadar-style graph gets Gemma 2 / 512d / `int8` on CPU from its own
  configuration, not from OKFgraph global defaults.
- **Explicit precision is fail-closed.** An explicit `int8`/`fp16` tier with
  no measured registry artifact returns `CONFIG_INVALID` with a remedy
  instead of silently falling back to FP32. Generic `precision = "auto"`
  behavior is unchanged; `google/embeddinggemma-2` ships a measured INT8
  artifact on CPU.
- **Version and docs.** Crate, Python binding and PDF addon are `0.19.0`;
  README, quick reference, architecture and migration docs describe the v11
  migration and the 48-op surface.
- **Linux/macOS wheels link the shared Ladybug core.** Unix wheels now fetch
  and link the matching `liblbug.so`/`liblbug.dylib` and load the binding with
  `RTLD_GLOBAL`, so dynamically loaded `vector`/`fts` extensions resolve their
  C++ symbols during the v10 -> v11 migration; Windows keeps the static core
  path.

## Verification

- `cargo fmt --all -- --check` clean.
- `cargo clippy --workspace --all-targets -- -D warnings` clean.
- `cargo test --workspace` green (lib + provenance/annotation integration
  suites, including schema v11 migration, golden EditEvent digest, batched
  enrichment, pin/precision and consumer-default tests).
- Client-only `check`, clippy and `cargo tree` pass without
  `lbug`/`ort`/`rusqlite`/`tokenizers`/`axum`.
- Python wheel build, `check_wheel.py`, `check_facade.py`, `check_client.py`
  and `check_packaging.py` pass; `/health` advertises 48 ops, schema version
  11 and version 0.19.0.
- CodeRadar Phase 0 fixtures were validated read-only: 22/22 annotation lint
  cases, 4/4 corpus scenarios, `export_v1.json` exact row round-trip and
  `hash_contract.json` dedup keys/BLAKE3 domain digests.
