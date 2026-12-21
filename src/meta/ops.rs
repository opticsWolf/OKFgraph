//! The op vocabulary: names, read/write split, and the client trait.
//!
//! In `meta` so a client-only build (no graph database) can name ops and
//! implement `OpClient`. The `Router` lives in `ops` (feature `store`).

use crate::error::Result;
use serde_json::{Map, Value as Json};

/// The canonical operation vocabulary (85 requests; `init` is local-only).
pub const OP_NAMES: &[&str] = &[
    "search",
    "read",
    "traverse",
    "embed",
    "ingest",
    "export_bundle",
    "export_concept",
    "import_bundle",
    "import_file",
    "import_files",
    "sync",
    "update",
    "supersede",
    "delete",
    "doctor",
    "diff",
    "reindex",
    "reembed",
    "pin_info",
    "lanes",
    "list_broken_links",
    "repair_links",
    "list_deleted",
    "recover_deleted",
    "purge_deleted",
    "detach",
    "list_images",
    "get_image",
    "get_by_id",
    "list_directory",
    "provenance_record_commit",
    "provenance_record_edit",
    "provenance_verify_chain",
    "provenance_edit_history",
    "provenance_agent_blame",
    "annotations_create",
    "annotations_revise",
    "annotations_retire",
    "annotations_on",
    "annotations_comments_on",
    "annotations_open_items",
    "annotations_versions",
    "annotations_export",
    "annotations_import",
    "annotations_enrich",
    "code_entities_upsert_embeddings",
    "code_entities_search",
    "code_entities_embedding_pins",
    "transcript_create",
    "transcript_fork",
    "transcript_append",
    "transcript_compact",
    "transcript_rewind",
    "transcript_redact",
    "transcript_head",
    "transcript_entry",
    "transcript_path",
    "transcript_context",
    "transcript_list",
    "blob_put",
    "blob_get",
    "plan_start",
    "plan_get",
    "plan_revisions",
    "task_add",
    "task_update",
    "task_complete",
    "task_rescope",
    "goal_revise",
    "task_claim",
    "history_run_start",
    "history_turn_append",
    "history_run_finish",
    "history_compact",
    "history_reap",
    "history_run",
    "history_runs",
    "history_turns",
    "history_compactions",
    "history_touched",
    "history_used",
    "history_recall",
    "session_stats",
    "session_export",
    "session_import",
];

pub const READ_OPS: &[&str] = &[
    "search",
    "embed",
    "read",
    "traverse",
    "doctor",
    "pin_info",
    "lanes",
    "list_broken_links",
    "list_deleted",
    "list_images",
    "get_image",
    "get_by_id",
    "list_directory",
    "diff",
    "lint",
    "provenance_verify_chain",
    "provenance_edit_history",
    "provenance_agent_blame",
    "annotations_on",
    "annotations_comments_on",
    "annotations_open_items",
    "annotations_versions",
    "annotations_export",
    "annotations_enrich",
    "code_entities_search",
    "code_entities_embedding_pins",
    "transcript_head",
    "transcript_entry",
    "transcript_path",
    "transcript_context",
    "transcript_list",
    "blob_get",
    "plan_get",
    "plan_revisions",
    "history_run",
    "history_runs",
    "history_turns",
    "history_compactions",
    "history_touched",
    "history_used",
    "history_recall",
    "session_stats",
    "session_export",
];

/// Stage B content-write ops implemented by the ingest pipeline.
pub const WRITE_OPS: &[&str] = &[
    "import_bundle",
    "import_file",
    "import_files",
    "repair_links",
    "export_bundle",
    "export_concept",
    "delete",
    "recover_deleted",
    "purge_deleted",
    "reindex",
    "reembed",
    "update",
    "supersede",
    "detach",
    "produce",
    "sync",
    "ingest",
    "provenance_record_commit",
    "provenance_record_edit",
    "annotations_create",
    "annotations_revise",
    "annotations_retire",
    "annotations_import",
    "code_entities_upsert_embeddings",
    "transcript_create",
    "transcript_fork",
    "transcript_append",
    "transcript_compact",
    "transcript_rewind",
    "transcript_redact",
    "blob_put",
    "plan_start",
    "task_add",
    "task_update",
    "task_complete",
    "task_rescope",
    "goal_revise",
    "task_claim",
    "history_run_start",
    "history_turn_append",
    "history_run_finish",
    "history_compact",
    "history_reap",
    "session_import",
];

/// The ops `POST /jobs` runs in the background (0.18, OKF-5; Python 0.15
/// had only `reembed`). Every one writes, so one job runs at a time.
pub const JOB_OPS: &[&str] = &[
    "reembed",
    "import_files",
    "import_bundle",
    "sync",
    "produce",
    "reindex",
    "export_bundle",
];

/// Job ops that report progress and stop at a batch boundary when
/// cancelled. The others can be cancelled only while queued.
pub const COOPERATIVE_JOB_OPS: &[&str] = &["reembed", "import_files"];

/// The 37 session ops (schema v12) served by `okf serve --mode session` and
/// by `canette` (0.21, M1b). No model is loaded by any of them.
pub const SESSION_OPS: &[&str] = &[
    "transcript_create",
    "transcript_fork",
    "transcript_append",
    "transcript_compact",
    "transcript_rewind",
    "transcript_redact",
    "transcript_head",
    "transcript_entry",
    "transcript_path",
    "transcript_context",
    "transcript_list",
    "blob_put",
    "blob_get",
    "plan_start",
    "plan_get",
    "plan_revisions",
    "task_add",
    "task_update",
    "task_complete",
    "task_rescope",
    "goal_revise",
    "task_claim",
    "history_run_start",
    "history_turn_append",
    "history_run_finish",
    "history_compact",
    "history_reap",
    "history_run",
    "history_runs",
    "history_turns",
    "history_compactions",
    "history_touched",
    "history_used",
    "history_recall",
    "session_stats",
    "session_export",
    "session_import",
];

/// Control ops accepted beside the session ops in session mode. They are
/// not graph ops and never appear in [`OP_NAMES`].
pub const SESSION_CONTROL_OPS: &[&str] = &["ping", "status"];

/// Whether `name` is one of the session ops or a session control op.
pub fn is_session_op(name: &str) -> bool {
    SESSION_OPS.contains(&name) || SESSION_CONTROL_OPS.contains(&name)
}

/// The op contract this build speaks. A client accepts a daemon with the
/// same major (`okf-ops/<major>`); new ops and new optional fields are minor.
pub const CONTRACT: &str = "okf-ops/1";

/// The contract's major version, parsed from [`CONTRACT`]-shaped strings.
pub fn contract_major(contract: &str) -> Option<u32> {
    contract
        .strip_prefix("okf-ops/")?
        .split('.')
        .next()?
        .parse()
        .ok()
}

/// Whether a daemon announcing `contract` speaks a contract this build accepts.
pub fn contract_compatible(contract: &str) -> bool {
    contract_major(contract).is_some() && contract_major(contract) == contract_major(CONTRACT)
}

/// Whether an op only reads, or may change the graph or its sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpKind {
    Read,
    Write,
}

/// One op as `/health` announces it: its kind and whether it may run as a job.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OpInfo {
    pub name: String,
    pub kind: OpKind,
    pub job: bool,
}

/// The kind of a known op, `None` for an unknown name.
pub fn op_kind(name: &str) -> Option<OpKind> {
    if READ_OPS.contains(&name) {
        Some(OpKind::Read)
    } else if WRITE_OPS.contains(&name) {
        Some(OpKind::Write)
    } else {
        None
    }
}

/// Every op a daemon serves (the 30 public ops, then `lint` and `produce`).
pub fn op_catalog() -> Vec<OpInfo> {
    let extra = READ_OPS
        .iter()
        .chain(WRITE_OPS)
        .filter(|n| !OP_NAMES.contains(n));
    OP_NAMES
        .iter()
        .chain(extra)
        .map(|name| OpInfo {
            name: (*name).to_string(),
            kind: op_kind(name).expect("every op is a read or a write op"),
            job: JOB_OPS.contains(name),
        })
        .collect()
}

/// The optional engines this build has, as `/health` reports them.
pub fn build_features() -> Vec<&'static str> {
    let mut out = Vec::new();
    if cfg!(feature = "embed") {
        out.push("embed");
    }
    if cfg!(feature = "external") {
        out.push("external");
    }
    if cfg!(feature = "vision") {
        out.push("vision");
    }
    if cfg!(feature = "pdf") {
        out.push("pdf");
    }
    if cfg!(feature = "producer-sqlite") {
        out.push("producer-sqlite");
    }
    out
}

/// The ONNX Runtime release this build expects to load (OKF-10).
///
/// The runtime is not linked in (`ort`'s `load-dynamic`, as embroider uses):
/// the process loads whatever `ORT_DYLIB_PATH` or embroider's locator finds.
/// `ort 2.0.0-rc.13` compiles against ORT API version 27, so 1.27 and newer
/// load; 1.31.1 is the release the `cpu`/`gpu` extras install and the one
/// okfgraph's README pins. Keep this in step with the `ort` pin.
pub const ORT_EXPECTED: &str = "1.31.1";

/// `okf --version --json`: what a program checks before it uses a binary it
/// found on `PATH` (OKF-10). Keys stay exactly these five.
pub fn version_report() -> Json {
    serde_json::json!({
        "version": crate::version(),
        "contract": CONTRACT,
        "features": build_features(),
        "ort": if cfg!(feature = "embed") {
            Json::String(ORT_EXPECTED.to_string())
        } else {
            Json::Null
        },
        "lbug": lbug_version(),
    })
}

/// The ladybug crate this build links, `null` without the `store` feature.
#[cfg(feature = "store")]
fn lbug_version() -> Json {
    Json::String(lbug::VERSION.to_string())
}

#[cfg(not(feature = "store"))]
fn lbug_version() -> Json {
    Json::Null
}

/// The smallest surface the adapters (MCP/HTTP/Python) need. Keeping it a
/// trait lets `okf-mcp --connect` proxy to `okf serve` without owning a DB.
pub trait OpClient: Send + Sync {
    fn call(&self, op: &str, params: &Map<String, Json>) -> Result<Json>;
}

pub fn is_op(name: &str) -> bool {
    // `lint` and `produce` are CLI/parity verbs implemented by this crate but
    // not part of the public 0.15 `OPS` vocabulary (which has 30 entries).
    OP_NAMES.contains(&name) || READ_OPS.contains(&name) || WRITE_OPS.contains(&name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_op_has_exactly_one_kind() {
        for name in OP_NAMES.iter().chain(READ_OPS).chain(WRITE_OPS) {
            assert!(
                READ_OPS.contains(name) != WRITE_OPS.contains(name),
                "{name} must be a read or a write op, not both"
            );
        }
    }

    #[test]
    fn the_catalog_lists_each_op_once() {
        let catalog = op_catalog();
        // 85 public ops in `OP_NAMES`, plus the CLI/parity verbs `lint` and `produce`.
        assert_eq!(catalog.len(), 87);
        let mut names: Vec<_> = catalog.iter().map(|o| o.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 87);
        assert_eq!(catalog[0].name, "search");
        let reembed = catalog.iter().find(|o| o.name == "reembed").unwrap();
        assert_eq!((reembed.kind, reembed.job), (OpKind::Write, true));
        let json = serde_json::to_value(&catalog[0]).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"name": "search", "kind": "read", "job": false})
        );
    }

    #[test]
    fn the_session_ops_are_37_known_router_ops() {
        assert_eq!(SESSION_OPS.len(), 37);
        assert_eq!(SESSION_CONTROL_OPS, &["ping", "status"]);
        for name in SESSION_OPS {
            assert!(OP_NAMES.contains(name), "{name} is not in OP_NAMES");
        }
        let mut unique: Vec<&str> = SESSION_OPS.to_vec();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 37);
        assert!(is_session_op("ping") && is_session_op("status"));
        assert!(!is_session_op("search"));
    }

    #[test]
    fn the_version_report_has_the_five_keys() {
        let report = version_report();
        let keys: Vec<&str> = report
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, ["version", "contract", "features", "ort", "lbug"]);
        assert_eq!(report["version"], crate::version());
        assert_eq!(report["contract"], "okf-ops/1");
        assert_eq!(report["features"], serde_json::json!(build_features()));
        assert_eq!(report["ort"].is_string(), cfg!(feature = "embed"));
        assert_eq!(report["lbug"].is_string(), cfg!(feature = "store"));
    }

    #[test]
    fn contracts_match_on_the_major() {
        assert!(contract_compatible("okf-ops/1"));
        assert!(contract_compatible("okf-ops/1.3"));
        assert!(!contract_compatible("okf-ops/2"));
        assert!(!contract_compatible("ops/1"));
        assert!(!contract_compatible(""));
    }
}
