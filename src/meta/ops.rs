//! The op vocabulary: names, read/write split, and the client trait.
//!
//! In `meta` so a client-only build (no graph database) can name ops and
//! implement `OpClient`. The `Router` lives in `ops` (feature `store`).

use crate::error::Result;
use serde_json::{Map, Value as Json};

/// The canonical operation vocabulary (30 requests; `init` is local-only).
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
];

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
