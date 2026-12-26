//! The typed op contract `okf-ops/1` (0.17, OKF-3).
//!
//! Each op has a params type that serializes to exactly what `POST /ops/{op}`
//! takes, and an output type for its `data`. A client calls an op with
//! [`crate::client::OkfClient::call`] and gets the output back typed.
//!
//! Two rules keep the types honest against a server that evolves:
//!
//! - Optional params are omitted when `None`, so the server applies its own
//!   defaults (and its "this param needs that one" checks see nothing).
//! - Every params and output type has a flattened `rest` map. Params a
//!   newer server accepts can be passed through it, and output fields this
//!   version does not type are kept there instead of dropped.
//!
//! The fixtures in `tests/contract/okf-ops-1/` are real calls recorded from
//! the parity runner; a test round-trips each one through these types. A
//! client in another repository (Silk) runs the same fixtures. Changing an
//! existing fixture needs a new contract major (`scripts/check_contract_fixtures.py`).
//!
//! The error envelope is Python 0.15's `{code, message, fields, remedy}`;
//! `remedy` is the sentence a person can act on and `fields` the details.
//! [`crate::error::ErrorCategory`] maps each code to what it means.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::ops::OpInfo;

/// An op with typed params; the value is the request body.
pub trait Op: Serialize {
    /// The op's name in `POST /ops/{name}`.
    const NAME: &'static str;
    /// The type of the envelope's `data`.
    type Output: DeserializeOwned + Serialize;
}

/// `GET /health`: who owns the database and what it speaks.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Health {
    pub db_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    #[serde(default)]
    pub ops: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lanes: Option<Value>,
    /// `okf-ops/<major>`; absent from okfgraph 0.16 and older.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contract: Option<String>,
    /// The serving crate's version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Optional engines the server was built with (`embed`, `pdf`, ...).
    #[serde(default)]
    pub features: Vec<String>,
    #[serde(default)]
    pub op_catalog: Vec<OpInfo>,
    /// The graph's vector-space pin next to the engine's, per lane (0.17).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pins: Option<PinReport>,
    /// Whether every route but `GET /health` wants the bearer token (0.18).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth: Option<bool>,
    /// Live client leases (0.18, OKF-6).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leases: Option<u64>,
    /// Jobs not yet finished (0.18).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jobs: Option<u64>,
    /// `--idle-exit` in seconds, `None` when the owner never exits on idle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_exit: Option<f64>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// `/health.pins`: a mismatch is visible here before an op is refused.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PinReport {
    pub embed: LanePin,
    pub image: LanePin,
    /// An empty graph takes the first engine's pins.
    #[serde(default)]
    pub empty: Option<bool>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// One lane's pins. `engine_pin` is `None` until the engine has loaded
/// (`/health` never loads one); `matches` is `None` when a side is unknown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LanePin {
    #[serde(default)]
    pub db_pin: Option<String>,
    #[serde(default)]
    pub engine_pin: Option<String>,
    #[serde(default)]
    pub engine_loaded: bool,
    #[serde(default, rename = "match")]
    pub matches: Option<bool>,
}

/// One search result: a concept, a chunk or an image, by `target`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concept_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relevance_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_score: Option<f64>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// A concept row, as `get_by_id` and `traverse` return it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Concept {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<String>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// One entry of `list_directory`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DirectoryEntry {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// One entry of `list_deleted`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DeletedEntry {
    pub concept_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deleted_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recoverable: Option<bool>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// Declare a result struct: required fields, optional fields, and `rest`.
macro_rules! result {
    ($(#[$m:meta])* $name:ident { $( $req:ident : $rty:ty ),* $(,)? } [ $( $opt:ident : $oty:ty ),* $(,)? ]) => {
        $(#[$m])*
        #[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
        pub struct $name {
            $( pub $req: $rty, )*
            $( #[serde(default, skip_serializing_if = "Option::is_none")] pub $opt: Option<$oty>, )*
            /// Fields this contract version does not type.
            #[serde(flatten)]
            pub rest: Map<String, Value>,
        }
    };
}

result!(/// `embed`: one vector per text.
    EmbedResult { vectors: Vec<Vec<f64>>, dim: u32, model_id: String } [task: String]);
result!(/// `update`: which fields changed.
    UpdateResult { concept_id: String, changed: Vec<String> } [path: String]);
result!(/// `supersede`: the old and the new concept.
    SupersedeResult { old: String, new: String } [old_path: String, new_path: String]);
result!(/// `delete`: soft-deleted until `recoverable_until`.
    DeleteResult { concept_id: String, deleted: bool } [recoverable_until: String, trashed_files: Vec<String>]);
result!(/// `recover_deleted`.
    RecoverResult { concept_id: String, recovered: bool } [restored_files: Vec<String>]);
result!(/// `purge_deleted`: how many concepts were removed for good.
    PurgeResult { purged: u64 } []);
result!(/// `reindex`.
    ReindexResult { rebuilt: bool } []);
result!(/// `repair_links`.
    RepairResult { repaired: u64 } []);
result!(/// `export_concept`: where the file went.
    ExportConceptResult { concept_id: String, path: String } []);
result!(/// `export_bundle`.
    ExportBundleResult { concept_ids: Vec<String>, output_dir: String } [flavor: String]);
result!(/// `import_file`.
    ImportFileResult { concept_id: String } []);
result!(/// `import_files` and `import_bundle`.
    ImportResult { concept_ids: Vec<String> } [failed: Vec<Value>]);
result!(/// `reembed` (also a job, OKF-5): what was, or would be, re-embedded.
    ReembedResult { } [dry_run: bool, concepts: u64, chunks: u64, model_id: String, precision: String, images: Value]);

/// Declare every op: its params struct, its output, and the fixture check.
macro_rules! ops {
    ($(
        $(#[$m:meta])*
        $name:literal => $params:ident -> $out:ty
            { $( $req:ident : $rty:ty ),* $(,)? }
            [ $( $opt:ident : $oty:ty ),* $(,)? ]
    )*) => {
        $(
            $(#[$m])*
            #[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
            pub struct $params {
                $( pub $req: $rty, )*
                $( #[serde(default, skip_serializing_if = "Option::is_none")] pub $opt: Option<$oty>, )*
                /// Params this contract version does not type; sent as given.
                #[serde(flatten)]
                pub rest: Map<String, Value>,
            }

            impl Op for $params {
                const NAME: &'static str = $name;
                type Output = $out;
            }
        )*

        /// Every op with typed params, in contract order.
        pub const TYPED_OPS: &[&str] = &[$($name),*];

        /// Round-trip one recorded call through its types (fixture tests).
        #[cfg(test)]
        pub(crate) fn roundtrip(op: &str, params: &Value, data: &Value) -> Result<(Value, Value), String> {
            match op {
                $( $name => Ok((rt::<$params>(params)?, rt::<$out>(data)?)), )*
                _ => Err(format!("no typed op {op:?}")),
            }
        }
    };
}

ops! {
    /// `search`: concepts, chunks or images for a query or a neighbourhood.
    "search" => SearchParams -> Vec<SearchHit> { query: String } [
        target: String, rank: String, limit: u32, offset: u32, hops: u32, near_id: String,
        recency: f64, recency_weight: f64, efs: u32, dedupe: bool, rerank: bool,
        r#where: Map<String, Value>, hub_rerank: bool, hub_weight: f64, expand: bool,
        query_vector: Vec<f64>, concept_type: String, tags: Vec<String>, parent_id: String,
        include_chunks: bool, max_chunks_per_doc: u32, context_hops: u32, since: String,
        until: String, exclude_tags: Vec<String>, link_kinds: Vec<String>, retrieval: String,
    ]
    /// `read`: a concept's body, chunks, context or markdown (`include`).
    "read" => ReadParams -> Value { concept_id: String } [include: String, max_tokens: u32]
    /// `traverse`: walk links from `start_id`.
    "traverse" => TraverseParams -> Vec<Concept> { start_id: String } [
        relationship: String, direction: String, node_type: String, target_id: String,
        target: String, depth: u32, max_path_length: u32, link_kinds: Vec<String>,
    ]
    /// `embed`: vectors from the graph's text engine.
    "embed" => EmbedParams -> EmbedResult { texts: Vec<String> } [task: String]
    /// `ingest`: convert a source (`kind`: md, bib, thoughts, pdf, image) into concepts.
    "ingest" => IngestParams -> Value { kind: String } [
        md_path: String, bib_path: String, pdf_path: String, image_path: String,
        caption: String, concept_id: String,
        tags: Vec<String>, extra: Map<String, Value>, topic: String, materialize: bool,
        description: String, r#type: String, related: Value, thoughts: Value, title: String,
        folder: String, output_dir: String, auto_import: bool, force: bool, mode: String,
        rebuild: bool, routing_mode: String, extract_images: bool, render_dpi: u32,
        min_figure_area_pts: f64, append_unreferenced_images: bool,
    ]
    /// `export_bundle`: write concepts out as markdown.
    "export_bundle" => ExportBundleParams -> ExportBundleResult { output_dir: String } [
        directory_id: String, concept_type: String, tags: Vec<String>, flavor: String,
    ]
    /// `export_concept`: write one concept out.
    "export_concept" => ExportConceptParams -> ExportConceptResult { concept_id: String, output_dir: String } [flavor: String]
    /// `import_bundle`: import the bundle root (or `bundle_path`).
    "import_bundle" => ImportBundleParams -> ImportResult { } [
        bundle_path: String, force: bool, prune_missing: bool, mode: String, batch_size: u32,
        rebuild: bool,
    ]
    /// `import_file`: import one markdown file.
    "import_file" => ImportFileParams -> ImportFileResult { file_path: String } [
        identity_root: String, force: bool, mode: String, batch_size: u32, rebuild: bool,
    ]
    /// `import_files`: import several files.
    "import_files" => ImportFilesParams -> ImportResult { paths: Vec<String> } [
        identity_root: String, force: bool, mode: String, batch_size: u32, rebuild: bool,
    ]
    /// `sync`: run a producer and import what it wrote.
    "sync" => SyncParams -> Value { producer: String } [source: String, output_dir: String, prefix: String]
    /// `update`: change a concept's title, tags, extra fields or relations.
    "update" => UpdateParams -> UpdateResult { concept_id: String } [
        title: String, tags: Vec<String>, add_tags: Vec<String>, remove_tags: Vec<String>,
        extra: Map<String, Value>, relations: Value, force: bool,
    ]
    /// `supersede`: mark `old_id` as replaced by `new_id`.
    "supersede" => SupersedeParams -> SupersedeResult { old_id: String, new_id: String } [force: bool]
    /// `delete`: soft-delete a concept (recoverable for 24 h).
    "delete" => DeleteParams -> DeleteResult { concept_id: String } [remove_file: bool]
    /// `doctor`: check the graph; `fix` repairs what it can.
    "doctor" => DoctorParams -> Value { } [stale_days: u32, fix: bool, strict: bool, cache_dir: String]
    /// `diff`: compare two graphs (or the graph with its sources).
    "diff" => DiffParams -> Value { } [old: String, new: String]
    /// `reindex`: rebuild the search indexes.
    "reindex" => ReindexParams -> ReindexResult { } [if_dirty: bool]
    /// `reembed`: re-embed every concept with the configured engine (a job).
    /// `images` is `strict` (refuse when stored vision vectors cannot answer
    /// to the new text model), `reembed` or `demote`.
    "reembed" => ReembedParams -> ReembedResult { } [dry_run: bool, images: String]
    /// `pin_info`: the graph's model, precision and space pins.
    "pin_info" => PinInfoParams -> Value { } []
    /// `lanes`: the embed, rerank and image lanes this owner uses.
    "lanes" => LanesParams -> Value { } []
    /// `list_broken_links`.
    "list_broken_links" => ListBrokenLinksParams -> Vec<Value> { } []
    /// `repair_links`: retarget links that now resolve.
    "repair_links" => RepairLinksParams -> RepairResult { } []
    /// `list_deleted`: soft-deleted concepts.
    "list_deleted" => ListDeletedParams -> Vec<DeletedEntry> { } []
    /// `recover_deleted`: undo a soft delete.
    "recover_deleted" => RecoverDeletedParams -> RecoverResult { concept_id: String } []
    /// `purge_deleted`: remove soft-deleted concepts for good.
    "purge_deleted" => PurgeDeletedParams -> PurgeResult { } [older_than: u64]
    /// `detach`: keep the graph, drop its tie to the source files.
    "detach" => DetachParams -> Value { } [verify: bool, force: bool, bundle_path: String]
    /// `list_images`: a concept's images.
    "list_images" => ListImagesParams -> Vec<Value> { concept_id: String } []
    /// `get_image`: one image asset, with its bytes.
    "get_image" => GetImageParams -> Value { asset_id: String } []
    /// `get_by_id`: one concept, or `null`.
    "get_by_id" => GetByIdParams -> Option<Concept> { concept_id: String } []
    /// `list_directory`: the concepts under a directory concept.
    "list_directory" => ListDirectoryParams -> Vec<DirectoryEntry> { } [directory_id: String]
    /// `lint`: check a bundle directory (CLI verb, also served).
    "lint" => LintParams -> Value { } [bundle_dir: String, identity: String]
    /// `produce`: write a bundle from a source (CLI verb, also served).
    "produce" => ProduceParams -> Value { source_type: String } [
        source_path: String, output_dir: String, prefix: String, overwrite: bool,
    ]
    /// `provenance_record_commit`: close live events at a Git commit.
    "provenance_record_commit" => ProvenanceRecordCommitParams -> Value { repo: String, sha: String } [
        committed_at: i64, message: String, paths: Vec<String>,
    ]
    /// `provenance_record_edit`: append one batch of EditEvents atomically.
    "provenance_record_edit" => ProvenanceRecordEditParams -> Value { repo: String, events: Vec<Value> } [
        head: Map<String, Value>,
    ]
    /// `provenance_verify_chain`: verify every chain link and digest.
    "provenance_verify_chain" => ProvenanceVerifyChainParams -> Value { repo: String } []
    /// `provenance_edit_history`: newest-first events with targets and rationale.
    "provenance_edit_history" => ProvenanceEditHistoryParams -> Value { repo: String } [
        canonical_ids: Vec<String>, limit: i64, since: i64,
    ]
    /// `provenance_agent_blame`: latest event per target/file plus chain summary.
    "provenance_agent_blame" => ProvenanceAgentBlameParams -> Value { repo: String, canonical_id: String } []
    /// `annotations_create`: mint and lint one annotation/comment.
    "annotations_create" => AnnotationsCreateParams -> Value { repo: String, kind: String, about: String, body: String } []
    /// `annotations_revise`: append a revised annotation/comment revision.
    "annotations_revise" => AnnotationsReviseParams -> Value { repo: String, id: String, body: String } []
    /// `annotations_retire`: close a live annotation/comment.
    "annotations_retire" => AnnotationsRetireParams -> Value { repo: String, id: String } []
    /// `annotations_on`: live annotation rows anchored to one target.
    "annotations_on" => AnnotationsOnParams -> Value { repo: String, about: String } [
        include_retired: bool,
    ]
    /// `annotations_comments_on`: live comment rows anchored to one target.
    "annotations_comments_on" => AnnotationsCommentsOnParams -> Value { repo: String, about: String } []
    /// `annotations_open_items`: unchecked task-list items under a scope.
    "annotations_open_items" => AnnotationsOpenItemsParams -> Value { repo: String } [
        scope: String,
    ]
    /// `annotations_versions`: one annotation/comment revision chain.
    "annotations_versions" => AnnotationsVersionsParams -> Value { repo: String, id: String } []
    /// `annotations_export`: the `coderadar.annotations.v1` document.
    "annotations_export" => AnnotationsExportParams -> Value { repo: String } []
    /// `annotations_import`: validate and import a v1 annotations document.
    "annotations_import" => AnnotationsImportParams -> Value { repo: String, document: Value, on_conflict: String } []
    /// `annotations_enrich`: batched annotations/comments/items/recent edits by id.
    "annotations_enrich" => AnnotationsEnrichParams -> Value { repo: String, canonical_ids: Vec<String> } []
    /// `code_entities_upsert_embeddings`: write deduplicated CodeEntity vectors.
    "code_entities_upsert_embeddings" => CodeEntitiesUpsertEmbeddingsParams -> Value {
        repo: String, model: String, preprocess_version: i64, items: Vec<Value>
    } [precision: String]
    /// `code_entities_search`: HNSW search over CodeEntity vectors.
    "code_entities_search" => CodeEntitiesSearchParams -> Value { repo: String, vector: Vec<f64> } [
        k: i64, filter: Value, model: String, preprocess_version: i64, dimension: i64, precision: String,
    ]
    /// `code_entities_embedding_pins`: the CodeEntity vector-space pins for a repo.
    "code_entities_embedding_pins" => CodeEntitiesEmbeddingPinsParams -> Value { repo: String } []
    /// `transcript_create` (0.20): new conversation.
    "transcript_create" => TranscriptCreateParams -> Value {} [conv_id: String, title: String, agent: String]
    /// `transcript_fork` (0.20): a conversation that starts at an entry of another.
    "transcript_fork" => TranscriptForkParams -> Value { conv_id: String } [at: String, title: String, new_conv_id: String, agent: String]
    /// `transcript_append` (0.20): append messages under the leaf.
    "transcript_append" => TranscriptAppendParams -> Value { conv_id: String } [message: Value, messages: Vec<Value>, run_id: String, files: Vec<String>, expected_seq: i64, blob_threshold: i64]
    /// `transcript_compact` (0.20): summarize the context window before an entry.
    "transcript_compact" => TranscriptCompactParams -> Value { conv_id: String, summary: String, first_kept: String } [meta: Value, expected_seq: i64]
    /// `transcript_rewind` (0.20): move the leaf back, optionally leaving a branch summary.
    "transcript_rewind" => TranscriptRewindParams -> Value { conv_id: String } [to: String, summary: String, expected_seq: i64]
    /// `transcript_redact` (0.20): clear one entry's content.
    "transcript_redact" => TranscriptRedactParams -> Value { id: String } []
    /// `transcript_head` (0.20): a conversation's head, now or as of a time.
    "transcript_head" => TranscriptHeadParams -> Value { conv_id: String } [as_of: Value]
    /// `transcript_entry` (0.20): one entry.
    "transcript_entry" => TranscriptEntryParams -> Value { id: String } [inline_blobs: bool]
    /// `transcript_path` (0.20): the entries from the root to the leaf.
    "transcript_path" => TranscriptPathParams -> Value { conv_id: String } [as_of: Value, inline_blobs: bool, limit: i64]
    /// `transcript_context` (0.20): the newest compaction and the entries it keeps.
    "transcript_context" => TranscriptContextParams -> Value { conv_id: String } [as_of: Value, inline_blobs: bool]
    /// `transcript_list` (0.20): conversations, newest first.
    "transcript_list" => TranscriptListParams -> Value {} [limit: i64]
    /// `blob_put` (0.20): store base64 bytes by content hash.
    "blob_put" => BlobPutParams -> Value { data: String } [mime: String]
    /// `blob_get` (0.20): one base64 range of a blob.
    "blob_get" => BlobGetParams -> Value { hash: String } [offset: i64, len: i64]
    /// `plan_start` (0.20): a goal and its initial tasks.
    "plan_start" => PlanStartParams -> Value { goal: String, actor: String } [plan_id: String, acceptance: Vec<String>, tasks: Vec<Value>, rationale: String]
    /// `plan_get` (0.20): the plan, now or as of a time.
    "plan_get" => PlanGetParams -> Value {} [plan_id: String, as_of: Value]
    /// `plan_revisions` (0.20): revision entries, newest first.
    "plan_revisions" => PlanRevisionsParams -> Value {} [plan_id: String, limit: i64]
    /// `task_add` (0.20): add a task.
    "task_add" => TaskAddParams -> Value { title: String, actor: String } [plan_id: String, parent: String, note: String, rationale: String, expected_revision: i64]
    /// `task_update` (0.20): change an open task's status, title or note.
    "task_update" => TaskUpdateParams -> Value { task_id: String, actor: String } [plan_id: String, status: String, title: String, note: String, rationale: String, expected_revision: i64]
    /// `task_complete` (0.20): close a task as done.
    "task_complete" => TaskCompleteParams -> Value { task_id: String, actor: String, rationale: String } [plan_id: String, note: String, expected_revision: i64]
    /// `task_rescope` (0.20): drop a task or change its title (a deviation).
    "task_rescope" => TaskRescopeParams -> Value { task_id: String, actor: String, rationale: String } [plan_id: String, drop: bool, title: String, note: String, expected_revision: i64]
    /// `goal_revise` (0.20): revise the goal text or acceptance (a deviation).
    "goal_revise" => GoalReviseParams -> Value { actor: String, rationale: String } [plan_id: String, text: String, acceptance: Vec<String>, expected_revision: i64]
    /// `task_claim` (0.20): claim a task for an actor, or release it.
    "task_claim" => TaskClaimParams -> Value { task_id: String, actor: String } [plan_id: String, run_id: String, release: bool, expected_revision: i64]
    /// `history_run_start` (0.20): start (or fill in) a run.
    "history_run_start" => HistoryRunStartParams -> Value { run_id: String } [agent: String, session: String, goal: String, owner: String]
    /// `history_turn_append` (0.20): record one turn of a run.
    "history_turn_append" => HistoryTurnAppendParams -> Value { run_id: String, index: i64, role: String } [text: String, tools: Vec<String>, files: Vec<String>]
    /// `history_run_finish` (0.20): finish a run.
    "history_run_finish" => HistoryRunFinishParams -> Value { run_id: String, status: String } [summary: String]
    /// `history_compact` (0.20): mark turns of a run as dropped.
    "history_compact" => HistoryCompactParams -> Value { run_id: String, dropped: Vec<i64>, rationale: String } [kept: i64]
    /// `history_reap` (0.20): interrupt a dead owner's runs and release their claims.
    "history_reap" => HistoryReapParams -> Value { owner: String } []
    /// `history_run` (0.20): one run.
    "history_run" => HistoryRunParams -> Value { run_id: String } []
    /// `history_runs` (0.20): runs, newest first.
    "history_runs" => HistoryRunsParams -> Value {} [agent: String, session: String, status: String, owner: String, limit: i64]
    /// `history_turns` (0.20): a run's turns by index.
    "history_turns" => HistoryTurnsParams -> Value { run_id: String } [include_superseded: bool]
    /// `history_compactions` (0.20): a run's compactions.
    "history_compactions" => HistoryCompactionsParams -> Value { run_id: String } []
    /// `history_touched` (0.20): files the turns touched.
    "history_touched" => HistoryTouchedParams -> Value {} [run_id: String]
    /// `history_used` (0.20): tools the turns used.
    "history_used" => HistoryUsedParams -> Value {} [run_id: String]
    /// `history_recall` (0.20): full-text recall over turns and runs.
    "history_recall" => HistoryRecallParams -> Value { query: String } [top_k: i64, kinds: Vec<String>]
    /// `session_stats` (0.20): row counts per session table.
    "session_stats" => SessionStatsParams -> Value {} []
    /// `session_export` (0.20): the `okfgraph.session.v1` document.
    "session_export" => SessionExportParams -> Value {} []
    /// `session_import` (0.20): import a session document into an empty session.
    "session_import" => SessionImportParams -> Value { document: Value } []
}

/// An op that may run as a background job (`JOB_OPS`).
///
/// [`crate::client::OkfClient::submit_job`] takes only these, so submitting
/// an op the server would refuse does not compile. `reembed` and
/// `import_files` report progress and stop at a batch boundary when
/// cancelled; the others can be cancelled only while queued.
pub trait JobOp: Op {}

impl JobOp for ReembedParams {}
impl JobOp for ImportFilesParams {}
impl JobOp for ImportBundleParams {}
impl JobOp for SyncParams {}
impl JobOp for ProduceParams {}
impl JobOp for ReindexParams {}
impl JobOp for ExportBundleParams {}

/// `progress` in a job view: one object a progress bar can read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct JobProgress {
    /// `done / total`, or `None` while the total is unknown.
    #[serde(default)]
    pub fraction: Option<f64>,
    #[serde(default)]
    pub done: u64,
    #[serde(default)]
    pub total: u64,
    /// What the job is doing (its `phase`).
    #[serde(default)]
    pub message: Option<String>,
}

/// One Server-Sent Event of `GET /jobs/{id}/events` (OKF-5).
#[derive(Debug, Clone, PartialEq)]
pub struct JobEvent {
    /// `progress`, or the final `done` / `failed` / `cancelled`.
    pub event: String,
    /// The job's view when the event was sent (the final one has `result`).
    pub job: JobStatus,
}

impl JobEvent {
    /// Whether this is the last event of the stream.
    pub fn is_final(&self) -> bool {
        matches!(self.event.as_str(), "done" | "failed" | "cancelled")
    }
}

/// `POST /leases` and its renewal (OKF-6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lease {
    pub lease_id: String,
    /// Seconds until the lease expires unless renewed.
    pub ttl: f64,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// A job's id, as `POST /jobs` returns it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct JobId(pub String);

impl std::fmt::Display for JobId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Where a job is. `Cancelling` means a cancel was asked for and the job
/// stops at its next checkpoint; finished batches stay committed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobState {
    Queued,
    Running,
    Cancelling,
    Done,
    Failed,
    Cancelled,
    /// A state a newer server added.
    #[serde(other)]
    Unknown,
}

impl JobState {
    /// Whether the job will not change any more.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Cancelled)
    }
}

/// `POST /jobs`: the accepted job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobTicket {
    pub job: JobId,
    pub status: JobState,
    pub op: String,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// `GET /jobs/{id}`: a job's state and progress (Python 0.15's job view).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobStatus {
    pub id: JobId,
    pub op: String,
    pub status: JobState,
    /// The params the job was submitted with.
    #[serde(default)]
    pub kwargs: Map<String, Value>,
    /// What the job is doing now (`reembed`: `concepts`, `chunks`, ...).
    #[serde(default)]
    pub phase: Option<String>,
    #[serde(default)]
    pub done: u64,
    #[serde(default)]
    pub total: u64,
    /// Unix seconds (a float, so a server sending fractions still decodes).
    #[serde(default)]
    pub submitted: f64,
    #[serde(default)]
    pub started: Option<f64>,
    #[serde(default)]
    pub finished: Option<f64>,
    /// The op's output once done (a cancelled reembed: its partial counts).
    /// `GET /jobs` leaves it out; read it from `GET /jobs/{id}`.
    #[serde(default)]
    pub result: Value,
    /// The error envelope body of a failed job.
    #[serde(default)]
    pub error: Option<Value>,
    /// Seconds since the job started, to a tenth.
    #[serde(default)]
    pub elapsed: f64,
    /// `phase`, `done` and `total` as one object (0.18).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<JobProgress>,
    /// Whether a cancel can stop the job now: `reembed` and `import_files`
    /// stop at their next batch; other jobs only before they start (0.18).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancellable: Option<bool>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

impl JobStatus {
    /// `done / total`, when the job reports a total.
    pub fn fraction(&self) -> Option<f64> {
        (self.total > 0).then(|| self.done as f64 / self.total as f64)
    }

    /// The finished job's output, typed as its op's output.
    pub fn output<P: JobOp>(&self) -> crate::error::Result<Option<P::Output>> {
        if self.result.is_null() {
            return Ok(None);
        }
        serde_json::from_value(self.result.clone())
            .map(Some)
            .map_err(|err| {
                crate::error::OkfError::internal(err.to_string(), "serde_json").op(P::NAME)
            })
    }

    /// The failed job's error, typed.
    pub fn failure(&self) -> Option<crate::error::OkfError> {
        self.error
            .as_ref()
            .map(crate::error::OkfError::from_error_value)
    }
}

#[cfg(test)]
fn rt<T: Serialize + DeserializeOwned>(value: &Value) -> Result<Value, String> {
    let typed: T = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    serde_json::to_value(&typed).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::ops::{contract_major, op_catalog, CONTRACT};
    use std::path::PathBuf;

    fn fixture_dir() -> PathBuf {
        let major = contract_major(CONTRACT).unwrap();
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/contract/okf-ops-{major}"))
    }

    /// `null` and an absent key read the same through an `Option`.
    fn strip_nulls(value: &Value) -> Value {
        match value {
            Value::Object(map) => Value::Object(
                map.iter()
                    .filter(|(_, v)| !v.is_null())
                    .map(|(k, v)| (k.clone(), strip_nulls(v)))
                    .collect(),
            ),
            Value::Array(items) => Value::Array(items.iter().map(strip_nulls).collect()),
            other => other.clone(),
        }
    }

    #[test]
    fn every_served_op_is_typed_and_has_fixtures() {
        for op in op_catalog() {
            assert!(
                TYPED_OPS.contains(&op.name.as_str()),
                "{} has no params type",
                op.name
            );
            let path = fixture_dir().join(format!("{}.json", op.name));
            assert!(
                path.is_file(),
                "{} has no fixture at {}",
                op.name,
                path.display()
            );
        }
        assert_eq!(TYPED_OPS.len(), op_catalog().len());
    }

    #[test]
    fn recorded_calls_round_trip_through_the_types() {
        let mut checked = 0;
        for op in TYPED_OPS {
            let path = fixture_dir().join(format!("{op}.json"));
            let text = std::fs::read_to_string(&path).unwrap();
            let fixture: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(fixture["op"], *op, "{}", path.display());
            assert_eq!(fixture["contract"], CONTRACT, "{}", path.display());
            let examples = fixture["examples"].as_array().unwrap();
            assert!(!examples.is_empty(), "{op} has no examples");
            for (i, ex) in examples.iter().enumerate() {
                let (params, data) = roundtrip(op, &ex["params"], &ex["data"])
                    .unwrap_or_else(|e| panic!("{op} example {i}: {e}"));
                assert_eq!(
                    strip_nulls(&params),
                    strip_nulls(&ex["params"]),
                    "{op} example {i} params"
                );
                assert_eq!(
                    strip_nulls(&data),
                    strip_nulls(&ex["data"]),
                    "{op} example {i} data"
                );
                checked += 1;
            }
        }
        assert!(checked >= TYPED_OPS.len());
    }

    #[test]
    fn job_ops_are_the_ones_the_server_runs_as_jobs() {
        fn is_job_op<P: JobOp>() -> &'static str {
            P::NAME
        }
        assert_eq!(
            crate::meta::ops::JOB_OPS,
            &[
                is_job_op::<ReembedParams>(),
                is_job_op::<ImportFilesParams>(),
                is_job_op::<ImportBundleParams>(),
                is_job_op::<SyncParams>(),
                is_job_op::<ProduceParams>(),
                is_job_op::<ReindexParams>(),
                is_job_op::<ExportBundleParams>(),
            ]
        );
    }

    #[test]
    fn job_views_read_as_typed_status() {
        // The shape `GET /jobs/{id}` sends (server::JobView).
        let view = serde_json::json!({
            "id": "6749a1b20001", "op": "reembed", "status": "cancelled",
            "kwargs": {"dry_run": false}, "phase": "chunks", "done": 2, "total": 8,
            "submitted": 1, "started": 2, "finished": 3,
            "result": {"dry_run": false, "concepts": 2, "chunks": 0, "cancelled": true},
            "error": null, "elapsed": 1.0
        });
        let status: JobStatus = serde_json::from_value(view).unwrap();
        assert_eq!(status.status, JobState::Cancelled);
        assert!(status.status.is_terminal());
        assert_eq!(status.fraction(), Some(0.25));
        let out = status.output::<ReembedParams>().unwrap().unwrap();
        assert_eq!(out.dry_run, Some(false));
        assert_eq!(out.rest["cancelled"], Value::Bool(true));
        assert!(status.failure().is_none());
        assert!(status.rest.is_empty(), "{:?}", status.rest);

        let odd: JobState = serde_json::from_value(Value::String("paused".into())).unwrap();
        assert_eq!(odd, JobState::Unknown);
        assert!(!JobState::Cancelling.is_terminal());
    }

    #[test]
    fn optional_params_are_left_out() {
        let params = SearchParams {
            query: "retrieval".into(),
            limit: Some(5),
            ..Default::default()
        };
        assert_eq!(
            serde_json::to_value(&params).unwrap(),
            serde_json::json!({"query": "retrieval", "limit": 5})
        );
        let mut params = ReadParams {
            concept_id: "alpha".into(),
            ..Default::default()
        };
        params.rest.insert("future_flag".into(), Value::Bool(true));
        assert_eq!(
            serde_json::to_value(&params).unwrap(),
            serde_json::json!({"concept_id": "alpha", "future_flag": true})
        );
        let filter = SearchParams {
            query: "q".into(),
            r#where: Some(Map::new()),
            ..Default::default()
        };
        assert_eq!(
            serde_json::to_value(&filter).unwrap()["where"],
            serde_json::json!({})
        );
    }
}
