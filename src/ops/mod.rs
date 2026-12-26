//! Typed operation requests/results plus the `call(Op, Value)` escape hatch.
//!
//! M1 implements the read-only slice; write/ingest ops land in Stage B.

#[cfg(any(feature = "embed", feature = "external"))]
use crate::embed::RerankerPool;
use crate::embed::{check_engine_pins, Embedder, EmbedderPool, Pools, Task};
use crate::error::{OkfError, Result};
use crate::markdown;
use crate::pycompat::from_json;
use crate::search::{self, DEDUPE_COSINE};
use crate::settings::Settings;
use crate::store::Store;
use serde_json::{Map, Value as Json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub use crate::meta::ops::{is_op, OpClient, OP_NAMES, READ_OPS, WRITE_OPS};

impl OpClient for Router {
    fn call(&self, op: &str, params: &Map<String, Json>) -> Result<Json> {
        Router::call(self, op, params)
    }
}

#[derive(Debug, Clone)]
pub struct Router {
    store: Store,
    settings: Settings,
    embedder: EmbedderPool,
    pools: Pools,
    #[cfg(any(feature = "embed", feature = "external"))]
    reranker: RerankerPool,
    write_lock: std::sync::Arc<std::sync::Mutex<()>>,
    db_created: bool,
    reembed_active: Arc<AtomicBool>,
    /// `check_engine_pins` is a safety gate, not a per-query workload: the
    /// oracle validates pins when the lazy session opens. Cache the first
    /// successful check and invalidate on writes/reembeds that can move pins.
    pin_checked: Arc<AtomicBool>,
}

impl Router {
    fn db_created_for(settings: &Settings) -> bool {
        settings.db_path == ":memory:" || !Path::new(&settings.db_path).exists()
    }

    /// Every constructor adopts the settings from the opened `Store`. The
    /// store is the only component that knows the width actually stored in
    /// the v10 schema, so keeping the caller's copy here used to let a 3-dim
    /// graph be opened with 512-dim defaults and fail on first embed.
    fn from_store(store: Store, db_created: bool) -> Self {
        let settings = store.settings().clone();
        Self {
            store,
            settings,
            embedder: EmbedderPool::new(),
            pools: Pools::new(),
            #[cfg(any(feature = "embed", feature = "external"))]
            reranker: RerankerPool::new(),
            write_lock: std::sync::Arc::new(std::sync::Mutex::new(())),
            db_created,
            reembed_active: std::sync::Arc::new(AtomicBool::new(false)),
            pin_checked: std::sync::Arc::new(AtomicBool::new(false)),
        }
    }

    /// Test hook: embed with `embedder` instead of the configured model.
    /// Every test build gets it: the op tests run without the `server`
    /// feature and still need a stub engine.
    #[cfg(test)]
    pub(crate) fn preload_embedder(&self, embedder: Arc<dyn Embedder>) {
        self.embedder.preload(embedder);
    }
}

/// Cooperative hooks for a long-running op. The job lane passes these so a
/// cancel can stop at a batch boundary instead of waiting for the whole op.
type ProgressFn = Arc<dyn Fn(&str, usize, usize) + Send + Sync>;
type CancelledFn = Arc<dyn Fn() -> bool + Send + Sync>;

/// One phase of a reembed: the progress name, the report key, and the rows
/// it re-encodes.
type ReembedPhase<'a> = (&'a str, &'a str, &'a [(String, String)]);

/// Files per batch of a job-lane `import_files`: the cancel and progress
/// granularity.
pub const IMPORT_JOB_BATCH: usize = 16;

/// The hooks of any cooperative job (`reembed`, `import_files`).
pub type JobControl = ReembedControl;

#[derive(Clone, Default)]
pub struct ReembedControl {
    pub progress: Option<ProgressFn>,
    pub cancelled: Option<CancelledFn>,
}

/// RAII claim on the single reembed slot. The HTTP job lane claims the slot
/// at submission time so a second sync or job reembed is refused instead of
/// silently queueing behind the batch lock.
pub struct ReembedGuard(Arc<AtomicBool>);

impl Drop for ReembedGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn mark_reembed_cancelled(
    report: &mut Json,
    concepts: usize,
    chunks: usize,
    images_caption: usize,
    images_demoted: usize,
    images_vision: usize,
) {
    if let Some(object) = report.as_object_mut() {
        object.insert("cancelled".into(), Json::Bool(true));
        object.insert("resumable".into(), Json::Bool(true));
        object.insert(
            "reembedded".into(),
            serde_json::json!({
                "concepts": concepts,
                "chunks": chunks,
                "images_caption": images_caption,
                "images_demoted": images_demoted,
                "images_vision": images_vision,
            }),
        );
    }
}

/// Record one count inside the report's `images` block.
fn set_images_count(report: &mut Json, key: &str, value: usize) {
    if let Some(images) = report.get_mut("images").and_then(Json::as_object_mut) {
        images.insert(key.into(), Json::from(value));
    }
}

/// What the `image_vision` phase did before it stopped.
#[derive(Debug, Default, Clone, Copy)]
struct VisionPhaseReport {
    /// Vision rows re-encoded and written with their new hash.
    written: usize,
    /// Vision rows already carrying the new encoder's hash, so skipped.
    skipped: usize,
    /// True when the caller's cancel hook stopped the phase mid-run.
    cancelled: bool,
}

/// How a `reembed` treats the graph's ImageAsset rows (`images=` param).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImagePolicy {
    /// Refuse when the stored vision vectors cannot answer to the new text
    /// model; re-encode caption rows only.
    Strict,
    /// Re-encode every vision row from its stored bytes with the configured
    /// vision lane, which must be paired with the new text model.
    Reembed,
    /// Re-encode every image row from text and leave it on the text route.
    Demote,
}

impl ImagePolicy {
    fn parse(raw: Option<String>) -> Result<Self> {
        match raw.as_deref() {
            None | Some("strict") => Ok(Self::Strict),
            Some("reembed") => Ok(Self::Reembed),
            Some("demote") => Ok(Self::Demote),
            Some(other) => Err(OkfError::new(
                "BAD_VALUE",
                format!("images must be strict, reembed or demote, got '{other}'"),
            )
            .op("reembed")
            .field("images", Json::String(other.into()))),
        }
    }
}

/// One ImageAsset row a demote rewrites.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DemoteRow {
    id: String,
    /// The caption the row will carry and be encoded from.
    caption: String,
    /// True when the stored caption was blank, so this text came from the alt
    /// text or the fallback.
    rebuilt: bool,
}

/// What the image preflight decided. It is computed from pins and counts
/// (plus, for a demote, the text a row already carries): no vision engine is
/// opened and the `data` column is never read.
#[derive(Debug, Clone, PartialEq)]
enum ImagePlan {
    /// No ImageAsset rows: no image work, the image index stays as it is.
    None { caption: i64, vision: i64 },
    /// Every image row was encoded by the text engine, or the vision rows
    /// already answer to the configured text model: only captions are
    /// re-encoded and the vision vectors stay untouched.
    CaptionsOnly {
        caption: i64,
        vision: i64,
        /// Set by `strict` when stored vision rows may sit at two encodings:
        /// the pins describe the rows already stored while the configured lane
        /// encodes new ones, and this plan never unifies them.
        encoding: Option<VisionEncoding>,
    },
    /// Every row is re-encoded from text and ends on the text route.
    Demote {
        caption: i64,
        vision: i64,
        rows: Vec<DemoteRow>,
        /// Why this demote holds although the ingest mode is not `text`: an
        /// implicit vision lane ingest routes to captions anyway.
        note: Option<String>,
    },
    /// Every vision row is re-encoded from its stored bytes by the configured
    /// vision lane, and every caption row by the new text engine. Nothing
    /// moves off its route.
    Vision {
        caption: i64,
        vision: i64,
        /// Vision rows with no stored bytes. The planner refuses when there are
        /// any, so a runnable plan always carries 0 here.
        missing: i64,
        /// The configured vision model, when metadata already names it (an
        /// external host only names itself over HTTP, so a dry run defers).
        model: Option<String>,
        /// Whether the configured vision lane writes the new text model's
        /// space; `None` when only an open host could say.
        paired: Option<bool>,
        /// False when a dry run had to leave the identity to the engine.
        resolved: bool,
    },
    /// The graph cannot take the requested policy as it stands.
    Refuse {
        caption: i64,
        vision: i64,
        reason: String,
        remedy: Vec<String>,
    },
}

impl ImagePlan {
    fn label(&self) -> &'static str {
        match self {
            Self::None { .. } => "none",
            Self::CaptionsOnly { .. } => "captions_only",
            Self::Demote { .. } => "demote",
            Self::Vision { .. } => "vision",
            Self::Refuse { .. } => "refuse",
        }
    }

    fn image_rows(&self) -> i64 {
        match self {
            Self::None { caption, vision }
            | Self::CaptionsOnly {
                caption, vision, ..
            }
            | Self::Demote {
                caption, vision, ..
            }
            | Self::Vision {
                caption, vision, ..
            }
            | Self::Refuse {
                caption, vision, ..
            } => caption + vision,
        }
    }

    fn vision_rows(&self) -> i64 {
        match self {
            Self::None { vision, .. }
            | Self::CaptionsOnly { vision, .. }
            | Self::Demote { vision, .. }
            | Self::Vision { vision, .. }
            | Self::Refuse { vision, .. } => *vision,
        }
    }

    /// Vision rows still on the vision route once this plan has run: a demote
    /// leaves none.
    fn vision_kept(&self) -> i64 {
        match self {
            Self::Demote { .. } => 0,
            _ => self.vision_rows(),
        }
    }

    fn caption_rows(&self) -> i64 {
        match self {
            Self::None { caption, .. }
            | Self::CaptionsOnly { caption, .. }
            | Self::Demote { caption, .. }
            | Self::Vision { caption, .. }
            | Self::Refuse { caption, .. } => *caption,
        }
    }

    fn captions_rebuilt(&self) -> Option<usize> {
        match self {
            Self::Demote { rows, .. } => Some(rows.iter().filter(|row| row.rebuilt).count()),
            _ => None,
        }
    }

    fn reason(&self) -> Option<&str> {
        match self {
            Self::Refuse { reason, .. } => Some(reason),
            _ => None,
        }
    }

    fn remedy(&self) -> Vec<String> {
        match self {
            Self::Refuse { remedy, .. } => remedy.clone(),
            _ => Vec::new(),
        }
    }

    fn json(&self) -> Json {
        let mut out = Map::new();
        out.insert("caption".into(), Json::from(self.caption_rows()));
        out.insert("vision".into(), Json::from(self.vision_rows()));
        out.insert("plan".into(), Json::String(self.label().into()));
        if let Some(rebuilt) = self.captions_rebuilt() {
            out.insert("captions_rebuilt".into(), Json::from(rebuilt));
        }
        if let Self::Vision {
            missing,
            model,
            paired,
            resolved,
            ..
        } = self
        {
            out.insert("vision_missing_blob".into(), Json::from(*missing));
            out.insert(
                "vision_model".into(),
                model.clone().map(Json::String).unwrap_or(Json::Null),
            );
            out.insert(
                "paired".into(),
                paired.map(Json::Bool).unwrap_or(Json::Null),
            );
            out.insert(
                "vision_identity".into(),
                Json::String(if *resolved { "resolved" } else { "deferred" }.into()),
            );
        }
        if let Self::CaptionsOnly {
            vision,
            encoding: Some(encoding),
            ..
        } = self
        {
            match encoding {
                VisionEncoding::Deferred => {
                    out.insert("vision_encoding".into(), Json::String("deferred".into()));
                }
                VisionEncoding::Differs(diff) => {
                    out.insert("vision_encoding".into(), Json::Object(diff.json()));
                    out.insert("note".into(), Json::String(diff.note(*vision)));
                }
            }
        }
        if let Some(reason) = self.reason() {
            out.insert("reason".into(), Json::String(reason.into()));
            out.insert(
                "options".into(),
                Json::Array(self.remedy().into_iter().map(Json::String).collect()),
            );
        }
        if let Self::Demote {
            note: Some(note), ..
        } = self
        {
            out.insert("note".into(), Json::String(note.clone()));
        }
        Json::Object(out)
    }
}

/// The ways forward from a partner refusal.
///
/// `images=reembed` only carries a graph across a text model when the
/// configured vision lane is paired with it. A lane an implicit fallback
/// picked is not (ingest routes it to captions, and `images=reembed` refuses
/// it in turn), so offering reembed there would name a dead end: the remedy
/// says how to get a lane that pairs instead.
fn image_policy_options(settings: &Settings) -> Vec<String> {
    let demote = "images=demote: re-encode the image rows from their captions with the new text \
                  model";
    #[cfg(any(feature = "vision", feature = "external"))]
    if let Some((model, partner)) = crate::image_ingest::settings_vision_mismatch(settings) {
        return vec![
            demote.into(),
            format!(
                "set embedding.image_model_id to a vision model paired with '{}' (the configured \
                 '{model}' answers only '{partner}' queries)",
                settings.model_id
            ),
        ];
    }
    let _ = settings;
    vec![
        demote.into(),
        "images=reembed: re-encode the image rows with a vision model paired to the new text model"
            .into(),
    ]
}

/// The caption a demote writes for one row, in the order a graph can answer:
/// the stored caption, the stored alt text, then the fallback a caption route
/// would have written — an asset keeps no original index, so the first
/// concept that links it names where the image came from.
fn demote_caption(
    caption: &str,
    alt_text: &str,
    file_name: &str,
    first_concept: Option<&str>,
) -> (String, bool) {
    if !caption.trim().is_empty() {
        return (caption.to_string(), false);
    }
    if !alt_text.trim().is_empty() {
        return (alt_text.to_string(), true);
    }
    let name = match file_name.trim() {
        "" => "image",
        name => name,
    };
    let leaf = first_concept
        .and_then(|id| id.split('/').rev().find(|segment| !segment.is_empty()))
        .unwrap_or("document");
    (format!("{name} (image in {leaf})"), true)
}

/// What this session's vision lane would write, resolved from settings and the
/// model registry where those are enough.
///
/// A native lane knows its model, precision and space from settings plus the
/// registry, and its text partner from the registry: no ONNX session needed. An
/// external host names all of it over HTTP, so only an open session can say —
/// a dry run reports it as deferred.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct VisionIdentity {
    /// The model id the vision pin would carry. Empty when unknown.
    model: String,
    /// `None` while only the device can name it (`image_precision = auto`).
    precision: Option<String>,
    space: Option<String>,
    partner: Option<String>,
    /// False when the lane had to stay closed to find out.
    resolved: bool,
}

impl VisionIdentity {
    /// The precision as the pin records it.
    fn precision_code(&self) -> Option<i64> {
        self.precision
            .as_deref()
            .map(crate::image_ingest::precision_code)
    }

    fn model_json(&self) -> Option<String> {
        (!self.model.is_empty()).then(|| self.model.clone())
    }
}

/// What `images=strict` can say about the two encodings a graph may hold.
///
/// The pins describe the vision rows already stored; the configured lane
/// encodes the next ones. A same-model precision or space change (which ingest
/// follows by keeping the pins) leaves the graph able to hold both, and `strict`
/// never re-encodes a vision row — so the report names the state and the remedy
/// that unifies it instead. The exact split is not knowable: hashes are opaque
/// and blobs are never read, so nothing here counts rows per encoding.
///
/// Another model is a switch, not a second encoding: ingest refuses it outright
/// (`IMAGE_PIN_MISMATCH`) while a vision row still depends on the pins, so the
/// report has to name that too or the note reads as a harmless precision move.
///
/// A build with no vision lane (`store,producer-sqlite` only) has nothing to
/// compare, so neither variant is ever built there.
#[cfg_attr(not(any(feature = "vision", feature = "external")), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
enum VisionEncoding {
    /// The lane stayed closed (`image_precision = auto`, or an external host
    /// with no session): nothing is guessed from settings alone.
    Deferred,
    /// The configured lane names another model than the pins, or encodes at
    /// another precision or space.
    Differs(VisionEncodingDiff),
}

/// The two sides of a [`VisionEncoding::Differs`], as the report names them.
#[derive(Debug, Clone, PartialEq, Eq)]
struct VisionEncodingDiff {
    /// The configured model and the one the graph's vision rows were encoded
    /// with, when they are not the same. `None` keeps a same-model precision or
    /// space change reporting exactly what it did before.
    model_switch: Option<(String, String)>,
    pinned_precision: Option<String>,
    configured_precision: Option<String>,
    pinned_space: Option<String>,
    configured_space: Option<String>,
    /// Whether the configured lane answers the graph's text model: only then is
    /// `images=reembed` a remedy that runs.
    paired: bool,
}

impl VisionEncodingDiff {
    fn json(&self) -> Map<String, Json> {
        let mut out = Map::from_iter([
            (
                "pinned_precision".to_string(),
                self.pinned_precision
                    .clone()
                    .map(Json::String)
                    .unwrap_or(Json::Null),
            ),
            (
                "configured_precision".to_string(),
                self.configured_precision
                    .clone()
                    .map(Json::String)
                    .unwrap_or(Json::Null),
            ),
            (
                "pinned_space".to_string(),
                self.pinned_space
                    .clone()
                    .map(Json::String)
                    .unwrap_or(Json::Null),
            ),
            (
                "configured_space".to_string(),
                self.configured_space
                    .clone()
                    .map(Json::String)
                    .unwrap_or(Json::Null),
            ),
        ]);
        if let Some((pinned, configured)) = &self.model_switch {
            out.insert("pinned_model".into(), Json::String(pinned.clone()));
            out.insert("configured_model".into(), Json::String(configured.clone()));
        }
        out
    }

    /// The sentence the `images` block carries, naming both sides and the
    /// remedy. `vision` is how many rows may be spread over the two encodings:
    /// which of them are at which is not knowable, so it says "may be".
    ///
    /// A model switch is not a split: every vision row was encoded by the pinned
    /// model, and the next import refuses until they move, so the note says what
    /// the refusal would say and names the same ways out of it.
    fn note(&self, vision: i64) -> String {
        let Some((pinned, configured)) = &self.model_switch else {
            return format!(
                "the graph is pinned to {} but the vision lane encodes at {}; some of the \
                 {vision} vision row(s) may be at either encoding; {}",
                encoding_side(&self.pinned_precision, &self.pinned_space),
                encoding_side(&self.configured_precision, &self.configured_space),
                crate::image_ingest::mixed_encoding_remedy(self.paired)
            );
        };
        format!(
            "the graph's {vision} vision row(s) were encoded by '{pinned}', the configured lane is \
             '{configured}'; the next image import is refused (IMAGE_PIN_MISMATCH) until they \
             move; {}",
            crate::image_ingest::stale_pin_options(pinned, configured, vision, self.paired)
                .join("; ")
        )
    }
}

/// One side of the comparison as a person reads it: the precision label the pin
/// stores and the space the vectors land in. An external host names no
/// numerics, so a side may carry only one of the two.
fn encoding_side(precision: &Option<String>, space: &Option<String>) -> String {
    match (precision, space) {
        (Some(precision), Some(space)) => format!("{precision} (space {space})"),
        (Some(precision), None) => precision.clone(),
        (None, Some(space)) => format!("space {space}"),
        (None, None) => "an encoding it does not name".to_string(),
    }
}

/// Rebuilds the search indexes when a reembed leaves without them.
///
/// The batch loop returns early when the job is cancelled and propagates `?`
/// errors, and both paths skipped `create_search_indexes`: the graph was left
/// with no vector indexes, which `reindex if_dirty` cannot repair because a
/// reembed never bumps `write_epoch`. `create_search_indexes` is idempotent
/// and recreates `image_omni_idx` too, so one guard covers every index a
/// reembed drops.
struct IndexRebuildGuard<'a> {
    store: &'a Store,
    armed: bool,
}

impl<'a> IndexRebuildGuard<'a> {
    fn new(store: &'a Store) -> Self {
        Self { store, armed: true }
    }

    /// Called once the normal path has rebuilt the indexes itself.
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for IndexRebuildGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Err(err) = self.store.create_search_indexes() {
            tracing::warn!(
                "reembed left the search indexes dropped: {} ({})",
                err.message,
                err.code
            );
        }
    }
}

impl Router {
    /// Open a v10 database for the normal public surface, including writes.
    /// Stage B callers must own the graph; never mix Python and Rust cores in
    /// one process.
    /// Open (or create) a v10 database for the normal public surface,
    /// including writes. Python's `OKFRouter` creates the file and its parent
    /// folders on first use; this constructor now does the same.
    pub fn open(settings: &Settings) -> Result<Self> {
        let db_created = Self::db_created_for(settings);
        let store = Store::open_or_create(settings)?;
        Ok(Self::from_store(store, db_created))
    }

    /// Explicit read-only handle for tools that must never mutate the graph.
    /// It never creates a database.
    pub fn open_read_only(settings: &Settings) -> Result<Self> {
        let db_created = Self::db_created_for(settings);
        let store = Store::open(settings)?;
        Ok(Self::from_store(store, db_created))
    }

    /// Open an existing v10 database with write permission. Stage B callers
    /// must own the graph; never mix Python and Rust cores in one process.
    pub fn open_writable(settings: &Settings) -> Result<Self> {
        let db_created = Self::db_created_for(settings);
        let store = Store::open_writable(settings)?;
        Ok(Self::from_store(store, db_created))
    }

    fn ensure_engine_pins(&self, embedder: &Arc<dyn Embedder>) -> Result<()> {
        if self.pin_checked.load(Ordering::Acquire) {
            return Ok(());
        }
        check_engine_pins(&self.settings, &self.store.pin_info()?, embedder.as_ref())?;
        self.pin_checked.store(true, Ordering::Release);
        Ok(())
    }

    /// Whether this handle created its database on this boot (Python's
    /// `router.db_created`, surfaced by `GET /health.created`).
    pub fn db_created(&self) -> bool {
        self.db_created
    }

    /// Create a new v10 database.
    pub fn init(path: impl AsRef<Path>, embedding_dim: i64) -> Result<Vec<String>> {
        Store::init(path, embedding_dim)
    }

    fn import_settings(&self, params: &Map<String, Json>) -> Result<Settings> {
        let mut settings = self.settings.clone();
        if let Some(mode) = opt_str(params, "mode")? {
            if !matches!(mode.as_str(), "text" | "optional" | "omni") {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    format!("mode must be text, optional, or omni, got '{mode}'"),
                ));
            }
            settings.mode = mode;
        }
        Ok(settings)
    }

    fn import_policy(&self, params: &Map<String, Json>) -> Result<crate::ingest::RebuildPolicy> {
        if let Some(raw) = params.get("batch_size") {
            let requested = raw
                .as_i64()
                .ok_or_else(|| OkfError::new("BAD_VALUE", "batch_size must be an integer"))?;
            if requested != self.settings.batch_size {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    format!(
                        "batch_size={requested} is not supported by the Rust import path; configure import.batch_size instead"
                    ),
                )
                .field("batch_size", raw.clone()));
            }
        }
        match opt_str(params, "rebuild")? {
            Some(text) => {
                crate::ingest::RebuildPolicy::parse(&text).map_err(|err| err.op("import"))
            }
            None => Ok(crate::ingest::RebuildPolicy::Auto),
        }
    }

    /// Job-lane `import_files` (OKF-5): the files go in batches of
    /// [`IMPORT_JOB_BATCH`], each a whole import (concepts, links,
    /// directories, images), so a cancel between batches leaves every
    /// imported concept complete. Progress is `("files", done, total)`. A
    /// cancelled import rebuilds the search indexes (unless `rebuild` is
    /// `defer`) and reports `cancelled`, `resumable` and `imported`.
    pub fn import_files_with_control(
        &self,
        params: &Map<String, Json>,
        control: ReembedControl,
    ) -> Result<Json> {
        self.with_write_lock("import_files", || {
            self.import_files_batched(params, control)
        })
    }

    fn import_files_batched(
        &self,
        params: &Map<String, Json>,
        control: ReembedControl,
    ) -> Result<Json> {
        use crate::ingest::RebuildPolicy;
        let paths = match params.get("paths") {
            Some(Json::Array(items)) => items
                .iter()
                .filter_map(|value| value.as_str().map(str::to_string))
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        };
        if paths.is_empty() {
            return self.import_files(params);
        }
        let settings = self.import_settings(params)?;
        let rebuild = self.import_policy(params)?;
        let identity_root = opt_str(params, "identity_root")?;
        let force = params.get("force").and_then(Json::as_bool).unwrap_or(false);
        let guard_root = identity_root
            .as_deref()
            .or(settings.bundle_root.as_deref())
            .map(Path::new);
        // Refuse a bad path before the first batch commits anything.
        crate::ingest::check_import_paths(&paths, identity_root.as_deref())
            .map_err(|err| err.op("import_files"))?;
        let reattach = crate::detach::require_attached(&self.store, &settings, force, guard_root)?;
        let total = paths.len();
        let progress = |done: usize| {
            if let Some(progress) = &control.progress {
                progress("files", done, total);
            }
        };
        let cancelled = || control.cancelled.as_ref().is_some_and(|check| check());
        let batches: Vec<&[String]> = paths.chunks(IMPORT_JOB_BATCH).collect();
        let last = batches.len() - 1;
        let mut concept_ids = Vec::new();
        let mut images = Map::new();
        let mut skipped_images = Map::new();
        let mut warnings = Vec::new();
        let mut failed = Vec::new();
        let mut done = 0usize;
        let mut stopped = false;
        progress(0);
        for (index, part) in batches.into_iter().enumerate() {
            if cancelled() {
                stopped = true;
                break;
            }
            // Indexes are built once, after the last batch.
            let policy = if index == last {
                rebuild
            } else {
                RebuildPolicy::Defer
            };
            let report = crate::ingest::import_files_with_root(
                &self.store,
                &settings,
                &self.embedder,
                &self.pools,
                part,
                identity_root.as_deref(),
                policy,
            )
            .map_err(|err| err.op("import_files"))?;
            if let Some(Json::Array(ids)) = report.get("concept_ids") {
                concept_ids.extend(ids.iter().cloned());
            }
            if let Some(Json::Object(counts)) = report.get("images") {
                images.extend(counts.clone());
            }
            if let Some(Json::Object(skipped)) = report.get("skipped_images") {
                for (key, value) in skipped {
                    let add = value.as_i64().unwrap_or(0);
                    let current = skipped_images.get(key).and_then(Json::as_i64).unwrap_or(0);
                    skipped_images.insert(key.clone(), Json::from(current + add));
                }
            }
            if let Some(Json::Array(items)) = report.get("warnings") {
                warnings.extend(items.iter().cloned());
            }
            if let Some(Json::Array(files)) = report.get("failed") {
                failed.extend(files.iter().cloned());
            }
            done += part.len();
            progress(done);
        }
        if stopped && done > 0 && rebuild != RebuildPolicy::Defer {
            crate::ingest::finish_indexes(&self.store)?;
        }
        if reattach && done > 0 {
            crate::detach::clear_detached(&self.store)?;
        }
        let mut report = serde_json::json!({
            "concept_ids": concept_ids,
            "images": images,
        });
        if !skipped_images.is_empty() {
            report["skipped_images"] = Json::Object(skipped_images);
        }
        if !warnings.is_empty() {
            report["warnings"] = Json::Array(warnings);
        }
        if !failed.is_empty() {
            report["failed"] = Json::Array(failed);
        }
        if stopped {
            if let Some(object) = report.as_object_mut() {
                object.insert("cancelled".into(), Json::Bool(true));
                object.insert("resumable".into(), Json::Bool(true));
                object.insert(
                    "imported".into(),
                    serde_json::json!({"files": done, "total": total}),
                );
            }
        }
        Ok(report)
    }

    fn import_files(&self, params: &Map<String, Json>) -> Result<Json> {
        let paths = match params.get("paths") {
            Some(Json::Array(items)) => items
                .iter()
                .filter_map(|value| value.as_str().map(str::to_string))
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        };
        if paths.is_empty() && params.contains_key("file_path") {
            return self.import_file(params);
        }
        let settings = self.import_settings(params)?;
        let rebuild = self.import_policy(params)?;
        let identity_root = opt_str(params, "identity_root")?;
        let force = params.get("force").and_then(Json::as_bool).unwrap_or(false);
        let guard_root = identity_root
            .as_deref()
            .or(settings.bundle_root.as_deref())
            .map(Path::new);
        let reattach = crate::detach::require_attached(&self.store, &settings, force, guard_root)?;
        let report = crate::ingest::import_files_with_root(
            &self.store,
            &settings,
            &self.embedder,
            &self.pools,
            &paths,
            identity_root.as_deref(),
            rebuild,
        )
        .map_err(|err| err.op("import_files"))?;
        if reattach {
            crate::detach::clear_detached(&self.store)?;
        }
        Ok(report)
    }

    fn delete(&self, params: &Map<String, Json>) -> Result<Json> {
        let concept_id = str_param(params, "concept_id")?.to_string();
        let remove_file = opt_bool(params, "remove_file")?.unwrap_or(false);
        if self.store.get_by_id(&concept_id)?.is_none() {
            return Err(unknown_concept("delete", "concept_id", &concept_id));
        }
        // Never move a file before we know the database write can happen.
        if self.store.is_read_only() {
            return Err(OkfError::new(
                "DB_LOCKED",
                "this store was opened read-only; writing through it is refused",
            )
            .op("delete")
            .remedy("reopen the router with write access"));
        }

        let keys = self.store.file_hash_keys_for_concept(&concept_id)?;
        let alive: Vec<PathBuf> = keys
            .iter()
            .flat_map(|key| self.store.resolve_file_paths(key))
            .filter(|path| path.is_file())
            .collect();
        if !alive.is_empty() && !remove_file {
            let sources: Vec<Json> = alive
                .iter()
                .map(|path| Json::String(path.to_string_lossy().into_owned()))
                .collect();
            return Err(OkfError::new(
                "BAD_VALUE",
                format!(
                    "'{concept_id}' is backed by existing source file(s): {}",
                    alive
                        .iter()
                        .map(|path| path.to_string_lossy())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
            .op("delete")
            .field("concept_id", Json::String(concept_id.clone()))
            .field("sources", Json::Array(sources))
            .remedy(
                "delete or move the file(s) from the bundle, then run \
                 'okf import --all --prune-missing' to drop the concept",
            ));
        }

        let staged = if alive.is_empty() {
            Vec::new()
        } else {
            self.stage_trash(&keys)?
        };
        let mut moved: Vec<(String, String, String)> = Vec::new();
        let outcome = (|| {
            for item in &staged {
                if let Some(parent) = Path::new(&item.2).parent() {
                    std::fs::create_dir_all(parent).map_err(|err| {
                        OkfError::internal(
                            format!("cannot create {}: {err}", parent.display()),
                            "std::io::Error",
                        )
                    })?;
                }
                std::fs::rename(&item.1, &item.2).map_err(|err| {
                    OkfError::internal(
                        format!("cannot move {} to {}: {err}", item.1, item.2),
                        "std::io::Error",
                    )
                })?;
                moved.push(item.clone());
            }
            if !crate::purge::soft_delete(&self.store, &concept_id)? {
                return Err(OkfError::new(
                    "NOT_RECOVERABLE",
                    format!("concept '{concept_id}' vanished mid-operation"),
                )
                .op("delete"));
            }
            let pairs: Vec<(String, String)> = moved
                .iter()
                .map(|item| (item.2.clone(), item.1.clone()))
                .collect();
            crate::purge::remember_trashed(&self.store, &concept_id, &pairs)?;
            for item in &moved {
                self.store.forget_file_hash(&item.0)?;
            }
            Ok(())
        })();
        if let Err(err) = outcome {
            // Idempotent rollback: any move we completed is undone. Ledger
            // rows were deliberately left in place until the DB write won.
            for item in moved.iter().rev() {
                let trash = Path::new(&item.2);
                let source = Path::new(&item.1);
                if trash.exists() && !source.exists() {
                    let _ = std::fs::rename(trash, source);
                }
            }
            return Err(err);
        }
        let trashed: Vec<(String, String)> = moved
            .iter()
            .map(|item| (item.2.clone(), item.1.clone()))
            .collect();
        let until = crate::model::local_now_datetime().as_naive().assume_utc()
            + time::Duration::seconds(86_400);
        Ok(serde_json::json!({
            "concept_id": concept_id,
            "deleted": true,
            "recoverable_until": crate::model::format_py_datetime(until),
            "trashed_files": trashed
                .iter()
                .map(|(trash, _)| Json::String(trash.clone()))
                .collect::<Vec<_>>(),
        }))
    }

    /// Plan `(ledger key, source, trash)` moves without touching the
    /// filesystem. Each source is matched against every configured root, so
    /// named-root files are trashed in their own tree.
    fn stage_trash(&self, keys: &[String]) -> Result<Vec<(String, String, String)>> {
        let roots = crate::roots::Roots::from_settings(&self.settings);
        let now = crate::model::local_now_datetime().as_naive().assume_utc();
        let stamp = format!(
            "{:04}{:02}{:02}T{:02}{:02}{:02}",
            now.year(),
            now.month() as u8,
            now.day(),
            now.hour(),
            now.minute(),
            now.second()
        );
        let mut planned: Vec<(String, String, String)> = Vec::new();
        let mut seen = BTreeSet::new();
        for key in keys {
            for source in self.store.resolve_file_paths(key) {
                if !source.is_file() || !seen.insert(source.clone()) {
                    continue;
                }
                let resolved = crate::roots::canonicalish(&source);
                let Some(root) = roots
                    .all_roots()
                    .into_iter()
                    .filter(|(_, candidate)| resolved.starts_with(candidate))
                    .max_by_key(|(_, candidate)| candidate.components().count())
                    .map(|(_, candidate)| candidate)
                else {
                    continue;
                };
                let Ok(relative) = resolved.strip_prefix(root) else {
                    continue;
                };
                let trash = root.join(".okf-trash").join(&stamp).join(relative);
                planned.push((
                    key.clone(),
                    source.to_string_lossy().into_owned(),
                    trash.to_string_lossy().into_owned(),
                ));
            }
        }
        Ok(planned)
    }

    fn recover_deleted(&self, params: &Map<String, Json>) -> Result<Json> {
        let concept_id = str_param(params, "concept_id")?.to_string();
        let trashed = crate::purge::read_trashed(&self.store, &concept_id)?;
        if !crate::purge::recover(&self.store, &concept_id)? {
            return Err(OkfError::new(
                "NOT_RECOVERABLE",
                format!("concept '{concept_id}' not found or past recovery window"),
            )
            .op("recover_deleted")
            .field("concept_id", Json::String(concept_id)));
        }

        let mut restored = Vec::new();
        for (trash, source) in trashed {
            let trash_path = PathBuf::from(&trash);
            let source_path = PathBuf::from(&source);
            if !trash_path.exists() || source_path.exists() {
                continue;
            }
            if let Some(parent) = source_path.parent() {
                std::fs::create_dir_all(parent).map_err(|err| {
                    OkfError::internal(
                        format!("cannot create {}: {err}", parent.display()),
                        "std::io::Error",
                    )
                })?;
            }
            std::fs::rename(&trash_path, &source_path).map_err(|err| {
                OkfError::internal(
                    format!(
                        "cannot restore {} to {}: {err}",
                        trash_path.display(),
                        source_path.display()
                    ),
                    "std::io::Error",
                )
            })?;
            restored.push(source);
        }

        if restored.is_empty() {
            crate::ingest::extract_links_for_concept(&self.store, &concept_id)?;
            crate::ingest::repair_links_public(&self.store)?;
        } else {
            for path in &restored {
                let mut import_params = Map::new();
                import_params.insert("file_path".into(), Json::String(path.clone()));
                self.import_file(&import_params)?;
            }
        }
        Ok(serde_json::json!({
            "concept_id": concept_id,
            "recovered": true,
            "restored_files": restored,
        }))
    }

    fn purge_deleted(&self, params: &Map<String, Json>) -> Result<Json> {
        let older_than = match params.get("older_than") {
            Some(Json::Number(number)) => number.as_i64(),
            Some(Json::Null) | None => None,
            Some(_) => {
                return Err(
                    OkfError::new("BAD_VALUE", "older_than must be an integer").op("purge_deleted")
                )
            }
        };
        Ok(serde_json::json!({
            "purged": crate::purge::purge_deleted(&self.store, older_than)?,
        }))
    }

    fn diff(&self, params: &Map<String, Json>) -> Result<Json> {
        let old = opt_str(params, "old")?;
        let new = opt_str(params, "new")?;
        let report =
            crate::diagnostics::diff(&self.store, &self.settings, old.as_deref(), new.as_deref())?;
        if report.get("identical").and_then(Json::as_bool) == Some(false) {
            return Err(OkfError::outcome(
                "DIFF_DIFFERENT",
                "structures differ (report in data)",
                report,
            )
            .op("diff"));
        }
        Ok(report)
    }

    fn lint(&self, params: &Map<String, Json>) -> Result<Json> {
        let dir = opt_str(params, "bundle_dir")?.unwrap_or_else(|| ".".into());
        let report = crate::diagnostics::lint(&dir, &self.settings)?;
        let count = report
            .get("errors")
            .and_then(Json::as_array)
            .map(|items| items.len())
            .unwrap_or(0);
        if count > 0 {
            return Err(
                OkfError::outcome("LINT_ERRORS", format!("{count} lint error(s)"), report)
                    .op("lint")
                    .field("errors", Json::from(count)),
            );
        }
        Ok(report)
    }

    /// The image preflight of a reembed: what can stay and what has to go.
    ///
    /// A vision vector is only comparable to text from the model that
    /// partnered its encoder, so the strict decision comes from the pins
    /// (`embedding_image_text_partner`, or the registry for older graphs that
    /// predate it) and from model ids — a precision-only change keeps the
    /// vectors valid. `images=reembed` re-encodes the vision rows with the
    /// configured lane, `images=demote` sidesteps the partner question by
    /// re-encoding every row from text, and demote only holds when ingest will
    /// not re-promote it. Reading pins, counts and captions only: no lane is
    /// opened and `data` is never selected — except that a real
    /// `images=reembed` run may open the vision lane to learn its identity
    /// before anything is dropped.
    fn plan_images(
        &self,
        policy: ImagePolicy,
        engine: &Arc<dyn Embedder>,
        dry_run: bool,
    ) -> Result<ImagePlan> {
        let (caption, vision) = self.store.count_image_routes()?;
        if caption + vision == 0 {
            return Ok(ImagePlan::None { caption, vision });
        }
        match policy {
            ImagePolicy::Demote => return self.plan_demote(caption, vision),
            ImagePolicy::Reembed => {
                // No vision rows: nothing needs a vision encoder at all.
                if vision == 0 {
                    return Ok(ImagePlan::CaptionsOnly {
                        caption,
                        vision,
                        encoding: None,
                    });
                }
                return self.plan_vision_reembed(engine, caption, vision, dry_run);
            }
            ImagePolicy::Strict => {}
        }
        if vision == 0 {
            return Ok(ImagePlan::CaptionsOnly {
                caption,
                vision,
                encoding: None,
            });
        }
        let image_model = self.store.meta_text("embedding_image_model")?;
        let partner = self.stored_vision_partner(image_model.as_deref())?;
        let new_model = &self.settings.model_id;
        match partner {
            Some(partner) if &partner == new_model => Ok(ImagePlan::CaptionsOnly {
                caption,
                vision,
                encoding: self.strict_vision_encoding()?,
            }),
            Some(partner) => Ok(ImagePlan::Refuse {
                caption,
                vision,
                reason: format!(
                    "vision model '{}' partners text model '{partner}', not '{new_model}'",
                    image_model.as_deref().unwrap_or("unknown")
                ),
                remedy: image_policy_options(&self.settings),
            }),
            None => Ok(ImagePlan::Refuse {
                caption,
                vision,
                reason: "vision partner unknown".into(),
                remedy: image_policy_options(&self.settings),
            }),
        }
    }

    /// The text model the stored vision vectors answer to: the partner pin, or
    /// the registry's partner of the stored image model for graphs that
    /// predate the pin.
    fn stored_vision_partner(&self, image_model: Option<&str>) -> Result<Option<String>> {
        Ok(
            match self.store.meta_text("embedding_image_text_partner")? {
                Some(partner) => Some(partner),
                None => image_model.and_then(crate::embed::builtin_text_partner),
            },
        )
    }

    /// The `images=reembed` preflight.
    ///
    /// A vision vector only answers queries from a text model its encoder was
    /// paired with, so the configured lane has to name one: otherwise the rows
    /// this op writes would be unsearchable for everyone. When the configured
    /// lane is the one that encoded the rows and lands the same precision,
    /// nothing has to be re-encoded at all and the plan is `captions_only`.
    /// Vision rows are re-encoded from their stored bytes, so every one of them
    /// needs bytes: a row without any is refused, never silently demoted.
    fn plan_vision_reembed(
        &self,
        engine: &Arc<dyn Embedder>,
        caption: i64,
        vision: i64,
        dry_run: bool,
    ) -> Result<ImagePlan> {
        let mode = self.settings.mode.as_str();
        if !matches!(mode, "optional" | "omni") {
            return Ok(ImagePlan::Refuse {
                caption,
                vision,
                reason: format!(
                    "images=reembed needs image ingest mode 'optional' or 'omni', but this graph \
                     ingests in '{mode}'; a re-import would move these rows back to the caption \
                     route"
                ),
                remedy: vec!["set mode=optional or mode=omni first, or use images=demote".into()],
            });
        }
        // A declared text host (llama.cpp, TEI) writes a space of its own, so
        // its queries can never reach an embroider vision vector: re-encoding
        // them would leave the rows unsearchable.
        let declared_text = engine
            .space()
            .is_some_and(|space| crate::embed::host_kind(&space) != "embroider");
        if declared_text {
            return Ok(ImagePlan::Refuse {
                caption,
                vision,
                reason: "the text lane is a declared host, whose queries cannot reach vision \
                         vectors; re-encoding them with vision would leave them unsearchable"
                    .into(),
                remedy: vec!["use images=demote".into()],
            });
        }
        let new_model = &self.settings.model_id;
        let mut identity = self.vision_identity()?;
        // A native lane's partner is registry knowledge: a lane that already
        // names another text model is refused without an ONNX session, exactly
        // as ingest decides it. An external host only names its partner once
        // open, so it is still opened to find out.
        let known_mismatch = self.settings.image_backend != "external"
            && identity
                .partner
                .as_deref()
                .is_some_and(|partner| partner != new_model.as_str());
        if !identity.resolved && !dry_run && !known_mismatch {
            // Opening the lane is the only way to name an external host (and
            // the precision an `auto` native lane lands on). It happens before
            // the index guard is armed, so a load failure writes nothing.
            self.load_vision()?;
            identity = self.vision_identity()?;
        }
        let paired = identity
            .partner
            .as_deref()
            .map(|partner| partner == new_model.as_str());
        let unpaired_remedy = match &identity.partner {
            Some(partner) => format!(
                "configure a vision model paired with '{new_model}' instead of \
                 '{}' (which partners '{partner}'), or use images=demote",
                identity.model
            ),
            None => format!(
                "configure a vision model paired with '{new_model}' (the registry knows no \
                 text partner for '{}'), or use images=demote",
                identity.model
            ),
        };
        // A lane that is known to answer another text model is refused as soon
        // as it is known, resolved or not: re-encoding with it would write
        // vectors this graph cannot read.
        if paired == Some(false) {
            return Ok(ImagePlan::Refuse {
                caption,
                vision,
                reason: format!(
                    "configured vision model '{}' partners '{}', not '{new_model}'",
                    identity.model,
                    identity.partner.as_deref().unwrap_or_default()
                ),
                remedy: vec![unpaired_remedy],
            });
        }
        if identity.resolved {
            if paired.is_none() {
                return Ok(ImagePlan::Refuse {
                    caption,
                    vision,
                    reason: format!(
                        "configured vision model '{}' has no known text partner, so its \
                         vectors would not answer '{new_model}'",
                        identity.model
                    ),
                    remedy: vec![unpaired_remedy],
                });
            }
            // The pins are written after the phase, so a lane that cannot name
            // its space is refused here rather than after the rows are gone.
            if identity.space.is_none() {
                return Ok(ImagePlan::Refuse {
                    caption,
                    vision,
                    reason: format!(
                        "the configured vision lane for '{}' names no vector space",
                        identity.model
                    ),
                    remedy: vec![
                        "have the vision host report the space it serves, or use images=demote"
                            .into(),
                    ],
                });
            }
            // The `strict` test, verbatim: the stored rows answer the new text
            // model, and the configured lane is the one that encoded them at
            // the pinned precision, so a re-encode would reproduce them.
            let pinned_model = self.store.meta_text("embedding_image_model")?;
            let pinned_precision = self.store.meta_int("embedding_image_precision")?;
            let partner_valid = self
                .stored_vision_partner(pinned_model.as_deref())?
                .is_some_and(|partner| &partner == new_model);
            let same_encoder = pinned_model.as_deref() == Some(identity.model.as_str())
                && identity.precision_code() == pinned_precision;
            if partner_valid && same_encoder {
                // The lane that re-encodes is the one in the pins, so no
                // encoding is named: this path only asks for a caption
                // re-encode.
                return Ok(ImagePlan::CaptionsOnly {
                    caption,
                    vision,
                    encoding: None,
                });
            }
        }
        let (missing, total) = self.store.image_vision_missing_blobs(20)?;
        if total > 0 {
            return Ok(ImagePlan::Refuse {
                caption,
                vision,
                reason: format!(
                    "{total} vision row(s) have no stored bytes to re-encode: {}",
                    missing.join(", ")
                ),
                remedy: vec!["re-import those assets, or use images=demote".into()],
            });
        }
        Ok(ImagePlan::Vision {
            caption,
            vision,
            missing: total,
            model: identity.model_json(),
            paired,
            resolved: identity.resolved,
        })
    }

    /// What `images=strict` can say about a graph whose stored vision rows were
    /// encoded at the pins while the configured lane would encode new ones
    /// elsewhere.
    ///
    /// Resolved from the same identity `plan_vision_reembed` uses — settings
    /// plus the registry for a native lane, an already-loaded session when
    /// there is one — so no lane is opened and the `data` column is never read.
    /// Only a comparison happens here: `strict` itself never re-encodes a
    /// vision row, so the report names the state and leaves the remedy to the
    /// plan's `note`.
    ///
    /// Another model is compared first and by id, exactly as ingest decides
    /// whether the pins may follow the lane: no pin (a graph from before image
    /// pins) is not a mismatch, and a pin naming another model is a switch that
    /// the next import refuses while a vision row still depends on it.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn strict_vision_encoding(&self) -> Result<Option<VisionEncoding>> {
        let identity = self.vision_identity()?;
        if !identity.resolved {
            return Ok(Some(VisionEncoding::Deferred));
        }
        let pinned_model = self.store.meta_text("embedding_image_model")?;
        let model_switch = pinned_model
            .as_deref()
            .filter(|pinned| *pinned != identity.model.as_str())
            .map(|pinned| (pinned.to_string(), identity.model.clone()));
        // An external host serves its vectors under a name of its own and
        // names no numerics, so only a precision it states is compared.
        let configured_precision = identity
            .precision
            .as_deref()
            .filter(|precision| matches!(*precision, "fp16" | "fp32" | "int8"))
            .map(str::to_string);
        let pinned_code = self.store.meta_int("embedding_image_precision")?;
        let pinned_space = self.store.meta_text("embedding_image_space")?;
        // The rule ingest follows when it decides whether the pins may follow
        // the lane: a value it cannot compare (absent, or one the lane does not
        // name) is not a move.
        let precision_moved = match (pinned_code, configured_precision.as_deref()) {
            (Some(pinned), Some(configured)) => {
                pinned != crate::image_ingest::precision_code(configured)
            }
            _ => false,
        };
        let space_moved = match (pinned_space.as_deref(), identity.space.as_deref()) {
            (Some(pinned), Some(configured)) => pinned != configured,
            _ => false,
        };
        if model_switch.is_none() && !precision_moved && !space_moved {
            return Ok(None);
        }
        let paired = identity.partner.as_deref() == Some(self.settings.model_id.as_str());
        Ok(Some(VisionEncoding::Differs(VisionEncodingDiff {
            model_switch,
            pinned_precision: pinned_code.map(crate::image_ingest::precision_label),
            configured_precision,
            pinned_space,
            configured_space: identity.space,
            paired,
        })))
    }

    /// A build without a vision lane has none to compare a pin with: the
    /// report claims nothing.
    #[cfg(not(any(feature = "vision", feature = "external")))]
    fn strict_vision_encoding(&self) -> Result<Option<VisionEncoding>> {
        Ok(None)
    }

    /// What the configured vision lane would write, without opening a session
    /// where settings and the registry already answer.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn vision_identity(&self) -> Result<VisionIdentity> {
        let loaded = self.pools.vision.loaded();
        if self.settings.image_backend == "external" {
            // A host names itself over HTTP: only a session knows it.
            return Ok(match loaded {
                Some(host) => VisionIdentity {
                    model: host.model_id().to_string(),
                    precision: Some(host.precision().to_string()),
                    space: host.space(),
                    partner: host
                        .text_partner()
                        .map(str::to_string)
                        .or_else(|| crate::embed::builtin_text_partner(host.model_id())),
                    resolved: true,
                },
                None => VisionIdentity::default(),
            });
        }
        let model = crate::image_ingest::configured_image_model(&self.settings);
        let precision = match loaded.as_ref() {
            Some(host) => Some(host.precision().to_string()),
            None if self.settings.image_precision == "auto" => None,
            None => Some(self.settings.image_precision.clone()),
        };
        let space = loaded.as_ref().and_then(|host| host.space()).or_else(|| {
            precision.as_deref().and_then(|precision| {
                crate::image_ingest::builtin_image_space(
                    &model,
                    precision,
                    self.settings.embedding_dim,
                )
            })
        });
        let partner = loaded
            .as_ref()
            .and_then(|host| host.text_partner().map(str::to_string))
            .or_else(|| crate::embed::builtin_text_partner(&model));
        Ok(VisionIdentity {
            resolved: precision.is_some(),
            model,
            precision,
            space,
            partner,
        })
    }

    /// A build without a vision lane cannot re-encode a vision row at all.
    #[cfg(not(any(feature = "vision", feature = "external")))]
    fn vision_identity(&self) -> Result<VisionIdentity> {
        Err(OkfError::new(
            "BAD_VALUE",
            "images=reembed needs a build with --features vision or external; use images=demote",
        )
        .op("reembed"))
    }

    /// Open the vision lane so it can name its identity. Called before the
    /// index guard, so a load failure leaves the graph untouched.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn load_vision(&self) -> Result<()> {
        self.pools.vision.get(&self.settings).map(|_| ())
    }

    #[cfg(not(any(feature = "vision", feature = "external")))]
    fn load_vision(&self) -> Result<()> {
        self.vision_identity().map(|_| ())
    }

    /// Force-write the image pins from the configured vision lane, after
    /// `images=reembed` has re-encoded every vision row with it. Ingest keeps
    /// its set-if-absent rule; this is the one path that repoints them.
    ///
    /// One transaction: a graph is never repointed to a model whose space or
    /// partner pin was left behind.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn repin_image_graph(&self) -> Result<()> {
        let vision = self.pools.vision.get(&self.settings)?;
        let pins = crate::image_ingest::image_pins(&self.settings, vision.as_ref());
        self.store.with_write_tx(|conn| {
            Store::set_meta_text_on(conn, "embedding_image_model", &pins.model)?;
            Store::set_meta_int_on(conn, "embedding_image_precision", pins.precision)?;
            if let Some(space) = &pins.space {
                Store::set_meta_text_on(conn, "embedding_image_space", space)?;
            }
            if let Some(partner) = &pins.partner {
                Store::set_meta_text_on(conn, "embedding_image_text_partner", partner)?;
            }
            Ok(())
        })
    }

    /// No vision lane to read: a `Vision` plan cannot be planned in this build.
    #[cfg(not(any(feature = "vision", feature = "external")))]
    fn repin_image_graph(&self) -> Result<()> {
        Ok(())
    }

    /// The `image_vision` phase: re-encode vision rows from their stored bytes
    /// with the configured lane, one keyset page at a time so a graph's worth
    /// of blobs is never in memory.
    ///
    /// A row whose stored hash already names this encoder is skipped, which is
    /// what makes a cancelled or failed run cheap to resume. An encode error is
    /// the caller's error, named after the asset: demoting it silently would
    /// change the policy they asked for.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn wrap_vision_error(id: &str, err: OkfError) -> OkfError {
        let mut wrapped = OkfError::new(err.code.clone(), format!("asset '{id}': {}", err.message))
            .op("reembed")
            .field("asset_id", Json::String(id.to_string()))
            .remedy(
                "images=demote re-encodes this row from its caption; or delete and \
                 re-import the asset",
            );
        for (key, value) in err.fields {
            wrapped.fields.entry(key).or_insert(value);
        }
        wrapped
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    fn map_vision_encode_error(id: &str, err: OkfError) -> OkfError {
        if err.code == "EXTERNAL_UNAVAILABLE" {
            err.op("reembed")
        } else {
            Self::wrap_vision_error(id, err)
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    fn reembed_vision_rows(
        &self,
        total: usize,
        batch_size: usize,
        cancelled: &dyn Fn() -> bool,
        progress: Option<&ProgressFn>,
    ) -> Result<VisionPhaseReport> {
        let vision = self.pools.vision.get(&self.settings)?;
        let model_id = vision.model_id().to_string();
        let precision = vision.precision().to_string();
        let mut report = VisionPhaseReport::default();
        let mut last = String::new();
        let mut done = 0usize;
        loop {
            let page = self
                .store
                .image_vision_page(&last, batch_size.max(1) as i64)?;
            if page.is_empty() {
                break;
            }
            let mut pending: Vec<(String, String, Vec<u8>)> = Vec::new();
            for (id, data, stored) in page {
                if cancelled() {
                    report.cancelled = true;
                    return Ok(report);
                }
                let hash = crate::image_ingest::vision_hash(&model_id, &precision, &data);
                last = id.clone();
                if hash == stored {
                    report.skipped += 1;
                    done += 1;
                    if let Some(progress) = progress {
                        progress("image_vision", done, total);
                    }
                } else {
                    pending.push((id, hash, data));
                }
            }
            if pending.is_empty() {
                continue;
            }
            if cancelled() {
                report.cancelled = true;
                return Ok(report);
            }
            let vectors = if pending.len() == 1 {
                let (id, _, data) = &pending[0];
                vec![vision
                    .encode_image(data)
                    .map_err(|err| Self::map_vision_encode_error(id, err))?]
            } else {
                let slices: Vec<&[u8]> =
                    pending.iter().map(|(_, _, data)| data.as_slice()).collect();
                match vision.encode_images(&slices) {
                    Ok(vectors) if vectors.len() == pending.len() => vectors,
                    Ok(vectors) => {
                        return Err(OkfError::new(
                            "INTERNAL",
                            format!(
                                "vision encoder returned {} embeddings for {} images",
                                vectors.len(),
                                pending.len()
                            ),
                        )
                        .op("reembed"));
                    }
                    Err(err) if err.code == "EXTERNAL_UNAVAILABLE" => {
                        return Err(err.op("reembed"));
                    }
                    Err(_) => {
                        // Fall back per row so healthy rows in the batch are
                        // still written and the failing asset is named.
                        for (id, hash, data) in pending {
                            if cancelled() {
                                report.cancelled = true;
                                return Ok(report);
                            }
                            let vector = vision
                                .encode_image(&data)
                                .map_err(|err| Self::map_vision_encode_error(&id, err))?;
                            self.store.set_reembedded_vision_row(&id, &hash, &vector)?;
                            report.written += 1;
                            done += 1;
                            if let Some(progress) = progress {
                                progress("image_vision", done, total);
                            }
                        }
                        continue;
                    }
                }
            };
            for ((id, hash, _), vector) in pending.into_iter().zip(vectors) {
                self.store.set_reembedded_vision_row(&id, &hash, &vector)?;
                report.written += 1;
                done += 1;
                if let Some(progress) = progress {
                    progress("image_vision", done, total);
                }
            }
        }
        Ok(report)
    }

    /// No vision lane in this build.
    #[cfg(not(any(feature = "vision", feature = "external")))]
    fn reembed_vision_rows(
        &self,
        _total: usize,
        _batch_size: usize,
        _cancelled: &dyn Fn() -> bool,
        _progress: Option<&ProgressFn>,
    ) -> Result<VisionPhaseReport> {
        self.vision_identity().map(|_| VisionPhaseReport::default())
    }

    /// The demote preflight. A demote only holds if ingest stops routing new
    /// image vectors to the vision lane: with `optional`/`omni` the next
    /// import of a concept computes a `vision_hash` that no demoted row
    /// carries and re-encodes it with vision, so the graph would drift back
    /// to half-demoted.
    ///
    /// The exception is the implicit fallback lane: an unset `image_model_id`
    /// whose registry partner is another text model. Ingest routes those
    /// graphs to captions before it opens any lane, so a re-import cannot
    /// re-promote a demoted row and the demote holds in `optional`/`omni`
    /// too. That is what makes demote a working remedy for a graph an older
    /// fallback pinned into an unreachable vision space.
    fn plan_demote(&self, caption: i64, vision: i64) -> Result<ImagePlan> {
        let mode = self.settings.mode.as_str();
        // Only the exception needs explaining: under `text` no import can
        // re-promote a demoted row, so there is nothing to say.
        let captions_anyway = if mode == "text" {
            None
        } else {
            self.caption_route_note()
        };
        if mode != "text" && captions_anyway.is_none() {
            return Ok(ImagePlan::Refuse {
                caption,
                vision,
                reason: format!(
                    "images=demote needs image ingest mode 'text', but this graph ingests in \
                     '{mode}'; the next import would re-encode these rows with vision"
                ),
                remedy: vec!["set mode=text first".into()],
            });
        }
        let first_concept = self.store.first_concept_per_image()?;
        let rows = self
            .store
            .image_demote_rows()?
            .into_iter()
            .map(|(id, caption, alt_text, file_name)| {
                let (text, rebuilt) = demote_caption(
                    &caption,
                    &alt_text,
                    &file_name,
                    first_concept.get(&id).map(String::as_str),
                );
                DemoteRow {
                    id,
                    caption: text,
                    rebuilt,
                }
            })
            .collect();
        Ok(ImagePlan::Demote {
            caption,
            vision,
            rows,
            note: captions_anyway,
        })
    }

    /// Why a demote holds although the graph does not ingest in `text` mode:
    /// the vision lane an unset `image_model_id` implies answers another text
    /// model, so ingest gives these images captions rather than vectors.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn caption_route_note(&self) -> Option<String> {
        let (model, partner) = crate::image_ingest::implicit_vision_mismatch(&self.settings)?;
        Some(format!(
            "images stay on the caption route: the implicit vision lane '{model}' answers only \
             '{partner}' queries, not '{}', so a re-import would not re-promote these rows",
            self.settings.model_id
        ))
    }

    #[cfg(not(any(feature = "vision", feature = "external")))]
    fn caption_route_note(&self) -> Option<String> {
        None
    }

    fn reembed(&self, params: &Map<String, Json>) -> Result<Json> {
        self.reembed_with_control(params, ReembedControl::default())
    }

    /// True while a sync reembed or a queued/running reembed job owns the slot.
    pub fn reembed_active(&self) -> bool {
        self.reembed_active.load(Ordering::Acquire)
    }

    /// Claim the single reembed slot before a job is published. Returns
    /// `None` when either a sync reembed or another job already owns it.
    pub fn try_claim_reembed(&self) -> Option<ReembedGuard> {
        self.reembed_active
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Acquire)
            .ok()
            .map(|_| ReembedGuard(Arc::clone(&self.reembed_active)))
    }

    /// Job-lane reembed: hold the claim and take the same write lock a sync
    /// `Router::call("reembed", ...)` takes, so a CLI writer cannot run during
    /// the batches.
    pub fn reembed_with_control_locked(
        &self,
        params: &Map<String, Json>,
        control: ReembedControl,
        guard: ReembedGuard,
    ) -> Result<Json> {
        self.with_write_lock("reembed", || {
            self.reembed_with_control_claimed(params, control, guard)
        })
    }

    /// Reembed with the HTTP job lane's cooperative progress/cancel hooks.
    /// The public op path uses `ReembedControl::default()`.
    pub fn reembed_with_control(
        &self,
        params: &Map<String, Json>,
        control: ReembedControl,
    ) -> Result<Json> {
        let guard = self.try_claim_reembed().ok_or_else(|| {
            OkfError::new(
                "REEMBED_IN_PROGRESS",
                "another reembed is already running on this graph",
            )
            .op("reembed")
            .remedy(
                "poll GET /jobs/<id> on the owner server, or cancel it with POST /jobs/<id>/cancel",
            )
        })?;
        self.reembed_with_control_claimed(params, control, guard)
    }

    fn reembed_with_control_claimed(
        &self,
        params: &Map<String, Json>,
        control: ReembedControl,
        _guard: ReembedGuard,
    ) -> Result<Json> {
        self.pin_checked.store(false, Ordering::Release);
        let dry_run = opt_bool(params, "dry_run")?.unwrap_or(false);
        // Validated before anything is read or dropped: an unimplemented
        // policy is a bad request, not a refusal the dry run can report.
        let policy = ImagePolicy::parse(opt_str(params, "images")?)?;
        let engine = self.embedder.get(&self.settings)?;
        let dim = engine.dim();
        if dim as i64 != self.settings.embedding_dim {
            return Err(OkfError::new(
                "DIM_MISMATCH",
                format!(
                    "engine dim {dim} != graph column dim {}; 0.12.0 reembed keeps the column width — open a fresh graph for a different dim",
                    self.settings.embedding_dim
                ),
            )
            .op("reembed")
            .field("engine_dim", Json::from(dim))
            .field("graph_dim", Json::from(self.settings.embedding_dim))
            .remedy(
                "re-import into a new database with the new dim, or reopen with the pinned model",
            ));
        }
        // The image preflight runs before the dry run returns and before any
        // index is dropped: it only reads pins, counts, captions and — for a
        // real `images=reembed` — the identity of the vision lane, which it
        // opens here so a load failure writes nothing.
        let plan = self.plan_images(policy, &engine, dry_run)?;
        let concepts = self.store.reembed_texts("concept")?;
        let chunks = self.store.reembed_texts("chunk")?;
        let model_id = engine.model_id().to_string();
        let precision = engine.precision().to_string();
        let mut report = serde_json::json!({
            "dry_run": dry_run,
            "model_id": model_id,
            "model_name": Json::Null,
            "dimension": dim,
            "concepts": concepts.len(),
            "chunks": chunks.len(),
            "images": plan.json(),
        });
        if dry_run {
            return Ok(report);
        }
        if let Some(reason) = plan.reason() {
            return Err(OkfError::new("IMAGE_PIN_MISMATCH", reason.to_string())
                .op("reembed")
                .field("plan", Json::String(plan.label().into()))
                .field("caption", Json::from(plan.caption_rows()))
                .field("vision", Json::from(plan.vision_rows()))
                .remedy(plan.remedy().join("; ")));
        }
        let is_cancelled = || control.cancelled.as_ref().is_some_and(|check| check());
        if is_cancelled() {
            mark_reembed_cancelled(&mut report, 0, 0, 0, 0, 0);
            return Ok(report);
        }
        // Caption rows are encoded by the same text engine as concepts and
        // chunks; a vision reembed leaves the vision rows to the vision phase
        // below, and a demote re-encodes every row itself, rebuilt captions
        // included, so the caption phase stays empty for it.
        let captions = match plan {
            ImagePlan::CaptionsOnly { .. } | ImagePlan::Vision { .. } => {
                self.store.reembed_image_captions()?
            }
            _ => Vec::new(),
        };
        let demoted: Vec<(String, String)> = match &plan {
            ImagePlan::Demote { rows, .. } => rows
                .iter()
                .map(|row| (row.id.clone(), row.caption.clone()))
                .collect(),
            _ => Vec::new(),
        };
        let vision_rows = matches!(plan, ImagePlan::Vision { .. });
        let rewrite_images = !captions.is_empty() || !demoted.is_empty() || vision_rows;
        let started = std::time::Instant::now();
        // Armed before the drops, so a drop that fails halfway is repaired
        // too: the guard is idempotent and covers `image_omni_idx`.
        let mut indexes = IndexRebuildGuard::new(&self.store);
        self.store.drop_text_vector_indexes()?;
        if rewrite_images {
            self.store.drop_image_vector_index()?;
        }
        let batch_size = (settings_batch_size(&self.settings) as usize).max(1);
        let mut rewritten = Map::new();
        let mut concepts_done = 0usize;
        let mut chunks_done = 0usize;
        let mut captions_done = 0usize;
        let mut demoted_done = 0usize;
        let phases: [ReembedPhase; 4] = [
            ("concept", "concepts", &concepts),
            ("chunk", "chunks", &chunks),
            ("image_caption", "images_caption", &captions),
            ("image_demote", "images_demoted", &demoted),
        ];
        for (phase, label, rows) in phases {
            let mut done = 0;
            for part in rows.chunks(batch_size) {
                if is_cancelled() {
                    if let Some(progress) = &control.progress {
                        progress(phase, done, rows.len());
                    }
                    match phase {
                        "concept" => concepts_done = done,
                        "chunk" => chunks_done = done,
                        "image_caption" => captions_done = done,
                        _ => demoted_done = done,
                    }
                    mark_reembed_cancelled(
                        &mut report,
                        concepts_done,
                        chunks_done,
                        captions_done,
                        demoted_done,
                        0,
                    );
                    return Ok(report);
                }
                let texts: Vec<String> = part.iter().map(|(_, text)| text.clone()).collect();
                let vectors = engine.encode_many(&texts, Task::Document)?;
                for ((id, text), vector) in part.iter().zip(vectors) {
                    match phase {
                        "image_caption" => self.store.set_reembedded_image_vector(id, &vector)?,
                        "image_demote" => self.store.write_demoted_image(
                            id,
                            text,
                            &crate::image_ingest::text_hash(text),
                            &vector,
                        )?,
                        _ => self.store.set_reembedded_vector(phase, id, &vector)?,
                    }
                }
                done += part.len();
                if let Some(progress) = &control.progress {
                    progress(phase, done, rows.len());
                }
            }
            match phase {
                "concept" => concepts_done = done,
                "chunk" => chunks_done = done,
                "image_caption" => captions_done = done,
                _ => demoted_done = done,
            }
            rewritten.insert(label.to_string(), Json::from(done));
        }
        // The vision rows are paged rather than preloaded, so this phase lives
        // here: same guard, same cancel hook, one page of blobs at a time.
        let mut vision_written = 0usize;
        if vision_rows {
            let phase = self.reembed_vision_rows(
                plan.vision_rows() as usize,
                batch_size,
                &is_cancelled,
                control.progress.as_ref(),
            )?;
            set_images_count(&mut report, "vision_skipped", phase.skipped);
            if phase.cancelled {
                mark_reembed_cancelled(
                    &mut report,
                    concepts_done,
                    chunks_done,
                    captions_done,
                    demoted_done,
                    phase.written,
                );
                return Ok(report);
            }
            vision_written = phase.written;
        }
        rewritten.insert("images_vision".into(), Json::from(vision_written));
        self.store.create_search_indexes()?;
        indexes.disarm();
        self.store.set_meta_text("embedding_model", &model_id)?;
        let code = match precision.as_str() {
            "fp16" => 16,
            "int8" => 8,
            "fp32" => 32,
            // A declared external engine does not name its numerics.
            _ => 0,
        };
        if code > 0 {
            self.store.set_meta_int("embedding_precision", code)?;
        }
        if let Some(space) = engine.space() {
            self.store.set_meta_text("embedding_space", &space)?;
        }
        // Image pins after the phase. A demoted graph keeps no vision pin at
        // all — nothing is left in a vision space, so the next vision ingest
        // re-pins from scratch — and its only image space is the text one. A
        // vision reembed repoints every vision pin at the lane that just
        // re-encoded the rows, so nothing names an encoder the graph no longer
        // holds.
        match &plan {
            // One transaction: a graph is either fully demoted — no vision
            // pin left, nothing naming a vision space — or unchanged.
            ImagePlan::Demote { .. } => self.store.with_write_tx(|conn| {
                Store::clear_image_pins_on(conn)?;
                // A demote re-encodes every row itself, so the text space is
                // rewritten from the lane below rather than trusted.
                Store::delete_meta_text_on(conn, "embedding_image_text_space")?;
                Ok(())
            })?,
            ImagePlan::Vision { .. } => self.repin_image_graph()?,
            _ => {}
        }
        if plan.image_rows() > 0 {
            // A strict reembed only moves the text side of the image space;
            // the vision pins stay because nothing re-encoded a vision row.
            if let Some(space) = engine.space() {
                self.store
                    .set_meta_text("embedding_image_text_space", &space)?;
            }
        }
        let write_epoch = self.store.meta_int("write_epoch")?.unwrap_or(0);
        self.store.set_meta_int("indexed_epoch", write_epoch)?;
        if let Some(object) = report.as_object_mut() {
            object.insert("reembedded".into(), Json::Object(rewritten));
            if let Some(images) = object.get_mut("images").and_then(Json::as_object_mut) {
                images.insert("vision_kept".into(), Json::from(plan.vision_kept()));
            }
            object.insert(
                "seconds".into(),
                Json::from((started.elapsed().as_secs_f64() * 100.0).round() / 100.0),
            );
            object.insert("precision".into(), Json::String(precision.clone()));
            let mut pins = self.store.pin_info()?;
            if let Some(configured) = pins.get_mut("configured").and_then(Json::as_object_mut) {
                configured.insert("expected_precision".into(), Json::String(precision));
                configured.insert(
                    "space".into(),
                    engine.space().map_or(Json::Null, Json::String),
                );
            }
            object.insert("pins_after".into(), pins);
        }
        Ok(report)
    }

    fn write_and_import(
        &self,
        op: &str,
        concept_id: &str,
        force: bool,
        edit: impl FnOnce(&mut Map<String, Json>) -> Result<Vec<String>>,
    ) -> Result<Json> {
        let reattach = crate::detach::require_attached(&self.store, &self.settings, force, None)?;
        let concept = self
            .store
            .get_by_id(concept_id)?
            .ok_or_else(|| unknown_write_concept(op, concept_id))?;
        let source = self.store.source_file_for_concept(concept_id)?;
        let (mut meta, body) = if let Some(path) = &source {
            let text = std::fs::read_to_string(path).map_err(|err| {
                OkfError::internal(
                    format!("cannot read {}: {err}", path.display()),
                    "std::io::Error",
                )
            })?;
            let parsed = markdown::parse_frontmatter(&text);
            (
                parsed.metadata.as_object().cloned().unwrap_or_default(),
                parsed.content,
            )
        } else {
            concept_frontmatter(&concept)
        };
        let changed = edit(&mut meta)?;
        if changed.is_empty() {
            return Ok(serde_json::json!({
                "concept_id": concept_id,
                "path": source.map(|path| path.to_string_lossy().into_owned()),
                "changed": Json::Array(Vec::new()),
            }));
        }
        if source.is_none() && self.settings.bundle_root.is_none() && self.settings.roots.is_empty()
        {
            // Python's file-free branch edits the graph node directly and
            // re-runs the single-concept pipeline. No file is materialized.
            let item = graph_only_parsed(concept_id, &meta, &body)?;
            let engine = self.embedder.get(&self.settings)?;
            crate::ingest::commit_parsed(
                &self.store,
                &self.settings,
                engine.as_ref(),
                &self.pools,
                std::slice::from_ref(&item),
                None,
                false,
                true,
            )?;
            return Ok(serde_json::json!({
                "concept_id": concept_id,
                "path": Json::Null,
                "changed": changed,
            }));
        }
        let roots = crate::roots::Roots::from_settings(&self.settings);
        let materialized = source.is_none();
        let (materialize_root, relative_id) = if let Some(path) = &source {
            (path.parent().map(Path::to_path_buf), None)
        } else {
            let (alias, native) = crate::roots::split_namespaced(concept_id);
            match roots.root_for_alias(&alias) {
                Some(root) => (Some(root.to_path_buf()), Some(native)),
                None => {
                    return Err(OkfError::new(
                        "BAD_VALUE",
                        format!("{op}: unknown root alias for {concept_id:?}"),
                    )
                    .op(op)
                    .field("concept_id", Json::String(concept_id.into())));
                }
            }
        };
        let path = if let Some(path) = source {
            path
        } else if let Some(root) = &materialize_root {
            let relative = relative_id.expect("materialize relative id");
            if self.settings.identity == "frontmatter" {
                meta.insert("id".into(), Json::String(relative.clone()));
            }
            if !crate::util::safe_bundle_id(&relative) {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    format!("{op}: concept id {concept_id:?} is not safe to materialize"),
                )
                .op(op)
                .field("concept_id", Json::String(concept_id.into())));
            }
            root.join(format!("{relative}.md"))
        } else {
            return Err(OkfError::new(
                "MISSING_PARAM",
                "materialize needs a bundle root: this router is file-free (bundle_root=None)",
            )
            .op(op)
            .field("materialize", Json::Bool(true))
            .remedy("open the router with bundle_root, or omit materialize"));
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|err| {
                OkfError::internal(
                    format!("cannot create {}: {err}", parent.display()),
                    "std::io::Error",
                )
            })?;
        }
        let yaml = crate::export::dump_yaml_sorted(&Json::Object(meta.clone()), 0);
        let text = format!("---\n{yaml}---\n\n{body}\n");
        crate::export::fs_write(&path, &text)?;
        let mut import_params = Map::new();
        import_params.insert(
            "file_path".into(),
            Json::String(path.to_string_lossy().into_owned()),
        );
        if materialized {
            if let Some(root) = &materialize_root {
                import_params.insert(
                    "identity_root".into(),
                    Json::String(root.to_string_lossy().into_owned()),
                );
            }
        }
        let imported = self.import_file(&import_params)?;
        let imported_id = imported
            .get("concept_id")
            .and_then(Json::as_str)
            .unwrap_or_default();
        if imported_id != concept_id {
            return Err(OkfError::new(
                "BAD_VALUE",
                format!(
                    "{op}: the file {} now imports as '{imported_id}', not '{concept_id}' (its id moved?)",
                    path.display()
                ),
            )
            .op(op)
            .field("concept_id", Json::String(concept_id.into()))
            .field("imported", Json::String(imported_id.into())));
        }
        if reattach {
            crate::detach::clear_detached(&self.store)?;
        }
        Ok(serde_json::json!({
            "concept_id": imported_id,
            "path": path.to_string_lossy().into_owned(),
            "changed": changed,
        }))
    }

    fn update(&self, params: &Map<String, Json>) -> Result<Json> {
        let concept_id = str_param(params, "concept_id")?.to_string();
        let force = params.get("force").and_then(Json::as_bool).unwrap_or(false);
        let result = self.write_and_import("update", &concept_id, force, |meta| {
            if params.contains_key("tags")
                && (params.contains_key("add_tags") || params.contains_key("remove_tags"))
            {
                return Err(bad_value2(
                    "update",
                    "pass tags or add_tags/remove_tags, not both",
                    vec![("concept_id", Json::String(concept_id.clone()))],
                ));
            }
            let mut changed = Vec::new();
            for key in ["title", "description", "type"] {
                if let Some(value) = params.get(key) {
                    if !value.is_null() && meta.get(key) != Some(value) {
                        meta.insert(key.to_string(), value.clone());
                        changed.push(key.to_string());
                    }
                }
            }
            let current = crate::model::normalize_tags(meta.get("tags").unwrap_or(&Json::Null));
            let mut new_tags = if let Some(tags) = params.get("tags") {
                crate::model::normalize_tags(tags)
            } else {
                current.clone()
            };
            for tag in params
                .get("add_tags")
                .map(crate::model::normalize_tags)
                .unwrap_or_default()
            {
                if !new_tags.contains(&tag) {
                    new_tags.push(tag);
                }
            }
            let drop: BTreeSet<String> = params
                .get("remove_tags")
                .map(|value| crate::model::normalize_tags(value).into_iter().collect())
                .unwrap_or_default();
            new_tags.retain(|tag| !drop.contains(tag));
            if new_tags != current {
                meta.insert(
                    "tags".into(),
                    Json::Array(new_tags.into_iter().map(Json::String).collect()),
                );
                changed.push("tags".into());
            }
            if let Some(extra) = params.get("extra").and_then(Json::as_object) {
                let mut reserved: Vec<String> = extra
                    .keys()
                    .filter(|key| WRITE_RESERVED.contains(&key.as_str()))
                    .cloned()
                    .collect();
                if !reserved.is_empty() {
                    reserved.sort();
                    return Err(bad_value2(
                        "update",
                        format!("extra may not set {}", reserved.join(", ")),
                        vec![(
                            "reserved",
                            Json::Array(reserved.into_iter().map(Json::String).collect()),
                        )],
                    )
                    .remedy("use title/description/type/tags/relations"));
                }
                for (key, value) in extra {
                    if value.is_null() {
                        if meta.remove(key).is_some() {
                            changed.push(key.clone());
                        }
                    } else if meta.get(key) != Some(value) {
                        meta.insert(key.clone(), value.clone());
                        changed.push(key.clone());
                    }
                }
            }
            if let Some(relations) = params.get("relations") {
                let problems = relation_problems(relations);
                if !problems.is_empty() {
                    return Err(bad_value2(
                        "update",
                        problems.join("; "),
                        vec![(
                            "relations",
                            Json::Array(problems.into_iter().map(Json::String).collect()),
                        )],
                    ));
                }
                if meta.get("relations") != Some(relations) {
                    if relations.as_object().is_some_and(|map| !map.is_empty()) {
                        meta.insert("relations".into(), relations.clone());
                    } else {
                        meta.remove("relations");
                    }
                    changed.push("relations".into());
                }
            }
            Ok(changed)
        })?;
        Ok(result)
    }

    fn supersede(&self, params: &Map<String, Json>) -> Result<Json> {
        let old_id = str_param(params, "old_id")?.to_string();
        let new_id = str_param(params, "new_id")?.to_string();
        if old_id == new_id {
            return Err(bad_value2(
                "supersede",
                "a concept cannot supersede itself",
                vec![("old", Json::String(old_id))],
            ));
        }
        for id in [&old_id, &new_id] {
            if self.store.get_by_id(id)?.is_none() {
                return Err(unknown_write_concept("supersede", id));
            }
        }
        let old = old_id.clone();
        let force = params.get("force").and_then(Json::as_bool).unwrap_or(false);
        let new_result = self.write_and_import("supersede", &new_id, force, |meta| {
            let mut relations = meta
                .get("relations")
                .and_then(Json::as_object)
                .cloned()
                .unwrap_or_default();
            let mut current = match relations.get("supersedes") {
                Some(Json::String(text)) => vec![text.clone()],
                Some(Json::Array(items)) => items
                    .iter()
                    .filter_map(Json::as_str)
                    .map(str::to_string)
                    .collect(),
                _ => Vec::new(),
            };
            if current.contains(&old) {
                return Ok(Vec::new());
            }
            current.push(old.clone());
            relations.insert(
                "supersedes".into(),
                Json::Array(current.into_iter().map(Json::String).collect()),
            );
            meta.insert("relations".into(), Json::Object(relations));
            Ok(vec!["relations".into()])
        })?;
        let new = new_id.clone();
        let old_result = self.write_and_import("supersede", &old_id, force, |meta| {
            let mut changed = Vec::new();
            let mut tags = crate::model::normalize_tags(meta.get("tags").unwrap_or(&Json::Null));
            if !tags.iter().any(|tag| tag == "superseded") {
                tags.push("superseded".into());
                meta.insert(
                    "tags".into(),
                    Json::Array(tags.into_iter().map(Json::String).collect()),
                );
                changed.push("tags".into());
            }
            if meta.get("superseded_by") != Some(&Json::String(new.clone())) {
                meta.insert("superseded_by".into(), Json::String(new.clone()));
                changed.push("superseded_by".into());
            }
            Ok(changed)
        })?;
        Ok(serde_json::json!({
            "old": old_id,
            "new": new_id,
            "old_path": old_result.get("path").cloned().unwrap_or(Json::Null),
            "new_path": new_result.get("path").cloned().unwrap_or(Json::Null),
        }))
    }

    fn produce(&self, params: &Map<String, Json>) -> Result<Json> {
        let source_type = str_param(params, "source_type")?.to_string();
        let source = opt_str(params, "source_path")?;
        let output_dir = opt_str(params, "output_dir")?.unwrap_or_else(|| ".".into());
        let prefix = opt_str(params, "prefix")?;
        let overwrite = params
            .get("overwrite")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let bundle = crate::producers::run(
            &source_type,
            source.as_deref(),
            Path::new(&output_dir),
            prefix.as_deref(),
            overwrite,
            None,
            "produce",
        )?;
        let root = bundle.root.join(&bundle.prefix);
        let lint = crate::diagnostics::lint(
            &crate::producers::native(Path::new(&output_dir)),
            &self.settings,
        )?;
        Ok(serde_json::json!({
            "producer": bundle.producer,
            "files": bundle.files,
            "root": crate::producers::native(&root),
            "prefix": bundle.prefix,
            "lint": lint,
        }))
    }

    fn sync(&self, params: &Map<String, Json>) -> Result<Json> {
        let producer = str_param(params, "producer")?.to_string();
        if !crate::producers::PRODUCERS.contains(&producer.as_str()) {
            return Err(
                OkfError::new("BAD_VALUE", format!("unknown producer '{producer}'"))
                    .op("sync")
                    .field("producer", Json::String(producer.clone()))
                    .field(
                        "available",
                        Json::Array(
                            crate::producers::PRODUCERS
                                .iter()
                                .map(|name| Json::String((*name).into()))
                                .collect(),
                        ),
                    ),
            );
        }
        let source = opt_str(params, "source")?;
        let output_dir = opt_str(params, "output_dir")?
            .or_else(|| self.settings.bundle_root.clone())
            .ok_or_else(|| {
                OkfError::new(
                    "MISSING_PARAM",
                    "sync needs output_dir (or a router bundle_root)",
                )
                .op("sync")
                .field("output_dir", Json::Null)
            })?;
        let prefix = opt_str(params, "prefix")?;
        let key = format!(
            "{}{}",
            producer,
            prefix
                .as_ref()
                .map_or(String::new(), |value| format!(":{value}"))
        );
        let cursor = self
            .store
            .query(
                "MATCH (p:ProducerCursor {name: $name}) RETURN p.cursor AS c",
                vec![("name", lbug::Value::String(key.clone()))],
            )?
            .first()
            .and_then(|row| row.get("c"))
            .and_then(Json::as_str)
            .map(str::to_string);
        let bundle = crate::producers::run(
            &producer,
            source.as_deref(),
            Path::new(&output_dir),
            prefix.as_deref(),
            true,
            cursor.as_deref(),
            "sync",
        )?;
        let written: Vec<String> = bundle
            .written
            .iter()
            .filter(|path| crate::util::is_concept_file(path))
            .map(|path| crate::producers::native(path))
            .collect();
        let concept_ids = if written.is_empty() {
            Vec::new()
        } else {
            // FileHash keys are relative to the tree that was scanned. `sync`
            // may write into an output_dir that differs from bundle_root.
            let mut sync_settings = self.settings.clone();
            sync_settings.bundle_root = Some(output_dir.clone());
            let report = crate::ingest::import_files(
                &self.store,
                &sync_settings,
                &self.embedder,
                &self.pools,
                &written,
            )
            .map_err(|err| err.op("sync"))?;
            report
                .get("concept_ids")
                .and_then(Json::as_array)
                .map(|ids| {
                    ids.iter()
                        .filter_map(Json::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default()
        };
        {
            let new_cursor = &bundle.cursor;
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|err| OkfError::internal(err.to_string(), "system time"))?
                .as_secs() as i64;
            self.store.write(
                "MERGE (p:ProducerCursor {name: $name}) SET p.cursor = $cursor, p.updated_at = $updated",
                vec![
                    ("name", lbug::Value::String(key)),
                    ("cursor", lbug::Value::String(new_cursor.clone())),
                    ("updated", lbug::Value::Int64(now)),
                ],
            )?;
        }
        Ok(serde_json::json!({
            "producer": producer,
            "cursor": bundle.cursor,
            "written": written,
            "concept_ids": concept_ids,
        }))
    }

    fn reindex(&self, params: &Map<String, Json>) -> Result<Json> {
        let if_dirty = opt_bool(params, "if_dirty")?.unwrap_or(false);
        let write_epoch = self.store.meta_int("write_epoch")?.unwrap_or(0);
        let indexed_epoch = self.store.meta_int("indexed_epoch")?.unwrap_or(0);
        if if_dirty && write_epoch <= indexed_epoch {
            return Ok(serde_json::json!({ "rebuilt": false }));
        }
        if !if_dirty {
            self.store.drop_search_indexes()?;
        }
        self.store.create_search_indexes()?;
        self.store.set_meta_int("indexed_epoch", write_epoch)?;
        Ok(serde_json::json!({ "rebuilt": true }))
    }

    fn export_bundle(&self, params: &Map<String, Json>) -> Result<Json> {
        let output_dir = str_param(params, "output_dir")?.to_string();
        let directory_id = opt_str(params, "directory_id")?;
        let concept_type = opt_str(params, "concept_type")?;
        let tags = match params.get("tags") {
            Some(Json::Array(items)) => Some(
                items
                    .iter()
                    .filter_map(|value| value.as_str().map(str::to_string))
                    .collect::<Vec<_>>(),
            ),
            Some(Json::Null) | None => None,
            Some(_) => {
                return Err(OkfError::new("BAD_VALUE", "tags must be a list of strings")
                    .op("export_bundle"))
            }
        };
        let flavor = opt_str(params, "flavor")?.unwrap_or_else(|| "okf".into());
        crate::export::export_bundle(
            &self.store,
            &output_dir,
            directory_id.as_deref(),
            concept_type.as_deref(),
            tags.as_deref(),
            &flavor,
        )
        .map_err(|err| err.op("export_bundle"))
    }

    fn export_concept(&self, params: &Map<String, Json>) -> Result<Json> {
        let concept_id = str_param(params, "concept_id")?.to_string();
        let output_dir = str_param(params, "output_dir")?.to_string();
        let flavor = opt_str(params, "flavor")?.unwrap_or_else(|| "okf".into());
        crate::export::export_concept(&self.store, &concept_id, &output_dir, &flavor)
            .map_err(|err| err.op("export_concept"))
    }

    fn repair_links(&self) -> Result<Json> {
        crate::ingest::repair_links_public(&self.store)
            .map(|n| serde_json::json!({ "repaired": n }))
    }

    fn import_bundle(&self, params: &Map<String, Json>) -> Result<Json> {
        let bundle_path = match params.get("bundle_path") {
            Some(Json::String(value)) => Some(value.as_str()),
            Some(Json::Null) | None => None,
            Some(_) => {
                return Err(OkfError::new("BAD_VALUE", "bundle_path must be a string")
                    .op("import_bundle")
                    .field("bundle_path", Json::String("expected a string".into())))
            }
        };
        let settings = self.import_settings(params)?;
        let rebuild = self.import_policy(params)?;
        let options = crate::ingest::ImportOptions {
            prune_missing: params
                .get("prune_missing")
                .and_then(Json::as_bool)
                .unwrap_or(false),
            force: params.get("force").and_then(Json::as_bool).unwrap_or(false),
            rebuild,
        };
        let guard_root = bundle_path
            .or(settings.bundle_root.as_deref())
            .map(Path::new);
        let reattach =
            crate::detach::require_attached(&self.store, &settings, options.force, guard_root)?;
        let report = crate::ingest::import_bundle(
            &self.store,
            &settings,
            &self.embedder,
            &self.pools,
            bundle_path,
            options,
        )
        .map_err(|err| err.op("import_bundle"))?;
        if reattach {
            crate::detach::clear_detached(&self.store)?;
        }
        Ok(report)
    }

    fn import_file(&self, params: &Map<String, Json>) -> Result<Json> {
        let path = str_param(params, "file_path")?.to_string();
        if !Path::new(&path).is_file() {
            let shown = crate::util::python_path_str(&path);
            return Err(
                OkfError::new("FILE_NOT_FOUND", format!("file not found: {shown}"))
                    .op("import_file")
                    .field("file_path", Json::String(shown)),
            );
        }
        let settings = self.import_settings(params)?;
        let rebuild = self.import_policy(params)?;
        let identity_root = opt_str(params, "identity_root")?;
        let force = params.get("force").and_then(Json::as_bool).unwrap_or(false);
        let guard_root = identity_root
            .as_deref()
            .or(settings.bundle_root.as_deref())
            .map(Path::new);
        let reattach = crate::detach::require_attached(&self.store, &settings, force, guard_root)?;
        let report = crate::ingest::import_files_with_root(
            &self.store,
            &settings,
            &self.embedder,
            &self.pools,
            std::slice::from_ref(&path),
            identity_root.as_deref(),
            rebuild,
        )
        .map_err(|err| err.op("import_file"))?;
        // The one file failed: an error, not an empty `concept_id`.
        if let Some(reason) = report.pointer("/failed/0/error").and_then(Json::as_str) {
            let shown = crate::util::python_path_str(&path);
            return Err(
                OkfError::new("BAD_VALUE", format!("could not import {shown}: {reason}"))
                    .op("import_file")
                    .field("file_path", Json::String(shown)),
            );
        }
        if reattach {
            crate::detach::clear_detached(&self.store)?;
        }
        let id = report
            .get("concept_ids")
            .and_then(Json::as_array)
            .and_then(|ids| ids.first())
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_string();
        let images = report
            .get("images")
            .and_then(Json::as_object)
            .and_then(|images| images.get(&id))
            .and_then(Json::as_i64)
            .unwrap_or(0);
        let skipped_images = report
            .get("skipped_images")
            .and_then(Json::as_object)
            .and_then(|skipped| skipped.get(&id))
            .and_then(Json::as_i64)
            .unwrap_or(0);
        let mut out = serde_json::json!({
            "concept_id": id,
            "images": images,
        });
        if skipped_images > 0 {
            out["skipped_images"] = Json::from(skipped_images);
        }
        if let Some(warnings) = report.get("warnings").and_then(Json::as_array) {
            if !warnings.is_empty() {
                out["warnings"] = Json::Array(warnings.clone());
            }
        }
        Ok(out)
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Inter-process lock wait. The public contract is Python's 300 s; the
    /// environment override exists for lock-interoperability/regression tests.
    /// Invalid values fall back to the contract rather than disabling locking.
    fn write_lock_timeout() -> std::time::Duration {
        let secs = std::env::var("OKFGRAPH_WRITE_LOCK_TIMEOUT")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|value| value.is_finite() && *value >= 0.0)
            .unwrap_or(300.0);
        std::time::Duration::from_secs_f64(secs)
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    fn lock_path(&self) -> PathBuf {
        std::path::absolute(format!("{}.lock", self.settings.db_path))
            .unwrap_or_else(|_| PathBuf::from(format!("{}.lock", self.settings.db_path)))
    }

    /// Run a mutating operation under both lock layers. Python holds the same
    /// `<db>.lock` with `fasteners`; the timeout and file name are contractual.
    fn with_write_lock<T>(&self, op: &str, run: impl FnOnce() -> Result<T>) -> Result<T> {
        let _write_guard = self
            .write_lock
            .lock()
            .map_err(|_| OkfError::internal("write lock poisoned", "mutex"))?;
        let lock_path = self.lock_path();
        let lock_text = lock_path.to_string_lossy().into_owned();
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|err| {
                OkfError::internal(
                    format!("cannot open write lock {lock_text}: {err}"),
                    "std::io::Error",
                )
            })?;
        let mut lock = fd_lock::RwLock::new(file);
        let deadline = std::time::Instant::now() + Self::write_lock_timeout();
        let _guard = loop {
            match lock.try_write() {
                Ok(guard) => break guard,
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    if std::time::Instant::now() >= deadline {
                        return Err(OkfError::new(
                            "WRITE_LOCK_TIMEOUT",
                            "write lock acquisition timed out (another process is writing)",
                        )
                        .op(op)
                        .remedy("close concurrent writers or raise the lock timeout"));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                Err(err) => {
                    return Err(OkfError::internal(
                        format!("cannot acquire write lock {lock_text}: {err}"),
                        "std::io::Error",
                    ))
                }
            }
        };
        let result = run();
        if result.is_ok() {
            self.pin_checked.store(false, Ordering::Release);
        }
        result
    }

    /// Unlink an idle `<db>.lock` when no other process holds it, matching
    /// Python's `OKFRouter._remove_idle_lock_file`. Best effort: a failed
    /// probe or unlink leaves the sidecar in place (the `doctor` stale-lock
    /// probe will then report it as informational).
    pub fn cleanup_write_lock_file(&self) {
        let path = self.lock_path();
        let Ok(file) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
        else {
            return;
        };
        let mut lock = fd_lock::RwLock::new(file);
        let Ok(guard) = lock.try_write() else {
            return;
        };
        drop(guard);
        let _ = std::fs::remove_file(path);
    }

    pub fn call(&self, op: &str, params: &Map<String, Json>) -> Result<Json> {
        if WRITE_OPS.contains(&op) {
            return self.with_write_lock(op, || self.call_inner(op, params));
        }
        self.call_inner(op, params)
    }

    fn call_inner(&self, op: &str, params: &Map<String, Json>) -> Result<Json> {
        if !is_op(op) {
            return Err(OkfError::new("BAD_VALUE", format!("unknown op: {op}"))
                .field("op", Json::String(op.into())));
        }
        if !READ_OPS.contains(&op) && !WRITE_OPS.contains(&op) {
            return Err(OkfError::new(
                "BAD_VALUE",
                format!("op '{op}' is not implemented in Stage B"),
            )
            .field("op", Json::String(op.into())));
        }
        match op {
            "get_by_id" => self.get_by_id(str_param(params, "concept_id")?),
            "list_directory" => {
                let directory_id = opt_str(params, "directory_id")?.unwrap_or_default();
                self.list_directory(&directory_id)
            }
            "list_images" => self.list_images(str_param(params, "concept_id")?),
            "get_image" => self.get_image(str_param(params, "asset_id")?),
            "list_deleted" => self.list_deleted(),
            "list_broken_links" => self.list_broken_links(),
            "repair_links" => self.repair_links(),
            "provenance_record_commit" => crate::provenance::record_commit(&self.store, params),
            "provenance_record_edit" => crate::provenance::record_edit(&self.store, params),
            "provenance_verify_chain" => crate::provenance::verify_chain(&self.store, params),
            "provenance_edit_history" => crate::provenance::edit_history(&self.store, params),
            "provenance_agent_blame" => crate::provenance::agent_blame(&self.store, params),
            "annotations_create" => crate::annotations::annotations_create(&self.store, params),
            "annotations_revise" => crate::annotations::annotations_revise(&self.store, params),
            "annotations_retire" => crate::annotations::annotations_retire(&self.store, params),
            "annotations_on" => crate::annotations::annotations_on(&self.store, params),
            "annotations_comments_on" => {
                crate::annotations::annotations_comments_on(&self.store, params)
            }
            "annotations_open_items" => {
                crate::annotations::annotations_open_items(&self.store, params)
            }
            "annotations_versions" => crate::annotations::annotations_versions(&self.store, params),
            "annotations_export" => crate::annotations::annotations_export(&self.store, params),
            "annotations_import" => crate::annotations::annotations_import(&self.store, params),
            "annotations_enrich" => crate::annotations::annotations_enrich(&self.store, params),
            "code_entities_upsert_embeddings" => {
                crate::provenance::code_entities_upsert_embeddings(
                    &self.store,
                    &self.settings,
                    params,
                )
            }
            "code_entities_search" => {
                crate::provenance::code_entities_search(&self.store, &self.settings, params)
            }
            "code_entities_embedding_pins" => {
                crate::provenance::code_entities_embedding_pins(&self.store, &self.settings, params)
            }
            "transcript_create" => crate::session::transcript_create(&self.store, params),
            "transcript_fork" => crate::session::transcript_fork(&self.store, params),
            "transcript_append" => crate::session::transcript_append(&self.store, params),
            "transcript_compact" => crate::session::transcript_compact(&self.store, params),
            "transcript_rewind" => crate::session::transcript_rewind(&self.store, params),
            "transcript_redact" => crate::session::transcript_redact(&self.store, params),
            "transcript_head" => crate::session::transcript_head(&self.store, params),
            "transcript_entry" => crate::session::transcript_entry(&self.store, params),
            "transcript_path" => crate::session::transcript_path(&self.store, params),
            "transcript_context" => crate::session::transcript_context(&self.store, params),
            "transcript_list" => crate::session::transcript_list(&self.store, params),
            "blob_put" => crate::session::blob_put(&self.store, params),
            "blob_get" => crate::session::blob_get(&self.store, params),
            "plan_start" => crate::session::plan_start(&self.store, params),
            "plan_get" => crate::session::plan_get(&self.store, params),
            "plan_revisions" => crate::session::plan_revisions(&self.store, params),
            "task_add" => crate::session::task_add(&self.store, params),
            "task_update" => crate::session::task_update(&self.store, params),
            "task_complete" => crate::session::task_complete(&self.store, params),
            "task_rescope" => crate::session::task_rescope(&self.store, params),
            "goal_revise" => crate::session::goal_revise(&self.store, params),
            "task_claim" => crate::session::task_claim(&self.store, params),
            "history_run_start" => crate::session::history_run_start(&self.store, params),
            "history_turn_append" => crate::session::history_turn_append(&self.store, params),
            "history_run_finish" => crate::session::history_run_finish(&self.store, params),
            "history_compact" => crate::session::history_compact(&self.store, params),
            "history_reap" => crate::session::history_reap(&self.store, params),
            "history_run" => crate::session::history_run(&self.store, params),
            "history_runs" => crate::session::history_runs(&self.store, params),
            "history_turns" => crate::session::history_turns(&self.store, params),
            "history_compactions" => crate::session::history_compactions(&self.store, params),
            "history_touched" => crate::session::history_touched(&self.store, params),
            "history_used" => crate::session::history_used(&self.store, params),
            "history_recall" => crate::session::history_recall(&self.store, params),
            "session_stats" => crate::session::session_stats(&self.store, params),
            "session_export" => crate::session::session_export(&self.store, params),
            "session_import" => crate::session::session_import(&self.store, params),
            "export_bundle" => self.export_bundle(params),
            "export_concept" => self.export_concept(params),
            "delete" => self.delete(params),
            "recover_deleted" => self.recover_deleted(params),
            "purge_deleted" => self.purge_deleted(params),
            "reindex" => self.reindex(params),
            "reembed" => self.reembed(params),
            "update" => self.update(params),
            "supersede" => self.supersede(params),
            "detach" => crate::detach::detach(&self.store, &self.settings, params),
            "diff" => self.diff(params),
            "lint" => self.lint(params),
            "produce" => self.produce(params),
            "sync" => self.sync(params),
            "ingest" => {
                let force = params.get("force").and_then(Json::as_bool).unwrap_or(false);
                let reattach = crate::detach::require_attached(
                    &self.store,
                    &self.settings,
                    force,
                    self.settings.bundle_root.as_deref().map(Path::new),
                )?;
                let report = crate::converters::ingest(
                    &self.store,
                    &self.settings,
                    &self.embedder,
                    &self.pools,
                    params,
                )?;
                if reattach {
                    crate::detach::clear_detached(&self.store)?;
                }
                Ok(report)
            }
            "pin_info" => self.pin_info(),
            "lanes" => self.lanes(),
            "doctor" => self.doctor(params),
            "search" => self.search(params),
            "embed" => self.embed(params),
            "read" => self.read(params),
            "traverse" => self.traverse(params),
            "import_files" => self.import_files(params),
            "import_file" => self.import_file(params),
            "import_bundle" => self.import_bundle(params),
            _ => unreachable!("read op without dispatch"),
        }
    }

    /// Python's `get_by_id` op returns `None` for a missing concept.
    pub fn get_by_id(&self, concept_id: &str) -> Result<Json> {
        require_nonempty("get_by_id", "concept_id", concept_id)?;
        Ok(self.store.get_by_id(concept_id)?.unwrap_or(Json::Null))
    }

    /// CLI-only `retitle-thoughts`: plan or apply first-sentence titles for
    /// legacy `Thought: <topic>` concepts. Materialized (file-backed) ideas
    /// are reported under `skipped` because their bundle file owns the title.
    pub fn retitle_thoughts(&self, topic: Option<&str>, apply: bool) -> Result<Json> {
        let rows = self.store.query(
            "MATCH (c:Concept) WHERE c.title STARTS WITH 'Thought: '              RETURN c.id AS id, c.title AS title, c.type AS type,              c.description AS description, c.tags AS tags, c.body AS body              ORDER BY c.id",
            vec![],
        )?;
        let ids: Vec<String> = rows
            .iter()
            .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
            .collect();
        let file_backed: BTreeSet<String> = if ids.is_empty() {
            BTreeSet::new()
        } else {
            let values = lbug::Value::List(
                lbug::LogicalType::String,
                ids.iter().cloned().map(lbug::Value::String).collect(),
            );
            self.store
                .query(
                    "MATCH (f:FileHash) WHERE f.concept_id IN $ids                      RETURN f.concept_id AS c",
                    vec![("ids", values)],
                )?
                .into_iter()
                .filter_map(|row| {
                    row.get("c")
                        .and_then(Json::as_str)
                        .map(str::to_string)
                })
                .collect()
        };

        let mut plan = Vec::new();
        let mut work = Vec::new();
        let mut skipped = Vec::new();
        let mut planned: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let now = crate::model::local_now_datetime();
        for row in &rows {
            let Some(id) = row.get("id").and_then(Json::as_str) else {
                continue;
            };
            let title = row.get("title").and_then(Json::as_str).unwrap_or_default();
            let kind = row.get("type").and_then(Json::as_str).unwrap_or_default();
            let body = row.get("body").and_then(Json::as_str).unwrap_or_default();
            let front = crate::markdown::parse_frontmatter(body);
            let thought = kind == "thought"
                || front.metadata.get("thought_type").and_then(Json::as_str) == Some("reasoning");
            if !thought {
                continue;
            }
            let t = front
                .metadata
                .get("topic")
                .and_then(Json::as_str)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| title.trim_start_matches("Thought: ").to_string());
            if title != format!("Thought: {t}") {
                continue;
            }
            if topic.is_some_and(|wanted| wanted != t) {
                continue;
            }
            if file_backed.contains(id) {
                skipped.push(id.to_string());
                continue;
            }
            let slug = {
                let value = crate::converters::slugify_topic(&t);
                if value.is_empty() {
                    "untitled".to_string()
                } else {
                    value
                }
            };
            let base = crate::converters::auto_thought_title(&front.content, &t, &now);
            let taken = planned.entry(slug.clone()).or_default();
            let mut new_title = base.clone();
            let mut suffix = 2;
            while taken.contains(&new_title) || self.thought_title_exists(&slug, &new_title, id)? {
                new_title = format!("{base} ({suffix})");
                suffix += 1;
            }
            taken.insert(new_title.clone());
            plan.push(serde_json::json!({
                "concept_id": id,
                "topic": t,
                "old_title": title,
                "new_title": new_title,
            }));
            let tags = crate::model::normalize_tags(row.get("tags").unwrap_or(&Json::Null));
            work.push((
                id.to_string(),
                t,
                front.content,
                new_title,
                tags,
                kind.to_string(),
            ));
        }
        if apply {
            for (id, t, text, new_title, tags, kind) in &work {
                let mut params = Map::new();
                params.insert("kind".into(), Json::String("thoughts".into()));
                params.insert("thoughts".into(), Json::String(text.clone()));
                params.insert("topic".into(), Json::String(t.clone()));
                params.insert("concept_id".into(), Json::String(id.clone()));
                params.insert("title".into(), Json::String(new_title.clone()));
                params.insert(
                    "tags".into(),
                    Json::Array(tags.iter().cloned().map(Json::String).collect()),
                );
                params.insert("type".into(), Json::String(kind.clone()));
                self.call("ingest", &params)?;
            }
        }
        Ok(serde_json::json!({
            "applied": apply,
            "count": plan.len(),
            "plan": plan,
            "skipped": skipped,
        }))
    }

    fn thought_title_exists(&self, slug: &str, title: &str, exclude_id: &str) -> Result<bool> {
        let prefix = format!("thoughts/{slug}/");
        Ok(self
            .store
            .query(
                "MATCH (c:Concept) WHERE c.title = $title RETURN c.id AS id",
                vec![("title", lbug::Value::String(title.into()))],
            )?
            .into_iter()
            .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
            .any(|id| id != exclude_id && id.starts_with(&prefix)))
    }

    pub fn list_directory(&self, directory_id: &str) -> Result<Json> {
        Ok(Json::Array(self.store.list_directory(directory_id)?))
    }

    pub fn list_images(&self, concept_id: &str) -> Result<Json> {
        require_nonempty("list_images", "concept_id", concept_id)?;
        if self.store.get_by_id(concept_id)?.is_none() {
            return Err(unknown_concept("list_images", "concept_id", concept_id));
        }
        Ok(Json::Array(self.store.list_images(concept_id)?))
    }

    pub fn get_image(&self, asset_id: &str) -> Result<Json> {
        require_nonempty("get_image", "asset_id", asset_id)?;
        self.store.get_image(asset_id)?.ok_or_else(|| {
            OkfError::new(
                "UNKNOWN_ASSET",
                format!("image asset '{asset_id}' does not exist"),
            )
            .op("get_image")
            .field("asset_id", Json::String(asset_id.into()))
            .remedy("list_images(concept_id) names the asset ids")
        })
    }

    pub fn list_deleted(&self) -> Result<Json> {
        Ok(Json::Array(self.store.list_deleted()?))
    }

    pub fn list_broken_links(&self) -> Result<Json> {
        Ok(Json::Array(self.store.list_broken_links()?))
    }

    pub fn pin_info(&self) -> Result<Json> {
        let mut info = self.store.pin_info()?;
        let empty = info.get("empty").and_then(Json::as_bool).unwrap_or(true);
        if let Some(embedder) = self.embedder.loaded() {
            if let Some(configured) = info.get_mut("configured").and_then(Json::as_object_mut) {
                let precision = embedder.precision();
                configured.insert(
                    "expected_precision".into(),
                    if precision == "external" {
                        Json::Null
                    } else {
                        Json::String(precision.into())
                    },
                );
                configured.insert(
                    "space".into(),
                    embedder.space().map(Json::String).unwrap_or(Json::Null),
                );
                let family = embedder.family();
                configured.insert("embedding_family".into(), Json::String(family));
            }
        }
        #[cfg(any(feature = "vision", feature = "external"))]
        if let Some(vision) = self.pools.vision.loaded() {
            if let Some(image) = info.get_mut("image").and_then(Json::as_object_mut) {
                image.insert(
                    "configured_model".into(),
                    Json::String(vision.model_id().into()),
                );
                let precision = vision.precision();
                image.insert(
                    "configured_precision".into(),
                    if precision == "external" {
                        Json::Null
                    } else {
                        Json::String(precision.into())
                    },
                );
                image.insert(
                    "configured_space".into(),
                    vision.space().map(Json::String).unwrap_or(Json::Null),
                );
                image.insert(
                    "configured_text_space".into(),
                    vision
                        .text_space()
                        .map(|value| Json::String(value.to_string()))
                        .unwrap_or(Json::Null),
                );
            }
            // The host names its own model, precision, space, text partner and
            // text space only once open, so recompute every image pin mismatch
            // against what it declared instead of overwriting with model_id alone.
            let has_vision_rows = self.store.has_vision_rows()?;
            let mut image_mismatch: Vec<Json> = Vec::new();
            if has_vision_rows {
                let image = info.get("image");
                let pinned_image_model = image
                    .and_then(|image| image.get("pinned_model"))
                    .and_then(Json::as_str);
                if pinned_image_model.is_some_and(|pinned| pinned != vision.model_id()) {
                    image_mismatch.push(Json::String("model_id".into()));
                }
                let pinned_precision = image
                    .and_then(|image| image.get("pinned_precision"))
                    .and_then(Json::as_str);
                let loaded_precision = vision.precision();
                if loaded_precision != "external"
                    && pinned_precision.is_some_and(|pinned| pinned != loaded_precision)
                {
                    image_mismatch.push(Json::String("precision".into()));
                }
                let pinned_space = image
                    .and_then(|image| image.get("pinned_space"))
                    .and_then(Json::as_str);
                if let (Some(pinned), Some(loaded)) = (pinned_space, vision.space()) {
                    if pinned != loaded.as_str() {
                        image_mismatch.push(Json::String("space".into()));
                    }
                }
                if let Some(pinned_partner) =
                    self.store.meta_text("embedding_image_text_partner")?
                {
                    let loaded_partner = vision
                        .text_partner()
                        .map(str::to_string)
                        .or_else(|| crate::embed::builtin_text_partner(vision.model_id()));
                    if loaded_partner.is_some_and(|loaded| loaded != pinned_partner) {
                        image_mismatch.push(Json::String("text_partner".into()));
                    }
                }
                let pinned_text_space = image
                    .and_then(|image| image.get("pinned_text_space"))
                    .and_then(Json::as_str);
                if let (Some(pinned), Some(loaded)) = (pinned_text_space, vision.text_space()) {
                    if pinned != loaded {
                        image_mismatch.push(Json::String("text_space".into()));
                    }
                }
            }
            if let Some(object) = info.as_object_mut() {
                object.insert("image_mismatch".into(), Json::Array(image_mismatch));
            }
        }
        let pinned = info.get("pinned").cloned().unwrap_or(Json::Null);
        let configured = info.get("configured").cloned().unwrap_or(Json::Null);
        let mut mismatch = Vec::new();
        if !empty {
            if let (Some(a), Some(b)) = (
                pinned.get("model_id").and_then(Json::as_str),
                configured.get("model_id").and_then(Json::as_str),
            ) {
                if a != b {
                    mismatch.push("model_id".to_string());
                }
            }
            if let (Some(a), Some(b)) = (
                pinned.get("precision").and_then(Json::as_str),
                configured.get("expected_precision").and_then(Json::as_str),
            ) {
                if a != b {
                    mismatch.push("precision".to_string());
                }
            }
            if let (Some(a), Some(b)) = (
                pinned.get("space").and_then(Json::as_str),
                configured.get("space").and_then(Json::as_str),
            ) {
                if a != b {
                    mismatch.push("space".to_string());
                }
            }
        }
        if let Some(Json::Array(image)) = info.get("image_mismatch") {
            for entry in image {
                if let Some(name) = entry.as_str() {
                    mismatch.push(format!("image_{name}"));
                }
            }
        }
        if let Some(obj) = info.as_object_mut() {
            obj.insert(
                "mismatch".into(),
                Json::Array(mismatch.into_iter().map(Json::String).collect()),
            );
        }
        Ok(info)
    }

    pub fn lanes(&self) -> Result<Json> {
        let mut lanes = self.store.lanes()?;
        if let Some(embedder) = self.embedder.loaded() {
            let pins = self.store.pin_info()?;
            let pinned_space = pins
                .get("pinned")
                .and_then(|p| p.get("space"))
                .cloned()
                .unwrap_or(Json::Null);
            if let Some(Json::Object(embed)) = lanes.get_mut("embed") {
                embed.insert("model_id".into(), Json::String(embedder.model_id().into()));
                embed.insert(
                    "precision".into(),
                    Json::String(embedder.precision().into()),
                );
                embed.insert(
                    "space".into(),
                    embedder.space().map_or(Json::Null, Json::String),
                );
                embed.insert("pinned_space".into(), pinned_space);
            }
        }
        #[cfg(any(feature = "vision", feature = "external"))]
        if let Some(vision) = self.pools.vision.loaded() {
            if let Some(Json::Object(image)) = lanes.get_mut("image") {
                image.insert("model_id".into(), Json::String(vision.model_id().into()));
                image.insert("precision".into(), Json::String(vision.precision().into()));
                image.insert(
                    "space".into(),
                    vision.space().map_or(Json::Null, Json::String),
                );
                image.insert(
                    "text_partner".into(),
                    vision
                        .text_partner()
                        .map_or(Json::Null, |partner| Json::String(partner.into())),
                );
                image.insert(
                    "text_space".into(),
                    vision
                        .text_space()
                        .map_or(Json::Null, |space| Json::String(space.into())),
                );
            }
        }
        #[cfg(any(feature = "embed", feature = "external"))]
        if let Some(precision) = self.reranker.precision() {
            if let Some(Json::Object(rerank)) = lanes.get_mut("rerank") {
                rerank.insert("precision".into(), Json::String(precision.into()));
            }
        }
        Ok(lanes)
    }

    /// Per lane, the vector-space pin the graph holds next to the one this
    /// session's engine produces (`/health.pins`, OKF-8). It never loads an
    /// engine: `engine_pin` is `null` with `engine_loaded: false` until the
    /// first op that needs it. `match` is `null` when either side is unknown.
    /// A mismatch shows here before an op is refused with
    /// `SPACE_PIN_MISMATCH`.
    pub fn pin_report(&self) -> Result<Json> {
        fn lane(db_pin: Json, engine: Option<Option<String>>) -> Json {
            let loaded = engine.is_some();
            let engine_pin = engine.flatten();
            let matches = match (db_pin.as_str(), engine_pin.as_deref()) {
                (Some(db), Some(engine)) => Json::Bool(db == engine),
                _ => Json::Null,
            };
            serde_json::json!({
                "db_pin": db_pin,
                "engine_pin": engine_pin,
                "engine_loaded": loaded,
                "match": matches,
            })
        }
        let pins = self.store.pin_info()?;
        let db_text = pins
            .get("pinned")
            .and_then(|p| p.get("space"))
            .cloned()
            .unwrap_or(Json::Null);
        let db_image = pins
            .get("image")
            .and_then(|p| p.get("pinned_space"))
            .cloned()
            .unwrap_or(Json::Null);
        let text_engine = self.embedder.loaded().map(|engine| engine.space());
        #[cfg(any(feature = "vision", feature = "external"))]
        let image_engine = self.pools.vision.loaded().map(|engine| engine.space());
        #[cfg(not(any(feature = "vision", feature = "external")))]
        let image_engine: Option<Option<String>> = None;
        Ok(serde_json::json!({
            "embed": lane(db_text, text_engine),
            "image": lane(db_image, image_engine),
            "empty": pins.get("empty").cloned().unwrap_or(Json::Null),
        }))
    }

    pub fn doctor(&self, params: &Map<String, Json>) -> Result<Json> {
        use crate::model::{utc_now_datetime, PyDateTime};
        let schema_version_now = self.store.schema_version()?;

        let stale_days = opt_i64(params, "stale_days")?.unwrap_or(365);
        let strict = opt_bool(params, "strict")?.unwrap_or(false);
        let fix = opt_bool(params, "fix")?.unwrap_or(false);
        let fixed = if fix {
            let result = self.with_write_lock("doctor", || self.doctor_fix())?;
            // Python's doctor fix does not take the router write lock; to
            // preserve its informational stale-lock output while still being
            // safe, release the sidecar immediately after the repair.
            self.cleanup_write_lock_file();
            Some(result)
        } else {
            None
        };

        let concepts = self.store.query(
            "MATCH (c:Concept) RETURN c.id AS id, c.title AS title, \
             c.description AS description, c.timestamp AS timestamp, c.body AS body",
            vec![],
        )?;
        let live_ids: BTreeSet<String> = concepts
            .iter()
            .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
            .collect();
        let tombstoned: BTreeSet<String> = self
            .store
            .query(
                "MATCH (d:DeletedConcept) RETURN d.original_id AS id",
                vec![],
            )
            .unwrap_or_default()
            .into_iter()
            .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
            .collect();

        let mut findings: Vec<Map<String, Json>> = Vec::new();
        let mut add = |path: &str, severity: &str, rule: &str, message: String| {
            let mut row = Map::new();
            row.insert("path".into(), Json::String(path.into()));
            row.insert("severity".into(), Json::String(severity.into()));
            row.insert("rule".into(), Json::String(rule.into()));
            row.insert("message".into(), Json::String(message));
            findings.push(row);
        };

        // Search-index inventory and missing-index findings. The query uses a
        // connection with vector/FTS loaded, like the Python schema manager.
        let mut index_info: Vec<Json> = Vec::new();
        match self.store.index_inventory() {
            Ok(rows) => {
                let dim = self
                    .store
                    .schema_embedding_dim()?
                    .unwrap_or(self.store.settings().embedding_dim);
                let mut present: BTreeMap<(String, String), Map<String, Json>> = BTreeMap::new();
                for row in rows {
                    let table = row
                        .get("table_name")
                        .and_then(Json::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let name = row
                        .get("index_name")
                        .and_then(Json::as_str)
                        .unwrap_or_default()
                        .to_string();
                    if name != "_PK" && !table.is_empty() && !name.is_empty() {
                        present.insert((table, name), row);
                    }
                }
                for ((table, name), row) in &present {
                    let kind = row.get("index_type").and_then(Json::as_str).unwrap_or("?");
                    let properties = row
                        .get("property_names")
                        .and_then(Json::as_array)
                        .map(|items| {
                            items
                                .iter()
                                .filter_map(Json::as_str)
                                .collect::<Vec<_>>()
                                .join(", ")
                        })
                        .unwrap_or_default();
                    let mut detail = properties;
                    if kind == "HNSW" {
                        let definition = row
                            .get("index_definition")
                            .and_then(Json::as_str)
                            .unwrap_or_default();
                        detail.push_str(&format!("; {}, dim {}", hnsw_metric(definition), dim));
                    }
                    index_info.push(serde_json::json!({
                        "rule": "search_index",
                        "message": format!("index {table}.{name}: {kind} ({detail})"),
                    }));
                }
                for (table, name) in INDEX_SPECS {
                    if !present.contains_key(&(table.to_string(), name.to_string())) {
                        add(
                            "<database>",
                            "warning",
                            "missing_index",
                            format!(
                                "search index {table}.{name} is missing — \
                                search on that table falls back to one source; \
                                run 'okf reindex'"
                            ),
                        );
                    }
                }
            }
            Err(err) => {
                let source = self
                    .settings
                    .extension_dir
                    .as_deref()
                    .map(|dir| format!("extension_dir {dir}"))
                    .unwrap_or_else(|| "the Ladybug extension repository".into());
                let detail = format!("vector: {}", err.message);
                add(
                    "<database>",
                    "error",
                    "search_unavailable",
                    format!(
                        "vector/fts extensions not loaded from {source} — hybrid \
                        search is unavailable, only rank='ppr' works ({detail}). \
                        Run 'okf setup extensions' and set [database] extension_dir."
                    ),
                );
            }
        }

        for link in self.store.list_broken_links()? {
            let source = link.get("source").and_then(Json::as_str).unwrap_or("");
            let target = link.get("target").and_then(Json::as_str).unwrap_or("");
            let kind = link
                .get("kind")
                .and_then(Json::as_str)
                .filter(|value| !value.is_empty())
                .unwrap_or("mention");
            let reason = link
                .get("reason")
                .and_then(Json::as_str)
                .filter(|value| !value.is_empty())
                .unwrap_or("missing");
            let via = if kind == "mention" {
                String::new()
            } else {
                format!(" ({kind})")
            };
            if reason == "ambiguous" {
                let mut candidates: Vec<String> = link
                    .get("candidates")
                    .and_then(Json::as_array)
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(Json::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                candidates.sort();
                let matched = if candidates.is_empty() {
                    "several concepts".to_string()
                } else {
                    candidates.join(", ")
                };
                add(
                    source,
                    "warning",
                    "ambiguous_link",
                    format!(
                        "link '{target}'{via} is ambiguous: matches {matched} — use an id or a path link"
                    ),
                );
            } else {
                add(
                    source,
                    "error",
                    "broken_link",
                    format!("links to missing concept '{target}'{via}"),
                );
            }
        }

        for row in self.store.query(
            "MATCH (f:FileHash) RETURN f.path AS path, f.concept_id AS cid",
            vec![],
        )? {
            let path = row.get("path").and_then(Json::as_str).unwrap_or("");
            let cid = row.get("cid").and_then(Json::as_str);
            let known = cid.is_some_and(|id| live_ids.contains(id) || tombstoned.contains(id));
            if !known {
                let label = cid.unwrap_or("None");
                add(
                    path,
                    "error",
                    "orphan_hash",
                    format!(
                        "hash tracked for missing concept '{label}' (crashed import?) — cleared by --fix"
                    ),
                );
            }
        }

        let mut titles: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for row in &concepts {
            let title = row.get("title").and_then(Json::as_str).unwrap_or("");
            let id = row.get("id").and_then(Json::as_str).unwrap_or("");
            if !title.is_empty() {
                titles
                    .entry(title.to_string())
                    .or_default()
                    .push(id.to_string());
            }
        }
        for (title, ids) in &titles {
            if ids.len() > 1 {
                let mut sorted = ids.clone();
                sorted.sort();
                for cid in &sorted {
                    let others: Vec<&str> = sorted
                        .iter()
                        .filter(|other| *other != cid)
                        .map(String::as_str)
                        .collect();
                    add(
                        cid,
                        "warn",
                        "duplicate_title",
                        format!(
                            "title '{title}' also used by {} ([[{title}]] links resolve to neither)",
                            others.join(", ")
                        ),
                    );
                }
            }
        }

        let mut degrees: BTreeMap<String, (i64, i64)> = BTreeMap::new();
        for row in self.store.query(
            "MATCH (a:Concept)-[:LINKS_TO]->(b:Concept) \
             RETURN a.id AS src, b.id AS dst",
            vec![],
        )? {
            let src = row.get("src").and_then(Json::as_str).unwrap_or("");
            let dst = row.get("dst").and_then(Json::as_str).unwrap_or("");
            degrees.entry(src.to_string()).or_default().0 += 1;
            degrees.entry(dst.to_string()).or_default().1 += 1;
        }

        let linked_assets: BTreeSet<(String, String)> = self
            .store
            .query(
                "MATCH (c:Concept)-[:INCLUDES_ASSET]->(i:ImageAsset) \
                 RETURN c.id AS cid, i.id AS aid",
                vec![],
            )?
            .into_iter()
            .filter_map(|row| {
                let cid = row.get("cid").and_then(Json::as_str)?;
                let aid = row.get("aid").and_then(Json::as_str)?;
                Some((cid.to_string(), aid.to_string()))
            })
            .collect();
        let configured_roots = crate::roots::Roots::from_settings(&self.settings);

        let now = utc_now_datetime();
        for row in &concepts {
            let cid = row.get("id").and_then(Json::as_str).unwrap_or("");
            if let Some(body) = row.get("body").and_then(Json::as_str) {
                let refs = crate::image_ingest::extract_refs(body);
                if !refs.is_empty() {
                    let (alias, _) = crate::roots::split_namespaced(cid);
                    let bundle_root = configured_roots
                        .root_for_alias(&alias)
                        .or_else(|| self.settings.bundle_root.as_deref().map(Path::new));
                    let base_dir: Option<PathBuf> = self
                        .store
                        .file_hash_keys_for_concept(cid)
                        .ok()
                        .and_then(|keys| {
                            keys.iter()
                                .flat_map(|key| self.store.resolve_file_paths(key))
                                .find(|path| path.is_file())
                                .and_then(|path| path.parent().map(Path::to_path_buf))
                        });
                    for (offset, (_alt, src)) in refs.into_iter().enumerate() {
                        let aid = crate::image_ingest::asset_id(cid, offset + 1, &src);
                        if !linked_assets.contains(&(cid.to_string(), aid)) {
                            let message = match crate::image_ingest::diagnose_unlinked_image(
                                &src,
                                base_dir.as_deref(),
                                bundle_root,
                                &self.settings,
                            ) {
                                Some((_, detail)) => {
                                    format!("image '{}' was skipped: {detail}", src)
                                }
                                None => format!(
                                    "image '{}' is not stored in the graph (re-import to index it)",
                                    src
                                ),
                            };
                            add(cid, "warn", "missing_image", message);
                        }
                    }
                }
            }
            if cid.ends_with("index") || cid.ends_with("log") {
                continue;
            }
            let (out_d, in_d) = degrees.get(cid).copied().unwrap_or((0, 0));
            if out_d == 0 && in_d == 0 {
                add(
                    cid,
                    "warn",
                    "orphan",
                    "no incoming or outgoing links".into(),
                );
            }
            if row
                .get("description")
                .and_then(Json::as_str)
                .unwrap_or("")
                .trim()
                .is_empty()
            {
                add(
                    cid,
                    "warn",
                    "missing_description",
                    "empty description".into(),
                );
            }
            if let Some(timestamp) = row.get("timestamp").and_then(Json::as_str) {
                if let Ok(parsed) = PyDateTime::parse(timestamp) {
                    let age_days = (now.as_naive() - parsed.as_naive()).as_seconds_f64() / 86_400.0;
                    if age_days > stale_days as f64 {
                        add(
                            cid,
                            "warn",
                            "stale",
                            format!("timestamp {timestamp} is {} days old", age_days as i64),
                        );
                    }
                }
            }
        }

        findings.sort_by(|left, right| {
            let key = |row: &Map<String, Json>| {
                (
                    row.get("rule")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .to_string(),
                    row.get("path")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .to_string(),
                )
            };
            key(left).cmp(&key(right))
        });

        let mut summary: BTreeMap<String, i64> = BTreeMap::new();
        for finding in &findings {
            let rule = finding
                .get("rule")
                .and_then(Json::as_str)
                .unwrap_or("")
                .to_string();
            *summary.entry(rule).or_default() += 1;
        }
        let deductions: &[(&str, i64, i64)] = &[
            ("search_unavailable", 20, 20),
            ("broken_link", 5, 40),
            ("ambiguous_link", 3, 15),
            ("orphan_hash", 5, 30),
            ("orphan", 2, 20),
            ("missing_image", 2, 20),
            ("duplicate_title", 3, 15),
            ("stale", 1, 10),
            ("missing_description", 1, 15),
        ];
        let mut score = 100i64;
        for (rule, count) in &summary {
            if let Some((points, cap)) = deductions
                .iter()
                .find(|(name, _, _)| name == rule)
                .map(|(_, points, cap)| (*points, *cap))
            {
                score -= (points * count).min(cap);
            }
        }
        score = score.max(0);

        let mut info = Vec::new();
        let mut incoming: Vec<(String, i64)> = degrees
            .iter()
            .filter(|(_, (_, ind))| *ind > 0)
            .map(|(id, (_, ind))| (id.clone(), *ind))
            .collect();
        incoming.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
        for (id, count) in incoming.into_iter().take(3) {
            info.push(serde_json::json!({
                "rule": "hub_concentration",
                "message": format!("'{id}' has {count} incoming link(s)")
            }));
        }
        info.extend(index_info);

        // Pre-0.7 image rows still on the removed `omni` route.
        let stale_omni = self
            .store
            .query(
                "MATCH (i:ImageAsset) WHERE i.embed_route = 'omni' \
                 RETURN i.id AS iid",
                vec![],
            )?
            .len();
        if stale_omni > 0 {
            info.push(serde_json::json!({
                "rule": "stale_omni_images",
                "message": format!(
                    "{stale_omni} image asset(s) use the removed omni route — \
                    re-import to re-embed by caption"
                ),
            }));
        }

        // Image route counts plus the pinned image model/precision.
        let routes = self.store.query(
            "MATCH (i:ImageAsset) RETURN i.embed_route AS route, count(*) AS n",
            vec![],
        )?;
        if !routes.is_empty() {
            let mut counts: Vec<(String, i64)> = routes
                .into_iter()
                .map(|row| {
                    let route = row
                        .get("route")
                        .map(|value| match value {
                            Json::String(text) => text.clone(),
                            Json::Null => "None".into(),
                            other => other.to_string(),
                        })
                        .unwrap_or_else(|| "None".into());
                    let n = row.get("n").and_then(Json::as_i64).unwrap_or(0);
                    (route, n)
                })
                .collect();
            counts.sort_by(|left, right| left.0.cmp(&right.0));
            let summary = counts
                .into_iter()
                .map(|(route, n)| format!("{route}={n}"))
                .collect::<Vec<_>>()
                .join(", ");
            let pins = self.store.pin_info()?;
            let image = pins.get("image");
            let model = image
                .and_then(|obj| obj.get("pinned_model"))
                .and_then(Json::as_str)
                .unwrap_or("(unpinned)");
            let precision = image
                .and_then(|obj| obj.get("pinned_precision"))
                .and_then(Json::as_str)
                .unwrap_or("(unpinned)");
            info.push(serde_json::json!({
                "rule": "image_routes",
                "message": format!(
                    "image assets: {summary}; image model={model} precision={precision}"
                ),
            }));
        }

        // A leftover `<db>.lock` file is only informational: probe it without
        // blocking, exactly like the Python `fasteners` check.
        let lock_path = self.lock_path();
        if lock_path.is_file() {
            if let Ok(file) = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&lock_path)
            {
                let mut probe = fd_lock::RwLock::new(file);
                let name = lock_path
                    .file_name()
                    .map(|value| value.to_string_lossy().into_owned())
                    .unwrap_or_default();
                match probe.try_write() {
                    Ok(guard) => {
                        drop(guard);
                        info.push(serde_json::json!({
                            "rule": "stale_lock",
                            "message": format!(
                                "lock file '{name}' exists but no live holder \
                                (leftover from a crash/kill?) — harmless, but safe to \
                                remove after checking no okf/mcp process is running"
                            ),
                        }))
                    }
                    Err(_) => info.push(serde_json::json!({
                        "rule": "db_lock_held",
                        "message": format!(
                            "lock file '{name}' is held by a live process \
                            (another okf/mcp writer?) — run one writer per database"
                        ),
                    })),
                };
            }
        }

        // The Python admin layer appends one line per configured lane after
        // the schema/env probes. Report the same lane identity without opening
        // any engine.
        info.extend(doctor_lane_info(&self.lanes()?));

        let migrated_from = self.store.meta_text("provenance.migrated_from")?;
        let migrated_at = self.store.meta_text("provenance.migrated_at")?;
        let migration_message = match (&migrated_from, &migrated_at) {
            (Some(from), Some(at)) => {
                format!("schema v{schema_version_now} (migrated from v{from} at {at})")
            }
            (Some(from), None) => {
                format!("schema v{schema_version_now} (migrated from v{from})")
            }
            _ => format!("schema v{schema_version_now} (no migration recorded)"),
        };
        info.push(serde_json::json!({
            "rule": "schema",
            "message": migration_message,
        }));

        let detached = if self.store.meta_int("detached")?.unwrap_or(0) == 1 {
            let roots = self
                .store
                .query(
                    "MATCH (s:SourceRoot) RETURN s.alias AS alias, s.path AS path, \
                     s.file_count AS file_count, s.last_seen AS last_seen",
                    vec![],
                )
                .unwrap_or_default();
            Some(serde_json::json!({
                "detached_at": self.store.meta_int("detached_at")?.unwrap_or(0),
                "roots": roots,
            }))
        } else {
            None
        };

        let file_paths: Vec<String> = self.store.file_hashes()?.into_keys().collect();
        let mut targets: Vec<(String, String)> = Vec::new();
        if let Some(root) = self.settings.bundle_root.as_ref() {
            targets.push((String::new(), root.clone()));
        }
        targets.extend(
            self.settings
                .roots
                .iter()
                .map(|(alias, path)| (alias.clone(), path.clone())),
        );
        let roots: Vec<Json> = targets
            .into_iter()
            .map(|(alias, path)| {
                let prefix = if alias.is_empty() {
                    String::new()
                } else {
                    format!("@{alias}/")
                };
                let tracked_files = if alias.is_empty() {
                    file_paths.iter().filter(|p| !p.starts_with('@')).count()
                } else {
                    file_paths.iter().filter(|p| p.starts_with(&prefix)).count()
                };
                let concepts = if alias.is_empty() {
                    live_ids.iter().filter(|id| !id.starts_with('@')).count()
                } else {
                    live_ids.iter().filter(|id| id.starts_with(&prefix)).count()
                };
                serde_json::json!({
                    "alias": if alias.is_empty() { "<primary>" } else { &alias },
                    "path": path,
                    "present": Path::new(&path).is_dir(),
                    "tracked_files": tracked_files,
                    "concepts": concepts,
                })
            })
            .collect();

        let report = serde_json::json!({
            "concepts": concepts.len(),
            "detached": detached,
            "findings": findings,
            "info": info,
            "roots": roots,
            "score": score,
            "summary": summary,
            "schema": {
                "version": schema_version_now,
                "migrated_from": migrated_from,
                "migrated_at": migrated_at,
            },
        });
        let result = serde_json::json!({"report": report, "fixed": fixed});
        if strict && !findings.is_empty() {
            return Err(OkfError::outcome(
                "DOCTOR_FINDINGS",
                format!("doctor found {} finding(s)", findings.len()),
                result,
            )
            .op("doctor")
            .field("findings", Json::from(findings.len() as i64))
            .field("score", Json::from(score)));
        }
        Ok(result)
    }

    /// Safe doctor repairs: link repair plus orphan delta rows, and the image
    /// rows no concept links any more. Timestamp normalization and
    /// reviewed-concept skipping are the remaining compatibility refinements
    /// tracked by BUG-045.
    fn doctor_fix(&self) -> Result<Json> {
        let mut skipped: BTreeSet<String> = BTreeSet::new();
        for row in self.store.query(
            "MATCH (c:Concept) RETURN c.id AS id, c.extra AS extra",
            vec![],
        )? {
            let reviewed = row
                .get("extra")
                .and_then(Json::as_object)
                .and_then(|extra| extra.get("reviewed"))
                .map(|value| match value {
                    Json::String(text) => text.trim().to_ascii_lowercase(),
                    Json::Bool(true) => "true".into(),
                    Json::Number(number) => number.to_string(),
                    _ => String::new(),
                })
                .is_some_and(|value| matches!(value.as_str(), "true" | "1" | "yes"));
            if reviewed {
                if let Some(id) = row.get("id").and_then(Json::as_str) {
                    skipped.insert(id.to_string());
                }
            }
        }
        let repaired = crate::ingest::repair_links_public_skip(&self.store, &skipped)?;
        let live: BTreeSet<String> = self
            .store
            .query("MATCH (c:Concept) RETURN c.id AS id", vec![])?
            .into_iter()
            .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
            .collect();
        let tombstoned: BTreeSet<String> = self
            .store
            .query(
                "MATCH (d:DeletedConcept) RETURN d.original_id AS id",
                vec![],
            )
            .unwrap_or_default()
            .into_iter()
            .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
            .collect();
        let mut cleared_files = 0i64;
        let mut cleared_dirs = 0i64;
        let mut dirs: BTreeSet<String> = BTreeSet::new();
        for row in self.store.query(
            "MATCH (f:FileHash) RETURN f.path AS path, f.concept_id AS cid, f.dir AS dir",
            vec![],
        )? {
            let path = row.get("path").and_then(Json::as_str).unwrap_or("");
            let cid = row.get("cid").and_then(Json::as_str);
            let orphan = cid.is_none_or(|id| !live.contains(id) && !tombstoned.contains(id));
            if !orphan {
                continue;
            }
            let dir = row
                .get("dir")
                .and_then(Json::as_str)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| {
                    Path::new(path)
                        .parent()
                        .map(|parent| parent.to_string_lossy().into_owned())
                        .filter(|parent| !parent.is_empty())
                        .unwrap_or_else(|| ".".to_string())
                });
            self.store.forget_file_hash(path)?;
            cleared_files += 1;
            dirs.insert(dir);
        }
        // Python counts the attempted parent deletions even when a legacy
        // graph never wrote the DirHash row (the fixture's orphan is such a
        // case); the DELETE itself is idempotent.
        for dir in dirs {
            self.store.delete_dir_hash(&dir)?;
            cleared_dirs += 1;
        }
        // Image rows no concept links: what an older replacement left behind
        // when it detached the concept before the image ingest could reference
        // count the rows. One transaction, so the image pins clear once with
        // the last vision row.
        let cleared_images = self.store.sweep_orphan_image_assets()?;
        if cleared_images > 0 {
            tracing::info!("doctor: removed {cleared_images} image asset row(s) no concept links");
        }
        Ok(serde_json::json!({
            "repaired_links": repaired,
            "normalized_timestamps": 0,
            "skipped_reviewed": skipped,
            "cleared_orphan_hashes": cleared_files,
            "cleared_dir_hashes": cleared_dirs,
        }))
    }

    pub fn read(&self, params: &Map<String, Json>) -> Result<Json> {
        let concept_id = str_param(params, "concept_id")?;
        let include = opt_str(params, "include")?.unwrap_or_else(|| "body".into());
        const INCLUDES: &[&str] = &["body", "chunks", "document", "context"];
        if !INCLUDES.contains(&include.as_str()) {
            return Err(OkfError::new(
                "BAD_VALUE",
                format!(
                    "include must be one of 'body', 'chunks', 'document', 'context', got '{include}'"
                ),
            )
            .op("read")
            .field("include", Json::String(include)));
        }
        let max_tokens = opt_i64(params, "max_tokens")?;
        if let Some(budget) = max_tokens {
            if budget < 1 {
                return Err(bad_value2(
                    "read",
                    format!("max_tokens must be >= 1, got {budget}"),
                    vec![("max_tokens", Json::from(budget))],
                ));
            }
        }
        let concept = self
            .store
            .get_by_id(concept_id)?
            .ok_or_else(|| unknown_concept("read", "concept", concept_id))?;
        if let Some(budget) = max_tokens {
            return self.read_with_budget(concept_id, &include, budget, &concept);
        }
        match include.as_str() {
            "chunks" => Ok(Json::Array(self.store.get_chunks(concept_id)?)),
            "document" => {
                let chunks = self.store.get_chunks(concept_id)?;
                if chunks.is_empty() {
                    return Err(OkfError::new(
                        "UNKNOWN_CONCEPT",
                        format!("concept '{concept_id}' has no chunks to rebuild"),
                    )
                    .op("read")
                    .field("concept_id", Json::String(concept_id.into()))
                    .remedy("use include='body' for unchunked concepts"));
                }
                let typed: Vec<markdown::Chunk> =
                    serde_json::from_value(Json::Array(chunks.clone())).unwrap_or_default();
                let markdown = markdown::reconstruct_document(&typed).unwrap_or_default();
                Ok(serde_json::json!({"concept_id": concept_id, "markdown": markdown}))
            }
            "context" => {
                let incoming = self
                    .store
                    .traverse(concept_id, "LINKS_TO", "INCOMING", 1, None, None)?;
                let outgoing = self
                    .store
                    .traverse(concept_id, "LINKS_TO", "OUTGOING", 1, None, None)?;
                let (ancestry, siblings) = self.store.context(concept_id, 10)?;
                Ok(serde_json::json!({
                    "incoming_links": truncate(incoming, 10),
                    "outgoing_links": truncate(outgoing, 10),
                    "ancestry": ancestry,
                    "siblings": siblings
                }))
            }
            _ => Ok(concept),
        }
    }

    /// Python `SearchEngine.read_with_budget`: ordered sections, exact
    /// tokenizer counts, proportional character truncation on the boundary.
    fn read_with_budget(
        &self,
        concept_id: &str,
        include: &str,
        max_tokens: i64,
        concept: &Json,
    ) -> Result<Json> {
        let mut sections: Vec<Json> = Vec::new();
        if include == "chunks" {
            for chunk in self.store.get_chunks(concept_id)? {
                let index = chunk.get("chunk_index").and_then(Json::as_i64).unwrap_or(0);
                let block = chunk.get("block_type").and_then(Json::as_str).unwrap_or("");
                sections.push(section(
                    chunk.get("id").and_then(Json::as_str).unwrap_or(""),
                    &format!("#{index} [{block}]"),
                    "chunk",
                    chunk.get("chunk_text").and_then(Json::as_str).unwrap_or(""),
                ));
            }
        } else if include == "document" {
            let chunks = self.store.get_chunks(concept_id)?;
            let typed: Vec<markdown::Chunk> =
                serde_json::from_value(Json::Array(chunks)).unwrap_or_default();
            let text = markdown::reconstruct_document(&typed).unwrap_or_default();
            sections.push(section(
                concept_id,
                concept.get("title").and_then(Json::as_str).unwrap_or(""),
                "document",
                &text,
            ));
        } else {
            if include == "context" {
                let mut index_rows = self.store.query(
                    "MATCH (c:Concept) WHERE c.id ENDS WITH 'index' \
                     RETURN c.id AS id, c.title AS title, c.body AS body",
                    vec![],
                )?;
                index_rows.sort_by_key(|row| {
                    let id = row.get("id").and_then(Json::as_str).unwrap_or("");
                    (if id == "index" { 0 } else { 1 }, id.to_string())
                });
                if let Some(index) = index_rows.first() {
                    let id = index.get("id").and_then(Json::as_str).unwrap_or("");
                    if id != concept_id {
                        sections.push(section_with_title(
                            id,
                            index.get("title").cloned().unwrap_or(Json::Null),
                            "index",
                            index.get("body").and_then(Json::as_str).unwrap_or(""),
                        ));
                    }
                }
            }
            sections.push(section_with_title(
                concept_id,
                concept.get("title").cloned().unwrap_or(Json::Null),
                "body",
                concept.get("body").and_then(Json::as_str).unwrap_or(""),
            ));
            if include == "context" {
                let (nodes, edges) = self.store.link_graph(None)?;
                let ranked = search::ppr(
                    &nodes,
                    &edges,
                    &[(concept_id.to_string(), 1.0)],
                    0.85,
                    1e-12,
                    200,
                    None,
                );
                let ids: Vec<String> = ranked
                    .into_iter()
                    .map(|(id, _)| id)
                    .filter(|id| id != concept_id)
                    .collect();
                if !ids.is_empty() {
                    let values = lbug::Value::List(
                        lbug::LogicalType::String,
                        ids.iter().cloned().map(lbug::Value::String).collect(),
                    );
                    let rows = self.store.query(
                        "MATCH (c:Concept) WHERE c.id IN $ids \
                         RETURN c.id AS id, c.title AS title, \
                                c.description AS description, c.body AS body",
                        vec![("ids", values)],
                    )?;
                    let meta: BTreeMap<String, Json> = rows
                        .into_iter()
                        .filter_map(|row| {
                            let id = row.get("id")?.as_str()?.to_string();
                            Some((id, Json::Object(row)))
                        })
                        .collect();
                    for id in ids {
                        let Some(row) = meta.get(&id) else { continue };
                        let title = row.get("title").and_then(Json::as_str).unwrap_or(&id);
                        let text = format!(
                            "{}\n{}\n{}",
                            title,
                            row.get("description").and_then(Json::as_str).unwrap_or(""),
                            row.get("body").and_then(Json::as_str).unwrap_or(""),
                        );
                        sections.push(section_with_title(
                            &id,
                            row.get("title").cloned().unwrap_or(Json::Null),
                            "neighbour",
                            &text,
                        ));
                    }
                }
            }
        }

        let tokenizer = self.embedder.get(&self.settings).ok();
        let count = |text: &str| -> usize {
            let fallback = || (text.chars().count() / 4).max(1);
            tokenizer
                .as_ref()
                .and_then(|embedder| embedder.count_tokens(text).ok())
                .unwrap_or_else(fallback)
        };
        let mut kept = Vec::new();
        let mut used = 0i64;
        let mut truncated = false;
        for mut sec in sections {
            let text = sec
                .get("text")
                .and_then(Json::as_str)
                .unwrap_or("")
                .to_string();
            let cost = count(&text) as i64;
            if used + cost <= max_tokens {
                used += cost;
                kept.push(sec);
                continue;
            }
            let budget = (max_tokens - used).max(0) as usize;
            sec.as_object_mut().expect("section object").insert(
                "text".to_string(),
                Json::String(truncate_to_tokens(&text, budget, &count)),
            );
            kept.push(sec);
            used = max_tokens;
            truncated = true;
            break;
        }
        Ok(serde_json::json!({
            "concept_id": concept_id,
            "include": include,
            "budget": max_tokens,
            "used": used,
            "truncated": truncated,
            "sections": kept,
        }))
    }

    /// Pydantic `str(ConceptModel)` used by the oracle harness via
    /// `json.dumps(..., default=str)`. Field order follows the Python model
    /// declaration, then graph times, then `extra` keys.
    fn concept_model_str(&self, id: &str) -> Result<String> {
        let rows = self.store.query(
            "MATCH (c:Concept {id: $id}) RETURN c.*",
            vec![("id", lbug::Value::String(id.to_string()))],
        )?;
        let Some(row) = rows.first() else {
            return Ok(String::new());
        };
        const BASE: &[(&str, Json)] = &[
            ("id", Json::String(String::new())),
            ("type", Json::String(String::new())),
            ("title", Json::Null),
            ("description", Json::Null),
            ("resource", Json::Null),
            ("tags", Json::Array(Vec::new())),
            ("timestamp", Json::Null),
            ("body", Json::String(String::new())),
            ("embedding", Json::Null),
        ];
        let mut fields: Vec<(String, Json)> = Vec::new();
        for (name, default) in BASE {
            fields.push((
                (*name).to_string(),
                row.get(&format!("c.{name}"))
                    .cloned()
                    .unwrap_or_else(|| default.clone()),
            ));
        }
        for name in ["created_at", "updated_at", "effective_at"] {
            if let Some(value) = row.get(&format!("c.{name}")) {
                fields.push((name.to_string(), value.clone()));
            }
        }
        if let Some(Json::Object(extra)) = row.get("c.extra") {
            for (key, value) in extra {
                let decoded = match value {
                    Json::String(text) if text.starts_with('{') || text.starts_with('[') => {
                        serde_json::from_str(text).unwrap_or_else(|_| value.clone())
                    }
                    other => other.clone(),
                };
                fields.push((key.clone(), decoded));
            }
        }
        Ok(fields
            .iter()
            .map(|(name, value)| {
                let datetime = ["timestamp", "created_at", "updated_at", "effective_at"]
                    .contains(&name.as_str());
                format!("{name}={}", model_value_repr(value, datetime))
            })
            .collect::<Vec<_>>()
            .join(" "))
    }

    pub fn traverse(&self, params: &Map<String, Json>) -> Result<Json> {
        let start_id = opt_str(params, "start_id")?.unwrap_or_default();
        let relationship = opt_str(params, "relationship")?.unwrap_or_else(|| "CONTAINS".into());
        let direction = opt_str(params, "direction")?.unwrap_or_else(|| "OUTGOING".into());
        let depth = opt_i64(params, "depth")?.unwrap_or(1);
        let node_type = opt_str(params, "node_type")?;
        let target =
            opt_str(params, "target_id")?.or_else(|| opt_str(params, "target").unwrap_or(None));
        let max_path_length = opt_i64(params, "max_path_length")?.unwrap_or(6);
        let link_kinds = match params.get("link_kinds") {
            Some(Json::Array(items)) => Some(
                items
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        };

        const RELS: &[&str] = &["CONTAINS", "LINKS_TO", "PART_OF", "INCLUDES_ASSET"];
        const DIRS: &[&str] = &["OUTGOING", "INCOMING", "BOTH"];
        if !RELS.contains(&relationship.as_str()) {
            return Err(OkfError::new(
                "BAD_VALUE",
                format!("relationship must be one of {RELS:?}, got '{relationship}'"),
            )
            .op("traverse"));
        }
        if !DIRS.contains(&direction.as_str()) {
            return Err(OkfError::new(
                "BAD_VALUE",
                format!("direction must be one of {DIRS:?}, got '{direction}'"),
            )
            .op("traverse"));
        }
        if depth < 1 {
            return Err(
                OkfError::new("BAD_VALUE", format!("depth must be >= 1, got {depth}"))
                    .op("traverse")
                    .field("depth", Json::from(depth)),
            );
        }
        if link_kinds.is_some() && relationship != "LINKS_TO" {
            return Err(
                OkfError::new("BAD_VALUE", "link_kinds needs relationship='LINKS_TO'")
                    .op("traverse"),
            );
        }

        let walk_passed = [
            (relationship.as_str() != "CONTAINS").then_some("relationship"),
            (direction.as_str() != "OUTGOING").then_some("direction"),
            (depth != 1).then_some("depth"),
            node_type.as_ref().map(|_| "node_type"),
            link_kinds.as_ref().map(|_| "link_kinds"),
        ]
        .into_iter()
        .flatten()
        .map(str::to_string)
        .collect::<Vec<_>>();
        let path_passed = (max_path_length != 6).then(|| "max_path_length".to_string());

        if start_id.is_empty() {
            if let Some(target) = &target {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    "target needs a non-empty start_id to build a path from",
                )
                .op("traverse")
                .field("target", Json::String(target.clone())));
            }
            if let Some(err) = ignored_params(
                "root listing",
                [walk_passed, path_passed.into_iter().collect()].concat(),
            ) {
                return Err(err);
            }
            return self.list_directory("");
        }
        if let Some(target) = target {
            if let Some(err) = ignored_params("path", walk_passed) {
                return Err(err);
            }
            for (field, id) in [("start_id", start_id.as_str()), ("target", target.as_str())] {
                if !self.store.node_exists(id)? {
                    return Err(unknown_concept("traverse", field, id));
                }
            }
            return self.find_path(&start_id, &target, max_path_length);
        }
        if let Some(err) = ignored_params("walk", path_passed.into_iter().collect()) {
            return Err(err);
        }
        if !self.store.node_exists(&start_id)? {
            return Err(unknown_concept("traverse", "start_id", &start_id));
        }
        Ok(Json::Array(self.store.traverse(
            &start_id,
            &relationship,
            &direction,
            depth,
            node_type.as_deref(),
            link_kinds.as_deref(),
        )?))
    }

    fn find_path(&self, start: &str, target: &str, max_len: i64) -> Result<Json> {
        // A path names no relationship: it takes any edge to these labels.
        const LABELS: &[&str] = &["Concept", "Chunk", "ImageAsset"];
        let max_len = max_len.clamp(1, 10) as usize;
        let mut frontier: Vec<Vec<String>> = vec![vec![start.to_string()]];
        let mut visited = std::collections::BTreeSet::from([start.to_string()]);
        for _ in 0..max_len {
            let mut next_frontier: Vec<Vec<String>> = Vec::new();
            for path in &frontier {
                let current = path.last().expect("non-empty path");
                for label in LABELS {
                    let rows = self.store.neighbours(current, label)?;
                    let mut ids = rows
                        .iter()
                        .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
                        .collect::<Vec<_>>();
                    ids.sort();
                    ids.dedup();
                    for id in ids {
                        if !visited.insert(id.clone()) {
                            continue;
                        }
                        let mut candidate = path.clone();
                        candidate.push(id.clone());
                        if id == target {
                            let mut out = Vec::new();
                            for node in &candidate {
                                out.push(self.node_projection(node)?);
                            }
                            return Ok(Json::Array(out));
                        }
                        next_frontier.push(candidate);
                    }
                }
            }
            frontier = next_frontier;
            if frontier.is_empty() {
                break;
            }
        }
        Ok(Json::Array(Vec::new()))
    }

    fn node_projection(&self, id: &str) -> Result<Json> {
        let rows = self.store.query(
            "MATCH (n {id: $id}) RETURN n.id AS id, n.title AS title, n.type AS type LIMIT 1",
            vec![("id", lbug::Value::String(id.to_string()))],
        )?;
        Ok(Json::Object(rows.into_iter().next().unwrap_or_else(|| {
            serde_json::json!({"id": id, "title": Json::Null, "type": Json::Null})
                .as_object()
                .cloned()
                .expect("object literal")
        })))
    }

    /// Embed texts with the configured native model. No database writes.
    pub fn embed(&self, params: &Map<String, Json>) -> Result<Json> {
        let texts = match params.get("texts") {
            Some(Json::Array(items)) if !items.is_empty() => items
                .iter()
                .map(|v| {
                    v.as_str().map(str::to_string).ok_or_else(|| {
                        OkfError::new("BAD_VALUE", "texts must be a list of strings").op("embed")
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            _ => {
                return Err(
                    OkfError::new("BAD_VALUE", "texts must be a non-empty list of strings")
                        .op("embed")
                        .field("n", Json::from(0)),
                )
            }
        };
        let task = match opt_str(params, "task")?.as_deref() {
            None | Some("Query") => Task::Query,
            Some("Document") => Task::Document,
            Some(other) => {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    format!("task must be 'Query' or 'Document', got '{other}'"),
                )
                .op("embed"))
            }
        };
        let embedder = self.embedder.get(&self.settings)?;
        self.ensure_engine_pins(&embedder)?;
        let vectors = embedder.encode_many(&texts, task)?;
        let mut vectors: Vec<Vec<f32>> = vectors;
        let mut renormalised = false;
        if let Some(dim) = opt_i64(params, "dim")? {
            const LADDER: &[i64] = &[32, 64, 128, 256, 512, 768, 1024];
            if !LADDER.contains(&dim) || dim as usize > embedder.dim() {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    format!(
                        "dim must be a Matryoshka level <= {}, got {dim}",
                        embedder.dim()
                    ),
                )
                .op("embed"));
            }
            let dim = dim as usize;
            renormalised = dim < embedder.dim();
            for vector in &mut vectors {
                vector.truncate(dim);
                let norm: f32 = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
                if norm > 0.0 {
                    for value in vector.iter_mut() {
                        *value /= norm;
                    }
                }
            }
        }
        // Declared external engines publish their supported Matryoshka
        // ladder; never guess that a host can produce a shorter vector.
        if let Some(dim) = opt_i64(params, "dim")? {
            let dim = dim as usize;
            if !embedder.supports_dim(dim) {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    format!(
                        "dim {dim} is not on the declared ladder of {}",
                        embedder.family()
                    ),
                )
                .op("embed")
                .field("dim", Json::from(dim as i64))
                .field(
                    "ladder",
                    Json::Array(
                        embedder
                            .declared_ladder()
                            .into_iter()
                            .map(Json::from)
                            .collect(),
                    ),
                ));
            }
        }
        let dim = vectors.first().map_or(embedder.dim(), Vec::len);
        Ok(serde_json::json!({
            "vectors": vectors,
            "dim": dim,
            "model_id": embedder.model_id(),
            "task": task.as_str(),
            "renormalised": renormalised,
            "honours_dimensions": embedder.honours_dimensions(),
            "counter": embedder.counter(),
        }))
    }

    /// Hybrid concept/chunk search. The real query vector comes from the GPU
    /// embedder unless a scenario supplies `query_vector` explicitly.
    pub fn search(&self, raw: &Map<String, Json>) -> Result<Json> {
        let mut params = SearchParams::parse(raw)?;
        if let Some(vector) = &params.query_vector {
            let width = self
                .store
                .schema_embedding_dim()?
                .unwrap_or(self.settings.embedding_dim) as usize;
            if vector.len() != width {
                return Err(bad_value(
                    format!(
                        "query_vector must have {width} values, got {}",
                        vector.len()
                    ),
                    vec![("query_vector", Json::from(vector.len() as i64))],
                ));
            }
        }
        if params.hub_rerank || params.expand {
            // chunks:hub and chunks:expand do not honour filters, including
            // the configured default exclude_tags list.
            params.exclude_tags.clear();
        } else if !params.exclude_tags_set {
            params.exclude_tags = self.settings.exclude_tags.clone();
        }
        if let Some(id) = &params.near_id {
            if self.store.get_by_id(id)?.is_none() {
                return Err(unknown_concept("search", "near_id", id));
            }
        }
        // A keyword search has no vector, so it never touches the embedder.
        let query_vector = if params.retrieval == "keyword" {
            Vec::new()
        } else {
            self.query_vector(&params.query, params.query_vector.clone())?
        };
        match params.target.as_str() {
            "concepts" => self.search_concepts(&params, &query_vector),
            "chunks" => {
                let rows = if params.hub_rerank {
                    self.search_chunks_hub(&params, &query_vector, params.limit)?
                } else if params.expand {
                    self.search_with_context(&params, &query_vector, params.limit.min(20))?
                } else {
                    self.search_chunks(&params, &query_vector, params.limit)?
                };
                Ok(Json::Array(rows))
            }
            "images" => self.search_images(&params, &query_vector),
            _ => unreachable!("validated target"),
        }
    }

    /// Text-query search over the image-vector index. The oracle encodes the
    /// query with the paired text model; stored rows may be caption or vision
    /// route vectors, both in the same space.
    ///
    /// Only a row a concept owns through `INCLUDES_ASSET` can be a result: an
    /// unlinked one (a graph that leaked before a re-import dropped its rows)
    /// has no owner to name, so its `id` and `concept_id` would be null. It
    /// still takes an index slot, so the fetch asks for more until `limit`
    /// linked rows are found or the index runs out, and the linked rows are
    /// trimmed to `limit` in the order the index returned them.
    fn search_images(&self, params: &SearchParams, query_vector: &[f32]) -> Result<Json> {
        let limit = params.limit;
        let mut k = limit as i64;
        let (hits, owners) = loop {
            let hits = self.store.vector_hits_raw(
                "ImageAsset",
                "image_omni_idx",
                query_vector,
                k,
                None,
            )?;
            let owners = self.image_owners(&hits)?;
            // `full` only when the index had at least `k` rows to give: a short
            // page is the whole index, so asking again cannot find an owner.
            let full = hits.len() as i64 >= k;
            match search::deeper_k(k, owners.len(), limit, full) {
                Some(deeper) => k = deeper,
                None => break (hits, owners),
            }
        };
        let mut rows = Vec::new();
        for (node, distance) in hits {
            let asset_id = node.get("id").and_then(Json::as_str).unwrap_or("");
            let Some(owner) = owners.get(asset_id) else {
                continue;
            };
            rows.push(serde_json::json!({
                "id": Json::String(owner.clone()),
                "concept_id": Json::String(owner.clone()),
                "asset_id": asset_id,
                "file_name": node.get("file_name").cloned().unwrap_or(Json::Null),
                "alt_text": node.get("alt_text").cloned().unwrap_or(Json::Null),
                "embed_route": node.get("embed_route").cloned().unwrap_or(Json::Null),
                "distance": json_number(distance),
                "relevance_score": json_number(1.0 - distance),
            }));
            if rows.len() >= limit {
                break;
            }
        }
        Ok(Json::Array(rows))
    }

    /// The concept that owns each image hit: the smallest `Concept.id` the asset
    /// is linked to through `INCLUDES_ASSET`. A row nothing links has no entry.
    fn image_owners(&self, hits: &[(Json, f64)]) -> Result<BTreeMap<String, String>> {
        let asset_ids: Vec<String> = hits
            .iter()
            .filter_map(|(node, _)| node.get("id").and_then(Json::as_str).map(str::to_string))
            .collect();
        let mut owners: BTreeMap<String, String> = BTreeMap::new();
        if asset_ids.is_empty() {
            return Ok(owners);
        }
        let values = lbug::Value::List(
            lbug::LogicalType::String,
            asset_ids.into_iter().map(lbug::Value::String).collect(),
        );
        for row in self.store.query(
            "MATCH (c:Concept)-[:INCLUDES_ASSET]->(i:ImageAsset) \
             WHERE i.id IN $aids RETURN i.id AS aid, c.id AS cid",
            vec![("aids", values)],
        )? {
            let (Some(aid), Some(cid)) = (
                row.get("aid").and_then(Json::as_str),
                row.get("cid").and_then(Json::as_str),
            ) else {
                continue;
            };
            let current = owners.get(aid).map(String::as_str).unwrap_or("");
            if current.is_empty() || cid < current {
                owners.insert(aid.to_string(), cid.to_string());
            }
        }
        Ok(owners)
    }

    fn query_vector(&self, query: &str, explicit: Option<Vec<f32>>) -> Result<Vec<f32>> {
        if let Some(vector) = explicit {
            return Ok(vector);
        }
        #[cfg(any(feature = "embed", feature = "external"))]
        {
            let embedder = self.embedder.get(&self.settings)?;
            self.ensure_engine_pins(&embedder)?;
            embedder.encode(query, Task::Query)
        }
        #[cfg(not(any(feature = "embed", feature = "external")))]
        {
            let _ = query;
            Err(OkfError::new(
                "NO_ORT_RUNTIME",
                "this build has no embedder; pass query_vector explicitly",
            )
            .op("search"))
        }
    }

    fn search_concepts(&self, params: &SearchParams, query_vector: &[f32]) -> Result<Json> {
        if params.rank == "ppr" {
            let (nodes, edges) = self.store.link_graph(params.link_kinds.as_deref())?;
            let all = self.store.concepts_by_ids(&nodes)?;
            let ranked = search::ppr(
                &nodes,
                &edges,
                &search::seeds(&all, &params.query, 20),
                0.85,
                1e-12,
                200,
                None,
            );
            let ids: Vec<String> = ranked.iter().map(|(id, _)| id.clone()).collect();
            let scored: Vec<(String, f64)> = ranked;
            let mut rows = self.concept_rows(&ids, &scored, params)?;
            rows.truncate(params.limit);
            return Ok(Json::Array(rows));
        }
        let want = params.limit + params.offset;
        let filtered = params.filtered();
        let within = match &params.near_id {
            Some(id) => Some(self.store.near_ids(id, params.hops)?),
            None => None,
        };
        let (combined, full) = if let Some(within) = within {
            (
                self.rrf_within("Concept", "concept_fts", query_vector, params, &within)?,
                false,
            )
        } else {
            let k = search::fetch_k(want.max(search::PAGE_WINDOW), filtered);
            let (vec, fts) = self.signal_hits(
                "Concept",
                "concept_embedding",
                "concept_fts",
                query_vector,
                params,
                k,
            )?;
            let combined = search::rrf_fuse(&vec, &fts);
            let full = vec.len() as i64 >= k || fts.len() as i64 >= k;
            (combined, full)
        };
        let mut rows = self.concept_rows(
            &combined
                .iter()
                .map(|(id, _)| id.clone())
                .collect::<Vec<_>>(),
            &combined,
            params,
        )?;
        if filtered {
            if let Some(deeper) = search::deeper_k(
                search::fetch_k(want.max(search::PAGE_WINDOW), filtered),
                rows.len(),
                want.max(search::PAGE_WINDOW),
                full,
            ) {
                let (vec, fts) = self.signal_hits(
                    "Concept",
                    "concept_embedding",
                    "concept_fts",
                    query_vector,
                    params,
                    deeper,
                )?;
                let combined = search::rrf_fuse(&vec, &fts);
                rows = self.concept_rows(
                    &combined
                        .iter()
                        .map(|(id, _)| id.clone())
                        .collect::<Vec<_>>(),
                    &combined,
                    params,
                )?;
            }
        }

        if params.rank == "hub" && !rows.is_empty() {
            let (_, edges) = self.store.link_graph(params.link_kinds.as_deref())?;
            let ids: Vec<String> = rows
                .iter()
                .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
                .collect();
            let hubs = search::hub_scores(&ids, &edges);
            let max_hub = hubs.values().copied().max().unwrap_or(0);
            for row in &mut rows {
                let Some(id) = row.get("id").and_then(Json::as_str).map(str::to_string) else {
                    continue;
                };
                let hub = hubs.get(&id).copied().unwrap_or(0);
                let norm = if max_hub > 0 {
                    hub as f64 / max_hub as f64
                } else {
                    0.0
                };
                let base = row
                    .get("relevance_score")
                    .and_then(Json::as_f64)
                    .unwrap_or(0.0);
                let score = (1.0 - params.hub_weight) * base + params.hub_weight * norm;
                let obj = row.as_object_mut().expect("row object");
                obj.insert("hub_score".into(), Json::from(norm));
                obj.insert("relevance_score".into(), json_number(score));
            }
            rows.sort_by(|a, b| {
                let sa = a
                    .get("relevance_score")
                    .and_then(Json::as_f64)
                    .unwrap_or(0.0);
                let sb = b
                    .get("relevance_score")
                    .and_then(Json::as_f64)
                    .unwrap_or(0.0);
                sb.total_cmp(&sa).then_with(|| {
                    a.get("id")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .cmp(b.get("id").and_then(Json::as_str).unwrap_or(""))
                })
            });
        }
        if params.recency.is_some() {
            self.recency_blend(&mut rows, params)?;
        }
        if params.rank == "cross" {
            self.cross_rerank(&mut rows, &params.query)?;
        }
        let start = params.offset.min(rows.len());
        let end = (start + params.limit).min(rows.len());
        let mut page = rows[start..end].to_vec();
        if params.include_chunks {
            for row in &mut page {
                let Some(id) = row.get("id").and_then(Json::as_str).map(str::to_string) else {
                    continue;
                };
                let mut child = params.clone();
                child.parent_id = Some(id.clone());
                child.limit = 3;
                child.offset = 0;
                let chunks = self.search_chunks(&child, query_vector, 3)?;
                row.as_object_mut()
                    .expect("row object")
                    .insert("matched_chunks".into(), Json::Array(chunks));
            }
        }
        Ok(Json::Array(page))
    }

    fn concept_rows(
        &self,
        ids: &[String],
        scores: &[(String, f64)],
        params: &SearchParams,
    ) -> Result<Vec<Json>> {
        let rows = self
            .store
            .concept_meta_by_ids(ids, !params.where_map.is_empty())?;
        let score_by_id: BTreeMap<&str, f64> = scores
            .iter()
            .map(|(id, score)| (id.as_str(), *score))
            .collect();
        let descendants = match &params.parent_id {
            Some(id) => Some(
                self.store
                    .descendant_concepts(id, 3)?
                    .into_iter()
                    .collect::<BTreeSet<_>>(),
            ),
            None => None,
        };
        let within = match &params.near_id {
            Some(id) => Some(
                self.store
                    .near_ids(id, params.hops)?
                    .into_iter()
                    .collect::<BTreeSet<_>>(),
            ),
            None => None,
        };
        let mut by_id: BTreeMap<String, Json> = BTreeMap::new();
        for row in rows {
            let Some(id) = row.get("id").and_then(Json::as_str).map(str::to_string) else {
                continue;
            };
            if id.ends_with("index") || id.ends_with("log") {
                continue;
            }
            if params.concept_type.is_some()
                && row.get("type").and_then(Json::as_str) != params.concept_type.as_deref()
            {
                continue;
            }
            let tags = json_strings(row.get("tags"));
            if !params.tags.is_empty() && !params.tags.iter().any(|tag| tags.contains(tag)) {
                continue;
            }
            if !params.exclude_tags.is_empty()
                && params.exclude_tags.iter().any(|tag| tags.contains(tag))
            {
                continue;
            }
            if let Some(set) = &descendants {
                if !set.contains(&id) {
                    continue;
                }
            }
            if let Some(set) = &within {
                if !set.contains(&id) {
                    continue;
                }
            }
            let effective = row.get("effective_at").and_then(Json::as_str).unwrap_or("");
            if let Some(since) = &params.since {
                if effective < since.as_str() {
                    continue;
                }
            }
            if let Some(until) = &params.until {
                if effective >= until.as_str() {
                    continue;
                }
            }
            if !params.where_map.is_empty() {
                let extra = row.get("extra").and_then(Json::as_object);
                let mut matches = true;
                for (key, expected) in &params.where_map {
                    let actual = extra
                        .and_then(|map| map.get(key))
                        .map(|value| match value {
                            Json::String(s) => s.clone(),
                            other => from_json(other).to_python_json(false),
                        })
                        .unwrap_or_default();
                    if actual != *expected {
                        matches = false;
                        break;
                    }
                }
                if !matches {
                    continue;
                }
            }
            let Some(score) = score_by_id.get(id.as_str()) else {
                continue;
            };
            let description = row.get("description").and_then(Json::as_str).unwrap_or("");
            let description = if description.chars().count() > 200 {
                format!("{}...", description.chars().take(200).collect::<String>())
            } else {
                description.to_string()
            };
            by_id.insert(
                id.clone(),
                serde_json::json!({
                    "id": id,
                    "title": row.get("title").cloned().unwrap_or(Json::Null),
                    "type": row.get("type").cloned().unwrap_or(Json::Null),
                    "description": description,
                    "tags": tags,
                    "relevance_score": json_number(*score),
                }),
            );
        }
        // RRF order from `ids`, not the DB's natural order.
        Ok(ids.iter().filter_map(|id| by_id.get(id).cloned()).collect())
    }

    fn search_chunks(
        &self,
        params: &SearchParams,
        query_vector: &[f32],
        limit: usize,
    ) -> Result<Vec<Json>> {
        let offset = params.offset;
        let want = [
            limit + offset,
            search::PAGE_WINDOW,
            if params.rerank {
                self.settings.rerank_top_n.max(0) as usize
            } else {
                0
            },
            if params.dedupe {
                2 * (limit + offset)
            } else {
                0
            },
        ]
        .into_iter()
        .max()
        .unwrap_or(search::PAGE_WINDOW);
        let within = params
            .near_id
            .as_ref()
            .map(|id| self.store.near_ids(id, params.hops))
            .transpose()?;
        let filtered = params.filtered();
        let mut rows = if let Some(within) = within.as_deref() {
            let combined = self.rrf_within("Chunk", "chunk_fts", query_vector, params, within)?;
            self.chunk_rows(&combined, params, want)?
        } else {
            let k = search::fetch_k(want, filtered);
            let (vec, fts) = self.signal_hits(
                "Chunk",
                "chunk_embedding",
                "chunk_fts",
                query_vector,
                params,
                k,
            )?;
            let combined = search::rrf_fuse(&vec, &fts);
            let mut rows = self.chunk_rows(&combined, params, want)?;
            if filtered {
                if let Some(deeper) = search::deeper_k(
                    k,
                    rows.len(),
                    want,
                    vec.len() as i64 >= k || fts.len() as i64 >= k,
                ) {
                    let (vec, fts) = self.signal_hits(
                        "Chunk",
                        "chunk_embedding",
                        "chunk_fts",
                        query_vector,
                        params,
                        deeper,
                    )?;
                    rows = self.chunk_rows(&search::rrf_fuse(&vec, &fts), params, want)?;
                }
            }
            rows
        };
        if params.recency.is_some() {
            self.recency_blend(&mut rows, params)?;
        }
        if params.rerank {
            self.cross_rerank(&mut rows, &params.query)?;
        }
        if params.dedupe {
            self.collapse_duplicates(&mut rows)?;
        }
        Ok(rows.into_iter().skip(offset).take(limit).collect())
    }

    fn search_chunks_hub(
        &self,
        params: &SearchParams,
        query_vector: &[f32],
        limit: usize,
    ) -> Result<Vec<Json>> {
        let pool = [
            limit * 2,
            self.settings.rerank_top_n.max(0) as usize,
            if params.dedupe { limit * 4 } else { 0 },
        ]
        .into_iter()
        .max()
        .unwrap_or(limit * 2);
        let mut child = params.clone();
        child.offset = 0;
        child.rerank = false;
        child.dedupe = false;
        child.hub_rerank = false;
        let mut rows = self.search_chunks(&child, query_vector, pool)?;
        let parents: Vec<String> = rows
            .iter()
            .filter_map(|row| {
                row.get("parent_doc_id")
                    .and_then(Json::as_str)
                    .map(str::to_string)
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let (_, edges) = self.store.link_graph(None)?;
        let hubs = search::hub_scores(&parents, &edges);
        let max_hub = hubs.values().copied().max().unwrap_or(0).max(1) as f64;
        for row in &mut rows {
            let parent_id = row
                .get("parent_doc_id")
                .and_then(Json::as_str)
                .unwrap_or("");
            let hub = hubs.get(parent_id).copied().unwrap_or(0) as f64 / max_hub;
            let base = row.get("rrf_score").and_then(Json::as_f64).unwrap_or(0.0);
            let score = (1.0 - params.hub_weight) * base + params.hub_weight * hub;
            let obj = row.as_object_mut().expect("row object");
            obj.insert("hub_score".into(), json_number(hub));
            obj.insert("final_score".into(), json_number(score));
        }
        rows.sort_by(|a, b| {
            let sa = a.get("final_score").and_then(Json::as_f64).unwrap_or(0.0);
            let sb = b.get("final_score").and_then(Json::as_f64).unwrap_or(0.0);
            sb.total_cmp(&sa)
        });
        if params.rerank {
            self.cross_rerank(&mut rows, &params.query)?;
        }
        if params.dedupe {
            self.collapse_duplicates(&mut rows)?;
        }
        rows.truncate(limit);
        Ok(rows)
    }

    /// Python `search_with_context`: plain chunk search plus graph context
    /// around each chunk's owning concept.
    fn search_with_context(
        &self,
        params: &SearchParams,
        query_vector: &[f32],
        limit: usize,
    ) -> Result<Vec<Json>> {
        let chunks = self.search_chunks(params, query_vector, limit * 2)?;
        let mut enriched = Vec::new();
        for chunk in chunks.into_iter().take(limit) {
            let parent_id = chunk
                .get("parent_doc_id")
                .and_then(Json::as_str)
                .unwrap_or("")
                .to_string();
            let incoming = self.store.traverse(
                &parent_id,
                "LINKS_TO",
                "INCOMING",
                params.context_hops,
                None,
                None,
            )?;
            let outgoing = self.store.traverse(
                &parent_id,
                "LINKS_TO",
                "OUTGOING",
                params.context_hops,
                None,
                None,
            )?;
            let (ancestry, siblings) = self.store.context(&parent_id, 10)?;
            let document = Json::String(self.concept_model_str(&parent_id)?);
            enriched.push(serde_json::json!({
                "id": parent_id,
                "concept_id": parent_id,
                "chunk": chunk,
                "document": document,
                "incoming_links": truncate(incoming, 5),
                "outgoing_links": truncate(outgoing, 5),
                "ancestry": ancestry,
                "siblings": truncate(siblings, 5),
            }));
        }
        Ok(enriched)
    }

    fn chunk_rows(
        &self,
        combined: &[(String, f64)],
        params: &SearchParams,
        limit: usize,
    ) -> Result<Vec<Json>> {
        let ids: Vec<String> = combined.iter().map(|(id, _)| id.clone()).collect();
        let rows = self.store.chunks_by_ids(&ids)?;
        let by_id: BTreeMap<String, Json> = rows
            .into_iter()
            .filter_map(|row| {
                let id = row.get("id")?.as_str()?.to_string();
                Some((id, row))
            })
            .collect();
        let parents: Vec<String> = by_id
            .values()
            .filter_map(|row| {
                row.get("parent_doc_id")
                    .and_then(Json::as_str)
                    .map(str::to_string)
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let parent_by_id: BTreeMap<String, Json> = self
            .store
            .concepts_by_ids(&parents)?
            .into_iter()
            .filter_map(|row| {
                let id = row.get("id")?.as_str()?.to_string();
                Some((id, row))
            })
            .collect();
        let within = params
            .near_id
            .as_ref()
            .map(|id| {
                self.store
                    .near_ids(id, params.hops)
                    .map(|ids| ids.into_iter().collect::<BTreeSet<_>>())
            })
            .transpose()?;
        let mut out = Vec::new();
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for (chunk_id, score) in combined {
            let Some(row) = by_id.get(chunk_id) else {
                continue;
            };
            let parent_id = row
                .get("parent_doc_id")
                .and_then(Json::as_str)
                .unwrap_or("");
            let parent = parent_by_id.get(parent_id);
            if let Some(wanted) = &params.parent_id {
                if parent_id != wanted {
                    continue;
                }
            }
            if let Some(concept_type) = &params.concept_type {
                if parent.and_then(|p| p.get("type").and_then(Json::as_str))
                    != Some(concept_type.as_str())
                {
                    continue;
                }
            }
            let parent_tags = parent
                .map(|p| json_strings(p.get("tags")))
                .unwrap_or_default();
            if !params.tags.is_empty() && !params.tags.iter().any(|tag| parent_tags.contains(tag)) {
                continue;
            }
            if !params.exclude_tags.is_empty()
                && params
                    .exclude_tags
                    .iter()
                    .any(|tag| parent_tags.contains(tag))
            {
                continue;
            }
            if let Some(set) = &within {
                if !set.contains(parent_id) {
                    continue;
                }
            }
            if let Some(parent) = parent {
                let effective = parent
                    .get("effective_at")
                    .and_then(Json::as_str)
                    .unwrap_or("");
                if params
                    .since
                    .as_ref()
                    .is_some_and(|since| effective < since.as_str())
                    || params
                        .until
                        .as_ref()
                        .is_some_and(|until| effective >= until.as_str())
                {
                    continue;
                }
                if !params.where_map.is_empty() {
                    let extra = parent.get("extra").and_then(Json::as_object);
                    if !params.where_map.iter().all(|(key, expected)| {
                        extra
                            .and_then(|map| map.get(key))
                            .map(|value| match value {
                                Json::String(s) => s.clone(),
                                other => from_json(other).to_python_json(false),
                            })
                            .unwrap_or_default()
                            == *expected
                    }) {
                        continue;
                    }
                }
            } else if !params.where_map.is_empty()
                || params.since.is_some()
                || params.until.is_some()
            {
                continue;
            }
            let count = counts.entry(parent_id.to_string()).or_default();
            *count += 1;
            if *count > params.max_chunks_per_doc {
                continue;
            }
            let text = row.get("chunk_text").and_then(Json::as_str).unwrap_or("");
            let text = if text.chars().count() > 500 {
                format!("{}...", text.chars().take(500).collect::<String>())
            } else {
                text.to_string()
            };
            out.push(serde_json::json!({
                "id": parent_id,
                "concept_id": parent_id,
                "chunk_id": chunk_id,
                "chunk_text": text,
                "block_type": row.get("block_type").cloned().unwrap_or(Json::Null),
                "chunk_index": row.get("chunk_index").cloned().unwrap_or(Json::Null),
                "parent_doc_id": parent_id,
                "rrf_score": json_number(*score),
                "parent_title": parent.and_then(|p| p.get("title")).cloned().unwrap_or(Json::Null),
                "parent_type": parent.and_then(|p| p.get("type")).cloned().unwrap_or(Json::Null),
                "parent_tags": Json::Array(parent_tags.into_iter().map(Json::String).collect()),
            }));
            if out.len() >= limit {
                break;
            }
        }
        Ok(out)
    }

    fn collapse_duplicates(&self, rows: &mut Vec<Json>) -> Result<()> {
        let ids: Vec<String> = rows
            .iter()
            .filter_map(|row| {
                row.get("chunk_id")
                    .and_then(Json::as_str)
                    .map(str::to_string)
            })
            .collect();
        if ids.len() < 2 {
            return Ok(());
        }
        let sql =
            "MATCH (n:`Chunk`) WHERE n.id IN $ids RETURN n.id AS id, n.embedding AS embedding";
        let embeddings: BTreeMap<String, Vec<f32>> = self
            .store
            .query(
                sql,
                vec![(
                    "ids",
                    lbug::Value::List(
                        lbug::LogicalType::String,
                        ids.iter().cloned().map(lbug::Value::String).collect(),
                    ),
                )],
            )?
            .into_iter()
            .filter_map(|row| {
                let id = row.get("id")?.as_str()?.to_string();
                Some((id, json_floats(row.get("embedding"))))
            })
            .collect();
        let mut kept: Vec<(String, Vec<f32>)> = Vec::new();
        let mut out = Vec::with_capacity(rows.len());
        for row in rows.drain(..) {
            let Some(chunk_id) = row
                .get("chunk_id")
                .and_then(Json::as_str)
                .map(str::to_string)
            else {
                out.push(row);
                continue;
            };
            let embedding = embeddings.get(&chunk_id).cloned().unwrap_or_default();
            let twin = if embedding.is_empty() {
                None
            } else {
                kept.iter()
                    .find(|(_, other)| search::cosine(&embedding, other) >= DEDUPE_COSINE)
                    .map(|(id, _)| id.clone())
            };
            if let Some(twin) = twin {
                for kept_row in &mut out {
                    if kept_row.get("chunk_id").and_then(Json::as_str) == Some(twin.as_str()) {
                        let entry = kept_row
                            .as_object_mut()
                            .expect("row object")
                            .entry("collapsed".to_string())
                            .or_insert_with(|| Json::Array(Vec::new()));
                        if let Some(items) = entry.as_array_mut() {
                            items.push(Json::String(chunk_id));
                        }
                        break;
                    }
                }
            } else {
                kept.push((chunk_id, embedding));
                out.push(row);
            }
        }
        *rows = out;
        Ok(())
    }

    /// Ranked `(vector, full-text)` candidates for the signals `retrieval`
    /// asks for; the other list is empty, so fusion ranks on one signal.
    fn signal_hits(
        &self,
        table: &str,
        vector_index: &str,
        fts_index: &str,
        query_vector: &[f32],
        params: &SearchParams,
        k: i64,
    ) -> Result<(Vec<crate::store::RankedHit>, Vec<crate::store::RankedHit>)> {
        let store = &self.store;
        Ok(match params.retrieval.as_str() {
            "vector" => (
                store.vector_hits(table, vector_index, query_vector, k, params.efs)?,
                Vec::new(),
            ),
            "keyword" => (
                Vec::new(),
                store.fts_hits(table, fts_index, &params.query, k)?,
            ),
            _ => store.hybrid_hits(
                table,
                vector_index,
                fts_index,
                query_vector,
                &params.query,
                k,
                params.efs,
            )?,
        })
    }

    fn rrf_within(
        &self,
        table: &str,
        fts_index: &str,
        query_vector: &[f32],
        params: &SearchParams,
        within: &[String],
    ) -> Result<Vec<(String, f64)>> {
        // Score the small neighbourhood exactly instead of post-filtering the
        // global index window.
        let ids_param = (
            "ids",
            lbug::Value::List(
                lbug::LogicalType::String,
                within.iter().cloned().map(lbug::Value::String).collect(),
            ),
        );
        let sql = if table == "Chunk" {
            "MATCH (n:`Chunk`) WHERE n.parent_doc_id IN $ids AND n.embedding IS NOT NULL \
             RETURN n.id AS id, n.embedding AS embedding"
        } else {
            "MATCH (n:`Concept`) WHERE n.id IN $ids AND n.embedding IS NOT NULL \
             RETURN n.id AS id, n.embedding AS embedding"
        };
        let mut vec_scores = Vec::new();
        let stored_rows = if params.retrieval == "keyword" {
            Vec::new()
        } else {
            self.store.query(sql, vec![ids_param.clone()])?
        };
        for row in stored_rows {
            let Some(id) = row.get("id").and_then(Json::as_str).map(str::to_string) else {
                continue;
            };
            let stored = json_floats(row.get("embedding"));
            let score = search::cosine(query_vector, &stored);
            vec_scores.push((id, score));
        }
        let mut members: BTreeSet<String> = vec_scores.iter().map(|(id, _)| id.clone()).collect();
        if table == "Chunk" {
            let sql = "MATCH (n:`Chunk`) WHERE n.parent_doc_id IN $ids RETURN n.id AS id";
            for row in self.store.query(sql, vec![ids_param])? {
                if let Some(id) = row.get("id").and_then(Json::as_str) {
                    members.insert(id.to_string());
                }
            }
        } else {
            members.extend(within.iter().cloned());
        }
        if params.retrieval == "vector" {
            return Ok(search::rrf_fuse(&vec_scores, &[]));
        }
        let fts = self
            .store
            .fts_hits(table, fts_index, &params.query, search::FETCH_CAP)?;
        let fts: Vec<(String, f64)> = fts
            .into_iter()
            .filter(|(id, _)| members.contains(id))
            .collect();
        Ok(search::rrf_fuse(&vec_scores, &fts))
    }

    #[cfg(any(feature = "embed", feature = "external"))]
    fn cross_rerank(&self, rows: &mut [Json], query: &str) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let top_n = self.settings.rerank_top_n.max(1) as usize;
        let head_len = rows.len().min(top_n);
        let (head, _) = rows.split_at_mut(head_len);
        let chunk_ids: Vec<String> = head
            .iter()
            .filter_map(|row| {
                row.get("chunk_id")
                    .and_then(Json::as_str)
                    .map(str::to_string)
            })
            .collect();
        let concept_ids: Vec<String> = head
            .iter()
            .filter(|row| row.get("chunk_id").is_none())
            .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
            .collect();
        let chunks = self.store.chunks_by_ids(&chunk_ids)?;
        let chunk_text: BTreeMap<String, String> = chunks
            .into_iter()
            .filter_map(|row| {
                let id = row.get("id")?.as_str()?.to_string();
                let text = row.get("chunk_text")?.as_str().unwrap_or("").to_string();
                Some((id, text))
            })
            .collect();
        let concepts = self.store.concepts_by_ids(&concept_ids)?;
        let concept_text: BTreeMap<String, String> = concepts
            .into_iter()
            .filter_map(|row| {
                let id = row.get("id")?.as_str()?.to_string();
                let text = row
                    .get("body")
                    .and_then(Json::as_str)
                    .filter(|s| !s.is_empty())
                    .or_else(|| row.get("description").and_then(Json::as_str))
                    .unwrap_or("")
                    .to_string();
                Some((id, text))
            })
            .collect();
        let mut docs = Vec::with_capacity(head.len());
        for row in &*head {
            let (title, text) = if let Some(chunk_id) = row.get("chunk_id").and_then(Json::as_str) {
                (
                    row.get("parent_title").and_then(Json::as_str),
                    chunk_text
                        .get(chunk_id)
                        .map(String::as_str)
                        .unwrap_or(row.get("chunk_text").and_then(Json::as_str).unwrap_or("")),
                )
            } else {
                let id = row.get("id").and_then(Json::as_str).unwrap_or("");
                (
                    row.get("title").and_then(Json::as_str),
                    concept_text
                        .get(id)
                        .map(String::as_str)
                        .unwrap_or(row.get("description").and_then(Json::as_str).unwrap_or("")),
                )
            };
            docs.push(if let Some(title) = title {
                format!("{title}: {text}")
            } else {
                text.to_string()
            });
        }
        let scores = self.reranker.score(&self.settings, query, &docs)?;
        for (row, score) in head.iter_mut().zip(scores) {
            row.as_object_mut()
                .expect("row object")
                .insert("cross_score".into(), json_number(score));
        }
        head.sort_by(|a, b| {
            let sa = a.get("cross_score").and_then(Json::as_f64).unwrap_or(0.0);
            let sb = b.get("cross_score").and_then(Json::as_f64).unwrap_or(0.0);
            sb.total_cmp(&sa)
                .then_with(|| {
                    a.get("id")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .cmp(b.get("id").and_then(Json::as_str).unwrap_or(""))
                })
                .then_with(|| {
                    a.get("chunk_id")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .cmp(b.get("chunk_id").and_then(Json::as_str).unwrap_or(""))
                })
        });
        Ok(())
    }

    #[cfg(not(any(feature = "embed", feature = "external")))]
    fn cross_rerank(&self, _rows: &mut [Json], _query: &str) -> Result<()> {
        Err(
            OkfError::new("BAD_VALUE", "rerank requires a build with --features embed")
                .op("search"),
        )
    }

    fn recency_blend(&self, rows: &mut [Json], params: &SearchParams) -> Result<()> {
        let Some(half_life) = params.recency else {
            return Ok(());
        };
        if rows.is_empty() {
            return Ok(());
        }
        let ids: Vec<String> = rows
            .iter()
            .filter_map(|row| row.get("id").and_then(Json::as_str).map(str::to_string))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let effective = self.store.concepts_by_ids(&ids)?;
        let by_id: BTreeMap<String, String> = effective
            .into_iter()
            .filter_map(|row| {
                let id = row.get("id")?.as_str()?.to_string();
                let value = row.get("effective_at")?.as_str()?.to_string();
                Some((id, value))
            })
            .collect();
        let now = crate::model::utc_now_string();
        let top = rows
            .iter()
            .filter_map(|row| row.get("relevance_score").and_then(Json::as_f64))
            .fold(0.0_f64, f64::max);
        for row in rows.iter_mut() {
            let id = row.get("id").and_then(Json::as_str).unwrap_or("");
            let decay =
                crate::model::recency_decay(by_id.get(id).map(String::as_str), &now, half_life);
            let base = row
                .get("relevance_score")
                .and_then(Json::as_f64)
                .unwrap_or(0.0);
            let rel = if top > 0.0 { base / top } else { 0.0 };
            let score = (1.0 - params.recency_weight) * rel + params.recency_weight * decay;
            let obj = row.as_object_mut().expect("row object");
            obj.insert("recency_score".into(), json_number(decay));
            obj.insert("relevance_score".into(), json_number(score));
        }
        rows.sort_by(|a, b| {
            let sa = a
                .get("relevance_score")
                .and_then(Json::as_f64)
                .unwrap_or(0.0);
            let sb = b
                .get("relevance_score")
                .and_then(Json::as_f64)
                .unwrap_or(0.0);
            sb.total_cmp(&sa).then_with(|| {
                a.get("id")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .cmp(b.get("id").and_then(Json::as_str).unwrap_or(""))
                    .then_with(|| {
                        a.get("chunk_id")
                            .and_then(Json::as_str)
                            .unwrap_or("")
                            .cmp(b.get("chunk_id").and_then(Json::as_str).unwrap_or(""))
                    })
            })
        });
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct SearchParams {
    query: String,
    target: String,
    limit: usize,
    concept_type: Option<String>,
    tags: Vec<String>,
    parent_id: Option<String>,
    include_chunks: bool,
    max_chunks_per_doc: usize,
    #[allow(dead_code)]
    expand: bool,
    #[allow(dead_code)]
    context_hops: i64,
    hub_rerank: bool,
    hub_weight: f64,
    rank: String,
    retrieval: String,
    where_map: BTreeMap<String, String>,
    since: Option<String>,
    until: Option<String>,
    exclude_tags: Vec<String>,
    exclude_tags_set: bool,
    link_kinds: Option<Vec<String>>,
    near_id: Option<String>,
    hops: i64,
    offset: usize,
    recency: Option<f64>,
    recency_weight: f64,
    efs: Option<i64>,
    dedupe: bool,
    rerank: bool,
    query_vector: Option<Vec<f32>>,
}

impl SearchParams {
    fn parse(params: &Map<String, Json>) -> Result<Self> {
        let query = str_param(params, "query")?.to_string();
        let target = opt_str(params, "target")?.unwrap_or_else(|| "concepts".into());
        if !["concepts", "chunks", "images"].contains(&target.as_str()) {
            return Err(OkfError::new(
                "BAD_VALUE",
                format!("target must be one of 'concepts', 'chunks', 'images', got '{target}'"),
            )
            .op("search")
            .field("target", Json::String(target)));
        }
        let rank = opt_str(params, "rank")?.unwrap_or_else(|| "none".into());
        if !["none", "hub", "ppr", "cross"].contains(&rank.as_str()) {
            return Err(bad_value(
                format!("rank must be one of 'none', 'hub', 'ppr', 'cross', got '{rank}'"),
                vec![("rank", Json::String(rank))],
            ));
        }
        let retrieval = opt_str(params, "retrieval")?.unwrap_or_else(|| "hybrid".into());
        if !["hybrid", "vector", "keyword"].contains(&retrieval.as_str()) {
            return Err(bad_value(
                format!(
                    "retrieval must be one of 'hybrid', 'vector', 'keyword', got '{retrieval}'"
                ),
                vec![("retrieval", Json::String(retrieval))],
            ));
        }
        if retrieval == "keyword" {
            let refused = if target == "images" {
                Some("images have no full-text index: drop retrieval, or use retrieval='vector'")
            } else if params.get("query_vector").is_some_and(|v| !v.is_null()) {
                Some("retrieval='keyword' uses no vector: drop query_vector, or use retrieval='vector' or 'hybrid'")
            } else if params.get("efs").is_some_and(|v| !v.is_null()) {
                Some("efs tunes the vector index, which retrieval='keyword' does not use: drop efs")
            } else {
                None
            };
            if let Some(message) = refused {
                return Err(bad_value(
                    message,
                    vec![("retrieval", Json::String(retrieval))],
                ));
            }
        }
        let limit = required_int(params, "limit", 10, |v| v < 1, "limit must be >= 1, got")?;
        let offset = required_int(params, "offset", 0, |v| v < 0, "offset must be >= 0, got")?;
        let hops = required_int(
            params,
            "hops",
            2,
            |v| !(1..=3).contains(&v),
            "hops must be 1..3, got",
        )?;
        let near_id = opt_str(params, "near_id")?;
        if hops != 2 && near_id.is_none() {
            return Err(bad_value(
                "hops needs near_id",
                vec![("hops", Json::from(hops))],
            ));
        }
        let recency_raw = params.get("recency").cloned().unwrap_or(Json::Null);
        let recency = match &recency_raw {
            Json::Null => None,
            Json::Bool(_) | Json::String(_) | Json::Array(_) | Json::Object(_) => {
                return Err(bad_value(
                    format!(
                        "recency must be a half-life in days > 0, got {}",
                        py_repr(&recency_raw)
                    ),
                    vec![("recency", recency_raw.clone())],
                ));
            }
            value => {
                let number = value.as_f64().unwrap_or(0.0);
                if number <= 0.0 {
                    return Err(bad_value(
                        format!(
                            "recency must be a half-life in days > 0, got {}",
                            py_repr(value)
                        ),
                        vec![("recency", value.clone())],
                    ));
                }
                Some(number)
            }
        };
        let recency_weight_raw = params
            .get("recency_weight")
            .cloned()
            .unwrap_or_else(|| Json::from(0.3));
        let recency_weight = match recency_weight_raw.as_f64() {
            Some(value) => value,
            None => {
                return Err(bad_value(
                    format!(
                        "recency_weight must be 0..1, got {}",
                        py_repr(&recency_weight_raw)
                    ),
                    vec![("recency_weight", recency_weight_raw.clone())],
                ))
            }
        };
        if !(0.0..=1.0).contains(&recency_weight) {
            return Err(bad_value(
                format!(
                    "recency_weight must be 0..1, got {}",
                    py_repr(&recency_weight_raw)
                ),
                vec![("recency_weight", recency_weight_raw.clone())],
            ));
        }
        if recency_weight != 0.3 && recency.is_none() {
            return Err(bad_value(
                "recency_weight needs recency",
                vec![("recency_weight", recency_weight_raw.clone())],
            ));
        }
        let efs_raw = params.get("efs").cloned().unwrap_or(Json::Null);
        let efs = match &efs_raw {
            Json::Null => None,
            value => match value.as_i64() {
                Some(number) if (16..=1000).contains(&number) => Some(number),
                _ => {
                    return Err(bad_value(
                        format!("efs must be an integer 16..1000, got {}", py_repr(value)),
                        vec![("efs", value.clone())],
                    ));
                }
            },
        };
        if efs.is_some() && near_id.is_some() {
            return Err(bad_value(
                "efs has no effect with near_id: the neighbourhood is scored exactly, without the vector index",
                vec![
                    ("efs", efs_raw.clone()),
                    ("near_id", Json::String(near_id.clone().unwrap_or_default())),
                ],
            ));
        }
        let dedupe = required_bool(params, "dedupe")?;
        let rerank = required_bool(params, "rerank")?;
        if rerank && target == "concepts" {
            return Err(bad_value(
                "rerank is for target='chunks'; concepts use rank='cross'",
                vec![
                    ("rerank", Json::Bool(true)),
                    ("target", Json::String(target)),
                ],
            ));
        }
        if (rerank || rank == "cross") && recency.is_some() {
            return Err(bad_value(
                "recency does not combine with the cross-encoder rerank (rerank / rank='cross'); use one or the other",
                vec![
                    ("recency", recency_raw.clone()),
                    ("rerank", Json::Bool(rerank)),
                    ("rank", Json::String(rank)),
                ],
            ));
        }
        if let Some(value) = params.get("where") {
            if !matches!(value, Json::Null | Json::Object(_)) {
                return Err(bad_value(
                    "where must be a mapping of extra key -> value",
                    vec![("where", value.clone())],
                ));
            }
        }
        let hub_rerank = required_bool(params, "hub_rerank")?;
        let expand = required_bool(params, "expand")?;
        if target == "chunks" && rank != "none" {
            return Err(bad_value(
                "rank is concepts-only; target='chunks' uses hub_rerank/expand/rerank",
                vec![
                    ("rank", Json::String(rank)),
                    ("target", Json::String(target)),
                ],
            ));
        }
        let path = if target == "chunks" {
            if hub_rerank {
                "chunks:hub".to_string()
            } else if expand {
                "chunks:expand".to_string()
            } else {
                "chunks:plain".to_string()
            }
        } else if target == "images" {
            "images".to_string()
        } else {
            format!("concepts:{rank}")
        };
        let mut ignored = Vec::new();
        for name in PASSED_ORDER {
            if !passed(params, name) {
                continue;
            }
            let honoured = match path.as_str() {
                "chunks:hub" => HUB_PARAMS.contains(name),
                "chunks:expand" => EXPAND_PARAMS.contains(name),
                "chunks:plain" => {
                    FILTER_PARAMS.contains(name)
                        || PAGED_PARAMS.contains(name)
                        || ["max_chunks_per_doc", "retrieval", "rerank", "efs", "dedupe"]
                            .contains(name)
                }
                // Image search is vector-only already.
                "images" => *name == "retrieval",
                "concepts:ppr" => {
                    FILTER_PARAMS.contains(name)
                        || PAGED_PARAMS.contains(name)
                        || ["rank", "link_kinds"].contains(name)
                }
                "concepts:hub" => {
                    FILTER_PARAMS.contains(name)
                        || PAGED_PARAMS.contains(name)
                        || [
                            "include_chunks",
                            "rank",
                            "retrieval",
                            "hub_weight",
                            "link_kinds",
                            "efs",
                        ]
                        .contains(name)
                }
                "concepts:cross" => {
                    FILTER_PARAMS.contains(name)
                        || PAGED_PARAMS.contains(name)
                        || ["include_chunks", "rank", "retrieval", "efs"].contains(name)
                }
                _ => {
                    FILTER_PARAMS.contains(name)
                        || PAGED_PARAMS.contains(name)
                        || ["include_chunks", "rank", "retrieval", "efs"].contains(name)
                }
            };
            if !honoured {
                ignored.push((*name).to_string());
            }
        }
        if !ignored.is_empty() {
            let suffix = path.split_once(':').map_or("default", |(_, rest)| rest);
            let message = format!(
                "target='{target}' ({suffix} path) ignores: {}",
                ignored.join(", ")
            );
            let mut err = bad_value(
                message,
                vec![
                    ("target", Json::String(target)),
                    ("path", Json::String(path.clone())),
                    (
                        "ignored",
                        Json::Array(ignored.into_iter().map(Json::String).collect()),
                    ),
                ],
            );
            err.remedy = Some("drop the ignored params or use a path that honours them".into());
            return Err(err);
        }
        let hub_weight = opt_f64(params, "hub_weight")?.unwrap_or(0.3);
        let mut where_map = BTreeMap::new();
        if let Some(Json::Object(obj)) = params.get("where") {
            for (key, value) in obj {
                let encoded = match value {
                    Json::String(s) => s.clone(),
                    other => from_json(other).to_python_json(false),
                };
                where_map.insert(key.clone(), encoded);
            }
        }
        let query_vector = match params.get("query_vector") {
            None | Some(Json::Null) => None,
            Some(Json::Array(items)) => {
                let mut values = Vec::with_capacity(items.len());
                for value in items {
                    let Some(number) = value.as_f64().filter(|n| n.is_finite()) else {
                        return Err(bad_value(
                            format!(
                                "query_vector must contain only numbers, got {}",
                                py_repr(value)
                            ),
                            vec![("query_vector", Json::Array(items.clone()))],
                        ));
                    };
                    values.push(number as f32);
                }
                if values.is_empty() {
                    return Err(bad_value(
                        "query_vector must not be empty",
                        vec![("query_vector", Json::Array(Vec::new()))],
                    ));
                }
                Some(values)
            }
            Some(other) => {
                return Err(bad_value(
                    format!(
                        "query_vector must be a list of numbers, got {}",
                        py_repr(other)
                    ),
                    vec![("query_vector", other.clone())],
                ))
            }
        };
        Ok(Self {
            query,
            target,
            limit: limit as usize,
            concept_type: opt_str(params, "concept_type")?,
            tags: opt_strings(params, "tags")?,
            parent_id: opt_str(params, "parent_id")?,
            include_chunks: required_bool(params, "include_chunks")?,
            max_chunks_per_doc: opt_i64(params, "max_chunks_per_doc")?.unwrap_or(3).max(1) as usize,
            expand,
            context_hops: opt_i64(params, "context_hops")?.unwrap_or(1),
            hub_rerank,
            hub_weight,
            rank,
            retrieval,
            where_map,
            since: parse_search_bound_param(params, "since")?,
            until: parse_search_bound_param(params, "until")?,
            exclude_tags: opt_strings(params, "exclude_tags")?,
            exclude_tags_set: params.contains_key("exclude_tags"),
            link_kinds: opt_strings(params, "link_kinds")?.into_version(),
            near_id,
            hops,
            offset: offset as usize,
            recency,
            recency_weight,
            efs,
            dedupe,
            rerank,
            query_vector,
        })
    }

    fn filtered(&self) -> bool {
        self.concept_type.is_some()
            || !self.tags.is_empty()
            || self.parent_id.is_some()
            || !self.where_map.is_empty()
            || self.since.is_some()
            || self.until.is_some()
            || !self.exclude_tags.is_empty()
            || self.near_id.is_some()
    }
}

trait IntoOptionalVec {
    fn into_version(self) -> Option<Vec<String>>;
}

impl IntoOptionalVec for Vec<String> {
    fn into_version(self) -> Option<Vec<String>> {
        if self.is_empty() {
            None
        } else {
            Some(self)
        }
    }
}

fn json_number(value: f64) -> Json {
    serde_json::Number::from_f64(value)
        .map(Json::Number)
        .unwrap_or(Json::Null)
}

fn json_strings(value: Option<&Json>) -> Vec<String> {
    match value {
        Some(Json::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect(),
        Some(Json::String(s)) => vec![s.clone()],
        _ => Vec::new(),
    }
}

fn json_floats(value: Option<&Json>) -> Vec<f32> {
    match value {
        Some(Json::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_f64().map(|n| n as f32))
            .collect(),
        _ => Vec::new(),
    }
}

fn truncate(mut items: Vec<Json>, n: usize) -> Vec<Json> {
    items.truncate(n);
    items
}

const PASSED_ORDER: &[&str] = &[
    "concept_type",
    "tags",
    "parent_id",
    "include_chunks",
    "max_chunks_per_doc",
    "expand",
    "context_hops",
    "hub_rerank",
    "hub_weight",
    "rank",
    "retrieval",
    "where",
    "since",
    "until",
    "exclude_tags",
    "link_kinds",
    "near_id",
    "hops",
    "offset",
    "recency",
    "recency_weight",
    "rerank",
    "efs",
    "dedupe",
];
const FILTER_PARAMS: &[&str] = &[
    "concept_type",
    "tags",
    "parent_id",
    "where",
    "since",
    "until",
    "exclude_tags",
    "near_id",
];
const PAGED_PARAMS: &[&str] = &["hops", "offset", "recency", "recency_weight"];
const HUB_PARAMS: &[&str] = &[
    "retrieval",
    "hub_rerank",
    "hub_weight",
    "expand",
    "context_hops",
    "rerank",
    "efs",
    "dedupe",
];
const EXPAND_PARAMS: &[&str] = &["retrieval", "expand", "context_hops"];

fn parse_search_bound_param(params: &Map<String, Json>, name: &str) -> Result<Option<String>> {
    let Some(value) = params.get(name) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let text = value.as_str().ok_or_else(|| {
        bad_value(
            format!("{name} must be an ISO date/time, got {}", py_repr(value)),
            vec![(name, value.clone())],
        )
    })?;
    let parsed = crate::model::parse_search_bound(text).map_err(|_| {
        bad_value(
            format!("{name} must be an ISO date/time, got {}", py_repr(value)),
            vec![(name, value.clone())],
        )
    })?;
    Ok(Some(parsed.python_str()))
}

fn bad_value(message: impl Into<String>, fields: Vec<(&str, Json)>) -> OkfError {
    bad_value2("search", message, fields)
}

fn bad_value2(op: &str, message: impl Into<String>, fields: Vec<(&str, Json)>) -> OkfError {
    let mut err = OkfError::new("BAD_VALUE", message).op(op);
    for (key, value) in fields {
        err = err.field(key, value);
    }
    err
}

fn section(id: &str, title: &str, kind: &str, text: &str) -> Json {
    section_with_title(id, Json::String(title.to_string()), kind, text)
}

fn section_with_title(id: &str, title: Json, kind: &str, text: &str) -> Json {
    serde_json::json!({
        "id": id,
        "title": title,
        "kind": kind,
        "text": text,
    })
}

fn model_value_repr(value: &Json, datetime: bool) -> String {
    if datetime {
        if let Some(text) = value.as_str() {
            if let Some(repr) = py_datetime_repr(text) {
                return repr;
            }
        }
    }
    match value {
        Json::Null => "None".into(),
        Json::Bool(true) => "True".into(),
        Json::Bool(false) => "False".into(),
        Json::String(text) => py_string_repr(text),
        Json::Number(number) if number.is_f64() => {
            crate::pycompat::python_float_repr(number.as_f64().unwrap_or(0.0))
        }
        Json::Number(number) => number.to_string(),
        Json::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(|item| model_value_repr(item, false))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Json::Object(items) => format!(
            "{{{}}}",
            items
                .iter()
                .map(|(key, item)| {
                    format!("{}: {}", py_string_repr(key), model_value_repr(item, false))
                })
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn py_string_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c == '\u{7f}' => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn py_datetime_repr(text: &str) -> Option<String> {
    if text.len() < 19 {
        return None;
    }
    let number = |start: usize, end: usize| text.get(start..end)?.parse::<u32>().ok();
    let year = number(0, 4)?;
    let month = number(5, 7)?;
    let day = number(8, 10)?;
    let hour = number(11, 13)?;
    let minute = number(14, 16)?;
    let second = number(17, 19)?;
    let mut args = vec![year, month, day, hour, minute];
    let rest = &text[19..];
    let micros = if let Some(fraction) = rest.strip_prefix('.') {
        let digits: String = fraction
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .take(6)
            .collect();
        if digits.is_empty() {
            0
        } else {
            format!("{digits:0<6}").parse::<u32>().ok()?
        }
    } else {
        0
    };
    if second != 0 || micros != 0 {
        args.push(second);
    }
    if micros != 0 {
        args.push(micros);
    }
    Some(format!(
        "datetime.datetime({})",
        args.into_iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

fn truncate_to_tokens(text: &str, budget: usize, count: &impl Fn(&str) -> usize) -> String {
    if budget == 0 {
        return String::new();
    }
    let total = count(text);
    if total <= budget {
        return text.to_string();
    }
    let chars = text.chars().count();
    let take = ((chars as f64 * budget as f64 / total as f64) as usize).max(1);
    let head: String = text.chars().take(take).collect();
    format!("{}\n[…truncated to budget]", head.trim_end())
}

fn py_repr(value: &Json) -> String {
    match value {
        Json::String(s) => format!("'{s}'"),
        Json::Bool(true) => "True".into(),
        Json::Bool(false) => "False".into(),
        Json::Null => "None".into(),
        Json::Number(number) => number.to_string(),
        other => other.to_string(),
    }
}

fn required_int(
    params: &Map<String, Json>,
    name: &str,
    default: i64,
    invalid: impl Fn(i64) -> bool,
    message: &str,
) -> Result<i64> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(default),
        Some(value) => match value.as_i64() {
            Some(number) if !invalid(number) => Ok(number),
            _ => Err(bad_value(
                format!("{message} {}", py_repr(value)),
                vec![(name, value.clone())],
            )),
        },
    }
}

fn required_bool(params: &Map<String, Json>, name: &str) -> Result<bool> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(false),
        Some(Json::Bool(value)) => Ok(*value),
        Some(value) => Err(bad_value(
            format!("{name} must be true or false, got {}", py_repr(value)),
            vec![(name, value.clone())],
        )),
    }
}

fn passed(params: &Map<String, Json>, name: &str) -> bool {
    let default = match name {
        "include_chunks" | "expand" | "hub_rerank" | "rerank" | "dedupe" => Json::Bool(false),
        "max_chunks_per_doc" => Json::from(3),
        "context_hops" => Json::from(1),
        "hops" => Json::from(2),
        "offset" => Json::from(0),
        "hub_weight" | "recency_weight" => Json::from(0.3),
        "rank" => Json::String("none".into()),
        "retrieval" => Json::String("hybrid".into()),
        _ => Json::Null,
    };
    params.get(name).is_some_and(|value| *value != default)
}

fn unknown_write_concept(op: &str, id: &str) -> OkfError {
    OkfError::new("UNKNOWN_CONCEPT", format!("concept '{id}' does not exist"))
        .op(op)
        .field("concept_id", Json::String(id.into()))
        .remedy("search first to find IDs")
}

fn unknown_concept(op: &str, field: &str, id: &str) -> OkfError {
    OkfError::new("UNKNOWN_CONCEPT", format!("{field} '{id}' does not exist"))
        .op(op)
        .field(field, Json::String(id.into()))
        .remedy("search first to find IDs")
}

fn ignored_params(mode: &str, ignored: Vec<String>) -> Option<OkfError> {
    if ignored.is_empty() {
        return None;
    }
    let message = format!("traverse {mode} mode ignores: {}", ignored.join(", "));
    let mut err = OkfError::new("BAD_VALUE", message)
        .op("traverse")
        .field("mode", Json::String(mode.to_string()))
        .field(
            "ignored",
            Json::Array(ignored.into_iter().map(Json::String).collect()),
        );
    err.remedy = Some("drop the ignored params".into());
    Some(err)
}

fn require_nonempty(op: &str, field: &str, value: &str) -> Result<()> {
    if value.is_empty() {
        return Err(
            OkfError::new("MISSING_PARAM", format!("{field} is required"))
                .op(op)
                .field(field, Json::String(String::new())),
        );
    }
    Ok(())
}

fn str_param<'a>(params: &'a Map<String, Json>, name: &str) -> Result<&'a str> {
    params.get(name).and_then(Json::as_str).ok_or_else(|| {
        OkfError::new("MISSING_PARAM", format!("{name} is required")).field(name, Json::Null)
    })
}

fn opt_str(params: &Map<String, Json>, name: &str) -> Result<Option<String>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(s)) => Ok(Some(s.clone())),
        Some(other) => Err(OkfError::new(
            "BAD_VALUE",
            format!("{name} must be a string, got {other}"),
        )),
    }
}

const WRITE_RESERVED: &[&str] = &[
    "id",
    "type",
    "title",
    "description",
    "tags",
    "timestamp",
    "body",
    "embedding",
    "uid",
    "source_path",
    "relations",
    "resource",
];

/// Build the synthetic `Parsed` used by file-free `update`/`supersede`.
/// It is deliberately marked synthetic so no FileHash row is minted.
fn graph_only_parsed(
    concept_id: &str,
    meta: &Map<String, Json>,
    body: &str,
) -> Result<crate::ingest::Parsed> {
    use crate::ingest::{refresh_content_sig, Parsed};
    use crate::model::PyDateTime;
    use crate::pycompat::PyValue;

    let text = |key: &str| {
        meta.get(key)
            .and_then(Json::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
    };
    let tags = meta
        .get("tags")
        .map(crate::model::normalize_tags)
        .unwrap_or_default();
    let timestamp = meta
        .get("timestamp")
        .and_then(Json::as_str)
        .and_then(|text| PyDateTime::parse(text).ok());
    let mut authored = BTreeMap::new();
    for (key, value) in meta {
        if !matches!(key.as_str(), "body" | "embedding") {
            authored.insert(key.clone(), PyValue::from_golden(value));
        }
    }
    let mut extra = BTreeMap::new();
    for (key, value) in meta {
        if ![
            "type",
            "title",
            "description",
            "resource",
            "tags",
            "timestamp",
        ]
        .contains(&key.as_str())
        {
            extra.insert(
                key.clone(),
                crate::model::extra_value(&PyValue::from_golden(value)),
            );
        }
    }
    let mut item = Parsed {
        id: concept_id.to_string(),
        title: text("title").unwrap_or_else(|| concept_id.to_string()),
        concept_type: text("type").unwrap_or_else(|| "note".into()),
        description: text("description"),
        resource: text("resource"),
        tags,
        timestamp,
        authored,
        body: body.to_string(),
        search_text_override: None,
        extra,
        sig: String::new(),
        path: PathBuf::new(),
        alias: String::new(),
        source_root: None,
        synthetic: true,
    };
    refresh_content_sig(&mut item);
    Ok(item)
}

fn concept_frontmatter(concept: &Json) -> (Map<String, Json>, String) {
    let mut meta = Map::new();
    if let Some(object) = concept.as_object() {
        for (key, value) in object {
            if key == "body"
                || key == "id"
                || key == "source_path"
                || crate::model::GRAPH_TIMES.contains(&key.as_str())
            {
                continue;
            }
            if key == "uid" {
                meta.insert("id".into(), value.clone());
            } else {
                meta.insert(key.clone(), value.clone());
            }
        }
    }
    let body = concept
        .get("body")
        .and_then(Json::as_str)
        .unwrap_or_default()
        .to_string();
    (meta, body)
}

fn relation_problems(value: &Json) -> Vec<String> {
    let Some(object) = value.as_object() else {
        return vec![format!(
            "relations must be a mapping of kind -> targets, got {}",
            if value.is_null() {
                "NoneType"
            } else {
                "object"
            }
        )];
    };
    let mut problems = Vec::new();
    for (kind, targets) in object {
        let bytes = kind.as_bytes();
        let valid = !kind.is_empty()
            && kind.len() <= 64
            && bytes[0].is_ascii_lowercase()
            && bytes[1..]
                .iter()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-_".contains(b));
        if kind == "mention" || !valid {
            problems.push(format!(
                "relation kind {} is not allowed",
                py_repr(&Json::String(kind.clone()))
            ));
            continue;
        }
        let items: Vec<&Json> = match targets {
            Json::Array(values) => values.iter().collect(),
            other => vec![other],
        };
        for target in items {
            if target.is_null() {
                continue;
            }
            let Some(text) = target.as_str() else {
                problems.push(format!(
                    "relation {}: target {} is not a string",
                    kind,
                    py_repr(target)
                ));
                continue;
            };
            if text.trim().is_empty() {
                problems.push(format!(
                    "relation {}: target {} is not a string",
                    kind,
                    py_repr(target)
                ));
            }
        }
    }
    problems
}

fn settings_batch_size(settings: &Settings) -> i64 {
    settings.batch_size.max(1)
}

fn opt_bool(params: &Map<String, Json>, name: &str) -> Result<Option<bool>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Bool(value)) => Ok(Some(*value)),
        Some(other) => Err(OkfError::new(
            "BAD_VALUE",
            format!("{name} must be a boolean, got {other}"),
        )),
    }
}

fn opt_f64(params: &Map<String, Json>, name: &str) -> Result<Option<f64>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(value) => value.as_f64().map(Some).ok_or_else(|| {
            OkfError::new("BAD_VALUE", format!("{name} must be a number, got {value}"))
        }),
    }
}

fn opt_strings(params: &Map<String, Json>, name: &str) -> Result<Vec<String>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(Vec::new()),
        Some(Json::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str().map(str::to_string).ok_or_else(|| {
                    OkfError::new("BAD_VALUE", format!("{name} must be a list of strings"))
                })
            })
            .collect(),
        Some(Json::String(s)) => Ok(vec![s.clone()]),
        Some(other) => Err(OkfError::new(
            "BAD_VALUE",
            format!("{name} must be a list of strings, got {other}"),
        )),
    }
}

fn opt_i64(params: &Map<String, Json>, name: &str) -> Result<Option<i64>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(value) => value.as_i64().map(Some).ok_or_else(|| {
            OkfError::new(
                "BAD_VALUE",
                format!("{name} must be an integer, got {value}"),
            )
        }),
    }
}

const INDEX_SPECS: &[(&str, &str)] = &[
    ("Concept", "concept_embedding"),
    ("Concept", "concept_fts"),
    ("ImageAsset", "image_omni_idx"),
    ("Chunk", "chunk_embedding"),
    ("Chunk", "chunk_fts"),
    ("CodeEntity", "code_entity_embedding"),
];

fn hnsw_metric(definition: &str) -> &str {
    let marker = "metric := '";
    definition
        .find(marker)
        .and_then(|start| {
            let rest = &definition[start + marker.len()..];
            rest.find('\'').map(|end| &rest[..end])
        })
        .filter(|value| !value.is_empty())
        .unwrap_or("?")
}

fn json_text(value: Option<&Json>) -> Option<String> {
    match value {
        Some(Json::String(text)) if !text.is_empty() => Some(text.clone()),
        Some(Json::Bool(true)) => Some("true".into()),
        Some(Json::Number(number)) => Some(number.to_string()),
        _ => None,
    }
}

fn doctor_lane_info(lanes: &Json) -> Vec<Json> {
    let mut out = Vec::new();
    for name in ["embed", "rerank", "image"] {
        let Some(lane) = lanes.get(name) else {
            continue;
        };
        let endpoint = json_text(lane.get("endpoint"));
        let source = endpoint.clone().unwrap_or_else(|| "in-process".into());
        let who = json_text(lane.get("model_id")).unwrap_or_else(|| {
            if endpoint.is_some() {
                "the host's model".into()
            } else {
                "unopened".into()
            }
        });
        let identity = json_text(lane.get("identity")).unwrap_or_default();
        let mut message = format!("{who} via {source} (identity={identity}");
        for field in ["family", "precision", "space"] {
            if let Some(value) = json_text(lane.get(field)) {
                message.push_str(&format!(", {field}={value}"));
            }
        }
        message.push(')');
        out.push(serde_json::json!({
            "rule": format!("{name}_lane"),
            "message": message,
        }));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(feature = "vision", feature = "external"))]
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn op_vocabulary() {
        assert_eq!(OP_NAMES.len(), 85);
        assert!(is_op("get_by_id"));
        assert!(!is_op("init"));
    }

    #[test]
    fn cancelled_reembed_report_carries_partial_counts() {
        let mut report = serde_json::json!({"dry_run": false, "concepts": 3, "chunks": 4});
        mark_reembed_cancelled(&mut report, 2, 0, 1, 3, 5);
        assert_eq!(report["cancelled"], Json::Bool(true));
        assert_eq!(report["resumable"], Json::Bool(true));
        assert_eq!(
            report["reembedded"],
            serde_json::json!({
                "concepts": 2,
                "chunks": 0,
                "images_caption": 1,
                "images_demoted": 3,
                "images_vision": 5,
            })
        );
    }

    #[test]
    fn hnsw_metric_reads_index_definition() {
        assert_eq!(
            hnsw_metric("CALL CREATE_VECTOR_INDEX(... metric := 'cosine', efc := 200)"),
            "cosine"
        );
        assert_eq!(hnsw_metric(""), "?");
    }

    #[test]
    fn doctor_lane_info_matches_admin_shape() {
        let lanes = serde_json::json!({
            "embed": {"model_id": "text", "identity": "in-process"},
            "rerank": {"endpoint": "http://host", "identity": "declared"},
            "image": {"model_id": "vision", "identity": "in-process"},
        });
        let info = doctor_lane_info(&lanes);
        assert_eq!(info.len(), 3);
        assert_eq!(
            info[0]["message"],
            "text via in-process (identity=in-process)"
        );
        assert_eq!(
            info[1]["message"],
            "the host's model via http://host (identity=declared)"
        );
        assert_eq!(info[2]["rule"], "image_lane");
    }

    #[test]
    fn opens_fixture_and_reads() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("parity/fixtures/oracle-v10.db");
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("oracle.db");
        std::fs::copy(&source, &path).expect("copy fixture");
        let settings = Settings::default()
            .with("db_path", Json::String(path.to_string_lossy().into_owned()))
            .expect("settings");
        let router = Router::open(&settings).expect("router");
        let id = Json::String("alpha".into());
        let concept = router
            .call("get_by_id", &Map::from_iter([("concept_id".into(), id)]))
            .expect("get_by_id");
        assert_eq!(concept["id"], "alpha");
        assert_eq!(concept["type"], "note");
    }

    #[test]
    fn public_open_creates_a_fresh_graph_with_the_requested_width() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("nested/graph.db");
        let settings = Settings::from_map(&Map::from_iter([
            (
                "db_path".to_string(),
                Json::String(path.to_string_lossy().into_owned()),
            ),
            ("embedding_dim".to_string(), Json::from(256)),
        ]))
        .expect("settings");
        assert!(!path.exists());

        let created = Router::open(&settings).expect("create on open");
        assert!(created.db_created());
        assert_eq!(created.settings().embedding_dim, 256);
        assert!(path.is_file());
        drop(created);

        // Reopen with the default 512 setting: the stored schema width wins.
        let reopened = Router::open(&settings).expect("reopen");
        assert!(!reopened.db_created());
        assert_eq!(reopened.settings().embedding_dim, 256);
    }

    #[test]
    fn reembed_slot_is_claimed_until_the_guard_drops() {
        let settings = Settings::from_map(&Map::from_iter([(
            "db_path".to_string(),
            Json::String(":memory:".into()),
        )]))
        .expect("settings");
        let router = Router::open(&settings).expect("router");
        assert!(!router.reembed_active());
        let claim = router.try_claim_reembed().expect("first claim");
        assert!(router.reembed_active());
        assert!(router.try_claim_reembed().is_none());
        drop(claim);
        assert!(!router.reembed_active());
        assert!(router.try_claim_reembed().is_some());
    }

    #[test]
    fn public_open_supports_in_memory_graphs() {
        let settings = Settings::from_map(&Map::from_iter([(
            "db_path".to_string(),
            Json::String(":memory:".into()),
        )]))
        .expect("settings");
        let router = Router::open(&settings).expect("in-memory router");
        assert!(router.db_created());
        let rows = router
            .call("list_deleted", &Map::new())
            .expect("list_deleted");
        assert_eq!(rows, Json::Array(Vec::new()));
    }

    #[test]
    fn graph_only_parsed_is_synthetic_and_signed() {
        let meta = Map::from_iter([
            ("title".to_string(), Json::String("Updated".into())),
            ("type".to_string(), Json::String("note".into())),
            (
                "tags".to_string(),
                Json::Array(vec![Json::String("x".into())]),
            ),
        ]);
        let item = graph_only_parsed("alpha", &meta, "body").expect("parsed");
        assert!(item.synthetic);
        assert!(item.source_root.is_none());
        assert_eq!(item.title, "Updated");
        assert!(!item.sig.is_empty());
    }

    #[test]
    fn detached_graph_refuses_mirror_writes() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("parity/fixtures/oracle-v10.db");
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("detached.db");
        std::fs::copy(&source, &path).expect("copy fixture");
        let settings = Settings::from_map(&Map::from_iter([
            (
                "db_path".to_string(),
                Json::String(path.to_string_lossy().into_owned()),
            ),
            (
                "bundle_root".to_string(),
                Json::String("parity/corpus/minimal".into()),
            ),
        ]))
        .expect("settings");
        let router = Router::open(&settings).expect("router");
        router
            .store
            .write("MERGE (m:Meta {key: 'detached'}) SET m.value = 1", vec![])
            .expect("mark detached");
        let err = router
            .call(
                "import_bundle",
                &Map::from_iter([(
                    "bundle_path".to_string(),
                    Json::String("parity/corpus/minimal".into()),
                )]),
            )
            .expect_err("must refuse");
        assert_eq!(err.code, "DETACHED");
    }

    #[test]
    fn read_only_delete_refuses_before_touching_files() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("parity/fixtures/oracle-v10.db");
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("read-only.db");
        std::fs::copy(&source, &path).expect("copy fixture");
        let settings = Settings::from_map(&Map::from_iter([(
            "db_path".to_string(),
            Json::String(path.to_string_lossy().into_owned()),
        )]))
        .expect("settings");
        // The read-only path refuses a v10 graph before any write op can be
        // attempted; migrate the fixture first so this test exercises the
        // read-only delete refusal itself.
        drop(Store::open_writable(&settings).expect("migrate fixture"));
        let router = Router::open_read_only(&settings).expect("router");
        let err = router
            .call(
                "delete",
                &Map::from_iter([
                    ("concept_id".to_string(), Json::String("alpha".into())),
                    ("remove_file".to_string(), Json::Bool(true)),
                ]),
            )
            .expect_err("must refuse");
        assert_eq!(err.code, "DB_LOCKED");
    }

    #[test]
    fn read_only_open_still_refuses_a_missing_database() {
        let dir = tempfile::tempdir().expect("temp dir");
        let settings = Settings::from_map(&Map::from_iter([(
            "db_path".to_string(),
            Json::String(dir.path().join("missing.db").to_string_lossy().into_owned()),
        )]))
        .expect("settings");
        let err = Router::open_read_only(&settings).expect_err("must refuse");
        assert_eq!(err.code, "FILE_NOT_FOUND");
    }

    /// Width of the graphs the reembed tests build: a real ladder value,
    /// small enough to keep the assertions readable.
    const REEMBED_DIM: i64 = 32;

    fn stub_vector(text: &str) -> Vec<f32> {
        let seed = text.bytes().map(u32::from).sum::<u32>() as f32;
        (0..REEMBED_DIM).map(|i| seed + i as f32).collect()
    }

    fn engine_space(model_id: &str) -> String {
        format!("embroider/{model_id}@rev:fp32:{REEMBED_DIM}:0:text:v1")
    }

    /// A text engine that needs no ONNX session. Its vectors depend on the
    /// text, so a re-encoded row is visibly different from what the fixture
    /// wrote.
    struct StubTextEngine {
        model_id: String,
        space: Option<String>,
    }

    impl std::fmt::Debug for StubTextEngine {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("StubTextEngine").finish()
        }
    }

    impl Embedder for StubTextEngine {
        fn encode(&self, text: &str, _task: Task) -> Result<Vec<f32>> {
            Ok(stub_vector(text))
        }
        fn encode_many(&self, texts: &[String], _task: Task) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|text| stub_vector(text)).collect())
        }
        fn count_tokens(&self, text: &str) -> Result<usize> {
            Ok(text.split_whitespace().count())
        }
        fn dim(&self) -> usize {
            REEMBED_DIM as usize
        }
        fn model_id(&self) -> &str {
            &self.model_id
        }
        fn used_cuda(&self) -> bool {
            false
        }
        fn precision(&self) -> &str {
            "fp32"
        }
        fn max_len(&self) -> usize {
            512
        }
        fn space(&self) -> Option<String> {
            self.space.clone()
        }
    }

    /// A temp graph pinned to `model_id` and preloaded with a stub engine, so
    /// a reembed never opens an ONNX session. The image ingest mode is the
    /// default `text`, which is what a demote needs.
    fn reembed_router(dir: &Path, model_id: &str, batch_size: i64) -> Router {
        reembed_router_mode(dir, model_id, batch_size, "text")
    }

    fn reembed_router_mode(dir: &Path, model_id: &str, batch_size: i64, mode: &str) -> Router {
        let settings = Settings {
            db_path: dir.join("graph.db").to_string_lossy().into_owned(),
            embedding_dim: REEMBED_DIM,
            model_id: model_id.into(),
            batch_size,
            mode: mode.into(),
            ..Settings::default()
        };
        let router = Router::open(&settings).expect("router");
        router.preload_embedder(Arc::new(StubTextEngine {
            model_id: model_id.to_string(),
            space: Some(engine_space(model_id)),
        }));
        router
    }

    /// The vision image model the reembed tests configure.
    const VISION_MODEL: &str = "test/vision-1";

    /// A graph set up for `images=reembed`: text `test/text-new`, vision
    /// `test/vision-1` at fp32, and the given ingest mode.
    fn reembed_vision_router(dir: &Path, batch_size: i64, mode: &str) -> Router {
        let settings = Settings {
            db_path: dir.join("graph.db").to_string_lossy().into_owned(),
            embedding_dim: REEMBED_DIM,
            model_id: "test/text-new".into(),
            batch_size,
            mode: mode.into(),
            image_model_id: Some(VISION_MODEL.into()),
            image_precision: "fp32".into(),
            ..Settings::default()
        };
        let router = Router::open(&settings).expect("router");
        router.preload_embedder(Arc::new(StubTextEngine {
            model_id: "test/text-new".into(),
            space: Some(engine_space("test/text-new")),
        }));
        router
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    fn reembed_params(dry_run: bool) -> Map<String, Json> {
        let mut params = Map::from_iter([("images".to_string(), Json::String("reembed".into()))]);
        if dry_run {
            params.insert("dry_run".to_string(), Json::Bool(true));
        }
        params
    }

    /// A vision vector that depends on the bytes, so a re-encode is visible and
    /// two rows never look alike.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn stub_vision_vector(data: &[u8]) -> Vec<f32> {
        let seed = data.iter().map(|byte| u32::from(*byte)).sum::<u32>() as f32;
        (0..REEMBED_DIM).map(|i| 100.0 + seed + i as f32).collect()
    }

    /// A vision encoder that needs no ONNX session, counts its encodes and can
    /// refuse one payload so a run fails mid-way.
    #[cfg(any(feature = "vision", feature = "external"))]
    struct StubVision {
        partner: Option<String>,
        space: Option<String>,
        text_space: Option<String>,
        precision: &'static str,
        calls: Arc<AtomicUsize>,
        refuse: Option<Vec<u8>>,
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl std::fmt::Debug for StubVision {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("StubVision")
                .field("partner", &self.partner)
                .finish()
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    impl crate::embed::VisionEncoder for StubVision {
        fn encode_image(&self, data: &[u8]) -> Result<Vec<f32>> {
            self.calls.fetch_add(1, Ordering::AcqRel);
            if self.refuse.as_deref() == Some(data) {
                return Err(OkfError::new("INTERNAL", "this stub refuses these bytes"));
            }
            Ok(stub_vision_vector(data))
        }
        fn model_id(&self) -> &str {
            VISION_MODEL
        }
        fn dim(&self) -> usize {
            REEMBED_DIM as usize
        }
        fn used_cuda(&self) -> bool {
            false
        }
        fn precision(&self) -> &str {
            self.precision
        }
        fn space(&self) -> Option<String> {
            self.space.clone()
        }
        fn text_partner(&self) -> Option<&str> {
            self.partner.as_deref()
        }
        fn text_space(&self) -> Option<&str> {
            self.text_space.as_deref()
        }
    }

    /// Install the vision stub and return its encode counter.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn install_vision(
        router: &Router,
        partner: Option<&str>,
        space: Option<&str>,
        refuse: Option<Vec<u8>>,
    ) -> Arc<AtomicUsize> {
        install_vision_at(router, partner, space, "fp32", refuse)
    }

    /// The same stub reporting another precision: an `image_precision` change,
    /// or `auto` resolving differently on this device.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn install_vision_at(
        router: &Router,
        partner: Option<&str>,
        space: Option<&str>,
        precision: &'static str,
        refuse: Option<Vec<u8>>,
    ) -> Arc<AtomicUsize> {
        let calls = Arc::new(AtomicUsize::new(0));
        router.pools.vision.preload(Arc::new(StubVision {
            partner: partner.map(str::to_string),
            space: space.map(str::to_string),
            text_space: None,
            precision,
            calls: Arc::clone(&calls),
            refuse,
        }));
        calls
    }

    fn pin_image(router: &Router, model: &str, precision: i64, partner: &str, space: &str) {
        router
            .store
            .set_meta_text("embedding_image_model", model)
            .unwrap();
        router
            .store
            .set_meta_int("embedding_image_precision", precision)
            .unwrap();
        router
            .store
            .set_meta_text("embedding_image_text_partner", partner)
            .unwrap();
        router
            .store
            .set_meta_text("embedding_image_space", space)
            .unwrap();
    }

    /// Drive the image step of an import from a one-image bundle, exactly as the
    /// importer does, so a test can prove that an import succeeds (or refuses)
    /// after a remedy has run.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn import_one_image(router: &Router, bundle: &Path, concept: &str) -> Result<i64> {
        let engine = router.embedder.get(&router.settings).expect("engine");
        std::fs::create_dir_all(bundle).expect("bundle");
        std::fs::write(bundle.join("chart.png"), [0x89u8, b'P', b'N', b'G']).expect("image");
        crate::image_ingest::ingest_concept_images(
            &router.store,
            &router.settings,
            engine.as_ref(),
            &router.pools,
            concept,
            "![sales chart](chart.png)",
            Some(bundle),
            Some(bundle),
        )
    }

    fn add_concept(router: &Router, id: &str) {
        router
            .store
            .write(
                &format!(
                    "CREATE (:Concept {{id: '{id}', type: 'note', title: 'Note {id}', \
                     body: 'body of {id}'}})"
                ),
                vec![],
            )
            .expect("concept");
        router
            .store
            .set_reembedded_vector("concept", id, &vec![0.25; REEMBED_DIM as usize])
            .expect("concept vector");
    }

    /// One ImageAsset row on `route`, with a starting vector of `seed` so a
    /// rewrite is visible.
    fn add_image(router: &Router, id: &str, route: &str, caption: &str, hash: &str, seed: f32) {
        add_image_full(router, id, route, caption, "", hash, seed, &[]);
    }

    /// The same row, with the alt text and bytes a demote test needs.
    #[allow(clippy::too_many_arguments)]
    fn add_image_full(
        router: &Router,
        id: &str,
        route: &str,
        caption: &str,
        alt_text: &str,
        hash: &str,
        seed: f32,
        data: &[u8],
    ) {
        router
            .store
            .write(
                "CREATE (:ImageAsset {id: $id, file_name: $file, mime_type: 'image/png', \
                 caption: $caption, alt_text: $alt, embed_route: $route, \
                 content_hash: $hash, data: $data})",
                vec![
                    ("id", lbug::Value::String(id.into())),
                    ("file", lbug::Value::String(format!("{id}.png"))),
                    ("caption", lbug::Value::String(caption.into())),
                    ("alt", lbug::Value::String(alt_text.into())),
                    ("route", lbug::Value::String(route.into())),
                    ("hash", lbug::Value::String(hash.into())),
                    ("data", lbug::Value::Blob(data.to_vec())),
                ],
            )
            .expect("image");
        router
            .store
            .set_reembedded_image_vector(id, &vec![seed; REEMBED_DIM as usize])
            .expect("image vector");
    }

    fn vector_column(router: &Router, sql: &str) -> Vec<f32> {
        let rows = router.store.query(sql, vec![]).expect("row");
        rows.first()
            .and_then(|row| row.get("e"))
            .and_then(Json::as_array)
            .expect("vector")
            .iter()
            .filter_map(Json::as_f64)
            .map(|value| value as f32)
            .collect()
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    fn concept_vector(router: &Router, id: &str) -> Vec<f32> {
        vector_column(
            router,
            &format!("MATCH (c:Concept {{id: '{id}'}}) RETURN c.embedding AS e"),
        )
    }

    /// Everything a demote asserts about one ImageAsset row.
    struct ImageRowState {
        route: String,
        caption: String,
        alt_text: String,
        hash: String,
        vector: Vec<f32>,
        data: String,
    }

    fn image_row(router: &Router, id: &str) -> ImageRowState {
        let rows = router
            .store
            .query(
                "MATCH (i:ImageAsset {id: $id}) RETURN i.embed_route AS route, \
                 i.caption AS caption, i.alt_text AS alt_text, i.content_hash AS hash, \
                 i.embedding AS e, i.data AS data",
                vec![("id", lbug::Value::String(id.into()))],
            )
            .expect("image row");
        let row = rows.first().expect("one row");
        let text = |name: &str| {
            row.get(name)
                .and_then(Json::as_str)
                .unwrap_or_default()
                .to_string()
        };
        ImageRowState {
            route: text("route"),
            caption: text("caption"),
            alt_text: text("alt_text"),
            hash: text("hash"),
            vector: vector_column(
                router,
                &format!("MATCH (i:ImageAsset {{id: '{id}'}}) RETURN i.embedding AS e"),
            ),
            data: row
                .get("data")
                .and_then(Json::as_str)
                .unwrap_or_default()
                .to_string(),
        }
    }

    /// A graph wide enough for the image-search vectors with no embedder: the
    /// tests hand the query vector to `search` themselves.
    fn image_search_router(dir: &Path) -> Router {
        let settings = Settings {
            db_path: dir.join("images.db").to_string_lossy().into_owned(),
            embedding_dim: REEMBED_DIM,
            ..Settings::default()
        };
        Router::open(&settings).expect("router")
    }

    /// The query every image-search test runs: the first axis, unit length.
    fn image_search_query() -> Vec<f32> {
        let mut vector = vec![0.0; REEMBED_DIM as usize];
        vector[0] = 1.0;
        vector
    }

    /// A unit vector `cos` similar to [`image_search_query`], so a row placed
    /// with it sits at cosine distance `1 - cos` from that query.
    fn image_vector_at(cos: f32) -> Vec<f32> {
        let mut vector = vec![0.0; REEMBED_DIM as usize];
        vector[0] = cos;
        vector[1] = (1.0 - cos * cos).max(0.0).sqrt();
        vector
    }

    /// One ImageAsset row at distance `1 - cos` from the query, owned by
    /// `concept` through `INCLUDES_ASSET` when it is given, and left unlinked —
    /// the leak a graph that dropped rows before 6260e18 still holds — otherwise.
    fn add_image_at(router: &Router, asset: &str, concept: Option<&str>, cos: f32) {
        add_image(
            router,
            asset,
            "caption",
            "a chart of sales",
            &format!("hash-{asset}"),
            0.0,
        );
        router
            .store
            .set_reembedded_image_vector(asset, &image_vector_at(cos))
            .expect("image vector");
        if let Some(concept_id) = concept {
            add_concept(router, concept_id);
            router
                .store
                .link_image_asset(concept_id, asset)
                .expect("link");
        }
    }

    /// `search --target images` for the shared query axis.
    fn image_search(router: &Router, limit: i64) -> Vec<Json> {
        let params = Map::from_iter([
            ("query".to_string(), Json::String("a chart of sales".into())),
            ("target".to_string(), Json::String("images".into())),
            ("limit".to_string(), Json::from(limit)),
            (
                "query_vector".to_string(),
                Json::Array(image_search_query().into_iter().map(Json::from).collect()),
            ),
        ]);
        router
            .call("search", &params)
            .expect("image search")
            .as_array()
            .cloned()
            .expect("rows")
    }

    /// Every result slot goes to a linked row: the two leaks below are the
    /// query's nearest neighbours, so before the fix they took two of the three
    /// slots and came back with a null `concept_id`.
    #[test]
    fn image_search_spends_its_slots_on_linked_rows() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = image_search_router(dir.path());
        for (asset, concept, cos) in [
            ("img-a", "notes/a", 0.7),
            ("img-b", "notes/b", 0.5),
            ("img-c", "notes/c", 0.3),
        ] {
            add_image_at(&router, asset, Some(concept), cos);
        }
        add_image_at(&router, "leak-near", None, 1.0);
        add_image_at(&router, "leak-next", None, 0.9);
        router.store.create_search_indexes().expect("indexes");

        let rows = image_search(&router, 3);

        let assets: Vec<&str> = rows
            .iter()
            .filter_map(|row| row["asset_id"].as_str())
            .collect();
        assert_eq!(assets, ["img-a", "img-b", "img-c"], "{rows:?}");
        for row in &rows {
            assert_eq!(row["id"], row["concept_id"], "{row}");
            assert!(row["concept_id"].is_string(), "an owner names both: {row}");
        }
        let distances: Vec<f64> = rows
            .iter()
            .filter_map(|row| row["distance"].as_f64())
            .collect();
        for (distance, want) in distances.iter().zip([0.3, 0.5, 0.7]) {
            assert!(
                (distance - want).abs() < 1e-4,
                "distance {distance} is not {want}: {rows:?}"
            );
        }
    }

    /// Fewer linked rows than `limit`: all of them, and none of the leaks that
    /// outrank them.
    #[test]
    fn image_search_returns_every_linked_row_when_the_index_runs_out() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = image_search_router(dir.path());
        add_image_at(&router, "img-only", Some("notes/only"), 0.4);
        add_image_at(&router, "leak-near", None, 1.0);
        add_image_at(&router, "leak-next", None, 0.9);
        router.store.create_search_indexes().expect("indexes");

        let rows = image_search(&router, 5);

        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!(rows[0]["asset_id"], "img-only");
        assert_eq!(rows[0]["concept_id"], "notes/only");
        assert_eq!(rows[0]["id"], "notes/only");
    }

    /// The image path still takes only `query`/`limit`: a filter is refused
    /// rather than silently dropped, so over-fetching in the path did not widen
    /// what it honours.
    #[test]
    fn image_search_still_refuses_a_filter_it_ignores() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = image_search_router(dir.path());
        let params = Map::from_iter([
            ("query".to_string(), Json::String("a chart of sales".into())),
            ("target".to_string(), Json::String("images".into())),
            ("limit".to_string(), Json::from(3)),
            (
                "tags".to_string(),
                Json::Array(vec![Json::String("keep".into())]),
            ),
        ]);

        let err = router.call("search", &params).expect_err("refused");

        assert_eq!(err.code, "BAD_VALUE");
        assert!(err.message.contains("ignores: tags"), "{}", err.message);
    }

    fn image_state(router: &Router, id: &str) -> (Vec<f32>, String) {
        let row = image_row(router, id);
        (row.vector, row.hash)
    }

    fn has_index(router: &Router, name: &str) -> bool {
        router
            .store
            .index_inventory()
            .expect("index inventory")
            .iter()
            .any(|row| {
                serde_json::to_string(row)
                    .unwrap_or_default()
                    .contains(name)
            })
    }

    fn dry_run_params() -> Map<String, Json> {
        Map::from_iter([("dry_run".to_string(), Json::Bool(true))])
    }

    /// A graph of caption rows only: every image was encoded by the text
    /// engine, so a text reembed re-encodes them and keeps the plan simple.
    #[test]
    fn reembed_reencodes_caption_rows_and_reports_the_plan() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router(dir.path(), "test/text-new", 32);
        add_concept(&router, "alpha");
        add_image(
            &router,
            "img1",
            "text",
            "a red bicycle",
            "hash-bicycle",
            0.25,
        );

        let dry = router.call("reembed", &dry_run_params()).expect("dry run");
        assert_eq!(dry["images"]["plan"], "captions_only");
        assert_eq!(dry["images"]["caption"], 1);
        assert_eq!(dry["images"]["vision"], 0);
        assert_eq!(dry["images"]["reason"], Json::Null);

        let report = router.call("reembed", &Map::new()).expect("reembed");
        assert_eq!(report["reembedded"]["concepts"], 1);
        assert_eq!(report["reembedded"]["images_caption"], 1);
        assert_eq!(report["images"]["vision_kept"], 0);

        let (vector, hash) = image_state(&router, "img1");
        assert_eq!(hash, "hash-bicycle", "the caption did not change");
        assert_eq!(
            vector,
            stub_vector("a red bicycle"),
            "the caption was re-encoded"
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_space")
                .unwrap(),
            Some(engine_space("test/text-new"))
        );
    }

    /// Vision rows whose partner is the configured text model answer the new
    /// queries unchanged: only captions move, and no vision pin is rewritten.
    #[test]
    fn reembed_keeps_vision_vectors_when_the_partner_pin_matches() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router(dir.path(), "test/text-new", 32);
        add_image(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "hash-vision",
            9.0,
        );
        add_image(
            &router,
            "imgc",
            "text",
            "a red bicycle",
            "hash-bicycle",
            0.25,
        );
        router
            .store
            .set_meta_text("embedding_image_model", "test/vision-1")
            .unwrap();
        router
            .store
            .set_meta_text("embedding_image_text_partner", "test/text-new")
            .unwrap();
        router
            .store
            .set_meta_text("embedding_image_space", "vision-space-old")
            .unwrap();
        router
            .store
            .set_meta_text("embedding_image_text_space", "text-space-old")
            .unwrap();
        router
            .store
            .set_meta_int("embedding_image_precision", 16)
            .unwrap();

        let report = router.call("reembed", &Map::new()).expect("reembed");
        assert_eq!(report["images"]["plan"], "captions_only");
        assert_eq!(report["images"]["vision_kept"], 1);
        assert_eq!(report["reembedded"]["images_caption"], 1);

        let (vector, hash) = image_state(&router, "imgv");
        assert_eq!(vector, vec![9.0; REEMBED_DIM as usize]);
        assert_eq!(hash, "hash-vision", "a vision row is not re-hashed");
        let (vector, hash) = image_state(&router, "imgc");
        assert_eq!(hash, "hash-bicycle");
        assert_eq!(vector, stub_vector("a red bicycle"));

        // Only the text side of the image space moved.
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_space")
                .unwrap(),
            Some(engine_space("test/text-new"))
        );
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some("test/vision-1".into())
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_partner")
                .unwrap(),
            Some("test/text-new".into())
        );
        assert_eq!(
            router.store.meta_text("embedding_image_space").unwrap(),
            Some("vision-space-old".into())
        );
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            Some(16)
        );
    }

    /// A partner on another text model: the dry run says why, the real run
    /// refuses before it drops an index or writes a vector.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_refuses_a_foreign_partner_and_writes_nothing() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router(dir.path(), "test/text-new", 32);
        add_concept(&router, "alpha");
        add_image(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "hash-vision",
            9.0,
        );
        router
            .store
            .set_meta_text("embedding_image_model", "test/vision-1")
            .unwrap();
        router
            .store
            .set_meta_text("embedding_image_text_partner", "test/text-old")
            .unwrap();
        // The indexes a refusal must not touch: an import builds them.
        router.store.create_search_indexes().expect("indexes");

        let dry = router.call("reembed", &dry_run_params()).expect("dry run");
        assert_eq!(dry["images"]["plan"], "refuse");
        assert_eq!(dry["images"]["vision"], 1);
        let reason = dry["images"]["reason"].as_str().expect("a reason");
        assert!(
            reason.contains("partners text model 'test/text-old', not 'test/text-new'"),
            "{reason}"
        );
        let options = dry["images"]["options"].as_array().expect("options");
        assert_eq!(options.len(), 2);
        assert!(options[0]
            .as_str()
            .unwrap_or_default()
            .contains("images=demote"));
        // The configured lane is the implicit fallback, whose registry partner
        // is another text model: `images=reembed` would refuse in turn, so the
        // remedy names the way to a paired lane instead of a dead end.
        assert!(
            options[1]
                .as_str()
                .unwrap_or_default()
                .contains("embedding.image_model_id"),
            "{options:?}"
        );
        assert!(
            options.iter().all(|option| !option
                .as_str()
                .unwrap_or_default()
                .contains("images=reembed")),
            "a policy that cannot run is not offered: {options:?}"
        );

        let err = router.call("reembed", &Map::new()).expect_err("refused");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        assert_eq!(err.fields.get("plan"), Some(&Json::String("refuse".into())));
        assert!(err
            .remedy
            .as_deref()
            .unwrap_or_default()
            .contains("images=demote"));

        // Nothing was written and nothing was dropped.
        assert_eq!(
            concept_vector(&router, "alpha"),
            vec![0.25; REEMBED_DIM as usize]
        );
        assert_eq!(
            image_state(&router, "imgv").0,
            vec![9.0; REEMBED_DIM as usize]
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_space")
                .unwrap(),
            None
        );
        for index in ["concept_embedding", "chunk_embedding", "image_omni_idx"] {
            assert!(has_index(&router, index), "index {index} survived");
        }
    }

    /// Older graphs carry no partner pin: the registry names the text model
    /// of the stored vision model.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_falls_back_to_the_registry_for_a_missing_partner_pin() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router(dir.path(), "google/embeddinggemma-2", 32);
        add_image(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "hash-vision",
            9.0,
        );
        router
            .store
            .set_meta_text("embedding_image_model", "google/embeddinggemma-2-vision")
            .unwrap();

        let dry = router.call("reembed", &dry_run_params()).expect("dry run");
        assert_eq!(dry["images"]["plan"], "captions_only");

        let report = router.call("reembed", &Map::new()).expect("reembed");
        assert_eq!(report["images"]["vision_kept"], 1);
        assert_eq!(
            image_state(&router, "imgv").0,
            vec![9.0; REEMBED_DIM as usize]
        );
    }

    #[test]
    fn reembed_refuses_an_unknown_vision_model() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router(dir.path(), "test/text-new", 32);
        add_image(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "hash-vision",
            9.0,
        );
        router
            .store
            .set_meta_text("embedding_image_model", "acme/mystery-vision")
            .unwrap();

        let dry = router.call("reembed", &dry_run_params()).expect("dry run");
        assert_eq!(dry["images"]["plan"], "refuse");
        assert_eq!(dry["images"]["reason"], "vision partner unknown");
        let err = router.call("reembed", &Map::new()).expect_err("refused");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        assert_eq!(err.message, "vision partner unknown");
    }

    /// The index guard: a cancel returns `Ok` from the middle of the batch
    /// loop, which used to leave the vector indexes dropped for good.
    #[test]
    fn a_cancelled_reembed_leaves_the_vector_indexes_standing() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router(dir.path(), "test/text-new", 1);
        for i in 0..4 {
            add_concept(&router, &format!("note-{i}"));
        }
        add_image(
            &router,
            "imgc",
            "text",
            "a red bicycle",
            "hash-bicycle",
            0.25,
        );
        // An import builds the indexes first; the cancel has to bring them
        // back after the reembed drops them.
        router.store.create_search_indexes().expect("indexes");

        let seen = Arc::new(AtomicBool::new(false));
        let watch = Arc::clone(&seen);
        let control = ReembedControl {
            progress: Some(Arc::new(
                move |_phase: &str, _done: usize, _total: usize| {
                    watch.store(true, Ordering::Release);
                },
            )),
            cancelled: Some(Arc::new(move || seen.load(Ordering::Acquire))),
        };
        let report = router
            .reembed_with_control(&Map::new(), control)
            .expect("cancelled reembed");
        assert_eq!(report["cancelled"], Json::Bool(true));

        for index in ["concept_embedding", "chunk_embedding", "image_omni_idx"] {
            assert!(has_index(&router, index), "index {index} was rebuilt");
        }
    }

    #[test]
    fn reembed_accepts_every_image_policy() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router(dir.path(), "test/text-new", 32);
        let err = router
            .call(
                "reembed",
                &Map::from_iter([("images".to_string(), Json::String("maybe".into()))]),
            )
            .expect_err("unknown policy");
        assert_eq!(err.code, "BAD_VALUE");
        assert!(err.message.contains("images must be"), "{}", err.message);
        assert_eq!(
            err.fields.get("images"),
            Some(&Json::String("maybe".into()))
        );

        for policy in ["strict", "reembed", "demote"] {
            router
                .call(
                    "reembed",
                    &Map::from_iter([("images".to_string(), Json::String(policy.into()))]),
                )
                .unwrap_or_else(|err| panic!("{policy} runs: {}", err.message));
        }
    }

    fn demote_params(extra_dry_run: bool) -> Map<String, Json> {
        let mut params = Map::from_iter([("images".to_string(), Json::String("demote".into()))]);
        if extra_dry_run {
            params.insert("dry_run".to_string(), Json::Bool(true));
        }
        params
    }

    /// A demote re-encodes every image row from text, leaves it on the text
    /// route with the hash the next ingest would compute, keeps the bytes and
    /// drops every vision pin.
    #[test]
    fn reembed_demote_rewrites_every_image_row() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router(dir.path(), "test/text-new", 32);
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            "hash-vision",
            9.0,
            &[0x89, b'P', b'N', b'G'],
        );
        add_image(
            &router,
            "imgc",
            "text",
            "a red bicycle",
            "hash-bicycle",
            0.25,
        );
        router
            .store
            .set_meta_text("embedding_image_model", "test/vision-1")
            .unwrap();
        router
            .store
            .set_meta_text("embedding_image_text_partner", "test/text-new")
            .unwrap();
        router
            .store
            .set_meta_text("embedding_image_space", "vision-space-old")
            .unwrap();
        router
            .store
            .set_meta_text("embedding_image_text_space", "text-space-old")
            .unwrap();
        router
            .store
            .set_meta_int("embedding_image_precision", 16)
            .unwrap();
        let bytes_before = image_row(&router, "imgv").data;
        assert!(bytes_before.starts_with("b'"), "{bytes_before:?}");

        let dry = router
            .call("reembed", &demote_params(true))
            .expect("dry run");
        assert_eq!(dry["images"]["plan"], "demote");
        assert_eq!(dry["images"]["caption"], 1);
        assert_eq!(dry["images"]["vision"], 1);
        assert_eq!(dry["images"]["captions_rebuilt"], 0);
        // A dry run plans only.
        assert_eq!(image_row(&router, "imgv").route, "vision-onnx");

        let report = router
            .call("reembed", &demote_params(false))
            .expect("demote");
        assert_eq!(report["reembedded"]["images_demoted"], 2);
        assert_eq!(report["images"]["vision_kept"], 0);
        assert_eq!(report["images"]["captions_rebuilt"], 0);

        for (id, caption) in [("imgv", "a chart of sales"), ("imgc", "a red bicycle")] {
            let row = image_row(&router, id);
            assert_eq!(row.route, "text", "{id} is on the text route");
            assert_eq!(row.caption, caption, "{id} kept its caption");
            assert_eq!(row.vector, stub_vector(caption), "{id} was re-encoded");
            assert_eq!(
                row.hash,
                crate::image_ingest::text_hash(caption),
                "{id} carries the ingest hash"
            );
        }
        assert_eq!(image_row(&router, "imgv").data, bytes_before, "bytes stay");
        // A demote rewrites the caption, the route and the hash; the alt text
        // says what the source file claimed and stays.
        assert_eq!(image_row(&router, "imgv").alt_text, "sales chart");
        assert_eq!(image_row(&router, "imgc").alt_text, "");

        for key in [
            "embedding_image_model",
            "embedding_image_space",
            "embedding_image_text_partner",
        ] {
            assert_eq!(router.store.meta_text(key).unwrap(), None, "{key} is gone");
        }
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            None
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_space")
                .unwrap(),
            Some(engine_space("test/text-new"))
        );
    }

    /// Caption reconstruction order: stored caption, then alt text, then the
    /// fallback named after the lexicographically first linked concept.
    #[test]
    fn reembed_demote_rebuilds_blank_captions() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router(dir.path(), "test/text-new", 32);
        add_image_full(
            &router,
            "img-alt",
            "text",
            "",
            "a sales chart",
            "h-alt",
            0.5,
            &[],
        );
        add_image_full(
            &router,
            "img-kept",
            "text",
            "kept caption",
            "alt",
            "h-kept",
            0.5,
            &[],
        );
        add_image_full(
            &router,
            "img-leaf",
            "vision-onnx",
            "",
            "",
            "h-leaf",
            0.5,
            &[],
        );
        add_image_full(
            &router,
            "img-orphan",
            "vision-onnx",
            "",
            "",
            "h-orphan",
            0.5,
            &[],
        );
        // Two concepts link one asset: the first id wins, and its last
        // segment names the image.
        for concept in ["notes/zeta/q3", "notes/alpha/q1"] {
            add_concept(&router, concept);
            router
                .store
                .link_image_asset(concept, "img-leaf")
                .expect("link");
        }

        let dry = router
            .call("reembed", &demote_params(true))
            .expect("dry run");
        assert_eq!(dry["images"]["captions_rebuilt"], 3);

        let report = router
            .call("reembed", &demote_params(false))
            .expect("demote");
        assert_eq!(report["reembedded"]["images_demoted"], 4);
        assert_eq!(report["images"]["captions_rebuilt"], 3);
        assert_eq!(image_row(&router, "img-alt").caption, "a sales chart");
        assert_eq!(image_row(&router, "img-kept").caption, "kept caption");
        assert_eq!(
            image_row(&router, "img-leaf").caption,
            "img-leaf.png (image in q1)"
        );
        assert_eq!(
            image_row(&router, "img-orphan").caption,
            "img-orphan.png (image in document)"
        );
        // Every rebuilt caption is what the vector encodes.
        for id in ["img-alt", "img-leaf", "img-orphan"] {
            let row = image_row(&router, id);
            assert_eq!(row.vector, stub_vector(&row.caption), "{id}");
            assert_eq!(row.hash, crate::image_ingest::text_hash(&row.caption));
        }
    }

    /// A graph that still ingests images with vision would re-promote the
    /// rows, so demote refuses before it writes anything. The implicit lane
    /// here pairs with the text model, so ingest keeps routing these images to
    /// vision: only `mode=text` holds.
    #[test]
    fn reembed_demote_refuses_outside_text_mode() {
        for mode in ["optional", "omni"] {
            let dir = tempfile::tempdir().expect("temp dir");
            let router = reembed_router_mode(dir.path(), "google/embeddinggemma-2", 32, mode);
            add_image(
                &router,
                "imgv",
                "vision-onnx",
                "a chart of sales",
                "hash-vision",
                9.0,
            );
            pin_image(
                &router,
                "google/embeddinggemma-2-vision",
                16,
                "google/embeddinggemma-2",
                "vision-space-old",
            );

            let dry = router
                .call("reembed", &demote_params(true))
                .expect("dry run");
            assert_eq!(dry["images"]["plan"], "refuse", "{mode}");
            let reason = dry["images"]["reason"].as_str().expect("a reason");
            assert!(reason.contains(mode), "{reason}");
            let options = dry["images"]["options"].as_array().expect("options");
            assert_eq!(options[0], "set mode=text first");

            let err = router
                .call("reembed", &demote_params(false))
                .expect_err("refused");
            assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
            assert_eq!(err.fields.get("plan"), Some(&Json::String("refuse".into())));
            assert_eq!(err.remedy.as_deref(), Some("set mode=text first"));

            // Nothing was written and no pin moved.
            let row = image_row(&router, "imgv");
            assert_eq!(row.route, "vision-onnx");
            assert_eq!(row.vector, vec![9.0; REEMBED_DIM as usize]);
            assert_eq!(
                router.store.meta_text("embedding_image_model").unwrap(),
                Some("google/embeddinggemma-2-vision".into())
            );
        }
    }

    /// A graph an older fallback pinned into an unreachable vision space: every
    /// policy has to be honest. Strict refuses the stale partner without
    /// offering `images=reembed` (the implicit lane cannot pair either), a real
    /// reembed refuses and names demote, and demote — the one policy that
    /// works — holds in `omni` because ingest now routes those images to
    /// captions, then clears every stale pin.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_legacy_fallback_graph_demotes_in_vision_mode() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router_mode(dir.path(), "test/text-new", 32, "omni");
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            "hash-vision",
            9.0,
            &[0x89, b'P', b'N', b'G'],
        );
        // The pins the fallback lane wrote: nano vision, whose partner is
        // text-nano, under a graph that now uses another text model.
        pin_image(
            &router,
            "jina-v5-omni-nano-retrieval-vision",
            32,
            "jinaai/jina-embeddings-v5-text-nano-retrieval",
            "vision-space-old",
        );
        // `images=reembed` has no paired lane to re-encode with. The partner is
        // registry knowledge, so nothing is opened to find that out.
        let dry = router
            .call("reembed", &reembed_params(true))
            .expect("dry run");
        assert_eq!(dry["images"]["plan"], "refuse");
        let options = dry["images"]["options"].as_array().expect("options");
        assert!(
            options.iter().any(|option| option
                .as_str()
                .unwrap_or_default()
                .contains("images=demote")),
            "names demote: {options:?}"
        );
        let err = router
            .call("reembed", &reembed_params(false))
            .expect_err("refused");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");

        // Even with a lane open, a foreign partner refuses before an encode.
        let calls = install_vision(
            &router,
            Some("someone/other-text"),
            Some("vision-space-new"),
            None,
        );
        let err = router
            .call("reembed", &reembed_params(false))
            .expect_err("refused");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        assert_eq!(calls.load(Ordering::Acquire), 0, "nothing was encoded");
        assert_eq!(
            image_state(&router, "imgv").0,
            vec![9.0; REEMBED_DIM as usize]
        );

        // Demote holds in `omni`: ingest routes these images to captions, so
        // nothing re-promotes them. The plan says why.
        let dry = router
            .call("reembed", &demote_params(true))
            .expect("dry run");
        assert_eq!(dry["images"]["plan"], "demote");
        let note = dry["images"]["note"].as_str().expect("a note");
        for mention in [
            "jina-v5-omni-nano-retrieval-vision",
            "jinaai/jina-embeddings-v5-text-nano-retrieval",
            "test/text-new",
        ] {
            assert!(note.contains(mention), "{note}");
        }

        let report = router
            .call("reembed", &demote_params(false))
            .expect("demote");
        assert_eq!(report["reembedded"]["images_demoted"], 1);
        let row = image_row(&router, "imgv");
        assert_eq!(row.route, "text");
        assert_eq!(row.caption, "a chart of sales");
        assert_eq!(row.hash, crate::image_ingest::text_hash("a chart of sales"));
        assert_eq!(row.vector, stub_vector("a chart of sales"));
        // Demote clears the stale pins, so the graph no longer claims a vision
        // space nothing can read.
        for key in [
            "embedding_image_model",
            "embedding_image_space",
            "embedding_image_text_partner",
        ] {
            assert_eq!(router.store.meta_text(key).unwrap(), None, "{key} is gone");
        }
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            None
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_space")
                .unwrap(),
            Some(engine_space("test/text-new"))
        );
    }

    /// A strict refusal keeps both policies on the table when the configured
    /// lane is explicitly paired with the new text model: there, `images=reembed`
    /// can actually carry the rows across.
    #[test]
    fn a_strict_refusal_offers_reembed_for_a_paired_lane() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            "hash-old",
            9.0,
            &[0x89, b'P', b'N', b'G'],
        );
        pin_image(
            &router,
            "test/vision-old",
            16,
            "test/text-old",
            "vision-space-old",
        );
        assert_eq!(
            router.settings.image_model_id.as_deref(),
            Some("test/vision-1")
        );

        let dry = router.call("reembed", &dry_run_params()).expect("dry run");
        assert_eq!(dry["images"]["plan"], "refuse");
        let options = dry["images"]["options"].as_array().expect("options");
        for mention in ["images=demote", "images=reembed"] {
            assert!(
                options
                    .iter()
                    .any(|option| option.as_str().unwrap_or_default().contains(mention)),
                "{mention} is offered: {options:?}"
            );
        }
    }

    /// An explicit `image_model_id` the registry pairs with another text model
    /// is a dead end for `images=reembed` too: the strict remedy names a paired
    /// model instead of offering a policy that would refuse in turn.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_strict_refusal_names_a_paired_model_for_an_explicit_unpaired_lane() {
        let dir = tempfile::tempdir().expect("temp dir");
        let settings = Settings {
            db_path: dir.path().join("graph.db").to_string_lossy().into_owned(),
            embedding_dim: REEMBED_DIM,
            model_id: "google/embeddinggemma-2".into(),
            batch_size: 32,
            mode: "omni".into(),
            image_model_id: Some("jina-v5-omni-nano-retrieval-vision".into()),
            image_precision: "fp32".into(),
            ..Settings::default()
        };
        let router = Router::open(&settings).expect("router");
        router.preload_embedder(Arc::new(StubTextEngine {
            model_id: "google/embeddinggemma-2".into(),
            space: Some(engine_space("google/embeddinggemma-2")),
        }));
        add_image(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "hash-vision",
            9.0,
        );
        // The stored rows answer another text model than this graph's.
        pin_image(
            &router,
            "google/embeddinggemma-2-vision",
            16,
            "test/text-old",
            "vision-space-old",
        );

        let dry = router.call("reembed", &dry_run_params()).expect("dry run");
        assert_eq!(dry["images"]["plan"], "refuse");
        let options = dry["images"]["options"].as_array().expect("options");
        assert_eq!(options.len(), 2);
        assert!(options[0]
            .as_str()
            .unwrap_or_default()
            .contains("images=demote"));
        assert!(
            options[1]
                .as_str()
                .unwrap_or_default()
                .contains("embedding.image_model_id"),
            "{options:?}"
        );
        assert!(
            options.iter().all(|option| !option
                .as_str()
                .unwrap_or_default()
                .contains("images=reembed")),
            "reembed cannot pair with this graph: {options:?}"
        );
    }

    /// A graph an older fallback pinned, with one vision row still behind the
    /// pins: the import refuses, `images=reembed` re-encodes that row with the
    /// configured lane and re-pins the graph, and the import then succeeds.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn the_reembed_remedy_ends_the_stale_pin_refusal() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        let bundle = dir.path().join("bundle");
        add_concept(&router, "notes/q3");
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            "stale-hash",
            9.0,
            &[0x89, b'P', b'N', b'G'],
        );
        pin_image(
            &router,
            "jina-v5-omni-nano-retrieval-vision",
            16,
            "jinaai/jina-embeddings-v5-text-nano-retrieval",
            "vision-space-old",
        );
        let calls = install_vision(
            &router,
            Some("test/text-new"),
            Some("vision-space-new"),
            None,
        );

        let err = import_one_image(&router, &bundle, "notes/q3")
            .expect_err("the stale pins refuse the import");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        assert_eq!(err.fields.get("vision_rows"), Some(&Json::from(1)));
        let remedy = err.remedy.clone().unwrap_or_default();
        assert!(
            remedy.contains("okf reembed --images reembed"),
            "the paired lane is offered: {remedy}"
        );

        let report = router
            .call("reembed", &reembed_params(false))
            .expect("the offered remedy runs");
        assert_eq!(report["images"]["plan"], "vision");
        assert_eq!(report["reembedded"]["images_vision"], 1);
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some(VISION_MODEL.into())
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_partner")
                .unwrap(),
            Some("test/text-new".into())
        );

        assert_eq!(
            import_one_image(&router, &bundle, "notes/q3").expect("the import now succeeds"),
            1
        );
        assert_eq!(
            calls.load(Ordering::Acquire),
            2,
            "the import encodes its own new row with the same lane"
        );
        assert_eq!(
            router.store.meta_text("embedding_image_space").unwrap(),
            Some("vision-space-new".into())
        );
    }

    /// The demote remedy, from the same refusing state: its gate needs
    /// `mode=text`, the demote then clears every stale pin, and the import
    /// writes vision rows again once the graph is back on `omni`.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn the_demote_remedy_ends_the_stale_pin_refusal() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut router = reembed_vision_router(dir.path(), 32, "omni");
        let bundle = dir.path().join("bundle");
        add_concept(&router, "notes/q3");
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            "stale-hash",
            9.0,
            &[0x89, b'P', b'N', b'G'],
        );
        pin_image(
            &router,
            "jina-v5-omni-nano-retrieval-vision",
            16,
            "jinaai/jina-embeddings-v5-text-nano-retrieval",
            "vision-space-old",
        );
        install_vision(
            &router,
            Some("test/text-new"),
            Some("vision-space-new"),
            None,
        );

        let err = import_one_image(&router, &bundle, "notes/q3")
            .expect_err("the stale pins refuse the import");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        let remedy = err.remedy.clone().unwrap_or_default();
        assert!(
            remedy.contains("okf reembed --images demote") && remedy.contains("mode=text"),
            "the gate is named with the command: {remedy}"
        );
        // The gate is real: in `omni` a demote refuses in turn, so the remedy
        // says what has to change first.
        let err = router
            .call("reembed", &demote_params(false))
            .expect_err("the demote gate holds");
        assert!(
            err.message.contains("needs image ingest mode 'text'"),
            "{}",
            err.message
        );

        // What reopening the graph on `mode=text` gives.
        router.settings.mode = "text".into();
        let report = router
            .call("reembed", &demote_params(false))
            .expect("the demote runs");
        assert_eq!(report["reembedded"]["images_demoted"], 1);
        for key in [
            "embedding_image_model",
            "embedding_image_space",
            "embedding_image_text_partner",
        ] {
            assert_eq!(router.store.meta_text(key).unwrap(), None, "{key} is gone");
        }
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            None
        );

        // Back on `omni` the import writes vision rows again and there is no
        // stale pin left to refuse them.
        router.settings.mode = "omni".into();
        assert_eq!(
            import_one_image(&router, &bundle, "notes/q3").expect("the import now succeeds"),
            1
        );
        for (key, value) in [
            ("embedding_image_model", VISION_MODEL),
            ("embedding_image_space", "vision-space-new"),
            ("embedding_image_text_partner", "test/text-new"),
        ] {
            assert_eq!(
                router.store.meta_text(key).unwrap(),
                Some(value.into()),
                "{key}"
            );
        }
    }

    /// Stale pins with no vision row behind them constrain nothing: neither
    /// `strict` nor `images=reembed` refuses, and the import that follows
    /// replaces them instead of dead-ending on them.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn stale_pins_without_a_vision_row_do_not_stop_a_reembed() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        let bundle = dir.path().join("bundle");
        add_concept(&router, "notes/q3");
        add_image(
            &router,
            "imgc",
            "text",
            "a red bicycle",
            "hash-bicycle",
            0.25,
        );
        pin_image(
            &router,
            "jina-v5-omni-nano-retrieval-vision",
            16,
            "jinaai/jina-embeddings-v5-text-nano-retrieval",
            "vision-space-old",
        );
        let calls = install_vision(
            &router,
            Some("test/text-new"),
            Some("vision-space-new"),
            None,
        );

        for policy in [Map::new(), reembed_params(false)] {
            let dry = Map::from_iter(
                policy
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .chain([("dry_run".to_string(), Json::Bool(true))]),
            );
            let dry = router.call("reembed", &dry).expect("dry run");
            assert_eq!(
                dry["images"]["plan"], "captions_only",
                "the stale pins are inert: {dry}"
            );
            let report = router.call("reembed", &policy).expect("reembed");
            assert_eq!(report["images"]["plan"], "captions_only");
        }
        assert_eq!(calls.load(Ordering::Acquire), 0, "no vision row to encode");
        assert_eq!(
            image_row(&router, "imgc").vector,
            stub_vector("a red bicycle"),
            "the caption row was re-encoded by the text engine"
        );
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some("jina-v5-omni-nano-retrieval-vision".into()),
            "a captions-only plan moves no pin"
        );

        // The import replaces the pins: the graph no longer claims a space
        // nothing can read.
        assert_eq!(
            import_one_image(&router, &bundle, "notes/q3").expect("the import now succeeds"),
            1
        );
        assert_eq!(calls.load(Ordering::Acquire), 1);
        for (key, value) in [
            ("embedding_image_model", VISION_MODEL),
            ("embedding_image_space", "vision-space-new"),
            ("embedding_image_text_partner", "test/text-new"),
        ] {
            assert_eq!(
                router.store.meta_text(key).unwrap(),
                Some(value.into()),
                "{key}"
            );
        }
    }

    /// A cancel inside the demote phase leaves the graph resumable: indexes
    /// present, pins untouched, and a rerun finishes the job.
    #[test]
    fn a_cancelled_demote_resumes_and_clears_the_pins() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router(dir.path(), "test/text-new", 1);
        for i in 0..3 {
            add_image(
                &router,
                &format!("img-{i}"),
                "vision-onnx",
                &format!("caption {i}"),
                "hash-vision",
                9.0,
            );
        }
        router
            .store
            .set_meta_text("embedding_image_model", "test/vision-1")
            .unwrap();
        router
            .store
            .set_meta_int("embedding_image_precision", 16)
            .unwrap();
        router.store.create_search_indexes().expect("indexes");

        let seen = Arc::new(AtomicBool::new(false));
        let watch = Arc::clone(&seen);
        let control = ReembedControl {
            progress: Some(Arc::new(move |phase: &str, done: usize, _total: usize| {
                if phase == "image_demote" && done >= 1 {
                    watch.store(true, Ordering::Release);
                }
            })),
            cancelled: Some(Arc::new(move || seen.load(Ordering::Acquire))),
        };
        let report = router
            .reembed_with_control(&demote_params(false), control)
            .expect("cancelled demote");
        assert_eq!(report["cancelled"], Json::Bool(true));
        assert_eq!(report["resumable"], Json::Bool(true));
        assert_eq!(report["reembedded"]["images_demoted"], 1);

        for index in ["concept_embedding", "chunk_embedding", "image_omni_idx"] {
            assert!(has_index(&router, index), "index {index} was rebuilt");
        }
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some("test/vision-1".into()),
            "a cancelled demote leaves the pins as they were"
        );
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            Some(16)
        );

        let done = router
            .call("reembed", &demote_params(false))
            .expect("rerun finishes the demote");
        assert_eq!(done["reembedded"]["images_demoted"], 3);
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            None
        );
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            None
        );
        for i in 0..3 {
            let row = image_row(&router, &format!("img-{i}"));
            assert_eq!(row.route, "text");
            assert_eq!(row.caption, format!("caption {i}"));
        }
    }

    /// `images=reembed` re-encodes every vision row from its stored bytes with
    /// the configured lane, re-encodes the caption rows with the new text
    /// engine, leaves both on their routes, and repoints every vision pin.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_vision_reencodes_stale_vision_rows() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        add_concept(&router, "alpha");
        let rows = [
            ("imgv-1", vec![0x89u8, b'P', b'N', b'G']),
            ("imgv-2", vec![1, 2, 3]),
        ];
        for (id, data) in &rows {
            add_image_full(
                &router,
                id,
                "vision-onnx",
                "a chart of sales",
                "sales chart",
                "hash-old",
                9.0,
                data,
            );
        }
        add_image(
            &router,
            "imgc",
            "text",
            "a red bicycle",
            "hash-bicycle",
            0.25,
        );
        // The pins of the text model these rows were imported under.
        pin_image(
            &router,
            "test/vision-old",
            16,
            "test/text-old",
            "vision-space-old",
        );
        router
            .store
            .set_meta_text("embedding_image_text_space", "text-space-old")
            .unwrap();
        let bytes_before: Vec<String> = rows
            .iter()
            .map(|(id, _)| image_row(&router, id).data)
            .collect();
        let calls = install_vision(
            &router,
            Some("test/text-new"),
            Some("vision-space-new"),
            None,
        );

        let dry = router
            .call("reembed", &reembed_params(true))
            .expect("dry run");
        assert_eq!(dry["images"]["plan"], "vision");
        assert_eq!(dry["images"]["caption"], 1);
        assert_eq!(dry["images"]["vision"], 2);
        assert_eq!(dry["images"]["vision_missing_blob"], 0);
        assert_eq!(dry["images"]["vision_model"], VISION_MODEL);
        assert_eq!(dry["images"]["paired"], Json::Bool(true));
        assert_eq!(dry["images"]["vision_identity"], "resolved");
        assert_eq!(
            calls.load(Ordering::Acquire),
            0,
            "a dry run encodes nothing"
        );
        assert_eq!(
            image_state(&router, "imgv-1").0,
            vec![9.0; REEMBED_DIM as usize],
            "a dry run plans only"
        );

        let report = router
            .call("reembed", &reembed_params(false))
            .expect("reembed");
        assert_eq!(report["reembedded"]["images_vision"], 2);
        assert_eq!(report["reembedded"]["images_caption"], 1);
        assert_eq!(report["reembedded"]["concepts"], 1);
        assert_eq!(report["images"]["plan"], "vision");
        assert_eq!(report["images"]["vision_kept"], 2);
        assert_eq!(report["images"]["vision_skipped"], 0);
        assert_eq!(calls.load(Ordering::Acquire), 2);

        for ((id, data), before) in rows.iter().zip(&bytes_before) {
            let row = image_row(&router, id);
            assert_eq!(row.route, "vision-onnx", "{id} stays a vision row");
            assert_eq!(
                row.vector,
                stub_vision_vector(data),
                "{id} was re-encoded from its bytes"
            );
            assert_eq!(
                row.hash,
                crate::image_ingest::vision_hash(VISION_MODEL, "fp32", data),
                "{id} carries the hash the next ingest would compute"
            );
            assert_eq!(&row.data, before, "{id} keeps its bytes");
            assert_eq!(row.caption, "a chart of sales");
        }
        // Caption rows go through the text engine and keep their route.
        let row = image_row(&router, "imgc");
        assert_eq!(row.route, "text");
        assert_eq!(row.vector, stub_vector("a red bicycle"));
        assert_eq!(row.hash, "hash-bicycle", "a caption row is not re-hashed");

        // All five pins now name the lane that re-encoded the rows.
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some(VISION_MODEL.into())
        );
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            Some(32)
        );
        assert_eq!(
            router.store.meta_text("embedding_image_space").unwrap(),
            Some("vision-space-new".into())
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_partner")
                .unwrap(),
            Some("test/text-new".into())
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_space")
                .unwrap(),
            Some(engine_space("test/text-new"))
        );
    }

    /// The fast path: the configured lane is the one that encoded the rows at
    /// the pinned precision, so there is nothing to re-encode and the encoder
    /// is never called.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_vision_keeps_rows_the_configured_lane_already_encoded() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            "hash-vision",
            9.0,
            &[0x89, b'P', b'N', b'G'],
        );
        pin_image(
            &router,
            VISION_MODEL,
            32,
            "test/text-new",
            "vision-space-new",
        );
        let calls = install_vision(
            &router,
            Some("test/text-new"),
            Some("vision-space-new"),
            None,
        );

        let dry = router
            .call("reembed", &reembed_params(true))
            .expect("dry run");
        assert_eq!(dry["images"]["plan"], "captions_only");
        assert_eq!(dry["images"]["vision"], 1);

        let report = router
            .call("reembed", &reembed_params(false))
            .expect("reembed");
        assert_eq!(report["images"]["plan"], "captions_only");
        assert_eq!(report["images"]["vision_kept"], 1);
        assert_eq!(report["reembedded"]["images_vision"], 0);
        assert_eq!(
            calls.load(Ordering::Acquire),
            0,
            "no vision session is used"
        );

        let (vector, hash) = image_state(&router, "imgv");
        assert_eq!(vector, vec![9.0; REEMBED_DIM as usize], "the row is kept");
        assert_eq!(hash, "hash-vision");
        // A captions-only plan only moves the text side of the image space.
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some(VISION_MODEL.into())
        );
        assert_eq!(
            router.store.meta_text("embedding_image_space").unwrap(),
            Some("vision-space-new".into())
        );
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            Some(32)
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_space")
                .unwrap(),
            Some(engine_space("test/text-new"))
        );
    }

    /// A graph one vision model encoded at two precisions — the state a
    /// precision change behind stored rows leaves behind. `strict` keeps every
    /// vision row (a precision-only change does not invalidate them), names the
    /// two encodings it may hold and the remedy, and re-encodes nothing;
    /// `images=reembed` re-encodes only the rows whose hash names another
    /// precision, skips the rest, and re-pins precision and space, after which
    /// `images=reembed` takes its fast path.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_unifies_a_graph_encoded_at_two_precisions() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        let old_bytes = [0x89u8, b'P', b'N', b'G'];
        let new_bytes = [1u8, 2, 3];
        add_image_full(
            &router,
            "imgv-old",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            &crate::image_ingest::vision_hash(VISION_MODEL, "fp16", &old_bytes),
            9.0,
            &old_bytes,
        );
        add_image_full(
            &router,
            "imgv-new",
            "vision-onnx",
            "a chart of costs",
            "costs chart",
            &crate::image_ingest::vision_hash(VISION_MODEL, "fp32", &new_bytes),
            7.0,
            &new_bytes,
        );
        // The pins of the lane that encoded `imgv-old`.
        pin_image(
            &router,
            VISION_MODEL,
            16,
            "test/text-new",
            "vision-space-old",
        );
        let calls = install_vision_at(
            &router,
            Some("test/text-new"),
            Some("vision-space-new"),
            "fp32",
            None,
        );

        // `strict` never re-encodes a vision row, and a precision-only change
        // keeps them valid: a caption-only plan that names the two encodings
        // the graph may hold, with no refusal.
        let strict = router
            .call("reembed", &dry_run_params())
            .expect("strict dry run");
        assert_eq!(strict["images"]["plan"], "captions_only");
        assert_eq!(strict["images"]["vision"], 2);
        assert_eq!(strict["images"]["caption"], 0);
        assert!(
            strict["images"].get("reason").is_none(),
            "strict does not refuse: {strict}"
        );
        assert_eq!(
            strict["images"]["vision_encoding"]["pinned_precision"],
            "fp16"
        );
        assert_eq!(
            strict["images"]["vision_encoding"]["configured_precision"],
            "fp32"
        );
        assert!(
            strict["images"]["note"]
                .as_str()
                .is_some_and(|note| note.contains("`okf reembed --images reembed`")),
            "the strict report names the remedy: {strict}"
        );

        // The `images=reembed` fast path is keyed on the pinned precision, so
        // it is skipped: the lane did not encode every stored row.
        let dry = router
            .call("reembed", &reembed_params(true))
            .expect("dry run");
        assert_eq!(dry["images"]["plan"], "vision", "no fast path here");
        assert_eq!(dry["images"]["vision"], 2);
        assert_eq!(dry["images"]["vision_model"], VISION_MODEL);
        assert_eq!(dry["images"]["paired"], Json::Bool(true));
        assert_eq!(dry["images"]["vision_identity"], "resolved");
        assert_eq!(
            calls.load(Ordering::Acquire),
            0,
            "a dry run encodes nothing"
        );

        let report = router
            .call("reembed", &reembed_params(false))
            .expect("reembed");
        assert_eq!(
            report["reembedded"]["images_vision"], 1,
            "only the fp16 row was re-encoded"
        );
        assert_eq!(
            report["images"]["vision_skipped"], 1,
            "the fp32 row already carries this lane's hash"
        );
        assert_eq!(calls.load(Ordering::Acquire), 1);

        let old = image_row(&router, "imgv-old");
        assert_eq!(old.vector, stub_vision_vector(&old_bytes));
        assert_eq!(
            old.hash,
            crate::image_ingest::vision_hash(VISION_MODEL, "fp32", &old_bytes)
        );
        let kept = image_row(&router, "imgv-new");
        assert_eq!(
            kept.vector,
            vec![7.0; REEMBED_DIM as usize],
            "a row this lane wrote was not encoded again"
        );
        assert_eq!(
            kept.hash,
            crate::image_ingest::vision_hash(VISION_MODEL, "fp32", &new_bytes)
        );
        // One precision and one space again.
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            Some(32)
        );
        assert_eq!(
            router.store.meta_text("embedding_image_space").unwrap(),
            Some("vision-space-new".into())
        );
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some(VISION_MODEL.into())
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_partner")
                .unwrap(),
            Some("test/text-new".into())
        );
        assert_eq!(
            report["pins_after"]["image"]["pinned_precision"], "fp32",
            "the report shows the graph's pins are one precision again"
        );

        // Unified: `images=reembed` now takes the fast path, and `strict` is
        // still a caption-only plan.
        let after = router
            .call("reembed", &reembed_params(true))
            .expect("dry run after");
        assert_eq!(after["images"]["plan"], "captions_only");
        let after_strict = router
            .call("reembed", &dry_run_params())
            .expect("strict dry run after");
        assert_eq!(after_strict["images"]["plan"], "captions_only");
        assert!(
            after_strict["images"].get("vision_encoding").is_none(),
            "one encoding again: {after_strict}"
        );
        assert_eq!(calls.load(Ordering::Acquire), 1, "nothing else was encoded");
    }

    /// A graph whose pins are one precision and whose configured lane is
    /// another (same model, paired) may hold vision rows at both. `strict`
    /// plans `captions_only` and re-encodes nothing, so its report names the two
    /// sides and the remedy — on a dry run and a real run alike — and the stored
    /// vector and the pins are left exactly as they were.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn strict_names_the_two_encodings_a_mixed_graph_may_hold() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        let data = [0x89u8, b'P', b'N', b'G'];
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            &crate::image_ingest::vision_hash(VISION_MODEL, "fp32", &data),
            9.0,
            &data,
        );
        // The pins of the lane that encoded the stored row; the configured lane
        // keeps the model, its text partner and the space family, and lands on
        // fp16 with the space that names it.
        pin_image(
            &router,
            VISION_MODEL,
            32,
            "test/text-new",
            "vision-space-old",
        );
        let calls = install_vision_at(
            &router,
            Some("test/text-new"),
            Some("vision-space-new"),
            "fp16",
            None,
        );

        let dry = router
            .call("reembed", &dry_run_params())
            .expect("strict dry run");
        assert_eq!(dry["images"]["plan"], "captions_only");
        assert_eq!(dry["images"]["vision"], 1);
        let encoding = &dry["images"]["vision_encoding"];
        assert_eq!(encoding["pinned_precision"], "fp32");
        assert_eq!(encoding["configured_precision"], "fp16");
        assert_eq!(encoding["pinned_space"], "vision-space-old");
        assert_eq!(encoding["configured_space"], "vision-space-new");
        let note = dry["images"]["note"].as_str().expect("a note");
        for mention in [
            "fp32",
            "fp16",
            "vision-space-old",
            "vision-space-new",
            "may be at either encoding",
            "`okf reembed --images reembed` re-encodes the ones that differ and re-pins",
        ] {
            assert!(note.contains(mention), "{mention} is missing: {note}");
        }
        assert_eq!(
            calls.load(Ordering::Acquire),
            0,
            "a dry run encodes nothing"
        );

        let report = router.call("reembed", &Map::new()).expect("strict reembed");
        assert_eq!(report["images"]["plan"], "captions_only");
        assert_eq!(
            report["images"]["vision_encoding"], dry["images"]["vision_encoding"],
            "the same block on the real run"
        );
        assert_eq!(report["images"]["note"], dry["images"]["note"]);
        assert_eq!(report["images"]["vision_kept"], 1);
        // Nothing was re-encoded and the pins still describe the stored row.
        let row = image_row(&router, "imgv");
        assert_eq!(row.vector, vec![9.0; REEMBED_DIM as usize]);
        assert_eq!(
            row.hash,
            crate::image_ingest::vision_hash(VISION_MODEL, "fp32", &data)
        );
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            Some(32)
        );
        assert_eq!(
            router.store.meta_text("embedding_image_space").unwrap(),
            Some("vision-space-old".into())
        );
        assert_eq!(
            calls.load(Ordering::Acquire),
            0,
            "strict re-encodes no vision row"
        );
    }

    /// The configured lane landing on the pinned precision and space is not a
    /// state to report: `strict` claims nothing and adds no note.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn strict_says_nothing_when_the_lane_matches_the_pins() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        let data = [0x89u8, b'P', b'N', b'G'];
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            &crate::image_ingest::vision_hash(VISION_MODEL, "fp16", &data),
            9.0,
            &data,
        );
        pin_image(&router, VISION_MODEL, 16, "test/text-new", "vision-space");
        let calls = install_vision_at(
            &router,
            Some("test/text-new"),
            Some("vision-space"),
            "fp16",
            None,
        );

        let dry = router
            .call("reembed", &dry_run_params())
            .expect("strict dry run");
        assert_eq!(dry["images"]["plan"], "captions_only");
        assert!(
            dry["images"].get("vision_encoding").is_none(),
            "one encoding, nothing to report: {dry}"
        );
        assert!(dry["images"].get("note").is_none(), "{dry}");

        let report = router.call("reembed", &Map::new()).expect("strict reembed");
        assert!(
            report["images"].get("vision_encoding").is_none(),
            "{report}"
        );
        assert!(report["images"].get("note").is_none(), "{report}");
        assert_eq!(calls.load(Ordering::Acquire), 0);
    }

    /// A configured lane that names another text model cannot carry the graph
    /// across with `images=reembed` — that op refuses it — so the report's note
    /// names the paired-lane and `images=demote` ways out instead of a command
    /// that would dead-end.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn strict_offers_the_paired_lane_when_the_configured_one_cannot_pair() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        let data = [0x89u8, b'P', b'N', b'G'];
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            &crate::image_ingest::vision_hash(VISION_MODEL, "fp32", &data),
            9.0,
            &data,
        );
        // The stored rows answer the graph's text model, which is what strict
        // reads; the configured lane answers another one.
        pin_image(
            &router,
            VISION_MODEL,
            32,
            "test/text-new",
            "vision-space-old",
        );
        let calls = install_vision_at(
            &router,
            Some("test/text-old"),
            Some("vision-space-new"),
            "fp16",
            None,
        );

        let dry = router
            .call("reembed", &dry_run_params())
            .expect("strict dry run");
        assert_eq!(
            dry["images"]["plan"], "captions_only",
            "strict reads the stored partner, not the configured lane's"
        );
        assert_eq!(
            dry["images"]["vision_encoding"]["configured_precision"],
            "fp16"
        );
        let note = dry["images"]["note"].as_str().expect("a note");
        for mention in [
            "configure a vision model paired with the graph's text model",
            "`okf reembed --images demote`",
        ] {
            assert!(note.contains(mention), "{mention} is missing: {note}");
        }
        assert!(
            !note.contains("re-encodes the ones that differ"),
            "the remedy must be one that runs: {note}"
        );
        assert_eq!(calls.load(Ordering::Acquire), 0);
    }

    /// A vision model switch that keeps the text partner: `strict` still plans
    /// `captions_only` — the stored rows answer the graph's text model — but the
    /// report names the two models and the refusal the next import would make,
    /// with every way out that refusal names. The configured lane lands on the
    /// pinned precision and space, so the model is the only difference there is.
    /// Nothing is re-encoded, and the pins and the stored vector stay as they
    /// were.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn strict_names_a_vision_model_switch_and_the_refusal_it_earns() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut router = reembed_vision_router(dir.path(), 32, "omni");
        let data = [0x89u8, b'P', b'N', b'G'];
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            &crate::image_ingest::vision_hash(VISION_MODEL, "fp16", &data),
            9.0,
            &data,
        );
        // The row carries the pinned lane's hash; another vision model now
        // answers to the same text model, at the same precision and space.
        pin_image(
            &router,
            VISION_MODEL,
            16,
            "test/text-new",
            "vision-space-old",
        );
        let calls = install_vision_at(
            &router,
            Some("test/text-new"),
            Some("vision-space-old"),
            "fp16",
            None,
        );
        router.settings.image_model_id = Some("test/vision-2".into());

        let dry = router
            .call("reembed", &dry_run_params())
            .expect("strict dry run");
        assert_eq!(dry["images"]["plan"], "captions_only", "{dry}");
        assert_eq!(dry["images"]["vision"], 1);
        let encoding = &dry["images"]["vision_encoding"];
        assert_eq!(encoding["pinned_model"], VISION_MODEL);
        assert_eq!(encoding["configured_model"], "test/vision-2");
        assert_eq!(encoding["pinned_precision"], "fp16");
        assert_eq!(encoding["configured_precision"], "fp16");
        assert_eq!(
            encoding["pinned_space"], encoding["configured_space"],
            "the space did not move: the model is the whole difference"
        );
        let note = dry["images"]["note"].as_str().expect("a note");
        for mention in [
            "1 vision row(s) were encoded by 'test/vision-1'",
            "IMAGE_PIN_MISMATCH",
            "`okf reembed --images reembed`: re-encode the 1 vision row(s) with 'test/vision-2'",
            "`okf reembed --images demote`",
            "set embedding.image_model_id back to 'test/vision-1'",
        ] {
            assert!(note.contains(mention), "{mention} is missing: {note}");
        }
        assert!(
            dry["images"].get("reason").is_none(),
            "strict does not refuse: {dry}"
        );
        assert_eq!(
            calls.load(Ordering::Acquire),
            0,
            "a dry run encodes nothing"
        );

        let report = router.call("reembed", &Map::new()).expect("strict reembed");
        assert_eq!(report["images"]["plan"], "captions_only", "{report}");
        assert_eq!(
            report["images"]["vision_encoding"], dry["images"]["vision_encoding"],
            "the same block on the real run"
        );
        assert_eq!(report["images"]["note"], dry["images"]["note"]);
        assert_eq!(report["images"]["vision_kept"], 1);
        let row = image_row(&router, "imgv");
        assert_eq!(row.vector, vec![9.0; REEMBED_DIM as usize]);
        assert_eq!(
            row.hash,
            crate::image_ingest::vision_hash(VISION_MODEL, "fp16", &data)
        );
        // The pins still describe the stored row: strict moved nothing.
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some(VISION_MODEL.into())
        );
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            Some(16)
        );
        assert_eq!(
            router.store.meta_text("embedding_image_space").unwrap(),
            Some("vision-space-old".into())
        );
        assert_eq!(
            calls.load(Ordering::Acquire),
            0,
            "strict re-encodes no vision row"
        );
    }

    /// The same switch with a configured lane that answers another text model:
    /// `images=reembed` would refuse it, so the note keeps the refusal and the
    /// remedies that can run, and never names a command that would dead-end.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn strict_omits_the_reembed_remedy_for_an_unpaired_model_switch() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut router = reembed_vision_router(dir.path(), 32, "omni");
        let data = [0x89u8, b'P', b'N', b'G'];
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            &crate::image_ingest::vision_hash(VISION_MODEL, "fp16", &data),
            9.0,
            &data,
        );
        pin_image(
            &router,
            VISION_MODEL,
            16,
            "test/text-new",
            "vision-space-old",
        );
        let calls = install_vision_at(
            &router,
            Some("test/text-old"),
            Some("vision-space-new"),
            "fp16",
            None,
        );
        router.settings.image_model_id = Some("test/vision-2".into());

        let dry = router
            .call("reembed", &dry_run_params())
            .expect("strict dry run");
        assert_eq!(dry["images"]["plan"], "captions_only", "{dry}");
        let encoding = &dry["images"]["vision_encoding"];
        assert_eq!(encoding["pinned_model"], VISION_MODEL);
        assert_eq!(encoding["configured_model"], "test/vision-2");
        let note = dry["images"]["note"].as_str().expect("a note");
        for mention in [
            "1 vision row(s) were encoded by 'test/vision-1'",
            "IMAGE_PIN_MISMATCH",
            "`okf reembed --images demote`",
            "set embedding.image_model_id back to 'test/vision-1'",
        ] {
            assert!(note.contains(mention), "{mention} is missing: {note}");
        }
        assert!(
            !note.contains("re-encode the 1 vision row(s) with"),
            "reembed refuses this lane, so it is no remedy: {note}"
        );
        assert_eq!(calls.load(Ordering::Acquire), 0);

        let report = router.call("reembed", &Map::new()).expect("strict reembed");
        assert_eq!(report["images"]["plan"], "captions_only", "{report}");
        assert_eq!(report["images"]["note"], dry["images"]["note"]);
        assert_eq!(
            image_row(&router, "imgv").vector,
            vec![9.0; REEMBED_DIM as usize]
        );
        assert_eq!(calls.load(Ordering::Acquire), 0);
    }

    /// A lane only a session could name — `image_precision = auto` on this
    /// device, or an external host — is reported as deferred: no note, no guess,
    /// and no vision session opened to find out.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn strict_defers_a_lane_only_a_session_could_name() {
        for external in [false, true] {
            let dir = tempfile::tempdir().expect("temp dir");
            let mut router = reembed_vision_router(dir.path(), 32, "omni");
            let data = [0x89u8, b'P', b'N', b'G'];
            add_image_full(
                &router,
                "imgv",
                "vision-onnx",
                "a chart of sales",
                "sales chart",
                &crate::image_ingest::vision_hash(VISION_MODEL, "fp32", &data),
                9.0,
                &data,
            );
            pin_image(
                &router,
                VISION_MODEL,
                32,
                "test/text-new",
                "vision-space-old",
            );
            if external {
                router.settings.image_backend = "external".into();
            } else {
                router.settings.image_precision = "auto".into();
            }
            assert!(router.pools.vision.loaded().is_none(), "no lane is loaded");

            let dry = router
                .call("reembed", &dry_run_params())
                .expect("strict dry run");
            assert_eq!(
                dry["images"]["plan"], "captions_only",
                "external={external}"
            );
            assert_eq!(dry["images"]["vision_encoding"], "deferred", "{dry}");
            assert!(dry["images"].get("note").is_none(), "{dry}");
            assert!(
                router.pools.vision.loaded().is_none(),
                "the dry run opened no session"
            );

            let report = router.call("reembed", &Map::new()).expect("strict reembed");
            assert_eq!(report["images"]["vision_encoding"], "deferred", "{report}");
            assert!(report["images"].get("note").is_none(), "{report}");
            assert!(
                router.pools.vision.loaded().is_none(),
                "the real run opened no session either"
            );
            assert_eq!(
                image_row(&router, "imgv").vector,
                vec![9.0; REEMBED_DIM as usize]
            );
        }
    }

    /// A graph that ingests images on the caption route would move the
    /// re-encoded rows back to text, so `images=reembed` refuses first.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_vision_refuses_outside_vision_mode() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "text");
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            "hash-old",
            9.0,
            &[0x89, b'P', b'N', b'G'],
        );
        pin_image(
            &router,
            "test/vision-old",
            16,
            "test/text-old",
            "vision-space-old",
        );
        let calls = install_vision(
            &router,
            Some("test/text-new"),
            Some("vision-space-new"),
            None,
        );

        let dry = router
            .call("reembed", &reembed_params(true))
            .expect("dry run");
        assert_eq!(dry["images"]["plan"], "refuse");
        let reason = dry["images"]["reason"].as_str().expect("a reason");
        assert!(reason.contains("'text'"), "{reason}");
        assert_eq!(
            dry["images"]["options"][0],
            "set mode=optional or mode=omni first, or use images=demote"
        );

        let err = router
            .call("reembed", &reembed_params(false))
            .expect_err("refused");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        assert_eq!(err.fields.get("plan"), Some(&Json::String("refuse".into())));
        assert_eq!(calls.load(Ordering::Acquire), 0);
        let row = image_row(&router, "imgv");
        assert_eq!(row.vector, vec![9.0; REEMBED_DIM as usize]);
        assert_eq!(row.hash, "hash-old");
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some("test/vision-old".into())
        );
    }

    /// The configured lane has to write the new text model's space: a partner
    /// on another model, or no known partner at all, refuses before anything is
    /// re-encoded.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_vision_refuses_an_unpaired_vision_model() {
        for (partner, expected) in [
            (
                Some("test/text-old"),
                "partners 'test/text-old', not 'test/text-new'",
            ),
            (None, "has no known text partner"),
        ] {
            let dir = tempfile::tempdir().expect("temp dir");
            let router = reembed_vision_router(dir.path(), 32, "omni");
            add_image_full(
                &router,
                "imgv",
                "vision-onnx",
                "a chart of sales",
                "sales chart",
                "hash-old",
                9.0,
                &[0x89, b'P', b'N', b'G'],
            );
            pin_image(
                &router,
                "test/vision-old",
                16,
                "test/text-old",
                "vision-space-old",
            );
            router.store.create_search_indexes().expect("indexes");
            let calls = install_vision(&router, partner, Some("vision-space-new"), None);

            let dry = router
                .call("reembed", &reembed_params(true))
                .expect("dry run");
            assert_eq!(dry["images"]["plan"], "refuse", "{partner:?}");
            let reason = dry["images"]["reason"].as_str().expect("a reason");
            assert!(reason.contains(expected), "{reason}");
            let options = dry["images"]["options"].as_array().expect("options");
            assert!(
                options[0]
                    .as_str()
                    .unwrap_or_default()
                    .contains("configure a vision model paired with 'test/text-new'"),
                "{options:?}"
            );
            assert!(options[0]
                .as_str()
                .unwrap_or_default()
                .contains("images=demote"));

            let err = router
                .call("reembed", &reembed_params(false))
                .expect_err("refused");
            assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
            assert_eq!(err.fields.get("plan"), Some(&Json::String("refuse".into())));
            assert_eq!(calls.load(Ordering::Acquire), 0, "nothing was encoded");
            assert_eq!(
                image_state(&router, "imgv").0,
                vec![9.0; REEMBED_DIM as usize]
            );
            assert_eq!(
                router.store.meta_text("embedding_image_space").unwrap(),
                Some("vision-space-old".into()),
                "no pin moved"
            );
            for index in ["concept_embedding", "chunk_embedding", "image_omni_idx"] {
                assert!(has_index(&router, index), "index {index} survived");
            }
        }
    }

    /// A vision row without its bytes can never be re-encoded: the planner
    /// refuses and names the rows instead of demoting them silently.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_vision_refuses_a_row_without_bytes() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        add_image_full(
            &router,
            "img-empty",
            "vision-onnx",
            "a chart of sales",
            "",
            "hash-empty",
            9.0,
            &[],
        );
        add_image_full(
            &router,
            "img-null",
            "vision-onnx",
            "a pie chart",
            "",
            "hash-null",
            7.0,
            &[],
        );
        // An older row can carry no blob at all rather than an empty one.
        router
            .store
            .write(
                "MATCH (i:ImageAsset {id: 'img-null'}) SET i.data = NULL",
                vec![],
            )
            .expect("null the blob");
        add_image_full(
            &router,
            "img-bytes",
            "vision-onnx",
            "a bar chart",
            "",
            "hash-bytes",
            8.0,
            &[1, 2, 3],
        );
        let calls = install_vision(
            &router,
            Some("test/text-new"),
            Some("vision-space-new"),
            None,
        );

        let dry = router
            .call("reembed", &reembed_params(true))
            .expect("dry run");
        assert_eq!(dry["images"]["plan"], "refuse");
        let reason = dry["images"]["reason"].as_str().expect("a reason");
        assert!(reason.contains("2 vision row(s)"), "{reason}");
        assert!(reason.contains("img-empty"), "{reason}");
        assert!(reason.contains("img-null"), "{reason}");
        assert!(!reason.contains("img-bytes"), "{reason}");

        let err = router
            .call("reembed", &reembed_params(false))
            .expect_err("refused");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        assert!(err.message.contains("img-empty"), "{}", err.message);
        assert!(err
            .remedy
            .as_deref()
            .unwrap_or_default()
            .contains("images=demote"));
        assert_eq!(calls.load(Ordering::Acquire), 0);
    }

    /// A cancelled vision reembed leaves the graph resumable: indexes standing,
    /// pins untouched, and the rows it finished are skipped by the rerun.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_cancelled_vision_reembed_resumes_and_pins_last() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 1, "omni");
        let rows = [
            ("img-0", vec![1u8, 1, 1]),
            ("img-1", vec![2, 2, 2]),
            ("img-2", vec![3, 3, 3]),
        ];
        for (id, data) in &rows {
            add_image_full(
                &router,
                id,
                "vision-onnx",
                &format!("caption {id}"),
                "",
                "hash-old",
                9.0,
                data,
            );
        }
        pin_image(
            &router,
            "test/vision-old",
            16,
            "test/text-old",
            "vision-space-old",
        );
        router.store.create_search_indexes().expect("indexes");
        let calls = install_vision(
            &router,
            Some("test/text-new"),
            Some("vision-space-new"),
            None,
        );

        let seen = Arc::new(AtomicBool::new(false));
        let watch = Arc::clone(&seen);
        let control = ReembedControl {
            progress: Some(Arc::new(move |phase: &str, done: usize, _total: usize| {
                if phase == "image_vision" && done >= 1 {
                    watch.store(true, Ordering::Release);
                }
            })),
            cancelled: Some(Arc::new(move || seen.load(Ordering::Acquire))),
        };
        let report = router
            .reembed_with_control(&reembed_params(false), control)
            .expect("cancelled reembed");
        assert_eq!(report["cancelled"], Json::Bool(true));
        assert_eq!(report["resumable"], Json::Bool(true));
        assert_eq!(report["reembedded"]["images_vision"], 1);
        assert_eq!(report["images"]["vision_skipped"], 0);
        assert_eq!(calls.load(Ordering::Acquire), 1);

        for index in ["concept_embedding", "chunk_embedding", "image_omni_idx"] {
            assert!(has_index(&router, index), "index {index} was rebuilt");
        }
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some("test/vision-old".into()),
            "a cancelled run leaves the pins"
        );
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            Some(16)
        );
        let finished = rows
            .iter()
            .filter(|(id, data)| {
                image_row(&router, id).hash
                    == crate::image_ingest::vision_hash(VISION_MODEL, "fp32", data)
            })
            .count();
        assert_eq!(finished, 1, "one row carries the new hash");

        let done = router
            .call("reembed", &reembed_params(false))
            .expect("rerun finishes");
        assert_eq!(done["reembedded"]["images_vision"], 2);
        assert!(
            done["images"]["vision_skipped"]
                .as_u64()
                .unwrap_or_default()
                >= 1,
            "{done}"
        );
        assert_eq!(
            calls.load(Ordering::Acquire),
            3,
            "the finished row is not encoded twice"
        );
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some(VISION_MODEL.into())
        );
        assert_eq!(
            router.store.meta_text("embedding_image_space").unwrap(),
            Some("vision-space-new".into())
        );
        for (id, data) in &rows {
            let row = image_row(&router, id);
            assert_eq!(row.vector, stub_vision_vector(data), "{id}");
            assert_eq!(
                row.hash,
                crate::image_ingest::vision_hash(VISION_MODEL, "fp32", data)
            );
        }
    }

    /// An encode error aborts the run with the asset's id: the rows already
    /// written keep their hash, so removing the asset lets a rerun finish.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn a_failed_vision_row_aborts_the_run_and_resumes() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 1, "omni");
        add_image_full(
            &router,
            "img-a",
            "vision-onnx",
            "a chart of sales",
            "",
            "hash-old",
            9.0,
            &[1, 2, 3],
        );
        add_image_full(
            &router,
            "img-b",
            "vision-onnx",
            "a bar chart",
            "",
            "hash-old",
            8.0,
            &[9, 9, 9],
        );
        pin_image(
            &router,
            "test/vision-old",
            16,
            "test/text-old",
            "vision-space-old",
        );
        router.store.create_search_indexes().expect("indexes");
        let calls = install_vision(
            &router,
            Some("test/text-new"),
            Some("vision-space-new"),
            Some(vec![9, 9, 9]),
        );

        let err = router
            .call("reembed", &reembed_params(false))
            .expect_err("the encoder refuses img-b");
        assert_eq!(err.code, "INTERNAL");
        assert!(err.message.contains("img-b"), "{}", err.message);
        assert_eq!(
            err.fields.get("asset_id"),
            Some(&Json::String("img-b".into()))
        );
        assert_eq!(calls.load(Ordering::Acquire), 2, "img-a, then img-b");
        for index in ["concept_embedding", "chunk_embedding", "image_omni_idx"] {
            assert!(has_index(&router, index), "index {index} was rebuilt");
        }
        assert_eq!(
            image_row(&router, "img-a").hash,
            crate::image_ingest::vision_hash(VISION_MODEL, "fp32", &[1, 2, 3]),
            "the row written before the failure keeps its new hash"
        );
        assert_eq!(image_row(&router, "img-b").hash, "hash-old");
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some("test/vision-old".into()),
            "a failed run leaves the pins"
        );

        router
            .store
            .write("MATCH (i:ImageAsset {id: 'img-b'}) DELETE i", vec![])
            .expect("drop the bad asset");
        let done = router
            .call("reembed", &reembed_params(false))
            .expect("the rerun finishes");
        assert_eq!(done["reembedded"]["images_vision"], 0);
        assert!(
            done["images"]["vision_skipped"]
                .as_u64()
                .unwrap_or_default()
                >= 1,
            "{done}"
        );
        assert_eq!(calls.load(Ordering::Acquire), 2, "the finished row is kept");
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some(VISION_MODEL.into())
        );
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            Some(32)
        );
    }

    /// What the query language can say about a stored blob, for a later step
    /// that may want blob sizes without moving the bytes through Rust.
    #[test]
    fn reembed_image_blobs_are_readable_and_may_be_sized() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router(dir.path(), "test/text-new", 32);
        for (id, bytes) in [
            ("empty", Vec::new()),
            ("bytes", vec![0x89, b'P', b'N', b'G']),
        ] {
            router
                .store
                .write(
                    "CREATE (:ImageAsset {id: $id, caption: 'c', embed_route: 'text', data: $d})",
                    vec![
                        ("id", lbug::Value::String(id.into())),
                        ("d", lbug::Value::Blob(bytes)),
                    ],
                )
                .expect("blob row");
        }
        // Reading the bytes never needs a function: the row carries them.
        let rows = router
            .store
            .query(
                "MATCH (i:ImageAsset) RETURN i.id AS id, i.data AS d ORDER BY i.id",
                vec![],
            )
            .expect("read blobs");
        let stored: Vec<(String, String)> = rows
            .iter()
            .map(|row| {
                (
                    row.get("id")
                        .and_then(Json::as_str)
                        .unwrap_or_default()
                        .into(),
                    row.get("d")
                        .and_then(Json::as_str)
                        .unwrap_or_default()
                        .into(),
                )
            })
            .collect();
        assert_eq!(stored.len(), 2);
        assert_eq!(stored[0].0, "bytes");
        assert!(stored[0].1.starts_with("b'"), "{:?}", stored[0].1);
        assert_eq!(stored[1].1, "b''");

        // `octet_length` sizes a blob in the query language, so a later step
        // can find stored bytes without pulling `data` through Rust
        // (Ladybug 0.23 answers 4 and 0 here; the row read above is the
        // fallback when a build lacks it).
        let sizes: Vec<i64> = router
            .store
            .query(
                "MATCH (i:ImageAsset) RETURN i.id AS id, octet_length(i.data) AS n ORDER BY i.id",
                vec![],
            )
            .expect("octet_length")
            .iter()
            .filter_map(|row| row.get("n").and_then(Json::as_i64))
            .collect();
        assert_eq!(sizes, vec![4, 0], "octet_length sizes a blob");
    }

    /// The router copy of `pin_info` — what the MCP and CLI surfaces return —
    /// lists an image mismatch only while a vision row depends on the pin: with
    /// none, the leftover pin is inert and both lists stay empty.
    #[test]
    fn pin_info_reports_no_image_mismatch_without_a_vision_row() {
        for mode in ["omni", "text"] {
            let dir = tempfile::tempdir().expect("temp dir");
            let router = reembed_router_mode(dir.path(), "test/text-new", 32, mode);
            pin_image(
                &router,
                "acme/vision-old",
                16,
                "test/text-old",
                "acme-space-old",
            );
            let info = router.pin_info().expect("pin info");
            assert_eq!(
                info["image"]["pinned_model"], "acme/vision-old",
                "{mode}: the pin stays readable"
            );
            assert_eq!(
                info["image_mismatch"],
                Json::Array(Vec::new()),
                "{mode}: no vision row gives the pin nothing to enforce"
            );
            assert_eq!(info["mismatch"], Json::Array(Vec::new()), "{mode}");

            add_image_full(
                &router,
                "imgv",
                "vision-onnx",
                "a chart of sales",
                "sales chart",
                "hash-old",
                9.0,
                &[0x89, b'P', b'N', b'G'],
            );
            let info = router.pin_info().expect("pin info");
            assert_eq!(
                info["image_mismatch"],
                serde_json::json!(["model_id"]),
                "{mode}: the row holds a vector from the pin"
            );
            assert_eq!(
                info["mismatch"],
                serde_json::json!(["image_model_id"]),
                "{mode}: the router copies the image mismatch into its list"
            );
        }
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn pin_info_preserves_full_image_mismatch_diagnostics() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        let data = [0x89u8, b'P', b'N', b'G'];
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            "hash-old",
            9.0,
            &data,
        );
        pin_image(
            &router,
            "test/vision-old",
            16,
            "test/text-old",
            "vision-space-old",
        );
        router
            .store()
            .set_meta_text("embedding_image_text_space", "text-space-old")
            .expect("text space pin");
        router.pools.vision.preload(Arc::new(StubVision {
            partner: Some("test/text-new".into()),
            space: Some("vision-space-new".into()),
            text_space: Some("text-space-new".into()),
            precision: "fp32",
            calls: Arc::new(AtomicUsize::new(0)),
            refuse: None,
        }));
        let info = router.pin_info().expect("pin info");
        assert_eq!(
            info["image_mismatch"],
            serde_json::json!([
                "model_id",
                "precision",
                "space",
                "text_partner",
                "text_space"
            ])
        );
        assert_eq!(
            info["mismatch"],
            serde_json::json!([
                "image_model_id",
                "image_precision",
                "image_space",
                "image_text_partner",
                "image_text_space"
            ])
        );
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_vision_batches_stale_rows_via_encode_images() {
        #[derive(Debug)]
        struct BatchRecordingVision {
            batch_sizes: Arc<std::sync::Mutex<Vec<usize>>>,
            single_calls: Arc<AtomicUsize>,
        }

        impl crate::embed::VisionEncoder for BatchRecordingVision {
            fn encode_image(&self, data: &[u8]) -> Result<Vec<f32>> {
                self.single_calls.fetch_add(1, Ordering::AcqRel);
                Ok(stub_vision_vector(data))
            }
            fn encode_images(&self, items: &[&[u8]]) -> Result<Vec<Vec<f32>>> {
                self.batch_sizes.lock().unwrap().push(items.len());
                Ok(items.iter().map(|data| stub_vision_vector(data)).collect())
            }
            fn model_id(&self) -> &str {
                VISION_MODEL
            }
            fn dim(&self) -> usize {
                REEMBED_DIM as usize
            }
            fn used_cuda(&self) -> bool {
                false
            }
            fn precision(&self) -> &str {
                "fp32"
            }
            fn space(&self) -> Option<String> {
                Some("vision-space-new".into())
            }
            fn text_partner(&self) -> Option<&str> {
                Some("test/text-new")
            }
        }

        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        let fresh_bytes = [7u8, 7, 7];
        let fresh_hash = crate::image_ingest::vision_hash(VISION_MODEL, "fp32", &fresh_bytes);
        add_image_full(
            &router,
            "img-fresh",
            "vision-onnx",
            "fresh image",
            "",
            &fresh_hash,
            9.0,
            &fresh_bytes,
        );
        for (id, data) in [
            ("img-1", [1u8, 2, 3]),
            ("img-2", [4u8, 5, 6]),
            ("img-3", [8u8, 9, 10]),
        ] {
            add_image_full(
                &router,
                id,
                "vision-onnx",
                "stale image",
                "",
                "hash-old",
                9.0,
                &data,
            );
        }
        pin_image(
            &router,
            "test/vision-old",
            16,
            "test/text-old",
            "vision-space-old",
        );
        let batch_sizes = Arc::new(std::sync::Mutex::new(Vec::new()));
        let single_calls = Arc::new(AtomicUsize::new(0));
        router.pools.vision.preload(Arc::new(BatchRecordingVision {
            batch_sizes: Arc::clone(&batch_sizes),
            single_calls: Arc::clone(&single_calls),
        }));

        let report = router
            .call("reembed", &reembed_params(false))
            .expect("batched vision reembed");
        assert_eq!(report["reembedded"]["images_vision"], 3);
        assert_eq!(report["images"]["vision_skipped"], 1);
        assert_eq!(*batch_sizes.lock().unwrap(), vec![3]);
        assert_eq!(single_calls.load(Ordering::Acquire), 0);
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_vision_external_unavailable_keeps_remedy_and_no_batch_asset_id() {
        #[derive(Debug)]
        struct OutageVision;

        impl crate::embed::VisionEncoder for OutageVision {
            fn encode_image(&self, _data: &[u8]) -> Result<Vec<f32>> {
                Err(OkfError::new("EXTERNAL_UNAVAILABLE", "vision host down")
                    .field("endpoint", Json::String("http://127.0.0.1:8932".into()))
                    .remedy("start the vision host"))
            }
            fn encode_images(&self, _items: &[&[u8]]) -> Result<Vec<Vec<f32>>> {
                Err(OkfError::new("EXTERNAL_UNAVAILABLE", "vision host down")
                    .field("endpoint", Json::String("http://127.0.0.1:8932".into()))
                    .remedy("start the vision host"))
            }
            fn model_id(&self) -> &str {
                VISION_MODEL
            }
            fn dim(&self) -> usize {
                REEMBED_DIM as usize
            }
            fn used_cuda(&self) -> bool {
                false
            }
            fn precision(&self) -> &str {
                "fp32"
            }
            fn space(&self) -> Option<String> {
                Some("vision-space-new".into())
            }
            fn text_partner(&self) -> Option<&str> {
                Some("test/text-new")
            }
        }

        // Batch outage (2 stale rows): no asset_id attribution, original remedy kept.
        let batch_dir = tempfile::tempdir().expect("temp dir");
        let batch_router = reembed_vision_router(batch_dir.path(), 32, "omni");
        for (id, data) in [("img-1", [1u8, 2, 3]), ("img-2", [4u8, 5, 6])] {
            add_image_full(
                &batch_router,
                id,
                "vision-onnx",
                "stale",
                "",
                "hash-old",
                9.0,
                &data,
            );
        }
        pin_image(
            &batch_router,
            "test/vision-old",
            16,
            "test/text-old",
            "vision-space-old",
        );
        batch_router.pools.vision.preload(Arc::new(OutageVision));
        let err = batch_router
            .call("reembed", &reembed_params(false))
            .expect_err("batch outage must fail");
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE");
        assert_eq!(err.op.as_deref(), Some("reembed"));
        assert!(!err.fields.contains_key("asset_id"), "{:?}", err.fields);
        assert_eq!(
            err.fields.get("endpoint"),
            Some(&Json::String("http://127.0.0.1:8932".into()))
        );
        assert_eq!(err.remedy.as_deref(), Some("start the vision host"));
        assert!(!err.message.contains("asset '"), "{}", err.message);

        // Single-row outage: original remedy kept rather than overwritten with demote text.
        let single_dir = tempfile::tempdir().expect("temp dir");
        let single_router = reembed_vision_router(single_dir.path(), 32, "omni");
        add_image_full(
            &single_router,
            "img-only",
            "vision-onnx",
            "stale",
            "",
            "hash-old",
            9.0,
            &[1u8, 2, 3],
        );
        pin_image(
            &single_router,
            "test/vision-old",
            16,
            "test/text-old",
            "vision-space-old",
        );
        single_router.pools.vision.preload(Arc::new(OutageVision));
        let err = single_router
            .call("reembed", &reembed_params(false))
            .expect_err("single outage must fail");
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE");
        assert_eq!(err.op.as_deref(), Some("reembed"));
        assert!(!err.fields.contains_key("asset_id"), "{:?}", err.fields);
        assert_eq!(err.remedy.as_deref(), Some("start the vision host"));
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_vision_falls_back_per_row_and_attributes_failing_asset() {
        #[derive(Debug)]
        struct FallbackVision {
            bad_bytes: Vec<u8>,
            batch_calls: Arc<AtomicUsize>,
        }

        impl crate::embed::VisionEncoder for FallbackVision {
            fn encode_image(&self, data: &[u8]) -> Result<Vec<f32>> {
                if data == self.bad_bytes.as_slice() {
                    Err(OkfError::new("INTERNAL", "corrupt image payload"))
                } else {
                    Ok(stub_vision_vector(data))
                }
            }
            fn encode_images(&self, _items: &[&[u8]]) -> Result<Vec<Vec<f32>>> {
                self.batch_calls.fetch_add(1, Ordering::AcqRel);
                Err(OkfError::new("INTERNAL", "batch failed on bad row"))
            }
            fn model_id(&self) -> &str {
                VISION_MODEL
            }
            fn dim(&self) -> usize {
                REEMBED_DIM as usize
            }
            fn used_cuda(&self) -> bool {
                false
            }
            fn precision(&self) -> &str {
                "fp32"
            }
            fn space(&self) -> Option<String> {
                Some("vision-space-new".into())
            }
            fn text_partner(&self) -> Option<&str> {
                Some("test/text-new")
            }
        }

        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        let good_bytes = [1u8, 2, 3];
        let bad_bytes = [9u8, 9, 9];
        add_image_full(
            &router,
            "img-1",
            "vision-onnx",
            "good",
            "",
            "hash-old",
            9.0,
            &good_bytes,
        );
        add_image_full(
            &router,
            "img-2",
            "vision-onnx",
            "bad",
            "",
            "hash-old",
            9.0,
            &bad_bytes,
        );
        pin_image(
            &router,
            "test/vision-old",
            16,
            "test/text-old",
            "vision-space-old",
        );
        let batch_calls = Arc::new(AtomicUsize::new(0));
        router.pools.vision.preload(Arc::new(FallbackVision {
            bad_bytes: bad_bytes.to_vec(),
            batch_calls: Arc::clone(&batch_calls),
        }));

        let err = router
            .call("reembed", &reembed_params(false))
            .expect_err("corrupt row must fail with attribution");
        assert_eq!(batch_calls.load(Ordering::Acquire), 1);
        assert_eq!(err.code, "INTERNAL");
        assert_eq!(err.op.as_deref(), Some("reembed"));
        assert_eq!(
            err.fields.get("asset_id"),
            Some(&Json::String("img-2".into()))
        );
        assert!(err.message.contains("asset 'img-2'"), "{}", err.message);

        // Healthy row img-1 was written before img-2 failed.
        let expected_hash = crate::image_ingest::vision_hash(VISION_MODEL, "fp32", &good_bytes);
        let rows = router
            .store()
            .query(
                "MATCH (i:ImageAsset) WHERE i.id = 'img-1' RETURN i.content_hash AS content_hash",
                vec![],
            )
            .expect("query img-1");
        assert_eq!(rows[0]["content_hash"], Json::String(expected_hash));
    }

    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_vision_rejects_mismatched_batch_vector_count() {
        #[derive(Debug)]
        struct ShortBatchVision {
            single_calls: Arc<AtomicUsize>,
        }

        impl crate::embed::VisionEncoder for ShortBatchVision {
            fn encode_image(&self, data: &[u8]) -> Result<Vec<f32>> {
                self.single_calls.fetch_add(1, Ordering::AcqRel);
                Ok(stub_vision_vector(data))
            }
            fn encode_images(&self, items: &[&[u8]]) -> Result<Vec<Vec<f32>>> {
                Ok(vec![stub_vision_vector(items[0])])
            }
            fn model_id(&self) -> &str {
                VISION_MODEL
            }
            fn dim(&self) -> usize {
                REEMBED_DIM as usize
            }
            fn used_cuda(&self) -> bool {
                false
            }
            fn precision(&self) -> &str {
                "fp32"
            }
            fn space(&self) -> Option<String> {
                Some("vision-space-new".into())
            }
            fn text_partner(&self) -> Option<&str> {
                Some("test/text-new")
            }
        }

        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_vision_router(dir.path(), 32, "omni");
        for (id, data) in [("img-1", [1u8, 2, 3]), ("img-2", [4u8, 5, 6])] {
            add_image_full(
                &router,
                id,
                "vision-onnx",
                "stale",
                "",
                "hash-old",
                9.0,
                &data,
            );
        }
        pin_image(
            &router,
            "test/vision-old",
            16,
            "test/text-old",
            "vision-space-old",
        );
        let single_calls = Arc::new(AtomicUsize::new(0));
        router.pools.vision.preload(Arc::new(ShortBatchVision {
            single_calls: Arc::clone(&single_calls),
        }));

        let err = router
            .call("reembed", &reembed_params(false))
            .expect_err("short batch must fail");
        assert_eq!(err.code, "INTERNAL");
        assert_eq!(err.op.as_deref(), Some("reembed"));
        assert!(
            err.message.contains("returned 1 embeddings for 2 images"),
            "{}",
            err.message
        );
        assert_eq!(
            single_calls.load(Ordering::Acquire),
            0,
            "mismatched batch count must not fall back per row"
        );
    }

    /// A graph whose vision lane is an external host, for `images=reembed`. No
    /// host is preloaded and the configured address is unreachable, so anything
    /// that opened the lane would fail instead of quietly passing.
    #[cfg(any(feature = "vision", feature = "external"))]
    fn reembed_external_router(dir: &Path) -> Router {
        let settings = Settings {
            db_path: dir.join("graph.db").to_string_lossy().into_owned(),
            embedding_dim: REEMBED_DIM,
            model_id: "test/text-new".into(),
            batch_size: 32,
            mode: "omni".into(),
            image_backend: "external".into(),
            image_endpoint_url: "http://127.0.0.1:9".into(),
            ..Settings::default()
        };
        let router = Router::open(&settings).expect("router");
        router.preload_embedder(Arc::new(StubTextEngine {
            model_id: "test/text-new".into(),
            space: Some(engine_space("test/text-new")),
        }));
        router
    }

    /// `images=reembed` with an external vision host, in the order a run meets
    /// it: a host names itself only over HTTP, so a dry run reports the
    /// identity as `deferred` and loads nothing, and the real run that follows
    /// re-encodes the rows with the host and pins what the host declares —
    /// never what the settings guessed.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_vision_defers_an_external_host_then_follows_it() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_external_router(dir.path());
        let data = vec![0x89u8, b'P', b'N', b'G'];
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            "hash-old",
            9.0,
            &data,
        );
        pin_image(
            &router,
            "acme/vision-old",
            32,
            "test/text-new",
            "acme-space-old",
        );

        // A dry run first: the host is unreachable and nothing is preloaded, so
        // opening the lane would fail — and a dry run must not open it anyway.
        let dry = router
            .call("reembed", &reembed_params(true))
            .expect("dry run");
        assert_eq!(dry["images"]["plan"], "vision");
        assert_eq!(dry["images"]["vision"], 1);
        assert_eq!(dry["images"]["vision_missing_blob"], 0);
        assert_eq!(
            dry["images"]["vision_model"],
            Json::Null,
            "only an open host names its model"
        );
        assert_eq!(
            dry["images"]["paired"],
            Json::Null,
            "the partner is the host's to declare"
        );
        assert_eq!(dry["images"]["vision_identity"], "deferred");
        assert!(
            !router.pools.vision.is_loaded(),
            "a dry run never opens the vision lane"
        );
        assert_eq!(
            image_row(&router, "imgv").vector,
            vec![9.0; REEMBED_DIM as usize],
            "a dry run plans only"
        );
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some("acme/vision-old".into()),
            "a dry run writes no pin"
        );

        // The host the dry run could not see: it names this graph's text model
        // as its partner and a space of its own.
        let calls = install_vision_at(
            &router,
            Some("test/text-new"),
            Some("acme-vision-space"),
            "fp16",
            None,
        );
        let report = router
            .call("reembed", &reembed_params(false))
            .expect("reembed");
        assert_eq!(report["images"]["plan"], "vision");
        assert_eq!(report["reembedded"]["images_vision"], 1);
        assert_eq!(calls.load(Ordering::Acquire), 1, "the host encoded the row");
        let row = image_row(&router, "imgv");
        assert_eq!(row.route, "vision-onnx");
        assert_eq!(
            row.vector,
            stub_vision_vector(&data),
            "the host's marker vector is what the graph holds"
        );
        assert_eq!(
            row.hash,
            crate::image_ingest::vision_hash(VISION_MODEL, "fp16", &data),
            "the hash names the host's model and precision"
        );
        // Pin after pin, the group names the host: its model (not the one the
        // settings would have defaulted to), the precision it reports, the
        // space it serves and the partner it declared.
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some(VISION_MODEL.into())
        );
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            Some(16)
        );
        assert_eq!(
            router.store.meta_text("embedding_image_space").unwrap(),
            Some("acme-vision-space".into())
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_partner")
                .unwrap(),
            Some("test/text-new".into())
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_space")
                .unwrap(),
            Some(engine_space("test/text-new"))
        );
    }

    /// An external host that declares another text model answers no query this
    /// graph asks: the plan refuses and names the partner, and a real run
    /// writes neither a row nor a pin.
    #[cfg(any(feature = "vision", feature = "external"))]
    #[test]
    fn reembed_vision_refuses_an_external_host_declaring_another_partner() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_external_router(dir.path());
        add_image_full(
            &router,
            "imgv",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            "hash-old",
            9.0,
            &[0x89, b'P', b'N', b'G'],
        );
        pin_image(
            &router,
            "acme/vision-old",
            32,
            "test/text-new",
            "acme-space-old",
        );
        let (before_vector, before_hash) = image_state(&router, "imgv");
        let calls = install_vision(
            &router,
            Some("test/text-other"),
            Some("acme-vision-space"),
            None,
        );

        let dry = router
            .call("reembed", &reembed_params(true))
            .expect("dry run");
        assert_eq!(dry["images"]["plan"], "refuse");
        let reason = dry["images"]["reason"].as_str().expect("reason");
        assert!(reason.contains("test/text-other"), "{reason}");
        assert!(reason.contains("test/text-new"), "{reason}");

        let err = router
            .call("reembed", &reembed_params(false))
            .expect_err("a foreign partner is refused");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        assert!(err.message.contains("test/text-other"), "{}", err.message);
        assert_eq!(
            calls.load(Ordering::Acquire),
            0,
            "a refused lane encodes nothing"
        );
        assert_eq!(
            image_state(&router, "imgv"),
            (before_vector, before_hash),
            "the row keeps its vector and hash"
        );
        assert_eq!(
            router.store.meta_text("embedding_image_model").unwrap(),
            Some("acme/vision-old".into())
        );
        assert_eq!(
            router.store.meta_int("embedding_image_precision").unwrap(),
            Some(32)
        );
        assert_eq!(
            router.store.meta_text("embedding_image_space").unwrap(),
            Some("acme-space-old".into())
        );
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_text_partner")
                .unwrap(),
            Some("test/text-new".into())
        );
    }

    /// `doctor --fix` is where a graph that already leaked gets its rows back:
    /// an image row no concept links is the same family as the orphan delta row
    /// the op already clears. The pins that described its vector go with the
    /// last vision row, and the result keeps exactly the shape the recorded
    /// contract fixture pins — the count is logged, not returned.
    #[test]
    fn doctor_fix_sweeps_an_image_row_no_concept_links() {
        let dir = tempfile::tempdir().expect("temp dir");
        let settings = Settings {
            db_path: dir.path().join("doctor.db").to_string_lossy().into_owned(),
            embedding_dim: REEMBED_DIM,
            ..Settings::default()
        };
        let router = Router::open(&settings).expect("router");
        router
            .store
            .write("CREATE (:Concept {id: 'notes/a'})", vec![])
            .expect("concept");
        add_image_full(
            &router,
            "leaked",
            "vision-onnx",
            "a chart of sales",
            "sales chart",
            "hash-leaked",
            1.0,
            &[0x89u8, b'P', b'N', b'G'],
        );
        pin_image(
            &router,
            "acme/vision-old",
            32,
            "test/text-new",
            "acme-space-old",
        );

        let fixed = router.doctor_fix().expect("doctor fix");

        assert_eq!(router.store.count_image_assets().expect("assets"), 0);
        assert_eq!(
            router
                .store
                .meta_text("embedding_image_model")
                .expect("pin"),
            None,
            "the swept row held the graph's only vision vector"
        );
        let mut keys: Vec<&str> = fixed
            .as_object()
            .expect("fixed is an object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "cleared_dir_hashes",
                "cleared_orphan_hashes",
                "normalized_timestamps",
                "repaired_links",
                "skipped_reviewed",
            ],
            "the recorded contract fixture pins this result shape"
        );
    }

    fn call_json(router: &Router, op: &str, params: Json) -> Result<Json> {
        let map = params.as_object().cloned().expect("an object");
        router.call(op, &map)
    }

    fn row_ids(rows: &Json) -> Vec<String> {
        let mut ids: Vec<String> = rows
            .as_array()
            .expect("rows")
            .iter()
            .map(|row| row["id"].as_str().expect("id").to_string())
            .collect();
        ids.sort();
        ids
    }

    /// One node of every label and one edge of every relationship the walk
    /// names, all around concept `a`.
    fn walk_router(dir: &Path) -> Router {
        let router = image_search_router(dir);
        for cypher in [
            "CREATE (:Directory {id: 'top'})",
            "CREATE (:Directory {id: 'top/sub'})",
            "CREATE (:Concept {id: 'a', type: 'note', title: 'A'})",
            "CREATE (:Concept {id: 'b', type: 'note', title: 'B'})",
            "CREATE (:Concept {id: 'c', type: 'note', title: 'C'})",
            "CREATE (:Concept {id: 'd', type: 'note', title: 'D'})",
            "CREATE (:Chunk {id: 'a#0', parent_doc_id: 'a'})",
            "CREATE (:ImageAsset {id: 'img'})",
            "MATCH (p:Directory {id: 'top'}), (s:Directory {id: 'top/sub'}) \
             CREATE (p)-[:CONTAINS]->(s)",
            "MATCH (p:Directory {id: 'top'}), (c:Concept {id: 'a'}) CREATE (p)-[:CONTAINS]->(c)",
            "MATCH (p:Directory {id: 'top/sub'}), (c:Concept {id: 'd'}) \
             CREATE (p)-[:CONTAINS]->(c)",
            "MATCH (a:Concept {id: 'a'}), (b:Concept {id: 'b'}) \
             CREATE (a)-[:LINKS_TO {kind: 'mention'}]->(b)",
            "MATCH (b:Concept {id: 'b'}), (c:Concept {id: 'c'}) \
             CREATE (b)-[:LINKS_TO {kind: 'related'}]->(c)",
            "MATCH (a:Concept {id: 'a'}), (k:Chunk {id: 'a#0'}) CREATE (a)-[:PART_OF]->(k)",
            "MATCH (c:Concept {id: 'a'}), (i:ImageAsset {id: 'img'}) \
             CREATE (c)-[:INCLUDES_ASSET]->(i)",
            "MATCH (c:Concept {id: 'd'}), (i:ImageAsset {id: 'img'}) \
             CREATE (c)-[:INCLUDES_ASSET]->(i)",
        ] {
            router.store.write(cypher, vec![]).expect(cypher);
        }
        router
    }

    /// `relationship` picks the edges a walk follows, for every direction and
    /// depth, with and without `link_kinds`.
    #[test]
    fn traverse_follows_only_the_named_relationship() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = walk_router(dir.path());
        let walk = |params: Json| row_ids(&call_json(&router, "traverse", params).expect("walk"));
        let none: [&str; 0] = [];

        // The default is CONTAINS: a concept contains nothing.
        assert_eq!(walk(serde_json::json!({"start_id": "a"})), none);
        assert_eq!(
            walk(serde_json::json!({"start_id": "a", "direction": "BOTH"})),
            none
        );
        assert_eq!(walk(serde_json::json!({"start_id": "top"})), ["a"]);
        assert_eq!(
            walk(serde_json::json!({"start_id": "top", "depth": 2})),
            ["a", "d"]
        );

        let links = |start: &str, direction: &str, depth: i64| {
            walk(serde_json::json!({
                "start_id": start, "relationship": "LINKS_TO",
                "direction": direction, "depth": depth,
            }))
        };
        assert_eq!(links("a", "OUTGOING", 1), ["b"]);
        assert_eq!(links("a", "OUTGOING", 2), ["b", "c"]);
        assert_eq!(links("c", "INCOMING", 1), ["b"]);
        assert_eq!(links("c", "INCOMING", 2), ["a", "b"]);
        assert_eq!(links("b", "BOTH", 1), ["a", "c"]);
        assert_eq!(links("d", "BOTH", 2), none);

        assert_eq!(
            walk(serde_json::json!({"start_id": "a", "relationship": "PART_OF"})),
            ["a#0"]
        );
        assert_eq!(
            walk(serde_json::json!({"start_id": "a", "relationship": "INCLUDES_ASSET"})),
            ["img"]
        );
        assert_eq!(
            walk(serde_json::json!({
                "start_id": "a", "relationship": "LINKS_TO", "depth": 2,
                "link_kinds": ["mention"],
            })),
            ["b"]
        );
        let kinds = |start: &str, direction: &str, kinds: &[&str]| {
            walk(serde_json::json!({
                "start_id": start, "relationship": "LINKS_TO", "direction": direction,
                "depth": 2, "link_kinds": kinds,
            }))
        };
        assert_eq!(kinds("a", "OUTGOING", &["mention", "related"]), ["b", "c"]);
        assert_eq!(kinds("c", "INCOMING", &["mention", "related"]), ["a", "b"]);
        assert_eq!(kinds("c", "INCOMING", &["mention"]), none);
        // As without `link_kinds`, a walk may come back to where it began.
        assert_eq!(kinds("a", "BOTH", &["mention"]), ["a", "b"]);
        assert_eq!(links("a", "BOTH", 2), ["a", "b", "c"]);
    }

    /// The name is written into the query text, so the store refuses any other.
    #[test]
    fn traverse_refuses_an_unknown_relationship() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = walk_router(dir.path());
        for name in [
            "",
            "links_to",
            "LINKS_TO|CONTAINS",
            "CONTAINS*1..5]->() RETURN 1 //",
        ] {
            let err = router
                .store
                .traverse("a", name, "OUTGOING", 1, None, None)
                .expect_err("refused");
            assert_eq!(err.code, "BAD_VALUE", "{name}");
        }
    }

    /// Path mode names no relationship, so it still crosses all of them.
    #[test]
    fn traverse_path_still_crosses_every_relationship() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = walk_router(dir.path());
        let path = call_json(
            &router,
            "traverse",
            serde_json::json!({"start_id": "c", "target": "d"}),
        )
        .expect("path");
        let ids: Vec<&str> = path
            .as_array()
            .expect("path")
            .iter()
            .filter_map(|row| row["id"].as_str())
            .collect();
        // Through the image both a and d include.
        assert_eq!(ids, ["c", "b", "a", "img", "d"]);
    }

    /// Fails the test when anything asks it for a vector.
    #[derive(Debug)]
    struct NoEmbedding;

    impl Embedder for NoEmbedding {
        fn encode(&self, _text: &str, _task: Task) -> Result<Vec<f32>> {
            panic!("the embedder was called");
        }
        fn encode_many(&self, _texts: &[String], _task: Task) -> Result<Vec<Vec<f32>>> {
            panic!("the embedder was called");
        }
        fn count_tokens(&self, text: &str) -> Result<usize> {
            Ok(text.split_whitespace().count())
        }
        fn dim(&self) -> usize {
            REEMBED_DIM as usize
        }
        fn model_id(&self) -> &str {
            "test/none"
        }
        fn used_cuda(&self) -> bool {
            false
        }
        fn precision(&self) -> &str {
            "fp32"
        }
        fn max_len(&self) -> usize {
            512
        }
    }

    /// Three concepts with one chunk each. `word` alone holds the query word;
    /// `near` sits on the query vector, `mid` half way, `word` at right angles.
    fn signal_router(dir: &Path) -> Router {
        let router = image_search_router(dir);
        router.preload_embedder(Arc::new(NoEmbedding));
        for (id, text, cos) in [
            ("near", "plain words", 1.0),
            ("mid", "other words", 0.5),
            ("word", "zebra zebra", 0.0),
        ] {
            for cypher in [
                format!(
                    "CREATE (:Concept {{id: '{id}', type: 'note', title: 'Note {id}', \
                     description: '{text}', body: '{text}'}})"
                ),
                format!(
                    "CREATE (:Chunk {{id: '{id}#0', parent_doc_id: '{id}', chunk_index: 0, \
                     chunk_text: '{text}'}})"
                ),
                format!(
                    "MATCH (c:Concept {{id: '{id}'}}), (k:Chunk {{id: '{id}#0'}}) \
                     CREATE (c)-[:PART_OF]->(k)"
                ),
            ] {
                router.store.write(&cypher, vec![]).expect("row");
            }
            router
                .store
                .set_reembedded_vector("concept", id, &image_vector_at(cos))
                .expect("concept vector");
            router
                .store
                .set_reembedded_vector("chunk", &format!("{id}#0"), &image_vector_at(cos))
                .expect("chunk vector");
        }
        router.store.create_search_indexes().expect("indexes");
        router
    }

    fn ranked(router: &Router, mut params: Json) -> Vec<String> {
        params["query"] = Json::from("zebra");
        call_json(router, "search", params)
            .expect("search")
            .as_array()
            .expect("rows")
            .iter()
            .map(|row| {
                row["parent_doc_id"]
                    .as_str()
                    .or_else(|| row["id"].as_str())
                    .expect("id")
                    .to_string()
            })
            .collect()
    }

    #[test]
    fn keyword_retrieval_needs_no_embedder() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = signal_router(dir.path());
        for extra in [
            serde_json::json!({}),
            serde_json::json!({"target": "chunks"}),
            serde_json::json!({"rank": "hub"}),
            serde_json::json!({"target": "chunks", "hub_rerank": true}),
            serde_json::json!({"target": "chunks", "dedupe": true}),
        ] {
            let mut params = extra.clone();
            params["retrieval"] = Json::from("keyword");
            assert_eq!(ranked(&router, params), ["word"], "{extra}");
        }
        let nested = call_json(
            &router,
            "search",
            serde_json::json!({"query": "zebra", "retrieval": "keyword", "include_chunks": true}),
        )
        .expect("search");
        assert_eq!(nested[0]["matched_chunks"][0]["chunk_id"], "word#0");
        // near_id scores the neighbourhood itself; still no vector.
        let near = serde_json::json!({"retrieval": "keyword", "near_id": "word"});
        assert_eq!(ranked(&router, near), ["word"]);
    }

    #[test]
    fn vector_retrieval_ignores_full_text_hits() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = signal_router(dir.path());
        let query_vector = image_search_query();
        for target in ["concepts", "chunks"] {
            let params = |retrieval: &str| {
                serde_json::json!({
                    "target": target, "query_vector": query_vector, "retrieval": retrieval,
                })
            };
            assert_eq!(ranked(&router, params("vector")), ["near", "mid", "word"]);
            // Both signals: the keyword hit comes first.
            assert_eq!(ranked(&router, params("hybrid"))[0], "word", "{target}");
            let default = serde_json::json!({"target": target, "query_vector": query_vector});
            assert_eq!(
                ranked(&router, default),
                ranked(&router, params("hybrid")),
                "{target}"
            );
        }
        let near = serde_json::json!({
            "query_vector": query_vector, "retrieval": "vector", "near_id": "near",
        });
        assert_eq!(ranked(&router, near), ["near"]);
    }

    #[test]
    fn retrieval_refuses_what_it_cannot_honour() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = signal_router(dir.path());
        let query_vector = image_search_query();
        for (params, needle) in [
            (
                serde_json::json!({"retrieval": "bm25"}),
                "retrieval must be one of",
            ),
            (serde_json::json!({"retrieval": 1}), "retrieval"),
            (
                serde_json::json!({"retrieval": "keyword", "query_vector": query_vector}),
                "drop query_vector",
            ),
            (
                serde_json::json!({"retrieval": "keyword", "efs": 64}),
                "drop efs",
            ),
            (
                serde_json::json!({"retrieval": "keyword", "target": "images"}),
                "images have no full-text index",
            ),
            (
                serde_json::json!({"retrieval": "keyword", "rank": "ppr"}),
                "ignores: retrieval",
            ),
            (
                serde_json::json!({"retrieval": "vector", "rank": "ppr"}),
                "ignores: retrieval",
            ),
        ] {
            let mut params = params;
            params["query"] = Json::from("zebra");
            let err = call_json(&router, "search", params.clone()).expect_err("refused");
            assert_eq!(err.code, "BAD_VALUE", "{params}");
            assert!(err.message.contains(needle), "{params}: {}", err.message);
        }
    }

    /// A file that cannot be read as text is an error from the single-file op
    /// and a named entry in the multi-file answer.
    #[test]
    fn import_names_a_file_it_cannot_read() {
        let dir = tempfile::tempdir().expect("temp dir");
        let router = reembed_router(dir.path(), "test/text-new", 32);
        let good = dir.path().join("good.md");
        let bad = dir.path().join("latin1.txt");
        std::fs::write(&good, "# Good\n\ntext\n").expect("write");
        std::fs::write(&bad, b"caf\xe9\n").expect("write");
        let good = good.to_string_lossy().into_owned();
        let bad = bad.to_string_lossy().into_owned();

        let err = call_json(
            &router,
            "import_file",
            serde_json::json!({"file_path": bad}),
        )
        .expect_err("refused");
        assert_eq!(err.op.as_deref(), Some("import_file"));
        assert!(err.message.contains("latin1.txt"), "{}", err.message);
        assert!(err.message.contains("UTF-8"), "{}", err.message);

        let report = call_json(
            &router,
            "import_files",
            serde_json::json!({"paths": [good, bad]}),
        )
        .expect("import");
        assert_eq!(report["concept_ids"].as_array().expect("ids").len(), 1);
        assert_eq!(report["failed"].as_array().expect("failed").len(), 1);
        assert!(report["failed"][0]["path"]
            .as_str()
            .is_some_and(|path| path.ends_with("latin1.txt")));
        assert!(report["failed"][0]["error"].is_string());

        let clean = call_json(
            &router,
            "import_files",
            serde_json::json!({"paths": [good]}),
        )
        .expect("import");
        assert!(clean.get("failed").is_none(), "{clean}");

        let job = router
            .import_files_with_control(
                &Map::from_iter([("paths".to_string(), serde_json::json!([bad]))]),
                JobControl::default(),
            )
            .expect("job");
        assert_eq!(job["failed"].as_array().expect("failed").len(), 1);
    }

    #[test]
    fn markdown_ingest_import_and_doctor_surface_skipped_pictures() {
        const PNG_1X1: &[u8] = &[
            0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, b'I', b'H',
            b'D', b'R', 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04, 0x00, 0x00,
            0x00, 0xb5, 0x1c, 0x0c, 0x02, 0x00, 0x00, 0x00, 0x0b, b'I', b'D', b'A', b'T', 0x78,
            0xda, 0x63, 0xfc, 0xff, 0x1f, 0x00, 0x03, 0x03, 0x02, 0x00, 0xee, 0x9c, 0x0b, 0x42,
            0x00, 0x00, 0x00, 0x00, b'I', b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82,
        ];

        let root_tmp = tempfile::tempdir().expect("temp dir");
        let pictures = root_tmp.path().join("pictures");
        let bundle = root_tmp.path().join("kb").join("bundle");
        let external_dir = root_tmp.path().join("outside_md");
        std::fs::create_dir_all(&pictures).unwrap();
        std::fs::create_dir_all(&bundle).unwrap();
        std::fs::create_dir_all(&external_dir).unwrap();

        std::fs::write(pictures.join("outside.png"), PNG_1X1).unwrap();
        std::fs::write(bundle.join("inside.png"), PNG_1X1).unwrap();
        std::fs::write(external_dir.join("beside.png"), PNG_1X1).unwrap();

        let note = bundle.join("note.md");
        std::fs::write(
            &note,
            "# Note\n\n![inside](inside.png)\n\n![outside](../../pictures/outside.png)\n\n![missing](missing.png)\n\n![abs](C:/pictures/outside.png)\n",
        )
        .unwrap();
        let clean_note = bundle.join("clean.md");
        std::fs::write(&clean_note, "# Clean\n\n![inside](inside.png)\n").unwrap();
        let external_note = external_dir.join("external.md");
        std::fs::write(&external_note, "# External\n\n![beside](beside.png)\n").unwrap();

        let make_router = |name: &str| {
            let db_path = root_tmp.path().join("kb").join(name);
            Store::init(&db_path, REEMBED_DIM).expect("init");
            let settings = Settings {
                db_path: db_path.to_string_lossy().into_owned(),
                bundle_root: Some(bundle.to_string_lossy().into_owned()),
                embedding_dim: REEMBED_DIM,
                model_id: "test/text-new".into(),
                enable_chunking: false,
                ..Settings::default()
            };
            let router = Router::open(&settings).expect("router");
            router.preload_embedder(Arc::new(StubTextEngine {
                model_id: "test/text-new".into(),
                space: Some(engine_space("test/text-new")),
            }));
            router
        };

        // 1. `okf ingest --kind md` on a note inside the bundle root.
        let r_ingest = make_router("ingest.db");
        let md_res = call_json(
            &r_ingest,
            "ingest",
            serde_json::json!({
                "kind": "md",
                "md_path": note.to_string_lossy(),
                "concept_id": "note",
            }),
        )
        .expect("ingest md");
        assert_eq!(md_res["image_count"], 1);
        assert_eq!(md_res["skipped_image_count"], 3);
        let env = crate::error::Envelope::success("ingest", md_res);
        assert_eq!(env.warnings.len(), 3, "{:?}", env.warnings);
        assert!(
            env.warnings
                .iter()
                .any(|w| w.contains("../../pictures/outside.png")
                    && w.contains("outside the bundle root")),
            "{:?}",
            env.warnings
        );
        assert!(
            env.warnings
                .iter()
                .any(|w| w.contains("missing.png") && w.contains("file not found")),
            "{:?}",
            env.warnings
        );
        assert!(
            env.warnings
                .iter()
                .any(|w| w.contains("C:/pictures/outside.png") && w.contains("unsupported path")),
            "{:?}",
            env.warnings
        );

        // 2. `okf ingest --kind md` on a markdown file outside the bundle root
        //    with a picture sitting beside it.
        let ext_res = call_json(
            &r_ingest,
            "ingest",
            serde_json::json!({
                "kind": "md",
                "md_path": external_note.to_string_lossy(),
                "concept_id": "external",
            }),
        )
        .expect("ingest external md");
        assert_eq!(ext_res["image_count"], 0);
        assert_eq!(ext_res["skipped_image_count"], 1);
        let ext_env = crate::error::Envelope::success("ingest", ext_res);
        assert_eq!(ext_env.warnings.len(), 1);
        assert!(
            ext_env.warnings[0].contains("beside.png")
                && ext_env.warnings[0].contains("outside the bundle root"),
            "{:?}",
            ext_env.warnings
        );

        // 3. Clean markdown note emits no warnings and skipped_image_count == 0.
        let clean_res = call_json(
            &r_ingest,
            "ingest",
            serde_json::json!({
                "kind": "md",
                "md_path": clean_note.to_string_lossy(),
                "concept_id": "clean",
            }),
        )
        .expect("ingest clean md");
        assert_eq!(clean_res["image_count"], 1);
        assert_eq!(clean_res["skipped_image_count"], 0);
        assert!(clean_res.get("warnings").is_none(), "{clean_res}");

        // 4. `okf import FILE` (`import_file`).
        let r_file = make_router("import_file.db");
        let file_res = call_json(
            &r_file,
            "import_file",
            serde_json::json!({"file_path": note.to_string_lossy()}),
        )
        .expect("import_file");
        assert_eq!(file_res["images"], 1);
        assert_eq!(file_res["skipped_images"], 3);
        let file_env =
            crate::error::Envelope::success("import_file", serde_json::json!([file_res]));
        assert_eq!(file_env.warnings.len(), 3, "{:?}", file_env.warnings);

        let clean_file_res = call_json(
            &r_file,
            "import_file",
            serde_json::json!({"file_path": clean_note.to_string_lossy()}),
        )
        .expect("import_file clean");
        assert_eq!(clean_file_res["images"], 1);
        assert!(clean_file_res.get("skipped_images").is_none());
        assert!(clean_file_res.get("warnings").is_none());

        // 5. `okf import --all` (`import_bundle`) + `okf doctor`.
        let r_bundle = make_router("import_bundle.db");
        let bundle_res =
            call_json(&r_bundle, "import_bundle", serde_json::json!({})).expect("import_bundle");
        assert_eq!(bundle_res["images"]["note"], 1);
        assert_eq!(bundle_res["skipped_images"]["note"], 3);
        assert!(bundle_res["skipped_images"].get("clean").is_none());
        let bundle_env = crate::error::Envelope::success("import_bundle", bundle_res);
        assert_eq!(bundle_env.warnings.len(), 3, "{:?}", bundle_env.warnings);

        // `okf doctor` reports the 3 missing images on `note` and none on `clean`.
        let doc = call_json(&r_bundle, "doctor", serde_json::json!({})).expect("doctor");
        let missing: Vec<&Json> = doc["report"]["findings"]
            .as_array()
            .expect("findings")
            .iter()
            .filter(|f| f["rule"] == "missing_image")
            .collect();
        assert_eq!(missing.len(), 3, "{missing:?}");
        assert!(missing.iter().all(|f| f["path"] == "note"));
        assert!(missing.iter().any(|f| f["message"]
            .as_str()
            .unwrap()
            .contains("outside the bundle root")));
        assert!(missing
            .iter()
            .any(|f| f["message"].as_str().unwrap().contains("file not found")));
        assert!(missing
            .iter()
            .any(|f| f["message"].as_str().unwrap().contains("unsupported path")));
    }
}
