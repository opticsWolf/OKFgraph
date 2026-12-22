//! Embedder trait and the real embroider/ONNX text backend.
//!
//! The model is `google/embeddinggemma-2` by default (mean-pooled, Matryoshka
//! truncated to the graph's stored `embedding_dim`). `device: "auto"` follows
//! embroider's CUDA probe, and `ORT_DYLIB_PATH` selects the ONNX Runtime
//! binary — set it to a GPU build with CUDA/cuDNN sibling DLLs on PATH for
//! GPU embedding. No Python, no model downloads in normal parity runs (the
//! pinned HF revisions are expected to be cached).

#[cfg(feature = "external")]
pub mod external;

/// Per-graph selection of the HTTP embedding backend (feature `http-embed`).
#[cfg(feature = "http-embed")]
pub mod http;

use crate::error::{OkfError, Result};
use crate::settings::Settings;
#[cfg(feature = "embed")]
use embroider::{diag, DeviceReq, JinaV5, Precision};
#[cfg(feature = "vision")]
use embroider::{GemmaVision, JinaV5Vision};
use serde_json::{json, Map, Value as Json};
#[cfg(any(feature = "embed", feature = "vision", feature = "external"))]
use std::collections::HashMap;
use std::fmt;
#[cfg(feature = "embed")]
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// The two task prompts used by the oracle. Gemma text uses mean pooling;
/// the wrapper is intentionally stringly-typed to match the Python API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Query,
    Document,
}

impl Task {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Query => "Query",
            Self::Document => "Document",
        }
    }
}

/// Minimal embedding contract used by search and ingest.
pub trait Embedder: Send + Sync + fmt::Debug {
    fn encode(&self, text: &str, task: Task) -> Result<Vec<f32>>;
    fn encode_many(&self, texts: &[String], task: Task) -> Result<Vec<Vec<f32>>>;
    fn count_tokens(&self, text: &str) -> Result<usize>;
    fn dim(&self) -> usize;
    fn model_id(&self) -> &str;
    fn used_cuda(&self) -> bool;
    fn precision(&self) -> &str;
    fn max_len(&self) -> usize;
    fn space(&self) -> Option<String> {
        None
    }
    /// Older pins that name this engine's space; the next write upgrades
    /// them to [`Embedder::space`].
    fn space_aliases(&self) -> Vec<String> {
        Vec::new()
    }
    /// Effective token counter reported by `embed` (`crate` for embroider).
    fn counter(&self) -> String {
        "crate".into()
    }
    /// Whether a host honoured a requested Matryoshka `dimensions` value.
    fn honours_dimensions(&self) -> bool {
        true
    }
    fn supports_dim(&self, _dim: usize) -> bool {
        true
    }
    fn declared_ladder(&self) -> Vec<usize> {
        Vec::new()
    }
    fn family(&self) -> String {
        String::new()
    }
    fn spec_report(&self) -> Result<Json> {
        Ok(json!({"backend": "in-process"}))
    }
}

/// Lazy, shared embedder pool. Opening ONNX is expensive, so `Router::open`
/// never touches the model; the first search/embed call opens it once.
#[derive(Clone, Default)]
pub struct EmbedderPool {
    inner: Arc<Mutex<Option<Arc<dyn Embedder>>>>,
    init: Arc<Mutex<()>>,
}

impl fmt::Debug for EmbedderPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let loaded = self
            .inner
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false);
        f.debug_struct("EmbedderPool")
            .field("loaded", &loaded)
            .finish()
    }
}

impl EmbedderPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Test hook: serve `embedder` instead of loading one from settings.
    /// Only the graph tests (`store`) need a stub engine.
    #[cfg(all(test, feature = "store"))]
    pub(crate) fn preload(&self, embedder: Arc<dyn Embedder>) {
        *self.inner.lock().expect("embedder lock") = Some(embedder);
    }

    pub fn get(&self, settings: &Settings) -> Result<Arc<dyn Embedder>> {
        // Serialize the first open: concurrent callers of one pool must not
        // each probe GET /v1/models and build (then discard) a client.
        let _init = self
            .init
            .lock()
            .map_err(|_| OkfError::internal("embedder init lock poisoned", "mutex"))?;
        if settings.backend == "external" {
            #[cfg(feature = "external")]
            {
                if let Some(loaded) = self
                    .inner
                    .lock()
                    .map_err(|_| OkfError::internal("embedder lock poisoned", "mutex"))?
                    .as_ref()
                {
                    return Ok(Arc::clone(loaded));
                }
                let embedder: Arc<dyn Embedder> =
                    Arc::new(external::ExternalEmbedder::open(settings)?);
                let mut guard = self
                    .inner
                    .lock()
                    .map_err(|_| OkfError::internal("embedder lock poisoned", "mutex"))?;
                return Ok(Arc::clone(guard.get_or_insert(embedder)));
            }
            #[cfg(not(feature = "external"))]
            {
                return Err(OkfError::new(
                    "EXTERNAL_UNAVAILABLE",
                    "external embedding lanes are not implemented in this build",
                )
                .field("backend", Json::String("external".into()))
                .field("endpoint", Json::String(settings.endpoint_url.clone()))
                .remedy("rebuild with --features external"));
            }
        }
        if let Some(loaded) = self
            .inner
            .lock()
            .map_err(|_| OkfError::internal("embedder lock poisoned", "mutex"))?
            .as_ref()
        {
            return Ok(Arc::clone(loaded));
        }
        #[cfg(feature = "embed")]
        {
            let embedder: Arc<dyn Embedder> = Arc::new(NativeEmbedder::open(settings)?);
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| OkfError::internal("embedder lock poisoned", "mutex"))?;
            Ok(Arc::clone(guard.get_or_insert(embedder)))
        }
        #[cfg(not(feature = "embed"))]
        {
            let _ = settings;
            Err(OkfError::new(
                "NO_ORT_RUNTIME",
                "this build has no embedder; rebuild with --features embed",
            ))
        }
    }

    pub fn loaded(&self) -> Option<Arc<dyn Embedder>> {
        self.inner
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(Arc::clone))
    }

    pub fn is_loaded(&self) -> bool {
        self.inner
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }
}

/// Refuse an explicit weight-precision request when the model registry has
/// no measured artifact for that tier. Embroider's acquisition layer
/// deliberately falls back to FP32 for unlisted `(model, precision)` pairs;
/// that is fine for `auto`, but an explicit pin must never silently run
/// another precision. Unknown (custom/mirror) ids keep the legacy layout.
#[cfg(any(feature = "embed", feature = "vision"))]
fn check_explicit_model_precision(model_id: &str, requested: &str, setting: &str) -> Result<()> {
    let precision = Precision::parse(requested)
        .map_err(|err| OkfError::new("CONFIG_INVALID", err.to_string()))?;
    if matches!(precision, Precision::Auto | Precision::Fp32) {
        return Ok(());
    }
    let Some(spec) = embroider::resolve_model(model_id) else {
        return Ok(());
    };
    let shipped = match precision {
        Precision::Fp16 => spec.fp16.is_some(),
        Precision::Int8 => spec.int8.is_some(),
        Precision::Q8 => false,
        Precision::Auto | Precision::Fp32 => true,
    };
    if shipped {
        return Ok(());
    }
    Err(OkfError::new(
        "CONFIG_INVALID",
        format!(
            "explicit precision '{requested}' is unavailable for model '{model_id}':              the registry ships no measured {requested} artifact and opening it would              silently fall back to fp32"
        ),
    )
    .field("model_id", Json::String(model_id.to_string()))
    .field("precision", Json::String(requested.to_string()))
    .field("setting", Json::String(setting.to_string()))
    .remedy(format!(
        "set {setting} = \"auto\" or \"fp32\" for '{model_id}', or choose a model that          ships a measured '{requested}' artifact"
    )))
}

/// The real native backend. One session per router process.
#[cfg(feature = "embed")]
pub struct NativeEmbedder {
    engine: JinaV5,
    dim: usize,
    model_id: String,
    used_cuda: bool,
    precision: &'static str,
    max_len: usize,
    space: Option<String>,
}

#[cfg(feature = "embed")]
impl fmt::Debug for NativeEmbedder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeEmbedder")
            .field("dim", &self.dim)
            .field("model_id", &self.model_id)
            .field("used_cuda", &self.used_cuda)
            .field("precision", &self.precision)
            .field("space", &self.space)
            .finish()
    }
}

#[cfg(feature = "embed")]
impl NativeEmbedder {
    /// Configure ORT from the environment before its first initialization.
    /// `ORT_DYLIB_PATH` names the GPU dylib; `OKFGRAPH_ORT_DLL_DIRS` supplies
    /// additional `;`/`:`-separated directories for CUDA/cuDNN siblings.
    pub fn configure_runtime() -> Result<Json> {
        let dylib = std::env::var("ORT_DYLIB_PATH").ok();
        let raw_dirs = std::env::var("OKFGRAPH_ORT_DLL_DIRS").unwrap_or_default();
        let dirs: Vec<String> = raw_dirs
            .split([';', ':'])
            .filter(|part| !part.is_empty())
            .map(str::to_string)
            .collect();
        diag::configure_runtime(dylib.as_deref(), &dirs)
            .map_err(|err| OkfError::internal(err.to_string(), "ort runtime"))
    }

    pub fn open(settings: &Settings) -> Result<Self> {
        Self::configure_runtime()?;
        let device = DeviceReq::parse(&settings.device)
            .map_err(|err| OkfError::new("CONFIG_INVALID", err.to_string()))?;
        let precision = Precision::parse(&settings.precision)
            .map_err(|err| OkfError::new("CONFIG_INVALID", err.to_string()))?;
        check_explicit_model_precision(&settings.model_id, &settings.precision, "precision")?;
        let cache_dir = settings.cache_dir.as_ref().map(PathBuf::from);
        let max_length = usize::try_from(settings.max_length.unwrap_or(0))
            .ok()
            .filter(|n| *n > 0);
        let engine = JinaV5::open(
            &settings.model_id,
            None,
            cache_dir,
            settings.embedding_dim as usize,
            device,
            max_length,
            precision,
            settings.cpu_arena,
        )
        .map_err(|err| OkfError::internal(err.to_string(), "embroider::JinaV5"))?;
        let used_cuda = engine.used_cuda();
        let precision = engine.precision().as_str();
        let model_id = engine.model_id().to_string();
        let dim = engine.dim();
        let max_len = engine.max_len();
        let space = {
            let precision_enum = Precision::parse(precision).ok();
            precision_enum
                .and_then(|p| embroider::artifact_for(&model_id, p).revision)
                .map(|revision| {
                    format!(
                        "embroider/{model_id}@{revision}:{precision}:{dim}:{max_len}:text_embed:v1"
                    )
                })
        };
        Ok(Self {
            engine,
            dim,
            model_id,
            used_cuda,
            precision,
            max_len,
            space,
        })
    }

    pub fn runtime_report() -> Result<Json> {
        Self::configure_runtime()?;
        Ok(diag::runtime_report())
    }
}

#[cfg(feature = "embed")]
impl Embedder for NativeEmbedder {
    fn encode(&self, text: &str, task: Task) -> Result<Vec<f32>> {
        self.engine
            .encode_one(text, task.as_str())
            .map_err(|err| OkfError::internal(err.to_string(), "embroider::encode"))
    }

    fn encode_many(&self, texts: &[String], task: Task) -> Result<Vec<Vec<f32>>> {
        self.engine
            .encode_many(texts, task.as_str())
            .map_err(|err| OkfError::internal(err.to_string(), "embroider::encode_many"))
    }

    fn count_tokens(&self, text: &str) -> Result<usize> {
        self.engine
            .count_tokens(text)
            .map_err(|err| OkfError::internal(err.to_string(), "embroider::count_tokens"))
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn used_cuda(&self) -> bool {
        self.used_cuda
    }

    fn precision(&self) -> &str {
        self.precision
    }

    fn max_len(&self) -> usize {
        self.max_len
    }

    fn space(&self) -> Option<String> {
        self.space.clone()
    }
}

/// Cross-encoder contract shared by the native and HTTP rerank lanes.
#[cfg(any(feature = "embed", feature = "external"))]
pub trait Reranker: Send + Sync + fmt::Debug {
    fn score_many(&self, pairs: &[(&str, &str)]) -> Result<Vec<f64>>;
    fn count_tokens(&self, text: &str, cap: usize) -> usize {
        (text.chars().count() / 4).max(8).min(cap.max(8))
    }
    fn model_id(&self) -> &str;
    fn max_length(&self) -> usize;
    fn precision(&self) -> Option<&str> {
        None
    }
    fn precision_label(&self) -> Option<&'static str> {
        None
    }
    fn spec_report(&self) -> Json {
        json!({"model_id": self.model_id(), "max_length": self.max_length()})
    }
}

#[cfg(feature = "embed")]
struct NativeReranker(embroider::Reranker);

#[cfg(feature = "embed")]
impl fmt::Debug for NativeReranker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeReranker")
            .field("model_id", &self.0.model_id())
            .finish()
    }
}

#[cfg(feature = "embed")]
impl Reranker for NativeReranker {
    fn score_many(&self, pairs: &[(&str, &str)]) -> Result<Vec<f64>> {
        self.0
            .score_many(pairs)
            .map(|scores| scores.into_iter().map(f64::from).collect())
            .map_err(|err| OkfError::internal(err.to_string(), "embroider::Reranker::score_many"))
    }

    fn count_tokens(&self, text: &str, _cap: usize) -> usize {
        self.0.count_tokens(text).unwrap_or(text.len() / 4)
    }

    fn model_id(&self) -> &str {
        self.0.model_id()
    }

    fn max_length(&self) -> usize {
        self.0.max_len()
    }

    fn precision(&self) -> Option<&str> {
        Some(self.0.precision().as_str())
    }

    fn precision_label(&self) -> Option<&'static str> {
        Some(self.0.precision().as_str())
    }
}

/// Lazy cross-encoder pool. The rerank model only opens on first use.
#[cfg(any(feature = "embed", feature = "vision", feature = "external"))]
type LaneErrorKey = (String, String, Option<String>, String);

#[cfg(feature = "external")]
fn rerank_error_key(settings: &Settings) -> LaneErrorKey {
    (
        settings.rerank_backend.clone(),
        settings.rerank_endpoint_url.clone(),
        Some(settings.rerank_model_id.clone()),
        settings.rerank_api_key_env.clone(),
    )
}

#[cfg(feature = "external")]
fn vision_error_key(settings: &Settings) -> LaneErrorKey {
    (
        settings.image_backend.clone(),
        settings.image_endpoint_url.clone(),
        settings.image_model_id.clone(),
        settings.image_api_key_env.clone(),
    )
}

#[cfg(feature = "external")]
fn is_permanent_lane_error(err: &OkfError) -> bool {
    matches!(err.code.as_str(), "CONFIG_INVALID" | "IMAGE_PIN_MISMATCH")
}

#[cfg(any(feature = "embed", feature = "external"))]
#[derive(Clone, Default)]
pub struct RerankerPool {
    inner: Arc<Mutex<Option<Arc<dyn Reranker>>>>,
    fatal: Arc<Mutex<HashMap<LaneErrorKey, OkfError>>>,
    init: Arc<Mutex<()>>,
}

#[cfg(any(feature = "embed", feature = "external"))]
impl fmt::Debug for RerankerPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let loaded = self.inner.lock().map(|g| g.is_some()).unwrap_or(false);
        f.debug_struct("RerankerPool")
            .field("loaded", &loaded)
            .finish()
    }
}

#[cfg(any(feature = "embed", feature = "external"))]
impl RerankerPool {
    pub fn new() -> Self {
        Self::default()
    }

    fn get(&self, settings: &Settings) -> Result<Arc<dyn Reranker>> {
        let _init = self
            .init
            .lock()
            .map_err(|_| OkfError::internal("reranker init lock poisoned", "mutex"))?;
        if settings.rerank_backend == "none" {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!(
                    "[rerank] rerank lane is disabled (rerank_backend='none') for rerank model '{}': configure an external rerank endpoint or enable a rerank backend",
                    settings.rerank_model_id
                ),
            )
            .field("lane", Json::String("rerank".into()))
            .field("model", Json::String(settings.rerank_model_id.clone())));
        }
        if settings.rerank_backend == "external" {
            #[cfg(feature = "external")]
            {
                if let Some(loaded) = self
                    .inner
                    .lock()
                    .map_err(|_| OkfError::internal("reranker lock poisoned", "mutex"))?
                    .as_ref()
                {
                    return Ok(Arc::clone(loaded));
                }
                let key = rerank_error_key(settings);
                if let Some(err) = self
                    .fatal
                    .lock()
                    .map_err(|_| OkfError::internal("reranker error lock poisoned", "mutex"))?
                    .get(&key)
                {
                    return Err(err.clone());
                }
                let reranker: Arc<dyn Reranker> = match external::ExternalReranker::open(settings) {
                    Ok(reranker) => Arc::new(reranker),
                    Err(err) => {
                        if is_permanent_lane_error(&err) {
                            if let Ok(mut fatal) = self.fatal.lock() {
                                fatal.insert(key, err.clone());
                            }
                        }
                        return Err(err);
                    }
                };
                let mut guard = self
                    .inner
                    .lock()
                    .map_err(|_| OkfError::internal("reranker lock poisoned", "mutex"))?;
                return Ok(Arc::clone(guard.get_or_insert(reranker)));
            }
            #[cfg(not(feature = "external"))]
            {
                return Err(OkfError::new(
                    "EXTERNAL_UNAVAILABLE",
                    "external rerank lanes are not implemented in this build",
                )
                .field("backend", Json::String("external".into()))
                .field(
                    "endpoint",
                    Json::String(settings.rerank_endpoint_url.clone()),
                )
                .remedy("rebuild with --features external"));
            }
        }
        #[cfg(feature = "embed")]
        {
            if let Some(loaded) = self
                .inner
                .lock()
                .map_err(|_| OkfError::internal("reranker lock poisoned", "mutex"))?
                .as_ref()
            {
                return Ok(Arc::clone(loaded));
            }
            NativeEmbedder::configure_runtime()?;
            let device = DeviceReq::parse(&settings.rerank_device)
                .map_err(|err| OkfError::new("CONFIG_INVALID", err.to_string()))?;
            let precision = Precision::parse(&settings.rerank_precision)
                .map_err(|err| OkfError::new("CONFIG_INVALID", err.to_string()))?;
            let reranker = embroider::Reranker::open(
                &settings.rerank_model_id,
                None,
                settings.cache_dir.as_ref().map(PathBuf::from),
                device,
                settings
                    .rerank_window
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|v| *v > 0),
                precision,
                settings.cpu_arena,
            )
            .map_err(|err| OkfError::internal(err.to_string(), "embroider::Reranker"))?;
            let reranker: Arc<dyn Reranker> = Arc::new(NativeReranker(reranker));
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| OkfError::internal("reranker lock poisoned", "mutex"))?;
            Ok(Arc::clone(guard.get_or_insert(reranker)))
        }
        #[cfg(not(feature = "embed"))]
        {
            let _ = settings;
            Err(OkfError::new(
                "BAD_VALUE",
                "rerank requires a build with --features embed or external",
            ))
        }
    }

    pub fn precision(&self) -> Option<&'static str> {
        self.inner
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().and_then(|r| r.precision_label()))
    }

    pub fn loaded(&self) -> Option<Arc<dyn Reranker>> {
        self.inner
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(Arc::clone))
    }

    pub fn score(&self, settings: &Settings, query: &str, docs: &[String]) -> Result<Vec<f64>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let reranker = self.get(settings)?;
        let pairs: Vec<(&str, &str)> = docs.iter().map(|doc| (query, doc.as_str())).collect();
        reranker.score_many(&pairs)
    }
}

/// Validate the graph pins before an embedder is used against stored vectors.
/// Native counterpart of `embroider.prepare_image`: decode to RGB and
/// bicubic-resize to the slot's contract grid. The Jina resize kernel is
/// Catmull-Rom, which is Pillow's `BICUBIC` filter.
#[cfg(feature = "vision")]
pub fn prepare_image(data: &[u8], model_id: &str) -> Result<(Vec<u8>, usize, usize)> {
    let decoded = image::load_from_memory(data)
        .map_err(|err| OkfError::internal(err.to_string(), "image decode"))?;
    let rgb = decoded.to_rgb8();
    let (height, width) = (rgb.height(), rgb.width());
    let (target_h, target_w) = if model_id.starts_with("google/") {
        embroider::gemma_default_target_size(height, width)
    } else {
        embroider::vision_target_size(height, width)
    }
    .map_err(|err| OkfError::internal(err.to_string(), "vision_target_size"))?;
    let prepared = if (target_h, target_w) == (height, width) {
        rgb
    } else {
        image::imageops::resize(
            &rgb,
            target_w,
            target_h,
            image::imageops::FilterType::CatmullRom,
        )
    };
    Ok((prepared.into_raw(), target_h as usize, target_w as usize))
}

#[cfg(any(feature = "embed", feature = "http-embed"))]
pub fn default_image_model_id(text_model_id: &str) -> String {
    embroider::builtin_models()
        .iter()
        .find(|spec| spec.text_partner == Some(text_model_id))
        .map(|spec| spec.id.to_string())
        .unwrap_or_else(|| embroider::VISION_NANO_MODEL.to_string())
}

#[cfg(not(any(feature = "embed", feature = "http-embed")))]
pub fn default_image_model_id(text_model_id: &str) -> String {
    format!("{text_model_id}-vision")
}

/// The text model whose space a builtin vision model writes into, if the
/// registry names one. A vision vector is only searchable by queries from
/// this partner.
#[cfg(any(feature = "embed", feature = "http-embed"))]
pub fn builtin_text_partner(image_model_id: &str) -> Option<String> {
    embroider::builtin_models()
        .iter()
        .find(|spec| spec.id == image_model_id)
        .and_then(|spec| spec.text_partner)
        .map(str::to_string)
}

#[cfg(not(any(feature = "embed", feature = "http-embed")))]
pub fn builtin_text_partner(_image_model_id: &str) -> Option<String> {
    None
}

#[cfg(feature = "vision")]
enum VisionEngine {
    Jina(Box<JinaV5Vision>),
    Gemma(GemmaVision),
}

/// Image encoder contract shared by the native and HTTP vision lanes.
#[cfg(any(feature = "vision", feature = "external"))]
pub trait VisionEncoder: Send + Sync + fmt::Debug {
    fn encode_image(&self, data: &[u8]) -> Result<Vec<f32>>;
    fn encode_images(&self, items: &[&[u8]]) -> Result<Vec<Vec<f32>>> {
        items.iter().map(|data| self.encode_image(data)).collect()
    }
    fn model_id(&self) -> &str;
    fn dim(&self) -> usize;
    fn used_cuda(&self) -> bool;
    fn precision(&self) -> &str;
    fn space(&self) -> Option<String> {
        None
    }
    fn text_partner(&self) -> Option<&str> {
        None
    }
    fn text_space(&self) -> Option<&str> {
        None
    }
    fn spec_report(&self) -> Json {
        json!({"model_id": self.model_id(), "backend": "in-process"})
    }
}

#[cfg(feature = "vision")]
pub struct NativeVision {
    engine: VisionEngine,
    model_id: String,
    /// The text model this lane's vectors answer to, read from the registry
    /// once at open so [`VisionEncoder::text_partner`] can borrow it.
    text_partner: Option<String>,
    dim: usize,
    used_cuda: bool,
    precision: &'static str,
}

#[cfg(feature = "vision")]
impl fmt::Debug for NativeVision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeVision")
            .field("model_id", &self.model_id)
            .field("text_partner", &self.text_partner)
            .field("dim", &self.dim)
            .field("used_cuda", &self.used_cuda)
            .field("precision", &self.precision)
            .finish()
    }
}

#[cfg(feature = "vision")]
impl NativeVision {
    pub fn open(settings: &Settings) -> Result<Self> {
        NativeEmbedder::configure_runtime()?;
        let model_id = settings
            .image_model_id
            .clone()
            .unwrap_or_else(|| default_image_model_id(&settings.model_id));
        let device = DeviceReq::parse(&settings.device)
            .map_err(|err| OkfError::new("CONFIG_INVALID", err.to_string()))?;
        let precision = Precision::parse(&settings.image_precision)
            .map_err(|err| OkfError::new("CONFIG_INVALID", err.to_string()))?;
        check_explicit_model_precision(&model_id, &settings.image_precision, "image_precision")?;
        let cache_dir = settings.cache_dir.as_ref().map(PathBuf::from);
        let dim = settings.embedding_dim as usize;
        let text_partner = Self::text_partner_for(&model_id);
        let (engine, used_cuda, precision) = if model_id.starts_with("google/") {
            let engine =
                GemmaVision::open(&model_id, None, cache_dir, dim, device, precision, None)
                    .map_err(|err| OkfError::internal(err.to_string(), "embroider::GemmaVision"))?;
            let used_cuda = engine.used_cuda();
            let precision = engine.precision().as_str();
            (VisionEngine::Gemma(engine), used_cuda, precision)
        } else {
            let engine =
                JinaV5Vision::open(&model_id, None, cache_dir, dim, device, precision, None)
                    .map_err(|err| {
                        OkfError::internal(err.to_string(), "embroider::JinaV5Vision")
                    })?;
            let used_cuda = engine.used_cuda();
            let precision = engine.precision().as_str();
            (VisionEngine::Jina(Box::new(engine)), used_cuda, precision)
        };
        Ok(Self {
            engine,
            model_id,
            text_partner,
            dim,
            used_cuda,
            precision,
        })
    }

    /// The text model whose queries this lane's vectors answer, from the
    /// registry. `None` for a model the registry does not partner (a custom
    /// repo, a mirror), which keeps the legacy behaviour: no pairing is
    /// claimed, so none is refused.
    fn text_partner_for(model_id: &str) -> Option<String> {
        builtin_text_partner(model_id)
    }

    pub fn encode_image(&self, data: &[u8]) -> Result<Vec<f32>> {
        let (rgb, height, width) = prepare_image(data, &self.model_id)?;
        let result = match &self.engine {
            VisionEngine::Jina(engine) => engine.encode_image(&rgb, height, width),
            VisionEngine::Gemma(engine) => engine.encode_image(&rgb, height, width),
        };
        result.map_err(|err| OkfError::internal(err.to_string(), "embroider::encode_image"))
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn used_cuda(&self) -> bool {
        self.used_cuda
    }

    pub fn precision(&self) -> &'static str {
        self.precision
    }
}

#[cfg(feature = "vision")]
impl VisionEncoder for NativeVision {
    fn encode_image(&self, data: &[u8]) -> Result<Vec<f32>> {
        NativeVision::encode_image(self, data)
    }

    fn model_id(&self) -> &str {
        self.model_id()
    }

    fn dim(&self) -> usize {
        self.dim()
    }

    fn used_cuda(&self) -> bool {
        self.used_cuda()
    }

    fn precision(&self) -> &str {
        self.precision
    }

    /// A builtin vision model writes into its registry partner's space, so the
    /// lane names it exactly as an external host names its own declaration:
    /// one pairing check covers both.
    fn text_partner(&self) -> Option<&str> {
        self.text_partner.as_deref()
    }
}

#[cfg(any(feature = "vision", feature = "external"))]
#[derive(Clone, Default)]
pub struct VisionPool {
    inner: Arc<Mutex<Option<Arc<dyn VisionEncoder>>>>,
    fatal: Arc<Mutex<HashMap<LaneErrorKey, OkfError>>>,
    init: Arc<Mutex<()>>,
}

#[cfg(any(feature = "vision", feature = "external"))]
impl fmt::Debug for VisionPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionPool")
            .field("loaded", &self.is_loaded())
            .finish()
    }
}

#[cfg(any(feature = "vision", feature = "external"))]
impl VisionPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Test hook: serve `vision` instead of loading a host from settings.
    #[cfg(test)]
    pub(crate) fn preload(&self, vision: Arc<dyn VisionEncoder>) {
        *self.inner.lock().expect("vision lock") = Some(vision);
    }

    pub fn get(&self, settings: &Settings) -> Result<Arc<dyn VisionEncoder>> {
        let _init = self
            .init
            .lock()
            .map_err(|_| OkfError::internal("vision init lock poisoned", "mutex"))?;
        // A preloaded test lane wins over the configured backend, as it does
        // for the text pool: the test stub stands in for whatever the graph
        // selected, including a build without the native `vision` feature.
        if let Some(loaded) = self
            .inner
            .lock()
            .map_err(|_| OkfError::internal("vision lock poisoned", "mutex"))?
            .as_ref()
        {
            return Ok(Arc::clone(loaded));
        }
        if settings.image_backend == "none" {
            let model = settings
                .image_model_id
                .clone()
                .unwrap_or_else(|| default_image_model_id(&settings.model_id));
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!(
                    "[image] image lane is disabled (image_backend='none') for image model '{model}': configure an external image endpoint or enable an image backend"
                ),
            )
            .field("lane", Json::String("image".into()))
            .field("model", Json::String(model))
            .remedy(
                "configure an external image endpoint (HttpBackend::with_image), \
                 enable an image backend, or ingest with mode=text",
            ));
        }
        if settings.image_backend == "external" {
            #[cfg(feature = "external")]
            {
                let key = vision_error_key(settings);
                if let Some(err) = self
                    .fatal
                    .lock()
                    .map_err(|_| OkfError::internal("vision error lock poisoned", "mutex"))?
                    .get(&key)
                {
                    return Err(err.clone());
                }
                let vision: Arc<dyn VisionEncoder> = match external::ExternalVision::open(settings)
                {
                    Ok(vision) => Arc::new(vision),
                    Err(err) => {
                        if is_permanent_lane_error(&err) {
                            if let Ok(mut fatal) = self.fatal.lock() {
                                fatal.insert(key, err.clone());
                            }
                        }
                        return Err(err);
                    }
                };
                let mut guard = self
                    .inner
                    .lock()
                    .map_err(|_| OkfError::internal("vision lock poisoned", "mutex"))?;
                return Ok(Arc::clone(guard.get_or_insert(vision)));
            }
            #[cfg(not(feature = "external"))]
            {
                return Err(OkfError::new(
                    "EXTERNAL_UNAVAILABLE",
                    "external vision lanes are not implemented in this build",
                )
                .field("backend", Json::String("external".into()))
                .field(
                    "endpoint",
                    Json::String(settings.image_endpoint_url.clone()),
                )
                .remedy("rebuild with --features external"));
            }
        }
        #[cfg(feature = "vision")]
        {
            let vision: Arc<dyn VisionEncoder> = Arc::new(NativeVision::open(settings)?);
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| OkfError::internal("vision lock poisoned", "mutex"))?;
            Ok(Arc::clone(guard.get_or_insert(vision)))
        }
        #[cfg(not(feature = "vision"))]
        {
            let _ = settings;
            Err(OkfError::new(
                "BAD_VALUE",
                "vision image ingestion requires a build with --features vision",
            ))
        }
    }

    pub fn loaded(&self) -> Option<Arc<dyn VisionEncoder>> {
        self.inner
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(Arc::clone))
    }

    pub fn is_loaded(&self) -> bool {
        self.inner
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Pools {
    #[cfg(any(feature = "vision", feature = "external"))]
    pub vision: VisionPool,
}

impl Pools {
    pub fn new() -> Self {
        Self::default()
    }
}

/// A pin refusal, typed for clients (OKF-8): `pinned`/`configured` as
/// before, plus `lane`, `db_pin` (what the graph holds), `engine_pin` (what
/// this session's engine or settings would write) and a remedy that names
/// both ways out. All four codes are category `space_mismatch`.
fn pin_mismatch(
    code: &str,
    message: String,
    db_pin: Json,
    engine_pin: Json,
    fix: String,
) -> OkfError {
    OkfError::new(code, message)
        .field("pinned", db_pin.clone())
        .field("configured", engine_pin.clone())
        .field("lane", Json::String("embed".into()))
        .field("db_pin", db_pin)
        .field("engine_pin", engine_pin)
        .remedy(fix)
}

fn reembed_fix(back_to: &str, forward_to: &str) -> String {
    format!(
        "switch back to {back_to}, or re-embed the graph into {forward_to} with okf reembed \
         (a reembed job on okf serve)"
    )
}

pub fn check_pins(settings: &Settings, pins: &Json) -> Result<()> {
    let empty = pins.get("empty").and_then(Json::as_bool).unwrap_or(false);
    let pinned_model = pins
        .get("pinned")
        .and_then(|p| p.get("model_id"))
        .and_then(Json::as_str);
    if !empty {
        if let Some(model) = pinned_model {
            if model != settings.model_id {
                return Err(pin_mismatch(
                    "MODEL_PIN_MISMATCH",
                    format!(
                        "graph is pinned to model '{model}', configured '{}'",
                        settings.model_id
                    ),
                    Json::String(model.into()),
                    Json::String(settings.model_id.clone()),
                    format!(
                        "{}; a new model needs OKFGRAPH_ALLOW_REPIN=1 for that boot",
                        reembed_fix(
                            &format!("model_id '{model}'"),
                            &format!("'{}'", settings.model_id)
                        )
                    ),
                ));
            }
        }
    }
    let pinned_dim = pins
        .get("pinned")
        .and_then(|p| p.get("embedding_dim"))
        .and_then(Json::as_i64);
    if let Some(dim) = pinned_dim {
        if dim != settings.embedding_dim && !empty {
            return Err(pin_mismatch(
                "DIM_MISMATCH",
                format!(
                    "graph stores {dim}-dim vectors, configured {}",
                    settings.embedding_dim
                ),
                Json::from(dim),
                Json::from(settings.embedding_dim),
                format!(
                    "switch back to embedding_dim {dim}; okf reembed cannot change the width, so a \
                     new width needs a new graph (okf export, then okf import with --embedding-dim {})",
                    settings.embedding_dim
                ),
            ));
        }
    }
    let pinned_precision = pins
        .get("pinned")
        .and_then(|p| p.get("precision"))
        .and_then(Json::as_str);
    if let (Some(pinned), Some(configured)) = (
        pinned_precision,
        (settings.precision != "auto").then_some(settings.precision.as_str()),
    ) {
        if pinned != configured && !empty {
            return Err(pin_mismatch(
                "PRECISION_PIN_MISMATCH",
                format!("graph is pinned to precision '{pinned}', configured '{configured}'"),
                Json::String(pinned.into()),
                Json::String(configured.into()),
                reembed_fix(&format!("precision '{pinned}'"), &format!("'{configured}'")),
            ));
        }
    }
    Ok(())
}

/// The fields of an embroider space string (Python `parse_space`).
fn space_fields(space: &str) -> Option<[&str; 7]> {
    let tail = space.strip_prefix("embroider/")?;
    let (model, rest) = tail.rsplit_once('@')?;
    let parts: Vec<&str> = rest.split(':').collect();
    if model.is_empty() || parts.len() != 6 {
        return None;
    }
    if parts[0].is_empty() || parts[0] == "?" {
        return None;
    }
    Some([
        model, parts[0], parts[1], parts[2], parts[3], parts[4], parts[5],
    ])
}

/// Python `_space_differences`: `max_length` is explicitly not a vector-space
/// difference (stored text was capped at ingest time).
fn space_differences(pinned: &[&str; 7], landed: &[&str; 7]) -> Vec<&'static str> {
    const NAMES: [&str; 7] = [
        "model",
        "revision",
        "precision",
        "dim",
        "max_length",
        "tuning",
        "contract",
    ];
    NAMES
        .iter()
        .enumerate()
        .filter(|(index, name)| **name != "max_length" && pinned[*index] != landed[*index])
        .map(|(_, name)| *name)
        .collect()
}

/// Which kind of host made a space: `gguf/` (llama.cpp reporting its GGUF),
/// `declared/` (any other identity-less host), else embroider.
pub fn host_kind(space: &str) -> &'static str {
    if space.starts_with("gguf/") {
        "gguf"
    } else if space.starts_with("declared/") {
        "declared"
    } else {
        "embroider"
    }
}

/// Check pins against the **loaded** engine as well as the settings. The
/// settings-only [`check_pins`] cannot see an engine's landed precision or
/// vector-space identity; every caller that has an engine should use this.
pub fn check_engine_pins(settings: &Settings, pins: &Json, engine: &dyn Embedder) -> Result<()> {
    check_pins(settings, pins)?;
    let empty = pins.get("empty").and_then(Json::as_bool).unwrap_or(false);
    if empty {
        return Ok(());
    }
    let pinned_precision = pins
        .get("pinned")
        .and_then(|p| p.get("precision"))
        .and_then(Json::as_str);
    if let Some(pinned) = pinned_precision {
        let landed = engine.precision();
        if landed == "external" {
            // A declared host leaves its numerics to the owner; only the
            // model pin applies, exactly like Python's _enforce_pins.
        } else if pinned != landed {
            return Err(pin_mismatch(
                "PRECISION_PIN_MISMATCH",
                format!("graph is pinned to precision '{pinned}', engine loaded '{landed}'"),
                Json::String(pinned.into()),
                Json::String(landed.into()),
                reembed_fix(
                    &format!("an engine that loads precision '{pinned}'"),
                    &format!("'{landed}'"),
                ),
            ));
        }
    }
    let pinned_space = pins
        .get("pinned")
        .and_then(|p| p.get("space"))
        .and_then(Json::as_str);
    if let (Some(pinned), Some(landed)) = (pinned_space, engine.space()) {
        let pinned_fields = space_fields(pinned);
        let landed_fields = space_fields(&landed);
        let mismatch = match (pinned_fields, landed_fields) {
            (Some(pinned_fields), Some(landed_fields)) => {
                let differ = space_differences(&pinned_fields, &landed_fields);
                if differ.is_empty() {
                    None
                } else {
                    Some(differ.join(", "))
                }
            }
            // Declared and GGUF spaces are opaque: equal or not.
            _ if pinned == landed => None,
            // A pin an older release wrote for this very engine.
            _ if engine.space_aliases().iter().any(|alias| alias == pinned) => None,
            // Different kinds of host (embroider, llama.cpp GGUF, declared):
            // never the same vectors.
            _ if host_kind(pinned) != host_kind(&landed) => Some("host".into()),
            _ => Some("space".into()),
        };
        if let Some(detail) = mismatch {
            let fix = reembed_fix(
                &format!("the engine that made '{pinned}'"),
                &format!("'{landed}'"),
            );
            return Err(pin_mismatch(
                "SPACE_PIN_MISMATCH",
                format!(
                    "graph vectors live in another space than this session's ({detail}): \
                     graph pinned '{pinned}', session reports '{landed}'. \
                     Vectors from different spaces must never mix."
                ),
                Json::String(pinned.into()),
                Json::String(landed),
                fix,
            )
            .field("differs", Json::String(detail)));
        }
    }
    Ok(())
}

/// JSON-safe model info for `okf model-info` and `lanes`.
pub fn model_info(embedder: &dyn Embedder) -> Json {
    let mut out = Map::new();
    out.insert("model_id".into(), Json::String(embedder.model_id().into()));
    out.insert("embedding_dim".into(), Json::from(embedder.dim() as i64));
    out.insert(
        "device".into(),
        Json::String(if embedder.used_cuda() { "cuda" } else { "cpu" }.into()),
    );
    out.insert(
        "precision".into(),
        Json::String(embedder.precision().into()),
    );
    Json::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_precision_requires_a_shipped_artifact() {
        // google/embeddinggemma-2 ships fp32, fp16 and int8 on CPU.
        #[cfg(any(feature = "embed", feature = "vision"))]
        {
            for precision in ["auto", "fp32", "fp16", "int8"] {
                check_explicit_model_precision("google/embeddinggemma-2", precision, "precision")
                    .unwrap_or_else(|err| panic!("{precision} should resolve: {err:?}"));
            }
            // text-small ships no int8; q8 is never shipped for embed models.
            let err = check_explicit_model_precision(
                "jinaai/jina-embeddings-v5-text-small-retrieval",
                "int8",
                "precision",
            )
            .expect_err("unlisted int8 must refuse");
            assert_eq!(err.code, "CONFIG_INVALID");
            assert!(err.message.contains("int8"));
            assert!(err.remedy.as_deref().unwrap_or("").contains("auto"));
            let err = check_explicit_model_precision(
                "jinaai/jina-embeddings-v5-text-small-retrieval",
                "q8",
                "precision",
            )
            .expect_err("q8 must refuse");
            assert_eq!(err.code, "CONFIG_INVALID");
            // The same guard applies to the vision slot.
            check_explicit_model_precision(
                "google/embeddinggemma-2-vision",
                "int8",
                "image_precision",
            )
            .expect("gemma vision ships int8");
            let err = check_explicit_model_precision(
                "jina-v5-omni-nano-retrieval-vision",
                "int8",
                "image_precision",
            )
            .expect_err("jina vision ships no int8");
            assert_eq!(err.code, "CONFIG_INVALID");
            // Unknown/custom ids keep the legacy layout (no registry claim).
            check_explicit_model_precision("someone/custom-embed", "int8", "precision")
                .expect("custom id is unconstrained");
        }
    }

    #[test]
    fn consumer_pins_are_explicit_and_generic_defaults_unchanged() {
        let defaults = Settings::default();
        assert_eq!(defaults.model_id, crate::settings::DEFAULT_MODEL_ID);
        assert_eq!(defaults.model_id, "google/embeddinggemma-2");
        assert_eq!(defaults.embedding_dim, 512);
        assert_eq!(defaults.precision, "auto");
        assert_eq!(defaults.device, "auto");
        assert_eq!(defaults.checks().0, Vec::<String>::new());

        let custom = Settings::default()
            .with("model_id", Json::String("someone/custom-embed".into()))
            .unwrap()
            .with("embedding_dim", Json::from(768))
            .unwrap()
            .with("precision", Json::String("fp16".into()))
            .unwrap()
            .with("device", Json::String("cpu".into()))
            .unwrap();
        assert_eq!(custom.model_id, "someone/custom-embed");
        assert_eq!(custom.embedding_dim, 768);
        assert_eq!(custom.precision, "fp16");
        assert_eq!(custom.checks().0, Vec::<String>::new());

        #[cfg(any(feature = "embed", feature = "vision"))]
        {
            // Explicit consumer pin in the CodeRadar style: Gemma 2 / 512d /
            // int8 on CPU. It is configuration for that consumer's database,
            // not an OKFgraph global default.
            let pinned = Settings::default()
                .with("model_id", Json::String("google/embeddinggemma-2".into()))
                .unwrap()
                .with("embedding_dim", Json::from(512))
                .unwrap()
                .with("precision", Json::String("int8".into()))
                .unwrap()
                .with("device", Json::String("cpu".into()))
                .unwrap();
            assert_eq!(pinned.checks().0, Vec::<String>::new());
            check_explicit_model_precision(&pinned.model_id, &pinned.precision, "precision")
                .expect("explicit Gemma 2 int8 pin must resolve");
            use embroider::acquire::model_artifact_precision;
            use embroider::Precision;
            assert_eq!(
                model_artifact_precision("google/embeddinggemma-2", Precision::Int8),
                Precision::Int8,
                "Gemma 2 must ship a measured int8 artifact, not fall back to fp32"
            );
        }
    }

    struct FakeEngine {
        precision: &'static str,
        space: Option<String>,
    }

    impl fmt::Debug for FakeEngine {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("FakeEngine").finish()
        }
    }

    impl Embedder for FakeEngine {
        fn encode(&self, _text: &str, _task: Task) -> Result<Vec<f32>> {
            Ok(vec![0.0; 512])
        }
        fn encode_many(&self, texts: &[String], _task: Task) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![0.0; 512]).collect())
        }
        fn count_tokens(&self, text: &str) -> Result<usize> {
            Ok(text.split_whitespace().count())
        }
        fn dim(&self) -> usize {
            512
        }
        fn model_id(&self) -> &str {
            "google/embeddinggemma-2"
        }
        fn used_cuda(&self) -> bool {
            false
        }
        fn precision(&self) -> &str {
            self.precision
        }
        fn max_len(&self) -> usize {
            2048
        }
        fn space(&self) -> Option<String> {
            self.space.clone()
        }
    }

    fn pins(precision: &str, space: Option<&str>) -> Json {
        serde_json::json!({
            "empty": false,
            "pinned": {
                "model_id": "google/embeddinggemma-2",
                "precision": precision,
                "embedding_dim": 512,
                "space": space,
            }
        })
    }

    #[test]
    fn external_embed_lane_requires_a_live_identity_or_declaration() {
        let settings = Settings {
            backend: "external".into(),
            endpoint_url: "http://127.0.0.1:9".into(),
            ..Default::default()
        };
        let err = EmbedderPool::new().get(&settings).expect_err("fail closed");
        #[cfg(feature = "external")]
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE");
        #[cfg(not(feature = "external"))]
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE");
    }

    #[cfg(feature = "embed")]
    #[test]
    fn external_rerank_lane_requires_a_live_identity_or_declaration() {
        let settings = Settings {
            rerank_backend: "external".into(),
            rerank_endpoint_url: "http://127.0.0.1:9".into(),
            ..Default::default()
        };
        let err = RerankerPool::new()
            .score(&settings, "query", &["doc".into()])
            .expect_err("fail closed");
        #[cfg(feature = "external")]
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE");
        #[cfg(not(feature = "external"))]
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE");
    }

    #[cfg(feature = "vision")]
    #[test]
    fn external_vision_lane_requires_a_live_embroider_host() {
        let settings = Settings {
            image_backend: "external".into(),
            image_endpoint_url: "http://127.0.0.1:9".into(),
            ..Default::default()
        };
        let err = VisionPool::new().get(&settings).expect_err("fail closed");
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE");
    }

    /// A native vision lane answers the text model the registry pairs it with;
    /// this is the value `NativeVision::open` caches for the pairing check.
    /// Opening a real lane needs the ONNX weights, so the registry read is
    /// tested directly.
    #[cfg(feature = "vision")]
    #[test]
    fn a_native_vision_lane_names_its_registry_text_partner() {
        assert_eq!(
            NativeVision::text_partner_for("google/embeddinggemma-2-vision").as_deref(),
            Some("google/embeddinggemma-2")
        );
        assert_eq!(
            NativeVision::text_partner_for("jina-v5-omni-nano-retrieval-vision").as_deref(),
            Some("jinaai/jina-embeddings-v5-text-nano-retrieval")
        );
        // A custom repo: the registry partners nothing, so the lane claims
        // nothing and the legacy behaviour stands.
        assert_eq!(NativeVision::text_partner_for("acme/mystery-vision"), None);
        // The implicit lane: a text model the registry does not partner falls
        // back to nano vision, whose partner is another text model.
        assert_eq!(
            default_image_model_id("jinaai/jina-embeddings-v5-text-small-retrieval"),
            "jina-v5-omni-nano-retrieval-vision"
        );
        assert_eq!(
            default_image_model_id("google/embeddinggemma-2"),
            "google/embeddinggemma-2-vision"
        );
    }

    #[test]
    fn check_pins_rejects_each_settings_field() {
        let settings = Settings::default();
        let mut value = pins("fp16", None);
        value["pinned"]["model_id"] = Json::String("other/model".into());
        assert_eq!(
            check_pins(&settings, &value).unwrap_err().code,
            "MODEL_PIN_MISMATCH"
        );
        let mut value = pins("fp16", None);
        value["pinned"]["embedding_dim"] = Json::from(256);
        assert_eq!(
            check_pins(&settings, &value).unwrap_err().code,
            "DIM_MISMATCH"
        );
        let settings = Settings {
            precision: "fp32".into(),
            ..Default::default()
        };
        assert_eq!(
            check_pins(&settings, &pins("fp16", None)).unwrap_err().code,
            "PRECISION_PIN_MISMATCH"
        );
    }

    #[test]
    fn empty_graph_ignores_pin_mismatches() {
        let settings = Settings {
            model_id: "other/model".into(),
            embedding_dim: 256,
            precision: "fp32".into(),
            ..Default::default()
        };
        let mut value = pins("fp16", Some("embroider/old@rev:fp16:512:2048:mean:v1"));
        value["empty"] = Json::Bool(true);
        assert!(check_pins(&settings, &value).is_ok());
    }

    #[test]
    fn engine_pins_check_landed_precision_and_space() {
        let settings = Settings::default();
        let space = "embroider/google/embeddinggemma-2@rev:fp16:512:2048:mean:v1";
        let engine = FakeEngine {
            precision: "fp16",
            space: Some(space.into()),
        };
        assert!(check_engine_pins(&settings, &pins("fp16", Some(space)), &engine).is_ok());

        let landed_other_length = "embroider/google/embeddinggemma-2@rev:fp16:512:4096:mean:v1";
        let engine = FakeEngine {
            precision: "fp16",
            space: Some(landed_other_length.into()),
        };
        assert!(check_engine_pins(&settings, &pins("fp16", Some(space)), &engine).is_ok());

        let engine = FakeEngine {
            precision: "fp32",
            space: Some(space.into()),
        };
        assert_eq!(
            check_engine_pins(&settings, &pins("fp16", Some(space)), &engine)
                .unwrap_err()
                .code,
            "PRECISION_PIN_MISMATCH"
        );
        let landed_fp32 = "embroider/google/embeddinggemma-2@rev:fp32:512:2048:mean:v1";
        let engine = FakeEngine {
            precision: "fp16",
            space: Some(landed_fp32.into()),
        };
        assert_eq!(
            check_engine_pins(&settings, &pins("fp16", Some(space)), &engine)
                .unwrap_err()
                .code,
            "SPACE_PIN_MISMATCH"
        );
    }

    /// A declared host never lands in an embroider graph, nor the reverse;
    /// the same declared host matches itself.
    #[test]
    fn declared_hosts_and_embroider_spaces_never_mix() {
        let settings = Settings::default();
        let onnx = "embroider/google/embeddinggemma-2@rev:fp32:512:2048:text_embed:v1";
        let gguf = "declared/embeddinggemma-2@google/embeddinggemma-2:512";
        let declared = FakeEngine {
            precision: "external",
            space: Some(gguf.into()),
        };
        let err = check_engine_pins(&settings, &pins("fp32", Some(onnx)), &declared).unwrap_err();
        assert_eq!(err.code, "SPACE_PIN_MISMATCH");
        assert_eq!(err.fields["differs"], "host");
        assert_eq!(err.fields["engine_pin"], gguf);

        let embroider = FakeEngine {
            precision: "fp32",
            space: Some(onnx.into()),
        };
        let err = check_engine_pins(&settings, &pins("fp32", Some(gguf)), &embroider).unwrap_err();
        assert_eq!(err.fields["differs"], "host");

        assert!(check_engine_pins(&settings, &pins("fp32", Some(gguf)), &declared).is_ok());
        let other = FakeEngine {
            precision: "external",
            space: Some("declared/nomic-v1.5@google/embeddinggemma-2:512".into()),
        };
        let err = check_engine_pins(&settings, &pins("fp32", Some(gguf)), &other).unwrap_err();
        assert_eq!(err.fields["differs"], "space");
    }

    /// A llama.cpp host that reports its GGUF, with the declared pin 0.17.0
    /// wrote for it as an alias.
    #[derive(Debug)]
    struct GgufEngine {
        space: String,
        alias: String,
    }

    impl Embedder for GgufEngine {
        fn encode(&self, _text: &str, _task: Task) -> Result<Vec<f32>> {
            Ok(vec![0.0; 512])
        }
        fn encode_many(&self, texts: &[String], _task: Task) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![0.0; 512]).collect())
        }
        fn count_tokens(&self, text: &str) -> Result<usize> {
            Ok(text.split_whitespace().count())
        }
        fn dim(&self) -> usize {
            512
        }
        fn model_id(&self) -> &str {
            "google/embeddinggemma-2"
        }
        fn used_cuda(&self) -> bool {
            false
        }
        fn precision(&self) -> &str {
            "external"
        }
        fn max_len(&self) -> usize {
            2048
        }
        fn space(&self) -> Option<String> {
            Some(self.space.clone())
        }
        fn space_aliases(&self) -> Vec<String> {
            vec![self.alias.clone()]
        }
    }

    /// The GGUF pin: another GGUF is another space, an embroider or plain
    /// declared graph is another host, and the 0.17.0 declared pin of the
    /// same family, model and width is accepted.
    #[test]
    fn gguf_spaces_pin_the_file_and_accept_the_old_declared_pin() {
        let settings = Settings::default();
        let engine = GgufEngine {
            space: "gguf/embeddinggemma-2-bf16+pa1b2c3:512".into(),
            alias: "declared/embeddinggemma-2@google/embeddinggemma-2:512".into(),
        };
        let check = |space: &str| check_engine_pins(&settings, &pins("fp32", Some(space)), &engine);

        assert!(check("gguf/embeddinggemma-2-bf16+pa1b2c3:512").is_ok());
        assert!(check("declared/embeddinggemma-2@google/embeddinggemma-2:512").is_ok());

        let err = check("gguf/embeddinggemma-2-q8_0+p0f0f0f:512").unwrap_err();
        assert_eq!(err.code, "SPACE_PIN_MISMATCH");
        assert_eq!(err.fields["differs"], "space");

        let err = check("declared/nomic-v1.5@nomic-ai/nomic-embed-text-v1.5:512").unwrap_err();
        assert_eq!(err.fields["differs"], "host");

        let onnx = "embroider/google/embeddinggemma-2@rev:fp32:512:2048:text_embed:v1";
        let err = check(onnx).unwrap_err();
        assert_eq!(err.fields["differs"], "host");

        assert_eq!(host_kind(onnx), "embroider");
        assert_eq!(host_kind(&engine.space), "gguf");
        assert_eq!(host_kind(&engine.alias), "declared");
    }

    /// OKF-8: a pin refusal names both pins and both ways out.
    #[test]
    fn pin_refusals_are_typed_space_mismatches() {
        let settings = Settings::default();
        let space = "embroider/google/embeddinggemma-2@rev:fp16:512:2048:mean:v1";
        let landed = "embroider/google/embeddinggemma-2@rev2:fp16:512:2048:mean:v1";
        let engine = FakeEngine {
            precision: "fp16",
            space: Some(landed.into()),
        };
        let err = check_engine_pins(&settings, &pins("fp16", Some(space)), &engine).unwrap_err();
        assert_eq!(err.category(), crate::error::ErrorCategory::SpaceMismatch);
        assert_eq!(err.fields["lane"], "embed");
        assert_eq!(err.fields["db_pin"], space);
        assert_eq!(err.fields["engine_pin"], landed);
        assert_eq!(err.fields["pinned"], space, "the 0.16 fields stay");
        assert_eq!(err.fields["differs"], "revision");
        let fix = err.remedy.as_deref().unwrap();
        assert!(fix.contains("okf reembed") && fix.contains(landed), "{fix}");

        let mut value = pins("fp16", None);
        value["pinned"]["model_id"] = Json::String("other/model".into());
        let err = check_pins(&settings, &value).unwrap_err();
        assert_eq!(err.fields["db_pin"], "other/model");
        assert!(err
            .remedy
            .as_deref()
            .unwrap()
            .contains("OKFGRAPH_ALLOW_REPIN"));

        let mut value = pins("fp16", None);
        value["pinned"]["embedding_dim"] = Json::from(256);
        let err = check_pins(&settings, &value).unwrap_err();
        assert_eq!(err.fields["engine_pin"], Json::from(settings.embedding_dim));
        assert!(err
            .remedy
            .as_deref()
            .unwrap()
            .contains("cannot change the width"));
    }
}
