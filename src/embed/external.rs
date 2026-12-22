//! HTTP clients for the external embedding, rerank and vision lanes.
//!
//! This module is a transport adapter: the graph still owns every pin and
//! every vector-space decision. It mirrors the Python 0.15 contracts in
//! `okfgraph/components/external_*.py` — declared identities, OpenAI-shaped
//! embed/rerank wires, embroider identity probes, token counters, and the
//! distinction between a per-request refusal and a lane outage.

use super::{Embedder, Reranker, Task, VisionEncoder};
use crate::error::{OkfError, Result};
use crate::settings::Settings;
use base64::Engine as _;
use reqwest::blocking::Client;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use serde_json::{json, Map, Value as Json};
use std::collections::HashSet;
use std::fmt;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);
/// Bounded parallelism for bulk text/image embedding batches. One model
/// session in the host serialises inference, but several requests can queue
/// and be prepared/transferred concurrently without unbounded fan-out.
const DEFAULT_CONCURRENCY: usize = 4;
const MAX_CONCURRENCY: usize = 16;
const EMBED_TOKENIZE_PROBE: &str = "okfgraph tokenize probe for exact batch budgets";
const RERANK_TOKENIZE_PROBE: &str =
    "The quick brown fox jumps over the lazy dog while retrieval-augmented generation grounds an answer in the stored evidence.";

/// A transport outage, HTTP refusal, or malformed response from an external host.
#[derive(Debug, Clone)]
pub enum Refusal {
    Transport {
        endpoint: String,
        detail: String,
        remedy: String,
    },
    Http {
        endpoint: String,
        status: reqwest::StatusCode,
        detail: String,
        message: String,
    },
    Shape(String),
}

impl Refusal {
    fn transport(url: &str, err: &reqwest::Error, remedy: &str) -> Self {
        Self::Transport {
            endpoint: url.to_string(),
            detail: error_chain(err),
            remedy: remedy.to_string(),
        }
    }

    fn http(url: &str, status: reqwest::StatusCode, body: &str) -> Self {
        let detail: String = body.chars().take(400).collect();
        let detail = if detail.is_empty() {
            status.to_string()
        } else {
            detail
        };
        let message = format!("{url} refused {status}: {detail}");
        Self::Http {
            endpoint: url.to_string(),
            status,
            detail,
            message,
        }
    }

    fn http_status_only(url: &str, status: reqwest::StatusCode) -> Self {
        let message = format!("{url} refused {status}");
        Self::Http {
            endpoint: url.to_string(),
            status,
            detail: status.to_string(),
            message,
        }
    }

    fn shape(message: impl Into<String>) -> Self {
        Self::Shape(message.into())
    }

    fn is_transport(&self) -> bool {
        matches!(self, Self::Transport { .. })
    }

    fn is_invalid_json(&self) -> bool {
        matches!(self, Self::Shape(msg) if msg.contains("invalid JSON response"))
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Transport {
                endpoint, detail, ..
            } => write!(f, "{endpoint} is unreachable: {detail}"),
            Self::Http { message, .. } => f.write_str(message),
            Self::Shape(message) => f.write_str(message),
        }
    }
}

fn error_chain(err: &reqwest::Error) -> String {
    let mut detail = err.to_string();
    let mut source = std::error::Error::source(err);
    while let Some(cause) = source {
        detail.push_str(": ");
        detail.push_str(&cause.to_string());
        source = cause.source();
    }
    detail
}

fn configured_timeout(settings: &Settings) -> Duration {
    settings
        .http_timeout_ms
        .and_then(|ms| u64::try_from(ms).ok())
        .filter(|ms| *ms > 0)
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_TIMEOUT)
}

fn configured_concurrency(settings: &Settings) -> usize {
    settings
        .http_concurrency
        .and_then(|n| usize::try_from(n).ok())
        .map(|n| n.clamp(1, MAX_CONCURRENCY))
        .unwrap_or(DEFAULT_CONCURRENCY)
}

fn external_error(refusal: Refusal) -> OkfError {
    match refusal {
        Refusal::Transport {
            endpoint,
            detail,
            remedy,
        } => {
            let remedy = if remedy.is_empty() {
                "start the configured external host, or drop this external lane".to_string()
            } else {
                remedy
            };
            OkfError::new(
                "EXTERNAL_UNAVAILABLE",
                format!("{endpoint} is unreachable: {detail}"),
            )
            .field("endpoint", Json::String(endpoint))
            .remedy(remedy)
        }
        Refusal::Http {
            endpoint, message, ..
        } => OkfError::new("INTERNAL", message).field("endpoint", Json::String(endpoint)),
        Refusal::Shape(message) => OkfError::new("INTERNAL", message),
    }
}

pub fn normalize_endpoint(url: &str) -> String {
    let mut base = url.trim().trim_end_matches('/').to_string();
    for suffix in ["/images/embeddings", "/embeddings", "/rerank"] {
        if base.ends_with(suffix) {
            base.truncate(base.len() - suffix.len());
        }
    }
    if !base.ends_with("/v1") {
        base.push_str("/v1");
    }
    base
}

pub fn tokenize_url(normalized: &str) -> String {
    let root = normalized.strip_suffix("/v1").unwrap_or(normalized);
    format!("{}/tokenize", root.trim_end_matches('/'))
}

fn auth_headers(api_key_env: &str, lane: &str) -> Result<HeaderMap> {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if !api_key_env.is_empty() {
        let value = std::env::var(api_key_env)
            .ok()
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| {
                OkfError::new(
                    "CONFIG_INVALID",
                    format!(
                        "[{lane}] api_key_env={api_key_env} is set but the environment variable is empty or missing"
                    ),
                )
            })?;
        let value = HeaderValue::from_str(&format!("Bearer {value}"))
            .map_err(|err| OkfError::new("CONFIG_INVALID", err.to_string()))?;
        headers.insert(AUTHORIZATION, value);
    }
    Ok(headers)
}

fn run_batches_parallel<T, F>(
    batches: &[&[T]],
    total_items: usize,
    concurrency: usize,
    worker_label: &str,
    run_batch: F,
) -> Result<Vec<Vec<f32>>>
where
    T: Sync,
    F: Fn(&[T]) -> Result<Vec<Vec<f32>>> + Sync,
{
    if batches.len() == 1 || concurrency <= 1 {
        let mut out = Vec::with_capacity(total_items);
        for part in batches {
            out.extend(run_batch(part)?);
        }
        return Ok(out);
    }
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let worker_count = concurrency.min(batches.len());
    let mut slots: Vec<Option<Vec<Vec<f32>>>> = (0..batches.len()).map(|_| None).collect();
    let first_err: Mutex<Option<OkfError>> = Mutex::new(None);

    let slots_ref = Mutex::new(&mut slots);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            handles.push(scope.spawn(|| loop {
                if failed.load(Ordering::Acquire) {
                    break;
                }
                let idx = next.fetch_add(1, Ordering::AcqRel);
                if idx >= batches.len() {
                    break;
                }
                match run_batch(batches[idx]) {
                    Ok(rows) => {
                        if let Ok(mut guard) = slots_ref.lock() {
                            guard[idx] = Some(rows);
                        }
                    }
                    Err(err) => {
                        failed.store(true, Ordering::Release);
                        if let Ok(mut guard) = first_err.lock() {
                            if guard.is_none() {
                                *guard = Some(err);
                            }
                        }
                        break;
                    }
                }
            }));
        }
        for handle in handles {
            if handle.join().is_err() {
                failed.store(true, Ordering::Release);
                if let Ok(mut guard) = first_err.lock() {
                    if guard.is_none() {
                        *guard = Some(OkfError::internal(
                            format!("{worker_label} batch worker panicked"),
                            &format!("external {worker_label}"),
                        ));
                    }
                }
            }
        }
    });

    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    let mut out = Vec::with_capacity(total_items);
    for slot in slots {
        out.extend(slot.ok_or_else(|| {
            OkfError::internal(
                format!("{worker_label} batch missing result"),
                &format!("external {worker_label}"),
            )
        })?);
    }
    Ok(out)
}

fn acquire_base64_probe<'a, S>(
    probe_mutex: &'a Mutex<()>,
    state_mutex: &Mutex<S>,
    get_base64: impl Fn(&S) -> Option<bool>,
    label: &str,
) -> Result<(Option<std::sync::MutexGuard<'a, ()>>, bool)> {
    let needs_probe = {
        let state = state_mutex
            .lock()
            .map_err(|_| OkfError::internal(format!("{label} state poisoned"), "mutex"))?;
        get_base64(&state).is_none()
    };
    let mut probe_guard = if needs_probe {
        Some(
            probe_mutex
                .lock()
                .map_err(|_| OkfError::internal(format!("{label} probe poisoned"), "mutex"))?,
        )
    } else {
        None
    };
    let current = {
        let state = state_mutex
            .lock()
            .map_err(|_| OkfError::internal(format!("{label} state poisoned"), "mutex"))?;
        get_base64(&state)
    };
    if current.is_some() {
        drop(probe_guard.take());
    }
    Ok((probe_guard, current != Some(false)))
}

fn mark_base64_refused(slot: &mut Option<bool>, base: &str) {
    if !matches!(*slot, Some(true)) {
        *slot = Some(false);
        tracing::debug!("[embedding] {base} refused encoding_format=base64; using JSON arrays");
    }
}

fn post_embeddings_with_base64_fallback(
    client: &Client,
    url: &str,
    payload: &mut Json,
    headers: &HeaderMap,
    remedy: &str,
    send_base64: bool,
    mark_refused: impl FnOnce(),
) -> std::result::Result<Json, Refusal> {
    match post_json(client, url, payload, headers, remedy) {
        Ok(body) => Ok(body),
        Err(ref refusal) if send_base64 && base64_field_refused(refusal) => {
            if let Some(object) = payload.as_object_mut() {
                object.remove("encoding_format");
            }
            let body = post_json(client, url, payload, headers, remedy)?;
            mark_refused();
            Ok(body)
        }
        Err(err) => Err(err),
    }
}

fn record_base64_observation(
    slot: &mut Option<bool>,
    send_base64: bool,
    saw_base64: bool,
    saw_array: bool,
    base: &str,
) {
    if send_base64 && saw_base64 != saw_array {
        if saw_base64 {
            *slot = Some(true);
        } else if !matches!(*slot, Some(true)) {
            *slot = Some(false);
            tracing::debug!(
                "[embedding] {base} answered JSON float arrays for encoding_format=base64; using JSON arrays"
            );
        }
    }
}

fn post_json(
    client: &Client,
    url: &str,
    payload: &Json,
    headers: &HeaderMap,
    remedy: &str,
) -> std::result::Result<Json, Refusal> {
    let response = client
        .post(url)
        .headers(headers.clone())
        .json(payload)
        .send()
        .map_err(|err| Refusal::transport(url, &err, remedy))?;
    let status = response.status();
    let body = response
        .text()
        .map_err(|err| Refusal::shape(format!("{url}: could not read response: {err}")))?;
    if !status.is_success() {
        return Err(Refusal::http(url, status, &body));
    }
    serde_json::from_str(&body)
        .map_err(|err| Refusal::shape(format!("{url}: invalid JSON response: {err}")))
}

fn get_json(client: &Client, url: &str, headers: &HeaderMap) -> std::result::Result<Json, Refusal> {
    let response = client
        .get(url)
        .headers(headers.clone())
        .send()
        .map_err(|err| Refusal::transport(url, &err, ""))?;
    let status = response.status();
    let body = response
        .text()
        .map_err(|err| Refusal::shape(format!("{url}: could not read response: {err}")))?;
    if !status.is_success() {
        return Err(Refusal::http_status_only(url, status));
    }
    serde_json::from_str(&body)
        .map_err(|err| Refusal::shape(format!("{url}: invalid JSON response: {err}")))
}

/// The identity an embroider host publishes at `GET /v1/models`.
#[derive(Debug, Clone, Default)]
pub struct Identity {
    pub raw: Json,
    pub engine: String,
    pub kind: String,
    pub id: String,
    pub dim: usize,
    pub max_length: usize,
    pub family: String,
    pub precision: String,
    pub space: Option<String>,
    pub text_partner: Option<String>,
    pub text_partner_space: Option<String>,
    pub revision: String,
    pub contract: String,
    pub device: String,
    pub engine_version: Option<String>,
}

fn text(row: &Json, key: &str) -> String {
    row.get(key)
        .and_then(Json::as_str)
        .unwrap_or_default()
        .to_string()
}

fn number(row: &Json, key: &str) -> usize {
    row.get(key)
        .and_then(Json::as_i64)
        .map(|value| value.max(0) as usize)
        .unwrap_or_default()
}

impl Identity {
    fn from_row(row: &Json) -> Self {
        Self {
            engine: text(row, "engine"),
            kind: text(row, "kind"),
            id: text(row, "id"),
            dim: number(row, "dim"),
            max_length: number(row, "max_length"),
            family: text(row, "family"),
            precision: text(row, "precision"),
            space: row.get("space").and_then(Json::as_str).map(str::to_string),
            text_partner: row
                .get("text_partner")
                .and_then(Json::as_str)
                .map(str::to_string),
            text_partner_space: row
                .get("text_partner_space")
                .and_then(Json::as_str)
                .map(str::to_string),
            revision: text(row, "revision"),
            contract: text(row, "contract"),
            device: text(row, "device"),
            engine_version: row
                .get("engine_version")
                .and_then(Json::as_str)
                .map(str::to_string),
            raw: row.clone(),
        }
    }
}

/// The `meta` fields of a llama.cpp `GET /v1/models` row that the GGUF
/// space pin hashes, in this order. `ftype` is optional (older builds).
pub const GGUF_PIN_FIELDS: [&str; 6] = [
    "n_vocab",
    "n_ctx_train",
    "n_embd",
    "n_params",
    "size",
    "ftype",
];

/// What a llama.cpp host publishes about its GGUF (`data[].meta`). It
/// fingerprints the file without reading it, so it works for remote hosts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufMeta {
    /// The model file name without `.gguf` (or the `--alias`).
    pub stem: String,
    /// The first 6 hex digits of SHA-256 over [`GGUF_PIN_FIELDS`].
    pub fingerprint: String,
    pub n_embd: usize,
}

impl GgufMeta {
    pub fn from_row(row: &Map<String, Json>) -> Option<Self> {
        let meta = row.get("meta")?.as_object()?;
        let id = row.get("id")?.as_str()?;
        let mut canon = String::from("okf-gguf-pin:v1\n");
        for key in GGUF_PIN_FIELDS {
            let value = match meta.get(key) {
                Some(Json::Number(n)) => n.to_string(),
                Some(Json::String(s)) => s.clone(),
                None if key == "ftype" => String::new(),
                _ => return None,
            };
            canon.push_str(&format!("{key}={value}\n"));
        }
        let n_embd = usize::try_from(meta.get("n_embd")?.as_u64()?).ok()?;
        let digest = <sha2::Sha256 as sha2::Digest>::digest(canon.as_bytes());
        let fingerprint = digest.iter().take(3).map(|b| format!("{b:02x}")).collect();
        Some(Self {
            stem: gguf_stem(id),
            fingerprint,
            n_embd,
        })
    }
}

/// `C:/models/foo-f16.gguf` → `foo-f16`. `:` becomes `-`, since it ends a space.
fn gguf_stem(id: &str) -> String {
    let name = id.rsplit(['/', '\\']).next().unwrap_or(id);
    let name = name
        .strip_suffix(".gguf")
        .or_else(|| name.strip_suffix(".GGUF"))
        .unwrap_or(name);
    name.replace(':', "-")
}

/// The GGUF a llama.cpp host serves for `model_id`: its only `meta` row, or
/// the one whose id or alias is `model_id`.
fn select_gguf(rows: &[Map<String, Json>], model_id: &str) -> Option<GgufMeta> {
    let with_meta: Vec<&Map<String, Json>> =
        rows.iter().filter(|row| row.contains_key("meta")).collect();
    let row = match with_meta.as_slice() {
        [only] => *only,
        many => *many.iter().find(|row| {
            row.get("id").and_then(Json::as_str) == Some(model_id)
                || row
                    .get("aliases")
                    .and_then(Json::as_array)
                    .is_some_and(|a| a.iter().any(|v| v.as_str() == Some(model_id)))
        })?,
    };
    GgufMeta::from_row(row)
}

/// What `GET /v1/models` told us: an embroider identity, and every row.
#[derive(Debug, Default)]
struct Probe {
    identity: Option<Identity>,
    rows: Vec<Map<String, Json>>,
}

fn is_transient_probe_status(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 429 | 502 | 503 | 504)
}

fn probe_identity(client: &Client, endpoint: &str, headers: &HeaderMap) -> Result<Probe> {
    let url = format!("{}/models", normalize_endpoint(endpoint));
    match get_json(client, &url, headers) {
        Ok(body) => {
            let rows: Vec<Map<String, Json>> = body
                .get("data")
                .and_then(Json::as_array)
                .into_iter()
                .flatten()
                .filter_map(Json::as_object)
                .cloned()
                .collect();
            let identity = rows
                .iter()
                .find(|row| row.get("engine").and_then(Json::as_str) == Some("embroider"))
                .map(|row| Identity::from_row(&Json::Object(row.clone())));
            Ok(Probe { identity, rows })
        }
        // Identity is optional for text/rerank: a server without the route
        // or with a non-JSON answer keeps the declared contract. A transient
        // gateway/rate-limit status retries; other refusals (401/500) are real
        // configuration errors, not an invitation to guess.
        Err(Refusal::Http { status, .. }) if matches!(status.as_u16(), 404 | 405 | 501) => {
            Ok(Probe::default())
        }
        Err(ref err) if err.is_invalid_json() => Ok(Probe::default()),
        Err(refusal @ Refusal::Http { status, .. }) if is_transient_probe_status(status) => {
            let endpoint = match &refusal {
                Refusal::Http { endpoint, .. } => endpoint.clone(),
                _ => url,
            };
            Err(OkfError::new("EXTERNAL_UNAVAILABLE", refusal.to_string())
                .field("endpoint", Json::String(endpoint))
                .remedy("wait for the host to finish starting or recover, then retry"))
        }
        Err(Refusal::Transport {
            endpoint, detail, ..
        }) => Err(OkfError::new(
            "EXTERNAL_UNAVAILABLE",
            format!("{endpoint} is unreachable: {detail}"),
        )
        .field("endpoint", Json::String(endpoint))
        .remedy("start the host, or declare the lane's contract explicitly")),
        Err(other) => Err(OkfError::new("CONFIG_INVALID", other.to_string())),
    }
}

/// Extract the `count` or `tokens` field from a `/tokenize` response.
fn token_count(body: &Json) -> Option<usize> {
    if let Some(count) = body.get("count").and_then(Json::as_u64) {
        return Some(count as usize);
    }
    body.get("tokens").and_then(Json::as_array).map(Vec::len)
}

fn http_client(timeout: Duration) -> Result<Client> {
    Client::builder()
        .timeout(timeout)
        .build()
        .map_err(|err| OkfError::internal(err.to_string(), "reqwest::Client"))
}

/// Decode one `data[]` row: a JSON float array (the fallback every OpenAI
/// host answers) or a base64 string of little-endian f32 bytes, which is what
/// `encoding_format: "base64"` asks for. The bool says which shape arrived.
/// Whether a refusal means the endpoint did not accept the `encoding_format`
/// field, so the JSON-array fallback should be tried without it.
fn base64_field_refused(refusal: &Refusal) -> bool {
    let Refusal::Http { status, detail, .. } = refusal else {
        return false;
    };
    // 415/501 explicitly say the media/feature is unsupported; 400/422 are
    // generic request errors, so require the body to name encoding_format (or
    // base64) before retrying without the field. Context-length, malformed
    // image and unknown-model refusals must not duplicate the POST.
    match status.as_u16() {
        415 | 501 => true,
        400 | 422 => {
            let lower = detail.to_ascii_lowercase();
            lower.contains("encoding_format")
                || lower.contains("encoding format")
                || lower.contains("base64")
        }
        _ => false,
    }
}

fn decode_embedding(row: &Json, url: &str) -> std::result::Result<(Vec<f32>, bool), Refusal> {
    let value = row
        .get("embedding")
        .ok_or_else(|| Refusal::shape(format!("{url}: row without an embedding")))?;
    match value {
        Json::Array(items) => {
            let values = items
                .iter()
                .map(|item| {
                    let number = item.as_f64().ok_or_else(|| {
                        Refusal::shape(format!("{url}: embedding value is not a number"))
                    })?;
                    let value = number as f32;
                    if !value.is_finite() {
                        return Err(Refusal::shape(format!(
                            "{url}: embedding value is not finite (NaN or infinity)"
                        )));
                    }
                    Ok(value)
                })
                .collect::<std::result::Result<Vec<f32>, _>>()?;
            Ok((values, false))
        }
        Json::String(encoded) => {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(encoded))
                .map_err(|err| Refusal::shape(format!("{url}: embedding is not base64: {err}")))?;
            if bytes.len() % 4 != 0 {
                return Err(Refusal::shape(format!(
                    "{url}: base64 embedding is {} bytes, not a whole number of little-endian f32 values",
                    bytes.len()
                )));
            }
            let values: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect();
            if let Some(index) = values.iter().position(|value| !value.is_finite()) {
                return Err(Refusal::shape(format!(
                    "{url}: base64 embedding value at index {index} is not finite (NaN or infinity)"
                )));
            }
            Ok((values, true))
        }
        _ => Err(Refusal::shape(format!("{url}: row without an embedding"))),
    }
}

/// Put `data[]` rows in input order. OpenAI-compatible hosts carry each row's
/// `index`; when any row names one, every row must name a unique in-range
/// index. Hosts that omit `index` keep their response order.
fn ordered_embedding_rows<'a>(
    rows: &'a [Json],
    expected: usize,
    url: &str,
) -> Result<Vec<&'a Json>> {
    debug_assert_eq!(rows.len(), expected);
    let any_index = rows.iter().any(|row| row.get("index").is_some());
    if !any_index {
        return Ok(rows.iter().collect());
    }
    let mut ordered: Vec<Option<&Json>> = vec![None; expected];
    for row in rows {
        let raw = row
            .get("index")
            .ok_or_else(|| {
                OkfError::new(
                    "INTERNAL",
                    format!("{url}: some embedding rows carry an index and some do not"),
                )
            })?
            .as_u64()
            .ok_or_else(|| {
                OkfError::new(
                    "INTERNAL",
                    format!("{url}: embedding row index is not a non-negative integer"),
                )
            })?;
        let index = usize::try_from(raw).map_err(|_| {
            OkfError::new(
                "INTERNAL",
                format!("{url}: embedding row index {raw} is out of range 0..{expected}"),
            )
        })?;
        if index >= expected {
            return Err(OkfError::new(
                "INTERNAL",
                format!("{url}: embedding row index {index} is out of range 0..{expected}"),
            ));
        }
        if ordered[index].is_some() {
            return Err(OkfError::new(
                "INTERNAL",
                format!("{url}: duplicate embedding row index {index}"),
            ));
        }
        ordered[index] = Some(row);
    }
    Ok(ordered
        .into_iter()
        .map(|row| row.expect("validated unique in-range embedding indexes"))
        .collect())
}

/// A chars/token prior measured from a GGUF header's vocabulary.
///
/// Port of `okfgraph/components/gguf_meta.py`: no tokenizer crate enters the
/// graph; only the header's `tokenizer.ggml.tokens` array is read and matched
/// greedily against a fixed English probe.
fn chars_per_token_from_gguf(path: &str) -> std::result::Result<f64, String> {
    const MIN_VOCAB: u64 = 1000;
    const MAX_KV_PAIRS: u64 = 4096;
    const MAX_STRING: u64 = 1 << 22;
    const MAX_TOKEN_STR: usize = 48;
    const MAX_KV_SCAN: u64 = 4_000_000;
    const PROBE: &str = "Retrieval-augmented generation grounds an answer in the evidence a knowledge graph stores: every concept, title and chunk of text is mapped into one vector space, where cosine similarity finds the nearest neighbours. In 2024 open embedding models reached 768 or 1024 dimensions, with matryoshka truncation trading a little accuracy for much smaller vectors. The declared contract matters — prefixes such as search_query: and search_document: flavour each side of retrieval, mean pooling keeps long passages stable, and a careful batch budget keeps memory flat while encoding 4,096 rows. ";

    fn read_exact(
        file: &mut std::fs::File,
        len: usize,
        what: &str,
    ) -> std::result::Result<Vec<u8>, String> {
        let mut bytes = vec![0u8; len];
        file.read_exact(&mut bytes)
            .map_err(|_| format!("truncated GGUF header ({what})"))?;
        Ok(bytes)
    }

    fn u32le(file: &mut std::fs::File) -> std::result::Result<u32, String> {
        let bytes = read_exact(file, 4, "u32")?;
        Ok(u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
    }

    fn u64le(file: &mut std::fs::File) -> std::result::Result<u64, String> {
        let bytes = read_exact(file, 8, "u64")?;
        Ok(u64::from_le_bytes(bytes.try_into().expect("8 bytes")))
    }

    fn string(file: &mut std::fs::File) -> std::result::Result<String, String> {
        let len = u64le(file)?;
        if len > MAX_STRING {
            return Err(format!("header string too long: {len}"));
        }
        let bytes = read_exact(file, len as usize, "string")?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn skip(file: &mut std::fs::File, kind: u32) -> std::result::Result<(), String> {
        let size = match kind {
            0 | 1 | 7 | 10 | 11 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            12 => 8,
            8 => {
                string(file)?;
                return Ok(());
            }
            9 => {
                let element = u32le(file)?;
                let count = u64le(file)?;
                if element == 9 {
                    return Err("nested arrays are not supported".into());
                }
                if element == 8 {
                    for _ in 0..count.min(MAX_KV_SCAN) {
                        string(file)?;
                    }
                    return Ok(());
                }
                let width = match element {
                    0 | 1 | 7 | 10 | 11 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    12 => 8,
                    other => return Err(format!("unknown GGUF value type {other}")),
                };
                file.seek(SeekFrom::Current((count * width) as i64))
                    .map_err(|err| err.to_string())?;
                return Ok(());
            }
            other => return Err(format!("unknown GGUF value type {other}")),
        };
        file.seek(SeekFrom::Current(size as i64))
            .map(|_| ())
            .map_err(|err| err.to_string())
    }

    let mut file = std::fs::File::open(path).map_err(|err| err.to_string())?;
    if read_exact(&mut file, 4, "magic")? != b"GGUF" {
        return Err("not a GGUF file (no GGUF magic)".into());
    }
    let version = u32le(&mut file)?;
    if version < 2 {
        return Err(format!("GGUF v{version} unsupported (need v2+)"));
    }
    let _tensors = u64le(&mut file)?;
    let kv_count = u64le(&mut file)?;
    for _ in 0..kv_count.min(MAX_KV_PAIRS) {
        let key = string(&mut file)?;
        let kind = u32le(&mut file)?;
        if key == "tokenizer.ggml.tokens" {
            if kind != 9 {
                return Err(format!(
                    "tokenizer.ggml.tokens is a type-{kind} array, not strings"
                ));
            }
            if u32le(&mut file)? != 8 {
                return Err("tokenizer.ggml.tokens is not a string array".into());
            }
            let count = u64le(&mut file)?;
            if !(MIN_VOCAB..=MAX_KV_SCAN).contains(&count) {
                return Err(format!("impossible vocab size: {count}"));
            }
            let mut tokens = Vec::with_capacity(count as usize);
            for _ in 0..count {
                tokens.push(string(&mut file)?);
            }
            let specials = tokens
                .iter()
                .filter(|token| token.starts_with('<') && token.ends_with('>'))
                .count();
            if specials * 3 >= tokens.len() {
                return Err(format!(
                    "vocab looks like special tokens only ({specials}/{})",
                    tokens.len()
                ));
            }
            let mut pieces = HashSet::new();
            for raw in tokens {
                if raw.is_empty() || raw.chars().count() > MAX_TOKEN_STR {
                    continue;
                }
                if raw.starts_with('<') && raw.ends_with('>') {
                    continue;
                }
                pieces.insert(raw.clone());
                if raw.contains('\u{2581}') {
                    pieces.insert(raw.replace('\u{2581}', " "));
                }
                if raw.contains('\u{120}') {
                    pieces.insert(raw.replace('\u{120}', " "));
                }
            }
            if pieces.is_empty() {
                return Err("no usable pieces in the vocabulary".into());
            }
            let max_len = pieces
                .iter()
                .map(|piece| piece.chars().count())
                .max()
                .unwrap_or(1);
            let probe: Vec<char> = PROBE.chars().collect();
            let mut index = 0;
            let (mut chars, mut count) = (0usize, 0usize);
            while index < probe.len() {
                let mut matched = None;
                for width in (1..=max_len.min(probe.len() - index)).rev() {
                    let candidate: String = probe[index..index + width].iter().collect();
                    if pieces.contains(&candidate) {
                        matched = Some(width);
                        break;
                    }
                }
                let width = matched.unwrap_or(1);
                chars += width;
                count += 1;
                index += width;
            }
            if count == 0 {
                return Err("the probe tokenised to nothing".into());
            }
            let prior = chars as f64 / count as f64;
            if !(1.0..=64.0).contains(&prior) {
                return Err(format!("implausible prior: {prior:.2} chars/token"));
            }
            return Ok(prior);
        }
        skip(&mut file, kind)?;
    }
    Err(format!("no tokenizer.ggml.tokens array in {path}'s header"))
}

// ── text embeddings ──────────────────────────────────────────────────────

/// The space a declared (identity-less) embed host writes. It names the
/// family (prefixes and pooling), the model id and the width; it never
/// parses as an embroider space, so it never matches one.
pub fn declared_space(family: &str, model_id: &str, dim: usize) -> String {
    format!("declared/{family}@{model_id}:{dim}")
}

/// The space a llama.cpp host writes: `gguf/<stem>+p<6hex>:<dim>`, where
/// `<6hex>` fingerprints the GGUF the host reports ([`GgufMeta`]). Another
/// file or quantization under the same name gets another space.
pub fn gguf_space(meta: &GgufMeta, dim: usize) -> String {
    format!("gguf/{}+p{}:{dim}", meta.stem, meta.fingerprint)
}

fn parse_prefixes(settings: &Settings) -> Result<Map<String, Json>> {
    let raw = settings.embed_prefixes.trim();
    if raw.is_empty() || raw == "none" {
        return Ok(Map::new());
    }
    if let Some(family) = crate::meta::models::external_family(raw) {
        return Ok([
            (
                "Query".to_string(),
                Json::String(family.query_prefix.into()),
            ),
            (
                "Document".to_string(),
                Json::String(family.document_prefix.into()),
            ),
        ]
        .into_iter()
        .collect());
    }
    if raw.starts_with('{') {
        return Err(OkfError::new(
            "CONFIG_INVALID",
            "embed_prefixes: inline JSON is not a declarations surface — use 'none', a built-in family name, or 'Task=prefix|Task=prefix' pairs",
        ));
    }
    let mut out = Map::new();
    for pair in raw.split('|') {
        let (key, value) = pair.split_once('=').ok_or_else(|| {
            OkfError::new(
                "CONFIG_INVALID",
                format!("embed_prefixes entry without '=': {pair}"),
            )
        })?;
        let key = key.trim();
        if !matches!(key, "Query" | "Document") {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!(
                    "embed_prefixes task keys must be in [\"Document\", \"Query\"], got '{key}'"
                ),
            ));
        }
        out.insert(key.to_string(), Json::String(value.to_string()));
    }
    Ok(out)
}

pub struct ExternalEmbedder {
    base: String,
    client: Client,
    headers: HeaderMap,
    model_id: String,
    family: String,
    dim: usize,
    native_dim: usize,
    ladder: Vec<usize>,
    max_tokens: usize,
    prefixes: Map<String, Json>,
    counter_declared: String,
    counter_gguf: String,
    chars_per_token: f64,
    identity: Option<Identity>,
    /// The GGUF a declared llama.cpp host reported; pins `gguf/...`.
    gguf: Option<GgufMeta>,
    batch_size: usize,
    concurrency: usize,
    state: Mutex<ExternalEmbedState>,
    /// Serializes the first `encoding_format: "base64"` probe batch so a host
    /// that rejects the field is not hit `concurrency` times at startup.
    base64_probe: Mutex<()>,
}

#[derive(Default)]
struct ExternalEmbedState {
    counter: String,
    counter_ready: bool,
    cpt: f64,
    renorm_fallback: bool,
    /// `None` asks with `encoding_format: "base64"`; `Some(true)` keeps it,
    /// `Some(false)` means the endpoint answered JSON float arrays and we
    /// stop asking (the required fallback).
    base64: Option<bool>,
}

impl fmt::Debug for ExternalEmbedder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalEmbedder")
            .field("model_id", &self.model_id)
            .field("family", &self.family)
            .field("dim", &self.dim)
            .field("endpoint", &self.base)
            .finish()
    }
}

impl ExternalEmbedder {
    pub fn open(settings: &Settings) -> Result<Self> {
        Self::open_with_options(
            settings,
            configured_timeout(settings),
            configured_concurrency(settings),
        )
    }

    /// Open with an explicit transport timeout (default 120 s).
    pub fn open_with_timeout(settings: &Settings, timeout: Duration) -> Result<Self> {
        Self::open_with_options(settings, timeout, DEFAULT_CONCURRENCY)
    }

    /// Open with an explicit transport timeout and concurrency bound for
    /// parallel batches (clamped to 1..=16; default 4).
    pub fn open_with_options(
        settings: &Settings,
        timeout: Duration,
        concurrency: usize,
    ) -> Result<Self> {
        let base = normalize_endpoint(&settings.endpoint_url);
        let client = http_client(timeout)?;
        let headers = auth_headers(&settings.api_key_env, "embedding")?;
        let mut identity = None;
        let mut gguf = None;
        if settings.embed_identity == "auto" {
            match probe_identity(&client, &base, &headers) {
                Ok(probe) => {
                    if probe.identity.is_none() {
                        gguf = select_gguf(&probe.rows, &settings.model_id);
                    }
                    identity = probe.identity;
                }
                Err(err) if !settings.embed_family.is_empty() => {
                    tracing::warn!(
                        "[embedding] identity probe failed ({err}); using the declared '{}' contract",
                        settings.embed_family
                    );
                }
                Err(err) if err.code == "EXTERNAL_UNAVAILABLE" => return Err(err),
                Err(err) => {
                    return Err(OkfError::new(
                        "CONFIG_INVALID",
                        format!("[embedding] can't ask the endpoint who it is ({err}) and no embed_family is declared: start the host, or declare the family"),
                    ));
                }
            }
        }
        let (family, dim, native_dim, ladder, max_tokens, prefixes, counter, identity) =
            if let Some(row) = identity {
                if row.kind != "embed" {
                    return Err(OkfError::new(
                        "CONFIG_INVALID",
                        format!(
                            "[embedding] {base} serves a '{}' model ({}), not text embeddings",
                            row.kind, row.id
                        ),
                    ));
                }
                if row.id != settings.model_id {
                    return Err(OkfError::new(
                        "CONFIG_INVALID",
                        format!(
                            "[embedding] {base} serves {}, but embedding.model_id is {}: point endpoint_url at a host for {}, or set model_id to {}",
                            row.id, settings.model_id, row.id, row.id
                        ),
                    ));
                }
                if row.dim != settings.embedding_dim as usize {
                    return Err(OkfError::new(
                        "CONFIG_INVALID",
                        format!(
                            "[embedding] {base} serves {}-wide vectors but the graph is {}-wide: open the host at width {}",
                            row.dim, settings.embedding_dim, settings.embedding_dim
                        ),
                    ));
                }
                if !settings.embed_family.is_empty() {
                    let host_family = if row.family.is_empty() {
                        row.id.rsplit('/').next().unwrap_or_default().to_string()
                    } else {
                        row.family.clone()
                    };
                    if settings.embed_family != host_family {
                        return Err(OkfError::new(
                            "CONFIG_INVALID",
                            format!(
                                "[embedding] embed_family='{}' but the embroider host at {base} serves family '{host_family}': drop embed_family or make it agree",
                                settings.embed_family
                            ),
                        ));
                    }
                }
                if !matches!(settings.embed_prefixes.trim(), "" | "none") {
                    return Err(OkfError::new(
                        "CONFIG_INVALID",
                        format!(
                            "[embedding] embed_prefixes='{}', but the embroider host at {base} applies {}'s own prompts: drop embed_prefixes",
                            settings.embed_prefixes, settings.model_id
                        ),
                    ));
                }
                let family = if row.family.is_empty() {
                    settings.model_id.clone()
                } else {
                    row.family.clone()
                };
                (
                    family,
                    row.dim,
                    row.dim,
                    Vec::new(),
                    row.max_length.max(64),
                    Map::new(),
                    "server-tokenize".to_string(),
                    Some(row),
                )
            } else {
                let family = settings.embed_family.clone();
                if family.is_empty() {
                    return Err(OkfError::new(
                        "CONFIG_INVALID",
                        "[embedding] embed_family must be a short declared family name (no '/'), got '' (only an embroider host names its own family)",
                    ));
                }
                let prefixes = parse_prefixes(settings)?;
                if !matches!(
                    settings.embed_pooling.as_str(),
                    "" | "mean" | "last" | "cls"
                ) {
                    return Err(OkfError::new(
                        "CONFIG_INVALID",
                        format!(
                            "[embedding] embed_pooling must be mean/last/cls, got '{}'",
                            settings.embed_pooling
                        ),
                    ));
                }
                let dim = settings.embedding_dim as usize;
                let (native_dim, ladder) = match crate::meta::models::external_family(&family) {
                    Some(known) => (known.native_dim, known.ladder.to_vec()),
                    None => (dim, Vec::new()),
                };
                if dim != native_dim && !ladder.contains(&dim) {
                    return Err(OkfError::new(
                        "CONFIG_INVALID",
                        format!(
                            "{family}: embedding_dim={dim} is neither its native dim {native_dim} nor on its declared Matryoshka ladder {ladder:?}"
                        ),
                    ));
                }
                if let Some(meta) = &gguf {
                    let known = crate::meta::models::external_family(&family);
                    if known.is_some_and(|k| k.native_dim != meta.n_embd) || dim > meta.n_embd {
                        return Err(OkfError::new(
                            "CONFIG_INVALID",
                            format!(
                                "[embedding] {base} serves {} ({}-wide), which does not fit embed_family='{family}' at embedding_dim={dim}: point endpoint_url at the right GGUF, or fix the family and width",
                                meta.stem, meta.n_embd
                            ),
                        ));
                    }
                }
                (
                    family,
                    dim,
                    native_dim,
                    ladder,
                    settings.embed_max_tokens.max(64) as usize,
                    prefixes,
                    settings.embed_counter.clone(),
                    None,
                )
            };
        let state = ExternalEmbedState {
            counter: counter.clone(),
            ..Default::default()
        };
        Ok(Self {
            base,
            client,
            headers,
            model_id: settings.model_id.clone(),
            family,
            dim,
            native_dim,
            ladder,
            max_tokens,
            prefixes,
            counter_declared: counter,
            counter_gguf: settings.embed_counter_gguf.clone(),
            chars_per_token: settings.embed_chars_per_token,
            identity,
            gguf,
            batch_size: (settings.batch_size.max(1) as usize).min(256),
            concurrency: concurrency.clamp(1, MAX_CONCURRENCY),
            state: Mutex::new(state),
            base64_probe: Mutex::new(()),
        })
    }

    fn remedy(&self) -> String {
        format!(
            "start the embedding host at {}, or set embedding.backend='embroider' to run the crate lane in this process",
            self.base
        )
    }

    fn prefix(&self, text: &str, task: &str) -> String {
        let prefix = self.prefixes.get(task).and_then(Json::as_str).or_else(|| {
            if matches!(
                task,
                "Query" | "retrieval-query" | "searchquery" | "question"
            ) {
                self.prefixes.get("Query").and_then(Json::as_str)
            } else {
                None
            }
        });
        match prefix {
            Some(prefix) if !text.starts_with(prefix) => format!("{prefix}{text}"),
            _ => text.to_string(),
        }
    }

    fn post_embed(&self, texts: &[String], task: &str) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let batches: Vec<&[String]> = texts.chunks(self.batch_size).collect();
        run_batches_parallel(
            &batches,
            texts.len(),
            self.concurrency,
            "embedding",
            |part| self.post_embed_batch(part, task),
        )
    }

    fn post_embed_batch(&self, part: &[String], task: &str) -> Result<Vec<Vec<f32>>> {
        let want_mrl = !self.ladder.is_empty() && self.dim != self.native_dim;
        let input: Vec<String> = part.iter().map(|text| self.prefix(text, task)).collect();
        let mut payload = Map::new();
        payload.insert("model".into(), Json::String(self.model_id.clone()));
        payload.insert(
            "input".into(),
            Json::Array(input.iter().cloned().map(Json::String).collect()),
        );
        if self.identity.is_some() {
            payload.insert("task".into(), Json::String(task.to_string()));
        }
        let (_probe_guard, send_base64) = acquire_base64_probe(
            &self.base64_probe,
            &self.state,
            |state| state.base64,
            "external embed",
        )?;
        let renorm_fallback = self
            .state
            .lock()
            .map_err(|_| OkfError::internal("external embed state poisoned", "mutex"))?
            .renorm_fallback;
        if want_mrl && !renorm_fallback {
            payload.insert("dimensions".into(), Json::from(self.dim as u64));
        }
        if send_base64 {
            payload.insert("encoding_format".into(), Json::String("base64".into()));
        }
        let url = format!("{}/embeddings", self.base);
        let mut payload = Json::Object(payload);
        let body = post_embeddings_with_base64_fallback(
            &self.client,
            &url,
            &mut payload,
            &self.headers,
            &self.remedy(),
            send_base64,
            || {
                if let Ok(mut state) = self.state.lock() {
                    mark_base64_refused(&mut state.base64, &self.base);
                }
            },
        )
        .map_err(external_error)?;
        let rows = body
            .get("data")
            .and_then(Json::as_array)
            .ok_or_else(|| OkfError::new("INTERNAL", format!("{url}: no data in response")))?;
        if rows.len() != input.len() {
            return Err(OkfError::new(
                "INTERNAL",
                format!("expected {} embeddings, got {}", input.len(), rows.len()),
            ));
        }
        let rows = ordered_embedding_rows(rows, input.len(), &url)?;
        let mut out = Vec::with_capacity(rows.len());
        let mut saw_base64 = false;
        let mut saw_array = false;
        for row in rows {
            let (values, is_base64) = decode_embedding(row, &url).map_err(external_error)?;
            saw_base64 |= is_base64;
            saw_array |= !is_base64;
            out.push(self.apply_mrl(values, want_mrl, &url)?);
        }
        if let Ok(mut state) = self.state.lock() {
            record_base64_observation(
                &mut state.base64,
                send_base64,
                saw_base64,
                saw_array,
                &self.base,
            );
        }
        Ok(out)
    }

    fn apply_mrl(&self, vector: Vec<f32>, want_mrl: bool, url: &str) -> Result<Vec<f32>> {
        if vector.len() == self.dim {
            return Ok(vector);
        }
        if want_mrl
            && vector.len() == self.native_dim
            && (self.dim == self.native_dim || self.ladder.contains(&self.dim))
        {
            let mut state = self
                .state
                .lock()
                .map_err(|_| OkfError::internal("external embed state poisoned", "mutex"))?;
            if !state.renorm_fallback {
                state.renorm_fallback = true;
                tracing::warn!(
                    "[embedding] endpoint returned native dim {}; slicing to {} client-side (Matryoshka fallback)",
                    vector.len(),
                    self.dim
                );
            }
            let mut head: Vec<f32> = vector.into_iter().take(self.dim).collect();
            let norm: f32 = head.iter().map(|value| value * value).sum::<f32>().sqrt();
            if norm > 0.0 {
                for value in &mut head {
                    *value /= norm;
                }
            }
            return Ok(head);
        }
        Err(OkfError::new(
            "INTERNAL",
            format!(
                "embedding width {} != expected {} (native {}) at {url}",
                vector.len(),
                self.dim,
                self.native_dim
            ),
        ))
    }

    fn ensure_counter(&self) -> Result<()> {
        let ready = self
            .state
            .lock()
            .map_err(|_| OkfError::internal("external embed state poisoned", "mutex"))?
            .counter_ready;
        if ready {
            return Ok(());
        }
        let mut state = self
            .state
            .lock()
            .map_err(|_| OkfError::internal("external embed state poisoned", "mutex"))?;
        if state.counter_ready {
            return Ok(());
        }
        let declared = self.counter_declared.clone();
        let mut ok = true;
        match declared.as_str() {
            "server-tokenize" => {
                ok = self.probe_tokenize().is_ok();
            }
            "declared" => {
                state.cpt = self.chars_per_token;
            }
            "gguf-meta" => match chars_per_token_from_gguf(&self.counter_gguf) {
                Ok(prior) => {
                    state.cpt = prior;
                }
                Err(err) => {
                    tracing::warn!(
                        "[embedding] embed_counter_gguf={}: {err}; degrading to the heuristic",
                        self.counter_gguf
                    );
                    ok = false;
                }
            },
            "heuristic" => {}
            other => {
                return Err(OkfError::new(
                    "CONFIG_INVALID",
                    format!("[embedding] embed_counter must be one of [server-tokenize, gguf-meta, declared, heuristic], got '{other}'"),
                ));
            }
        }
        if !ok {
            state.counter = "heuristic-fallback".into();
            tracing::warn!(
                "[embedding] embed_counter={declared} is unavailable; token counts degrade to the len/4 heuristic — budgets are approximate"
            );
        } else if declared == "heuristic" {
            tracing::warn!(
                "[embedding] external engine '{}' counts tokens heuristically (len/4); budgets are approximate",
                self.family
            );
        }
        state.counter_ready = true;
        Ok(())
    }

    fn probe_tokenize(&self) -> Result<usize> {
        self.server_count(EMBED_TOKENIZE_PROBE)
    }

    fn server_count(&self, text: &str) -> Result<usize> {
        let url = tokenize_url(&self.base);
        let payload = json!({"content": text});
        let body = post_json(&self.client, &url, &payload, &self.headers, &self.remedy())
            .map_err(external_error)?;
        token_count(&body).ok_or_else(|| {
            OkfError::new("INTERNAL", format!("{url}: answer carried no token list"))
        })
    }

    fn count(&self, text: &str) -> Result<usize> {
        self.ensure_counter()?;
        let state = self
            .state
            .lock()
            .map_err(|_| OkfError::internal("external embed state poisoned", "mutex"))?;
        match state.counter.as_str() {
            "server-tokenize" => {
                drop(state);
                self.server_count(text)
            }
            "gguf-meta" | "declared" => {
                let cpt = state.cpt;
                Ok((text.chars().count() as f64 / cpt).ceil().max(1.0) as usize)
            }
            _ => Ok((text.chars().count() / 4).max(8)),
        }
    }

    pub fn counter(&self) -> Result<String> {
        self.ensure_counter()?;
        Ok(self
            .state
            .lock()
            .map_err(|_| OkfError::internal("external embed state poisoned", "mutex"))?
            .counter
            .clone())
    }

    pub fn honours_dimensions(&self) -> bool {
        self.state
            .lock()
            .map(|state| !state.renorm_fallback)
            .unwrap_or(true)
    }

    pub fn spec_report(&self) -> Result<Json> {
        let counter = self.counter()?;
        let mut report = json!({
            "backend": "external",
            "family": self.family,
            "model_id": self.model_id,
            "endpoint": self.base,
            "dim": self.dim,
            "native_dim": self.native_dim,
            "matryoshka": self.ladder,
            "max_tokens": self.max_tokens,
            "pooling": if self.identity.is_some() { "host" } else { "declared" },
            "prefixes": self.prefixes,
            "counter": self.counter_declared,
            "counter_gguf": self.counter_gguf,
            "counter_effective": counter,
            "identity": if self.identity.is_some() { "embroider" } else { "declared" },
            "batch_size": self.batch_size,
            "concurrency": self.concurrency,
            "encoding_format": match self.state.lock().ok().and_then(|s| s.base64) {
                Some(true) => "base64",
                Some(false) => "json",
                None => "requested-base64",
            },
        });
        if let Some(identity) = &self.identity {
            report["precision"] = Json::String(identity.precision.clone());
            report["space"] = identity.space.clone().map_or(Json::Null, Json::String);
            report["engine_version"] = identity
                .engine_version
                .clone()
                .map_or(Json::Null, Json::String);
            report["device"] = Json::String(identity.device.clone());
        }
        if let Some(meta) = &self.gguf {
            report["gguf"] =
                json!({"stem": meta.stem, "fingerprint": meta.fingerprint, "n_embd": meta.n_embd});
            report["space"] = self.space().map_or(Json::Null, Json::String);
        }
        Ok(report)
    }

    pub fn encode_one(&self, text: &str, task: &str) -> Result<Vec<f32>> {
        self.post_embed(&[text.to_string()], task)?
            .into_iter()
            .next()
            .ok_or_else(|| OkfError::new("INTERNAL", "external embedder returned no vector"))
    }

    pub fn encode_many(&self, texts: &[String], task: &str) -> Result<Vec<Vec<f32>>> {
        self.post_embed(texts, task)
    }

    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        self.count(text)
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn precision(&self) -> &str {
        self.identity
            .as_ref()
            .map(|row| row.precision.as_str())
            .filter(|value| !value.is_empty())
            .unwrap_or("external")
    }

    /// The vector space this lane writes. An embroider host names its own.
    /// A declared host gets `declared/<family>@<model_id>:<dim>`: its
    /// numerics are the owner's, but it is never the in-process engine's
    /// space, so the space pin keeps the two from mixing either way.
    /// A llama.cpp host that reports its GGUF gets `gguf/<stem>+p<6hex>:<dim>`.
    pub fn space(&self) -> Option<String> {
        match (&self.identity, &self.gguf) {
            (Some(row), _) => row.space.clone(),
            (None, Some(meta)) => Some(gguf_space(meta, self.dim)),
            (None, None) => Some(declared_space(&self.family, &self.model_id, self.dim)),
        }
    }

    /// Older pins this session's space accepts and upgrades: a GGUF host
    /// accepts the `declared/...` pin 0.17.0 wrote for the same family,
    /// model id and width.
    pub fn space_aliases(&self) -> Vec<String> {
        match (&self.identity, &self.gguf) {
            (None, Some(_)) => vec![declared_space(&self.family, &self.model_id, self.dim)],
            _ => Vec::new(),
        }
    }

    pub fn used_cuda(&self) -> bool {
        false
    }

    pub fn max_len(&self) -> usize {
        self.max_tokens
    }
}

// ── rerank ───────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RerankDialect {
    Standard,
    Tei,
}

pub struct ExternalReranker {
    base: String,
    standard_url: String,
    tei_url: String,
    count_url: String,
    client: Client,
    headers: HeaderMap,
    model_id: String,
    family: String,
    max_tokens: usize,
    count: String,
    identity: Option<Identity>,
    state: Mutex<RerankState>,
}

#[derive(Default)]
struct RerankState {
    dialect: Option<RerankDialect>,
    down: Option<String>,
    count: String,
    count_probe_done: bool,
}

impl fmt::Debug for ExternalReranker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalReranker")
            .field("model_id", &self.model_id)
            .field("endpoint", &self.standard_url)
            .field("family", &self.family)
            .finish()
    }
}

impl ExternalReranker {
    pub fn open(settings: &Settings) -> Result<Self> {
        Self::open_with_timeout(settings, configured_timeout(settings))
    }

    /// Open with an explicit transport timeout (default 120 s).
    pub fn open_with_timeout(settings: &Settings, timeout: Duration) -> Result<Self> {
        let base = normalize_endpoint(&settings.rerank_endpoint_url)
            .trim_end_matches("/v1")
            .trim_end_matches('/')
            .to_string();
        let client = http_client(timeout)?;
        let headers = auth_headers(&settings.rerank_api_key_env, "rerank")?;
        let mut identity = None;
        if settings.rerank_identity == "auto" {
            match probe_identity(&client, &base, &headers) {
                Ok(probe) => identity = probe.identity,
                Err(err) if !settings.rerank_family.is_empty() => {
                    tracing::warn!(
                        "[rerank] identity probe failed ({err}); using the declared '{}' contract",
                        settings.rerank_family
                    );
                }
                Err(err) if err.code == "EXTERNAL_UNAVAILABLE" => return Err(err),
                Err(err) => {
                    return Err(OkfError::new(
                        "CONFIG_INVALID",
                        format!(
                            "[rerank] can't ask the endpoint who it is ({err}) and no rerank_family is declared for rerank model '{}': start the host, or declare the family",
                            settings.rerank_model_id
                        ),
                    )
                    .field("lane", Json::String("rerank".into()))
                    .field("model", Json::String(settings.rerank_model_id.clone())));
                }
            }
        }
        let (family, max_tokens, count, identity) = if let Some(row) = identity {
            if row.kind != "rerank" {
                return Err(OkfError::new(
                    "CONFIG_INVALID",
                    format!(
                        "[rerank] {base} serves a '{}' model ({}), not a reranker: rerank model '{}' is unavailable; point rerank_endpoint_url at a host serving it",
                        row.kind, row.id, settings.rerank_model_id
                    ),
                )
                .field("lane", Json::String("rerank".into()))
                .field("model", Json::String(settings.rerank_model_id.clone())));
            }
            if row.id != settings.rerank_model_id {
                return Err(OkfError::new(
                    "CONFIG_INVALID",
                    format!(
                        "[rerank] {base} serves {}, but rerank_model_id is {}: point rerank_endpoint_url at a host for {}, or set rerank_model_id to {}",
                        row.id, settings.rerank_model_id, row.id, row.id
                    ),
                )
                .field("lane", Json::String("rerank".into()))
                .field("model", Json::String(settings.rerank_model_id.clone())));
            }
            let host_family = if row.family.is_empty() {
                row.id.rsplit('/').next().unwrap_or_default().to_string()
            } else {
                row.family.clone()
            };
            if !settings.rerank_family.is_empty() && settings.rerank_family != host_family {
                return Err(OkfError::new(
                    "CONFIG_INVALID",
                    format!(
                        "[rerank] rerank_family='{}' but the embroider host at {base} serves family '{host_family}': drop rerank_family or make it agree",
                        settings.rerank_family
                    ),
                )
                .field("lane", Json::String("rerank".into()))
                .field("model", Json::String(settings.rerank_model_id.clone())));
            }
            (
                host_family,
                row.max_length.max(64),
                "server-tokenize".to_string(),
                Some(row),
            )
        } else {
            if settings.rerank_family.is_empty() {
                return Err(OkfError::new(
                    "CONFIG_INVALID",
                    format!(
                        "[rerank] backend='external' needs rerank_family (the provenance label, e.g. 'bge-v2-m3') for rerank model '{}': no reranker identity was reported",
                        settings.rerank_model_id
                    ),
                )
                .field("lane", Json::String("rerank".into()))
                .field("model", Json::String(settings.rerank_model_id.clone())));
            }
            (
                settings.rerank_family.clone(),
                settings.rerank_max_tokens.max(64) as usize,
                settings.rerank_count.clone(),
                None,
            )
        };
        Ok(Self {
            standard_url: format!("{base}/v1/rerank"),
            tei_url: format!("{base}/rerank"),
            count_url: format!("{base}/tokenize"),
            base: base.to_string(),
            client,
            headers,
            model_id: settings.rerank_model_id.clone(),
            family,
            max_tokens,
            count,
            identity,
            state: Mutex::new(RerankState {
                count: String::new(),
                ..Default::default()
            }),
        })
    }

    fn remedy(&self) -> String {
        format!(
            "start the rerank host at {}, or set search.rerank_backend='embroider'",
            self.base
        )
    }

    fn trip(&self, refusal: Refusal) -> OkfError {
        if let Refusal::Transport {
            endpoint,
            detail,
            remedy,
        } = refusal
        {
            let message = format!("{endpoint} is unreachable: {detail}");
            tracing::warn!(
                "[rerank] external engine '{}' transiently unreachable ({message}); will retry on the next call",
                self.family
            );
            let remedy = if remedy.is_empty() {
                self.remedy()
            } else {
                remedy
            };
            return OkfError::new("EXTERNAL_UNAVAILABLE", message)
                .field("endpoint", Json::String(endpoint))
                .remedy(remedy);
        }
        let endpoint = match &refusal {
            Refusal::Http { endpoint, .. } => Some(endpoint.clone()),
            Refusal::Transport { .. } | Refusal::Shape(_) => None,
        };
        self.trip_permanent(refusal.to_string(), endpoint)
    }

    fn trip_permanent(&self, reason: String, endpoint: Option<String>) -> OkfError {
        let mut state = self.state.lock().expect("rerank state mutex");
        if state.down.is_none() {
            state.down = Some(reason.chars().take(200).collect());
            tracing::warn!(
                "[rerank] external engine '{}' failed ({reason}); rerank disabled for this session — keyword + vector search still answers",
                self.family
            );
        }
        let mut err = OkfError::new("INTERNAL", reason);
        if let Some(endpoint) = endpoint {
            err = err.field("endpoint", Json::String(endpoint));
        }
        err
    }

    fn down_error(&self) -> OkfError {
        let reason = self
            .state
            .lock()
            .expect("rerank state mutex")
            .down
            .clone()
            .unwrap_or_default();
        OkfError::new(
            "INTERNAL",
            format!("rerank disabled for the session: {reason}"),
        )
    }

    fn parse_rows(rows: &[Json], n: usize, url: &str) -> std::result::Result<Vec<f64>, Refusal> {
        let mut scores = vec![None; n];
        for row in rows {
            let object = row
                .as_object()
                .ok_or_else(|| Refusal::shape(format!("{url} row is not an object")))?;
            let index = object
                .get("index")
                .and_then(Json::as_u64)
                .ok_or_else(|| Refusal::shape(format!("{url} bad rerank row")))?
                as usize;
            if index >= n || scores[index].is_some() {
                return Err(Refusal::shape(format!(
                    "{url} rerank index coverage broken at {index}"
                )));
            }
            let score = object
                .get("relevance_score")
                .or_else(|| object.get("score"))
                .and_then(Json::as_f64)
                .ok_or_else(|| Refusal::shape(format!("{url} row carries no score")))?;
            scores[index] = Some(score);
        }
        scores
            .into_iter()
            .map(|value| {
                value.ok_or_else(|| Refusal::shape(format!("{url} missing document score(s)")))
            })
            .collect()
    }

    fn post_standard(
        &self,
        query: &str,
        docs: &[String],
    ) -> std::result::Result<Vec<f64>, Refusal> {
        let payload = json!({
            "model": self.model_id,
            "query": query,
            "documents": docs,
            "top_n": docs.len(),
        });
        let body = post_json(
            &self.client,
            &self.standard_url,
            &payload,
            &self.headers,
            &self.remedy(),
        )?;
        let rows = body
            .get("results")
            .and_then(Json::as_array)
            .ok_or_else(|| {
                Refusal::shape(format!(
                    "{}: unexpected rerank response shape",
                    self.standard_url
                ))
            })?;
        if rows.len() != docs.len() {
            return Err(Refusal::shape(format!(
                "expected {} scored documents, got {}",
                docs.len(),
                rows.len()
            )));
        }
        Self::parse_rows(rows, docs.len(), &self.standard_url)
    }

    fn post_tei(&self, query: &str, docs: &[String]) -> std::result::Result<Vec<f64>, Refusal> {
        let payload = json!({
            "query": query,
            "texts": docs,
            "truncate": true,
        });
        let body = post_json(
            &self.client,
            &self.tei_url,
            &payload,
            &self.headers,
            &self.remedy(),
        )?;
        let rows = if let Some(rows) = body.as_array() {
            rows
        } else {
            body.get("results")
                .and_then(Json::as_array)
                .ok_or_else(|| {
                    Refusal::shape(format!(
                        "{}: unexpected TEI rerank response shape",
                        self.tei_url
                    ))
                })?
        };
        if rows.len() != docs.len() {
            return Err(Refusal::shape(format!(
                "expected {} scored documents, got {}",
                docs.len(),
                rows.len()
            )));
        }
        Self::parse_rows(rows, docs.len(), &self.tei_url)
    }

    fn post_rerank(&self, query: &str, docs: &[String]) -> Result<Vec<f64>> {
        let dialect = self.state.lock().expect("rerank state mutex").dialect;
        match dialect {
            Some(RerankDialect::Standard) => self
                .post_standard(query, docs)
                .map_err(|refusal| self.trip(refusal)),
            Some(RerankDialect::Tei) => self
                .post_tei(query, docs)
                .map_err(|refusal| self.trip(refusal)),
            None => match self.post_standard(query, docs) {
                Ok(scores) => {
                    self.state.lock().expect("rerank state mutex").dialect =
                        Some(RerankDialect::Standard);
                    Ok(scores)
                }
                Err(first) if first.is_transport() => Err(self.trip(first)),
                Err(first) => match self.post_tei(query, docs) {
                    Ok(scores) => {
                        self.state.lock().expect("rerank state mutex").dialect =
                            Some(RerankDialect::Tei);
                        Ok(scores)
                    }
                    Err(second) => {
                        let endpoint = match &first {
                            Refusal::Http { endpoint, .. }
                            | Refusal::Transport { endpoint, .. } => Some(endpoint.clone()),
                            Refusal::Shape(_) => None,
                        };
                        let combined = format!(
                            "{first} | TEI fallback at {} also failed: {second}",
                            self.tei_url
                        );
                        Err(self.trip_permanent(combined, endpoint))
                    }
                },
            },
        }
    }

    pub fn score(&self, query: &str, docs: &[String]) -> Result<Vec<f64>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        if self
            .state
            .lock()
            .expect("rerank state mutex")
            .down
            .is_some()
        {
            return Err(self.down_error());
        }
        self.post_rerank(query, docs)
    }

    fn server_count(&self, text: &str) -> std::result::Result<usize, Refusal> {
        let body = post_json(
            &self.client,
            &self.count_url,
            &json!({"content": text}),
            &self.headers,
            &self.remedy(),
        )?;
        token_count(&body).ok_or_else(|| {
            Refusal::shape(format!(
                "{}: unexpected /tokenize response shape",
                self.count_url
            ))
        })
    }

    pub fn count_tokens(&self, text: &str, cap: usize) -> usize {
        let chars = text.chars().count();
        if self.count == "heuristic" {
            return (chars / 4).max(8);
        }
        let half = cap.saturating_sub(4) / 2;
        if chars <= half {
            return (chars / 4).max(8);
        }
        if chars > cap {
            return chars;
        }
        let mut state = self.state.lock().expect("rerank state mutex");
        if state.count == "heuristic-fallback" {
            return (chars / 4).max(8);
        }
        if !state.count_probe_done {
            if self.server_count(RERANK_TOKENIZE_PROBE).is_err() {
                state.count = "heuristic-fallback".into();
                tracing::warn!(
                    "[rerank] external engine '{}': token counting on {} is unavailable; token counts degrade to the len/4 heuristic",
                    self.family,
                    self.count_url
                );
                return (chars / 4).max(8);
            }
            state.count_probe_done = true;
        }
        drop(state);
        match self.server_count(text) {
            Ok(count) => count,
            Err(_) => {
                self.state.lock().expect("rerank state mutex").count = "heuristic-fallback".into();
                (chars / 4).max(8)
            }
        }
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn max_length(&self) -> usize {
        self.max_tokens
    }

    pub fn precision(&self) -> Option<&str> {
        self.identity
            .as_ref()
            .map(|row| row.precision.as_str())
            .filter(|value| !value.is_empty())
    }

    pub fn spec_report(&self) -> Json {
        let state = self.state.lock().expect("rerank state mutex");
        json!({
            "backend": "external",
            "family": self.family,
            "model_id": self.model_id,
            "endpoint": self.standard_url,
            "max_tokens": self.max_tokens,
            "windowing": null,
            "count": if state.count.is_empty() { self.count.clone() } else { state.count.clone() },
            "count_declared": self.count,
            "dialect": state.dialect.map(|d| if d == RerankDialect::Standard { "standard" } else { "tei" }),
            "down": state.down.is_some(),
            "down_reason": state.down,
            "identity": if self.identity.is_some() { "embroider" } else { "declared" },
        })
    }
}

// ── vision ───────────────────────────────────────────────────────────────

pub struct ExternalVision {
    base: String,
    client: Client,
    headers: HeaderMap,
    model_id: String,
    dim: usize,
    precision: String,
    space: Option<String>,
    text_partner: String,
    text_space: Option<String>,
    used_cuda: bool,
    identity: Identity,
    batch_size: usize,
    concurrency: usize,
    base64: Mutex<Option<bool>>,
    base64_probe: Mutex<()>,
}

impl fmt::Debug for ExternalVision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalVision")
            .field("model_id", &self.model_id)
            .field("endpoint", &self.base)
            .field("dim", &self.dim)
            .finish()
    }
}

impl ExternalVision {
    pub fn open(settings: &Settings) -> Result<Self> {
        Self::open_with_options(
            settings,
            configured_timeout(settings),
            configured_concurrency(settings),
        )
    }

    /// Open with an explicit transport timeout (default 120 s) and bounded
    /// batch concurrency (clamped to 1..=16; default 4).
    pub fn open_with_timeout(settings: &Settings, timeout: Duration) -> Result<Self> {
        Self::open_with_options(settings, timeout, DEFAULT_CONCURRENCY)
    }

    /// Open with explicit transport timeout and batch concurrency bound.
    pub fn open_with_options(
        settings: &Settings,
        timeout: Duration,
        concurrency: usize,
    ) -> Result<Self> {
        let base = normalize_endpoint(&settings.image_endpoint_url);
        let client = http_client(timeout)?;
        let headers = auth_headers(&settings.image_api_key_env, "image")?;
        let url = format!("{base}/models");
        let model_field = settings
            .image_model_id
            .clone()
            .map(Json::String)
            .unwrap_or(Json::Null);
        let body = match get_json(&client, &url, &headers) {
            Ok(body) => body,
            Err(refusal) => {
                let model_note = match &settings.image_model_id {
                    Some(wanted) => format!(" for image model '{wanted}'"),
                    None => " for the configured image model".to_string(),
                };
                let (code, detail, remedy) = match refusal {
                    Refusal::Transport { detail, .. } => (
                        "EXTERNAL_UNAVAILABLE",
                        format!("[image] {url} is unreachable{model_note}: {detail}"),
                        "start the vision host, or set embedding.image_backend='embroider'",
                    ),
                    Refusal::Http { status, .. } if is_transient_probe_status(status) => (
                        "EXTERNAL_UNAVAILABLE",
                        format!("[image] {url} is temporarily unavailable{model_note}: {refusal}"),
                        "wait for the vision host to finish starting or recover, then retry",
                    ),
                    other => (
                        "CONFIG_INVALID",
                        format!("[image] {url} refused the identity probe{model_note}: {other}"),
                        "point image_endpoint_url at an embroider vision host, or set embedding.image_backend='embroider'",
                    ),
                };
                return Err(OkfError::new(code, detail)
                    .field("endpoint", Json::String(url))
                    .field("lane", Json::String("image".into()))
                    .field("model", model_field)
                    .remedy(remedy));
            }
        };
        let model_note = match &settings.image_model_id {
            Some(wanted) => format!("; image model '{wanted}' is unavailable"),
            None => "; no image model is available".to_string(),
        };
        let identity = body
            .get("data")
            .and_then(Json::as_array)
            .into_iter()
            .flatten()
            .filter_map(Json::as_object)
            .find(|row| row.get("engine").and_then(Json::as_str) == Some("embroider"))
            .map(|row| Identity::from_row(&Json::Object(row.clone())))
            .ok_or_else(|| {
                OkfError::new(
                    "CONFIG_INVALID",
                    format!("[image] {base} did not describe itself as an embroider host (GET /v1/models){model_note}: an external image lane needs one, because image vectors are only meaningful against the text model the host names — set image_backend='embroider', or point image_endpoint_url at an embroider vision service"),
                )
                .field("lane", Json::String("image".into()))
                .field(
                    "model",
                    settings
                        .image_model_id
                        .clone()
                        .map(Json::String)
                        .unwrap_or(Json::Null),
                )
            })?;
        if identity.kind != "vision" {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!(
                    "[image] {base} serves a '{}' model ({}){model_note}, not an image one: image_endpoint_url needs an embroider vision host",
                    identity.kind, identity.id
                ),
            )
            .field("lane", Json::String("image".into()))
            .field(
                "model",
                settings
                    .image_model_id
                    .clone()
                    .or_else(|| (!identity.id.is_empty()).then(|| identity.id.clone()))
                    .map(Json::String)
                    .unwrap_or(Json::Null),
            ));
        }
        if identity.id.is_empty() {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!("[image] {base} named no model id{model_note}; a vision host must describe itself (GET /v1/models)"),
            )
            .field("lane", Json::String("image".into()))
            .field(
                "model",
                settings
                    .image_model_id
                    .clone()
                    .map(Json::String)
                    .unwrap_or(Json::Null),
            ));
        }
        if let Some(wanted) = &settings.image_model_id {
            if *wanted != identity.id {
                return Err(OkfError::new(
                    "CONFIG_INVALID",
                    format!(
                        "[image] {base} serves {}, but embedding.image_model_id is {wanted}: image model '{wanted}' is unavailable here; point image_endpoint_url at a host for {wanted}, or drop image_model_id to accept the host's model",
                        identity.id
                    ),
                )
                .field("lane", Json::String("image".into()))
                .field("model", Json::String(wanted.clone())));
            }
        }
        if identity.dim != settings.embedding_dim as usize {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!(
                    "[image] {base} serves {}-wide image vectors but the graph is {}-wide: the image route has no dimensions parameter, so open the host at the graph's width",
                    identity.dim, settings.embedding_dim
                ),
            )
            .field("lane", Json::String("image".into()))
            .field("model", Json::String(identity.id.clone())));
        }
        if settings.image_precision != "auto" && identity.precision != settings.image_precision {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!(
                    "[image] image_precision={} but the vision host at {base} landed {}: set image_precision='auto' or start the host on the matching device/precision",
                    settings.image_precision, identity.precision
                ),
            )
            .field("lane", Json::String("image".into()))
            .field("model", Json::String(identity.id.clone())));
        }
        let text_partner = identity.text_partner.clone().ok_or_else(|| {
            OkfError::new(
                "IMAGE_PIN_MISMATCH",
                format!(
                    "the vision host at {base} names no text partner for {} — image vectors would compare against nothing",
                    identity.id
                ),
            )
            .field("lane", Json::String("image".into()))
            .field("model", Json::String(identity.id.clone()))
            .remedy("use mode=text (captions), or host a partnered vision model")
        })?;
        Ok(Self {
            base,
            client,
            headers,
            model_id: identity.id.clone(),
            dim: identity.dim,
            precision: if identity.precision.is_empty() {
                "external".into()
            } else {
                identity.precision.clone()
            },
            space: identity.space.clone(),
            text_partner,
            text_space: identity.text_partner_space.clone(),
            used_cuda: identity.device == "cuda",
            identity,
            batch_size: (settings.batch_size.max(1) as usize).min(256),
            concurrency: concurrency.clamp(1, MAX_CONCURRENCY),
            base64: Mutex::new(None),
            base64_probe: Mutex::new(()),
        })
    }

    fn remedy(&self) -> String {
        format!(
            "start the vision host at {}, or set embedding.image_backend='embroider'",
            self.base
        )
    }

    pub fn encode_image(&self, data: &[u8]) -> Result<Vec<f32>> {
        self.encode_images(&[data])?
            .into_iter()
            .next()
            .ok_or_else(|| OkfError::new("INTERNAL", "external vision host returned no vector"))
    }

    pub fn encode_images(&self, items: &[&[u8]]) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let batches: Vec<&[&[u8]]> = items.chunks(self.batch_size).collect();
        run_batches_parallel(&batches, items.len(), self.concurrency, "vision", |part| {
            self.encode_images_batch(part)
        })
    }

    fn encode_images_batch(&self, items: &[&[u8]]) -> Result<Vec<Vec<f32>>> {
        let encoded: Vec<String> = items
            .iter()
            .map(|bytes| base64::engine::general_purpose::STANDARD.encode(bytes))
            .collect();
        let (_probe_guard, send_base64) =
            acquire_base64_probe(&self.base64_probe, &self.base64, |state| *state, "vision")?;
        let mut payload = Map::new();
        payload.insert("model".into(), Json::String(self.model_id.clone()));
        payload.insert(
            "image".into(),
            Json::Array(encoded.into_iter().map(Json::String).collect()),
        );
        if send_base64 {
            payload.insert("encoding_format".into(), Json::String("base64".into()));
        }
        let url = format!("{}/images/embeddings", self.base);
        let mut payload = Json::Object(payload);
        let body = post_embeddings_with_base64_fallback(
            &self.client,
            &url,
            &mut payload,
            &self.headers,
            &self.remedy(),
            send_base64,
            || {
                if let Ok(mut state) = self.base64.lock() {
                    mark_base64_refused(&mut state, &self.base);
                }
            },
        )
        .map_err(|refusal| {
            if refusal.is_transport() {
                tracing::warn!(
                    "[image] external vision host '{}' transiently unreachable ({refusal}); will retry on the next call",
                    self.base
                );
            }
            external_error(refusal)
        })?;
        let rows = body
            .get("data")
            .and_then(Json::as_array)
            .ok_or_else(|| OkfError::new("INTERNAL", format!("{url}: no data in response")))?;
        if rows.len() != items.len() {
            return Err(OkfError::new(
                "INTERNAL",
                format!(
                    "{url} answered {} embeddings for {} images",
                    rows.len(),
                    items.len()
                ),
            ));
        }
        let rows = ordered_embedding_rows(rows, items.len(), &url)?;
        let mut out = Vec::with_capacity(rows.len());
        let mut saw_base64 = false;
        let mut saw_array = false;
        for row in rows {
            let (values, is_base64) = decode_embedding(row, &url).map_err(external_error)?;
            saw_base64 |= is_base64;
            saw_array |= !is_base64;
            if values.len() != self.dim {
                return Err(OkfError::new(
                    "INTERNAL",
                    format!(
                        "{url} returned a {}-wide vector, expected {}",
                        values.len(),
                        self.dim
                    ),
                ));
            }
            out.push(values);
        }
        if let Ok(mut state) = self.base64.lock() {
            record_base64_observation(&mut state, send_base64, saw_base64, saw_array, &self.base);
        }
        Ok(out)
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

    pub fn precision(&self) -> &str {
        &self.precision
    }

    pub fn space(&self) -> Option<&str> {
        self.space.as_deref()
    }

    pub fn text_partner(&self) -> &str {
        &self.text_partner
    }

    pub fn text_space(&self) -> Option<&str> {
        self.text_space.as_deref()
    }

    pub fn spec_report(&self) -> Json {
        json!({
            "backend": "external",
            "model_id": self.model_id,
            "endpoint": self.base,
            "identity": "embroider",
            "kind": self.identity.kind,
            "precision": self.precision,
            "space": self.space,
            "text_space": self.text_space,
            "text_partner": self.text_partner,
            "dim": self.dim,
            "device": self.identity.device,
            "engine_version": self.identity.engine_version,
            "contract": self.identity.contract,
            "revision": self.identity.revision,
        })
    }
}

impl Embedder for ExternalEmbedder {
    fn encode(&self, text: &str, task: Task) -> Result<Vec<f32>> {
        ExternalEmbedder::encode_one(self, text, task.as_str())
    }

    fn encode_many(&self, texts: &[String], task: Task) -> Result<Vec<Vec<f32>>> {
        ExternalEmbedder::encode_many(self, texts, task.as_str())
    }

    fn count_tokens(&self, text: &str) -> Result<usize> {
        ExternalEmbedder::count_tokens(self, text)
    }

    fn dim(&self) -> usize {
        ExternalEmbedder::dim(self)
    }

    fn model_id(&self) -> &str {
        ExternalEmbedder::model_id(self)
    }

    fn used_cuda(&self) -> bool {
        ExternalEmbedder::used_cuda(self)
    }

    fn precision(&self) -> &str {
        ExternalEmbedder::precision(self)
    }

    fn max_len(&self) -> usize {
        ExternalEmbedder::max_len(self)
    }

    fn space(&self) -> Option<String> {
        ExternalEmbedder::space(self)
    }

    fn space_aliases(&self) -> Vec<String> {
        ExternalEmbedder::space_aliases(self)
    }

    fn counter(&self) -> String {
        ExternalEmbedder::counter(self).unwrap_or_else(|_| self.counter_declared.clone())
    }

    fn honours_dimensions(&self) -> bool {
        ExternalEmbedder::honours_dimensions(self)
    }

    fn supports_dim(&self, dim: usize) -> bool {
        dim == self.native_dim || self.ladder.contains(&dim)
    }

    fn declared_ladder(&self) -> Vec<usize> {
        if self.identity.is_some() {
            Vec::new()
        } else if self.ladder.is_empty() {
            vec![self.native_dim]
        } else {
            self.ladder.clone()
        }
    }

    fn family(&self) -> String {
        self.family.clone()
    }

    fn spec_report(&self) -> Result<Json> {
        ExternalEmbedder::spec_report(self)
    }
}

impl Reranker for ExternalReranker {
    fn score_many(&self, pairs: &[(&str, &str)]) -> Result<Vec<f64>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        if self
            .state
            .lock()
            .expect("rerank state mutex")
            .down
            .is_some()
        {
            return Err(self.down_error());
        }
        let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
        for (index, (query, _doc)) in pairs.iter().enumerate() {
            if let Some((known, indices)) = groups.iter_mut().find(|(known, _)| known == query) {
                let _ = known;
                indices.push(index);
            } else {
                groups.push(((*query).to_string(), vec![index]));
            }
        }
        let mut out = vec![0.0; pairs.len()];
        for (query, indices) in groups {
            let docs: Vec<String> = indices
                .iter()
                .map(|index| pairs[*index].1.to_string())
                .collect();
            let scores = self.post_rerank(&query, &docs)?;
            for (index, score) in indices.into_iter().zip(scores) {
                out[index] = score;
            }
        }
        Ok(out)
    }

    fn count_tokens(&self, text: &str, cap: usize) -> usize {
        ExternalReranker::count_tokens(self, text, cap)
    }

    fn model_id(&self) -> &str {
        ExternalReranker::model_id(self)
    }

    fn max_length(&self) -> usize {
        ExternalReranker::max_length(self)
    }

    fn precision(&self) -> Option<&str> {
        ExternalReranker::precision(self)
    }

    fn precision_label(&self) -> Option<&'static str> {
        ExternalReranker::precision(self).and_then(|precision| match precision {
            "fp32" => Some("fp32"),
            "fp16" => Some("fp16"),
            "int8" => Some("int8"),
            _ => None,
        })
    }

    fn spec_report(&self) -> Json {
        ExternalReranker::spec_report(self)
    }
}

impl VisionEncoder for ExternalVision {
    fn encode_image(&self, data: &[u8]) -> Result<Vec<f32>> {
        ExternalVision::encode_image(self, data)
    }

    fn encode_images(&self, items: &[&[u8]]) -> Result<Vec<Vec<f32>>> {
        ExternalVision::encode_images(self, items)
    }

    fn model_id(&self) -> &str {
        ExternalVision::model_id(self)
    }

    fn dim(&self) -> usize {
        ExternalVision::dim(self)
    }

    fn used_cuda(&self) -> bool {
        ExternalVision::used_cuda(self)
    }

    fn precision(&self) -> &str {
        ExternalVision::precision(self)
    }

    fn space(&self) -> Option<String> {
        ExternalVision::space(self).map(str::to_string)
    }

    fn text_partner(&self) -> Option<&str> {
        Some(ExternalVision::text_partner(self))
    }

    fn text_space(&self) -> Option<&str> {
        ExternalVision::text_space(self)
    }

    fn spec_report(&self) -> Json {
        ExternalVision::spec_report(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::check_engine_pins;
    use std::sync::Arc;

    #[test]
    fn gguf_counter_reads_a_vocabulary_header() {
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokens.gguf");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes()); // one KV pair
        let key = b"tokenizer.ggml.tokens";
        bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(key);
        bytes.extend_from_slice(&9u32.to_le_bytes()); // array
        bytes.extend_from_slice(&8u32.to_le_bytes()); // string elements
        let tokens: Vec<String> = (0..1000).map(|index| format!("word{index} ")).collect();
        bytes.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for token in &tokens {
            bytes.extend_from_slice(&(token.len() as u64).to_le_bytes());
            bytes.extend_from_slice(token.as_bytes());
        }
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&bytes).unwrap();

        let prior = chars_per_token_from_gguf(path.to_str().unwrap()).unwrap();
        assert!((1.0..=64.0).contains(&prior), "{prior}");
    }

    #[test]
    fn endpoint_normalization_matches_oracle() {
        assert_eq!(normalize_endpoint("http://h:9"), "http://h:9/v1");
        assert_eq!(normalize_endpoint("http://h:9/v1"), "http://h:9/v1");
        assert_eq!(
            normalize_endpoint("http://h:9/v1/embeddings"),
            "http://h:9/v1"
        );
        assert_eq!(tokenize_url("http://h:9/v1"), "http://h:9/tokenize");
    }

    #[test]
    fn token_count_accepts_both_host_shapes() {
        assert_eq!(token_count(&json!({"count": 7})), Some(7));
        assert_eq!(token_count(&json!({"tokens": [1, 2, 3]})), Some(3));
        assert_eq!(token_count(&json!({})), None);
    }

    #[test]
    fn prefixes_are_declared_never_guessed() {
        let mut settings = Settings {
            embed_prefixes: "Query=search_query: |Document=search_document:".into(),
            ..Default::default()
        };
        let prefixes = parse_prefixes(&settings).unwrap();
        assert_eq!(prefixes["Query"], json!("search_query: "));
        settings.embed_prefixes = "{".into();
        assert!(parse_prefixes(&settings).is_err());
    }

    fn mock_embed_host() -> (String, std::sync::mpsc::Receiver<Json>) {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for stream in listener.incoming().take(2) {
                let mut stream = stream.unwrap();
                let mut buffer = [0u8; 8192];
                let len = stream.read(&mut buffer).unwrap();
                let request = String::from_utf8_lossy(&buffer[..len]).to_string();
                let marker = "\r\n\r\n";
                let body_start = request.find(marker).unwrap() + marker.len();
                let payload: Json = serde_json::from_str(&request[body_start..]).unwrap();
                let dim = payload
                    .get("dimensions")
                    .and_then(Json::as_u64)
                    .unwrap_or(768) as usize;
                sender.send(payload).unwrap();
                let response = json!({
                    "data": [{"embedding": vec![0.5; dim]}]
                });
                let body = response.to_string();
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
        });
        (url, receiver)
    }

    #[test]
    fn declared_embed_lane_sends_prefixes_and_dimensions() {
        let (url, receiver) = mock_embed_host();
        let settings = Settings {
            backend: "external".into(),
            endpoint_url: url,
            embed_identity: "declared".into(),
            embed_family: "nomic-v1.5".into(),
            embed_prefixes: "Query=search_query: |Document=search_document:".into(),
            embed_counter: "heuristic".into(),
            embedding_dim: 512,
            ..Default::default()
        };
        let engine = ExternalEmbedder::open(&settings).unwrap();
        let vector = engine.encode_one("fox", "Query").unwrap();
        assert_eq!(vector.len(), 512);
        let payload = receiver
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert_eq!(payload["input"][0], json!("search_query: fox"));
        assert_eq!(payload["dimensions"], json!(512));
        assert!(payload.get("task").is_none());
        assert!(engine.honours_dimensions());
        assert_eq!(
            engine.space().as_deref(),
            Some(declared_space("nomic-v1.5", &settings.model_id, 512).as_str())
        );
    }

    #[test]
    fn gemma_family_sets_ladder_and_prefixes() {
        let (url, receiver) = mock_embed_host();
        let settings = Settings {
            backend: "external".into(),
            endpoint_url: url,
            model_id: "google/embeddinggemma-2".into(),
            embed_identity: "declared".into(),
            embed_family: "embeddinggemma-2".into(),
            embed_prefixes: "embeddinggemma-2".into(),
            embed_counter: "heuristic".into(),
            embedding_dim: 256,
            ..Default::default()
        };
        let engine = ExternalEmbedder::open(&settings).unwrap();
        let vector = engine.encode_one("what is radon?", "Query").unwrap();
        assert_eq!(vector.len(), 256);
        let payload = receiver
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert_eq!(
            payload["input"][0],
            json!("task: search result | query: what is radon?")
        );
        assert_eq!(
            engine.space().as_deref(),
            Some("declared/embeddinggemma-2@google/embeddinggemma-2:256")
        );
        // 300 is not on the Gemma 2 ladder.
        let off_ladder = Settings {
            embedding_dim: 300,
            ..settings
        };
        let err = ExternalEmbedder::open(&off_ladder).err().unwrap();
        assert_eq!(err.code, "CONFIG_INVALID");
    }

    #[test]
    fn declared_embed_lane_maps_outages_to_external_unavailable() {
        let settings = Settings {
            backend: "external".into(),
            endpoint_url: "http://127.0.0.1:9".into(),
            embed_identity: "declared".into(),
            embed_family: "nomic-v1.5".into(),
            embed_counter: "heuristic".into(),
            embedding_dim: 512,
            ..Default::default()
        };
        let engine = ExternalEmbedder::open(&settings).unwrap();
        let err = engine.encode_one("fox", "Document").unwrap_err();
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE");
    }

    /// A `GET /v1/models` row as llama-server b10715 answers it.
    fn llama_row(id: &str, size: u64, ftype: &str) -> Map<String, Json> {
        json!({
            "id": id, "aliases": [id], "object": "model", "owned_by": "llamacpp",
            "meta": {"vocab_type": true, "n_vocab": 128256, "n_ctx": 8192,
                     "n_ctx_train": 8192, "n_embd": 768, "n_params": 211766016,
                     "size": size, "ftype": ftype}
        })
        .as_object()
        .unwrap()
        .clone()
    }

    #[test]
    fn gguf_meta_fingerprints_the_file_the_host_reports() {
        let f16 = llama_row("C:/models/jina-v5-text-nano-f16.gguf", 423570432, "F16");
        let meta = GgufMeta::from_row(&f16).unwrap();
        assert_eq!(meta.stem, "jina-v5-text-nano-f16");
        assert_eq!(meta.n_embd, 768);
        assert_eq!(meta.fingerprint.len(), 6);
        // Stable: the pin is part of the graph, so this value must not drift.
        assert_eq!(GgufMeta::from_row(&f16).unwrap(), meta);
        assert_eq!(
            gguf_space(&meta, 768),
            format!("gguf/jina-v5-text-nano-f16+p{}:768", meta.fingerprint)
        );

        // Another quantization: another size and ftype, another fingerprint.
        let q8 = llama_row("C:/models/jina-v5-text-nano-f16.gguf", 227000000, "Q8_0");
        assert_ne!(
            GgufMeta::from_row(&q8).unwrap().fingerprint,
            meta.fingerprint
        );

        // The path and the `:` of an -hf id never reach the space.
        let hf = llama_row("ggml-org/embeddinggemma-2-GGUF:BF16", 1, "BF16");
        assert_eq!(
            GgufMeta::from_row(&hf).unwrap().stem,
            "embeddinggemma-2-GGUF-BF16"
        );

        // A row without the hashed fields is not a GGUF identity.
        let mut bare = f16.clone();
        bare["meta"].as_object_mut().unwrap().remove("n_params");
        assert!(GgufMeta::from_row(&bare).is_none());
        let mut old = f16.clone();
        old["meta"].as_object_mut().unwrap().remove("ftype");
        assert!(GgufMeta::from_row(&old).is_some(), "ftype is optional");
    }

    #[test]
    fn select_gguf_takes_the_only_row_or_the_named_one() {
        let a = llama_row("a.gguf", 1, "F16");
        let b = llama_row("b.gguf", 2, "F16");
        let plain = json!({"id": "x", "object": "model"})
            .as_object()
            .unwrap()
            .clone();
        let one = [plain.clone(), a.clone()];
        assert_eq!(select_gguf(&one, "anything").unwrap().stem, "a");
        let two = [a, b];
        assert_eq!(select_gguf(&two, "b.gguf").unwrap().stem, "b");
        assert!(select_gguf(&two, "c.gguf").is_none());
        assert!(select_gguf(&[plain], "x").is_none());
    }

    // ── stub HTTP host for the HTTP backend tests ──────────────────────────

    #[derive(Clone, Debug)]
    struct StubRequest {
        method: String,
        path: String,
        headers: std::collections::HashMap<String, String>,
        body: Json,
    }

    struct StubReply {
        status: u16,
        body: String,
        delay: Duration,
    }

    impl StubReply {
        fn json(status: u16, body: Json) -> Self {
            Self {
                status,
                body: body.to_string(),
                delay: Duration::ZERO,
            }
        }

        fn raw(status: u16, body: impl Into<String>) -> Self {
            Self {
                status,
                body: body.into(),
                delay: Duration::ZERO,
            }
        }

        fn after(mut self, delay: Duration) -> Self {
            self.delay = delay;
            self
        }
    }

    struct StubServer {
        url: String,
        stop: Arc<std::sync::atomic::AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl StubServer {
        fn start<F>(handler: F) -> Self
        where
            F: Fn(&StubRequest) -> StubReply + Send + Sync + 'static,
        {
            use std::net::TcpListener;
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
            listener.set_nonblocking(true).expect("nonblocking stub");
            let url = format!("http://{}", listener.local_addr().expect("addr"));
            let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let stop_thread = Arc::clone(&stop);
            let handler = Arc::new(handler);
            let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
            let handle = std::thread::spawn(move || {
                let _ = ready_tx.send(());
                while !stop_thread.load(std::sync::atomic::Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            // Accepted sockets can inherit non-blocking mode on
                            // Windows; make the per-connection stream blocking.
                            let _ = stream.set_nonblocking(false);
                            let handler = Arc::clone(&handler);
                            std::thread::spawn(move || {
                                let Some(request) = read_stub_request(&mut stream) else {
                                    return;
                                };
                                let reply = handler(&request);
                                if !reply.delay.is_zero() {
                                    std::thread::sleep(reply.delay);
                                }
                                let reason = match reply.status {
                                    200 => "OK",
                                    400 => "Bad Request",
                                    404 => "Not Found",
                                    500 => "Internal Server Error",
                                    501 => "Not Implemented",
                                    _ => "Status",
                                };
                                let wire = format!(
                                    "HTTP/1.1 {} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                    reply.status,
                                    reply.body.len(),
                                    reply.body
                                );
                                let _ = std::io::Write::write_all(&mut stream, wire.as_bytes());
                                let _ = std::io::Write::flush(&mut stream);
                            });
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => {
                            // Transient accept errors must not drop the
                            // listening socket under parallel tests.
                            std::thread::sleep(Duration::from_millis(5));
                        }
                    }
                }
            });
            let _ = ready_rx.recv();
            Self {
                url,
                stop,
                handle: Some(handle),
            }
        }

        fn url(&self) -> &str {
            &self.url
        }
    }

    impl Drop for StubServer {
        fn drop(&mut self) {
            self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn read_stub_request(stream: &mut std::net::TcpStream) -> Option<StubRequest> {
        use std::io::Read;
        stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            let read = stream.read(&mut chunk).ok()?;
            if read == 0 {
                return None;
            }
            buf.extend_from_slice(&chunk[..read]);
            if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let head = String::from_utf8_lossy(&buf[..header_end - 4]).into_owned();
        let mut lines = head.split("\r\n");
        let mut first = lines.next()?.split_whitespace();
        let method = first.next()?.to_string();
        let path = first.next()?.to_string();
        let mut headers = std::collections::HashMap::new();
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
            }
        }
        let len: usize = headers
            .get("content-length")
            .and_then(|value| value.parse().ok())
            .unwrap_or(0);
        while buf.len() < header_end + len {
            let read = stream.read(&mut chunk).ok()?;
            if read == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..read]);
        }
        let end = (header_end + len).min(buf.len());
        let body = if end > header_end {
            serde_json::from_slice(&buf[header_end..end]).unwrap_or(Json::Null)
        } else {
            Json::Null
        };
        Some(StubRequest {
            method,
            path,
            headers,
            body,
        })
    }

    fn embroider_row(id: &str, kind: &str, dim: usize, space: Option<&str>) -> Json {
        let mut row = json!({
            "id": id,
            "object": "model",
            "kind": kind,
            "engine": "embroider",
            "engine_version": "0.17.1",
            "contract": "0.15",
            "revision": "rev",
            "device": "cpu",
            "precision": "fp32",
            "max_length": 2048,
            "family": "text-model",
            "dim": dim,
            "native_dim": dim,
            "ladder": [dim],
        });
        if let Some(space) = space {
            row["space"] = Json::String(space.into());
        }
        row
    }

    fn deterministic_vector(text: &str, dim: usize) -> Vec<f32> {
        let seed: i64 = text.bytes().map(i64::from).sum();
        (0..dim as i64)
            .map(|index| (((seed + index * 37) % 1000 - 500) as f32) / 500.0)
            .collect()
    }

    fn base64_vector(vector: &[f32]) -> String {
        let mut bytes = Vec::with_capacity(vector.len() * 4);
        for value in vector {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    fn http_settings(url: &str, model: &str, dim: i64) -> Settings {
        Settings {
            backend: "external".into(),
            endpoint_url: url.into(),
            model_id: model.into(),
            embedding_dim: dim,
            embed_identity: "auto".into(),
            ..Default::default()
        }
    }

    #[test]
    fn embroider_http_lane_probes_identity_maps_requests_and_decodes_base64() {
        use std::sync::Mutex;
        let seen = Arc::new(Mutex::new(Vec::<StubRequest>::new()));
        let seen_handler = Arc::clone(&seen);
        let host = StubServer::start(move |request| {
            seen_handler.lock().unwrap().push(request.clone());
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => StubReply::json(
                    200,
                    json!({"object": "list", "data": [
                        embroider_row(
                            "owner/text-model",
                            "embed",
                            64,
                            Some("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1"),
                        )
                    ]}),
                ),
                ("POST", "/v1/embeddings") => {
                    let inputs = request.body["input"].as_array().expect("input array");
                    let rows: Vec<Json> = inputs
                        .iter()
                        .map(|value| {
                            let text = value.as_str().expect("input string");
                            json!({"embedding": base64_vector(&deterministic_vector(text, 64))})
                        })
                        .collect();
                    StubReply::json(200, json!({"data": rows}))
                }
                ("POST", "/tokenize") => StubReply::json(200, json!({"tokens": [0], "count": 5})),
                _ => StubReply::json(404, json!({"error": "not found"})),
            }
        });
        let token_env = format!("OKF_HTTP_EMBED_TEST_TOKEN_{}", std::process::id());
        std::env::set_var(&token_env, "s3cret");
        let mut settings = http_settings(host.url(), "owner/text-model", 64);
        settings.api_key_env = token_env.clone();
        let engine = ExternalEmbedder::open_with_timeout(&settings, Duration::from_secs(5))
            .expect("open embroider stub");
        assert_eq!(engine.model_id(), "owner/text-model");
        assert_eq!(engine.dim(), 64);
        assert_eq!(engine.precision(), "fp32");
        assert_eq!(
            engine.space().as_deref(),
            Some("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1")
        );
        assert_eq!(engine.max_len(), 2048);

        let vectors = engine
            .encode_many(&["hello".into(), "world".into()], "Query")
            .expect("encode batch");
        assert_eq!(vectors.len(), 2);
        assert_eq!(vectors[0], deterministic_vector("hello", 64));
        assert_eq!(vectors[1], deterministic_vector("world", 64));
        assert_eq!(engine.count_tokens("anything").unwrap(), 5);
        assert_eq!(engine.counter().unwrap(), "server-tokenize");
        let report = engine.spec_report().unwrap();
        assert_eq!(report["encoding_format"], json!("base64"));
        assert_eq!(report["batch_size"], json!(32));

        let requests = seen.lock().unwrap();
        let embed = requests
            .iter()
            .find(|request| request.path == "/v1/embeddings")
            .expect("embed request");
        assert_eq!(embed.body["model"], json!("owner/text-model"));
        assert_eq!(embed.body["input"], json!(["hello", "world"]));
        assert_eq!(embed.body["task"], json!("Query"));
        assert_eq!(embed.body["encoding_format"], json!("base64"));
        assert!(embed.body.get("dimensions").is_none());
        assert_eq!(
            embed.headers.get("authorization").map(String::as_str),
            Some("Bearer s3cret")
        );
        drop(requests);
        std::env::remove_var(&token_env);
    }

    #[test]
    fn http_embedding_falls_back_to_json_arrays_and_reports_mapping_errors() {
        use std::sync::Mutex;
        let seen = Arc::new(Mutex::new(Vec::<StubRequest>::new()));
        let seen_handler = Arc::clone(&seen);
        let host = StubServer::start(move |request| {
            seen_handler.lock().unwrap().push(request.clone());
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => StubReply::json(
                    200,
                    json!({"data": [
                        embroider_row(
                            "owner/text-model",
                            "embed",
                            64,
                            Some("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1"),
                        )
                    ]}),
                ),
                ("POST", "/v1/embeddings") => {
                    let inputs = request.body["input"].as_array().expect("input array");
                    let first = inputs.first().and_then(Json::as_str).unwrap_or_default();
                    match first {
                        "refuse" => StubReply::raw(500, "boom"),
                        "invalid-json" => StubReply::raw(200, "not json"),
                        "missing" => StubReply::json(200, json!({"data": [{}]})),
                        "short" => StubReply::json(200, json!({"data": []})),
                        "bad-base64" => StubReply::json(
                            200,
                            json!({"data": [{"embedding": "!!!not-base64!!!"}]}),
                        ),
                        _ => {
                            let rows: Vec<Json> = inputs
                                .iter()
                                .map(|value| {
                                    let text = value.as_str().unwrap_or_default();
                                    json!({"embedding": deterministic_vector(text, 64)})
                                })
                                .collect();
                            StubReply::json(200, json!({"data": rows}))
                        }
                    }
                }
                _ => StubReply::json(404, json!({"error": "not found"})),
            }
        });
        let settings = http_settings(host.url(), "owner/text-model", 64);
        let engine = ExternalEmbedder::open_with_timeout(&settings, Duration::from_secs(5))
            .expect("open embroider stub");
        let vector = engine
            .encode_one("json", "Document")
            .expect("fallback vector");
        assert_eq!(vector, deterministic_vector("json", 64));
        assert_eq!(
            engine.spec_report().unwrap()["encoding_format"],
            json!("json")
        );
        engine
            .encode_one("second", "Document")
            .expect("second vector");
        {
            let requests = seen.lock().unwrap();
            let embeds: Vec<&StubRequest> = requests
                .iter()
                .filter(|request| request.path == "/v1/embeddings")
                .collect();
            assert_eq!(embeds.len(), 2);
            assert_eq!(embeds[0].body["encoding_format"], json!("base64"));
            assert!(
                embeds[1].body.get("encoding_format").is_none(),
                "after the JSON-array fallback the request stops asking for base64"
            );
        }

        let short = engine.encode_one("short", "Document").unwrap_err();
        assert_eq!(short.code, "INTERNAL");
        assert!(
            short.message.contains("expected 1 embeddings, got 0"),
            "{}",
            short.message
        );
        let missing = engine.encode_one("missing", "Document").unwrap_err();
        assert_eq!(missing.code, "INTERNAL");
        assert!(
            missing.message.contains("row without an embedding"),
            "{}",
            missing.message
        );
        let bad64 = engine.encode_one("bad-base64", "Document").unwrap_err();
        assert_eq!(bad64.code, "INTERNAL");
        assert!(bad64.message.contains("not base64"), "{}", bad64.message);
        let refused = engine.encode_one("refuse", "Document").unwrap_err();
        assert_eq!(refused.code, "INTERNAL");
        assert!(
            refused.message.contains("refused 500") && refused.message.contains("boom"),
            "{}",
            refused.message
        );
        let invalid = engine.encode_one("invalid-json", "Document").unwrap_err();
        assert_eq!(invalid.code, "INTERNAL");
        assert!(
            invalid.message.contains("invalid JSON response"),
            "{}",
            invalid.message
        );
    }

    #[test]
    fn http_image_and_rerank_lanes_map_their_wire() {
        use std::sync::Mutex;
        let image_seen = Arc::new(Mutex::new(Vec::<StubRequest>::new()));
        let image_handler = Arc::clone(&image_seen);
        let image_host = StubServer::start(move |request| {
            image_handler.lock().unwrap().push(request.clone());
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => {
                    let mut row = embroider_row(
                        "owner/vision-model",
                        "vision",
                        64,
                        Some("embroider/owner/vision-model@rev:fp32:64:0:image_embed:v1"),
                    );
                    row["text_partner"] = json!("owner/text-model");
                    row["text_partner_space"] =
                        json!("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1");
                    StubReply::json(200, json!({"data": [row]}))
                }
                ("POST", "/v1/images/embeddings") => {
                    let images = request.body["image"].as_array().expect("image list");
                    let rows: Vec<Json> = images
                        .iter()
                        .map(|_| json!({"embedding": base64_vector(&vec![0.25f32; 64])}))
                        .collect();
                    StubReply::json(200, json!({"data": rows}))
                }
                _ => StubReply::json(404, json!({"error": "not found"})),
            }
        });
        let image_settings = Settings {
            image_backend: "external".into(),
            image_endpoint_url: image_host.url().into(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 64,
            ..Default::default()
        };
        let vision = ExternalVision::open_with_timeout(&image_settings, Duration::from_secs(5))
            .expect("open vision stub");
        let bytes = b"\x89PNG fake image bytes";
        let vector = vision.encode_image(bytes).expect("image vector");
        assert_eq!(vector, vec![0.25f32; 64]);
        assert_eq!(vision.text_partner(), "owner/text-model");
        assert_eq!(
            vision.space(),
            Some("embroider/owner/vision-model@rev:fp32:64:0:image_embed:v1")
        );
        let image_requests = image_seen.lock().unwrap();
        let image_request = image_requests
            .iter()
            .find(|request| request.path == "/v1/images/embeddings")
            .expect("image request");
        assert_eq!(image_request.body["model"], json!("owner/vision-model"));
        assert_eq!(image_request.body["encoding_format"], json!("base64"));
        let encoded = image_request.body["image"][0].as_str().unwrap();
        assert_eq!(
            base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .unwrap(),
            bytes
        );

        let rerank_seen = Arc::new(Mutex::new(Vec::<StubRequest>::new()));
        let rerank_handler = Arc::clone(&rerank_seen);
        let rerank_host = StubServer::start(move |request| {
            rerank_handler.lock().unwrap().push(request.clone());
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => StubReply::json(
                    200,
                    json!({"data": [
                        embroider_row("owner/rerank-model", "rerank", 0, None)
                    ]}),
                ),
                ("POST", "/v1/rerank") => StubReply::json(
                    200,
                    json!({"results": [
                        {"index": 1, "relevance_score": 3.0},
                        {"index": 0, "relevance_score": 1.0}
                    ]}),
                ),
                _ => StubReply::json(404, json!({"error": "not found"})),
            }
        });
        let rerank_settings = Settings {
            rerank_backend: "external".into(),
            rerank_endpoint_url: format!("{}/v1/rerank", rerank_host.url()),
            rerank_model_id: "owner/rerank-model".into(),
            ..Default::default()
        };
        let reranker =
            ExternalReranker::open_with_timeout(&rerank_settings, Duration::from_secs(5))
                .expect("open rerank stub");
        let scores = reranker
            .score_many(&[("query", "doc a"), ("query", "doc bbb")])
            .expect("scores");
        assert_eq!(scores, vec![1.0, 3.0]);
        let rerank_requests = rerank_seen.lock().unwrap();
        let rerank_request = rerank_requests
            .iter()
            .find(|request| request.path == "/v1/rerank")
            .expect("rerank request");
        assert_eq!(rerank_request.body["model"], json!("owner/rerank-model"));
        assert_eq!(rerank_request.body["query"], json!("query"));
        assert_eq!(
            rerank_request.body["documents"],
            json!(["doc a", "doc bbb"])
        );
        assert_eq!(rerank_request.body["top_n"], json!(2));
    }

    #[test]
    fn http_lanes_map_timeouts_to_typed_errors() {
        let embed_host = StubServer::start(|request| match request.path.as_str() {
            "/v1/models" => StubReply::json(
                200,
                json!({"data": [
                    embroider_row(
                        "owner/text-model",
                        "embed",
                        64,
                        Some("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1"),
                    )
                ]}),
            ),
            "/v1/embeddings" => {
                StubReply::json(200, json!({"data": []})).after(Duration::from_millis(250))
            }
            _ => StubReply::json(404, json!({})),
        });
        let settings = http_settings(embed_host.url(), "owner/text-model", 64);
        let engine = ExternalEmbedder::open_with_options(&settings, Duration::from_millis(80), 1)
            .expect("open fast-timeout embedder");
        let started = std::time::Instant::now();
        let err = engine.encode_one("slow", "Query").unwrap_err();
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE");
        assert!(err.message.contains("unreachable"), "{}", err.message);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "timeout took {:?}",
            started.elapsed()
        );

        let vision_host = StubServer::start(|request| match request.path.as_str() {
            "/v1/models" => {
                let mut row = embroider_row(
                    "owner/vision-model",
                    "vision",
                    64,
                    Some("embroider/owner/vision-model@rev:fp32:64:0:image_embed:v1"),
                );
                row["text_partner"] = json!("owner/text-model");
                row["text_partner_space"] =
                    json!("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1");
                StubReply::json(200, json!({"data": [row]}))
            }
            "/v1/images/embeddings" => {
                StubReply::json(200, json!({"data": []})).after(Duration::from_millis(250))
            }
            _ => StubReply::json(404, json!({})),
        });
        let vision_settings = Settings {
            image_backend: "external".into(),
            image_endpoint_url: vision_host.url().into(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 64,
            ..Default::default()
        };
        let vision = ExternalVision::open_with_timeout(&vision_settings, Duration::from_millis(80))
            .expect("open fast-timeout vision");
        let started = std::time::Instant::now();
        let err = vision.encode_image(b"bytes").unwrap_err();
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "timeout took {:?}",
            started.elapsed()
        );
        // A timed-out host is NOT latched disabled for the session: the next call
        // retries and still returns EXTERNAL_UNAVAILABLE while the host is slow.
        let again = vision.encode_image(b"bytes").unwrap_err();
        assert_eq!(again.code, "EXTERNAL_UNAVAILABLE");
        assert!(again.message.contains("unreachable"), "{}", again.message);

        let rerank_host = StubServer::start(|request| match request.path.as_str() {
            "/v1/models" => StubReply::json(
                200,
                json!({"data": [embroider_row("owner/rerank-model", "rerank", 0, None)]}),
            ),
            "/v1/rerank" => {
                StubReply::json(200, json!({"results": []})).after(Duration::from_millis(250))
            }
            _ => StubReply::json(404, json!({})),
        });
        let rerank_settings = Settings {
            rerank_backend: "external".into(),
            rerank_endpoint_url: rerank_host.url().into(),
            rerank_model_id: "owner/rerank-model".into(),
            ..Default::default()
        };
        let reranker =
            ExternalReranker::open_with_timeout(&rerank_settings, Duration::from_millis(80))
                .expect("open fast-timeout reranker");
        let started = std::time::Instant::now();
        let err = reranker.score("query", &["doc".into()]).unwrap_err();
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE");
        assert!(err.message.contains("unreachable"), "{}", err.message);
        assert_eq!(reranker.spec_report()["down"], json!(false));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "timeout took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn http_backend_refuses_a_pinned_space_naming_both() {
        let host = StubServer::start(|request| match request.path.as_str() {
            "/v1/models" => StubReply::json(
                200,
                json!({"data": [
                    embroider_row(
                        "owner/text-model",
                        "embed",
                        64,
                        Some("embroider/owner/text-model@newrev:fp32:64:2048:text_embed:v1"),
                    )
                ]}),
            ),
            _ => StubReply::json(404, json!({})),
        });
        let settings = http_settings(host.url(), "owner/text-model", 64);
        let engine = ExternalEmbedder::open_with_timeout(&settings, Duration::from_secs(5))
            .expect("open embroider stub");
        let pinned = "embroider/owner/text-model@oldrev:fp32:64:2048:text_embed:v1";
        let landed = "embroider/owner/text-model@newrev:fp32:64:2048:text_embed:v1";
        let pins = json!({
            "empty": false,
            "pinned": {
                "model_id": "owner/text-model",
                "precision": "fp32",
                "embedding_dim": 64,
                "space": pinned,
            }
        });
        let err = check_engine_pins(&settings, &pins, &engine).expect_err("pin mismatch");
        assert_eq!(err.code, "SPACE_PIN_MISMATCH");
        assert_eq!(err.fields["pinned"], json!(pinned));
        assert_eq!(err.fields["configured"], json!(landed));
        assert_eq!(err.fields["db_pin"], json!(pinned));
        assert_eq!(err.fields["engine_pin"], json!(landed));
        assert_eq!(err.fields["differs"], json!("revision"));
        assert!(
            err.message.contains(pinned) && err.message.contains(landed),
            "the refusal names both pins: {}",
            err.message
        );

        // Host model and width guards also name both sides before any vector
        // is requested.
        let engine_settings = |model: &str, dim: i64| Settings {
            model_id: model.into(),
            embedding_dim: dim,
            ..http_settings(host.url(), model, dim)
        };
        let wrong_model = ExternalEmbedder::open(&engine_settings("owner/other-model", 64))
            .expect_err("model mismatch");
        assert_eq!(wrong_model.code, "CONFIG_INVALID");
        assert!(
            wrong_model.message.contains("owner/text-model")
                && wrong_model.message.contains("owner/other-model"),
            "{}",
            wrong_model.message
        );
        let wrong_dim = ExternalEmbedder::open(&engine_settings("owner/text-model", 32))
            .expect_err("dim mismatch");
        assert_eq!(wrong_dim.code, "CONFIG_INVALID");
        assert!(
            wrong_dim.message.contains("64-wide") && wrong_dim.message.contains("32-wide"),
            "{}",
            wrong_dim.message
        );
    }

    #[test]
    fn http_embedding_retries_without_base64_when_endpoint_rejects_the_field() {
        use std::sync::Mutex;
        let seen = Arc::new(Mutex::new(Vec::<StubRequest>::new()));
        let seen_handler = Arc::clone(&seen);
        let host = StubServer::start(move |request| {
            seen_handler.lock().unwrap().push(request.clone());
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => StubReply::json(
                    200,
                    json!({"data": [
                        embroider_row(
                            "owner/text-model",
                            "embed",
                            64,
                            Some("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1"),
                        )
                    ]}),
                ),
                ("POST", "/v1/embeddings") => {
                    if request.body.get("encoding_format").is_some() {
                        StubReply::raw(400, "unknown field encoding_format")
                    } else {
                        let rows: Vec<Json> = request.body["input"]
                            .as_array()
                            .expect("input array")
                            .iter()
                            .map(|value| {
                                let text = value.as_str().unwrap_or_default();
                                json!({"embedding": deterministic_vector(text, 64)})
                            })
                            .collect();
                        StubReply::json(200, json!({"data": rows}))
                    }
                }
                _ => StubReply::json(404, json!({})),
            }
        });
        let engine = ExternalEmbedder::open(&http_settings(host.url(), "owner/text-model", 64))
            .expect("open host rejecting encoding_format");
        let vector = engine.encode_one("hello", "Query").expect("array result");
        assert_eq!(vector, deterministic_vector("hello", 64));
        engine.encode_one("again", "Query").expect("second");
        assert_eq!(
            engine.spec_report().unwrap()["encoding_format"],
            json!("json")
        );
        let requests = seen.lock().unwrap();
        let embeds: Vec<&StubRequest> = requests
            .iter()
            .filter(|request| request.path == "/v1/embeddings")
            .collect();
        assert_eq!(embeds.len(), 3, "first batch retried once, second did not");
        assert!(embeds[0].body.get("encoding_format").is_some());
        assert!(embeds[1].body.get("encoding_format").is_none());
        assert!(embeds[2].body.get("encoding_format").is_none());
    }

    #[test]
    fn http_embeddings_batch_by_setting_and_bound_concurrency() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let inflight = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let posts = Arc::new(AtomicUsize::new(0));
        let batch_lengths = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
        let in_handler = Arc::clone(&inflight);
        let peak_handler = Arc::clone(&peak);
        let posts_handler = Arc::clone(&posts);
        let lengths_handler = Arc::clone(&batch_lengths);
        let host = StubServer::start(move |request| match request.path.as_str() {
            "/v1/models" => StubReply::json(
                200,
                json!({"data": [
                    embroider_row(
                        "owner/text-model",
                        "embed",
                        64,
                        Some("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1"),
                    )
                ]}),
            ),
            "/v1/embeddings" => {
                posts_handler.fetch_add(1, Ordering::SeqCst);
                let now = in_handler.fetch_add(1, Ordering::SeqCst) + 1;
                peak_handler.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(60));
                in_handler.fetch_sub(1, Ordering::SeqCst);
                let inputs = request.body["input"].as_array().expect("input array");
                lengths_handler.lock().unwrap().push(inputs.len());
                let rows: Vec<Json> = inputs
                    .iter()
                    .map(|value| {
                        let text = value.as_str().unwrap_or_default();
                        json!({"embedding": base64_vector(&deterministic_vector(text, 64))})
                    })
                    .collect();
                StubReply::json(200, json!({"data": rows}))
            }
            _ => StubReply::json(404, json!({})),
        });
        let mut settings = http_settings(host.url(), "owner/text-model", 64);
        settings.batch_size = 8;
        let engine = ExternalEmbedder::open_with_options(&settings, Duration::from_secs(5), 3)
            .expect("open batch stub");
        let texts: Vec<String> = (0..40).map(|index| format!("chunk-{index}")).collect();
        let vectors = engine
            .encode_many(&texts, "Document")
            .expect("batched encode");
        assert_eq!(vectors.len(), texts.len());
        for (index, vector) in vectors.iter().enumerate() {
            assert_eq!(
                *vector,
                deterministic_vector(&texts[index], 64),
                "batch order is preserved at {index}"
            );
        }
        assert_eq!(posts.load(Ordering::SeqCst), 5, "40 / 8 = 5 requests");
        let mut lengths = batch_lengths.lock().unwrap().clone();
        lengths.sort_unstable();
        assert_eq!(lengths, vec![8, 8, 8, 8, 8]);
        let peak = peak.load(Ordering::SeqCst);
        assert!(
            (2..=3).contains(&peak),
            "bounded concurrency should overlap batches but stay <= 3, got {peak}"
        );
        let report = engine.spec_report().unwrap();
        assert_eq!(report["batch_size"], json!(8));
        assert_eq!(report["concurrency"], json!(3));
    }

    #[cfg(feature = "store")]
    #[test]
    fn graph_refuses_http_space_mismatch_before_any_embedding_request() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let embed_posts = Arc::new(AtomicUsize::new(0));
        let posts = Arc::clone(&embed_posts);
        let host = StubServer::start(move |request| match request.path.as_str() {
            "/v1/models" => StubReply::json(
                200,
                json!({"data": [
                    embroider_row(
                        "owner/text-model",
                        "embed",
                        64,
                        Some("embroider/owner/text-model@newrev:fp32:64:2048:text_embed:v1"),
                    )
                ]}),
            ),
            "/v1/embeddings" => {
                posts.fetch_add(1, Ordering::SeqCst);
                StubReply::json(200, json!({"data": [{"embedding": vec![0.0f32; 64]}]}))
            }
            _ => StubReply::json(404, json!({})),
        });
        let dir = tempfile::tempdir().expect("temp dir");
        let db = dir.path().join("graph.db");
        crate::store::Store::init(&db, 64).expect("init");
        let base = Settings {
            db_path: db.to_string_lossy().into_owned(),
            model_id: "owner/text-model".into(),
            embedding_dim: 64,
            ..Default::default()
        };
        let store = crate::store::Store::open_writable(&base).expect("open store");
        store
            .write("CREATE (:Concept {id: 'seed'})", vec![])
            .expect("seed concept");
        store
            .set_meta_text(
                "embedding_space",
                "embroider/owner/text-model@oldrev:fp32:64:2048:text_embed:v1",
            )
            .expect("pin space");
        store
            .set_meta_text("embedding_model", "owner/text-model")
            .expect("pin model");
        store
            .set_meta_int("embedding_precision", 32)
            .expect("pin precision");
        drop(store);

        let settings = Settings {
            db_path: db.to_string_lossy().into_owned(),
            ..http_settings(host.url(), "owner/text-model", 64)
        };
        let router = crate::ops::Router::open(&settings).expect("open router");
        let mut params = Map::new();
        params.insert("texts".into(), json!(["hello"]));
        let err = router.call("embed", &params).expect_err("pin refusal");
        assert_eq!(err.code, "SPACE_PIN_MISMATCH");
        assert_eq!(embed_posts.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn image_lane_uses_image_token_and_rejects_empty_env_values() {
        let seen = Arc::new(Mutex::new(Vec::<StubRequest>::new()));
        let seen_handler = Arc::clone(&seen);
        let host = StubServer::start(move |request| {
            seen_handler.lock().unwrap().push(request.clone());
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/text/v1/models") => StubReply::json(
                    200,
                    json!({"data": [
                        embroider_row(
                            "owner/text-model",
                            "embed",
                            64,
                            Some("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1"),
                        )
                    ]}),
                ),
                ("POST", "/text/v1/embeddings") => {
                    let rows: Vec<Json> = request.body["input"]
                        .as_array()
                        .expect("input array")
                        .iter()
                        .map(|value| {
                            let text = value.as_str().unwrap_or_default();
                            json!({"embedding": base64_vector(&deterministic_vector(text, 64))})
                        })
                        .collect();
                    StubReply::json(200, json!({"data": rows}))
                }
                ("GET", "/vision/v1/models") => {
                    let mut row = embroider_row(
                        "owner/vision-model",
                        "vision",
                        64,
                        Some("embroider/owner/vision-model@rev:fp32:64:0:image_embed:v1"),
                    );
                    row["text_partner"] = json!("owner/text-model");
                    row["text_partner_space"] =
                        json!("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1");
                    StubReply::json(200, json!({"data": [row]}))
                }
                ("POST", "/vision/v1/images/embeddings") => StubReply::json(
                    200,
                    json!({"data": [{"embedding": base64_vector(&vec![0.5f32; 64])}]}),
                ),
                _ => StubReply::json(404, json!({})),
            }
        });
        let suffix = format!("{}", std::process::id());
        let text_env = format!("OKFGRAPH_TEST_TEXT_TOKEN_{suffix}");
        let image_env = format!("OKFGRAPH_TEST_IMAGE_TOKEN_{suffix}");
        std::env::set_var(&text_env, "text-secret");
        std::env::set_var(&image_env, "image-secret");

        let text_settings = Settings {
            backend: "external".into(),
            endpoint_url: format!("{}/text", host.url()),
            api_key_env: text_env.clone(),
            model_id: "owner/text-model".into(),
            embedding_dim: 64,
            embed_identity: "auto".into(),
            ..Default::default()
        };
        let embedder = ExternalEmbedder::open_with_timeout(&text_settings, Duration::from_secs(5))
            .expect("open text stub");
        embedder.encode_one("hello", "Query").expect("encode");

        let image_settings = Settings {
            image_backend: "external".into(),
            image_endpoint_url: format!("{}/vision", host.url()),
            image_api_key_env: image_env.clone(),
            api_key_env: text_env.clone(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 64,
            ..Default::default()
        };
        let vision = ExternalVision::open_with_timeout(&image_settings, Duration::from_secs(5))
            .expect("open vision stub");
        vision.encode_image(b"image bytes").expect("encode image");

        {
            let requests = seen.lock().unwrap();
            let text_requests: Vec<_> = requests
                .iter()
                .filter(|request| request.path.starts_with("/text/"))
                .collect();
            assert!(!text_requests.is_empty());
            for request in text_requests {
                assert_eq!(
                    request.headers.get("authorization").map(String::as_str),
                    Some("Bearer text-secret"),
                    "text request {} carried the image token",
                    request.path
                );
            }
            let image_requests: Vec<_> = requests
                .iter()
                .filter(|request| request.path.starts_with("/vision/"))
                .collect();
            assert!(!image_requests.is_empty());
            for request in image_requests {
                assert_eq!(
                    request.headers.get("authorization").map(String::as_str),
                    Some("Bearer image-secret"),
                    "image request {} carried the text token",
                    request.path
                );
            }
        }

        let empty_env = format!("OKFGRAPH_TEST_EMPTY_TOKEN_{suffix}");
        std::env::set_var(&empty_env, "");
        let err = auth_headers(&empty_env, "image").expect_err("empty env value must refuse");
        assert_eq!(err.code, "CONFIG_INVALID");
        assert!(err.message.contains("empty or missing"), "{}", err.message);
        let mut broken = image_settings;
        broken.image_api_key_env = empty_env.clone();
        let err = ExternalVision::open_with_timeout(&broken, Duration::from_secs(5))
            .expect_err("empty image token env must refuse before HTTP");
        assert_eq!(err.code, "CONFIG_INVALID");
        assert!(err.message.contains("empty or missing"), "{}", err.message);

        std::env::remove_var(&text_env);
        std::env::remove_var(&image_env);
        std::env::remove_var(&empty_env);
    }

    #[test]
    fn decode_embedding_rejects_non_finite_values() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bytes = 0.5f32.to_le_bytes().to_vec();
            bytes.extend_from_slice(&bad.to_le_bytes());
            let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
            let err = decode_embedding(&json!({"embedding": encoded}), "http://h/v1/embeddings")
                .expect_err("non-finite value must be refused");
            assert!(err.to_string().contains("not finite"), "{err}");
        }
        let good = base64::engine::general_purpose::STANDARD.encode(0.5f32.to_le_bytes());
        let (values, is_base64) =
            decode_embedding(&json!({"embedding": good}), "http://h/v1/embeddings")
                .expect("finite base64");
        assert_eq!(values, vec![0.5f32]);
        assert!(is_base64);
    }

    #[test]
    fn external_vision_probe_refusals_are_config_invalid_with_fields() {
        for status in [401u16, 500] {
            let host = StubServer::start(move |request| match request.path.as_str() {
                "/v1/models" => StubReply::raw(status, "not ok"),
                _ => StubReply::json(404, json!({})),
            });
            let settings = Settings {
                image_backend: "external".into(),
                image_endpoint_url: host.url().into(),
                image_model_id: Some("owner/vision-model".into()),
                model_id: "owner/text-model".into(),
                embedding_dim: 64,
                ..Default::default()
            };
            let err = ExternalVision::open_with_timeout(&settings, Duration::from_secs(5))
                .expect_err("probe refusal");
            assert_eq!(
                err.code, "CONFIG_INVALID",
                "status {status}: {}",
                err.message
            );
            assert_eq!(
                err.fields.get("lane"),
                Some(&Json::String("image".into())),
                "status {status}"
            );
            assert_eq!(
                err.fields.get("model"),
                Some(&Json::String("owner/vision-model".into())),
                "status {status}"
            );
        }

        let host = StubServer::start(|request| match request.path.as_str() {
            "/v1/models" => StubReply::json(
                200,
                json!({"data": [
                    embroider_row(
                        "",
                        "vision",
                        64,
                        Some("embroider/owner/vision-model@rev:fp32:64:0:image_embed:v1"),
                    )
                ]}),
            ),
            _ => StubReply::json(404, json!({})),
        });
        let settings = Settings {
            image_backend: "external".into(),
            image_endpoint_url: host.url().into(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 64,
            ..Default::default()
        };
        let err = ExternalVision::open_with_timeout(&settings, Duration::from_secs(5))
            .expect_err("empty identity id");
        assert_eq!(err.code, "CONFIG_INVALID");
        assert_eq!(err.fields.get("lane"), Some(&Json::String("image".into())));
        assert_eq!(
            err.fields.get("model"),
            Some(&Json::String("owner/vision-model".into()))
        );

        let host = StubServer::start(|request| match request.path.as_str() {
            "/v1/models" => StubReply::json(
                200,
                json!({"data": [
                    embroider_row(
                        "owner/vision-model",
                        "vision",
                        64,
                        Some("embroider/owner/vision-model@rev:fp32:64:0:image_embed:v1"),
                    )
                ]}),
            ),
            _ => StubReply::json(404, json!({})),
        });
        let settings = Settings {
            image_backend: "external".into(),
            image_endpoint_url: host.url().into(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 64,
            ..Default::default()
        };
        let err = ExternalVision::open_with_timeout(&settings, Duration::from_secs(5))
            .expect_err("missing text partner");
        assert_eq!(err.code, "IMAGE_PIN_MISMATCH");
        assert_eq!(err.fields.get("lane"), Some(&Json::String("image".into())));
        assert_eq!(
            err.fields.get("model"),
            Some(&Json::String("owner/vision-model".into()))
        );
    }

    #[test]
    fn text_and_rerank_unreachable_probes_preserve_external_unavailable() {
        let embed_settings = Settings {
            backend: "external".into(),
            endpoint_url: "http://127.0.0.1:9".into(),
            model_id: "owner/text-model".into(),
            embedding_dim: 64,
            embed_identity: "auto".into(),
            ..Default::default()
        };
        let err = ExternalEmbedder::open_with_timeout(&embed_settings, Duration::from_secs(2))
            .expect_err("unreachable embed host");
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE", "{}", err.message);

        let rerank_settings = Settings {
            rerank_backend: "external".into(),
            rerank_endpoint_url: "http://127.0.0.1:9".into(),
            rerank_model_id: "owner/rerank-model".into(),
            rerank_identity: "auto".into(),
            ..Default::default()
        };
        let err = ExternalReranker::open_with_timeout(&rerank_settings, Duration::from_secs(2))
            .expect_err("unreachable rerank host");
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE", "{}", err.message);

        let vision_settings = Settings {
            image_backend: "external".into(),
            image_endpoint_url: "http://127.0.0.1:9".into(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 64,
            ..Default::default()
        };
        let err = ExternalVision::open_with_timeout(&vision_settings, Duration::from_secs(2))
            .expect_err("unreachable vision host");
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE", "{}", err.message);
    }

    #[test]
    fn base64_field_refusal_is_narrowed_and_unrelated_errors_do_not_retry() {
        let http = |status: u16, body: &str| {
            Refusal::http(
                "http://h/v1/embeddings",
                reqwest::StatusCode::from_u16(status).unwrap(),
                body,
            )
        };
        assert!(base64_field_refused(&http(
            400,
            "unknown field encoding_format"
        )));
        assert!(base64_field_refused(&http(422, "bad encoding_format")));
        assert!(base64_field_refused(&http(415, "Unsupported Media Type")));
        assert!(base64_field_refused(&Refusal::http_status_only(
            "http://h/v1/embeddings",
            reqwest::StatusCode::NOT_IMPLEMENTED,
        )));
        assert!(!base64_field_refused(&http(400, "context length exceeded")));
        assert!(!base64_field_refused(&http(422, "malformed image")));
        assert!(!base64_field_refused(&http(
            400,
            "unknown model owner/text-model"
        )));
        assert!(!base64_field_refused(&http(500, "internal error")));
        assert!(!base64_field_refused(&Refusal::Transport {
            endpoint: "http://h/v1/embeddings".into(),
            detail: "encoding_format connection reset".into(),
            remedy: String::new(),
        }));
        assert!(!base64_field_refused(&Refusal::shape(
            "http://h/v1/embeddings: invalid JSON response"
        )));

        let posts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let posts_handler = Arc::clone(&posts);
        let host = StubServer::start(move |request| {
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => StubReply::json(
                    200,
                    json!({"data": [
                        embroider_row(
                            "owner/text-model",
                            "embed",
                            64,
                            Some("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1"),
                        )
                    ]}),
                ),
                ("POST", "/v1/embeddings") => {
                    posts_handler.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    StubReply::raw(400, "context length exceeded")
                }
                _ => StubReply::json(404, json!({})),
            }
        });
        let engine = ExternalEmbedder::open(&http_settings(host.url(), "owner/text-model", 64))
            .expect("open stub");
        let err = engine
            .encode_one("too long", "Document")
            .expect_err("unrelated 400");
        assert_eq!(err.code, "INTERNAL");
        assert!(
            err.message.contains("context length exceeded"),
            "{}",
            err.message
        );
        assert_eq!(
            posts.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "unrelated 400 must not duplicate the POST"
        );
    }

    #[test]
    fn embedding_rows_follow_data_index_and_validate_bad_indexes() {
        let rows = vec![
            json!({"index": 2, "embedding": [3.0]}),
            json!({"index": 0, "embedding": [1.0]}),
            json!({"index": 1, "embedding": [2.0]}),
        ];
        let ordered = ordered_embedding_rows(&rows, 3, "http://h").expect("ordered");
        let values: Vec<f32> = ordered
            .iter()
            .map(|row| decode_embedding(row, "http://h").expect("decode").0[0])
            .collect();
        assert_eq!(values, vec![1.0, 2.0, 3.0]);

        let no_index = vec![json!({"embedding": [1.0]}), json!({"embedding": [2.0]})];
        assert_eq!(
            ordered_embedding_rows(&no_index, 2, "http://h")
                .expect("no index")
                .len(),
            2
        );
        assert!(
            ordered_embedding_rows(&[json!({"index": 0}), json!({"index": 0})], 2, "http://h")
                .is_err()
        );
        assert!(
            ordered_embedding_rows(&[json!({"index": 0}), json!({"index": 2})], 2, "http://h")
                .is_err()
        );
        assert!(ordered_embedding_rows(
            &[json!({"index": 0}), json!({"embedding": [1.0]})],
            2,
            "http://h"
        )
        .is_err());

        let host =
            StubServer::start(
                |request| match (request.method.as_str(), request.path.as_str()) {
                    ("GET", "/v1/models") => StubReply::json(
                        200,
                        json!({"data": [
                            embroider_row(
                                "owner/text-model",
                                "embed",
                                64,
                                Some("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1"),
                            )
                        ]}),
                    ),
                    ("POST", "/v1/embeddings") => {
                        let inputs = request.body["input"].as_array().expect("inputs");
                        let mut rows: Vec<Json> = inputs
                            .iter()
                            .enumerate()
                            .map(|(index, value)| {
                                let text = value.as_str().unwrap_or_default();
                                json!({"index": index, "embedding": deterministic_vector(text, 64)})
                            })
                            .collect();
                        rows.reverse();
                        StubReply::json(200, json!({"data": rows}))
                    }
                    _ => StubReply::json(404, json!({})),
                },
            );
        let engine = ExternalEmbedder::open(&http_settings(host.url(), "owner/text-model", 64))
            .expect("open embed");
        let texts = vec![
            "first".to_string(),
            "second".to_string(),
            "third".to_string(),
        ];
        let vectors = engine
            .encode_many(&texts, "Document")
            .expect("embedding batch");
        for (index, text) in texts.iter().enumerate() {
            assert_eq!(
                vectors[index],
                deterministic_vector(text, 64),
                "out-of-order data[] index at input {index}"
            );
        }

        let vision_host =
            StubServer::start(
                |request| match (request.method.as_str(), request.path.as_str()) {
                    ("GET", "/v1/models") => {
                        let mut row = embroider_row(
                            "owner/vision-model",
                            "vision",
                            64,
                            Some("embroider/owner/vision-model@rev:fp32:64:0:image_embed:v1"),
                        );
                        row["text_partner"] = json!("owner/text-model");
                        row["text_partner_space"] =
                            json!("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1");
                        StubReply::json(200, json!({"data": [row]}))
                    }
                    ("POST", "/v1/images/embeddings") => {
                        let images = request.body["image"].as_array().expect("images");
                        let mut rows: Vec<Json> = images
                            .iter()
                            .enumerate()
                            .map(|(index, _)| {
                                let seed = (index + 1) as f32;
                                json!({
                                    "index": index,
                                    "embedding": base64_vector(&vec![seed; 64]),
                                })
                            })
                            .collect();
                        rows.reverse();
                        StubReply::json(200, json!({"data": rows}))
                    }
                    _ => StubReply::json(404, json!({})),
                },
            );
        let vision_settings = Settings {
            image_backend: "external".into(),
            image_endpoint_url: vision_host.url().into(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 64,
            ..Default::default()
        };
        let vision = ExternalVision::open_with_timeout(&vision_settings, Duration::from_secs(5))
            .expect("open vision");
        let items: [&[u8]; 3] = [b"one", b"two", b"three"];
        let vectors = vision.encode_images(&items).expect("image batch");
        assert_eq!(vectors[0], vec![1.0f32; 64]);
        assert_eq!(vectors[1], vec![2.0f32; 64]);
        assert_eq!(vectors[2], vec![3.0f32; 64]);
    }

    #[test]
    fn pool_first_open_is_serialized_under_concurrent_access() {
        use crate::embed::{EmbedderPool, RerankerPool, VisionPool};
        use std::sync::atomic::AtomicUsize;
        use std::sync::Barrier;

        fn concurrent_calls<F>(count: usize, call: F) -> Vec<Result<()>>
        where
            F: Fn() -> Result<()> + Send + Sync + 'static,
        {
            let barrier = Arc::new(Barrier::new(count));
            let call = Arc::new(call);
            let handles: Vec<_> = (0..count)
                .map(|_| {
                    let barrier = Arc::clone(&barrier);
                    let call = Arc::clone(&call);
                    std::thread::spawn(move || {
                        barrier.wait();
                        call()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("join"))
                .collect()
        }

        // EmbedderPool: one /v1/models probe for 8 concurrent first callers.
        let models = Arc::new(AtomicUsize::new(0));
        let models_handler = Arc::clone(&models);
        let host = StubServer::start(move |request| {
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => {
                    models_handler.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(120));
                    StubReply::json(
                        200,
                        json!({"data": [
                            embroider_row(
                                "owner/text-model",
                                "embed",
                                64,
                                Some("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1"),
                            )
                        ]}),
                    )
                }
                _ => StubReply::json(404, json!({})),
            }
        });
        let settings = Arc::new(http_settings(host.url(), "owner/text-model", 64));
        let pool = EmbedderPool::new();
        for result in concurrent_calls(8, move || {
            let pool = pool.clone();
            let settings = Arc::clone(&settings);
            pool.get(&settings).map(|_| ())
        }) {
            result.expect("embedder pool get");
        }
        assert_eq!(
            models.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "embedder pool probed /v1/models once"
        );

        // RerankerPool: one probe for 8 concurrent scorers.
        let models = Arc::new(AtomicUsize::new(0));
        let models_handler = Arc::clone(&models);
        let host = StubServer::start(move |request| {
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => {
                    models_handler.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(120));
                    StubReply::json(
                        200,
                        json!({"data": [
                            embroider_row("owner/rerank-model", "rerank", 0, None)
                        ]}),
                    )
                }
                ("POST", "/v1/rerank") => StubReply::json(
                    200,
                    json!({"results": [{"index": 0, "relevance_score": 1.0}]}),
                ),
                _ => StubReply::json(404, json!({})),
            }
        });
        let settings = Arc::new(Settings {
            rerank_backend: "external".into(),
            rerank_endpoint_url: host.url().into(),
            rerank_model_id: "owner/rerank-model".into(),
            ..Default::default()
        });
        let pool = RerankerPool::new();
        for result in concurrent_calls(8, move || {
            let pool = pool.clone();
            let settings = Arc::clone(&settings);
            pool.score(&settings, "query", &["doc".into()]).map(|_| ())
        }) {
            result.expect("reranker pool score");
        }
        assert_eq!(
            models.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "reranker pool probed /v1/models once"
        );

        // VisionPool: one probe for 8 concurrent first callers.
        let models = Arc::new(AtomicUsize::new(0));
        let models_handler = Arc::clone(&models);
        let host = StubServer::start(move |request| {
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => {
                    models_handler.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(120));
                    let mut row = embroider_row(
                        "owner/vision-model",
                        "vision",
                        64,
                        Some("embroider/owner/vision-model@rev:fp32:64:0:image_embed:v1"),
                    );
                    row["text_partner"] = json!("owner/text-model");
                    row["text_partner_space"] =
                        json!("embroider/owner/text-model@rev:fp32:64:2048:text_embed:v1");
                    StubReply::json(200, json!({"data": [row]}))
                }
                _ => StubReply::json(404, json!({})),
            }
        });
        let settings = Arc::new(Settings {
            image_backend: "external".into(),
            image_endpoint_url: host.url().into(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 64,
            ..Default::default()
        });
        let pool = VisionPool::new();
        for result in concurrent_calls(8, move || {
            let pool = pool.clone();
            let settings = Arc::clone(&settings);
            pool.get(&settings).map(|_| ())
        }) {
            result.expect("vision pool get");
        }
        assert_eq!(
            models.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "vision pool probed /v1/models once"
        );
    }

    #[test]
    fn auth_headers_rejects_whitespace_only_env_value() {
        let env_name = format!(
            "OKFGRAPH_TEST_WS_TOKEN_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        std::env::set_var(&env_name, "   \t\r\n  ");
        let err = auth_headers(&env_name, "image").expect_err("whitespace-only env must refuse");
        std::env::remove_var(&env_name);
        assert_eq!(err.code, "CONFIG_INVALID");
        assert!(err.message.contains("empty or missing"), "{}", err.message);
    }

    #[test]
    fn concurrent_post_embed_batches_probe_base64_once() {
        let base64_posts = Arc::new(AtomicUsize::new(0));
        let json_posts = Arc::new(AtomicUsize::new(0));
        let b64_handler = Arc::clone(&base64_posts);
        let json_handler = Arc::clone(&json_posts);
        let host = StubServer::start(move |request| {
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => StubReply::json(
                    200,
                    json!({"data": [embroider_row(
                        "owner/text-model",
                        "embed",
                        4,
                        Some("embroider/owner/text-model@rev:fp32:4:2048:text_embed:v1"),
                    )]}),
                ),
                ("POST", "/v1/embeddings") => {
                    let body = &request.body;
                    if body.get("encoding_format").is_some() {
                        b64_handler.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(80));
                        return StubReply::json(
                            422,
                            json!({"error": {"message": "unsupported field encoding_format"}}),
                        );
                    }
                    json_handler.fetch_add(1, Ordering::SeqCst);
                    let count = body["input"].as_array().map_or(0, Vec::len);
                    let data: Vec<Json> = (0..count)
                        .map(|i| json!({"index": i, "embedding": [0.25, 0.25, 0.25, 0.25]}))
                        .collect();
                    StubReply::json(200, json!({"data": data}))
                }
                _ => StubReply::json(404, json!({})),
            }
        });
        let settings = Settings {
            backend: "external".into(),
            endpoint_url: host.url().into(),
            model_id: "owner/text-model".into(),
            embedding_dim: 4,
            embed_identity: "auto".into(),
            ..Default::default()
        };
        let mut embedder =
            ExternalEmbedder::open_with_timeout(&settings, Duration::from_secs(5)).expect("open");
        embedder.batch_size = 1;
        embedder.concurrency = 4;
        let texts: Vec<String> = (0..6).map(|i| format!("doc {i}")).collect();
        let vectors = embedder
            .post_embed(&texts, "Document")
            .expect("concurrent post_embed");
        assert_eq!(vectors.len(), 6);
        assert_eq!(
            base64_posts.load(Ordering::SeqCst),
            1,
            "base64 must be probed only once across concurrent batches"
        );
        assert_eq!(json_posts.load(Ordering::SeqCst), 6);
    }

    #[test]
    fn external_vision_falls_back_to_json_array_when_base64_refused() {
        let base64_posts = Arc::new(AtomicUsize::new(0));
        let json_posts = Arc::new(AtomicUsize::new(0));
        let b64_handler = Arc::clone(&base64_posts);
        let json_handler = Arc::clone(&json_posts);
        let host = StubServer::start(move |request| {
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => {
                    let mut row = embroider_row(
                        "owner/vision-model",
                        "vision",
                        4,
                        Some("embroider/owner/vision-model@rev:fp32:4:0:image_embed:v1"),
                    );
                    row["text_partner"] = json!("owner/text-model");
                    row["text_partner_space"] =
                        json!("embroider/owner/text-model@rev:fp32:4:2048:text_embed:v1");
                    StubReply::json(200, json!({"data": [row]}))
                }
                ("POST", "/v1/images/embeddings") => {
                    let body = &request.body;
                    if body.get("encoding_format").is_some() {
                        b64_handler.fetch_add(1, Ordering::SeqCst);
                        return StubReply::json(
                            400,
                            json!({"error": {"message": "encoding_format base64 not supported"}}),
                        );
                    }
                    json_handler.fetch_add(1, Ordering::SeqCst);
                    let count = body["image"].as_array().map_or(0, Vec::len);
                    let data: Vec<Json> = (0..count)
                        .map(|i| json!({"index": i, "embedding": [0.5, 0.5, 0.5, 0.5]}))
                        .collect();
                    StubReply::json(200, json!({"data": data}))
                }
                _ => StubReply::json(404, json!({})),
            }
        });
        let settings = Settings {
            image_backend: "external".into(),
            image_endpoint_url: host.url().into(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 4,
            ..Default::default()
        };
        let vision =
            ExternalVision::open_with_timeout(&settings, Duration::from_secs(5)).expect("open");
        let first = vision.encode_image(b"img-1").expect("fallback encode");
        assert_eq!(first, vec![0.5f32; 4]);
        let second = vision
            .encode_images(&[b"img-2", b"img-3"])
            .expect("remembered json mode");
        assert_eq!(second, vec![vec![0.5f32; 4], vec![0.5f32; 4]]);
        assert_eq!(
            base64_posts.load(Ordering::SeqCst),
            1,
            "vision lane must remember base64 refusal"
        );
        assert_eq!(json_posts.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn post_embed_queue_avoids_hol_blocking_and_fails_fast() {
        // Non-HOL: batch 0 stalls until batch 2 finishes, proving worker 1 did
        // not wait for a chunks(2) wave barrier on batch 0.
        let b0 = [0usize];
        let b1 = [1usize];
        let b2 = [2usize];
        let b3 = [3usize];
        let batches: Vec<&[usize]> = vec![&b0, &b1, &b2, &b3];
        let batch2_done = Arc::new(AtomicBool::new(false));
        let out = run_batches_parallel(&batches, 4, 2, "test", |part| {
            let id = part[0];
            if id == 0 {
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while !batch2_done.load(Ordering::Acquire) {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "batch 0 stalled waiting for batch 2 (HOL wave barrier detected)"
                    );
                    std::thread::sleep(Duration::from_millis(10));
                }
            } else if id == 2 {
                batch2_done.store(true, Ordering::Release);
            }
            Ok(vec![vec![id as f32]])
        })
        .expect("non-HOL queue completes");
        assert_eq!(out, vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]]);

        // Fail-fast: once batch 0 fails, unstarted queued batches are skipped.
        let started = Arc::new(AtomicUsize::new(0));
        let b4 = [4usize];
        let b5 = [5usize];
        let many: Vec<&[usize]> = vec![&b0, &b1, &b2, &b3, &b4, &b5];
        let err = run_batches_parallel(&many, 6, 2, "test", |part| {
            started.fetch_add(1, Ordering::AcqRel);
            if part[0] == 0 {
                return Err(OkfError::new("INTERNAL", "boom"));
            }
            std::thread::sleep(Duration::from_millis(40));
            Ok(vec![vec![part[0] as f32]])
        })
        .expect_err("batch 0 error must fail");
        assert_eq!(err.message, "boom");
        assert!(
            started.load(Ordering::Acquire) < many.len(),
            "fail-fast must stop dequeuing new batches after error (started {})",
            started.load(Ordering::Acquire)
        );
    }

    #[test]
    fn external_lanes_use_configured_timeout_and_concurrency() {
        let settings = Settings {
            http_timeout_ms: Some(250),
            http_concurrency: Some(7),
            ..Default::default()
        };
        assert_eq!(configured_timeout(&settings), Duration::from_millis(250));
        assert_eq!(configured_concurrency(&settings), 7);
        assert_eq!(configured_timeout(&Settings::default()), DEFAULT_TIMEOUT);
        assert_eq!(
            configured_concurrency(&Settings::default()),
            DEFAULT_CONCURRENCY
        );
    }

    #[test]
    fn transient_transport_error_does_not_permanently_disable_rerank_or_vision() {
        // Reranker: a transient transport failure returns EXTERNAL_UNAVAILABLE
        // without latching `down`, so the next call recovers.
        let rerank_calls = Arc::new(AtomicUsize::new(0));
        let rerank_handler = Arc::clone(&rerank_calls);
        let rerank_host = StubServer::start(move |request| {
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => StubReply::json(
                    200,
                    json!({"data": [embroider_row("owner/rerank-model", "rerank", 0, None)]}),
                ),
                ("POST", "/v1/rerank") => {
                    let call = rerank_handler.fetch_add(1, Ordering::SeqCst);
                    if call == 0 {
                        std::thread::sleep(Duration::from_millis(350));
                    }
                    StubReply::json(
                        200,
                        json!({"results": [{"index": 0, "relevance_score": 0.9}]}),
                    )
                }
                _ => StubReply::json(404, json!({})),
            }
        });
        let rerank_settings = Settings {
            rerank_backend: "external".into(),
            rerank_endpoint_url: rerank_host.url().into(),
            rerank_model_id: "owner/rerank-model".into(),
            http_timeout_ms: Some(120),
            ..Default::default()
        };
        let reranker = ExternalReranker::open(&rerank_settings).expect("open reranker");
        let err = reranker
            .score("query", &["doc".into()])
            .expect_err("first call times out");
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE", "{}", err.message);
        assert_eq!(reranker.spec_report()["down"], json!(false));
        let scores = reranker
            .score("query", &["doc".into()])
            .expect("second call recovers");
        assert_eq!(scores, vec![0.9]);
        assert_eq!(reranker.spec_report()["down"], json!(false));

        // Vision: a transient transport failure returns EXTERNAL_UNAVAILABLE
        // without permanently disabling the lane, so the next call recovers.
        let vision_calls = Arc::new(AtomicUsize::new(0));
        let vision_handler = Arc::clone(&vision_calls);
        let vision_host = StubServer::start(move |request| {
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => {
                    let mut row = embroider_row(
                        "owner/vision-model",
                        "vision",
                        4,
                        Some("embroider/owner/vision-model@rev:fp32:4:0:image_embed:v1"),
                    );
                    row["text_partner"] = json!("owner/text-model");
                    row["text_partner_space"] =
                        json!("embroider/owner/text-model@rev:fp32:4:2048:text_embed:v1");
                    StubReply::json(200, json!({"data": [row]}))
                }
                ("POST", "/v1/images/embeddings") => {
                    let call = vision_handler.fetch_add(1, Ordering::SeqCst);
                    if call == 0 {
                        std::thread::sleep(Duration::from_millis(350));
                    }
                    StubReply::json(
                        200,
                        json!({"data": [{"index": 0, "embedding": [0.5, 0.5, 0.5, 0.5]}]}),
                    )
                }
                _ => StubReply::json(404, json!({})),
            }
        });
        let vision_settings = Settings {
            image_backend: "external".into(),
            image_endpoint_url: vision_host.url().into(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 4,
            http_timeout_ms: Some(120),
            ..Default::default()
        };
        let vision = ExternalVision::open(&vision_settings).expect("open vision");
        let err = vision
            .encode_image(b"img")
            .expect_err("first image call times out");
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE", "{}", err.message);
        let vec = vision
            .encode_image(b"img")
            .expect("second image call recovers");
        assert_eq!(vec, vec![0.5f32; 4]);
    }

    #[test]
    fn pools_retry_transient_open_errors_and_cache_permanent_ones() {
        // RerankerPool: first /v1/models fails with 500 -> CONFIG_INVALID (permanent),
        // cached without hitting the host again.
        let perm_calls = Arc::new(AtomicUsize::new(0));
        let perm_handler = Arc::clone(&perm_calls);
        let perm_host = StubServer::start(move |_| {
            perm_handler.fetch_add(1, Ordering::SeqCst);
            StubReply::raw(500, "bad config")
        });
        let perm_settings = Settings {
            rerank_backend: "external".into(),
            rerank_endpoint_url: perm_host.url().into(),
            rerank_model_id: "owner/rerank-model".into(),
            ..Default::default()
        };
        let pool = crate::embed::RerankerPool::new();
        let err1 = pool.get(&perm_settings).expect_err("permanent fail 1");
        let err2 = pool.get(&perm_settings).expect_err("permanent fail 2");
        assert_eq!(err1.code, "CONFIG_INVALID");
        assert_eq!(err2.code, "CONFIG_INVALID");
        assert_eq!(
            perm_calls.load(Ordering::SeqCst),
            1,
            "permanent open error must be cached"
        );

        // VisionPool: first /v1/models times out -> EXTERNAL_UNAVAILABLE (transient),
        // next call retries and succeeds.
        let trans_calls = Arc::new(AtomicUsize::new(0));
        let trans_handler = Arc::clone(&trans_calls);
        let trans_host = StubServer::start(move |request| match request.path.as_str() {
            "/v1/models" => {
                let call = trans_handler.fetch_add(1, Ordering::SeqCst);
                if call == 0 {
                    std::thread::sleep(Duration::from_millis(350));
                }
                let mut row = embroider_row(
                    "owner/vision-model",
                    "vision",
                    4,
                    Some("embroider/owner/vision-model@rev:fp32:4:0:image_embed:v1"),
                );
                row["text_partner"] = json!("owner/text-model");
                row["text_partner_space"] =
                    json!("embroider/owner/text-model@rev:fp32:4:2048:text_embed:v1");
                StubReply::json(200, json!({"data": [row]}))
            }
            _ => StubReply::json(404, json!({})),
        });
        let trans_settings = Settings {
            image_backend: "external".into(),
            image_endpoint_url: trans_host.url().into(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 4,
            http_timeout_ms: Some(120),
            ..Default::default()
        };
        let vision_pool = crate::embed::VisionPool::new();
        let err = vision_pool
            .get(&trans_settings)
            .expect_err("first open times out");
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE", "{}", err.message);
        vision_pool
            .get(&trans_settings)
            .expect("second open retries and succeeds");
        assert!(trans_calls.load(Ordering::SeqCst) >= 2);
    }

    #[test]
    fn rerank_transport_outage_short_circuits_without_tei_fallback() {
        let standard_calls = Arc::new(AtomicUsize::new(0));
        let tei_calls = Arc::new(AtomicUsize::new(0));
        let std_handler = Arc::clone(&standard_calls);
        let tei_handler = Arc::clone(&tei_calls);
        let host = StubServer::start(move |request| {
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => StubReply::json(
                    200,
                    json!({"data": [embroider_row("owner/rerank-model", "rerank", 0, None)]}),
                ),
                ("POST", "/v1/rerank") => {
                    std_handler.fetch_add(1, Ordering::SeqCst);
                    StubReply::json(200, json!({"results": []})).after(Duration::from_millis(400))
                }
                ("POST", "/rerank") => {
                    tei_handler.fetch_add(1, Ordering::SeqCst);
                    StubReply::json(200, json!([{"index": 0, "score": 0.9}]))
                }
                _ => StubReply::json(404, json!({})),
            }
        });
        let settings = Settings {
            rerank_backend: "external".into(),
            rerank_endpoint_url: host.url().into(),
            rerank_model_id: "owner/rerank-model".into(),
            http_timeout_ms: Some(150),
            ..Default::default()
        };
        let reranker = ExternalReranker::open(&settings).expect("open reranker");
        let started = std::time::Instant::now();
        let err = reranker
            .score("query", &["doc".into()])
            .expect_err("standard transport outage must fail");
        let elapsed = started.elapsed();
        assert_eq!(err.code, "EXTERNAL_UNAVAILABLE", "{}", err.message);
        assert_eq!(
            err.fields.get("endpoint"),
            Some(&json!(format!("{}/v1/rerank", host.url())))
        );
        assert_eq!(
            tei_calls.load(Ordering::SeqCst),
            0,
            "transport outage on /v1/rerank must not fall back to /rerank"
        );
        assert_eq!(standard_calls.load(Ordering::SeqCst), 1);
        assert!(
            elapsed < Duration::from_millis(350),
            "expected single timeout short-circuit, took {elapsed:?}"
        );
        assert_eq!(reranker.spec_report()["down"], json!(false));
    }

    #[test]
    fn rerank_standard_refusal_with_tei_transport_outage_latches_down() {
        let standard_calls = Arc::new(AtomicUsize::new(0));
        let tei_calls = Arc::new(AtomicUsize::new(0));
        let std_handler = Arc::clone(&standard_calls);
        let tei_handler = Arc::clone(&tei_calls);
        let host = StubServer::start(move |request| {
            match (request.method.as_str(), request.path.as_str()) {
                ("GET", "/v1/models") => StubReply::json(
                    200,
                    json!({"data": [embroider_row("owner/rerank-model", "rerank", 0, None)]}),
                ),
                ("POST", "/v1/rerank") => {
                    std_handler.fetch_add(1, Ordering::SeqCst);
                    StubReply::raw(500, "model crashed")
                }
                ("POST", "/rerank") => {
                    tei_handler.fetch_add(1, Ordering::SeqCst);
                    StubReply::json(200, json!([])).after(Duration::from_millis(400))
                }
                _ => StubReply::json(404, json!({})),
            }
        });
        let settings = Settings {
            rerank_backend: "external".into(),
            rerank_endpoint_url: host.url().into(),
            rerank_model_id: "owner/rerank-model".into(),
            http_timeout_ms: Some(150),
            ..Default::default()
        };
        let reranker = ExternalReranker::open(&settings).expect("open reranker");
        let err = reranker
            .score("query", &["doc".into()])
            .expect_err("non-transport /v1/rerank refusal must fail");
        assert_eq!(err.code, "INTERNAL", "{}", err.message);
        assert_eq!(
            err.fields.get("endpoint"),
            Some(&json!(format!("{}/v1/rerank", host.url())))
        );
        assert_eq!(standard_calls.load(Ordering::SeqCst), 1);
        assert_eq!(tei_calls.load(Ordering::SeqCst), 1);
        assert_eq!(reranker.spec_report()["down"], json!(true));

        let cached = reranker
            .score("query", &["doc".into()])
            .expect_err("latched reranker must stay down");
        assert_eq!(cached.code, "INTERNAL");
        assert!(
            cached.message.contains("rerank disabled for the session"),
            "{}",
            cached.message
        );
        assert_eq!(standard_calls.load(Ordering::SeqCst), 1);
        assert_eq!(tei_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn pools_retry_transient_http_probe_statuses_and_cache_other_refusals() {
        for status in [429u16, 502, 503, 504] {
            // RerankerPool retries transient status on /v1/models.
            let rerank_calls = Arc::new(AtomicUsize::new(0));
            let rerank_handler = Arc::clone(&rerank_calls);
            let rerank_host = StubServer::start(move |request| match request.path.as_str() {
                "/v1/models" => {
                    if rerank_handler.fetch_add(1, Ordering::SeqCst) == 0 {
                        StubReply::raw(status, "temporarily unavailable")
                    } else {
                        StubReply::json(
                            200,
                            json!({"data": [embroider_row("owner/rerank-model", "rerank", 0, None)]}),
                        )
                    }
                }
                _ => StubReply::json(404, json!({})),
            });
            let rerank_settings = Settings {
                rerank_backend: "external".into(),
                rerank_endpoint_url: rerank_host.url().into(),
                rerank_model_id: "owner/rerank-model".into(),
                ..Default::default()
            };
            let rerank_pool = crate::embed::RerankerPool::new();
            let err = rerank_pool
                .get(&rerank_settings)
                .expect_err("transient rerank probe must fail first call");
            assert_eq!(err.code, "EXTERNAL_UNAVAILABLE", "status {status}: {err}");
            assert_eq!(
                err.fields.get("endpoint"),
                Some(&json!(format!("{}/v1/models", rerank_host.url())))
            );
            rerank_pool
                .get(&rerank_settings)
                .expect("rerank pool must retry and succeed after transient status");
            assert_eq!(rerank_calls.load(Ordering::SeqCst), 2);

            // VisionPool retries transient status on /v1/models.
            let vision_calls = Arc::new(AtomicUsize::new(0));
            let vision_handler = Arc::clone(&vision_calls);
            let vision_host = StubServer::start(move |request| match request.path.as_str() {
                "/v1/models" => {
                    if vision_handler.fetch_add(1, Ordering::SeqCst) == 0 {
                        StubReply::raw(status, "temporarily unavailable")
                    } else {
                        let mut row = embroider_row(
                            "owner/vision-model",
                            "vision",
                            4,
                            Some("embroider/owner/vision-model@rev:fp32:4:0:image_embed:v1"),
                        );
                        row["text_partner"] = json!("owner/text-model");
                        row["text_partner_space"] =
                            json!("embroider/owner/text-model@rev:fp32:4:2048:text_embed:v1");
                        StubReply::json(200, json!({"data": [row]}))
                    }
                }
                _ => StubReply::json(404, json!({})),
            });
            let vision_settings = Settings {
                image_backend: "external".into(),
                image_endpoint_url: vision_host.url().into(),
                image_model_id: Some("owner/vision-model".into()),
                model_id: "owner/text-model".into(),
                embedding_dim: 4,
                ..Default::default()
            };
            let vision_pool = crate::embed::VisionPool::new();
            let err = vision_pool
                .get(&vision_settings)
                .expect_err("transient vision probe must fail first call");
            assert_eq!(err.code, "EXTERNAL_UNAVAILABLE", "status {status}: {err}");
            assert_eq!(
                err.fields.get("endpoint"),
                Some(&json!(format!("{}/v1/models", vision_host.url())))
            );
            vision_pool
                .get(&vision_settings)
                .expect("vision pool must retry and succeed after transient status");
            assert_eq!(vision_calls.load(Ordering::SeqCst), 2);
        }

        // Permanent 401 on VisionPool stays cached as CONFIG_INVALID.
        let perm_calls = Arc::new(AtomicUsize::new(0));
        let perm_handler = Arc::clone(&perm_calls);
        let perm_host = StubServer::start(move |_| {
            perm_handler.fetch_add(1, Ordering::SeqCst);
            StubReply::raw(401, "unauthorized")
        });
        let perm_settings = Settings {
            image_backend: "external".into(),
            image_endpoint_url: perm_host.url().into(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 4,
            ..Default::default()
        };
        let vision_pool = crate::embed::VisionPool::new();
        assert_eq!(
            vision_pool.get(&perm_settings).unwrap_err().code,
            "CONFIG_INVALID"
        );
        assert_eq!(
            vision_pool.get(&perm_settings).unwrap_err().code,
            "CONFIG_INVALID"
        );
        assert_eq!(perm_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn pools_scope_cached_fatal_errors_by_lane_settings() {
        // RerankerPool: permanent error on host A must not poison host B.
        let calls_a = Arc::new(AtomicUsize::new(0));
        let handler_a = Arc::clone(&calls_a);
        let host_a = StubServer::start(move |_| {
            handler_a.fetch_add(1, Ordering::SeqCst);
            StubReply::raw(401, "unauthorized")
        });
        let host_b = StubServer::start(|request| match request.path.as_str() {
            "/v1/models" => StubReply::json(
                200,
                json!({"data": [embroider_row("owner/rerank-model", "rerank", 0, None)]}),
            ),
            _ => StubReply::json(404, json!({})),
        });
        let settings_a = Settings {
            rerank_backend: "external".into(),
            rerank_endpoint_url: host_a.url().into(),
            rerank_model_id: "owner/rerank-model".into(),
            ..Default::default()
        };
        let settings_b = Settings {
            rerank_endpoint_url: host_b.url().into(),
            ..settings_a.clone()
        };
        let rerank_pool = crate::embed::RerankerPool::new();
        assert_eq!(
            rerank_pool.get(&settings_a).unwrap_err().code,
            "CONFIG_INVALID"
        );
        assert_eq!(
            rerank_pool.get(&settings_a).unwrap_err().code,
            "CONFIG_INVALID"
        );
        assert_eq!(calls_a.load(Ordering::SeqCst), 1);
        rerank_pool
            .get(&settings_b)
            .expect("different endpoint must not hit host A cached fatal error");

        // VisionPool: permanent error on host A must not poison host B.
        let vcalls_a = Arc::new(AtomicUsize::new(0));
        let vhandler_a = Arc::clone(&vcalls_a);
        let vhost_a = StubServer::start(move |_| {
            vhandler_a.fetch_add(1, Ordering::SeqCst);
            StubReply::raw(401, "unauthorized")
        });
        let vhost_b = StubServer::start(|request| match request.path.as_str() {
            "/v1/models" => {
                let mut row = embroider_row(
                    "owner/vision-model",
                    "vision",
                    4,
                    Some("embroider/owner/vision-model@rev:fp32:4:0:image_embed:v1"),
                );
                row["text_partner"] = json!("owner/text-model");
                row["text_partner_space"] =
                    json!("embroider/owner/text-model@rev:fp32:4:2048:text_embed:v1");
                StubReply::json(200, json!({"data": [row]}))
            }
            _ => StubReply::json(404, json!({})),
        });
        let vsettings_a = Settings {
            image_backend: "external".into(),
            image_endpoint_url: vhost_a.url().into(),
            image_model_id: Some("owner/vision-model".into()),
            model_id: "owner/text-model".into(),
            embedding_dim: 4,
            ..Default::default()
        };
        let vsettings_b = Settings {
            image_endpoint_url: vhost_b.url().into(),
            ..vsettings_a.clone()
        };
        let vision_pool = crate::embed::VisionPool::new();
        assert_eq!(
            vision_pool.get(&vsettings_a).unwrap_err().code,
            "CONFIG_INVALID"
        );
        assert_eq!(
            vision_pool.get(&vsettings_a).unwrap_err().code,
            "CONFIG_INVALID"
        );
        assert_eq!(vcalls_a.load(Ordering::SeqCst), 1);
        vision_pool
            .get(&vsettings_b)
            .expect("different vision endpoint must not hit host A cached fatal error");
    }
}
