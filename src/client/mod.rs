//! Talking to an `okf serve` owner without opening a graph (feature `client`).
//!
//! A process that only calls a daemon (Weave's Silk, an IDE extension) builds
//! okfgraph with `default-features = false, features = ["client"]`: this
//! module, settings, model metadata and the op vocabulary, and no LadybugDB,
//! SQLite or ONNX Runtime (0.17, OKF-1).
//!
//! [`OkfClient`] is async and safe inside a tokio runtime. The blocking
//! [`blocking::OpHttpClient`] the CLI uses is behind `client-blocking`.

#[cfg(feature = "client-blocking")]
pub mod blocking;

use crate::error::{OkfError, Result};
use crate::meta::ops::is_op;
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// How long one request may take before the client gives up.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

/// Location of the rendezvous file a live owner writes next to its database.
pub fn discovery_file(db_path: &str) -> PathBuf {
    let path = Path::new(db_path);
    let name = path
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_default();
    path.with_file_name(format!("{name}.serve.json"))
}

fn resolve(path: &Path) -> PathBuf {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()))
}

/// The URL a discovery record names, if the record is whole.
///
/// `pid` is provenance; `/health` is the liveness check. The field stays
/// required so a half-written record is ignored.
fn record_url(db_path: &str) -> Option<String> {
    let raw = std::fs::read_to_string(discovery_file(db_path)).ok()?;
    let data: Value = serde_json::from_str(&raw).ok()?;
    data.get("pid")?.as_u64()?;
    Some(data.get("url")?.as_str()?.to_string())
}

/// Whether a `/health` answer is for the database at `db_path`.
fn serves(health: &Value, db_path: &str) -> bool {
    health
        .get("db_path")
        .and_then(Value::as_str)
        .is_some_and(|served| resolve(Path::new(served)) == resolve(Path::new(db_path)))
}

/// Refuse an op name the server cannot know, before a round trip.
fn check_op(op: &str) -> Result<()> {
    if is_op(op) {
        return Ok(());
    }
    Err(OkfError::new("BAD_VALUE", format!("unknown op {op:?}"))
        .field("op", Value::String(op.into())))
}

/// An op's `data`, or the typed error the envelope carries.
fn unwrap_envelope(envelope: &Value) -> Result<Value> {
    if envelope.get("ok") == Some(&Value::Bool(true)) {
        return Ok(envelope.get("data").cloned().unwrap_or(Value::Null));
    }
    if let Some(error) = envelope.get("error") {
        let mut err = OkfError::from_error_value(error);
        // Outcome errors carry their report in the envelope's data slot.
        err.data = envelope.get("data").cloned();
        err.op = envelope
            .get("op")
            .and_then(Value::as_str)
            .map(str::to_string);
        return Err(err);
    }
    Err(OkfError::internal(
        "server answered without an error envelope",
        "okf serve",
    ))
}

fn http_error(err: reqwest::Error) -> OkfError {
    OkfError::internal(err.to_string(), "reqwest")
}

/// The async client: one `okf serve` over HTTP.
///
/// Unix-socket owners (`unix://`) are reached with the blocking client only.
#[derive(Debug, Clone)]
pub struct OkfClient {
    base: String,
    http: reqwest::Client,
}

impl OkfClient {
    /// A client for the owner at `url`, with [`DEFAULT_TIMEOUT`].
    pub fn at(url: &str) -> Result<Self> {
        Self::with_timeout(url, DEFAULT_TIMEOUT)
    }

    pub fn with_timeout(url: &str, timeout: Duration) -> Result<Self> {
        let base = url.trim_end_matches('/').to_string();
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!("the async client needs an http:// URL, got {url:?}"),
            )
            .remedy("serve the graph over TCP (okf serve --listen 127.0.0.1:0), or use the blocking client for unix://"));
        }
        let http = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .map_err(http_error)?;
        Ok(Self { base, http })
    }

    /// The live owner of `db_path`, or `None` when no daemon serves it.
    ///
    /// The discovery record is trusted only when `/health` answers for the
    /// same database, which also covers a stale record whose pid was reused.
    pub async fn connect(db_path: &str, timeout: Duration) -> Option<Self> {
        let client = Self::with_timeout(&record_url(db_path)?, timeout).ok()?;
        let health = client.health().await.ok()?;
        serves(&health, db_path).then_some(client)
    }

    pub fn url(&self) -> &str {
        &self.base
    }

    /// `GET /health`.
    pub async fn health(&self) -> Result<Value> {
        self.request(reqwest::Method::GET, "/health", None).await
    }

    /// `POST /ops/{op}` with untyped params; the op's `data` or its error.
    pub async fn call_raw(&self, op: &str, params: &Map<String, Value>) -> Result<Value> {
        check_op(op)?;
        self.request(
            reqwest::Method::POST,
            &format!("/ops/{op}"),
            Some(Value::Object(params.clone())),
        )
        .await
    }

    async fn request(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<Value>,
    ) -> Result<Value> {
        let mut request = self
            .http
            .request(method, format!("{}{}", self.base, path))
            .header("Content-Type", "application/json");
        if let Some(body) = &body {
            request = request.json(body);
        }
        let response = request.send().await.map_err(http_error)?;
        let envelope = response
            .json::<Value>()
            .await
            .map_err(|err| OkfError::internal(err.to_string(), "serde_json"))?;
        unwrap_envelope(&envelope)
    }
}

/// The async counterpart of [`blocking::discover`]: the URL of a live owner.
pub async fn discover(db_path: &str, timeout: Duration) -> Option<String> {
    OkfClient::connect(db_path, timeout).await.map(|c| c.base)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// A one-request HTTP server answering `body`, on a thread.
    fn answer_once(body: String) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(reply.as_bytes()).unwrap();
        });
        url
    }

    fn block_on<F: std::future::Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(f)
    }

    #[test]
    fn urls_are_validated() {
        assert!(OkfClient::at("http://127.0.0.1:8765").is_ok());
        let err = OkfClient::at("unix:///tmp/okf.sock").unwrap_err();
        assert_eq!(err.code, "CONFIG_INVALID");
        assert!(err.remedy.is_some(), "the refusal says what to do");
    }

    #[test]
    fn an_op_returns_its_data() {
        let url = answer_once(r#"{"ok": true, "op": "search", "data": {"hits": []}}"#.into());
        let client = OkfClient::at(&url).unwrap();
        let data = block_on(client.call_raw("search", &Map::new())).unwrap();
        assert_eq!(data, serde_json::json!({"hits": []}));
    }

    #[test]
    fn an_error_envelope_is_a_typed_error() {
        let url = answer_once(
            r#"{"ok": false, "op": "read", "error": {"code": "UNKNOWN_CONCEPT", "message": "no such concept", "remedy": "search first"}}"#
                .into(),
        );
        let client = OkfClient::at(&url).unwrap();
        let err = block_on(client.call_raw("read", &Map::new())).unwrap_err();
        assert_eq!(err.code, "UNKNOWN_CONCEPT");
        assert_eq!(err.op.as_deref(), Some("read"));
        assert_eq!(err.remedy.as_deref(), Some("search first"));
    }

    #[test]
    fn an_unknown_op_is_refused_locally() {
        let client = OkfClient::at("http://127.0.0.1:1").unwrap();
        let err = block_on(client.call_raw("drop_everything", &Map::new())).unwrap_err();
        assert_eq!(err.code, "BAD_VALUE");
    }

    #[test]
    fn discovery_checks_the_database() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("graph.db");
        std::fs::write(&db, b"").unwrap();
        let db = db.to_str().unwrap().to_string();
        let other = dir.path().join("other.db");
        let health = serde_json::json!({"ok": true, "data": {"db_path": other.to_str().unwrap()}});
        let url = answer_once(health.to_string());
        std::fs::write(
            discovery_file(&db),
            serde_json::json!({"url": url, "pid": 1}).to_string(),
        )
        .unwrap();
        assert!(
            block_on(discover(&db, Duration::from_secs(2))).is_none(),
            "another graph's owner"
        );

        let health = serde_json::json!({"ok": true, "data": {"db_path": &db}});
        let url = answer_once(health.to_string());
        std::fs::write(
            discovery_file(&db),
            serde_json::json!({"url": url, "pid": 1}).to_string(),
        )
        .unwrap();
        assert_eq!(block_on(discover(&db, Duration::from_secs(2))), Some(url));
    }
}
