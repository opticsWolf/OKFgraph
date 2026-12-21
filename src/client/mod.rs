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
use crate::meta::contract::{Health, JobId, JobOp, JobStatus, JobTicket, Op};
pub use crate::meta::contract::{JobEvent, Lease};
use crate::meta::ops::{contract_compatible, is_op, is_session_op, CONTRACT};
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

/// Location of the bearer-token file an owner writes next to its database
/// (OKF-7). Only the user who started `okf serve` can read it.
pub fn token_file(db_path: &str) -> PathBuf {
    let path = Path::new(db_path);
    let name = path
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_default();
    path.with_file_name(format!("{name}.serve.token"))
}

/// The environment variable a client reads its token from when it was
/// given a URL and no database (`okf-mcp --connect URL`).
pub const TOKEN_ENV: &str = "OKFGRAPH_TOKEN";

/// The bearer token of the owner serving `db_path`: the file its discovery
/// record names (or the default [`token_file`]), else [`TOKEN_ENV`].
/// `None` for an owner started with `--no-auth`.
pub fn token_for(db_path: &str) -> Option<String> {
    let record: Option<Value> = std::fs::read_to_string(discovery_file(db_path))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok());
    if record
        .as_ref()
        .and_then(|r| r.get("auth"))
        .and_then(Value::as_bool)
        == Some(false)
    {
        return None;
    }
    let named = record
        .as_ref()
        .and_then(|r| r.get("token_file"))
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .unwrap_or_else(|| token_file(db_path));
    std::fs::read_to_string(named)
        .ok()
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
        .or_else(env_token)
}

/// [`TOKEN_ENV`], when set and not empty.
pub fn env_token() -> Option<String> {
    std::env::var(TOKEN_ENV)
        .ok()
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
}

fn resolve(path: &Path) -> PathBuf {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()))
}

/// The URL a discovery record names, if the record is whole.
///
/// `pid` is provenance; `/health` is the liveness check. The field stays
/// required so a half-written record is ignored.
pub(crate) fn record_url(db_path: &str) -> Option<String> {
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
    // Ping and status are session-mode control ops (0.21), not graph ops:
    // they never appear in `is_op`, but a session owner serves them.
    if is_op(op) || is_session_op(op) {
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
#[derive(Clone)]
pub struct OkfClient {
    base: String,
    http: reqwest::Client,
    token: Option<String>,
}

impl std::fmt::Debug for OkfClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the token.
        f.debug_struct("OkfClient")
            .field("base", &self.base)
            .field("token", &self.token.as_ref().map(|_| "<set>"))
            .finish()
    }
}

impl OkfClient {
    /// A client for the owner at `url`, with [`DEFAULT_TIMEOUT`] and the
    /// token from [`TOKEN_ENV`] if set. [`Self::connect`] finds the token
    /// on its own; [`Self::with_token`] sets one.
    pub fn at(url: &str) -> Result<Self> {
        Self::with_timeout(url, DEFAULT_TIMEOUT)
    }

    /// The same client, sending `token` as `Authorization: Bearer` (OKF-7).
    pub fn with_token(mut self, token: Option<String>) -> Self {
        self.token = token;
        self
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
        Ok(Self {
            base,
            http,
            token: env_token(),
        })
    }

    /// The live owner of `db_path`, `Ok(None)` when no daemon serves it.
    ///
    /// The discovery record is trusted only when `/health` answers for the
    /// same database, which also covers a stale record whose pid was reused.
    /// An owner that speaks another op contract (or none: okfgraph 0.16 and
    /// older) is `CONTRACT_MISMATCH`, not `None`: it still holds the
    /// database, so starting a second owner would only meet its lock.
    pub async fn connect(db_path: &str, timeout: Duration) -> Result<Option<Self>> {
        let Some(url) = record_url(db_path) else {
            return Ok(None);
        };
        let Ok(client) = Self::with_timeout(&url, timeout) else {
            return Ok(None);
        };
        let client = client.with_token(token_for(db_path));
        let Ok(health) = client.health_raw().await else {
            return Ok(None);
        };
        if !serves(&health, db_path) {
            return Ok(None);
        }
        check_contract(&health)?;
        Ok(Some(client))
    }

    pub fn url(&self) -> &str {
        &self.base
    }

    /// `GET /health`, typed: owner, contract, version, features, op catalog.
    pub async fn health(&self) -> Result<Health> {
        let data = self.health_raw().await?;
        decode(data, "health")
    }

    /// `GET /health` as the server sent it.
    pub async fn health_raw(&self) -> Result<Value> {
        self.request(reqwest::Method::GET, "/health", None).await
    }

    /// `POST /ops/{op}` with typed params; the op's typed `data` or its error.
    pub async fn call<P: Op>(&self, params: &P) -> Result<P::Output> {
        let body = params_object(params)?;
        let data = self.call_raw(P::NAME, &body).await?;
        decode(data, P::NAME)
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

    /// `POST /jobs/{op}`: start `params` as a background job.
    ///
    /// Only [`JobOp`]s run as jobs. A second reembed while one runs is
    /// `REEMBED_IN_PROGRESS` (category `busy`).
    pub async fn submit_job<P: JobOp>(&self, params: &P) -> Result<JobTicket> {
        let body = params_object(params)?;
        let data = self
            .request(
                reqwest::Method::POST,
                &format!("/jobs/{}", P::NAME),
                Some(Value::Object(body)),
            )
            .await?;
        decode(data, "jobs")
    }

    /// `GET /jobs/{id}`: the job's state, progress and (once done) result.
    /// An unknown id is `BAD_VALUE` with `fields.job`.
    pub async fn job(&self, id: &JobId) -> Result<JobStatus> {
        let data = self
            .request(reqwest::Method::GET, &format!("/jobs/{id}"), None)
            .await?;
        decode(data, "jobs")
    }

    /// `POST /jobs/{id}/cancel`: ask the job to stop at its next checkpoint.
    pub async fn cancel_job(&self, id: &JobId) -> Result<JobStatus> {
        let data = self
            .request(reqwest::Method::POST, &format!("/jobs/{id}/cancel"), None)
            .await?;
        decode(data, "jobs")
    }

    /// `GET /jobs`: every job this owner knows, without results.
    ///
    /// To wait for one, poll [`Self::job`] until
    /// [`JobState::is_terminal`](crate::meta::contract::JobState::is_terminal)
    /// with the runtime's own sleep (this crate does not pick one).
    pub async fn jobs(&self) -> Result<Vec<JobStatus>> {
        let data = self.request(reqwest::Method::GET, "/jobs", None).await?;
        decode(data, "jobs")
    }

    /// `GET /jobs/{id}/events`: the job's live progress as Server-Sent
    /// Events (OKF-5). Read them with [`JobEvents::next`]; the last one is
    /// `done`, `failed` or `cancelled`. The stream has no timeout of its own.
    pub async fn job_events(&self, id: &JobId) -> Result<JobEvents> {
        let response = self
            .authorize(
                self.http
                    .get(format!("{}/jobs/{id}/events", self.base))
                    .header("Accept", "text/event-stream"),
            )
            // A long import streams for hours; the client's timeout is for
            // one answer, not for watching.
            .timeout(Duration::from_secs(60 * 60 * 24 * 30))
            .send()
            .await
            .map_err(http_error)?;
        let is_stream = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("text/event-stream"));
        if !is_stream {
            let envelope = response
                .json::<Value>()
                .await
                .map_err(|err| OkfError::internal(err.to_string(), "serde_json"))?;
            unwrap_envelope(&envelope)?;
            return Err(OkfError::internal(
                "the server answered job events without an event stream",
                "okf serve",
            ));
        }
        Ok(JobEvents {
            response,
            buffer: String::new(),
            finished: false,
        })
    }

    /// `POST /leases`: tell the owner this client needs it (OKF-6). An owner
    /// started with `--idle-exit` stays up while any lease is live. Renew
    /// before `ttl` runs out ([`Self::renew_lease`]) and release when done.
    pub async fn take_lease(&self, client: &str) -> Result<Lease> {
        let body = serde_json::json!({"client": client, "pid": std::process::id()});
        let data = self
            .request(reqwest::Method::POST, "/leases", Some(body))
            .await?;
        decode(data, "leases")
    }

    /// `POST /leases/{id}/renew`. An expired or unknown lease is
    /// `BAD_VALUE` with `fields.lease`; take a new one.
    pub async fn renew_lease(&self, lease: &Lease) -> Result<Lease> {
        let data = self
            .request(
                reqwest::Method::POST,
                &format!("/leases/{}/renew", lease.lease_id),
                None,
            )
            .await?;
        decode(data, "leases")
    }

    /// `DELETE /leases/{id}`.
    pub async fn release_lease(&self, lease: &Lease) -> Result<()> {
        self.request(
            reqwest::Method::DELETE,
            &format!("/leases/{}", lease.lease_id),
            None,
        )
        .await
        .map(|_| ())
    }

    /// `POST /admin/shutdown`: the owner cancels its running jobs, waits for
    /// them (up to a minute) and exits, removing its discovery record.
    pub async fn shutdown(&self) -> Result<Value> {
        self.request(reqwest::Method::POST, "/admin/shutdown", None)
            .await
    }

    fn authorize(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.token {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
    }

    async fn request(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<Value>,
    ) -> Result<Value> {
        let mut request = self.authorize(
            self.http
                .request(method, format!("{}{}", self.base, path))
                .header("Content-Type", "application/json"),
        );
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

/// A job's live events, from [`OkfClient::job_events`].
///
/// Pull them with [`Self::next`] (this crate has no stream runtime of its
/// own); it returns `None` after the final event or when the server closes.
pub struct JobEvents {
    response: reqwest::Response,
    buffer: String,
    finished: bool,
}

impl JobEvents {
    /// The next event: `progress` while the job runs, then one of `done`,
    /// `failed` or `cancelled`.
    pub async fn next(&mut self) -> Option<Result<JobEvent>> {
        loop {
            while let Some(frame) = take_frame(&mut self.buffer) {
                if let Some(event) = parse_frame(&frame) {
                    if event.as_ref().is_ok_and(JobEvent::is_final) {
                        self.finished = true;
                    }
                    return Some(event);
                }
            }
            if self.finished {
                return None;
            }
            match self.response.chunk().await {
                // Frames are ASCII-delimited JSON; a chunk never splits a
                // multi-byte character in practice, and a lossy one only
                // touches a message string.
                Ok(Some(bytes)) => self
                    .buffer
                    .push_str(&String::from_utf8_lossy(&bytes).replace("\r\n", "\n")),
                Ok(None) => return None,
                Err(err) => return Some(Err(http_error(err))),
            }
        }
    }
}

/// Split the first whole SSE frame (up to a blank line) off `buffer`.
fn take_frame(buffer: &mut String) -> Option<String> {
    let end = buffer.find("\n\n")?;
    let frame = buffer[..end].to_string();
    buffer.drain(..end + 2);
    Some(frame)
}

/// One SSE frame as a job event; `None` for a comment or keep-alive.
fn parse_frame(frame: &str) -> Option<Result<JobEvent>> {
    let mut event = "message".to_string();
    let mut data = Vec::new();
    for line in frame.lines() {
        if let Some(value) = line.strip_prefix("event:") {
            event = value.trim().to_string();
        } else if let Some(value) = line.strip_prefix("data:") {
            data.push(value.strip_prefix(' ').unwrap_or(value));
        }
    }
    if data.is_empty() {
        return None;
    }
    let job = serde_json::from_str::<JobStatus>(&data.join("\n"))
        .map_err(|err| OkfError::internal(err.to_string(), "serde_json").op("jobs"));
    Some(job.map(|job| JobEvent { event, job }))
}

/// The async counterpart of [`blocking::discover`]: the URL of a live owner.
///
/// Like the blocking one it does not check the op contract; use
/// [`OkfClient::connect`] to get a client that has.
pub async fn discover(db_path: &str, timeout: Duration) -> Option<String> {
    let client = OkfClient::with_timeout(&record_url(db_path)?, timeout).ok()?;
    let health = client.health_raw().await.ok()?;
    serves(&health, db_path).then_some(client.base)
}

/// Typed params as the JSON object a request body carries.
fn params_object<P: Op>(params: &P) -> Result<Map<String, Value>> {
    match serde_json::to_value(params) {
        Ok(Value::Object(map)) => Ok(map),
        Ok(other) => Err(OkfError::internal(
            format!("params for {} must be an object, got {other}", P::NAME),
            "serde_json",
        )),
        Err(err) => Err(OkfError::internal(err.to_string(), "serde_json")),
    }
}

/// Read an op's `data` into its typed output.
///
/// A failure means the server answered outside the contract this client
/// speaks (both claim the same major), so it is a bug, not a user error.
fn decode<T: serde::de::DeserializeOwned>(data: Value, op: &str) -> Result<T> {
    serde_json::from_value(data).map_err(|err| {
        OkfError::internal(
            format!("the server's answer to {op} does not match {CONTRACT}: {err}"),
            "serde_json",
        )
        .op(op)
        .remedy("report this with both okfgraph versions (okf --version and the daemon's /health)")
    })
}

/// Refuse an owner whose op contract has another major version.
fn check_contract(health: &Value) -> Result<()> {
    let contract = health.get("contract").and_then(Value::as_str);
    if contract.is_some_and(contract_compatible) {
        return Ok(());
    }
    let seen = contract.unwrap_or("no contract (okfgraph 0.16 or older)");
    Err(OkfError::new(
        "CONTRACT_MISMATCH",
        format!(
            "the okf serve that owns this database speaks {seen}; this client speaks {CONTRACT}"
        ),
    )
    .field(
        "contract",
        contract.map_or(Value::Null, |c| Value::String(c.into())),
    )
    .field("expected", Value::String(CONTRACT.into()))
    .remedy("stop that okf serve and start one from an okfgraph with the same op contract major"))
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

    /// Like [`answer_once`], and hands back the request the server got.
    fn answer_once_seeing(body: String) -> (String, std::sync::mpsc::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut buf = [0u8; 4096];
            // Read the head, then exactly Content-Length bytes of body.
            loop {
                let n = stream.read(&mut buf).unwrap();
                request.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&request).to_string();
                if let Some(end) = text.find("\r\n\r\n") {
                    let len = text
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    if request.len() >= end + 4 + len || n == 0 {
                        break;
                    }
                }
            }
            tx.send(String::from_utf8_lossy(&request).to_string())
                .unwrap();
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(reply.as_bytes()).unwrap();
        });
        (url, rx)
    }

    #[test]
    fn a_typed_call_sends_only_set_params_and_reads_typed_data() {
        use crate::meta::contract::{DeleteParams, SearchParams};
        let (url, seen) = answer_once_seeing(
            r#"{"ok": true, "op": "search", "data": [{"id": "alpha", "title": "Alpha", "relevance_score": 0.5, "hub_score": 1.0}]}"#.into(),
        );
        let client = OkfClient::at(&url).unwrap();
        let params = SearchParams {
            query: "retrieval".into(),
            limit: Some(3),
            ..Default::default()
        };
        let hits = block_on(client.call(&params)).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id.as_deref(), Some("alpha"));
        assert_eq!(hits[0].relevance_score, Some(0.5));
        assert_eq!(
            hits[0].rest["hub_score"],
            serde_json::json!(1.0),
            "untyped fields are kept"
        );
        let request = seen.recv().unwrap();
        assert!(request.starts_with("POST /ops/search "), "{request}");
        let body = &request[request.find("\r\n\r\n").unwrap() + 4..];
        let body: Value = serde_json::from_str(body).unwrap();
        assert_eq!(body, serde_json::json!({"query": "retrieval", "limit": 3}));

        // An answer outside the contract is a clear internal error.
        let url = answer_once(r#"{"ok": true, "op": "delete", "data": {"deleted": "yes"}}"#.into());
        let client = OkfClient::at(&url).unwrap();
        let err = block_on(client.call(&DeleteParams {
            concept_id: "a".into(),
            ..Default::default()
        }))
        .unwrap_err();
        assert_eq!(err.code, "INTERNAL");
        assert!(err.message.contains("okf-ops/1"), "{}", err.message);
    }

    #[test]
    fn jobs_are_submitted_to_their_op_and_read_typed() {
        use crate::meta::contract::{JobState, ReembedParams};
        let (url, seen) = answer_once_seeing(
            r#"{"ok": true, "op": "job", "data": {"job": "6749a1b20001", "status": "queued", "op": "reembed"}}"#.into(),
        );
        let client = OkfClient::at(&url).unwrap();
        let ticket = block_on(client.submit_job(&ReembedParams {
            dry_run: Some(true),
            ..Default::default()
        }))
        .unwrap();
        assert_eq!(ticket.job, JobId("6749a1b20001".into()));
        assert_eq!(ticket.status, JobState::Queued);
        let request = seen.recv().unwrap();
        assert!(request.starts_with("POST /jobs/reembed "), "{request}");
        let body = &request[request.find("\r\n\r\n").unwrap() + 4..];
        assert_eq!(
            serde_json::from_str::<Value>(body).unwrap(),
            serde_json::json!({"dry_run": true})
        );

        let (url, seen) = answer_once_seeing(
            serde_json::json!({"ok": false, "op": "job", "error": {
                "code": "BAD_VALUE", "message": "unknown job 'nope'", "fields": {"job": "nope"}
            }})
            .to_string(),
        );
        let err = block_on(OkfClient::at(&url).unwrap().job(&JobId("nope".into()))).unwrap_err();
        assert_eq!(err.code, "BAD_VALUE");
        assert_eq!(err.fields["job"], "nope");
        assert!(seen.recv().unwrap().starts_with("GET /jobs/nope "));
    }

    #[test]
    fn health_is_typed() {
        let url = answer_once(
            serde_json::json!({"ok": true, "op": "health", "data": {
                "db_path": "g.db", "pid": 7, "ops": ["search"], "contract": "okf-ops/1",
                "version": "0.17.0", "features": ["embed"],
                "op_catalog": [{"name": "search", "kind": "read", "job": false}],
                "lanes": null, "created": false
            }})
            .to_string(),
        );
        let health = block_on(OkfClient::at(&url).unwrap().health()).unwrap();
        assert_eq!(health.contract.as_deref(), Some("okf-ops/1"));
        assert_eq!(health.pid, Some(7));
        assert_eq!(health.op_catalog[0].kind, crate::meta::ops::OpKind::Read);
        assert!(health.rest.is_empty(), "{:?}", health.rest);
    }

    /// Point `db`'s discovery record at a server answering `health_data`.
    fn owner_answering(db: &str, health_data: Value) {
        let url = answer_once(serde_json::json!({"ok": true, "data": health_data}).to_string());
        std::fs::write(
            discovery_file(db),
            serde_json::json!({"url": url, "pid": 1}).to_string(),
        )
        .unwrap();
    }

    #[test]
    fn connect_checks_the_contract() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("graph.db");
        std::fs::write(&db, b"").unwrap();
        let db = db.to_str().unwrap().to_string();
        let t = Duration::from_secs(2);

        assert!(
            block_on(OkfClient::connect(&db, t)).unwrap().is_none(),
            "no record"
        );

        owner_answering(
            &db,
            serde_json::json!({"db_path": &db, "contract": CONTRACT}),
        );
        assert!(block_on(OkfClient::connect(&db, t)).unwrap().is_some());

        for contract in [Value::Null, Value::String("okf-ops/2".into())] {
            owner_answering(
                &db,
                serde_json::json!({"db_path": &db, "contract": contract}),
            );
            let err = block_on(OkfClient::connect(&db, t)).unwrap_err();
            assert_eq!(err.code, "CONTRACT_MISMATCH");
            assert_eq!(err.fields["contract"], contract);
            assert!(err.remedy.is_some());
        }
    }

    /// OKF-5: SSE frames split on blank lines; comments are skipped.
    #[test]
    fn sse_frames_become_job_events() {
        let view = serde_json::json!({
            "id": "abc", "op": "import_files", "status": "running", "kwargs": {},
            "phase": "files", "done": 16, "total": 64, "submitted": 1, "started": 1,
            "finished": null, "result": null, "error": null, "elapsed": 0.5,
            "progress": {"fraction": 0.25, "done": 16, "total": 64},
            "cancellable": true,
        });
        let mut buffer = format!(": keep-alive\n\nevent: progress\ndata: {view}\n\nevent: do");
        let comment = take_frame(&mut buffer).unwrap();
        assert!(parse_frame(&comment).is_none());
        let frame = take_frame(&mut buffer).unwrap();
        let event = parse_frame(&frame).unwrap().unwrap();
        assert_eq!(event.event, "progress");
        assert!(!event.is_final());
        assert_eq!((event.job.done, event.job.total), (16, 64));
        assert_eq!(event.job.cancellable, Some(true));
        assert_eq!(event.job.progress.as_ref().unwrap().fraction, Some(0.25));
        assert!(take_frame(&mut buffer).is_none(), "half a frame waits");
        assert_eq!(buffer, "event: do");
        let bad = parse_frame("event: done\ndata: {not json").unwrap();
        assert!(bad.is_err());
    }

    #[test]
    fn tokens_come_from_the_record_then_the_environment() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("graph.db").to_string_lossy().into_owned();
        std::fs::write(token_file(&db), "  secret-token\n").unwrap();
        assert_eq!(token_for(&db).as_deref(), Some("secret-token"));
        std::fs::write(
            discovery_file(&db),
            serde_json::json!({"url": "http://127.0.0.1:1", "auth": false}).to_string(),
        )
        .unwrap();
        assert_eq!(token_for(&db), None, "--no-auth owner");
        let client = OkfClient::at("http://127.0.0.1:1")
            .unwrap()
            .with_token(Some("hidden".into()));
        assert!(!format!("{client:?}").contains("hidden"), "Debug hides it");
    }
}
