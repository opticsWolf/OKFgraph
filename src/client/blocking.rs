//! The blocking client for an `okf serve` owner (feature `client-blocking`).
//!
//! This is the transport half of the M4 plan's `server::client`: discovery,
//! typed-envelope translation and the same `OpClient` trait the MCP proxy
//! uses. Python's public `OKFClient` stays a stdlib shim; the Rust CLI needs
//! this so a second process never opens a database already owned by a
//! server. It must not be called inside a tokio runtime; use
//! [`super::OkfClient`] there.

use super::{check_op, env_token, record_url, serves, token_for, unwrap_envelope, DEFAULT_TIMEOUT};
use crate::error::{OkfError, Result};
use crate::meta::ops::OpClient;
use serde_json::{Map, Value};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

pub use super::{discovery_file, token_file};

/// A client for the live owner of `db_path`, with its token, or `None`.
pub fn connect(
    db_path: &str,
    discover_timeout: Duration,
    timeout: Duration,
) -> Option<OpHttpClient> {
    let url = discover(db_path, discover_timeout)?;
    let client = OpHttpClient::with_timeout(&url, timeout).ok()?;
    Some(client.with_token(token_for(db_path)))
}

/// URL of a live `okf serve` owning `db_path`, or `None` for a stale file.
///
/// A discovery record is only trusted when its `/health` answers for the
/// same database. This also handles a stale pid whose process id was reused:
/// either the old URL is dead, or it names a different graph.
pub fn discover(db_path: &str, timeout: Duration) -> Option<String> {
    let url = record_url(db_path)?;
    let client = OpHttpClient::with_timeout(&url, timeout).ok()?;
    let health = client.health().ok()?;
    serves(&health, db_path).then_some(url)
}

/// HTTP/Unix client that returns an op's `data` or a typed `OKFError`.
pub struct OpHttpClient {
    base: String,
    #[allow(dead_code)] // read by the POSIX Unix-socket branch
    timeout: Duration,
    http: Option<reqwest::blocking::Client>,
    #[cfg(unix)]
    socket: Option<PathBuf>,
    token: Option<String>,
}

impl OpHttpClient {
    /// A client for `url`, with the token from `OKFGRAPH_TOKEN` if set.
    pub fn new(url: &str) -> Result<Self> {
        Self::with_timeout(url, DEFAULT_TIMEOUT)
    }

    /// The same client, sending `token` as `Authorization: Bearer` (OKF-7).
    pub fn with_token(mut self, token: Option<String>) -> Self {
        self.token = token;
        self
    }

    /// `POST /leases` and a thread that renews it until the guard drops
    /// (then it is released). An owner without leases (0.17) is an error.
    pub fn lease(self: &Arc<Self>, client: &str) -> Result<LeaseGuard> {
        let body = serde_json::json!({"client": client, "pid": std::process::id()});
        let data = self.request("POST", "/leases", Some(body))?;
        let id = data
            .get("lease_id")
            .and_then(Value::as_str)
            .ok_or_else(|| OkfError::internal("lease answer without lease_id", "okf serve"))?
            .to_string();
        let ttl = data.get("ttl").and_then(Value::as_f64).unwrap_or(60.0);
        let every = Duration::from_secs_f64((ttl / 3.0).max(1.0));
        let (stop, stopped) = std::sync::mpsc::channel::<()>();
        let owner = Arc::clone(self);
        let renew_id = id.clone();
        let thread = std::thread::spawn(move || {
            // Ends on drop (Disconnected) or on an explicit stop.
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = stopped.recv_timeout(every)
            {
                let _ = owner.request("POST", &format!("/leases/{renew_id}/renew"), None);
            }
            let _ = owner.request("DELETE", &format!("/leases/{renew_id}"), None);
        });
        Ok(LeaseGuard {
            id,
            stop: Some(stop),
            thread: Some(thread),
        })
    }

    pub fn with_timeout(url: &str, timeout: Duration) -> Result<Self> {
        let base = url.trim_end_matches('/').to_string();
        if let Some(path) = base.strip_prefix("unix://") {
            let socket_path = PathBuf::from(path);
            #[cfg(unix)]
            {
                if socket_path.as_os_str().is_empty() {
                    return Err(OkfError::new(
                        "CONFIG_INVALID",
                        "unix:// client URL needs a socket path",
                    ));
                }
                return Ok(Self {
                    base,
                    timeout,
                    http: None,
                    socket: Some(socket_path),
                    token: env_token(),
                });
            }
            #[cfg(not(unix))]
            {
                let _ = socket_path;
                return Err(OkfError::new(
                    "CONFIG_INVALID",
                    format!("unix sockets are unavailable on this platform: {url}"),
                ));
            }
        }
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!("--connect must be an http:// or unix:// URL, got {url:?}"),
            ));
        }
        let http = reqwest::blocking::Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|err| OkfError::internal(err.to_string(), "reqwest"))?;
        Ok(Self {
            base,
            timeout,
            http: Some(http),
            #[cfg(unix)]
            socket: None,
            token: env_token(),
        })
    }

    pub fn health(&self) -> Result<Value> {
        self.request("GET", "/health", None)
    }

    pub fn request(&self, method: &str, path: &str, body: Option<Value>) -> Result<Value> {
        let envelope = if let Some(client) = &self.http {
            let mut request = client
                .request(
                    method.parse().unwrap_or(reqwest::Method::GET),
                    format!("{}{}", self.base, path),
                )
                .header("Content-Type", "application/json");
            if let Some(token) = &self.token {
                request = request.bearer_auth(token);
            }
            if let Some(body) = &body {
                request = request.json(body);
            }
            let response = request
                .send()
                .map_err(|err| OkfError::internal(err.to_string(), "reqwest"))?;
            response
                .json::<Value>()
                .map_err(|err| OkfError::internal(err.to_string(), "serde_json"))?
        } else {
            #[cfg(unix)]
            {
                self.unix_request(method, path, body)?
            }
            #[cfg(not(unix))]
            {
                return Err(OkfError::new(
                    "CONFIG_INVALID",
                    "unix sockets are unavailable",
                ));
            }
        };
        unwrap_envelope(&envelope)
    }

    #[cfg(unix)]
    fn unix_request(&self, method: &str, path: &str, body: Option<Value>) -> Result<Value> {
        use std::io::{Read, Write};

        let socket = self
            .socket
            .as_ref()
            .ok_or_else(|| OkfError::internal("missing unix socket path", "server::client"))?;
        let mut stream = std::os::unix::net::UnixStream::connect(socket)
            .map_err(|err| OkfError::internal(err.to_string(), "std::io::Error"))?;
        stream.set_read_timeout(Some(self.timeout)).ok();
        stream.set_write_timeout(Some(self.timeout)).ok();
        let payload = body.map_or_else(String::new, |value| value.to_string());
        let auth = self
            .token
            .as_ref()
            .map(|token| format!("Authorization: Bearer {token}\r\n"))
            .unwrap_or_default();
        let request = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        stream
            .write_all(request.as_bytes())
            .map_err(|err| OkfError::internal(err.to_string(), "std::io::Error"))?;
        let mut raw = Vec::new();
        stream
            .read_to_end(&mut raw)
            .map_err(|err| OkfError::internal(err.to_string(), "std::io::Error"))?;
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .ok_or_else(|| {
                OkfError::internal("server answered without HTTP headers", "okf serve")
            })?;
        let body_start = split + 4;
        serde_json::from_slice(&raw[body_start..])
            .map_err(|err| OkfError::internal(err.to_string(), "serde_json"))
    }
}

/// A live lease from [`OpHttpClient::lease`]; dropping it releases it.
pub struct LeaseGuard {
    id: String,
    stop: Option<std::sync::mpsc::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl LeaseGuard {
    pub fn id(&self) -> &str {
        &self.id
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        drop(self.stop.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl OpClient for Arc<OpHttpClient> {
    fn call(&self, op: &str, params: &Map<String, Value>) -> Result<Value> {
        self.as_ref().call(op, params)
    }
}

impl OpClient for OpHttpClient {
    fn call(&self, op: &str, params: &Map<String, Value>) -> Result<Value> {
        check_op(op)?;
        self.request(
            "POST",
            &format!("/ops/{op}"),
            Some(Value::Object(params.clone())),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_urls_are_validated() {
        assert!(OpHttpClient::new("http://127.0.0.1:8765").is_ok());
        assert!(OpHttpClient::new("unix:///tmp/okf.sock").is_ok() || cfg!(not(unix)));
        assert!(OpHttpClient::new("nonsense").is_err());
    }

    #[test]
    fn stale_discovery_is_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("missing.db");
        let record = discovery_file(db.to_str().unwrap());
        std::fs::write(
            &record,
            r#"{"url":"http://127.0.0.1:1","pid":999999999,"db_path":"x"}"#,
        )
        .unwrap();
        assert!(discover(db.to_str().unwrap(), Duration::from_millis(50)).is_none());
    }
}
