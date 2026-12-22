//! Per-graph selection of the HTTP embedding backend (`http-embed`, M4b/D12).
//!
//! A hosting process such as Brocart opens each graph with its own
//! [`Settings`]; this module is the typed way to point one graph at an
//! explicit `embroider` host without leaking the flat setting names into the
//! caller. The wire client itself is the `external` lane ([`super::external`]):
//! text embeddings, image embeddings and rerank all go over HTTP, so this
//! build links no ONNX Runtime (`ort`) when `embed` is off.
//!
//! The bearer token is supplied explicitly by the hosting process through an
//! environment variable named here; the secret value never enters settings,
//! logs or error envelopes (the same contract as `api_key_env`).

use crate::error::{OkfError, Result};
use crate::settings::Settings;
use serde_json::{Map, Value as Json};
use std::time::Duration;

/// One HTTP endpoint and the environment variable that carries its bearer
/// token, if any.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpEndpoint {
    url: String,
    token_env: Option<String>,
}

impl HttpEndpoint {
    /// An endpoint base URL; with or without `/v1` or a route suffix, exactly
    /// as the `external` lane normalizes `endpoint_url`.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            token_env: None,
        }
    }

    /// Name the environment variable the hosting process sets to the bearer
    /// token. An empty name means no token.
    pub fn token_env(mut self, name: impl Into<String>) -> Self {
        let name = name.into();
        self.token_env = (!name.is_empty()).then_some(name);
        self
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn token_env_name(&self) -> Option<&str> {
        self.token_env.as_deref()
    }
}

/// The text, image and rerank endpoints one graph uses over HTTP.
///
/// `text` is required (it carries the graph's embedding space); `image` and
/// `rerank` are optional and marked disabled (`"none"`) when omitted. The text
/// lane asks the host for its identity at open (`GET /v1/models`), which is
/// what the graph's space pin is checked against; the image and rerank lanes
/// are resolved lazily on first use and report per-call lane errors.
///
/// Every lane uses a blocking `reqwest::blocking::Client`: a Tokio runtime
/// must dispatch router calls on `tokio::task::spawn_blocking` (as
/// `okfgraph`'s own server does) so dropping the client never panics inside
/// the async runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpBackend {
    text: HttpEndpoint,
    image: Option<HttpEndpoint>,
    rerank: Option<HttpEndpoint>,
    timeout: Option<Duration>,
    concurrency: Option<usize>,
}

impl HttpBackend {
    pub fn new(text: HttpEndpoint) -> Self {
        Self {
            text,
            image: None,
            rerank: None,
            timeout: None,
            concurrency: None,
        }
    }

    /// Use an `embroider` vision host for image embeddings.
    pub fn with_image(mut self, endpoint: HttpEndpoint) -> Self {
        self.image = Some(endpoint);
        self
    }

    /// Use an `embroider` rerank host for cross-encoder scoring.
    pub fn with_rerank(mut self, endpoint: HttpEndpoint) -> Self {
        self.rerank = Some(endpoint);
        self
    }

    /// Set the HTTP request timeout for all external lanes (`1..=3_600_000` ms;
    /// default 120 s). Nonzero sub-millisecond durations round up to `1 ms`.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Set the bounded batch concurrency for external text and image lanes
    /// (1..=16; default 4).
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = Some(concurrency);
        self
    }

    /// Select this backend on one graph's [`Settings`].
    ///
    /// The returned settings pass the same validation as a settings file, so
    /// a missing/invalid URL is refused with `CONFIG_INVALID` before any graph
    /// is opened. Applying the result to another graph selects this endpoint
    /// for that graph only.
    pub fn apply(&self, settings: &Settings) -> Result<Settings> {
        let mut map: Map<String, Json> =
            settings.to_value().as_object().cloned().ok_or_else(|| {
                OkfError::internal("settings did not serialize to an object", "settings")
            })?;
        map.insert("backend".into(), Json::String("external".into()));
        map.insert("endpoint_url".into(), Json::String(self.text.url.clone()));
        map.insert(
            "api_key_env".into(),
            Json::String(self.text.token_env.clone().unwrap_or_default()),
        );
        map.insert("embed_identity".into(), Json::String("auto".into()));
        map.insert("embed_family".into(), Json::String(String::new()));
        map.insert("embed_prefixes".into(), Json::String("none".into()));
        match &self.image {
            Some(endpoint) => {
                map.insert("image_backend".into(), Json::String("external".into()));
                map.insert(
                    "image_endpoint_url".into(),
                    Json::String(endpoint.url.clone()),
                );
                map.insert(
                    "image_api_key_env".into(),
                    Json::String(endpoint.token_env.clone().unwrap_or_default()),
                );
            }
            None => {
                map.insert("image_backend".into(), Json::String("none".into()));
                map.insert("image_endpoint_url".into(), Json::String(String::new()));
                map.insert("image_api_key_env".into(), Json::String(String::new()));
            }
        }
        map.insert("image_precision".into(), Json::String("auto".into()));
        match &self.rerank {
            Some(endpoint) => {
                map.insert("rerank_backend".into(), Json::String("external".into()));
                map.insert(
                    "rerank_endpoint_url".into(),
                    Json::String(endpoint.url.clone()),
                );
                map.insert(
                    "rerank_api_key_env".into(),
                    Json::String(endpoint.token_env.clone().unwrap_or_default()),
                );
                map.insert("rerank_identity".into(), Json::String("auto".into()));
                map.insert("rerank_family".into(), Json::String(String::new()));
                map.insert(
                    "rerank_count".into(),
                    Json::String("server-tokenize".into()),
                );
            }
            None => {
                map.insert("rerank_backend".into(), Json::String("none".into()));
                map.insert("rerank_endpoint_url".into(), Json::String(String::new()));
                map.insert("rerank_api_key_env".into(), Json::String(String::new()));
                map.insert("rerank_identity".into(), Json::String("auto".into()));
                map.insert("rerank_family".into(), Json::String(String::new()));
                map.insert("rerank_count".into(), Json::String("heuristic".into()));
            }
        }
        if let Some(timeout) = self.timeout {
            if timeout.is_zero() {
                return Err(OkfError::new(
                    "CONFIG_INVALID",
                    "HTTP embedding backend timeout must be greater than zero",
                ));
            }
            let ms = i64::try_from(timeout.as_millis().max(1)).map_err(|_| {
                OkfError::new(
                    "CONFIG_INVALID",
                    "HTTP embedding backend timeout is too large",
                )
            })?;
            map.insert("http_timeout_ms".into(), Json::from(ms));
        }
        if let Some(concurrency) = self.concurrency {
            let value = i64::try_from(concurrency).map_err(|_| {
                OkfError::new(
                    "CONFIG_INVALID",
                    "HTTP embedding backend concurrency must be between 1 and 16",
                )
            })?;
            map.insert("http_concurrency".into(), Json::from(value));
        }
        let next = Settings::from_map(&map)?;
        let (errors, _) = next.checks();
        if !errors.is_empty() {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!(
                    "HTTP embedding backend settings invalid:\n  - {}",
                    errors.join("\n  - ")
                ),
            ));
        }
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_selects_http_lanes_per_graph() {
        let base = Settings::default();
        let backend = HttpBackend::new(
            HttpEndpoint::new("http://127.0.0.1:8931").token_env("EMBROIDER_TOKEN"),
        )
        .with_image(HttpEndpoint::new("http://127.0.0.1:8932").token_env("EMBROIDER_IMAGE_TOKEN"))
        .with_rerank(
            HttpEndpoint::new("http://127.0.0.1:8933").token_env("EMBROIDER_RERANK_TOKEN"),
        );
        let configured = backend.apply(&base).expect("valid http backend");
        assert_eq!(configured.backend, "external");
        assert_eq!(configured.endpoint_url, "http://127.0.0.1:8931");
        assert_eq!(configured.api_key_env, "EMBROIDER_TOKEN");
        assert_eq!(configured.embed_identity, "auto");
        assert!(configured.embed_family.is_empty());
        assert_eq!(configured.embed_prefixes, "none");
        assert_eq!(configured.image_backend, "external");
        assert_eq!(configured.image_endpoint_url, "http://127.0.0.1:8932");
        assert_eq!(configured.image_api_key_env, "EMBROIDER_IMAGE_TOKEN");
        assert_eq!(configured.rerank_backend, "external");
        assert_eq!(configured.rerank_endpoint_url, "http://127.0.0.1:8933");
        assert_eq!(configured.rerank_api_key_env, "EMBROIDER_RERANK_TOKEN");
        assert_eq!(configured.rerank_count, "server-tokenize");

        // The base settings object is not mutated: another graph keeps the
        // in-process default.
        assert_eq!(base.backend, "embroider");
        assert!(base.endpoint_url.is_empty());

        // Text-only selection disables the omitted lanes explicitly and clears
        // any external endpoint or token env left from earlier settings.
        let text_only = HttpBackend::new(HttpEndpoint::new("http://127.0.0.1:8931"))
            .apply(&configured)
            .expect("text only");
        assert_eq!(text_only.image_backend, "none");
        assert!(text_only.image_endpoint_url.is_empty());
        assert!(text_only.image_api_key_env.is_empty());
        assert_eq!(text_only.rerank_backend, "none");
        assert!(text_only.rerank_endpoint_url.is_empty());
        assert!(text_only.rerank_api_key_env.is_empty());
    }

    #[test]
    fn apply_refuses_an_invalid_endpoint() {
        let err = HttpBackend::new(HttpEndpoint::new("not-a-url"))
            .apply(&Settings::default())
            .expect_err("invalid endpoint must refuse");
        assert_eq!(err.code, "CONFIG_INVALID");
        assert!(err.message.contains("endpoint_url"), "{}", err.message);
    }

    #[test]
    fn apply_sets_timeout_and_concurrency_and_validates_bounds() {
        let configured = HttpBackend::new(HttpEndpoint::new("http://127.0.0.1:8931"))
            .with_timeout(Duration::from_millis(750))
            .with_concurrency(6)
            .apply(&Settings::default())
            .expect("valid knobs");
        assert_eq!(configured.http_timeout_ms, Some(750));
        assert_eq!(configured.http_concurrency, Some(6));

        // Omitting the knobs keeps existing defaults (or base settings).
        let defaults = HttpBackend::new(HttpEndpoint::new("http://127.0.0.1:8931"))
            .apply(&Settings::default())
            .expect("defaults");
        assert_eq!(defaults.http_timeout_ms, None);
        assert_eq!(defaults.http_concurrency, None);

        let err = HttpBackend::new(HttpEndpoint::new("http://127.0.0.1:8931"))
            .with_timeout(Duration::ZERO)
            .apply(&Settings::default())
            .expect_err("zero timeout must refuse");
        assert_eq!(err.code, "CONFIG_INVALID");

        let err = HttpBackend::new(HttpEndpoint::new("http://127.0.0.1:8931"))
            .with_concurrency(0)
            .apply(&Settings::default())
            .expect_err("zero concurrency must refuse");
        assert_eq!(err.code, "CONFIG_INVALID");
        assert!(err.message.contains("http_concurrency"), "{}", err.message);

        let err = HttpBackend::new(HttpEndpoint::new("http://127.0.0.1:8931"))
            .with_concurrency(17)
            .apply(&Settings::default())
            .expect_err("excess concurrency must refuse");
        assert_eq!(err.code, "CONFIG_INVALID");
        assert!(err.message.contains("http_concurrency"), "{}", err.message);
    }
}
