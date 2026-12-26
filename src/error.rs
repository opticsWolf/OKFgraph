//! Public error type. Codes mirror the closed set in `okfgraph/errors.py`.
//!
//! The class split from Python (`UsageError`/`StateError`/`OutcomeError`) is
//! represented by [`ErrorKind`]; adapters use it for exit codes and Python
//! exception classes.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ErrorKind {
    Usage,
    State,
    Outcome,
}

pub const USAGE_CODES: &[&str] = &[
    "BAD_VALUE",
    "MISSING_PARAM",
    "FILE_NOT_FOUND",
    "CONFIG_INVALID",
];

pub const OUTCOME_CODES: &[&str] = &["DOCTOR_FINDINGS", "LINT_ERRORS", "DIFF_DIFFERENT"];

pub const STATE_CODES: &[&str] = &[
    "UNKNOWN_CONCEPT",
    "UNKNOWN_ASSET",
    "NOT_RECOVERABLE",
    "DETACHED",
    "DETACH_REFUSED",
    "PURGE_REFUSED_ABSENT_ROOT",
    "SEARCH_UNAVAILABLE",
    "WRITE_LOCK_TIMEOUT",
    "DB_LOCKED",
    "DIM_MISMATCH",
    "MODEL_PIN_MISMATCH",
    "PRECISION_PIN_MISMATCH",
    "SPACE_PIN_MISMATCH",
    "IMAGE_PIN_MISMATCH",
    "VISION_INCOMPATIBLE",
    "EXTERNAL_UNAVAILABLE",
    "CONVERSION_FAILED",
    "NO_ORT_RUNTIME",
    "EMBROIDER_TOO_OLD",
    "REEMBED_IN_PROGRESS",
    // 0.17: an op this build was compiled without (`producer-sqlite`, ...).
    // The remedy names the feature to build with.
    "FEATURE_DISABLED",
    // 0.17: the owner of a database speaks another op contract major.
    "CONTRACT_MISMATCH",
    // 0.18: a write while a write job runs (OKF-5); `fields.job` names it.
    "JOB_IN_PROGRESS",
    // 0.18: `okf serve` wants its bearer token (OKF-7), HTTP 401.
    "AUTH_REQUIRED",
    // 0.18: a request whose `Host` is not loopback (OKF-7), HTTP 421.
    "HOST_REFUSED",
    // 0.20: session ops (schema v12). A transcript or plan write whose
    // `expected_seq` / `expected_revision` is stale; `fields.current` has
    // the value to re-read against.
    "REVISION_CONFLICT",
    "UNKNOWN_CONVERSATION",
    "UNKNOWN_ENTRY",
    "UNKNOWN_BLOB",
    "UNKNOWN_RUN",
    "INTERNAL",
];

/// The error for an op whose code this build left out.
pub fn feature_disabled(feature: &str, op: &str) -> OkfError {
    OkfError::new(
        "FEATURE_DISABLED",
        format!("'{op}' needs the '{feature}' feature, which this build of okfgraph does not have"),
    )
    .op(op)
    .field("feature", Value::String(feature.into()))
    .remedy(format!(
        "use an okf built with the default features, or build it with --features {feature}"
    ))
}

/// What a failure means for a caller that acts on it (op contract `okf-ops/1`).
///
/// [`ErrorKind`] is the Python class split (exit codes); this is the finer,
/// closed set a client like Silk branches on. It is a function of the code,
/// so the wire envelope stays Python 0.15's `{code, message, fields, remedy}`
/// and every client derives the category from the same table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCategory {
    /// The concept, asset or file does not exist.
    NotFound,
    /// The request itself is wrong: a bad or missing param, a bad config.
    InvalidParams,
    /// The graph is pinned to another model, precision, width or space.
    SpaceMismatch,
    /// Another process holds the database or its write lock.
    Locked,
    /// A re-embed or another long write is already running.
    Busy,
    /// This build was compiled without what the op needs.
    FeatureDisabled,
    /// A runtime, lane or daemon the op needs is missing or incompatible.
    Unavailable,
    /// The op is refused in the graph's current state (detached, purge guard).
    Refused,
    /// The caller cancelled the op or its job.
    Cancelled,
    /// A source could not be read or converted.
    Io,
    /// The op ran and reports findings (doctor, lint, diff).
    Outcome,
    /// A bug or an unexpected failure.
    Internal,
}

/// The category of a known code, `None` for a code outside the closed set.
pub fn category_of(code: &str) -> Option<ErrorCategory> {
    use ErrorCategory::*;
    Some(match code {
        "UNKNOWN_CONCEPT"
        | "UNKNOWN_ASSET"
        | "FILE_NOT_FOUND"
        | "NOT_RECOVERABLE"
        | "UNKNOWN_CONVERSATION"
        | "UNKNOWN_ENTRY"
        | "UNKNOWN_BLOB"
        | "UNKNOWN_RUN" => NotFound,
        "BAD_VALUE" | "MISSING_PARAM" | "CONFIG_INVALID" => InvalidParams,
        "DIM_MISMATCH"
        | "MODEL_PIN_MISMATCH"
        | "PRECISION_PIN_MISMATCH"
        | "SPACE_PIN_MISMATCH"
        | "IMAGE_PIN_MISMATCH"
        | "VISION_INCOMPATIBLE" => SpaceMismatch,
        "WRITE_LOCK_TIMEOUT" | "DB_LOCKED" => Locked,
        "REEMBED_IN_PROGRESS" | "JOB_IN_PROGRESS" => Busy,
        "FEATURE_DISABLED" => FeatureDisabled,
        "SEARCH_UNAVAILABLE"
        | "EXTERNAL_UNAVAILABLE"
        | "NO_ORT_RUNTIME"
        | "EMBROIDER_TOO_OLD"
        | "CONTRACT_MISMATCH" => Unavailable,
        "DETACHED"
        | "DETACH_REFUSED"
        | "PURGE_REFUSED_ABSENT_ROOT"
        | "AUTH_REQUIRED"
        | "HOST_REFUSED"
        | "REVISION_CONFLICT" => Refused,
        "CONVERSION_FAILED" => Io,
        "DOCTOR_FINDINGS" | "LINT_ERRORS" | "DIFF_DIFFERENT" => Outcome,
        "INTERNAL" => Internal,
        _ => return None,
    })
}

pub fn error_kind(code: &str) -> Option<ErrorKind> {
    if USAGE_CODES.contains(&code) {
        Some(ErrorKind::Usage)
    } else if OUTCOME_CODES.contains(&code) {
        Some(ErrorKind::Outcome)
    } else if STATE_CODES.contains(&code) {
        Some(ErrorKind::State)
    } else {
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[error("{message}")]
pub struct OkfError {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub op: Option<String>,
    #[serde(default)]
    pub fields: BTreeMap<String, Value>,
    #[serde(default)]
    pub remedy: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl OkfError {
    /// Build an error.
    ///
    /// Codes are a closed set shared with Python. An unknown code is a bug in
    /// the caller, but it must not abort the process: normalize it to
    /// `INTERNAL` and preserve the requested code in `fields` so tests and
    /// diagnostics can still find it.
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        let requested = code.into();
        let mut fields = BTreeMap::new();
        let code = if error_kind(&requested).is_some() {
            requested
        } else {
            fields.insert(
                "type".into(),
                Value::String("unknown OKF error code".into()),
            );
            fields.insert("requested_code".into(), Value::String(requested));
            "INTERNAL".to_string()
        };
        Self {
            code,
            message: message.into(),
            op: None,
            fields,
            remedy: None,
            data: None,
        }
    }

    pub fn usage(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(code, message)
    }

    pub fn state(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(code, message)
    }

    pub fn outcome(code: impl Into<String>, message: impl Into<String>, data: Value) -> Self {
        let mut err = Self::new(code, message);
        err.data = Some(data);
        err
    }

    /// Rebuild a typed error from the `error` object of a remote envelope.
    ///
    /// Used by `okf-mcp --connect`: the serving process may be a different
    /// build, so an unknown code is normalized just like a local one.
    pub fn from_error_value(value: &Value) -> Self {
        let code = value
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or("INTERNAL");
        let message = value
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("server error");
        let mut err = Self::new(code, message);
        if let Some(fields) = value.get("fields").and_then(Value::as_object) {
            for (key, field) in fields {
                err.fields.insert(key.clone(), field.clone());
            }
        }
        err.remedy = value
            .get("remedy")
            .and_then(Value::as_str)
            .map(str::to_string);
        err
    }

    pub fn internal(message: impl Into<String>, type_name: &str) -> Self {
        let mut err = Self::new("INTERNAL", message);
        err.fields
            .insert("type".into(), Value::String(type_name.into()));
        err
    }

    pub fn op(mut self, op: impl Into<String>) -> Self {
        self.op = Some(op.into());
        self
    }

    pub fn remedy(mut self, remedy: impl Into<String>) -> Self {
        self.remedy = Some(remedy.into());
        self
    }

    pub fn field(mut self, key: impl Into<String>, value: Value) -> Self {
        self.fields.insert(key.into(), value);
        self
    }

    pub fn kind(&self) -> ErrorKind {
        // `new` normalizes unknown codes, but deserialized/legacy payloads can
        // still carry one. Treat those as state errors rather than panicking.
        error_kind(&self.code).unwrap_or(ErrorKind::State)
    }

    /// What this failure means for the caller ([`ErrorCategory`]).
    pub fn category(&self) -> ErrorCategory {
        category_of(&self.code).unwrap_or(ErrorCategory::Internal)
    }

    pub fn exit_code(&self) -> i32 {
        match self.kind() {
            ErrorKind::Usage => 2,
            ErrorKind::State | ErrorKind::Outcome => 1,
        }
    }

    /// Adapter-facing one-liner: `CODE: message (remedy)`.
    pub fn titles(&self) -> String {
        match &self.remedy {
            Some(remedy) => format!("{}: {} ({})", self.code, self.message, remedy),
            None => format!("{}: {}", self.code, self.message),
        }
    }

    /// Machine-facing body for the `error` field of an envelope.
    pub fn envelope_body(&self) -> Value {
        let fields = if self.fields.is_empty() {
            Value::Null
        } else {
            serde_json::to_value(&self.fields).unwrap_or(Value::Null)
        };
        serde_json::json!({
            "code": self.code,
            "message": self.message,
            "fields": fields,
            "remedy": self.remedy,
        })
    }
}

pub type Result<T> = std::result::Result<T, OkfError>;

/// Uniform result transport: `{ok, op, data, warnings, error}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Envelope {
    pub ok: bool,
    pub op: String,
    pub data: Value,
    pub warnings: Vec<String>,
    pub error: Option<Value>,
}

impl Envelope {
    pub fn success(op: impl Into<String>, data: Value) -> Self {
        let warnings = collect_data_warnings(&data);
        Self {
            ok: true,
            op: op.into(),
            data,
            warnings,
            error: None,
        }
    }

    pub fn with_warnings(mut self, warnings: Vec<String>) -> Self {
        self.warnings = warnings;
        self
    }

    pub fn failure(op: impl Into<String>, error: &OkfError) -> Self {
        Self {
            ok: false,
            op: op.into(),
            data: error.data.clone().unwrap_or(Value::Null),
            warnings: Vec::new(),
            error: Some(error.envelope_body()),
        }
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| OkfError::internal(e.to_string(), "serde_json"))
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| OkfError::internal(e.to_string(), "serde_json"))
    }
}

/// Extract human-readable string warnings carried by an op's result `data` so
/// every envelope surface (`okf --json`, `okf serve`, `okf-mcp`, and clients
/// proxying through `OpHttpClient`) surfaces them in `Envelope.warnings`.
///
/// Structured object arrays (such as `lint`'s `data.warnings` findings) are
/// ignored because their elements are not strings.
fn collect_data_warnings(data: &Value) -> Vec<String> {
    let mut out = Vec::new();
    match data {
        Value::Object(map) => {
            if let Some(Value::Array(items)) = map.get("warnings") {
                for item in items {
                    if let Some(text) = item.as_str() {
                        out.push(text.to_string());
                    }
                }
            } else if let Some(Value::Array(files)) = map.get("files") {
                for entry in files {
                    let prefix = entry.get("pdf_path").and_then(Value::as_str);
                    if let Some(Value::Array(items)) =
                        entry.get("result").and_then(|r| r.get("warnings"))
                    {
                        for item in items {
                            if let Some(text) = item.as_str() {
                                if let Some(path) = prefix {
                                    out.push(format!("{path}: {text}"));
                                } else {
                                    out.push(text.to_string());
                                }
                            }
                        }
                    }
                }
            }
        }
        Value::Array(items) => {
            for entry in items {
                if let Some(Value::Array(warnings)) = entry.get("warnings") {
                    for item in warnings {
                        if let Some(text) = item.as_str() {
                            out.push(text.to_string());
                        }
                    }
                }
            }
        }
        _ => {}
    }
    out
}

impl From<std::io::Error> for OkfError {
    fn from(err: std::io::Error) -> Self {
        OkfError::internal(err.to_string(), "std::io::Error")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_code_set() {
        assert_eq!(error_kind("BAD_VALUE"), Some(ErrorKind::Usage));
        assert_eq!(error_kind("UNKNOWN_CONCEPT"), Some(ErrorKind::State));
        assert_eq!(error_kind("DOCTOR_FINDINGS"), Some(ErrorKind::Outcome));
        assert_eq!(error_kind("NOPE"), None);
    }

    #[test]
    fn unknown_code_normalizes_to_internal() {
        let err = OkfError::new("IO_ERROR", "disk full");
        assert_eq!(err.code, "INTERNAL");
        assert_eq!(err.message, "disk full");
        assert_eq!(err.kind(), ErrorKind::State);
        assert_eq!(
            err.fields.get("requested_code"),
            Some(&Value::String("IO_ERROR".into()))
        );
        assert_eq!(err.exit_code(), 1);
    }

    #[test]
    fn deserialized_unknown_code_does_not_panic() {
        let err: OkfError = serde_json::from_value(serde_json::json!({
            "code": "NOT_A_CODE",
            "message": "legacy"
        }))
        .expect("deserialize");
        assert_eq!(err.kind(), ErrorKind::State);
        assert_eq!(err.exit_code(), 1);
    }

    #[test]
    fn envelope_field_order() {
        let json = Envelope::success("read", serde_json::json!({"id": "alpha"}))
            .to_json()
            .expect("json");
        assert_eq!(
            json,
            r#"{"ok":true,"op":"read","data":{"id":"alpha"},"warnings":[],"error":null}"#
        );
    }

    #[test]
    fn envelope_collects_string_warnings_from_op_data() {
        let single = Envelope::success(
            "ingest",
            serde_json::json!({"concept_id": "note", "warnings": ["skipped image 'x.png'"]}),
        );
        assert_eq!(single.warnings, vec!["skipped image 'x.png'"]);

        // Structured lint warnings (objects) stay in data only.
        let lint = Envelope::success(
            "lint",
            serde_json::json!({"warnings": [{"file": "a.md", "rule": "missing_title", "message": "no title"}]}),
        );
        assert!(lint.warnings.is_empty());

        // Single-file CLI import wraps the object in a one-element array.
        let import_one = Envelope::success(
            "import_file",
            serde_json::json!([{"concept_id": "note", "images": 0, "warnings": ["skipped 'a.png'"]}]),
        );
        assert_eq!(import_one.warnings, vec!["skipped 'a.png'"]);

        // Multi-PDF CLI ingest nests per-file results under `files`.
        let batch = Envelope::success(
            "ingest",
            serde_json::json!({"files": [
                {"pdf_path": "a.pdf", "ok": true, "result": {"warnings": ["model_fallback on page 1"]}},
                {"pdf_path": "b.pdf", "ok": true, "result": {}}
            ]}),
        );
        assert_eq!(batch.warnings, vec!["a.pdf: model_fallback on page 1"]);
    }

    #[test]
    fn every_code_has_a_category() {
        for code in USAGE_CODES.iter().chain(STATE_CODES).chain(OUTCOME_CODES) {
            assert!(category_of(code).is_some(), "{code} needs a category");
        }
        assert_eq!(category_of("NOT_A_CODE"), None);
        let err: OkfError =
            serde_json::from_value(serde_json::json!({"code": "NOT_A_CODE", "message": "x"}))
                .unwrap();
        assert_eq!(err.category(), ErrorCategory::Internal);
        assert_eq!(
            OkfError::new("DB_LOCKED", "held").category(),
            ErrorCategory::Locked
        );
        assert_eq!(
            serde_json::to_value(ErrorCategory::InvalidParams).unwrap(),
            Value::String("invalid_params".into())
        );
    }
}
