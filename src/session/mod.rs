//! Session data (schema v12, okfgraph 0.20): an agent session's transcript,
//! plan and run history in the same database as its knowledge graph.
//!
//! The semantics mirror Silk's file ledgers, so Silk can call these ops
//! instead of keeping its own files:
//!
//! - **Transcript** ([`transcript`]): an append-only entry tree per
//!   conversation with a versioned head, compactions, rewinds, forks and
//!   redaction. Large message content goes to a [`blob`].
//! - **Plan** ([`plan`]): one goal and its tasks per `plan_id`. Every
//!   mutation bumps the revision and writes a revision entry; a stale
//!   `expected_revision` or a claim held by someone else comes back as data
//!   (`{"status": "conflict", ...}`), not as an error.
//! - **History** ([`history`]): runs, their turns and compactions, recall
//!   over both, and `history_reap` for runs whose owner died.
//!
//! Time: every `*_us`, `valid_from` and `valid_to` column is microseconds
//! since the epoch; the current version of a versioned row has
//! `valid_to = i64::MAX`. `as_of` takes microseconds or RFC 3339 text. An
//! absent id or text is `""`, never null.

mod blob;
mod export;
mod history;
mod plan;
mod transcript;

pub use blob::{blob_get, blob_put};
pub use export::{session_export, session_import, session_stats, EXPORT_FORMAT};
pub use history::{
    history_compact, history_compactions, history_reap, history_recall, history_run,
    history_run_finish, history_run_start, history_runs, history_touched, history_turn_append,
    history_turns, history_used,
};
pub use plan::{
    goal_revise, plan_get, plan_revisions, plan_start, task_add, task_claim, task_complete,
    task_rescope, task_update,
};
pub use transcript::{
    transcript_append, transcript_compact, transcript_context, transcript_create, transcript_entry,
    transcript_fork, transcript_head, transcript_list, transcript_path, transcript_redact,
    transcript_rewind,
};

use crate::error::{OkfError, Result};
use crate::store::Store;
use lbug::{Connection, Value};
use serde_json::{Map, Value as Json};
use std::sync::atomic::{AtomicI64, Ordering};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

/// `valid_to` of the current version of a versioned row.
pub(crate) const OPEN_US: i64 = i64::MAX;

static LAST_US: AtomicI64 = AtomicI64::new(0);

/// Wall-clock microseconds, strictly increasing within the process, so two
/// head versions written in the same microsecond still order for `as_of`.
pub(crate) fn now_us() -> i64 {
    let wall = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0);
    loop {
        let last = LAST_US.load(Ordering::Acquire);
        let next = wall.max(last + 1);
        if LAST_US
            .compare_exchange(last, next, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return next;
        }
    }
}

/// RFC 3339 text for a microsecond timestamp (UTC, `Z`).
pub(crate) fn iso(us: i64) -> String {
    OffsetDateTime::from_unix_timestamp_nanos(us as i128 * 1000)
        .ok()
        .and_then(|t| t.format(&Rfc3339).ok())
        .unwrap_or_default()
}

pub(crate) fn bad(op: &str, message: impl Into<String>) -> OkfError {
    OkfError::new("BAD_VALUE", message).op(op)
}

pub(crate) fn missing(op: &str, name: &str) -> OkfError {
    OkfError::new(
        "MISSING_PARAM",
        format!("missing required parameter '{name}'"),
    )
    .op(op)
}

pub(crate) fn req_str<'a>(params: &'a Map<String, Json>, name: &str, op: &str) -> Result<&'a str> {
    match params.get(name) {
        Some(Json::String(v)) if !v.is_empty() => Ok(v),
        Some(Json::String(_)) => Err(bad(op, format!("{name} must not be empty"))),
        None | Some(Json::Null) => Err(missing(op, name)),
        Some(_) => Err(bad(op, format!("{name} must be a string"))),
    }
}

pub(crate) fn opt_str(params: &Map<String, Json>, name: &str, op: &str) -> Result<Option<String>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(v)) => Ok(Some(v.clone())),
        Some(_) => Err(bad(op, format!("{name} must be a string"))),
    }
}

pub(crate) fn opt_i64(params: &Map<String, Json>, name: &str, op: &str) -> Result<Option<i64>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .map(Some)
            .ok_or_else(|| bad(op, format!("{name} must be an integer"))),
    }
}

pub(crate) fn opt_bool(params: &Map<String, Json>, name: &str, op: &str) -> Result<Option<bool>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Bool(v)) => Ok(Some(*v)),
        Some(_) => Err(bad(op, format!("{name} must be a boolean"))),
    }
}

/// A list of strings, `[]` when absent.
pub(crate) fn opt_strings(params: &Map<String, Json>, name: &str, op: &str) -> Result<Vec<String>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(Vec::new()),
        Some(Json::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| bad(op, format!("{name} must be a list of strings")))
            })
            .collect(),
        Some(_) => Err(bad(op, format!("{name} must be a list of strings"))),
    }
}

/// `as_of`: microseconds or RFC 3339 text.
pub(crate) fn opt_as_of(params: &Map<String, Json>, op: &str) -> Result<Option<i64>> {
    match params.get("as_of") {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(text)) => OffsetDateTime::parse(text, &Rfc3339)
            .map(|t| Some((t.unix_timestamp_nanos() / 1000) as i64))
            .map_err(|_| bad(op, "as_of must be microseconds or RFC 3339 text")),
        Some(v) => v
            .as_i64()
            .map(Some)
            .ok_or_else(|| bad(op, "as_of must be microseconds or RFC 3339 text")),
    }
}

/// An id the session writes into keys: non-empty, at most 200 bytes, no
/// `|` (the key separator), no whitespace or control characters.
pub(crate) fn check_id(value: &str, name: &str, op: &str) -> Result<()> {
    if value.is_empty()
        || value.len() > 200
        || value.contains('|')
        || value.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(bad(
            op,
            format!("{name} must be 1-200 bytes without '|', whitespace or control characters"),
        ));
    }
    Ok(())
}

pub(crate) fn s(v: impl Into<String>) -> Value {
    Value::String(v.into())
}

pub(crate) fn i(v: i64) -> Value {
    Value::Int64(v)
}

pub(crate) fn row_str(row: &Map<String, Json>, name: &str) -> String {
    row.get(name)
        .and_then(Json::as_str)
        .unwrap_or_default()
        .to_string()
}

pub(crate) fn row_i64(row: &Map<String, Json>, name: &str) -> i64 {
    row.get(name).and_then(Json::as_i64).unwrap_or(0)
}

pub(crate) fn row_bool(row: &Map<String, Json>, name: &str) -> bool {
    row.get(name).and_then(Json::as_bool).unwrap_or(false)
}

/// A JSON column: `null` when empty or unparseable.
pub(crate) fn row_json(row: &Map<String, Json>, name: &str) -> Json {
    let text = row_str(row, name);
    if text.is_empty() {
        Json::Null
    } else {
        serde_json::from_str(&text).unwrap_or(Json::Null)
    }
}

/// `""` as JSON null, anything else as a string.
pub(crate) fn nullable(text: String) -> Json {
    if text.is_empty() {
        Json::Null
    } else {
        Json::String(text)
    }
}

pub(crate) fn to_text(value: &Json) -> String {
    if value.is_null() {
        String::new()
    } else {
        value.to_string()
    }
}

pub(crate) fn rows(
    conn: &Connection<'_>,
    sql: &str,
    params: Vec<(&str, Value)>,
) -> Result<Vec<Map<String, Json>>> {
    Store::rows_on(conn, sql, params)
}

pub(crate) fn exec(conn: &Connection<'_>, sql: &str, params: Vec<(&str, Value)>) -> Result<()> {
    Store::write_on(conn, sql, params)
}

/// Reads that work both inside a write transaction (on its connection) and
/// outside one (on the store's shared read connection).
pub(crate) trait Reader {
    fn q(&self, sql: &str, params: Vec<(&str, Value)>) -> Result<Vec<Map<String, Json>>>;
    fn blob(&self, hash: &str) -> Result<Option<Vec<u8>>>;
}

impl Reader for Store {
    fn q(&self, sql: &str, params: Vec<(&str, Value)>) -> Result<Vec<Map<String, Json>>> {
        self.query(sql, params)
    }
    fn blob(&self, hash: &str) -> Result<Option<Vec<u8>>> {
        blob::read(self, hash)
    }
}

impl Reader for Connection<'_> {
    fn q(&self, sql: &str, params: Vec<(&str, Value)>) -> Result<Vec<Map<String, Json>>> {
        Store::rows_on(self, sql, params)
    }
    fn blob(&self, hash: &str) -> Result<Option<Vec<u8>>> {
        blob::read_on(self, hash)
    }
}

pub(crate) fn str_list(items: &[String]) -> Value {
    Value::List(
        lbug::LogicalType::String,
        items.iter().cloned().map(Value::String).collect(),
    )
}

/// Session writes between two checkpoints (see [`Store::session_write_done`]).
const CHECKPOINT_EVERY: u64 = 1000;

/// One session write transaction, then the checkpoint policy.
pub(crate) fn write<T>(
    store: &Store,
    f: impl for<'a> FnOnce(&Connection<'a>) -> Result<T>,
) -> Result<T> {
    let out = store.with_write_tx(f)?;
    store.session_write_done(CHECKPOINT_EVERY);
    Ok(out)
}

/// `MERGE` an `Agent` row; the first write stamps `first_seen`.
pub(crate) fn merge_agent_on(conn: &Connection<'_>, actor: &str, now: i64) -> Result<()> {
    if actor.is_empty() {
        return Ok(());
    }
    exec(
        conn,
        "MERGE (a:Agent {actor: $a}) ON CREATE SET a.first_seen = $now",
        vec![("a", s(actor)), ("now", s(iso(now)))],
    )
}
