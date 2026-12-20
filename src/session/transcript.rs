//! The transcript: an append-only entry tree per conversation.
//!
//! Entries are `msg:<conv>:<seq>` (a message), `cmp:<conv>:<seq>` (a
//! compaction) and `bsum:<conv>:<seq>` (a branch summary a rewind leaves).
//! Each points at its parent; the conversation's head names the leaf and
//! the sequence counter. The head is versioned (`Head` rows with
//! `valid_from`/`valid_to`), so every read takes `as_of`. A rewind moves
//! the leaf and keeps the counter, so ids stay unique.
//!
//! Message content longer than `blob_threshold` bytes (4096), and any
//! non-empty tool message content, is stored as a blob: the entry keeps
//! `content: ""` (`null` for structured content), `content_blob`,
//! `content_size` and a `preview`, and reads put the content back unless
//! `inline_blobs` is false.

use super::blob::put_on;
use super::{
    bad, check_id, exec, i, iso, merge_agent_on, now_us, nullable, opt_as_of, opt_bool, opt_i64,
    opt_str, opt_strings, req_str, row_bool, row_i64, row_json, row_str, rows, s, str_list,
    to_text, Reader, OPEN_US,
};
use crate::error::{OkfError, Result};
use crate::store::Store;
use lbug::Connection;
use serde_json::{json, Map, Value as Json};
use std::collections::{HashMap, HashSet};

const DEFAULT_BLOB_THRESHOLD: i64 = 4096;
const PREVIEW_BYTES: usize = 512;
/// What of a message's text the search index sees.
const TEXT_CAP: usize = 16 * 1024;

const KIND_MESSAGE: &str = "message";
const KIND_COMPACTION: &str = "compaction";
const KIND_BRANCH_SUMMARY: &str = "branch_summary";

const ENTRY_COLS: &str = "e.id AS id, e.conv_id AS conv_id, e.seq AS seq, e.kind AS kind, \
    e.parent AS parent, e.at AS at, e.created_us AS created_us, e.role AS role, \
    e.message AS message, e.text AS text, e.run_id AS run_id, e.files AS files, \
    e.first_kept AS first_kept, e.from_leaf AS from_leaf, e.meta AS meta, \
    e.content_blob AS content_blob, e.content_size AS content_size, e.preview AS preview, \
    e.replaces AS replaces, e.redacted AS redacted";

const HEAD_COLS: &str = "h.conv_id AS conv_id, h.leaf AS leaf, h.seq AS seq, \
    h.version AS version, h.valid_from AS valid_from";

// ---------------------------------------------------------------------------
// Head
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Head {
    conv_id: String,
    leaf: String,
    seq: i64,
    version: i64,
    valid_from: i64,
}

impl Head {
    fn from_row(row: &Map<String, Json>) -> Self {
        Self {
            conv_id: row_str(row, "conv_id"),
            leaf: row_str(row, "leaf"),
            seq: row_i64(row, "seq"),
            version: row_i64(row, "version"),
            valid_from: row_i64(row, "valid_from"),
        }
    }

    /// The head of a conversation before its first version.
    fn empty(conv_id: &str) -> Self {
        Self {
            conv_id: conv_id.into(),
            leaf: String::new(),
            seq: 0,
            version: 0,
            valid_from: 0,
        }
    }

    fn json(&self) -> Json {
        json!({
            "conv_id": self.conv_id,
            "leaf": nullable(self.leaf.clone()),
            "seq": self.seq,
            "version": self.version,
            "valid_from": if self.version == 0 { Json::Null } else { Json::String(iso(self.valid_from)) },
        })
    }
}

fn unknown_conv(op: &str, conv: &str) -> OkfError {
    OkfError::new("UNKNOWN_CONVERSATION", format!("no conversation '{conv}'"))
        .op(op)
        .field("conv_id", Json::String(conv.into()))
        .remedy("create it with transcript_create (transcript_append creates it on first use)")
}

fn unknown_entry(op: &str, id: &str) -> OkfError {
    OkfError::new("UNKNOWN_ENTRY", format!("no transcript entry '{id}'"))
        .op(op)
        .field("id", Json::String(id.into()))
}

/// The current head (the `Head` row keyed by the conversation id).
fn head_now(r: &dyn Reader, conv: &str) -> Result<Option<Head>> {
    let found = r.q(
        &format!("MATCH (h:Head {{key: $k}}) RETURN {HEAD_COLS}"),
        vec![("k", s(conv))],
    )?;
    Ok(found.first().map(Head::from_row))
}

/// The head valid at `as_of`; `Head::empty` when the conversation existed
/// but not yet then. `None` when there is no such conversation.
fn head_at(r: &dyn Reader, conv: &str, as_of: Option<i64>) -> Result<Option<Head>> {
    let Some(current) = head_now(r, conv)? else {
        return Ok(None);
    };
    let Some(t) = as_of else {
        return Ok(Some(current));
    };
    if current.valid_from <= t {
        return Ok(Some(current));
    }
    let older = r.q(
        &format!(
            "MATCH (h:Head) WHERE h.conv_id = $c AND h.valid_from <= $t AND h.valid_to > $t \
             RETURN {HEAD_COLS}"
        ),
        vec![("c", s(conv)), ("t", i(t))],
    )?;
    Ok(Some(
        older
            .first()
            .map(Head::from_row)
            .unwrap_or_else(|| Head::empty(conv)),
    ))
}

/// Supersede the current head: keep its values as a closed version and
/// move the current row to `leaf`/`seq`.
fn move_head_on(conn: &Connection<'_>, head: &Head, leaf: &str, seq: i64) -> Result<Head> {
    let now = now_us();
    exec(
        conn,
        "MATCH (h:Head {key: $k}) \
         CREATE (:Head {key: $hk, conv_id: h.conv_id, leaf: h.leaf, seq: h.seq, \
                        version: h.version, valid_from: h.valid_from, valid_to: $now}) \
         SET h.leaf = $leaf, h.seq = $seq, h.version = $v, h.valid_from = $now",
        vec![
            ("k", s(head.conv_id.clone())),
            ("hk", s(format!("{}|v{}", head.conv_id, head.version))),
            ("now", i(now)),
            ("leaf", s(leaf)),
            ("seq", i(seq)),
            ("v", i(head.version + 1)),
        ],
    )?;
    Ok(Head {
        conv_id: head.conv_id.clone(),
        leaf: leaf.into(),
        seq,
        version: head.version + 1,
        valid_from: now,
    })
}

fn check_expected_seq(op: &str, head: &Head, params: &Map<String, Json>) -> Result<()> {
    if let Some(expected) = opt_i64(params, "expected_seq", op)? {
        if expected != head.seq {
            return Err(OkfError::new(
                "REVISION_CONFLICT",
                format!(
                    "conversation '{}' is at seq {}, not {expected}",
                    head.conv_id, head.seq
                ),
            )
            .op(op)
            .field("conv_id", Json::String(head.conv_id.clone()))
            .field("current", json!(head.seq))
            .field("expected", json!(expected))
            .remedy("re-read transcript_head and retry against its seq"));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Conversations
// ---------------------------------------------------------------------------

struct NewConversation<'a> {
    conv_id: &'a str,
    title: &'a str,
    agent: &'a str,
    parent_conv: &'a str,
    fork_point: &'a str,
}

fn create_conversation_on(
    conn: &Connection<'_>,
    c: &NewConversation<'_>,
    leaf: &str,
) -> Result<Head> {
    let now = now_us();
    exec(
        conn,
        "CREATE (:Conversation {conv_id: $c, title: $title, agent: $agent, created_at: $at, \
                created_us: $now, parent_conv: $pc, fork_point: $fp, retired: false})",
        vec![
            ("c", s(c.conv_id)),
            ("title", s(c.title)),
            ("agent", s(c.agent)),
            ("at", s(iso(now))),
            ("now", i(now)),
            ("pc", s(c.parent_conv)),
            ("fp", s(c.fork_point)),
        ],
    )?;
    exec(
        conn,
        "CREATE (:Head {key: $c, conv_id: $c, leaf: $leaf, seq: 0, version: 1, \
                valid_from: $now, valid_to: $open})",
        vec![
            ("c", s(c.conv_id)),
            ("leaf", s(leaf)),
            ("now", i(now)),
            ("open", i(OPEN_US)),
        ],
    )?;
    if !c.fork_point.is_empty() {
        exec(
            conn,
            "MATCH (c:Conversation {conv_id: $c}), (e:Entry {id: $e}) CREATE (c)-[:FORKED_FROM]->(e)",
            vec![("c", s(c.conv_id)), ("e", s(c.fork_point))],
        )?;
    }
    merge_agent_on(conn, c.agent, now)?;
    Ok(Head {
        conv_id: c.conv_id.into(),
        leaf: leaf.into(),
        seq: 0,
        version: 1,
        valid_from: now,
    })
}

/// The conversation and the conversations it was forked from, nearest first.
fn conv_chain(r: &dyn Reader, conv: &str) -> Result<Vec<String>> {
    let mut chain = Vec::new();
    let mut seen = HashSet::new();
    let mut next = conv.to_string();
    while !next.is_empty() && seen.insert(next.clone()) {
        let found = r.q(
            "MATCH (c:Conversation {conv_id: $c}) RETURN c.parent_conv AS p",
            vec![("c", s(next.clone()))],
        )?;
        let Some(row) = found.first() else { break };
        chain.push(next);
        next = row_str(row, "p");
    }
    Ok(chain)
}

// ---------------------------------------------------------------------------
// Entries
// ---------------------------------------------------------------------------

#[derive(Default)]
struct EntryRow {
    id: String,
    conv_id: String,
    seq: i64,
    kind: &'static str,
    parent: String,
    created_us: i64,
    role: String,
    message: String,
    text: String,
    run_id: String,
    files: String,
    first_kept: String,
    from_leaf: String,
    meta: String,
    content_blob: String,
    content_size: i64,
    preview: String,
    replaces: Vec<String>,
}

fn insert_entry_on(conn: &Connection<'_>, e: &EntryRow) -> Result<()> {
    let mut matches = vec!["(c:Conversation {conv_id: $conv})"];
    let mut edges = String::new();
    if !e.parent.is_empty() {
        matches.push("(p:Entry {id: $parent})");
        edges.push_str(" CREATE (e)-[:PARENT]->(p)");
    }
    if !e.content_blob.is_empty() {
        matches.push("(b:Blob {hash: $blob})");
        edges.push_str(" CREATE (e)-[:HAS_BLOB]->(b)");
    }
    let sql = format!(
        "MATCH {} CREATE (e:Entry {{id: $id, conv_id: $conv, seq: $seq, kind: $kind, \
         parent: $parent, at: $at, created_us: $us, role: $role, message: $message, \
         text: $text, run_id: $run, files: $files, first_kept: $fk, from_leaf: $fl, \
         meta: $meta, content_blob: $blob, content_size: $size, preview: $preview, \
         replaces: $replaces, redacted: false}})-[:IN_CONV]->(c){edges}",
        matches.join(", ")
    );
    exec(
        conn,
        &sql,
        vec![
            ("id", s(e.id.clone())),
            ("conv", s(e.conv_id.clone())),
            ("seq", i(e.seq)),
            ("kind", s(e.kind)),
            ("parent", s(e.parent.clone())),
            ("at", s(iso(e.created_us))),
            ("us", i(e.created_us)),
            ("role", s(e.role.clone())),
            ("message", s(e.message.clone())),
            ("text", s(e.text.clone())),
            ("run", s(e.run_id.clone())),
            ("files", s(e.files.clone())),
            ("fk", s(e.first_kept.clone())),
            ("fl", s(e.from_leaf.clone())),
            ("meta", s(e.meta.clone())),
            ("blob", s(e.content_blob.clone())),
            ("size", i(e.content_size)),
            ("preview", s(e.preview.clone())),
            (
                "replaces",
                s(if e.replaces.is_empty() {
                    String::new()
                } else {
                    Json::from(e.replaces.clone()).to_string()
                }),
            ),
        ],
    )?;
    if !e.run_id.is_empty() {
        // No edge when the run is not recorded (yet): the column keeps the id.
        exec(
            conn,
            "MATCH (e:Entry {id: $id}), (r:Run {run_id: $run}) CREATE (e)-[:IN_RUN]->(r)",
            vec![("id", s(e.id.clone())), ("run", s(e.run_id.clone()))],
        )?;
    }
    for replaced in &e.replaces {
        exec(
            conn,
            "MATCH (c:Entry {id: $id}), (r:Entry {id: $r}) CREATE (c)-[:REPLACES]->(r)",
            vec![("id", s(e.id.clone())), ("r", s(replaced.clone()))],
        )?;
    }
    Ok(())
}

fn cap(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

/// The searchable text of structured content: its parts' `text` fields.
fn parts_text(content: &Json) -> String {
    match content {
        Json::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Json::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        Json::Object(_) => content
            .get("text")
            .and_then(Json::as_str)
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    }
}

struct Prepared {
    message: Json,
    role: String,
    text: String,
    blob: Option<(Vec<u8>, &'static str)>,
    preview: String,
}

fn prepare(message: &Json, threshold: i64, op: &str) -> Result<Prepared> {
    let obj = message
        .as_object()
        .ok_or_else(|| bad(op, "message must be an object with a role"))?;
    let role = obj
        .get("role")
        .and_then(Json::as_str)
        .filter(|r| !r.is_empty())
        .ok_or_else(|| bad(op, "message.role must be a non-empty string"))?
        .to_string();
    let mut out = obj.clone();
    let content = obj.get("content").cloned().unwrap_or(Json::Null);
    let (full, bytes, mime, cleared) = match &content {
        Json::Null => (String::new(), Vec::new(), "", Json::Null),
        Json::String(text) => (
            text.clone(),
            text.as_bytes().to_vec(),
            "text/plain; charset=utf-8",
            Json::String(String::new()),
        ),
        other => (
            parts_text(other),
            other.to_string().into_bytes(),
            "application/json",
            Json::Null,
        ),
    };
    let offload = !bytes.is_empty() && (bytes.len() as i64 > threshold || role == "tool");
    let (blob, preview) = if offload {
        out.insert("content".into(), cleared);
        (Some((bytes, mime)), cap(&full, PREVIEW_BYTES))
    } else {
        (None, String::new())
    };
    Ok(Prepared {
        message: Json::Object(out),
        role,
        text: cap(&full, TEXT_CAP),
        blob,
        preview,
    })
}

/// An entry row as the API returns it; `inline` puts blob content back.
fn entry_json(r: &dyn Reader, row: &Map<String, Json>, inline: bool) -> Result<Json> {
    let kind = row_str(row, "kind");
    let mut out = Map::new();
    out.insert("id".into(), json!(row_str(row, "id")));
    out.insert("conv_id".into(), json!(row_str(row, "conv_id")));
    out.insert("seq".into(), json!(row_i64(row, "seq")));
    out.insert("kind".into(), json!(kind));
    out.insert("parent".into(), nullable(row_str(row, "parent")));
    out.insert("at".into(), json!(row_str(row, "at")));
    let blob = row_str(row, "content_blob");
    if kind == KIND_MESSAGE {
        let mut message = row_json(row, "message");
        if inline && !blob.is_empty() {
            if let Some(bytes) = r.blob(&blob)? {
                // `content: ""` marks text, `content: null` structured content.
                let restored = match message.get("content") {
                    Some(Json::String(_)) => {
                        Json::String(String::from_utf8_lossy(&bytes).into_owned())
                    }
                    _ => serde_json::from_slice(&bytes).unwrap_or(Json::Null),
                };
                if let Some(obj) = message.as_object_mut() {
                    obj.insert("content".into(), restored);
                }
            }
        }
        out.insert("message".into(), message);
    } else {
        out.insert("summary".into(), json!(row_str(row, "text")));
    }
    if kind == KIND_COMPACTION {
        out.insert("first_kept".into(), json!(row_str(row, "first_kept")));
        out.insert("replaces".into(), {
            let v = row_json(row, "replaces");
            if v.is_null() {
                json!([])
            } else {
                v
            }
        });
        out.insert("meta".into(), row_json(row, "meta"));
    }
    if kind == KIND_BRANCH_SUMMARY {
        out.insert("from_leaf".into(), nullable(row_str(row, "from_leaf")));
    }
    let run = row_str(row, "run_id");
    if !run.is_empty() {
        out.insert("run_id".into(), json!(run));
    }
    let files = row_json(row, "files");
    if !files.is_null() {
        out.insert("files".into(), files);
    }
    if !blob.is_empty() {
        out.insert("content_blob".into(), json!(blob));
        out.insert("content_size".into(), json!(row_i64(row, "content_size")));
        out.insert("preview".into(), json!(row_str(row, "preview")));
    }
    if row_bool(row, "redacted") {
        out.insert("redacted".into(), json!(true));
    }
    Ok(Json::Object(out))
}

/// Light entry rows (id, parent, kind, first_kept) of a conversation chain.
struct Light {
    parent: String,
    kind: String,
    first_kept: String,
}

fn light_entries(r: &dyn Reader, chain: &[String]) -> Result<HashMap<String, Light>> {
    let mut out = HashMap::new();
    for conv in chain {
        for row in r.q(
            "MATCH (e:Entry)-[:IN_CONV]->(:Conversation {conv_id: $c}) \
             RETURN e.id AS id, e.parent AS parent, e.kind AS kind, e.first_kept AS fk",
            vec![("c", s(conv.clone()))],
        )? {
            out.insert(
                row_str(&row, "id"),
                Light {
                    parent: row_str(&row, "parent"),
                    kind: row_str(&row, "kind"),
                    first_kept: row_str(&row, "fk"),
                },
            );
        }
    }
    Ok(out)
}

/// The ids from the root to `leaf`, root first.
fn walk(light: &HashMap<String, Light>, leaf: &str) -> Vec<String> {
    let mut path = Vec::new();
    let mut next = leaf.to_string();
    while !next.is_empty() && path.len() <= light.len() {
        let Some(entry) = light.get(&next) else { break };
        path.push(next.clone());
        next = entry.parent.clone();
    }
    path.reverse();
    path
}

/// The newest compaction on `path` and the entries the context keeps: from
/// that compaction's `first_kept` onwards, compactions left out.
fn window(light: &HashMap<String, Light>, path: &[String]) -> (Option<String>, Vec<String>) {
    let is_cmp = |id: &String| light.get(id).is_some_and(|e| e.kind == KIND_COMPACTION);
    let Some(ci) = path.iter().rposition(is_cmp) else {
        return (
            None,
            path.iter().filter(|id| !is_cmp(id)).cloned().collect(),
        );
    };
    let first_kept = &light[&path[ci]].first_kept;
    let start = path.iter().position(|id| id == first_kept).unwrap_or(ci);
    (
        Some(path[ci].clone()),
        path[start..]
            .iter()
            .filter(|id| !is_cmp(id))
            .cloned()
            .collect(),
    )
}

/// Full rows for `ids` in the chain, in the order of `ids`.
fn fetch(r: &dyn Reader, chain: &[String], ids: &[String]) -> Result<Vec<Map<String, Json>>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut by_id = HashMap::new();
    for conv in chain {
        for row in r.q(
            &format!(
                "MATCH (e:Entry)-[:IN_CONV]->(:Conversation {{conv_id: $c}}) \
                 WHERE e.id IN $ids RETURN {ENTRY_COLS}"
            ),
            vec![("c", s(conv.clone())), ("ids", str_list(ids))],
        )? {
            by_id.insert(row_str(&row, "id"), row);
        }
    }
    Ok(ids.iter().filter_map(|id| by_id.remove(id)).collect())
}

fn entry_row(r: &dyn Reader, id: &str) -> Result<Option<Map<String, Json>>> {
    Ok(r.q(
        &format!("MATCH (e:Entry {{id: $id}}) RETURN {ENTRY_COLS}"),
        vec![("id", s(id))],
    )?
    .into_iter()
    .next())
}

// ---------------------------------------------------------------------------
// Ops
// ---------------------------------------------------------------------------

/// `transcript_create` op: `{conv_id?, title?, agent?}`.
pub fn transcript_create(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "transcript_create";
    let conv = opt_str(params, "conv_id", OP)?
        .unwrap_or_else(|| uuid::Uuid::now_v7().simple().to_string());
    check_id(&conv, "conv_id", OP)?;
    let title = opt_str(params, "title", OP)?.unwrap_or_default();
    let agent = opt_str(params, "agent", OP)?.unwrap_or_default();
    let head = super::write(store, |conn| {
        if head_now(conn, &conv)?.is_some() {
            return Err(bad(OP, format!("conversation '{conv}' exists"))
                .field("conv_id", Json::String(conv.clone())));
        }
        create_conversation_on(
            conn,
            &NewConversation {
                conv_id: &conv,
                title: &title,
                agent: &agent,
                parent_conv: "",
                fork_point: "",
            },
            "",
        )
    })?;
    Ok(json!({"conv_id": conv, "head": head.json()}))
}

/// `transcript_fork` op: `{conv_id, at?, title?, new_conv_id?, agent?}`. The
/// new conversation starts at `at` (the source's leaf by default).
pub fn transcript_fork(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "transcript_fork";
    let source = req_str(params, "conv_id", OP)?.to_string();
    let at = opt_str(params, "at", OP)?;
    let title = opt_str(params, "title", OP)?.unwrap_or_default();
    let agent = opt_str(params, "agent", OP)?;
    let conv = opt_str(params, "new_conv_id", OP)?
        .unwrap_or_else(|| uuid::Uuid::now_v7().simple().to_string());
    check_id(&conv, "new_conv_id", OP)?;
    let head = super::write(store, |conn| {
        let src = head_now(conn, &source)?.ok_or_else(|| unknown_conv(OP, &source))?;
        if head_now(conn, &conv)?.is_some() {
            return Err(bad(OP, format!("conversation '{conv}' exists")));
        }
        let at = at.clone().unwrap_or(src.leaf.clone());
        if !at.is_empty() {
            let chain = conv_chain(conn, &source)?;
            if !light_entries(conn, &chain)?.contains_key(&at) {
                return Err(unknown_entry(OP, &at));
            }
        }
        let agent = match &agent {
            Some(a) => a.clone(),
            None => rows(
                conn,
                "MATCH (c:Conversation {conv_id: $c}) RETURN c.agent AS a",
                vec![("c", s(source.clone()))],
            )?
            .first()
            .map(|row| row_str(row, "a"))
            .unwrap_or_default(),
        };
        create_conversation_on(
            conn,
            &NewConversation {
                conv_id: &conv,
                title: &title,
                agent: &agent,
                parent_conv: &source,
                fork_point: &at,
            },
            &at,
        )
    })?;
    Ok(json!({"conv_id": conv, "forked_from": source, "head": head.json()}))
}

/// `transcript_append` op: `{conv_id, message | messages, run_id?, files?,
/// expected_seq?, blob_threshold?}`. `messages` items are messages or
/// `{message, run_id?, files?}`. Creates the conversation on first use.
pub fn transcript_append(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "transcript_append";
    let conv = req_str(params, "conv_id", OP)?.to_string();
    check_id(&conv, "conv_id", OP)?;
    let run_id = opt_str(params, "run_id", OP)?.unwrap_or_default();
    let files = opt_strings(params, "files", OP)?;
    let threshold = opt_i64(params, "blob_threshold", OP)?.unwrap_or(DEFAULT_BLOB_THRESHOLD);
    let mut items: Vec<(Prepared, String, Vec<String>)> = Vec::new();
    let mut add = |message: &Json, run: String, files: Vec<String>| -> Result<()> {
        items.push((prepare(message, threshold, OP)?, run, files));
        Ok(())
    };
    match (params.get("message"), params.get("messages")) {
        (Some(m), None) if !m.is_null() => add(m, run_id.clone(), files.clone())?,
        (None, Some(Json::Array(list))) | (Some(Json::Null), Some(Json::Array(list))) => {
            for item in list {
                match item.get("message") {
                    Some(m) => {
                        let obj = item.as_object().cloned().unwrap_or_default();
                        let run = opt_str(&obj, "run_id", OP)?.unwrap_or(run_id.clone());
                        let f = if obj.contains_key("files") {
                            opt_strings(&obj, "files", OP)?
                        } else {
                            files.clone()
                        };
                        add(m, run, f)?;
                    }
                    None => add(item, run_id.clone(), files.clone())?,
                }
            }
        }
        _ => return Err(bad(OP, "pass exactly one of message or messages (a list)")),
    }
    if items.is_empty() {
        return Err(bad(OP, "messages is empty"));
    }
    let (ids, head) = super::write(store, |conn| {
        let head = match head_now(conn, &conv)? {
            Some(h) => h,
            None => create_conversation_on(
                conn,
                &NewConversation {
                    conv_id: &conv,
                    title: "",
                    agent: "",
                    parent_conv: "",
                    fork_point: "",
                },
                "",
            )?,
        };
        check_expected_seq(OP, &head, params)?;
        let mut leaf = head.leaf.clone();
        let mut seq = head.seq;
        let mut ids = Vec::with_capacity(items.len());
        for (p, run, files) in &items {
            seq += 1;
            let id = format!("msg:{conv}:{seq}");
            let (content_blob, content_size) = match &p.blob {
                Some((bytes, mime)) => (put_on(conn, bytes, mime)?.0, bytes.len() as i64),
                None => (String::new(), 0),
            };
            insert_entry_on(
                conn,
                &EntryRow {
                    id: id.clone(),
                    conv_id: conv.clone(),
                    seq,
                    kind: KIND_MESSAGE,
                    parent: leaf.clone(),
                    created_us: now_us(),
                    role: p.role.clone(),
                    message: p.message.to_string(),
                    text: p.text.clone(),
                    run_id: run.clone(),
                    files: if files.is_empty() {
                        String::new()
                    } else {
                        Json::from(files.clone()).to_string()
                    },
                    content_blob,
                    content_size,
                    preview: p.preview.clone(),
                    ..Default::default()
                },
            )?;
            leaf = id.clone();
            ids.push(id);
        }
        let head = move_head_on(conn, &head, &leaf, seq)?;
        Ok((ids, head))
    })?;
    Ok(json!({"conv_id": conv, "ids": ids, "head": head.json()}))
}

/// `transcript_compact` op: `{conv_id, summary, first_kept, meta?,
/// expected_seq?}`. `first_kept` must be in the current context window; the
/// compaction replaces the window's entries before it.
pub fn transcript_compact(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "transcript_compact";
    let conv = req_str(params, "conv_id", OP)?.to_string();
    let summary = req_str(params, "summary", OP)?.to_string();
    let first_kept = req_str(params, "first_kept", OP)?.to_string();
    let meta = params.get("meta").cloned().unwrap_or(Json::Null);
    let (id, replaced, head) = super::write(store, |conn| {
        let head = head_now(conn, &conv)?.ok_or_else(|| unknown_conv(OP, &conv))?;
        check_expected_seq(OP, &head, params)?;
        let chain = conv_chain(conn, &conv)?;
        let light = light_entries(conn, &chain)?;
        let path = walk(&light, &head.leaf);
        let (_, win) = window(&light, &path);
        let Some(pos) = win.iter().position(|id| *id == first_kept) else {
            return Err(bad(
                OP,
                format!("first_kept '{first_kept}' is not in the current context window"),
            )
            .field("first_kept", Json::String(first_kept.clone())));
        };
        let replaced: Vec<String> = win[..pos].to_vec();
        let seq = head.seq + 1;
        let id = format!("cmp:{conv}:{seq}");
        insert_entry_on(
            conn,
            &EntryRow {
                id: id.clone(),
                conv_id: conv.clone(),
                seq,
                kind: KIND_COMPACTION,
                parent: head.leaf.clone(),
                created_us: now_us(),
                text: summary.clone(),
                first_kept: first_kept.clone(),
                meta: to_text(&meta),
                replaces: replaced.clone(),
                ..Default::default()
            },
        )?;
        let head = move_head_on(conn, &head, &id, seq)?;
        Ok((id, replaced, head))
    })?;
    Ok(json!({"conv_id": conv, "id": id, "replaced": replaced, "head": head.json()}))
}

/// `transcript_rewind` op: `{conv_id, to?, summary?, expected_seq?}`. Moves
/// the leaf to `to` (the root when absent). With `summary`, a branch
/// summary entry under `to` records the abandoned leaf (`from_leaf`).
pub fn transcript_rewind(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "transcript_rewind";
    let conv = req_str(params, "conv_id", OP)?.to_string();
    let to = opt_str(params, "to", OP)?.unwrap_or_default();
    let summary = opt_str(params, "summary", OP)?.filter(|t| !t.is_empty());
    let (id, head) = super::write(store, |conn| {
        let head = head_now(conn, &conv)?.ok_or_else(|| unknown_conv(OP, &conv))?;
        check_expected_seq(OP, &head, params)?;
        if !to.is_empty() {
            let chain = conv_chain(conn, &conv)?;
            if !light_entries(conn, &chain)?.contains_key(&to) {
                return Err(unknown_entry(OP, &to));
            }
        }
        match &summary {
            Some(text) => {
                let seq = head.seq + 1;
                let id = format!("bsum:{conv}:{seq}");
                insert_entry_on(
                    conn,
                    &EntryRow {
                        id: id.clone(),
                        conv_id: conv.clone(),
                        seq,
                        kind: KIND_BRANCH_SUMMARY,
                        parent: to.clone(),
                        created_us: now_us(),
                        text: text.clone(),
                        from_leaf: head.leaf.clone(),
                        ..Default::default()
                    },
                )?;
                let head = move_head_on(conn, &head, &id, seq)?;
                Ok((Some(id), head))
            }
            None => {
                let seq = head.seq;
                Ok((None, move_head_on(conn, &head, &to, seq)?))
            }
        }
    })?;
    Ok(json!({"conv_id": conv, "id": id, "head": head.json()}))
}

/// `transcript_redact` op: `{id}`. Clears the entry's content and text and
/// deletes its blob when no other entry holds it.
pub fn transcript_redact(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "transcript_redact";
    let id = req_str(params, "id", OP)?.to_string();
    let blob_deleted = super::write(store, |conn| {
        let row = entry_row(conn, &id)?.ok_or_else(|| unknown_entry(OP, &id))?;
        let mut message = row_json(&row, "message");
        if let Some(obj) = message.as_object_mut() {
            obj.insert("content".into(), Json::String(String::new()));
        }
        exec(
            conn,
            "MATCH (e:Entry {id: $id}) SET e.message = $m, e.text = '', e.preview = '', \
             e.content_blob = '', e.content_size = 0, e.redacted = true",
            vec![("id", s(id.clone())), ("m", s(to_text(&message)))],
        )?;
        let blob = row_str(&row, "content_blob");
        if blob.is_empty() {
            return Ok(false);
        }
        exec(
            conn,
            "MATCH (e:Entry {id: $id})-[r:HAS_BLOB]->(:Blob) DELETE r",
            vec![("id", s(id.clone()))],
        )?;
        let refs = rows(
            conn,
            "MATCH (:Entry)-[:HAS_BLOB]->(b:Blob {hash: $h}) RETURN count(*) AS n",
            vec![("h", s(blob.clone()))],
        )?;
        if refs.first().map(|r| row_i64(r, "n")).unwrap_or(0) > 0 {
            return Ok(false);
        }
        exec(
            conn,
            "MATCH (b:Blob {hash: $h}) DELETE b",
            vec![("h", s(blob))],
        )?;
        Ok(true)
    })?;
    Ok(json!({"id": id, "redacted": true, "blob_deleted": blob_deleted}))
}

/// `transcript_head` op: `{conv_id, as_of?}`.
pub fn transcript_head(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "transcript_head";
    let conv = req_str(params, "conv_id", OP)?;
    let as_of = opt_as_of(params, OP)?;
    let head = head_at(store, conv, as_of)?.ok_or_else(|| unknown_conv(OP, conv))?;
    Ok(head.json())
}

/// `transcript_entry` op: `{id, inline_blobs? = true}`.
pub fn transcript_entry(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "transcript_entry";
    let id = req_str(params, "id", OP)?;
    let inline = opt_bool(params, "inline_blobs", OP)?.unwrap_or(true);
    let row = entry_row(store, id)?.ok_or_else(|| unknown_entry(OP, id))?;
    entry_json(store, &row, inline)
}

/// `transcript_path` op: `{conv_id, as_of?, inline_blobs? = false, limit?}`:
/// the entries from the root to the leaf (the last `limit` of them).
pub fn transcript_path(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "transcript_path";
    let conv = req_str(params, "conv_id", OP)?;
    let as_of = opt_as_of(params, OP)?;
    let inline = opt_bool(params, "inline_blobs", OP)?.unwrap_or(false);
    let limit = opt_i64(params, "limit", OP)?;
    let head = head_at(store, conv, as_of)?.ok_or_else(|| unknown_conv(OP, conv))?;
    let chain = conv_chain(store, conv)?;
    let light = light_entries(store, &chain)?;
    let path = walk(&light, &head.leaf);
    let total = path.len();
    let start = match limit {
        Some(n) if n >= 0 => total.saturating_sub(n as usize),
        Some(_) => return Err(bad(OP, "limit must be >= 0")),
        None => 0,
    };
    let entries = fetch(store, &chain, &path[start..])?
        .iter()
        .map(|row| entry_json(store, row, inline))
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({"conv_id": conv, "head": head.json(), "total": total, "entries": entries}))
}

/// `transcript_context` op: `{conv_id, as_of?, inline_blobs? = true}`: what
/// a model sees: the newest compaction's summary and the entries it keeps.
pub fn transcript_context(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "transcript_context";
    let conv = req_str(params, "conv_id", OP)?;
    let as_of = opt_as_of(params, OP)?;
    let inline = opt_bool(params, "inline_blobs", OP)?.unwrap_or(true);
    let head = head_at(store, conv, as_of)?.ok_or_else(|| unknown_conv(OP, conv))?;
    let chain = conv_chain(store, conv)?;
    let light = light_entries(store, &chain)?;
    let path = walk(&light, &head.leaf);
    let (compaction, win) = window(&light, &path);
    let compaction = match compaction {
        Some(id) => match entry_row(store, &id)? {
            Some(row) => entry_json(store, &row, inline)?,
            None => Json::Null,
        },
        None => Json::Null,
    };
    let entries = fetch(store, &chain, &win)?
        .iter()
        .map(|row| entry_json(store, row, inline))
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({"conv_id": conv, "head": head.json(), "compaction": compaction, "entries": entries}))
}

/// `transcript_list` op: `{limit?}`: conversations, newest first.
pub fn transcript_list(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "transcript_list";
    let limit = opt_i64(params, "limit", OP)?.unwrap_or(i64::MAX).max(0) as usize;
    let heads: HashMap<String, Head> = store
        .query(
            &format!("MATCH (h:Head) WHERE h.valid_to = $open RETURN {HEAD_COLS}"),
            vec![("open", i(OPEN_US))],
        )?
        .iter()
        .map(|row| (row_str(row, "conv_id"), Head::from_row(row)))
        .collect();
    let mut convs = store.query(
        "MATCH (c:Conversation) RETURN c.conv_id AS conv_id, c.title AS title, c.agent AS agent, \
         c.created_at AS created_at, c.created_us AS created_us, c.parent_conv AS parent_conv, \
         c.fork_point AS fork_point",
        vec![],
    )?;
    convs.sort_by_key(|row| std::cmp::Reverse(row_i64(row, "created_us")));
    let out: Vec<Json> = convs
        .iter()
        .take(limit)
        .map(|row| {
            let conv = row_str(row, "conv_id");
            json!({
                "conv_id": conv,
                "title": row_str(row, "title"),
                "agent": nullable(row_str(row, "agent")),
                "created_at": row_str(row, "created_at"),
                "parent_conv": nullable(row_str(row, "parent_conv")),
                "fork_point": nullable(row_str(row, "fork_point")),
                "head": heads.get(&conv).map(Head::json).unwrap_or(Json::Null),
            })
        })
        .collect();
    Ok(Json::Array(out))
}
