//! Provenance chain, annotation compatibility and code-entity embeddings.
//!
//! All writes here are single-writer operations: the router takes the
//! process/write lock before calling these functions, and every multi-row
//! mutation runs inside one `Store::with_write_tx` transaction.

use crate::canonical::{normalize_canonical_id, normalize_file_path};
use crate::error::{OkfError, Result};
use crate::settings::Settings;
use crate::store::{parse_python_bytes, Store};
use lbug::{Connection, LogicalType, Value};
use serde_json::{Map, Value as Json};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// Domain separation string for the canonical `EditEvent` entry hash.
pub const EDIT_EVENT_DERIVE_KEY: &str = "okfgraph.edit_event.v1";

/// Allowed `EditEvent.status` values.
pub const EDIT_EVENT_STATUSES: &[&str] =
    &["Applied", "RolledBack", "RejectedStale", "RejectedPolicy"];

/// Known `EditEvent.op_kind` values. The field is a closed vocabulary in
/// v11 so mangled spellings cannot enter the chain.
pub const EDIT_EVENT_OP_KINDS: &[&str] = &[
    "replace_body",
    "rename",
    "update_signature",
    "create_entity",
    "update_file",
    "external_edit",
    "delete_entity",
    "delete_file",
    "create_file",
    "move_file",
    "format_file",
    "other",
];

/// The canonical fields of one `EditEvent` (Appendix C field order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditEventCanonical {
    pub event_id: String,
    pub repo: String,
    pub seq: i64,
    pub session_id: String,
    pub based_on: String,
    pub op_kind: String,
    pub status: String,
    pub rationale: String,
    pub file_path: String,
    pub pre_hash: [u8; 32],
    pub post_hash: Option<[u8; 32]>,
    pub diff_patch: String,
    pub recorded_at: i64,
    pub valid_from: i64,
    pub valid_to: Option<i64>,
    pub prev_event_id: String,
    pub prev_hash: [u8; 32],
}

fn hash_str(hasher: &mut blake3::Hasher, value: Option<&str>) {
    match value {
        Some(text) => {
            let bytes = text.as_bytes();
            hasher.update(&(bytes.len() as u32).to_le_bytes());
            hasher.update(bytes);
        }
        None => {
            hasher.update(&u32::MAX.to_le_bytes());
        }
    }
}

fn hash_opt_bytes(hasher: &mut blake3::Hasher, value: Option<&[u8]>) {
    match value {
        Some(bytes) => {
            hasher.update(&[1u8]);
            hasher.update(bytes);
        }
        None => {
            hasher.update(&[0u8]);
        }
    }
}

fn hash_opt_i64(hasher: &mut blake3::Hasher, value: Option<i64>) {
    match value {
        Some(n) => {
            hasher.update(&[1u8]);
            hasher.update(&n.to_le_bytes());
        }
        None => {
            hasher.update(&[0u8]);
        }
    }
}

/// The one canonical encoder shared by write and verify (Appendix C).
pub fn edit_event_entry_hash(event: &EditEventCanonical) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key(EDIT_EVENT_DERIVE_KEY);
    hash_str(&mut hasher, Some(&event.event_id));
    hash_str(&mut hasher, Some(&event.repo));
    hasher.update(&event.seq.to_le_bytes());
    hash_str(&mut hasher, Some(&event.session_id));
    hash_str(&mut hasher, Some(&event.based_on));
    hash_str(&mut hasher, Some(&event.op_kind));
    hash_str(&mut hasher, Some(&event.status));
    hash_str(&mut hasher, Some(&event.rationale));
    hash_str(&mut hasher, Some(&event.file_path));
    hasher.update(&event.pre_hash);
    hash_opt_bytes(&mut hasher, event.post_hash.as_ref().map(|b| &b[..]));
    hash_str(&mut hasher, Some(&event.diff_patch));
    hasher.update(&event.recorded_at.to_le_bytes());
    hasher.update(&event.valid_from.to_le_bytes());
    hash_opt_i64(&mut hasher, event.valid_to);
    hash_str(&mut hasher, Some(&event.prev_event_id));
    hasher.update(&event.prev_hash);
    *hasher.finalize().as_bytes()
}

pub fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn parse_hex_digest(value: &Json, field: &str, op: &str) -> Result<[u8; 32]> {
    let text = value.as_str().ok_or_else(|| {
        OkfError::new(
            "BAD_VALUE",
            format!("{field} must be a 64-char lowercase hex string"),
        )
        .op(op)
        .field(field, value.clone())
    })?;
    if text.len() != 64
        || !text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(OkfError::new(
            "BAD_VALUE",
            format!("{field} must be 64 lowercase hex characters (BLAKE3 digest)"),
        )
        .op(op)
        .field(field, Json::String(text.to_string())));
    }
    let mut out = [0u8; 32];
    let bytes = text.as_bytes();
    for (index, slot) in out.iter_mut().enumerate() {
        *slot = (nibble(bytes[index * 2]) << 4) | nibble(bytes[index * 2 + 1]);
    }
    Ok(out)
}

fn nibble(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        _ => 0,
    }
}

fn blob_from_row(row: &Map<String, Json>, name: &str) -> Option<Vec<u8>> {
    match row.get(name)? {
        Json::String(text) => parse_python_bytes(text),
        _ => None,
    }
}

fn opt_i64_from_row(row: &Map<String, Json>, name: &str) -> Option<i64> {
    row.get(name).and_then(Json::as_i64)
}

fn opt_string_from_row(row: &Map<String, Json>, name: &str) -> Option<String> {
    row.get(name).and_then(Json::as_str).map(str::to_string)
}

fn required_str<'a>(params: &'a Map<String, Json>, name: &str, op: &str) -> Result<&'a str> {
    match params.get(name) {
        Some(Json::String(value)) if !value.is_empty() => Ok(value),
        Some(Json::String(_)) => Err(OkfError::new(
            "BAD_VALUE",
            format!("{name} must not be empty"),
        )
        .op(op)
        .field(name, params.get(name).cloned().unwrap_or(Json::Null))),
        Some(other) => Err(
            OkfError::new("BAD_VALUE", format!("{name} must be a string"))
                .op(op)
                .field(name, other.clone()),
        ),
        None => Err(OkfError::new(
            "MISSING_PARAM",
            format!("missing required parameter '{name}'"),
        )
        .op(op)
        .field(name, Json::Null)),
    }
}

fn optional_str(params: &Map<String, Json>, name: &str, op: &str) -> Result<Option<String>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(value)) => Ok(Some(value.clone())),
        Some(other) => Err(
            OkfError::new("BAD_VALUE", format!("{name} must be a string"))
                .op(op)
                .field(name, other.clone()),
        ),
    }
}

fn optional_i64(params: &Map<String, Json>, name: &str, op: &str) -> Result<Option<i64>> {
    match params.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(value) => value.as_i64().map(Some).ok_or_else(|| {
            OkfError::new("BAD_VALUE", format!("{name} must be an integer"))
                .op(op)
                .field(name, value.clone())
        }),
    }
}

fn validate_repo(repo: &str, op: &str) -> Result<()> {
    if repo.trim().is_empty() || repo.contains('\n') || repo.contains('\r') {
        return Err(
            OkfError::new("BAD_VALUE", "repo must be a non-empty id without newlines")
                .op(op)
                .field("repo", Json::String(repo.to_string())),
        );
    }
    Ok(())
}

fn now_unix_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn parse_status(value: &Json, op: &str) -> Result<String> {
    let status = value
        .as_str()
        .ok_or_else(|| OkfError::new("BAD_VALUE", "status must be a string").op(op))?;
    if !EDIT_EVENT_STATUSES.contains(&status) {
        return Err(
            OkfError::new("BAD_VALUE", format!("invalid EditEvent status '{status}'"))
                .op(op)
                .field("status", Json::String(status.to_string()))
                .remedy(format!(
                    "status must be one of: {}",
                    EDIT_EVENT_STATUSES.join(", ")
                )),
        );
    }
    Ok(status.to_string())
}

fn parse_op_kind(value: &Json, op: &str) -> Result<String> {
    let kind = value
        .as_str()
        .ok_or_else(|| OkfError::new("BAD_VALUE", "op_kind must be a string").op(op))?;
    if !EDIT_EVENT_OP_KINDS.contains(&kind) {
        return Err(
            OkfError::new("BAD_VALUE", format!("invalid EditEvent op_kind '{kind}'"))
                .op(op)
                .field("op_kind", Json::String(kind.to_string()))
                .remedy(format!(
                    "op_kind must be one of: {}",
                    EDIT_EVENT_OP_KINDS.join(", ")
                )),
        );
    }
    Ok(kind.to_string())
}

fn head_meta_key(repo: &str) -> String {
    format!("provenance.head/{repo}")
}

#[derive(Debug, Clone)]
struct ChainHead {
    seq: i64,
    event_id: String,
    entry_hash: [u8; 32],
}

impl ChainHead {
    fn genesis() -> Self {
        Self {
            seq: 0,
            event_id: String::new(),
            entry_hash: [0u8; 32],
        }
    }

    fn to_json(&self) -> String {
        serde_json::json!({
            "seq": self.seq,
            "event_id": self.event_id,
            "entry_hash_hex": hex_lower(&self.entry_hash),
        })
        .to_string()
    }
}

fn parse_head_meta(raw: &str) -> Option<ChainHead> {
    let value: Json = serde_json::from_str(raw).ok()?;
    let seq = value.get("seq")?.as_i64()?;
    let event_id = value.get("event_id")?.as_str()?.to_string();
    let hash_text = value.get("entry_hash_hex")?.as_str()?;
    let entry_hash = parse_hex_digest(
        &Json::String(hash_text.to_string()),
        "entry_hash",
        "provenance",
    )
    .ok()?;
    Some(ChainHead {
        seq,
        event_id,
        entry_hash,
    })
}

fn load_head_on(conn: &Connection<'_>, repo: &str, op: &str) -> Result<ChainHead> {
    if let Some(raw) = Store::meta_text_on(conn, &head_meta_key(repo))? {
        if raw.trim().is_empty() {
            return Ok(ChainHead::genesis());
        }
        return parse_head_meta(&raw).ok_or_else(|| {
            OkfError::new(
                "INTERNAL",
                format!("provenance head metadata for repo '{repo}' is malformed"),
            )
            .op(op)
            .remedy("run provenance_verify_chain or restore the database from backup")
        });
    }
    // Fallback for a chain created before the head metadata existed (or a
    // manually seeded test db): derive from MAX(seq).
    let rows = Store::rows_on(
        conn,
        "MATCH (e:EditEvent {repo: $repo}) \
         RETURN e.seq AS seq, e.event_id AS event_id, e.entry_hash AS entry_hash \
         ORDER BY e.seq DESC LIMIT 1",
        vec![("repo", Value::String(repo.to_string()))],
    )?;
    let Some(row) = rows.first() else {
        return Ok(ChainHead::genesis());
    };
    let seq = opt_i64_from_row(row, "seq").unwrap_or(0);
    let event_id = opt_string_from_row(row, "event_id").unwrap_or_default();
    let entry_hash = blob_from_row(row, "entry_hash")
        .and_then(|bytes| bytes.try_into().ok())
        .unwrap_or([0u8; 32]);
    Ok(ChainHead {
        seq,
        event_id,
        entry_hash,
    })
}

/// Lazily create (or reuse) one `CodeEntity` anchor.
pub(crate) fn ensure_code_entity_on(
    conn: &Connection<'_>,
    repo: &str,
    canonical_id: &str,
    kind: &str,
) -> Result<String> {
    let key = format!("{repo}|{canonical_id}");
    let rows = Store::rows_on(
        conn,
        "MATCH (c:CodeEntity {key: $key}) RETURN c.kind AS kind",
        vec![("key", Value::String(key.clone()))],
    )?;
    if let Some(row) = rows.first() {
        let existing = opt_string_from_row(row, "kind").unwrap_or_default();
        if existing.is_empty() && !kind.is_empty() {
            Store::write_on(
                conn,
                "MATCH (c:CodeEntity {key: $key}) SET c.kind = $kind",
                vec![
                    ("key", Value::String(key.clone())),
                    ("kind", Value::String(kind.to_string())),
                ],
            )?;
        }
        return Ok(key);
    }
    Store::write_on(
        conn,
        "CREATE (c:CodeEntity {key: $key, repo: $repo, canonical_id: $cid, \
         kind: $kind, embedding: NULL, embedding_key: NULL})",
        vec![
            ("key", Value::String(key.clone())),
            ("repo", Value::String(repo.to_string())),
            ("cid", Value::String(canonical_id.to_string())),
            ("kind", Value::String(kind.to_string())),
        ],
    )?;
    Ok(key)
}

pub(crate) fn attach_about_on(
    conn: &Connection<'_>,
    repo: &str,
    annotation_key: &str,
    about: &str,
) -> Result<()> {
    let Ok(cid) = normalize_canonical_id(about) else {
        return Ok(());
    };
    if about.starts_with("commit:")
        || about.starts_with("branch:")
        || about.starts_with("http:")
        || about.starts_with("https:")
    {
        return Ok(());
    }
    let ckey = ensure_code_entity_on(conn, repo, &cid, "entity")?;
    Store::write_on(
        conn,
        "MATCH (a:Annotation {key: $akey}), (c:CodeEntity {key: $ckey}) \
         MERGE (a)-[:ABOUT]->(c)",
        vec![
            ("akey", Value::String(annotation_key.to_string())),
            ("ckey", Value::String(ckey)),
        ],
    )
}

#[derive(Debug, Clone)]
struct EventInput {
    event_id: String,
    session_id: String,
    based_on: String,
    op_kind: String,
    status: String,
    rationale: String,
    file_path: String,
    pre_hash: [u8; 32],
    post_hash: Option<[u8; 32]>,
    diff_patch: String,
    targets: Vec<(String, String)>,
    concept_id: Option<String>,
}

fn parse_event_input(value: &Json, op: &str) -> Result<EventInput> {
    let object = value
        .as_object()
        .ok_or_else(|| OkfError::new("BAD_VALUE", "each event must be an object").op(op))?;
    let event_id = match object.get("event_id") {
        None | Some(Json::Null) => uuid::Uuid::now_v7().to_string(),
        Some(Json::String(text)) if !text.trim().is_empty() => text.clone(),
        Some(other) => {
            return Err(
                OkfError::new("BAD_VALUE", "event_id must be a non-empty string")
                    .op(op)
                    .field("event_id", other.clone()),
            )
        }
    };
    let session_id = optional_str(object, "session_id", op)?.unwrap_or_default();
    if session_id.contains('\n') || session_id.contains('\r') {
        return Err(OkfError::new("BAD_VALUE", "session_id must not contain newlines").op(op));
    }
    let based_on = required_str(object, "based_on", op)?.to_string();
    validate_based_on_shape(&based_on, op)?;
    let op_kind = parse_op_kind(
        object
            .get("op_kind")
            .ok_or_else(|| OkfError::new("MISSING_PARAM", "event missing op_kind").op(op))?,
        op,
    )?;
    let status = parse_status(
        object
            .get("status")
            .ok_or_else(|| OkfError::new("MISSING_PARAM", "event missing status").op(op))?,
        op,
    )?;
    let rationale = optional_str(object, "rationale", op)?.unwrap_or_default();
    let file_path_raw = optional_str(object, "file_path", op)?.unwrap_or_default();
    let file_path = if file_path_raw.is_empty() {
        String::new()
    } else {
        normalize_file_path(&file_path_raw).map_err(|err| err.op(op))?
    };
    let pre_hash = parse_hex_digest(
        object
            .get("pre_hash")
            .ok_or_else(|| OkfError::new("MISSING_PARAM", "event missing pre_hash").op(op))?,
        "pre_hash",
        op,
    )?;
    let post_hash = match object.get("post_hash") {
        None | Some(Json::Null) => None,
        Some(value) => Some(parse_hex_digest(value, "post_hash", op)?),
    };
    if status == "Applied" && post_hash.is_none() {
        return Err(
            OkfError::new("BAD_VALUE", "post_hash is required for an Applied event")
                .op(op)
                .field("post_hash", Json::Null),
        );
    }
    let diff_patch = optional_str(object, "diff_patch", op)?.unwrap_or_default();
    let default_kind = optional_str(object, "target_kind", op)?
        .or(optional_str(object, "entity_kind", op)?)
        .or(optional_str(object, "kind", op)?)
        .unwrap_or_else(|| {
            if !file_path.is_empty() {
                "file".to_string()
            } else {
                "entity".to_string()
            }
        });
    let mut targets: BTreeMap<String, String> = BTreeMap::new();
    let mut add_target = |raw: &str, kind: Option<&str>| -> Result<()> {
        let cid = normalize_canonical_id(raw).map_err(|err| err.op(op))?;
        let kind = kind
            .filter(|k| !k.trim().is_empty())
            .unwrap_or(default_kind.as_str())
            .to_string();
        targets.entry(cid).or_insert(kind);
        Ok(())
    };
    if let Some(value) = object.get("canonical_id") {
        if !value.is_null() {
            let raw = value.as_str().ok_or_else(|| {
                OkfError::new("BAD_VALUE", "canonical_id must be a string").op(op)
            })?;
            add_target(raw, None)?;
        }
    }
    if let Some(Json::Array(items)) = object.get("canonical_ids") {
        for item in items {
            let raw = item.as_str().ok_or_else(|| {
                OkfError::new("BAD_VALUE", "canonical_ids must be a list of strings").op(op)
            })?;
            add_target(raw, None)?;
        }
    }
    if let Some(Json::Array(items)) = object.get("targets") {
        for item in items {
            match item {
                Json::String(raw) => add_target(raw, None)?,
                Json::Object(obj) => {
                    let raw = obj
                        .get("canonical_id")
                        .or_else(|| obj.get("id"))
                        .or_else(|| obj.get("target"))
                        .and_then(Json::as_str)
                        .ok_or_else(|| {
                            OkfError::new("BAD_VALUE", "target object needs canonical_id").op(op)
                        })?;
                    let kind = obj
                        .get("kind")
                        .and_then(Json::as_str)
                        .or_else(|| obj.get("target_kind").and_then(Json::as_str));
                    add_target(raw, kind)?;
                }
                _ => {
                    return Err(
                        OkfError::new("BAD_VALUE", "targets must be strings or objects").op(op),
                    )
                }
            }
        }
    }
    if targets.is_empty() && !file_path.is_empty() {
        let cid = normalize_canonical_id(&file_path).map_err(|err| err.op(op))?;
        targets.insert(cid, default_kind);
    }
    let concept_id =
        optional_str(object, "concept_id", op)?.or(optional_str(object, "triggered_by", op)?);
    Ok(EventInput {
        event_id,
        session_id,
        based_on,
        op_kind,
        status,
        rationale,
        file_path,
        pre_hash,
        post_hash,
        diff_patch,
        targets: targets.into_iter().collect(),
        concept_id,
    })
}

fn validate_based_on_shape(based_on: &str, op: &str) -> Result<()> {
    if let Some(sha) = based_on.strip_prefix("git:") {
        if sha.is_empty()
            || sha
                .chars()
                .any(|c| c.is_whitespace() || c == '\n' || c == '\r')
        {
            return Err(OkfError::new(
                "BAD_VALUE",
                "based_on must be 'git:<non-empty sha>' or 'event:<event_id>'",
            )
            .op(op)
            .field("based_on", Json::String(based_on.to_string())));
        }
        return Ok(());
    }
    if let Some(id) = based_on.strip_prefix("event:") {
        if id.is_empty() || id.contains('\n') || id.contains('\r') {
            return Err(
                OkfError::new("BAD_VALUE", "based_on event id must not be empty")
                    .op(op)
                    .field("based_on", Json::String(based_on.to_string())),
            );
        }
        return Ok(());
    }
    Err(OkfError::new(
        "BAD_VALUE",
        "based_on must be 'git:<sha>' or 'event:<event_id>'",
    )
    .op(op)
    .field("based_on", Json::String(based_on.to_string())))
}

fn validate_based_on_on(conn: &Connection<'_>, repo: &str, based_on: &str, op: &str) -> Result<()> {
    if let Some(id) = based_on.strip_prefix("event:") {
        let rows = Store::rows_on(
            conn,
            "MATCH (e:EditEvent {event_id: $id}) RETURN e.repo AS repo LIMIT 1",
            vec![("id", Value::String(id.to_string()))],
        )?;
        let found_repo = rows
            .first()
            .and_then(|row| opt_string_from_row(row, "repo"));
        if found_repo.as_deref() != Some(repo) {
            return Err(OkfError::new(
                "BAD_VALUE",
                format!("based_on event '{id}' does not exist in repo '{repo}'"),
            )
            .op(op)
            .field("based_on", Json::String(based_on.to_string())));
        }
    }
    Ok(())
}

/// Parse the optional `paths` filter of `provenance_record_commit`.
fn parse_paths(params: &Map<String, Json>, op: &str) -> Result<Option<BTreeSet<String>>> {
    match params.get("paths") {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Array(items)) => {
            let mut out = BTreeSet::new();
            for item in items {
                let raw = item.as_str().ok_or_else(|| {
                    OkfError::new("BAD_VALUE", "paths must be a list of strings").op(op)
                })?;
                out.insert(normalize_file_path(raw).map_err(|err| err.op(op))?);
            }
            Ok(Some(out))
        }
        Some(_) => Err(OkfError::new("BAD_VALUE", "paths must be a list of strings").op(op)),
    }
}

fn record_commit_on(
    conn: &Connection<'_>,
    repo: &str,
    sha: &str,
    committed_at: i64,
    message: &str,
    paths: Option<&BTreeSet<String>>,
    op: &str,
) -> Result<(String, Vec<String>, bool)> {
    validate_repo(repo, op)?;
    if sha.trim().is_empty() || sha.contains('\n') || sha.contains('\r') {
        return Err(OkfError::new(
            "BAD_VALUE",
            "commit sha must be a non-empty string without newlines",
        )
        .op(op)
        .field("sha", Json::String(sha.to_string())));
    }
    let key = format!("{repo}@{sha}");
    let existing = Store::rows_on(
        conn,
        "MATCH (c:Commit {key: $key}) RETURN c.key AS key LIMIT 1",
        vec![("key", Value::String(key.clone()))],
    )?;
    if !existing.is_empty() {
        return Ok((key, Vec::new(), false));
    }
    Store::write_on(
        conn,
        "CREATE (c:Commit {key: $key, repo: $repo, sha: $sha, \
         committed_at: $committed_at, message: $message})",
        vec![
            ("key", Value::String(key.clone())),
            ("repo", Value::String(repo.to_string())),
            ("sha", Value::String(sha.to_string())),
            ("committed_at", Value::Int64(committed_at)),
            ("message", Value::String(message.to_string())),
        ],
    )?;
    let live = Store::rows_on(
        conn,
        "MATCH (e:EditEvent {repo: $repo}) WHERE e.valid_to IS NULL \
         RETURN e.event_id AS event_id, e.file_path AS file_path \
         ORDER BY e.seq ASC",
        vec![("repo", Value::String(repo.to_string()))],
    )?;
    let mut closed = Vec::new();
    for row in live {
        let Some(event_id) = opt_string_from_row(&row, "event_id") else {
            continue;
        };
        if let Some(paths) = paths {
            let file_path = opt_string_from_row(&row, "file_path").unwrap_or_default();
            if !paths.contains(&file_path) {
                continue;
            }
        }
        Store::write_on(
            conn,
            "MATCH (e:EditEvent {event_id: $eid}), (c:Commit {key: $ckey}) \
             SET e.valid_to = $vt \
             MERGE (e)-[:ANCHORED_IN]->(c)",
            vec![
                ("eid", Value::String(event_id.clone())),
                ("ckey", Value::String(key.clone())),
                ("vt", Value::Int64(committed_at)),
            ],
        )?;
        closed.push(event_id);
    }
    Ok((key, closed, true))
}

/// Recompute the stored hash chain from current row values whenever a
/// closure (`valid_to`) changed. The canonical encoder includes `valid_to`,
/// so appending invalidates the hashes of earlier events that were closed in
/// the same transaction; recomputing the suffix keeps both the stored chain
/// and `entry_hash` verifiable without weakening what the hash covers.
fn rehash_chain_on(conn: &Connection<'_>, repo: &str) -> Result<BTreeMap<String, String>> {
    let rows = Store::rows_on(
        conn,
        &format!("MATCH (e:EditEvent {{repo: $repo}}) {EVENT_RETURN} ORDER BY e.seq ASC"),
        vec![("repo", Value::String(repo.to_string()))],
    )?;
    let mut hashes: BTreeMap<String, String> = BTreeMap::new();
    let mut previous: Option<(i64, String, [u8; 32])> = None;
    for row in &rows {
        let event_id = opt_string_from_row(row, "event_id").unwrap_or_default();
        let seq = opt_i64_from_row(row, "seq").unwrap_or(0);
        let prev_event_id = if seq == 1 {
            String::new()
        } else {
            previous
                .as_ref()
                .map(|(_, id, _)| id.clone())
                .unwrap_or_default()
        };
        let prev_hash = if seq == 1 {
            [0u8; 32]
        } else {
            previous
                .as_ref()
                .map(|(_, _, hash)| *hash)
                .unwrap_or([0u8; 32])
        };
        let canonical = EditEventCanonical {
            event_id: event_id.clone(),
            repo: opt_string_from_row(row, "repo").unwrap_or_else(|| repo.to_string()),
            seq,
            session_id: opt_string_from_row(row, "session_id").unwrap_or_default(),
            based_on: opt_string_from_row(row, "based_on").unwrap_or_default(),
            op_kind: opt_string_from_row(row, "op_kind").unwrap_or_default(),
            status: opt_string_from_row(row, "status").unwrap_or_default(),
            rationale: opt_string_from_row(row, "rationale").unwrap_or_default(),
            file_path: opt_string_from_row(row, "file_path").unwrap_or_default(),
            pre_hash: blob_from_row(row, "pre_hash")
                .and_then(|bytes| bytes.try_into().ok())
                .unwrap_or([0u8; 32]),
            post_hash: blob_from_row(row, "post_hash").and_then(|bytes| bytes.try_into().ok()),
            diff_patch: opt_string_from_row(row, "diff_patch").unwrap_or_default(),
            recorded_at: opt_i64_from_row(row, "recorded_at").unwrap_or(0),
            valid_from: opt_i64_from_row(row, "valid_from").unwrap_or(0),
            valid_to: opt_i64_from_row(row, "valid_to"),
            prev_event_id: prev_event_id.clone(),
            prev_hash,
        };
        let entry_hash = edit_event_entry_hash(&canonical);
        let stored_prev = blob_from_row(row, "prev_hash");
        let stored_entry = blob_from_row(row, "entry_hash");
        let stored_prev_event = opt_string_from_row(row, "prev_event_id").unwrap_or_default();
        if stored_prev.as_deref() != Some(&prev_hash[..])
            || stored_entry.as_deref() != Some(&entry_hash[..])
            || stored_prev_event != prev_event_id
        {
            Store::write_on(
                conn,
                "MATCH (e:EditEvent {event_id: $eid})                  SET e.prev_event_id = $peid, e.prev_hash = $ph, e.entry_hash = $eh",
                vec![
                    ("eid", Value::String(event_id.clone())),
                    ("peid", Value::String(prev_event_id)),
                    ("ph", Value::Blob(prev_hash.to_vec())),
                    ("eh", Value::Blob(entry_hash.to_vec())),
                ],
            )?;
        }
        let hex = hex_lower(&entry_hash);
        hashes.insert(event_id.clone(), hex);
        previous = Some((seq, event_id, entry_hash));
    }
    if let Some((seq, event_id, entry_hash)) = previous {
        let head = ChainHead {
            seq,
            event_id,
            entry_hash,
        };
        Store::set_meta_text_on(conn, &head_meta_key(repo), &head.to_json())?;
    }
    Ok(hashes)
}

/// `provenance_record_commit` op.
pub fn record_commit(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "provenance_record_commit";
    let repo = required_str(params, "repo", OP)?.to_string();
    let sha = required_str(params, "sha", OP)?.to_string();
    let committed_at = optional_i64(params, "committed_at", OP)?.unwrap_or_else(now_unix_secs);
    let message = optional_str(params, "message", OP)?.unwrap_or_default();
    let paths = parse_paths(params, OP)?;
    let (commit_key, closed_event_ids) = store.with_write_tx(|conn| {
        let (key, closed, _) = record_commit_on(
            conn,
            &repo,
            &sha,
            committed_at,
            &message,
            paths.as_ref(),
            OP,
        )?;
        if !closed.is_empty() {
            rehash_chain_on(conn, &repo)?;
        }
        Ok((key, closed))
    })?;
    Ok(serde_json::json!({
        "commit_key": commit_key,
        "closed_event_ids": closed_event_ids,
    }))
}

pub(crate) fn event_row_to_json(row: &Map<String, Json>) -> Json {
    let blob_hex = |name: &str| -> Json {
        match blob_from_row(row, name) {
            Some(bytes) => Json::String(hex_lower(&bytes)),
            None => Json::Null,
        }
    };
    serde_json::json!({
        "event_id": row.get("event_id").cloned().unwrap_or(Json::Null),
        "repo": row.get("repo").cloned().unwrap_or(Json::Null),
        "seq": row.get("seq").cloned().unwrap_or(Json::Null),
        "session_id": row.get("session_id").cloned().unwrap_or(Json::Null),
        "based_on": row.get("based_on").cloned().unwrap_or(Json::Null),
        "op_kind": row.get("op_kind").cloned().unwrap_or(Json::Null),
        "status": row.get("status").cloned().unwrap_or(Json::Null),
        "rationale": row.get("rationale").cloned().unwrap_or(Json::Null),
        "file_path": row.get("file_path").cloned().unwrap_or(Json::Null),
        "pre_hash": blob_hex("pre_hash"),
        "post_hash": blob_hex("post_hash"),
        "diff_patch": row.get("diff_patch").cloned().unwrap_or(Json::Null),
        "recorded_at": row.get("recorded_at").cloned().unwrap_or(Json::Null),
        "valid_from": row.get("valid_from").cloned().unwrap_or(Json::Null),
        "valid_to": row.get("valid_to").cloned().unwrap_or(Json::Null),
        "prev_event_id": row.get("prev_event_id").cloned().unwrap_or(Json::Null),
        "prev_hash": blob_hex("prev_hash"),
        "entry_hash": blob_hex("entry_hash"),
    })
}

pub(crate) const EVENT_RETURN: &str =
    "RETURN e.event_id AS event_id, e.repo AS repo, e.seq AS seq, \
    e.session_id AS session_id, e.based_on AS based_on, e.op_kind AS op_kind, \
    e.status AS status, e.rationale AS rationale, e.file_path AS file_path, \
    e.pre_hash AS pre_hash, e.post_hash AS post_hash, e.diff_patch AS diff_patch, \
    e.recorded_at AS recorded_at, e.valid_from AS valid_from, e.valid_to AS valid_to, \
    e.prev_event_id AS prev_event_id, e.prev_hash AS prev_hash, e.entry_hash AS entry_hash";

/// `provenance_record_edit` op: append a batch of events in one transaction.
pub fn record_edit(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "provenance_record_edit";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let events = match params.get("events") {
        Some(Json::Array(items)) if !items.is_empty() => items.clone(),
        Some(Json::Array(_)) => {
            return Err(OkfError::new("BAD_VALUE", "events must contain at least one event").op(OP))
        }
        Some(other) => {
            return Err(OkfError::new("BAD_VALUE", "events must be a list")
                .op(OP)
                .field("events", other.clone()))
        }
        None => {
            return Err(
                OkfError::new("MISSING_PARAM", "missing required parameter 'events'").op(OP),
            )
        }
    };
    let head = match params.get("head") {
        None | Some(Json::Null) => None,
        Some(Json::Object(obj)) => {
            let sha = required_str(obj, "sha", OP)?.to_string();
            let committed_at = optional_i64(obj, "committed_at", OP)?.unwrap_or_else(now_unix_secs);
            let message = optional_str(obj, "message", OP)?.unwrap_or_default();
            Some((sha, committed_at, message))
        }
        Some(other) => {
            return Err(OkfError::new("BAD_VALUE", "head must be an object")
                .op(OP)
                .field("head", other.clone()))
        }
    };

    let result = store.with_write_tx(|conn| {
        let mut closed_event_ids: Vec<String> = Vec::new();
        let mut closed_seen: HashSet<String> = HashSet::new();
        let mut push_closed = |ids: &[String]| {
            for id in ids {
                if closed_seen.insert(id.clone()) {
                    closed_event_ids.push(id.clone());
                }
            }
        };
        let mut commit_closed = false;
        if let Some((sha, committed_at, message)) = &head {
            let latest = Store::rows_on(
                conn,
                "MATCH (c:Commit {repo: $repo}) RETURN c.sha AS sha \
                 ORDER BY c.committed_at DESC, c.key DESC LIMIT 1",
                vec![("repo", Value::String(repo.clone()))],
            )?;
            let latest_sha = latest
                .first()
                .and_then(|row| opt_string_from_row(row, "sha"));
            if latest_sha.as_deref() != Some(sha.as_str()) {
                let (_, closed, created) =
                    record_commit_on(conn, &repo, sha, *committed_at, message, None, OP)?;
                push_closed(&closed);
                commit_closed = created;
            }
        }

        let mut event_ids = Vec::new();
        let mut entry_hashes = Vec::new();
        let mut batch_ids: HashSet<String> = HashSet::new();
        for value in &events {
            let input = parse_event_input(value, OP)?;
            if !batch_ids.insert(input.event_id.clone()) {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    format!("duplicate event_id '{}' in batch", input.event_id),
                )
                .op(OP)
                .field("event_id", Json::String(input.event_id.clone())));
            }
            let existing = Store::rows_on(
                conn,
                "MATCH (e:EditEvent {event_id: $id}) RETURN e.event_id AS event_id LIMIT 1",
                vec![("id", Value::String(input.event_id.clone()))],
            )?;
            if !existing.is_empty() {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    format!("duplicate event_id '{}'", input.event_id),
                )
                .op(OP)
                .field("event_id", Json::String(input.event_id.clone())));
            }
            validate_based_on_on(conn, &repo, &input.based_on, OP)?;
            let head_now = load_head_on(conn, &repo, OP)?;
            let seq = head_now.seq + 1;
            let prev_event_id = if head_now.seq == 0 {
                String::new()
            } else {
                head_now.event_id.clone()
            };
            let prev_hash = if head_now.seq == 0 {
                [0u8; 32]
            } else {
                head_now.entry_hash
            };
            let recorded_at = now_unix_secs();
            let valid_from = recorded_at;
            let canonical = EditEventCanonical {
                event_id: input.event_id.clone(),
                repo: repo.clone(),
                seq,
                session_id: input.session_id.clone(),
                based_on: input.based_on.clone(),
                op_kind: input.op_kind.clone(),
                status: input.status.clone(),
                rationale: input.rationale.clone(),
                file_path: input.file_path.clone(),
                pre_hash: input.pre_hash,
                post_hash: input.post_hash,
                diff_patch: input.diff_patch.clone(),
                recorded_at,
                valid_from,
                valid_to: None,
                prev_event_id: prev_event_id.clone(),
                prev_hash,
            };
            let entry_hash = edit_event_entry_hash(&canonical);
            Store::write_on(
                conn,
                "CREATE (e:EditEvent {event_id: $event_id, repo: $repo, seq: $seq, \
                 session_id: $session_id, based_on: $based_on, op_kind: $op_kind, \
                 status: $status, rationale: $rationale, file_path: $file_path, \
                 pre_hash: $pre_hash, post_hash: $post_hash, diff_patch: $diff_patch, \
                 recorded_at: $recorded_at, valid_from: $valid_from, valid_to: NULL, \
                 prev_event_id: $prev_event_id, prev_hash: $prev_hash, \
                 entry_hash: $entry_hash})",
                vec![
                    ("event_id", Value::String(input.event_id.clone())),
                    ("repo", Value::String(repo.clone())),
                    ("seq", Value::Int64(seq)),
                    ("session_id", Value::String(input.session_id.clone())),
                    ("based_on", Value::String(input.based_on.clone())),
                    ("op_kind", Value::String(input.op_kind.clone())),
                    ("status", Value::String(input.status.clone())),
                    ("rationale", Value::String(input.rationale.clone())),
                    ("file_path", Value::String(input.file_path.clone())),
                    ("pre_hash", Value::Blob(input.pre_hash.to_vec())),
                    (
                        "post_hash",
                        match input.post_hash {
                            Some(hash) => Value::Blob(hash.to_vec()),
                            None => Value::Null(LogicalType::Blob),
                        },
                    ),
                    ("diff_patch", Value::String(input.diff_patch.clone())),
                    ("recorded_at", Value::Int64(recorded_at)),
                    ("valid_from", Value::Int64(valid_from)),
                    ("prev_event_id", Value::String(prev_event_id)),
                    ("prev_hash", Value::Blob(prev_hash.to_vec())),
                    ("entry_hash", Value::Blob(entry_hash.to_vec())),
                ],
            )?;
            let new_head = ChainHead {
                seq,
                event_id: input.event_id.clone(),
                entry_hash,
            };
            Store::set_meta_text_on(conn, &head_meta_key(&repo), &new_head.to_json())?;

            for (cid, kind) in &input.targets {
                let ckey = ensure_code_entity_on(conn, &repo, cid, kind)?;
                Store::write_on(
                    conn,
                    "MATCH (e:EditEvent {event_id: $eid}), (c:CodeEntity {key: $ckey}) \
                     MERGE (e)-[:TARGETS]->(c)",
                    vec![
                        ("eid", Value::String(input.event_id.clone())),
                        ("ckey", Value::String(ckey.clone())),
                    ],
                )?;
                let prior = Store::rows_on(
                    conn,
                    "MATCH (old:EditEvent)-[:TARGETS]->(c:CodeEntity {key: $ckey}) \
                     WHERE old.repo = $repo AND old.valid_to IS NULL AND old.event_id <> $eid \
                     RETURN old.event_id AS event_id ORDER BY old.seq ASC",
                    vec![
                        ("ckey", Value::String(ckey)),
                        ("repo", Value::String(repo.clone())),
                        ("eid", Value::String(input.event_id.clone())),
                    ],
                )?;
                for old in prior {
                    let Some(old_id) = opt_string_from_row(&old, "event_id") else {
                        continue;
                    };
                    Store::write_on(
                        conn,
                        "MATCH (old:EditEvent {event_id: $old}), (new:EditEvent {event_id: $new}) \
                         SET old.valid_to = $vt \
                         MERGE (new)-[:SUPERSEDES]->(old)",
                        vec![
                            ("old", Value::String(old_id.clone())),
                            ("new", Value::String(input.event_id.clone())),
                            ("vt", Value::Int64(valid_from)),
                        ],
                    )?;
                    if closed_seen.insert(old_id.clone()) {
                        closed_event_ids.push(old_id);
                    }
                }
            }
            if let Some(concept_id) = &input.concept_id {
                Store::write_on(
                    conn,
                    "MATCH (c:Concept {id: $cid}), (e:EditEvent {event_id: $eid}) \
                     MERGE (c)-[:TRIGGERED]->(e)",
                    vec![
                        ("cid", Value::String(concept_id.clone())),
                        ("eid", Value::String(input.event_id.clone())),
                    ],
                )?;
            }
            event_ids.push(input.event_id.clone());
            entry_hashes.push(hex_lower(&entry_hash));
        }
        if !event_ids.is_empty() {
            let hashes = rehash_chain_on(conn, &repo)?;
            entry_hashes = event_ids
                .iter()
                .map(|id| hashes.get(id).cloned().unwrap_or_default())
                .collect();
        }
        let final_head = load_head_on(conn, &repo, OP)?;
        Ok(serde_json::json!({
            "event_ids": event_ids,
            "entry_hashes": entry_hashes,
            "closed_event_ids": closed_event_ids,
            "commit_closed": commit_closed,
            "head_seq": final_head.seq,
        }))
    })?;
    Ok(result)
}

fn push_verify_error(errors: &mut Vec<Json>, seq: i64, event_id: &str, reason: String) {
    errors.push(serde_json::json!({
        "seq": seq,
        "event_id": event_id,
        "reason": reason,
    }));
}

/// `provenance_verify_chain` op: walk events in seq order and report every fault.
pub fn verify_chain(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "provenance_verify_chain";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let rows = store.query(
        &format!("MATCH (e:EditEvent {{repo: $repo}}) {EVENT_RETURN} ORDER BY e.seq ASC"),
        vec![("repo", Value::String(repo.clone()))],
    )?;
    let mut errors: Vec<Json> = Vec::new();
    let mut previous: Option<(i64, String, [u8; 32])> = None;
    let mut expected_seq = 1i64;
    let mut last_entry_hash_hex: Option<String> = None;
    let mut last_event_id: Option<String> = None;
    let mut last_seq = 0i64;
    for (index, row) in rows.iter().enumerate() {
        let event_id = opt_string_from_row(row, "event_id").unwrap_or_default();
        let seq = opt_i64_from_row(row, "seq").unwrap_or(0);
        if seq != expected_seq {
            push_verify_error(
                &mut errors,
                seq,
                &event_id,
                format!("seq is {seq}, expected contiguous {expected_seq}"),
            );
        }
        expected_seq = seq.saturating_add(1);
        let status = opt_string_from_row(row, "status").unwrap_or_default();
        if !EDIT_EVENT_STATUSES.contains(&status.as_str()) {
            push_verify_error(
                &mut errors,
                seq,
                &event_id,
                format!("invalid status '{status}'"),
            );
        }
        let op_kind = opt_string_from_row(row, "op_kind").unwrap_or_default();
        if !EDIT_EVENT_OP_KINDS.contains(&op_kind.as_str()) {
            push_verify_error(
                &mut errors,
                seq,
                &event_id,
                format!("invalid op_kind '{op_kind}'"),
            );
        }
        let based_on = opt_string_from_row(row, "based_on").unwrap_or_default();
        if validate_based_on_shape(&based_on, OP).is_err() {
            push_verify_error(
                &mut errors,
                seq,
                &event_id,
                format!("invalid based_on '{based_on}'"),
            );
        }
        let pre_raw = blob_from_row(row, "pre_hash");
        let post_raw = blob_from_row(row, "post_hash");
        let prev_hash_raw = blob_from_row(row, "prev_hash");
        let entry_raw = blob_from_row(row, "entry_hash");
        let mut widths_ok = true;
        let pre_bytes: [u8; 32] = match pre_raw {
            Some(bytes) if bytes.len() == 32 => bytes.try_into().expect("length checked"),
            Some(bytes) => {
                widths_ok = false;
                push_verify_error(
                    &mut errors,
                    seq,
                    &event_id,
                    format!("pre_hash is {} bytes, expected 32", bytes.len()),
                );
                [0u8; 32]
            }
            None => {
                widths_ok = false;
                push_verify_error(
                    &mut errors,
                    seq,
                    &event_id,
                    "pre_hash is missing or not a BLOB".to_string(),
                );
                [0u8; 32]
            }
        };
        let post_bytes: Option<[u8; 32]> = match post_raw {
            None => None,
            Some(bytes) if bytes.len() == 32 => Some(bytes.try_into().expect("length checked")),
            Some(bytes) => {
                widths_ok = false;
                push_verify_error(
                    &mut errors,
                    seq,
                    &event_id,
                    format!("post_hash is {} bytes, expected 32", bytes.len()),
                );
                None
            }
        };
        let prev_hash: [u8; 32] = match prev_hash_raw {
            Some(bytes) if bytes.len() == 32 => bytes.try_into().expect("length checked"),
            Some(bytes) => {
                widths_ok = false;
                push_verify_error(
                    &mut errors,
                    seq,
                    &event_id,
                    format!("prev_hash is {} bytes, expected 32", bytes.len()),
                );
                [0u8; 32]
            }
            None => {
                widths_ok = false;
                push_verify_error(
                    &mut errors,
                    seq,
                    &event_id,
                    "prev_hash is missing or not a BLOB".to_string(),
                );
                [0u8; 32]
            }
        };
        let stored_entry: [u8; 32] = match entry_raw {
            Some(bytes) if bytes.len() == 32 => bytes.try_into().expect("length checked"),
            Some(bytes) => {
                widths_ok = false;
                push_verify_error(
                    &mut errors,
                    seq,
                    &event_id,
                    format!("entry_hash is {} bytes, expected 32", bytes.len()),
                );
                [0u8; 32]
            }
            None => {
                widths_ok = false;
                push_verify_error(
                    &mut errors,
                    seq,
                    &event_id,
                    "entry_hash is missing or not a BLOB".to_string(),
                );
                [0u8; 32]
            }
        };
        let prev_event_id = opt_string_from_row(row, "prev_event_id").unwrap_or_default();
        if index == 0 {
            if !prev_event_id.is_empty() {
                push_verify_error(
                    &mut errors,
                    seq,
                    &event_id,
                    format!("genesis prev_event_id must be empty, got '{prev_event_id}'"),
                );
            }
            if prev_hash != [0u8; 32] {
                push_verify_error(
                    &mut errors,
                    seq,
                    &event_id,
                    "genesis prev_hash must be zero-filled".to_string(),
                );
            }
        } else if let Some((_prev_seq, prev_id, prev_entry)) = &previous {
            if prev_event_id != *prev_id {
                push_verify_error(
                    &mut errors,
                    seq,
                    &event_id,
                    format!("prev_event_id is '{prev_event_id}', previous event is '{prev_id}'"),
                );
            }
            if prev_hash != *prev_entry {
                push_verify_error(
                    &mut errors,
                    seq,
                    &event_id,
                    format!(
                        "prev_hash {} does not match previous entry_hash {}",
                        hex_lower(&prev_hash),
                        hex_lower(prev_entry)
                    ),
                );
            }
        }
        let canonical = EditEventCanonical {
            event_id: event_id.clone(),
            repo: opt_string_from_row(row, "repo").unwrap_or_default(),
            seq,
            session_id: opt_string_from_row(row, "session_id").unwrap_or_default(),
            based_on,
            op_kind,
            status: opt_string_from_row(row, "status").unwrap_or_default(),
            rationale: opt_string_from_row(row, "rationale").unwrap_or_default(),
            file_path: opt_string_from_row(row, "file_path").unwrap_or_default(),
            pre_hash: pre_bytes,
            post_hash: post_bytes,
            diff_patch: opt_string_from_row(row, "diff_patch").unwrap_or_default(),
            recorded_at: opt_i64_from_row(row, "recorded_at").unwrap_or(0),
            valid_from: opt_i64_from_row(row, "valid_from").unwrap_or(0),
            valid_to: opt_i64_from_row(row, "valid_to"),
            prev_event_id,
            prev_hash,
        };
        if widths_ok {
            let recomputed = edit_event_entry_hash(&canonical);
            if recomputed != stored_entry {
                push_verify_error(
                    &mut errors,
                    seq,
                    &event_id,
                    format!(
                        "entry_hash mismatch: stored {}, recomputed {}",
                        hex_lower(&stored_entry),
                        hex_lower(&recomputed)
                    ),
                );
            }
        }
        let stored_entry_for_chain = stored_entry;
        previous = Some((seq, event_id.clone(), stored_entry_for_chain));
        last_entry_hash_hex = Some(hex_lower(&stored_entry_for_chain));
        last_event_id = Some(event_id);
        last_seq = seq;
    }
    let length = rows.len();
    // Head metadata must match the walked chain.
    let expected_head_id = last_event_id.clone().unwrap_or_default();
    let expected_head_hash = last_entry_hash_hex.clone();
    match store.meta_text(&head_meta_key(&repo))? {
        Some(raw) if !raw.trim().is_empty() => match parse_head_meta(&raw) {
            Some(head) => {
                let head_hash_hex = hex_lower(&head.entry_hash);
                let mismatch = if rows.is_empty() {
                    head.seq != 0
                } else {
                    head.seq != last_seq
                        || head.event_id != expected_head_id
                        || Some(head_hash_hex.as_str()) != expected_head_hash.as_deref()
                };
                if mismatch {
                    push_verify_error(
                        &mut errors,
                        last_seq,
                        &expected_head_id,
                        format!(
                            "head metadata names seq {} event '{}' hash {}, chain ends at seq {} event '{}' hash {}",
                            head.seq,
                            head.event_id,
                            head_hash_hex,
                            last_seq,
                            expected_head_id,
                            expected_head_hash.as_deref().unwrap_or("")
                        ),
                    );
                }
            }
            None => push_verify_error(
                &mut errors,
                last_seq,
                &expected_head_id,
                "head metadata is malformed".to_string(),
            ),
        },
        _ => {
            if !rows.is_empty() {
                push_verify_error(
                    &mut errors,
                    last_seq,
                    &expected_head_id,
                    "head metadata is missing".to_string(),
                );
            }
        }
    }
    Ok(serde_json::json!({
        "ok": errors.is_empty(),
        "length": length,
        "head_event_id": last_event_id,
        "head_entry_hash": last_entry_hash_hex,
        "errors": errors,
    }))
}

fn load_targets_map(store: &Store, repo: &str) -> Result<BTreeMap<String, Vec<String>>> {
    let rows = store.query(
        "MATCH (e:EditEvent {repo: $repo})-[:TARGETS]->(c:CodeEntity) \
         RETURN e.event_id AS event_id, c.canonical_id AS cid",
        vec![("repo", Value::String(repo.to_string()))],
    )?;
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for row in rows {
        let Some(event_id) = opt_string_from_row(&row, "event_id") else {
            continue;
        };
        let Some(cid) = opt_string_from_row(&row, "cid") else {
            continue;
        };
        out.entry(event_id).or_default().push(cid);
    }
    for ids in out.values_mut() {
        ids.sort();
        ids.dedup();
    }
    Ok(out)
}

/// `provenance_edit_history` op.
pub fn edit_history(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "provenance_edit_history";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let wanted: Option<BTreeSet<String>> = match params.get("canonical_ids") {
        None | Some(Json::Null) => None,
        Some(Json::Array(items)) => {
            let mut set = BTreeSet::new();
            for item in items {
                let raw = item.as_str().ok_or_else(|| {
                    OkfError::new("BAD_VALUE", "canonical_ids must be a list of strings").op(OP)
                })?;
                set.insert(normalize_canonical_id(raw).map_err(|err| err.op(OP))?);
            }
            Some(set)
        }
        Some(_) => {
            return Err(
                OkfError::new("BAD_VALUE", "canonical_ids must be a list of strings").op(OP),
            )
        }
    };
    let limit = optional_i64(params, "limit", OP)?;
    if let Some(limit) = limit {
        if limit < 0 {
            return Err(OkfError::new("BAD_VALUE", "limit must be non-negative").op(OP));
        }
    }
    let since = optional_i64(params, "since", OP)?;
    let rows = store.query(
        &format!("MATCH (e:EditEvent {{repo: $repo}}) {EVENT_RETURN} ORDER BY e.seq DESC"),
        vec![("repo", Value::String(repo.clone()))],
    )?;
    let targets = load_targets_map(store, &repo)?;
    let mut events = Vec::new();
    for row in &rows {
        let seq = opt_i64_from_row(row, "seq").unwrap_or(0);
        if let Some(since) = since {
            if seq <= since {
                continue;
            }
        }
        let event_id = opt_string_from_row(row, "event_id").unwrap_or_default();
        let cids = targets.get(&event_id).cloned().unwrap_or_default();
        if let Some(wanted) = &wanted {
            if !cids.iter().any(|cid| wanted.contains(cid)) {
                continue;
            }
        }
        let mut event = event_row_to_json(row);
        if let Some(obj) = event.as_object_mut() {
            obj.insert(
                "targets".into(),
                Json::Array(cids.into_iter().map(Json::String).collect()),
            );
        }
        events.push(event);
        if let Some(limit) = limit {
            if events.len() as i64 >= limit {
                break;
            }
        }
    }
    Ok(Json::Array(events))
}

/// `provenance_agent_blame` op.
pub fn agent_blame(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "provenance_agent_blame";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let canonical_id = normalize_canonical_id(required_str(params, "canonical_id", OP)?)
        .map_err(|err| err.op(OP))?;
    let rows = store.query(
        &format!(
            "MATCH (e:EditEvent {{repo: $repo}})-[:TARGETS]->(c:CodeEntity) \
             WHERE c.canonical_id = $cid {EVENT_RETURN} ORDER BY e.seq DESC"
        ),
        vec![
            ("repo", Value::String(repo.clone())),
            ("cid", Value::String(canonical_id.clone())),
        ],
    )?;
    let mut events: Vec<Json> = rows.iter().map(event_row_to_json).collect();
    let latest = events.first().cloned().unwrap_or(Json::Null);
    let mut latest_by_file: BTreeMap<String, Json> = BTreeMap::new();
    for event in &events {
        let path = event
            .get("file_path")
            .and_then(Json::as_str)
            .unwrap_or_default()
            .to_string();
        latest_by_file.entry(path).or_insert_with(|| event.clone());
    }
    let verify = verify_chain(
        store,
        &Map::from_iter([("repo".to_string(), Json::String(repo.clone()))]),
    )?;
    let chain = serde_json::json!({
        "length": verify.get("length").cloned().unwrap_or(Json::from(0)),
        "head_event_id": verify.get("head_event_id").cloned().unwrap_or(Json::Null),
        "head_entry_hash": verify.get("head_entry_hash").cloned().unwrap_or(Json::Null),
        "ok": verify.get("ok").cloned().unwrap_or(Json::Bool(false)),
        "errors": verify.get("errors").cloned().unwrap_or(Json::Array(Vec::new())),
    });
    for event in &mut events {
        if let Some(obj) = event.as_object_mut() {
            obj.insert(
                "targets".into(),
                Json::Array(vec![Json::String(canonical_id.clone())]),
            );
        }
    }
    Ok(serde_json::json!({
        "repo": repo,
        "canonical_id": canonical_id,
        "latest": latest,
        "latest_event": latest,
        "latest_by_file": latest_by_file,
        "chain": chain,
        "events": events,
    }))
}

// ---------------------------------------------------------------------------
// CodeEntity embeddings
// ---------------------------------------------------------------------------

fn pin_meta_key(repo: &str, field: &str) -> String {
    format!("code_entities.pins/{repo}/{field}")
}

fn validate_embedding_key(
    key: &Json,
    model: &str,
    preprocess_version: i64,
    op: &str,
) -> Result<String> {
    let text = key
        .as_str()
        .ok_or_else(|| OkfError::new("BAD_VALUE", "embedding_key must be a string").op(op))?;
    let prefix = format!("{model}#pp{preprocess_version}#");
    let Some(rest) = text.strip_prefix(&prefix) else {
        return Err(OkfError::new(
            "BAD_VALUE",
            format!(
                "embedding_key must start with '{prefix}' (model#pp<version>#<64 lowercase hex>)"
            ),
        )
        .op(op)
        .field("embedding_key", Json::String(text.to_string())));
    };
    if rest.len() != 64
        || !rest
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(OkfError::new(
            "BAD_VALUE",
            "embedding_key must end with 64 lowercase hex characters (BLAKE3 digest)",
        )
        .op(op)
        .field("embedding_key", Json::String(text.to_string())));
    }
    Ok(text.to_string())
}

fn precision_label_from_settings(settings: &Settings) -> Option<String> {
    (settings.precision != "auto").then(|| settings.precision.clone())
}

fn read_repo_pins(store: &Store, repo: &str, settings: &Settings) -> Result<Json> {
    let model = store.meta_text(&pin_meta_key(repo, "model"))?;
    let version = store
        .meta_text(&pin_meta_key(repo, "preprocess_version"))?
        .and_then(|text| text.parse::<i64>().ok());
    let precision = store.meta_text(&pin_meta_key(repo, "precision"))?;
    let dimension = store
        .schema_embedding_dim()?
        .unwrap_or(settings.embedding_dim);
    Ok(serde_json::json!({
        "model": model,
        "preprocess_version": version,
        "dimension": dimension,
        "precision": precision,
    }))
}

/// `code_entities_embedding_pins` op.
pub fn code_entities_embedding_pins(
    store: &Store,
    settings: &Settings,
    params: &Map<String, Json>,
) -> Result<Json> {
    const OP: &str = "code_entities_embedding_pins";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    read_repo_pins(store, &repo, settings)
}

fn parse_vector(value: &Json, op: &str) -> Result<Vec<f32>> {
    let items = value
        .as_array()
        .ok_or_else(|| OkfError::new("BAD_VALUE", "vector must be a list of numbers").op(op))?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let number = item
            .as_f64()
            .ok_or_else(|| OkfError::new("BAD_VALUE", "vector must be a list of numbers").op(op))?;
        if !number.is_finite() {
            return Err(OkfError::new("BAD_VALUE", "vector entries must be finite numbers").op(op));
        }
        out.push(number as f32);
    }
    Ok(out)
}

/// `code_entities_upsert_embeddings` op.
pub fn code_entities_upsert_embeddings(
    store: &Store,
    settings: &Settings,
    params: &Map<String, Json>,
) -> Result<Json> {
    const OP: &str = "code_entities_upsert_embeddings";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let model = required_str(params, "model", OP)?.to_string();
    if model.contains('\n') || model.trim().is_empty() {
        return Err(OkfError::new("BAD_VALUE", "model must be a non-empty id")
            .op(OP)
            .field("model", Json::String(model)));
    }
    let preprocess_version = match params.get("preprocess_version") {
        Some(value) => value.as_i64().ok_or_else(|| {
            OkfError::new("BAD_VALUE", "preprocess_version must be an integer").op(OP)
        })?,
        None => {
            return Err(OkfError::new(
                "MISSING_PARAM",
                "missing required parameter 'preprocess_version'",
            )
            .op(OP))
        }
    };
    if preprocess_version < 0 {
        return Err(OkfError::new("BAD_VALUE", "preprocess_version must be non-negative").op(OP));
    }
    let explicit_precision = optional_str(params, "precision", OP)?;
    if let Some(precision) = explicit_precision.as_deref() {
        if !["fp32", "fp16", "int8"].contains(&precision) {
            return Err(
                OkfError::new("BAD_VALUE", "precision must be fp32, fp16 or int8")
                    .op(OP)
                    .field("precision", Json::String(precision.to_string())),
            );
        }
    }
    let items = match params.get("items") {
        Some(Json::Array(items)) => items.clone(),
        Some(other) => {
            return Err(OkfError::new("BAD_VALUE", "items must be a list")
                .op(OP)
                .field("items", other.clone()))
        }
        None => {
            return Err(OkfError::new("MISSING_PARAM", "missing required parameter 'items'").op(OP))
        }
    };
    let dimension = store
        .schema_embedding_dim()?
        .unwrap_or(settings.embedding_dim);
    if dimension <= 0 {
        return Err(
            OkfError::new("CONFIG_INVALID", "stored embedding dimension is invalid").op(OP),
        );
    }
    struct Item {
        canonical_id: String,
        kind: String,
        embedding_key: String,
        vector: Vec<f32>,
    }
    let mut parsed_items = Vec::with_capacity(items.len());
    for item in &items {
        let object = item
            .as_object()
            .ok_or_else(|| OkfError::new("BAD_VALUE", "each item must be an object").op(OP))?;
        let canonical_id = normalize_canonical_id(required_str(object, "canonical_id", OP)?)
            .map_err(|err| err.op(OP))?;
        let kind = optional_str(object, "kind", OP)?.unwrap_or_else(|| "entity".to_string());
        let embedding_key = validate_embedding_key(
            object.get("embedding_key").ok_or_else(|| {
                OkfError::new("MISSING_PARAM", "item missing embedding_key").op(OP)
            })?,
            &model,
            preprocess_version,
            OP,
        )?;
        let vector = parse_vector(
            object
                .get("vector")
                .ok_or_else(|| OkfError::new("MISSING_PARAM", "item missing vector").op(OP))?,
            OP,
        )?;
        if vector.len() as i64 != dimension {
            return Err(OkfError::new(
                "DIM_MISMATCH",
                format!(
                    "vector for '{canonical_id}' has {} dimensions, stored schema width is {dimension}",
                    vector.len()
                ),
            )
            .op(OP)
            .field("canonical_id", Json::String(canonical_id))
            .field("dimension", Json::from(vector.len() as i64))
            .field("expected", Json::from(dimension)));
        }
        parsed_items.push(Item {
            canonical_id,
            kind,
            embedding_key,
            vector,
        });
    }
    let effective_precision = explicit_precision
        .or_else(|| precision_label_from_settings(settings))
        .unwrap_or_else(|| "auto".to_string());
    let (upserted, skipped) = store.with_write_tx(|conn| {
        let stored_model = Store::meta_text_on(conn, &pin_meta_key(&repo, "model"))?;
        let stored_version = Store::meta_text_on(conn, &pin_meta_key(&repo, "preprocess_version"))?;
        let stored_precision = Store::meta_text_on(conn, &pin_meta_key(&repo, "precision"))?;
        if let Some(stored_model) = stored_model.as_deref() {
            if stored_model != model {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    format!(
                        "repo '{repo}' code-entity vectors are pinned to model '{stored_model}', \
                         got '{model}'"
                    ),
                )
                .op(OP)
                .field("pinned_model", Json::String(stored_model.to_string()))
                .field("model", Json::String(model.clone())));
            }
        }
        if let Some(stored_version) = stored_version.as_deref() {
            if stored_version != preprocess_version.to_string() {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    format!(
                        "repo '{repo}' code-entity vectors are pinned to preprocess_version {stored_version}, \
                         got {preprocess_version}"
                    ),
                )
                .op(OP)
                .field("pinned_preprocess_version", Json::String(stored_version.to_string()))
                .field("preprocess_version", Json::from(preprocess_version)));
            }
        }
        if let Some(stored_precision) = stored_precision.as_deref() {
            if stored_precision != effective_precision {
                return Err(OkfError::new(
                    "BAD_VALUE",
                    format!(
                        "repo '{repo}' code-entity vectors are pinned to precision '{stored_precision}', \
                         got '{effective_precision}'"
                    ),
                )
                .op(OP)
                .field("pinned_precision", Json::String(stored_precision.to_string()))
                .field("precision", Json::String(effective_precision.clone())));
            }
        }
        let mut upserted = 0i64;
        let mut skipped = 0i64;
        for item in &parsed_items {
            let key = ensure_code_entity_on(conn, &repo, &item.canonical_id, &item.kind)?;
            let existing = Store::rows_on(
                conn,
                "MATCH (c:CodeEntity {key: $key}) RETURN c.embedding_key AS k",
                vec![("key", Value::String(key.clone()))],
            )?;
            let existing_key = existing
                .first()
                .and_then(|row| opt_string_from_row(row, "k"))
                .unwrap_or_default();
            if existing_key == item.embedding_key {
                skipped += 1;
                continue;
            }
            Store::write_on(
                conn,
                "MATCH (c:CodeEntity {key: $key}) \
                 SET c.kind = $kind, c.embedding = $vec, c.embedding_key = $ek",
                vec![
                    ("key", Value::String(key)),
                    (
                        "kind",
                        Value::String(if item.kind.is_empty() {
                            "entity".to_string()
                        } else {
                            item.kind.clone()
                        }),
                    ),
                    (
                        "vec",
                        Value::List(
                            LogicalType::Float,
                            item.vector.iter().copied().map(Value::Float).collect(),
                        ),
                    ),
                    ("ek", Value::String(item.embedding_key.clone())),
                ],
            )?;
            upserted += 1;
        }
        if !parsed_items.is_empty() {
            Store::set_meta_text_on(conn, &pin_meta_key(&repo, "model"), &model)?;
            Store::set_meta_text_on(
                conn,
                &pin_meta_key(&repo, "preprocess_version"),
                &preprocess_version.to_string(),
            )?;
            Store::set_meta_text_on(
                conn,
                &pin_meta_key(&repo, "precision"),
                &effective_precision,
            )?;
            Store::set_meta_text_on(
                conn,
                &pin_meta_key(&repo, "dimension"),
                &dimension.to_string(),
            )?;
        }
        Ok((upserted, skipped))
    })?;
    if upserted > 0 {
        store.ensure_code_entity_index()?;
    }
    Ok(serde_json::json!({
        "upserted": upserted,
        "skipped": skipped,
    }))
}

/// `code_entities_search` op.
pub fn code_entities_search(
    store: &Store,
    settings: &Settings,
    params: &Map<String, Json>,
) -> Result<Json> {
    const OP: &str = "code_entities_search";
    let repo = required_str(params, "repo", OP)?.to_string();
    validate_repo(&repo, OP)?;
    let vector = parse_vector(
        params.get("vector").ok_or_else(|| {
            OkfError::new("MISSING_PARAM", "missing required parameter 'vector'").op(OP)
        })?,
        OP,
    )?;
    if vector.is_empty() {
        return Err(OkfError::new("BAD_VALUE", "vector must not be empty").op(OP));
    }
    let k = optional_i64(params, "k", OP)?.unwrap_or(10);
    if k <= 0 {
        return Err(OkfError::new("BAD_VALUE", "k must be positive").op(OP));
    }
    let schema_dim = store
        .schema_embedding_dim()?
        .unwrap_or(settings.embedding_dim);
    let pins = read_repo_pins(store, &repo, settings)?;
    let pinned_model = pins.get("model").and_then(Json::as_str);
    let pinned_version = pins.get("preprocess_version").and_then(Json::as_i64);
    let pinned_precision = pins.get("precision").and_then(Json::as_str);
    let pinned_dim = pins
        .get("dimension")
        .and_then(Json::as_i64)
        .unwrap_or(schema_dim);
    if vector.len() as i64 != schema_dim {
        return Err(OkfError::new(
            "DIM_MISMATCH",
            format!(
                "query vector has {} dimensions, graph schema width is {schema_dim}",
                vector.len()
            ),
        )
        .op(OP)
        .field("dimension", Json::from(vector.len() as i64))
        .field("expected", Json::from(schema_dim)));
    }
    let mut mixed = Vec::new();
    if let Some(model) = optional_str(params, "model", OP)? {
        if pinned_model != Some(model.as_str()) {
            mixed.push(format!(
                "model (query '{model}', repo pin '{}')",
                pinned_model.unwrap_or("(none)")
            ));
        }
    } else if let Some(global_model) = store.meta_text("embedding_model")? {
        if let Some(pinned) = pinned_model {
            if pinned != global_model {
                mixed.push(format!(
                    "model (query '{global_model}', repo pin '{pinned}')"
                ));
            }
        }
    }
    if let Some(version) = optional_i64(params, "preprocess_version", OP)? {
        if pinned_version != Some(version) {
            mixed.push(format!(
                "preprocess_version (query {version}, repo pin {:?})",
                pinned_version
            ));
        }
    }
    if let Some(dim) = optional_i64(params, "dimension", OP)? {
        if pinned_dim != dim || schema_dim != dim {
            mixed.push(format!(
                "dimension (query {dim}, repo pin {pinned_dim}, schema {schema_dim})"
            ));
        }
    }
    if let Some(precision) = optional_str(params, "precision", OP)? {
        if pinned_precision != Some(precision.as_str()) {
            mixed.push(format!(
                "precision (query '{precision}', repo pin '{}')",
                pinned_precision.unwrap_or("(none)")
            ));
        }
    }
    if !mixed.is_empty() {
        return Err(OkfError::new(
            "BAD_VALUE",
            format!("code-entity vector space pins differ: {}", mixed.join("; ")),
        )
        .op(OP)
        .field("pinned", pins.clone())
        .remedy("query with the model/preprocess_version/dimension the repo was embedded with"));
    }
    let count = store
        .query(
            "MATCH (c:CodeEntity {repo: $repo}) RETURN count(c) AS n",
            vec![("repo", Value::String(repo.clone()))],
        )?
        .first()
        .and_then(|row| row.get("n").and_then(Json::as_i64))
        .unwrap_or(0);
    if count == 0 {
        return Ok(serde_json::json!({"hits": []}));
    }
    store.ensure_code_entity_index()?;
    let fetch_k = k.min(1000);
    let raw_hits = store.vector_hits_raw(
        "CodeEntity",
        "code_entity_embedding",
        &vector,
        fetch_k,
        None,
    )?;
    let filter_kind = params.get("filter").and_then(|f| match f {
        Json::Object(obj) => obj.get("kind").and_then(Json::as_str),
        Json::String(kind) => Some(kind.as_str()),
        _ => None,
    });
    let mut hits = Vec::new();
    for (node, distance) in raw_hits {
        if let Some(kind) = filter_kind {
            if node.get("kind").and_then(Json::as_str) != Some(kind) {
                continue;
            }
        }
        let Some(canonical_id) = node.get("canonical_id").and_then(Json::as_str) else {
            continue;
        };
        hits.push(serde_json::json!({
            "canonical_id": canonical_id,
            "score": 1.0 - distance,
        }));
        if hits.len() as i64 >= k {
            break;
        }
    }
    Ok(serde_json::json!({"hits": hits}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event_fixture() -> EditEventCanonical {
        EditEventCanonical {
            event_id: "01948f7a-0000-7000-8000-000000000001".into(),
            repo: "repo-1".into(),
            seq: 1,
            session_id: "session-1".into(),
            based_on: "git:0123456789abcdef".into(),
            op_kind: "replace_body".into(),
            status: "Applied".into(),
            rationale: "fix".into(),
            file_path: "src/lib.rs".into(),
            pre_hash: [0x11; 32],
            post_hash: Some([0x22; 32]),
            diff_patch: "--- a\n+++ b\n".into(),
            recorded_at: 1_700_000_000,
            valid_from: 1_700_000_000,
            valid_to: None,
            prev_event_id: String::new(),
            prev_hash: [0u8; 32],
        }
    }

    #[test]
    fn canonical_encoder_is_deterministic_and_domain_separated() {
        let event = event_fixture();
        let digest = edit_event_entry_hash(&event);
        assert_eq!(hex_lower(&digest).len(), 64);
        assert_eq!(digest, edit_event_entry_hash(&event));

        let mut changed = event.clone();
        changed.valid_to = Some(1_700_000_010);
        assert_ne!(digest, edit_event_entry_hash(&changed));

        let mut changed = event.clone();
        changed.post_hash = None;
        assert_ne!(digest, edit_event_entry_hash(&changed));

        // Golden pin: the exact Appendix C field order/encoding.
        assert_eq!(
            hex_lower(&digest),
            "405c6235b1cb5e9989f3801ade12c5aa1e556a6c62a63e9884cde61d3ce41fdb"
        );
    }

    #[test]
    fn digest_hex_is_strict_lowercase() {
        let good = Json::String("0".repeat(64));
        assert!(parse_hex_digest(&good, "h", "op").is_ok());
        let upper = Json::String("A".repeat(64));
        assert!(parse_hex_digest(&upper, "h", "op").is_err());
        let short = Json::String("0".repeat(63));
        assert!(parse_hex_digest(&short, "h", "op").is_err());
        let long = Json::String("0".repeat(65));
        assert!(parse_hex_digest(&long, "h", "op").is_err());
    }
}
