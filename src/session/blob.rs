//! Content-addressed blobs: large message content and tool output.
//!
//! The hash is BLAKE3 in derive-key mode (context
//! `okfgraph.session_blob.v1`), hex. Equal bytes share one row. Over JSON
//! the bytes travel as base64; `blob_get` reads a range so a client can
//! fetch a large blob in chunks.

use super::{bad, exec, i, now_us, opt_i64, opt_str, req_str, row_i64, row_str, rows, s};
use crate::error::{OkfError, Result};
use crate::store::Store;
use base64::Engine;
use lbug::{Connection, Value};
use serde_json::{json, Map, Value as Json};

pub(crate) const BLOB_CONTEXT: &str = "okfgraph.session_blob.v1";
/// Default and largest `blob_get` range.
const DEFAULT_CHUNK: i64 = 1 << 20;
const MAX_CHUNK: i64 = 4 << 20;

pub(crate) fn blob_hash(data: &[u8]) -> String {
    blake3::Hasher::new_derive_key(BLOB_CONTEXT)
        .update(data)
        .finalize()
        .to_hex()
        .to_string()
}

pub(crate) fn b64() -> base64::engine::GeneralPurpose {
    base64::engine::general_purpose::STANDARD
}

/// Store `data` unless a blob with its hash exists; `(hash, created)`.
pub(crate) fn put_on(conn: &Connection<'_>, data: &[u8], mime: &str) -> Result<(String, bool)> {
    let hash = blob_hash(data);
    let found = rows(
        conn,
        "MATCH (b:Blob {hash: $h}) RETURN b.size AS size",
        vec![("h", s(hash.clone()))],
    )?;
    if !found.is_empty() {
        return Ok((hash, false));
    }
    exec(
        conn,
        "CREATE (b:Blob {hash: $h, size: $size, mime: $mime, data: $data, created_us: $now})",
        vec![
            ("h", s(hash.clone())),
            ("size", i(data.len() as i64)),
            ("mime", s(mime)),
            ("data", Value::Blob(data.to_vec())),
            ("now", i(now_us())),
        ],
    )?;
    Ok((hash, true))
}

/// The whole blob, `None` when there is no such hash.
pub(crate) fn read_on(conn: &Connection<'_>, hash: &str) -> Result<Option<Vec<u8>>> {
    Store::blob_on(
        conn,
        "MATCH (b:Blob {hash: $h}) RETURN b.data",
        vec![("h", s(hash))],
    )
}

pub(crate) fn read(store: &Store, hash: &str) -> Result<Option<Vec<u8>>> {
    store.blob(
        "MATCH (b:Blob {hash: $h}) RETURN b.data",
        vec![("h", s(hash))],
    )
}

fn unknown(op: &str, hash: &str) -> OkfError {
    OkfError::new("UNKNOWN_BLOB", format!("no blob with hash '{hash}'"))
        .op(op)
        .field("hash", Json::String(hash.into()))
}

/// `blob_put` op: `{data: base64, mime?}` -> `{hash, size, mime, created}`.
pub fn blob_put(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "blob_put";
    let data = b64()
        .decode(req_str(params, "data", OP)?)
        .map_err(|_| bad(OP, "data must be base64"))?;
    let mime = opt_str(params, "mime", OP)?.unwrap_or_else(|| "application/octet-stream".into());
    let (hash, created) = super::write(store, |conn| put_on(conn, &data, &mime))?;
    Ok(json!({"hash": hash, "size": data.len(), "mime": mime, "created": created}))
}

/// `blob_get` op: `{hash, offset?, len?}` -> one base64 range and `eof`.
pub fn blob_get(store: &Store, params: &Map<String, Json>) -> Result<Json> {
    const OP: &str = "blob_get";
    let hash = req_str(params, "hash", OP)?;
    let offset = opt_i64(params, "offset", OP)?.unwrap_or(0);
    let len = opt_i64(params, "len", OP)?.unwrap_or(DEFAULT_CHUNK);
    if offset < 0 || len <= 0 || len > MAX_CHUNK {
        return Err(bad(
            OP,
            format!("offset must be >= 0 and len between 1 and {MAX_CHUNK}"),
        ));
    }
    let meta = store.query(
        "MATCH (b:Blob {hash: $h}) RETURN b.size AS size, b.mime AS mime",
        vec![("h", s(hash))],
    )?;
    let Some(meta) = meta.first() else {
        return Err(unknown(OP, hash));
    };
    let data = read(store, hash)?.ok_or_else(|| unknown(OP, hash))?;
    let start = (offset as usize).min(data.len());
    let end = start.saturating_add(len as usize).min(data.len());
    Ok(json!({
        "hash": hash,
        "size": row_i64(meta, "size"),
        "mime": row_str(meta, "mime"),
        "offset": start,
        "data": b64().encode(&data[start..end]),
        "eof": end == data.len(),
    }))
}
